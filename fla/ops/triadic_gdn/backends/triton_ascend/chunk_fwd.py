# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Triadic GDN chunk forward adapted for triton-ascend on Ascend NPU.

The state kernel keeps the state as ``E * NK`` ``[BV, BK]`` tiles and streams K in ``BK`` blocks
so the working set does not scale with the head dim; ``safe_load`` and the whole-chunk padding in
the launchers keep ragged loads inside the tensor allocation.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.triadic_gdn.chunk_fwd import chunk_triadic_gdn_fwd_h, get_state_block_size
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.op import exp
from fla.utils import is_ascend_950
from fla.utils.ascend_ub_manager import get_ub_manager

# fp32 equivalents per state element: the E*NK [BV, BK] state tiles plus their dot-operand copies,
# solved on 950 from bishengir's "requires" lines on this kernel
STATE_MEM_MULT = 1.52
# share of the UB budget the modeled peak may fill; masked launches are fatter, so 950 keeps a tighter
# tier for them. On A3 every tile in range fits and 1.70 is where the fastest timed tiles become feasible.
if is_ascend_950:
    STATE_SAFETY = 1.47
    STATE_SAFETY_MASKED = 0.98
else:
    STATE_SAFETY = 1.70
    STATE_SAFETY_MASKED = 1.70
# past this many unrolled state tiles the kernel compiles for minutes and 16-wide tiles lose the MMA
STATE_MAX_TILES = 64


def _state_live_bytes(E, nk, bk, bv, BT, dtype_size, safe):
    # the E*NK [BV, BK] fp32 state tiles plus their dot-operand copies
    live = STATE_MEM_MULT * 4 * E * nk * bv * bk
    # b_k/b_kt/b_qt operand tiles and the Ai/Aqk tiles, in the input dtype
    live += (3 * BT * bk + 2 * BT * BT) * dtype_size
    # b_u/b_o [BV, BT] fp32 accumulators
    live += 8 * bv * BT
    # one k2/g/q2 row vector
    live += 3 * BT * bk
    if safe:
        # safe_load select masks
        live += 3 * BT * bk
    return live


def select_state_tiles(E: int, K: int, V: int, T: int, BT: int, varlen: bool, base_bv: int, dtype_size: int) -> tuple[int, int, int]:
    """(BK, NK, BV) for the chunk state kernels: the power-of-two (BK, BV) pair with at most
    STATE_MAX_TILES tiles that fits the UB budget with the fewest launches, then the largest area
    (the kda ``_select_wy_tiles`` pattern)."""
    masked = varlen or T % BT != 0 or K % triton.next_power_of_2(K) != 0 or V % base_bv != 0
    cap = get_ub_manager().ub_capacity_bytes * (STATE_SAFETY_MASKED if masked else STATE_SAFETY)
    bk_lim = max(16, triton.next_power_of_2(K))
    bv_lim = min(base_bv, triton.next_power_of_2(V))
    best = None
    bk = 16
    while bk <= bk_lim:
        nk = triton.cdiv(K, bk)
        if E * nk > STATE_MAX_TILES:
            bk *= 2
            continue
        ragged_k = K % bk != 0
        bv = 16
        while bv <= bv_lim:
            safe = varlen or T % BT != 0 or ragged_k or V % bv != 0
            if _state_live_bytes(E, nk, bk, bv, BT, dtype_size, safe) <= cap:
                nlaunch = nk * triton.cdiv(V, bv)
                area = bv * bk
                if best is None or nlaunch < best[0] or (nlaunch == best[0] and area > best[1]):
                    best = (nlaunch, area, bk, bv)
            bv *= 2
        bk *= 2
    if best is None:
        return bk_lim, triton.cdiv(K, bk_lim), 16
    return best[2], triton.cdiv(K, best[2]), best[3]


@lru_cache(maxsize=8)
def _tail_pad_indices(T: int, BT: int, device: torch.device):
    """Indices that pad one dense sequence to a chunk multiple, or None.

    Pad rows repeat the last token so the chunk-local gate cumsum keeps the true chunk-end decay;
    the callers zero the pad rows of beta/k2/q2, whose contribution is then zero."""
    pad = -T % BT
    if pad == 0:
        return None
    idx = torch.arange(T, device=device)
    gather = torch.cat([idx, torch.full((pad,), T - 1, device=device, dtype=idx.dtype)])
    valid = torch.cat([torch.ones(T, dtype=torch.bool, device=device),
                       torch.zeros(pad, dtype=torch.bool, device=device)])
    return gather, valid, idx, T + pad


@lru_cache(maxsize=4)
def _varlen_pad_indices(cu: tuple[int, ...], BT: int, device: torch.device):
    """Indices padding each varlen sequence to a chunk multiple, or None; same layout as ``_tail_pad_indices``."""
    lengths = [cu[i + 1] - cu[i] for i in range(len(cu) - 1)]
    if all(l % BT == 0 for l in lengths):
        return None
    gather, valid, restore, padded = [], [], [], [0]
    for i, l in enumerate(lengths):
        bos, pad = cu[i], -l % BT
        gather.extend(range(bos, bos + l))
        gather.extend([bos + l - 1] * pad)
        valid.extend([True] * l + [False] * pad)
        restore.extend(range(padded[-1], padded[-1] + l))
        padded.append(padded[-1] + l + pad)
    return (
        torch.tensor(gather, device=device),
        torch.tensor(valid, device=device),
        torch.tensor(restore, device=device),
        torch.tensor(padded, device=device, dtype=torch.long),
    )


@triton.jit
def safe_load(ptr, mask, SAFE: tl.constexpr):
    """Masked load whose masked lanes may point past the tensor allocation.

    The 950 triton-ascend post2 chain drops ``other=0`` on that predicated path, so ``SAFE`` loads
    unmasked and selects; other targets and aligned launches keep the masked load."""
    if SAFE:
        return tl.where(mask, tl.load(ptr), 0)
    return tl.load(ptr, mask=mask, other=0)


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'SAVE_STATES': lambda args: args['h'] is not None,
    'STORE_OUTPUT': lambda args: args['o'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_triadic_gdn_fwd_kernel_h(
    q,
    k,
    v,
    k2,
    q2,
    g,
    beta,
    Ai,
    Aqk,
    o,
    v_new,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    NK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_STATES: tl.constexpr,
    STORE_OUTPUT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_LOAD: tl.constexpr,
):
    """
    Chunk recurrence for one value block of one head, with the value block of all `E` slices kept as
    `E * NK` `[BV, BK]` tiles; the narrow value block is the M dimension of every `tl.dot` and K is
    streamed in `NK` blocks. Writes `o` when given, and the chunk-start states `h` / `v_new` when given.
    """
    i_v, i_nh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    o_i = tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    # one transposed [BV, BK] state tile per (slice, key block)
    b_hs = ()
    for i_e in tl.static_range(E):
        for i_b in tl.static_range(NK):
            o_kb = i_b * BK + tl.arange(0, BK)
            m_hb = m_v[:, None] & (o_kb < K)[None, :]
            if SAFE_LOAD:
                # no token axis to pad here: clamp the ragged lanes so the pre-loop load stays in-bounds
                p_h = tl.minimum(o_kb, K - 1)[None, :] * V + tl.minimum(o_v, V - 1)[:, None]
            else:
                p_h = o_kb[None, :] * V + o_v[:, None]
            if USE_INITIAL_STATE:
                b_s = safe_load(h0 + (i_nh * E + i_e) * K*V + p_h, m_hb, SAFE_LOAD).to(tl.float32)
            else:
                b_s = tl.zeros([BV, BK], dtype=tl.float32)
            b_hs = b_hs + (b_s,)

    for i_t in range(NT):
        o_t = i_t * BT + o_i
        m_t = o_t < T
        m_vt = m_v[:, None] & m_t[None, :]
        p_vt = (bos + o_t[None, :]) * H*V + i_h * V + o_v[:, None]
        p_At = (bos + o_t[None, :]) * H*BT + i_h * BT + o_i[:, None]
        p_e = (bos + o_t) * H*E + i_h * E
        p_last = (bos + tl.minimum(i_t * BT + BT, T) - 1) * H*E + i_h * E
        b_beta = safe_load(beta + (bos + o_t) * H + i_h, m_t, SAFE_LOAD).to(tl.float32)
        # [BV, BT]
        b_u = b_beta[None, :] * safe_load(v + p_vt, m_vt, SAFE_LOAD).to(tl.float32)
        if STORE_OUTPUT:
            b_o = tl.zeros([BV, BT], dtype=tl.float32)

        # u = (I + A)^-1 (beta * v - sum_e (beta * k2_e * exp(g_e)) * (k @ S_e)),
        # o = scale * sum_e (q2_e * exp(g_e)) * (q @ S_e): one key block at a time
        for i_b in tl.static_range(NK):
            o_kb = i_b * BK + tl.arange(0, BK)
            m_kb = o_kb < K
            p_qk = (bos + o_t[:, None]) * H*K + i_h * K + o_kb[None, :]
            p_kt = (bos + o_t[None, :]) * H*K + i_h * K + o_kb[:, None]
            b_k = safe_load(k + p_qk, m_t[:, None] & m_kb[None, :], SAFE_LOAD)
            b_kt = safe_load(k + p_kt, m_kb[:, None] & m_t[None, :], SAFE_LOAD)
            if STORE_OUTPUT:
                b_qt = safe_load(q + p_kt, m_kb[:, None] & m_t[None, :], SAFE_LOAD)
            for i_e in tl.static_range(E):
                b_h = b_hs[i_e * NK + i_b].to(b_k.dtype)
                if SAVE_STATES:
                    p_h = o_kb[None, :] * V + o_v[:, None]
                    tl.store(h + (((boh + i_t) * H + i_h) * E + i_e) * K*V + p_h,
                             b_h.to(h.dtype.element_ty), mask=m_v[:, None] & m_kb[None, :])
                b_k2 = safe_load(k2 + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
                b_g = safe_load(g + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
                b_u -= (b_beta * b_k2 * exp(b_g))[None, :] * tl.dot(b_h, b_kt)
                if STORE_OUTPUT:
                    b_q2 = safe_load(q2 + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
                    b_o += (b_q2 * exp(b_g))[None, :] * tl.dot(b_h, b_qt)
        b_u = tl.dot(b_u.to(b_k.dtype), safe_load(Ai + p_At, m_t[None, :], SAFE_LOAD))
        if SAVE_STATES:
            tl.store(v_new + p_vt, b_u.to(v_new.dtype.element_ty), mask=m_vt)
        if STORE_OUTPUT:
            b_o = b_o * scale + tl.dot(b_u.to(b_k.dtype), safe_load(Aqk + p_At, m_t[None, :], SAFE_LOAD).to(b_k.dtype))
            tl.store(o + p_vt, b_o.to(o.dtype.element_ty), mask=m_vt)

        # S_e <- exp(g_last_e) * S_e + k^T @ (k2_e * exp(g_last_e - g_e) * u), per key block
        b_new = ()
        for i_e in tl.static_range(E):
            b_k2 = safe_load(k2 + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
            b_g = safe_load(g + p_e + i_e, m_t, SAFE_LOAD).to(tl.float32)
            b_g_last = tl.load(g + p_last + i_e).to(tl.float32)
            b_w = ((b_k2 * exp(b_g_last - b_g))[None, :] * b_u).to(b_k.dtype)
            for i_b in tl.static_range(NK):
                o_kb = i_b * BK + tl.arange(0, BK)
                m_kb = o_kb < K
                p_qk = (bos + o_t[:, None]) * H*K + i_h * K + o_kb[None, :]
                b_k = safe_load(k + p_qk, m_t[:, None] & m_kb[None, :], SAFE_LOAD)
                b_new = b_new + (b_hs[i_e * NK + i_b] * exp(b_g_last) + tl.dot(b_w, b_k),)
        b_hs = b_new

    if STORE_FINAL_STATE:
        for i_e in tl.static_range(E):
            for i_b in tl.static_range(NK):
                o_kb = i_b * BK + tl.arange(0, BK)
                p_h = o_kb[None, :] * V + o_v[:, None]
                tl.store(ht + (i_nh * E + i_e) * K*V + p_h,
                         b_hs[i_e * NK + i_b].to(ht.dtype.element_ty),
                         mask=m_v[:, None] & (o_kb < K)[None, :])


@register(chunk_triadic_gdn_fwd_h, backend=TritonAscendBackend)
def chunk_triadic_gdn_fwd_h_npu(
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    Ai: torch.Tensor,
    q: torch.Tensor | None = None,
    q2: torch.Tensor | None = None,
    Aqk: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    save_states: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    """
    Runs the chunk recurrence. Computes the output when `q` is given,
    and returns the chunk-start states `h` with the new values `v_new` when `save_states` is set.
    """
    B, T, H, K, V, E = *k.shape, v.shape[-1], k2.shape[-1]
    BT = chunk_size

    # on 950, pad ragged sequences to whole chunks so the kernels run the aligned path and never
    # form an out-of-allocation row address (see _tail_pad_indices)
    restore = None
    if is_ascend_950 and cu_seqlens is None:
        pad_info = _tail_pad_indices(T, BT, k.device)
        if pad_info is not None:
            gather, valid, restore, T = pad_info
            k = k.index_select(1, gather)
            v = v.index_select(1, gather)
            g = g.index_select(1, gather)
            Ai = Ai.index_select(1, gather)
            beta = beta.index_select(1, gather)
            k2 = k2.index_select(1, gather)
            q = q.index_select(1, gather) if q is not None else None
            q2 = q2.index_select(1, gather) if q2 is not None else None
            Aqk = Aqk.index_select(1, gather) if Aqk is not None else None
            beta[:, ~valid] = 0
            k2[:, ~valid] = 0
            k[:, ~valid] = 0
            v[:, ~valid] = 0
            Ai[:, ~valid] = 0
            if Aqk is not None:
                Aqk[:, ~valid] = 0
            if q2 is not None:
                q2[:, ~valid] = 0
    elif is_ascend_950 and not torch.npu.is_current_stream_capturing():
        pad_info = _varlen_pad_indices(tuple(cu_seqlens.cpu().tolist()), BT, k.device)
        if pad_info is not None:
            gather, valid, restore, cu_seqlens = pad_info
            # every new_empty(B, T, ...) below must follow the padded length
            T = int(cu_seqlens[-1])
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
            k = k.index_select(1, gather)
            v = v.index_select(1, gather)
            g = g.index_select(1, gather)
            Ai = Ai.index_select(1, gather)
            beta = beta.index_select(1, gather)
            k2 = k2.index_select(1, gather)
            q = q.index_select(1, gather) if q is not None else None
            q2 = q2.index_select(1, gather) if q2 is not None else None
            Aqk = Aqk.index_select(1, gather) if Aqk is not None else None
            beta[:, ~valid] = 0
            k2[:, ~valid] = 0
            k[:, ~valid] = 0
            v[:, ~valid] = 0
            Ai[:, ~valid] = 0
            if Aqk is not None:
                Aqk[:, ~valid] = 0
            if q2 is not None:
                q2[:, ~valid] = 0

    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    varlen = cu_seqlens is not None

    o = torch.empty_like(v) if q is not None else None
    h = k.new_empty(B, NT, H, E, K, V) if save_states else None
    v_new = torch.empty_like(v) if save_states else None
    final_state = k.new_empty(N, H, E, K, V, dtype=torch.float32) if output_final_state else None

    BV, num_warps = get_state_block_size(K, E)
    BK, NK, BV = select_state_tiles(E, K, V, T, BT, varlen, BV, k.element_size())
    SAFE = is_ascend_950 and (K % BK != 0 or V % BV != 0)
    chunk_triadic_gdn_fwd_kernel_h[(triton.cdiv(V, BV), N * H)](
        q=q,
        k=k,
        v=v,
        k2=k2,
        q2=q2,
        g=g,
        beta=beta,
        Ai=Ai,
        Aqk=Aqk,
        o=o,
        v_new=v_new,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        E=E,
        BT=BT,
        BK=BK,
        NK=NK,
        BV=BV,
        SAFE_LOAD=SAFE,
        num_warps=num_warps,
        num_stages=2,
    )

    if restore is not None:
        o = o.index_select(1, restore) if o is not None else None
        v_new = v_new.index_select(1, restore) if v_new is not None else None
    return o, h, v_new, final_state
