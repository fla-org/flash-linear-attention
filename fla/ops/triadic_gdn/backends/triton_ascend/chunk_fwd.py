# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Triadic GDN chunk forward adapted for triton-ascend on Ascend NPU.

Two adaptations over the base kernels:

* ``safe_load`` replaces masked loads whose lanes may point past the tensor
  allocation; the post2 predicated-load path drops ``other=0`` there, so ragged
  launches load clamped addresses unmasked and select on the predicate.
* The state kernel streams K in blocks of ``BK`` (as the intra kernel does)
  instead of loading whole ``[BT, K]`` operand tiles: the state is kept as
  ``E * NK`` ``[BV, BK]`` tiles and the products accumulate over blocks, so the
  per-step working set no longer scales with the full head dim.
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

# peak live bytes of the chunk state kernels, read off the kernel source: the
# E*NK [BV, BK] fp32 state tiles carried across the chunk loop plus their fp16
# dot-operand copies (together the carry factor), the [BT, BK] k/k_t/q_t operand
# tiles and the [BT, BT] Ai/Aqk tiles in the input dtype, the two [BV, BT] fp32
# accumulators, and the safe_load select masks on ragged launches.
# The carry factor and the over-admit budget were solved from bishengir's own
# "requires" lines on this kernel: the E8/E16 failure pair brackets the carry,
# and known-good and known-bad tile configs bracket the budget.
STATE_CARRY = 1.52
# masked (varlen / tail-chunk / ragged) launches are fatter than the analytical
# peak, so they take the tighter budget -- kda's _WY_SAFETY/_WY_SAFETY_MASKED
# (0.90/0.60) applies the same ratio to the over-admit factors.
STATE_OVERADMIT = 1.47
STATE_OVERADMIT_MASKED = 0.98


def _state_live_bytes(E, nk, bk, bv, BT, dtype_size, safe, clamped):
    # the E*NK [BV, BK] fp32 state tiles plus their dot-operand copies
    live = STATE_CARRY * 4 * E * nk * bv * bk
    # b_k/b_kt/b_qt operand tiles and the Ai/Aqk tiles, in the input dtype
    live += (3 * BT * bk + 2 * BT * BT) * dtype_size
    # b_u/b_o [BV, BT] fp32 accumulators
    live += 8 * bv * BT
    # one k2/g/q2 row vector
    live += 3 * BT * bk
    if safe:
        # safe_load select masks
        live += 3 * BT * bk
    if clamped:
        # the row clamp breaks address contiguity, so the token-axis pointer
        # tiles materialize element-wise: the bishengir "requires" deltas on
        # this kernel measured (2 + NK) * BT * BK int64 lanes, plus headroom
        live += (4 + nk) * BT * bk * 8
    return live


def select_state_tiles(E: int, K: int, V: int, T: int, BT: int, varlen: bool, base_bv: int, dtype_size: int, clamped: bool) -> tuple[int, int, int]:
    """(BK, NK, BV) for the chunk state kernels, by joint enumeration.

    Every (BK, BV) power-of-two pair is judged by the modeled peak live set
    against the device UB budget, and the feasible pair with the fewest
    key-block * value-block launches, then the largest area, wins -- the
    _select_wy_tiles pattern from the kda backend. The base kernel's tile
    choices come out of the same rule wherever they fit, and K is only blocked
    when the budget demands it.
    """
    masked = varlen or T % BT != 0 or K % triton.next_power_of_2(K) != 0 or V % base_bv != 0
    cap = get_ub_manager().ub_capacity_bytes * (STATE_OVERADMIT_MASKED if masked else STATE_OVERADMIT)
    bk_lim = max(16, triton.next_power_of_2(K))
    bv_lim = min(base_bv, triton.next_power_of_2(V))
    best = None
    bk = 16
    while bk <= bk_lim:
        nk = triton.cdiv(K, bk)
        ragged_k = K % bk != 0
        bv = 16
        while bv <= bv_lim:
            safe = varlen or T % BT != 0 or ragged_k or V % bv != 0
            if _state_live_bytes(E, nk, bk, bv, BT, dtype_size, safe, clamped) <= cap:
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

    The pad rows repeat the last token, following the chunk_delta_h varlen
    padding pattern: the chunk-local gate cumsum keeps accumulating the last
    real value, so the chunk-end decay stays the true one, while the callers
    zero the pad rows of beta/k2/q2 whose contributions are then exactly zero.
    Kernels launched on the padded sequence see aligned chunks and never form
    a ragged tail row.
    """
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
    """Indices padding each varlen sequence to a chunk multiple, or None.

    Same layout as ``_tail_pad_indices``: pad rows repeat each sequence's last
    token, the callers zero the beta/k2/q2 pad rows, and the padded cu_seqlens
    replaces the original so every kernel sees aligned chunks only.
    """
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
def clamp_rows(rows, n):
    """int32 clamp of token/column offsets for safe_load addressing.

    ``clamp_token_rows`` widens to int64, and int64 vector arithmetic in the
    pointer expressions inflates the bishengir UB requirement past the budget
    these kernels are tuned for; the base stays int64, offsets stay int32
    (the ``add_token_rows`` layout).
    """
    return tl.minimum(rows, tl.cast(n, tl.int32) - 1)


@triton.jit
def safe_load(ptr, mask, SAFE: tl.constexpr):
    """Masked load whose masked lanes may point past the tensor allocation.

    The Ascend 950 triton-ascend post2 chain drops the ``other=0`` replacement on the
    predicated load path when the masked lanes' addresses lie outside the allocation,
    so freed-memory garbage flows into the result. An unmasked load followed by an
    explicit select is unaffected: callers clamp tail token rows onto real elements
    (``clamp_rows``) so the multi-MiB row overrun never issues, ragged columns only
    read into the next token's row and stay in the allocation, and the select drops
    whatever the predicate excludes. Every other target and aligned launches keep
    the original masked load.
    """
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
    BT_MAIN: tl.constexpr,
    CHUNK_RANGE: tl.constexpr,
    CLAMP: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_STATES: tl.constexpr,
    STORE_OUTPUT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_LOAD: tl.constexpr,
):
    """
    Runs the chunk recurrence for one value block of one head, keeping the value block
    of all `E` slices in registers as `E * NK` `[BV, BK]` tiles.

    Writes the output when `o` is given, and the chunk-start states `h` with the new
    values `v_new` when `h` is given. Every tile is transposed so that the narrow value
    block is the M dimension of each `tl.dot`; the K dimension is streamed in `NK`
    blocks whose partial products accumulate into the `[BV, BT]` results.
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
        # h is laid out in BT_MAIN chunks regardless of the launch's BT
        boh = i_n * tl.cdiv(T, BT_MAIN)

    o_i = tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V

    # one transposed [BV, BK] state tile per (slice, key block)
    b_hs = ()
    for i_e in tl.static_range(E):
        for i_b in tl.static_range(NK):
            o_kb = i_b * BK + tl.arange(0, BK)
            m_hb = m_v[:, None] & (o_kb < K)[None, :]
            p_h = o_kb[None, :] * V + o_v[:, None]
            if USE_INITIAL_STATE:
                b_s = safe_load(h0 + (i_nh * E + i_e) * K*V + p_h, m_hb, SAFE_LOAD).to(tl.float32)
            else:
                b_s = tl.zeros([BV, BK], dtype=tl.float32)
            b_hs = b_hs + (b_s,)

    # full chunks run unclamped at BT_MAIN (every row valid); the tail launch
    # resumes at the main launch's boundary with a narrower BT -- BT divides
    # BT_MAIN, so the chunk numbering and the stored A columns stay aligned,
    # and the small tail tiles carry the clamp materialization the budget
    # cannot fit at BT_MAIN
    if CHUNK_RANGE == 1:
        lo, hi = 0, T // BT_MAIN
    else:
        base = (T // BT_MAIN) * BT_MAIN
        lo, hi = base // BT, NT
    for i_t in range(lo, hi):
        o_t = i_t * BT + o_i
        m_t = o_t < T
        if CLAMP:
            # tail-launch safety: point tail rows at a real token so the row
            # pointer never leaves the tensor; the select still drops the value
            o_t = clamp_rows(o_t, T)
        m_vt = m_v[:, None] & m_t[None, :]
        p_vt = (bos + o_t[None, :]) * H*V + i_h * V + o_v[:, None]
        # A columns are stored relative to the BT_MAIN chunk start; a narrower
        # tail BT spans several of them inside one stored chunk
        a0 = (i_t * BT) % BT_MAIN
        p_At = (bos + o_t[None, :]) * H*BT_MAIN + i_h * BT_MAIN + (a0 + o_i)[:, None]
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
                    # chunk-start states live at BT_MAIN boundaries only; a
                    # narrower tail BT writes the boundary chunk's state from
                    # its first sub-chunk, not the later ones
                    if i_t * BT % BT_MAIN == 0:
                        p_h = o_kb[None, :] * V + o_v[:, None]
                        tl.store(h + (((boh + i_t * BT // BT_MAIN) * H + i_h) * E + i_e) * K*V + p_h,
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

    # on 950 ragged launches, pad the sequence to a chunk multiple instead of
    # forming a ragged tail chunk: the kernels then run the aligned path and no
    # out-of-allocation row address is ever formed (see _tail_pad_indices)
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
    # after padding every sequence is a whole number of chunks, so the tail
    # launch only exists for the unpadded stream-capturing corner case
    need_tail = T % BT != 0

    o = torch.empty_like(v) if q is not None else None
    h = k.new_empty(B, NT, H, E, K, V) if save_states else None
    v_new = torch.empty_like(v) if save_states else None
    final_state = k.new_empty(N, H, E, K, V, dtype=torch.float32) if output_final_state else None

    # main launch: the full chunks only, every row valid, so no row clamp and
    # no tail-row overrun exists at all; the column raggedness that remains
    # reads into the next token's row and stays inside the tensor
    BV, num_warps = get_state_block_size(K, E)
    BK, NK, BV = select_state_tiles(E, K, V, T, BT, varlen, BV, k.element_size(), clamped=False)
    SAFE = is_ascend_950 and (K % BK != 0 or V % BV != 0)
    ht_main = k.new_empty(N, H, E, K, V, dtype=torch.float32) if need_tail else None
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
        ht=final_state if not need_tail else ht_main,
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
        BT_MAIN=BT,
        CHUNK_RANGE=1,
        CLAMP=False,
        SAFE_LOAD=SAFE,
        num_warps=num_warps,
        num_stages=2,
    )

    if need_tail:
        # tail launch: a narrower BT (dividing BT_MAIN, so the stored A tiles
        # and the chunk numbering stay aligned) carries the row clamp, whose
        # address materialization the main-tile budget cannot fit; the state
        # hands over through ht_main -> h0
        BT_TAIL = min(BT, 32)
        BV_t, num_warps_t = get_state_block_size(K, E)
        BK_t, NK_t, BV_t = select_state_tiles(E, K, V, T, BT_TAIL, varlen, BV_t, k.element_size(), clamped=True)
        SAFE_TAIL = is_ascend_950 and (varlen or T % BT_TAIL != 0 or K % BK_t != 0 or V % BV_t != 0)
        chunk_triadic_gdn_fwd_kernel_h[(triton.cdiv(V, BV_t), N * H)](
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
            h0=ht_main,
            ht=final_state,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            scale=scale,
            T=T,
            H=H,
            K=K,
            V=V,
            E=E,
            BT=BT_TAIL,
            BK=BK_t,
            NK=NK_t,
            BV=BV_t,
            BT_MAIN=BT,
            CHUNK_RANGE=2,
            CLAMP=True,
            SAFE_LOAD=SAFE_TAIL,
            num_warps=num_warps_t,
            num_stages=2,
        )
    if restore is not None:
        o = o.index_select(1, restore) if o is not None else None
        v_new = v_new.index_select(1, restore) if v_new is not None else None
    return o, h, v_new, final_state
