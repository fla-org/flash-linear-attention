# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Triadic GDN chunk forward adapted for triton-ascend on Ascend NPU.

Two adaptations over the base kernels:

* ``safe_load`` replaces masked loads whose lanes may point past the tensor
  allocation; the post2 predicated-load path drops ``other=0`` there.
* The state kernel streams K in blocks of ``BK`` (as the intra kernel does)
  instead of loading whole ``[BT, K]`` operand tiles: the state is kept as
  ``E * NK`` ``[BV, BK]`` tiles and the products accumulate over blocks, so the
  per-step working set no longer scales with the full head dim.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.triadic_gdn.chunk_fwd import chunk_triadic_gdn_fwd_h, get_state_block_size
from fla.ops.utils import prepare_chunk_offsets
from fla.ops.utils.op import exp
from fla.utils import input_guard, is_ascend_950


@triton.jit
def safe_load(ptr, mask, SAFE: tl.constexpr):
    """Masked load whose masked lanes may point past the tensor allocation.

    The Ascend 950 triton-ascend post2 chain drops the ``other=0`` replacement on the
    predicated load path when the masked lanes' addresses lie outside the allocation,
    so freed-memory garbage flows into the result. An unmasked load followed by an
    explicit select is unaffected. Every other target and aligned launches keep the
    original masked load.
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
@input_guard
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
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    BV, num_warps = get_state_block_size(K, E)
    # stream K in blocks of at most 64, as the intra kernel does
    BK = max(16, min(64, triton.next_power_of_2(K)))
    NK = triton.cdiv(K, BK)
    SAFE_LOAD = is_ascend_950 and (cu_seqlens is not None or T % BT != 0 or K % BK != 0 or V % BV != 0)

    o = torch.empty_like(v) if q is not None else None
    h = k.new_empty(B, NT, H, E, K, V) if save_states else None
    v_new = torch.empty_like(v) if save_states else None
    final_state = k.new_empty(N, H, E, K, V, dtype=torch.float32) if output_final_state else None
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
        SAFE_LOAD=SAFE_LOAD,
        num_warps=num_warps,
        # the pipelined chunk loop multi-buffers the [BT, BK] operands past the UB budget
        num_stages=1,
    )
    return o, h, v_new, final_state
