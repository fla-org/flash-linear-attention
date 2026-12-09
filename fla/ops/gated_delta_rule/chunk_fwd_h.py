# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import (
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    TRITON_ABOVE_3_8_0,
    autotune_cache_kwargs,
    check_shared_mem,
    get_multiprocessor_count,
)

# Triton < 3.8 has a Blackwell tl.dot recurrence race in forward state scans (#945, triton#10590).
NUM_WARPS = (
    [2] if IS_NVIDIA_BLACKWELL and not TRITON_ABOVE_3_8_0 else ([2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8])
)


def _prune_fwd_aqk_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    min_bk = min(config.kwargs['BK'] for config in configs)
    max_bk = max(min_bk, triton.next_power_of_2(args['K']))
    return [config for config in configs if config.kwargs['BK'] <= max_bk]


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK in ([64, 128] if check_shared_mem('ampere') else [32, 64])
        for num_warps in [2, 4]
        for num_stages in ([2, 3] if check_shared_mem('ampere') else [1])
    ],
    key=['K', 'BT'],
    prune_configs_by={'early_config_prune': _prune_fwd_aqk_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kernel_aqk(
    q,
    k,
    g,
    Aqk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Compute causal intra-chunk attention weights ``Aqk = tril(Q K^T * exp2(g_i - g_j) * scale)``."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        T = T.to(tl.int64)
        bos, eos = i_b * T, i_b * T + T

    o_i = tl.arange(0, BT)
    o_t = i_t * BT + o_i
    m_t = o_t < T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    Aqk += (bos * HV + i_hv) * BT
    if USE_G:
        g += bos * HV + i_hv

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_k = tl.load(k + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_A = tl.dot(b_q, b_k, b_A)

    m_A = (o_i[:, None] >= o_i[None, :]) & (m_t[:, None] & m_t[None, :])
    if USE_G:
        b_g = tl.load(g + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
        b_A = tl.where(m_A, b_A * exp2(tl.where(m_A, b_g[:, None] - b_g[None, :], 0.0)) * scale, 0.0)
    else:
        b_A = tl.where(m_A, b_A * scale, 0.0)
    tl.store(Aqk + o_t[:, None] * (HV * BT) + o_i[None, :], b_A.to(Aqk.dtype.element_ty), mask=m_t[:, None])


def chunk_gated_delta_rule_fwd_aqk(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor | None,
    HV: int,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    use_graph: bool = False,
) -> torch.Tensor:
    B, T, H, K = q.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    Aqk = torch.empty(B, T, HV, BT, device=q.device, dtype=q.dtype)
    if NT == 0:
        return Aqk
    chunk_gated_delta_rule_fwd_kernel_aqk[(NT, B * HV)](
        q=q,
        k=k,
        g=g,
        Aqk=Aqk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        USE_GRAPH=use_graph,
    )
    return Aqk


def _prune_fwd_h_o_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    min_bv = min(config.kwargs['BV'] for config in configs)
    max_bv = max(min_bv, triton.next_power_of_2(args['V']))
    configs = [config for config in configs if config.kwargs['BV'] <= max_bv]
    if args['K'] > 64:
        # BV=64 exceeds register capacity for 2-slice K > 64 scans (especially at 2 warps on Blackwell)
        if IS_NVIDIA_BLACKWELL and not TRITON_ABOVE_3_8_0:
            configs = [config for config in configs if config.kwargs['BV'] <= 32]
    else:
        configs = [config for config in configs if config.kwargs['BV'] >= 32 or max_bv < 32]
    return configs


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_AQK': lambda args: args['Aqk'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in NUM_WARPS
        for num_stages in ([2, 3, 4] if check_shared_mem('ampere') else [1])
        for BV in ([16, 32, 64] if check_shared_mem('ada') else [16, 32])
        if not (BV == 16 and num_stages > 3)
        if not (BV == 64 and num_stages > 3)
    ],
    key=['K', 'V', 'BT', 'USE_AQK', 'IS_SINGLE_WAVE'],
    prune_configs_by={'early_config_prune': _prune_fwd_h_o_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kernel_h_o(
    q,
    k,
    w,
    u,
    g,
    Aqk,
    h0,
    o,
    ht,
    scale,
    cu_seqlens,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_AQK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_SINGLE_WAVE: tl.constexpr = False,
):
    """Fuse inter-chunk state propagation and output projection across ``[64, BV]`` value slabs."""
    i_v, i_nh = unflatten_program_id(tl.cdiv(V, BV))
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        T = T.to(tl.int64)
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    o += (bos * HV + i_hv) * V
    if USE_G:
        g += bos * HV + i_hv
    if USE_AQK:
        Aqk += (bos * HV + i_hv) * BT
    if USE_INITIAL_STATE:
        h0 += i_nh * K * V
    if STORE_FINAL_STATE:
        ht += i_nh * K * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_i = tl.arange(0, BT)
    m_causal = o_i[:, None] >= o_i[None, :]

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
            b_h1 += tl.trans(tl.load(p_h0_1, mask=m_v[:, None] & m_k1[None, :], other=0.0)).to(tl.float32)
        else:
            p_h0_1 = h0 + o_k1[:, None] * V + o_v[None, :]
            b_h1 += tl.load(p_h0_1, mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
                b_h2 += tl.trans(tl.load(p_h0_2, mask=m_v[:, None] & m_k2[None, :], other=0.0)).to(tl.float32)
            else:
                p_h0_2 = h0 + o_k2[:, None] * V + o_v[None, :]
                b_h2 += tl.load(p_h0_2, mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t_int64 * BT + o_i
        m_t = o_t < T
        m_tv = m_t[:, None] & m_v[None, :]
        last_idx = min((i_t_int64 + 1) * BT, T) - 1

        p_w1 = w + o_t[:, None] * (HV * K) + o_k1[None, :]
        b_w1 = tl.load(p_w1, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w1, b_h1.to(b_w1.dtype))
        if K > 64:
            p_w2 = w + o_t[:, None] * (HV * K) + o_k2[None, :]
            b_w2 = tl.load(p_w2, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v = tl.dot(b_w2, b_h2.to(b_w2.dtype), b_v)
        p_u = u + o_t[:, None] * (HV * V) + o_v[None, :]
        b_v = tl.load(p_u, mask=m_tv, other=0.0) - b_v

        b_v_out = b_v.to(u.dtype.element_ty)
        if USE_G:
            b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
            b_g = tl.load(g + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
            b_v_state = (b_v * tl.where(m_t, exp2(b_g_last - b_g), 0.0)[:, None]).to(k.dtype.element_ty)
            b_g_last_exp = exp2(b_g_last)
        else:
            b_v_state = b_v.to(k.dtype.element_ty)

        # interleave output projection and in-place state update per K-slice to keep q/k live windows short
        p_q1 = q + o_t[:, None] * (H * K) + o_k1[None, :]
        p_k1 = k + o_k1[:, None] + o_t[None, :] * (H * K)
        b_q1 = tl.load(p_q1, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_o = tl.dot(b_q1, b_h1.to(b_q1.dtype))
        b_k1 = tl.load(p_k1, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        if not USE_AQK:
            b_A = tl.dot(b_q1, b_k1)
        if USE_G:
            b_h1 *= b_g_last_exp
        b_h1 = tl.dot(b_k1, b_v_state, b_h1)

        if K > 64:
            p_q2 = q + o_t[:, None] * (H * K) + o_k2[None, :]
            p_k2 = k + o_k2[:, None] + o_t[None, :] * (H * K)
            b_q2 = tl.load(p_q2, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_o = tl.dot(b_q2, b_h2.to(b_q2.dtype), b_o)
            b_k2 = tl.load(p_k2, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            if not USE_AQK:
                b_A = tl.dot(b_q2, b_k2, b_A)
            if USE_G:
                b_h2 *= b_g_last_exp
            b_h2 = tl.dot(b_k2, b_v_state, b_h2)

        if USE_AQK:
            if USE_G:
                b_o = b_o * (exp2(b_g) * scale)[:, None]
            else:
                b_o = b_o * scale
            b_Aqk = tl.load(Aqk + o_t[:, None] * (HV * BT) + o_i[None, :], mask=m_t[:, None], other=0.0)
            b_o = tl.dot(b_Aqk.to(b_v_out.dtype), b_v_out, b_o)
        else:
            m_A = m_causal & (m_t[:, None] & m_t[None, :])
            if USE_G:
                b_o = b_o * exp2(b_g)[:, None]
                b_A = tl.where(m_A, b_A * exp2(tl.where(m_A, b_g[:, None] - b_g[None, :], 0.0)), 0.0)
            else:
                b_A = tl.where(m_A, b_A, 0.0)
            b_o = tl.dot(b_A.to(b_v_out.dtype), b_v_out, b_o) * scale

        p_o = o + o_t[:, None] * (HV * V) + o_v[None, :]
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_ht, tl.trans(b_h1.to(p_ht.dtype.element_ty)), mask=m_v[:, None] & m_k1[None, :])
        else:
            p_ht = ht + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            if STATE_V_FIRST:
                p_ht = ht + o_v[:, None] * K + o_k2[None, :]
                tl.store(p_ht, tl.trans(b_h2.to(p_ht.dtype.element_ty)), mask=m_v[:, None] & m_k2[None, :])
            else:
                p_ht = ht + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])


def chunk_gated_delta_rule_fwd_h_o(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    Aqk: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, H, K = q.shape
    assert K <= 128, f"chunk_gated_delta_rule_fwd_h_o only supports K <= 128, got {K}"
    HV, V = u.shape[2], u.shape[-1]
    if scale is None:
        scale = K ** -0.5
    N = B if cu_seqlens is None else len(cu_seqlens) - 1

    o = torch.zeros_like(u) if cu_seqlens is not None else torch.empty_like(u)
    final_state = (
        q.new_zeros((N, HV, V, K) if state_v_first else (N, HV, K, V), dtype=torch.float32)
        if output_final_state else None
    )

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * HV,)

    chunk_gated_delta_rule_fwd_kernel_h_o[grid](
        q=q,
        k=k,
        w=w,
        u=u,
        g=g,
        Aqk=Aqk,
        h0=initial_state,
        o=o,
        ht=final_state,
        scale=scale,
        cu_seqlens=cu_seqlens,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=chunk_size,
        STATE_V_FIRST=state_v_first,
        IS_SINGLE_WAVE=triton.cdiv(V, 32) * N * HV <= get_multiprocessor_count(q.device.index),
    )
    return o, final_state
