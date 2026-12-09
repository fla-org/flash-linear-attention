# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import (
    IS_NVIDIA_BLACKWELL,
    TRITON_ABOVE_3_8_0,
    autotune_cache_kwargs,
    check_shared_mem,
    get_multiprocessor_count,
)


def _prune_bwd_dhu_dv_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    min_bv = min(config.kwargs['BV'] for config in configs)
    max_bv = max(min_bv, triton.next_power_of_2(args['V']))
    configs = [config for config in configs if config.kwargs['BV'] <= max_bv]
    use_aqk = args.get('Aqk') is not None
    if args['K'] > 64:
        if IS_NVIDIA_BLACKWELL:
            # BV=64 exceeds Blackwell register capacity for 2-slice K > 64 reverse scans
            configs = [config for config in configs if config.kwargs['BV'] <= 32]
            if not use_aqk and not TRITON_ABOVE_3_8_0:
                # inline K@Q^T triggers a multi-warp recurrence race on Blackwell Triton < 3.8 (#945, triton#10590)
                configs = [config for config in configs if config.num_warps == 2]
    else:
        configs = [config for config in configs if config.kwargs['BV'] >= 32 or max_bv < 32]
    return configs


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_AQK': lambda args: args['Aqk'] is not None,
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in ([2, 3] if check_shared_mem('ampere') else [1])
        for BV in ([16, 32, 64] if check_shared_mem('ada') else [16, 32])
    ],
    key=['K', 'V', 'BT', 'USE_AQK', 'IS_SINGLE_WAVE'],
    prune_configs_by={'early_config_prune': _prune_bwd_dhu_dv_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_dhu_dv(
    q,
    k,
    w,
    g,
    Aqk,
    do,
    dht,
    dh,
    dh0,
    dv,
    scale,
    cu_seqlens,
    chunk_offsets,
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
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_SINGLE_WAVE: tl.constexpr = False,
):
    """Fuse local intra-chunk ``dv`` into the reverse state recurrence."""
    i_v, i_nh = unflatten_program_id(tl.cdiv(V, BV))
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        T = T.to(tl.int64)
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BV], dtype=tl.float32)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    w += (bos * HV + i_hv) * K
    do += (bos * HV + i_hv) * V
    dv += (bos * HV + i_hv) * V
    dh += (boh * HV + i_hv) * K * V
    if USE_G:
        g += bos * HV + i_hv
    if USE_AQK:
        Aqk += (bos * HV + i_hv) * BT
    if USE_INITIAL_STATE:
        dh0 += i_nh * K * V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_i = tl.arange(0, BT)
    m_upper = o_i[:, None] <= o_i[None, :]

    if USE_FINAL_STATE_GRADIENT:
        if STATE_V_FIRST:
            p_dht1 = dht + o_v[:, None] * K + o_k1[None, :]
            b_dh1 += tl.trans(tl.load(p_dht1, mask=m_v[:, None] & m_k1[None, :], other=0.0)).to(tl.float32)
        else:
            p_dht1 = dht + o_k1[:, None] * V + o_v[None, :]
            b_dh1 += tl.load(p_dht1, mask=m_k1[:, None] & m_v[None, :], other=0.0).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_dht2 = dht + o_v[:, None] * K + o_k2[None, :]
                b_dh2 += tl.trans(tl.load(p_dht2, mask=m_v[:, None] & m_k2[None, :], other=0.0)).to(tl.float32)
            else:
                p_dht2 = dht + o_k2[:, None] * V + o_v[None, :]
                b_dh2 += tl.load(p_dht2, mask=m_k2[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t_int64 * BT + o_i
        m_t = o_t < T
        m_tv = m_t[:, None] & m_v[None, :]

        if STATE_V_FIRST:
            p_dh1 = dh + i_t_int64 * HV * K * V + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_dh1, tl.trans(b_dh1.to(p_dh1.dtype.element_ty)), mask=m_v[:, None] & m_k1[None, :])
        else:
            p_dh1 = dh + i_t_int64 * HV * K * V + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            if STATE_V_FIRST:
                p_dh2 = dh + i_t_int64 * HV * K * V + o_v[:, None] * K + o_k2[None, :]
                tl.store(p_dh2, tl.trans(b_dh2.to(p_dh2.dtype.element_ty)), mask=m_v[:, None] & m_k2[None, :])
            else:
                p_dh2 = dh + i_t_int64 * HV * K * V + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])

        last_idx = min((i_t_int64 + 1) * BT, T) - 1
        p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        if USE_G:
            bg_last = tl.load(g + last_idx * HV).to(tl.float32)
            b_g = tl.load(g + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
            bg_last_exp = exp2(bg_last)
            b_g_exp = exp2(b_g)

        if USE_AQK:
            p_k1 = k + o_t[:, None] * (H * K) + o_k1[None, :]
            b_k1 = tl.load(p_k1, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            b_dv = tl.dot(b_k1, b_dh1.to(b_k1.dtype))
            if K > 64:
                p_k2 = k + o_t[:, None] * (H * K) + o_k2[None, :]
                b_k2 = tl.load(p_k2, mask=m_t[:, None] & m_k2[None, :], other=0.0)
                b_dv = tl.dot(b_k2, b_dh2.to(b_k2.dtype), b_dv)
            if USE_G:
                b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0.0)[:, None]
            # load row-major Aqk and transpose in registers so global reads stay coalesced
            b_Aqk = tl.load(Aqk + o_t[:, None] * (HV * BT) + o_i[None, :], mask=m_t[:, None], other=0.0)
            b_dv = tl.dot(tl.trans(b_Aqk).to(b_do.dtype), b_do, b_dv)

            p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
            b_dv_neg = -b_dv.to(w.dtype.element_ty)

            p_q1 = q + o_k1[:, None] + o_t[None, :] * (H * K)
            p_w1 = w + o_k1[:, None] + o_t[None, :] * (HV * K)
            b_q1 = tl.load(p_q1, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            b_w1 = tl.load(p_w1, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh1 *= bg_last_exp
                b_q1 = b_q1 * b_g_exp[None, :]
            b_dh1 = tl.dot(b_q1, b_do.to(b_q1.dtype)) * scale + tl.dot(b_w1, b_dv_neg, b_dh1)
            if K > 64:
                p_q2 = q + o_k2[:, None] + o_t[None, :] * (H * K)
                p_w2 = w + o_k2[:, None] + o_t[None, :] * (HV * K)
                b_q2 = tl.load(p_q2, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_w2 = tl.load(p_w2, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                if USE_G:
                    b_dh2 *= bg_last_exp
                    b_q2 = b_q2 * b_g_exp[None, :]
                b_dh2 = tl.dot(b_q2, b_do.to(b_q2.dtype)) * scale + tl.dot(b_w2, b_dv_neg, b_dh2)
        else:
            p_k1 = k + o_t[:, None] * (H * K) + o_k1[None, :]
            p_q1 = q + o_k1[:, None] + o_t[None, :] * (H * K)
            b_k1 = tl.load(p_k1, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            b_q1 = tl.load(p_q1, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            b_dv = tl.dot(b_k1, b_dh1.to(b_k1.dtype))
            b_A = tl.dot(b_k1, b_q1)
            if USE_G:
                b_do_g = b_do * (b_g_exp * scale)[:, None]
                b_dh1 = tl.dot(b_q1.to(tl.float32), b_do_g, b_dh1 * bg_last_exp)
            else:
                b_dh1 = tl.dot(b_q1, b_do.to(b_q1.dtype)) * scale + b_dh1

            if K > 64:
                p_k2 = k + o_t[:, None] * (H * K) + o_k2[None, :]
                p_q2 = q + o_k2[:, None] + o_t[None, :] * (H * K)
                b_k2 = tl.load(p_k2, mask=m_t[:, None] & m_k2[None, :], other=0.0)
                b_q2 = tl.load(p_q2, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_dv = tl.dot(b_k2, b_dh2.to(b_k2.dtype), b_dv)
                b_A = tl.dot(b_k2, b_q2, b_A)
                if USE_G:
                    b_dh2 = tl.dot(b_q2.to(tl.float32), b_do_g, b_dh2 * bg_last_exp)
                else:
                    b_dh2 = tl.dot(b_q2, b_do.to(b_q2.dtype)) * scale + b_dh2

            m_A = m_upper & (m_t[:, None] & m_t[None, :])
            if USE_G:
                b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0.0)[:, None]
                b_A = tl.where(m_A, b_A * exp2(tl.where(m_A, b_g[None, :] - b_g[:, None], 0.0)) * scale, 0.0)
            else:
                b_A = tl.where(m_A, b_A * scale, 0.0)
            b_dv = tl.dot(b_A.to(b_do.dtype), b_do, b_dv)

            p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
            tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
            b_dv_neg = -b_dv.to(w.dtype.element_ty)

            p_w1 = w + o_k1[:, None] + o_t[None, :] * (HV * K)
            b_w1 = tl.load(p_w1, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            b_dh1 = tl.dot(b_w1, b_dv_neg, b_dh1)
            if K > 64:
                p_w2 = w + o_k2[:, None] + o_t[None, :] * (HV * K)
                b_w2 = tl.load(p_w2, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_dh2 = tl.dot(b_w2, b_dv_neg, b_dh2)

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_dh0 = dh0 + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_dh0, tl.trans(b_dh1.to(p_dh0.dtype.element_ty)), mask=m_v[:, None] & m_k1[None, :])
        else:
            p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            if STATE_V_FIRST:
                p_dh0 = dh0 + o_v[:, None] * K + o_k2[None, :]
                tl.store(p_dh0, tl.trans(b_dh2.to(p_dh0.dtype.element_ty)), mask=m_v[:, None] & m_k2[None, :])
            else:
                p_dh0 = dh0 + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_dh0, b_dh2.to(p_dh0.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])


def chunk_gated_delta_rule_bwd_dhu_dv(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    g: torch.Tensor | None = None,
    Aqk: torch.Tensor | None = None,
    scale: float | None = None,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    B, T, H, K = q.shape
    assert K <= 128, f"chunk_gated_delta_rule_bwd_dhu_dv only supports K <= 128, got {K}"
    HV, V = do.shape[2], do.shape[-1]
    BT = chunk_size
    if scale is None:
        scale = K ** -0.5
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    dh_shape = (B, NT, HV, V, K) if state_v_first else (B, NT, HV, K, V)
    dh = q.new_empty(dh_shape)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dv = torch.empty_like(do)

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * HV,)

    chunk_gated_delta_rule_bwd_kernel_dhu_dv[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        Aqk=Aqk,
        do=do,
        dht=dht,
        dh=dh,
        dh0=dh0,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        IS_SINGLE_WAVE=triton.cdiv(V, 32) * N * HV <= get_multiprocessor_count(q.device.index),
    )
    return dh, dh0, dv
