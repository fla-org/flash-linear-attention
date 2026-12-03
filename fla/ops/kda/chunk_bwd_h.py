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
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import IS_NVIDIA_BLACKWELL, autotune_cache_kwargs, check_shared_mem


def _prune_bwd_dhu_dv_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    single_stage = not check_shared_mem('ampere') or (
        args['K'] > 128 and args['do'].dtype == torch.float32 and not check_shared_mem('hopper')
    )
    configs = [config for config in configs if (config.num_stages == 1) == single_stage]
    if IS_NVIDIA_BLACKWELL and args['K'] > 64:
        # exclude BV=64 with >=4 warps and >=2 stages (exceeds ptxas-blackwell 255-register limit)
        configs = [
            config for config in configs
            if not (config.kwargs['BV'] == 64 and config.num_warps >= 4 and config.num_stages >= 2)
        ]
    return configs


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in ([2, 3, 1] if check_shared_mem('ampere') else [1])
        for BV in ([32, 64] if check_shared_mem('ada') else [32])
    ],
    key=['HV', 'K', 'V', 'BT', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_bwd_dhu_dv_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_bwd_kernel_dhu_dv(
    q,
    k,
    w,
    gk,
    Aqk,
    dht,
    do,
    dh0,
    dh,
    dv,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Fuse local intra-chunk ``dv = Aqk^T @ do`` into reverse inter-chunk state recurrence."""
    i_v, i_nh = unflatten_program_id(tl.cdiv(V, BV))
    i_n, i_h = i_nh // HV, i_nh % HV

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
    if K > 128:
        b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    q += (bos * HV + i_h) * K
    k += (bos * HV + i_h) * K
    w += (bos * HV + i_h) * K
    gk += (bos * HV + i_h) * K
    Aqk += (bos * HV + i_h) * BT
    do += (bos * HV + i_h) * V
    dv += (bos * HV + i_h) * V
    dh += (boh * HV + i_h) * K * V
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
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    o_i = tl.arange(0, BT)

    if USE_FINAL_STATE_GRADIENT:
        if STATE_V_FIRST:
            p_dht1 = dht + o_v[:, None] * K + o_k1[None, :]
            m_dht1 = m_v[:, None] & m_k1[None, :]
            b_dh1 += tl.trans(tl.load(p_dht1, mask=m_dht1, other=0.0)).to(tl.float32)
        else:
            p_dht1 = dht + o_k1[:, None] * V + o_v[None, :]
            m_dht1 = m_k1[:, None] & m_v[None, :]
            b_dh1 += tl.load(p_dht1, mask=m_dht1, other=0.0).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_dht2 = dht + o_v[:, None] * K + o_k2[None, :]
                m_dht2 = m_v[:, None] & m_k2[None, :]
                b_dh2 += tl.trans(tl.load(p_dht2, mask=m_dht2, other=0.0)).to(tl.float32)
            else:
                p_dht2 = dht + o_k2[:, None] * V + o_v[None, :]
                m_dht2 = m_k2[:, None] & m_v[None, :]
                b_dh2 += tl.load(p_dht2, mask=m_dht2, other=0.0).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                p_dht3 = dht + o_v[:, None] * K + o_k3[None, :]
                m_dht3 = m_v[:, None] & m_k3[None, :]
                b_dh3 += tl.trans(tl.load(p_dht3, mask=m_dht3, other=0.0)).to(tl.float32)
            else:
                p_dht3 = dht + o_k3[:, None] * V + o_v[None, :]
                m_dht3 = m_k3[:, None] & m_v[None, :]
                b_dh3 += tl.load(p_dht3, mask=m_dht3, other=0.0).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                p_dht4 = dht + o_v[:, None] * K + o_k4[None, :]
                m_dht4 = m_v[:, None] & m_k4[None, :]
                b_dh4 += tl.trans(tl.load(p_dht4, mask=m_dht4, other=0.0)).to(tl.float32)
            else:
                p_dht4 = dht + o_k4[:, None] * V + o_v[None, :]
                m_dht4 = m_k4[:, None] & m_v[None, :]
                b_dh4 += tl.load(p_dht4, mask=m_dht4, other=0.0).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t_int64 * BT + o_i
        m_t = o_t < T
        m_tv = m_t[:, None] & m_v[None, :]

        if STATE_V_FIRST:
            p_dh1 = dh + i_t_int64 * HV * K * V + o_v[:, None] * K + o_k1[None, :]
            m_dh1 = m_v[:, None] & m_k1[None, :]
            tl.store(p_dh1, tl.trans(b_dh1.to(p_dh1.dtype.element_ty)), mask=m_dh1)
        else:
            p_dh1 = dh + i_t_int64 * HV * K * V + o_k1[:, None] * V + o_v[None, :]
            m_dh1 = m_k1[:, None] & m_v[None, :]
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_dh1)
        if K > 64:
            if STATE_V_FIRST:
                p_dh2 = dh + i_t_int64 * HV * K * V + o_v[:, None] * K + o_k2[None, :]
                m_dh2 = m_v[:, None] & m_k2[None, :]
                tl.store(p_dh2, tl.trans(b_dh2.to(p_dh2.dtype.element_ty)), mask=m_dh2)
            else:
                p_dh2 = dh + i_t_int64 * HV * K * V + o_k2[:, None] * V + o_v[None, :]
                m_dh2 = m_k2[:, None] & m_v[None, :]
                tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_dh2)
        if K > 128:
            if STATE_V_FIRST:
                p_dh3 = dh + i_t_int64 * HV * K * V + o_v[:, None] * K + o_k3[None, :]
                m_dh3 = m_v[:, None] & m_k3[None, :]
                tl.store(p_dh3, tl.trans(b_dh3.to(p_dh3.dtype.element_ty)), mask=m_dh3)
            else:
                p_dh3 = dh + i_t_int64 * HV * K * V + o_k3[:, None] * V + o_v[None, :]
                m_dh3 = m_k3[:, None] & m_v[None, :]
                tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=m_dh3)
        if K > 192:
            if STATE_V_FIRST:
                p_dh4 = dh + i_t_int64 * HV * K * V + o_v[:, None] * K + o_k4[None, :]
                m_dh4 = m_v[:, None] & m_k4[None, :]
                tl.store(p_dh4, tl.trans(b_dh4.to(p_dh4.dtype.element_ty)), mask=m_dh4)
            else:
                p_dh4 = dh + i_t_int64 * HV * K * V + o_k4[:, None] * V + o_v[None, :]
                m_dh4 = m_k4[:, None] & m_v[None, :]
                tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=m_dh4)

        last_idx = min((i_t_int64 + 1) * BT, T) - 1
        p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
        b_do = tl.load(p_do, mask=m_tv, other=0.0)

        # load row-major Aqk and transpose in registers so global memory reads stay coalesced
        p_Aqk = Aqk + o_t[:, None] * (HV * BT) + o_i[None, :]
        b_Aqk = tl.load(p_Aqk, mask=m_t[:, None], other=0.0)
        m_A = (o_i[:, None] >= o_i[None, :]) & (m_t[:, None] & m_t[None, :])
        b_dv = tl.dot(tl.trans(tl.where(m_A, b_Aqk, 0.0)).to(b_do.dtype), b_do)

        p_k = k + o_t[:, None] * (HV * K) + o_k1[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_gk_last1 = tl.load(gk + last_idx * HV * K + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype), b_dv)
        if K > 64:
            p_k = k + o_t[:, None] * (HV * K) + o_k2[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_gk_last2 = tl.load(gk + last_idx * HV * K + o_k2, mask=m_k2, other=0.0).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)
        if K > 128:
            p_k = k + o_t[:, None] * (HV * K) + o_k3[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_gk_last3 = tl.load(gk + last_idx * HV * K + o_k3, mask=m_k3, other=0.0).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)
        if K > 192:
            p_k = k + o_t[:, None] * (HV * K) + o_k4[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_gk_last4 = tl.load(gk + last_idx * HV * K + o_k4, mask=m_k4, other=0.0).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

        p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)
        b_dv = -b_dv.to(w.dtype.element_ty)

        p_q = q + o_k1[:, None] + o_t[None, :] * (HV * K)
        p_w = w + o_k1[:, None] + o_t[None, :] * (HV * K)
        b_q = tl.load(p_q, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_dh1 *= exp2(b_gk_last1)[:, None]
        b_dh1 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh1)
        if K > 64:
            p_q = q + o_k2[:, None] + o_t[None, :] * (HV * K)
            p_w = w + o_k2[:, None] + o_t[None, :] * (HV * K)
            b_q = tl.load(p_q, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_dh2 *= exp2(b_gk_last2)[:, None]
            b_dh2 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh2)
        if K > 128:
            p_q = q + o_k3[:, None] + o_t[None, :] * (HV * K)
            p_w = w + o_k3[:, None] + o_t[None, :] * (HV * K)
            b_q = tl.load(p_q, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_dh3 *= exp2(b_gk_last3)[:, None]
            b_dh3 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh3)
        if K > 192:
            p_q = q + o_k4[:, None] + o_t[None, :] * (HV * K)
            p_w = w + o_k4[:, None] + o_t[None, :] * (HV * K)
            b_q = tl.load(p_q, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(p_w, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_dh4 *= exp2(b_gk_last4)[:, None]
            b_dh4 = tl.dot(b_q, b_do.to(b_q.dtype)) * scale + tl.dot(b_w, b_dv, b_dh4)

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_dh0 = dh0 + o_v[:, None] * K + o_k1[None, :]
            m_dh0 = m_v[:, None] & m_k1[None, :]
            tl.store(p_dh0, tl.trans(b_dh1.to(p_dh0.dtype.element_ty)), mask=m_dh0)
        else:
            p_dh0 = dh0 + o_k1[:, None] * V + o_v[None, :]
            m_dh0 = m_k1[:, None] & m_v[None, :]
            tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), mask=m_dh0)
        if K > 64:
            if STATE_V_FIRST:
                p_dh0 = dh0 + o_v[:, None] * K + o_k2[None, :]
                m_dh0 = m_v[:, None] & m_k2[None, :]
                tl.store(p_dh0, tl.trans(b_dh2.to(p_dh0.dtype.element_ty)), mask=m_dh0)
            else:
                p_dh0 = dh0 + o_k2[:, None] * V + o_v[None, :]
                m_dh0 = m_k2[:, None] & m_v[None, :]
                tl.store(p_dh0, b_dh2.to(p_dh0.dtype.element_ty), mask=m_dh0)
        if K > 128:
            if STATE_V_FIRST:
                p_dh0 = dh0 + o_v[:, None] * K + o_k3[None, :]
                m_dh0 = m_v[:, None] & m_k3[None, :]
                tl.store(p_dh0, tl.trans(b_dh3.to(p_dh0.dtype.element_ty)), mask=m_dh0)
            else:
                p_dh0 = dh0 + o_k3[:, None] * V + o_v[None, :]
                m_dh0 = m_k3[:, None] & m_v[None, :]
                tl.store(p_dh0, b_dh3.to(p_dh0.dtype.element_ty), mask=m_dh0)
        if K > 192:
            if STATE_V_FIRST:
                p_dh0 = dh0 + o_v[:, None] * K + o_k4[None, :]
                m_dh0 = m_v[:, None] & m_k4[None, :]
                tl.store(p_dh0, tl.trans(b_dh4.to(p_dh0.dtype.element_ty)), mask=m_dh0)
            else:
                p_dh0 = dh0 + o_k4[:, None] * V + o_v[None, :]
                m_dh0 = m_k4[:, None] & m_v[None, :]
                tl.store(p_dh0, b_dh4.to(p_dh0.dtype.element_ty), mask=m_dh0)


def chunk_kda_bwd_dhu_dv(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    Aqk: torch.Tensor,
    gk: torch.Tensor,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    B, T, HV, K = q.shape
    V = do.shape[-1]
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
    if use_graph:
        dh_name = "dhu_dv_dh_vf" if state_v_first else "dhu_dv_dh"
        dh = get_static_buffer(dh_name, dh_shape, q.dtype, q.device)
        dh0 = get_static_buffer("dhu_dv_dh0", tuple(h0.shape), torch.float32, h0.device) if h0 is not None else None
        dv = get_static_buffer("dhu_dv_dv", tuple(do.shape), do.dtype, do.device, zero=True)
    else:
        dh = q.new_empty(dh_shape)
        dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
        dv = torch.zeros_like(do) if cu_seqlens is not None else torch.empty_like(do)

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * HV,)

    chunk_kda_bwd_kernel_dhu_dv[grid](
        q=q,
        k=k,
        w=w,
        gk=gk,
        Aqk=Aqk,
        dht=dht,
        do=do,
        dh0=dh0,
        dh=dh,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
    )
    return dh, dh0, dv
