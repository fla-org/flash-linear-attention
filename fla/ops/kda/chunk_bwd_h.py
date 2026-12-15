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
from fla.ops.utils.chunk_state import compact_chunk_state_gradient_index
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import IS_NVIDIA_BLACKWELL, autotune_cache_kwargs, check_shared_mem


def _prune_bwd_dhu_dv_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    if IS_NVIDIA_BLACKWELL and args['K'] > 64:
        # exclude BV=64 with >=4 warps and >=2 stages (exceeds ptxas-blackwell 255-register limit)
        return [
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
        for num_stages in ([2, 3] if check_shared_mem('ampere') else [1])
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
    Aqk,
    gk,
    do,
    dht,
    dh,
    dh0,
    dv,
    scale,
    cu_seqlens,
    chunk_offsets,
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
    COMPACT_DH: tl.constexpr = False,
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

    q += (bos * HV + i_h) * K
    k += (bos * HV + i_h) * K
    w += (bos * HV + i_h) * K
    gk += (bos * HV + i_h) * K
    Aqk += (bos * HV + i_h) * BT
    do += (bos * HV + i_h) * V
    dv += (bos * HV + i_h) * V
    if COMPACT_DH:
        dh += i_h.to(tl.int64) * K * V
    else:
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
    o_i = tl.arange(0, BT)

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
        store_dh = True
        if COMPACT_DH:
            i_t_int64 = compact_chunk_state_gradient_index(bos, eos, i_t, BT)
            store_dh = i_t_int64 >= 0
            i_t_int64 = tl.maximum(i_t_int64, 0)
        m_t = o_t < T
        m_tv = m_t[:, None] & m_v[None, :]

        if STATE_V_FIRST:
            p_dh1 = dh + i_t_int64 * HV * K * V + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_dh1, tl.trans(b_dh1.to(p_dh1.dtype.element_ty)), mask=(m_v[:, None] & m_k1[None, :]) & store_dh)
        else:
            p_dh1 = dh + i_t_int64 * HV * K * V + o_k1[:, None] * V + o_v[None, :]
            tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=(m_k1[:, None] & m_v[None, :]) & store_dh)
        if K > 64:
            if STATE_V_FIRST:
                p_dh2 = dh + i_t_int64 * HV * K * V + o_v[:, None] * K + o_k2[None, :]
                tl.store(p_dh2, tl.trans(b_dh2.to(p_dh2.dtype.element_ty)), mask=(m_v[:, None] & m_k2[None, :]) & store_dh)
            else:
                p_dh2 = dh + i_t_int64 * HV * K * V + o_k2[:, None] * V + o_v[None, :]
                tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=(m_k2[:, None] & m_v[None, :]) & store_dh)

        # the decay row is a token position: `i_t_int64` holds the compact slot under COMPACT_DH
        last_idx = min((i_t + 1) * BT, T) - 1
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


def chunk_kda_bwd_dhu_dv(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    Aqk: torch.Tensor,
    gk: torch.Tensor,
    do: torch.Tensor,
    scale: float | None = None,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    chunk_size: int = 64,
    use_graph: bool = False,
    compact_dh: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    B, T, HV, K = q.shape
    assert K <= 128, f"chunk_kda_bwd_dhu_dv only supports K <= 128, got {K}"
    if compact_dh:
        assert cu_seqlens is not None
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

    dh_chunks = T // BT if compact_dh else NT
    dh_shape = (B, dh_chunks, HV, V, K) if state_v_first else (B, dh_chunks, HV, K, V)
    if use_graph:
        dh_name = "dhu_dv_dh_vf" if state_v_first else "dhu_dv_dh"
        dh = get_static_buffer(dh_name, dh_shape, q.dtype, q.device)
        dh0 = get_static_buffer("dhu_dv_dh0", tuple(h0.shape), torch.float32, h0.device) if h0 is not None else None
        dv = get_static_buffer("dhu_dv_dv", tuple(do.shape), do.dtype, do.device, zero=True)
    else:
        dh = q.new_empty(dh_shape)
        dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
        dv = torch.empty_like(do)

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * HV,)

    chunk_kda_bwd_kernel_dhu_dv[grid](
        q=q,
        k=k,
        w=w,
        Aqk=Aqk,
        gk=gk,
        do=do,
        dht=dht,
        dh=dh,
        dh0=dh0,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        COMPACT_DH=compact_dh,
    )
    return dh, dh0, dv
