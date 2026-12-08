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
    IS_BF16X3_SUPPORTED,
    IS_NVIDIA_HOPPER,
    autotune_cache_kwargs,
    check_shared_mem,
)

DV_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')


def _prune_bwd_dh_dv_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    max_bv = max(32, triton.next_power_of_2(args['V']))
    return [c for c in configs if c.kwargs['BV'] <= max_bv]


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
        for BV in ([32, 64, 128] if check_shared_mem('ada') else [32])
        if not (BV == 128 and num_stages > 2)
    ],
    key=['H', 'K', 'V', 'BT', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_bwd_dh_dv_configs},
    **autotune_cache_kwargs,
)
# keep scale=1 dynamic to avoid a Hopper masked-load shared-memory miscompile
@triton.jit(do_not_specialize=['T', 'scale'] if IS_NVIDIA_HOPPER else ['T'])
def chunk_gla_bwd_kernel_dh_dv(
    q,
    k,
    g,
    A,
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
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Fuse ``dv = A^T @ do + (k * exp(g_last - g)) @ dh`` into the reverse ``dh`` state recurrence for ``K <= 64``."""
    i_v, i_nh = unflatten_program_id(tl.cdiv(V, BV))
    i_n, i_h = i_nh // H, i_nh % H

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

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    A += (bos * H + i_h) * BT
    do += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V
    dh += (boh * H + i_h) * K * V
    if USE_INITIAL_STATE:
        dh0 += i_nh * K * V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    o_i = tl.arange(0, BT)

    if USE_FINAL_STATE_GRADIENT:
        if STATE_V_FIRST:
            p_dht = dht + o_v[:, None] * K + o_k[None, :]
            b_dh += tl.trans(tl.load(p_dht, mask=m_v[:, None] & m_k[None, :], other=0.0)).to(tl.float32)
        else:
            p_dht = dht + o_k[:, None] * V + o_v[None, :]
            b_dh += tl.load(p_dht, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t_int64 * BT + o_i
        m_t = o_t < T
        m_tv = m_t[:, None] & m_v[None, :]
        m_tk = m_t[:, None] & m_k[None, :]

        if STATE_V_FIRST:
            p_dh = dh + i_t_int64 * H * K * V + o_v[:, None] * K + o_k[None, :]
            tl.store(p_dh, tl.trans(b_dh.to(p_dh.dtype.element_ty)), mask=m_v[:, None] & m_k[None, :])
        else:
            p_dh = dh + i_t_int64 * H * K * V + o_k[:, None] * V + o_v[None, :]
            tl.store(p_dh, b_dh.to(p_dh.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])

        last_idx = min((i_t_int64 + 1) * BT, T) - 1
        b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)

        # load row-major A and transpose in registers so global memory reads stay coalesced
        b_A = tl.load(A + o_t[:, None] * (H * BT) + o_i[None, :], mask=m_t[:, None], other=0.0).to(tl.float32)
        m_A = (o_i[:, None] >= o_i[None, :]) & (m_t[:, None] & m_t[None, :])
        b_dv = tl.dot(tl.trans(tl.where(m_A, b_A, 0.0)), b_do.to(tl.float32), input_precision=DV_DOT_PRECISION)

        b_g = tl.load(g + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
        b_gk_last = tl.load(g + last_idx * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_kg = (
            b_k * tl.where(m_t[:, None], exp2(tl.where(m_t[:, None], b_gk_last[None, :] - b_g, 0.0)), 0.0)
        ).to(b_k.dtype)
        b_dv = tl.dot(b_kg, b_dh.to(b_kg.dtype), b_dv)

        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_qg = (b_q * exp2(b_g) * scale).to(b_q.dtype)
        b_dh *= exp2(b_gk_last)[:, None]
        b_dh = tl.dot(tl.trans(b_qg), b_do.to(b_qg.dtype), b_dh)

        tl.store(dv + o_t[:, None] * (H * V) + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_tv)

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_dh0 = dh0 + o_v[:, None] * K + o_k[None, :]
            tl.store(p_dh0, tl.trans(b_dh.to(p_dh0.dtype.element_ty)), mask=m_v[:, None] & m_k[None, :])
        else:
            p_dh0 = dh0 + o_k[:, None] * V + o_v[None, :]
            tl.store(p_dh0, b_dh.to(p_dh0.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


def chunk_gla_bwd_dh_dv(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    do: torch.Tensor,
    scale: float,
    h0: torch.Tensor | None = None,
    dht: torch.Tensor | None = None,
    state_v_first: bool = False,
    states_in_fp32: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    B, T, H, K = q.shape
    assert K <= 64, f"chunk_gla_bwd_dh_dv only supports K <= 64, got {K}"
    V = do.shape[-1]
    BT = chunk_size
    BK = 32 if K <= 32 else 64

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    state_shape = (V, K) if state_v_first else (K, V)
    dh = q.new_empty((B, NT, H, *state_shape), dtype=torch.float32 if states_in_fp32 else q.dtype)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dv = torch.empty_like(do)
    if N == 0:
        return dh, dh0, dv

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * H,)

    chunk_gla_bwd_kernel_dh_dv[grid](
        q=q,
        k=k,
        g=g,
        A=A,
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
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        STATE_V_FIRST=state_v_first,
    )
    return dh, dh0, dv
