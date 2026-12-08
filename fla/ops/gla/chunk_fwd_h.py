# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import (
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    TRITON_ABOVE_3_8_0,
    autotune_cache_kwargs,
    check_shared_mem,
)

# Triton < 3.8 has a Blackwell tl.dot recurrence race in forward state scans (#945, triton#10590).
NUM_WARPS = (
    [2] if IS_NVIDIA_BLACKWELL and not TRITON_ABOVE_3_8_0 else ([2, 4] if IS_NVIDIA_HOPPER else [2, 4, 8])
)


def _prune_fwd_h_o_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    max_bv = max(16, triton.next_power_of_2(args['V']))
    return [c for c in configs if c.kwargs['BV'] <= max_bv]


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in NUM_WARPS
        for num_stages in ([2, 3, 4] if check_shared_mem('ampere') else [1])
        for BV in ([16, 32, 64, 128] if check_shared_mem('ada') else [16, 32])
        if not (BV == 128 and num_stages > 2)
    ],
    key=['H', 'K', 'V', 'BT', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_fwd_h_o_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_fwd_kernel_h_o(
    q,
    k,
    v,
    g,
    A,
    h0,
    o,
    ht,
    scale,
    cu_seqlens,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Fuse inter-chunk state recurrence and chunk output projection for ``K <= 64``.

    Keeps the ``[BK, BV]`` state accumulator in registers across chunks and projects ``q @ h``
    immediately before updating ``h``, eliminating intermediate state HBM traffic on short contexts.
    """
    i_v, i_nh = unflatten_program_id(tl.cdiv(V, BV))
    i_n, i_h = i_nh // H, i_nh % H

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        T = T.to(tl.int64)
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)

    # keep state accumulator in [BK, BV] regardless of STATE_V_FIRST; transpose only at HBM boundaries
    b_h = tl.zeros([BK, BV], dtype=tl.float32)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    g += (bos * H + i_h) * K
    A += (bos * H + i_h) * BT
    o += (bos * H + i_h) * V
    if USE_INITIAL_STATE:
        h0 += i_nh * K * V
    if STORE_FINAL_STATE:
        ht += i_nh * K * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0 = h0 + o_v[:, None] * K + o_k[None, :]
            b_h += tl.trans(tl.load(p_h0, mask=m_v[:, None] & m_k[None, :], other=0.0)).to(tl.float32)
        else:
            p_h0 = h0 + o_k[:, None] * V + o_v[None, :]
            b_h += tl.load(p_h0, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t_int64 * BT + o_i
        m_t = o_t < T
        m_tv = m_t[:, None] & m_v[None, :]
        m_tk = m_t[:, None] & m_k[None, :]
        last_idx = min((i_t_int64 + 1) * BT, T) - 1

        b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)
        b_g = tl.load(g + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_qg = (b_q * exp2(b_g)).to(b_q.dtype)
        b_o = tl.dot(b_qg, b_h.to(b_qg.dtype))

        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
        b_gk_last = tl.load(g + last_idx * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_kg = (b_k * tl.where(m_t[:, None], exp2(tl.where(m_t[:, None], b_gk_last[None, :] - b_g, 0.0)), 0.0)).to(b_k.dtype)
        b_h *= exp2(b_gk_last)[:, None]
        b_h = tl.dot(tl.trans(b_kg), b_v.to(b_kg.dtype), b_h)

        b_A = tl.load(A + o_t[:, None] * (H * BT) + o_i[None, :], mask=m_t[:, None] & m_A, other=0.0).to(b_v.dtype)
        b_o = tl.dot(b_A, b_v, b_o * scale)
        tl.store(o + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_tv)

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, tl.trans(b_h.to(p_ht.dtype.element_ty)), mask=m_v[:, None] & m_k[None, :])
        else:
            p_ht = ht + o_k[:, None] * V + o_v[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


def chunk_gla_fwd_h_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, H, K = q.shape
    assert K <= 64, f"chunk_gla_fwd_h_o only supports K <= 64, got {K}"
    V = v.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = 32 if K <= 32 else 64

    o = torch.zeros_like(v) if cu_seqlens is not None else torch.empty_like(v)
    final_state = (
        q.new_zeros((N, H, V, K) if state_v_first else (N, H, K, V), dtype=torch.float32)
        if output_final_state else None
    )
    if N == 0:
        return o, final_state

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * H,)

    chunk_gla_fwd_kernel_h_o[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        A=A,
        h0=initial_state,
        o=o,
        ht=final_state,
        scale=scale,
        cu_seqlens=cu_seqlens,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=chunk_size,
        BK=BK,
        STATE_V_FIRST=state_v_first,
    )
    return o, final_state
