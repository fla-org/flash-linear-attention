# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_offsets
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
    return [config for config in configs if config.kwargs['BV'] <= max_bv]


@triton.heuristics({
    'USE_GK_LAST': lambda args: args['gk_last'] is not None,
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
    ],
    key=['HV', 'K', 'V', 'BT', 'USE_GK_LAST', 'STATE_V_FIRST', 'USE_CP'],
    prune_configs_by={'early_config_prune': _prune_fwd_h_o_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_fwd_kernel_h_o(
    q,
    k,
    w,
    u,
    Aqk,
    gk,
    gk_last,
    h0,
    o,
    ht,
    scale,
    cu_seqlens,
    chunk_offsets,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_GK_LAST: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_CP: tl.constexpr,
):
    """Fuse inter-chunk state propagation and output projection across ``[64, BV]`` value slabs."""
    i_v, i_nh = unflatten_program_id(tl.cdiv(V, BV))
    i_n, i_h = i_nh // HV, i_nh % HV

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        if USE_GK_LAST:
            boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        T = T.to(tl.int64)
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        if USE_GK_LAST:
            boh = i_n * NT

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)

    q += (bos * HV + i_h) * K
    k += (bos * HV + i_h) * K
    w += (bos * HV + i_h) * K
    u += (bos * HV + i_h) * V
    Aqk += (bos * HV + i_h) * BT
    o += (bos * HV + i_h) * V
    if USE_GK_LAST:
        gk_last += (boh * HV + i_h) * K
    else:
        gk += (bos * HV + i_h) * K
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
    m_A = o_i[:, None] >= o_i[None, :]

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

        p_u = u + o_t[:, None] * (HV * V) + o_v[None, :]
        b_v = tl.load(p_u, mask=m_tv, other=0.0).to(tl.float32)

        p_w = w + o_t[:, None] * (HV * K) + o_k1[None, :]
        p_q = q + o_t[:, None] * (HV * K) + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_q = tl.load(p_q, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if USE_CP:
            b_delta = tl.dot(b_w, b_h1.to(b_w.dtype))
        else:
            b_v -= tl.dot(b_w, b_h1.to(b_w.dtype))
        b_o = tl.dot(b_q, b_h1.to(b_q.dtype))

        if K > 64:
            p_w = w + o_t[:, None] * (HV * K) + o_k2[None, :]
            p_q = q + o_t[:, None] * (HV * K) + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_q = tl.load(p_q, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            if USE_CP:
                b_delta = tl.dot(b_w, b_h2.to(b_w.dtype), b_delta)
            else:
                b_v -= tl.dot(b_w, b_h2.to(b_w.dtype))
            b_o = tl.dot(b_q, b_h2.to(b_q.dtype), b_o)

        if USE_CP:
            b_v -= b_delta
        b_v = b_v.to(u.dtype.element_ty)
        p_Aqk = Aqk + o_t[:, None] * (HV * BT) + o_i[None, :]
        b_Aqk = tl.load(p_Aqk, mask=m_t[:, None], other=0.0)
        b_Aqk = tl.where(m_t[:, None] & m_A, b_Aqk, 0.0).to(b_v.dtype)
        b_o = tl.dot(b_Aqk, b_v, b_o * scale)
        p_o = o + o_t[:, None] * (HV * V) + o_v[None, :]
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)

        p_gk_last = gk_last + i_t_int64 * (HV * K) if USE_GK_LAST else gk + last_idx * (HV * K)
        p_k = k + o_k1[:, None] + o_t[None, :] * (HV * K)
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_gk_last1 = tl.load(p_gk_last + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        b_h1 *= exp2(b_gk_last1)[:, None]
        b_h1 = tl.dot(b_k, b_v, b_h1)
        if K > 64:
            p_k = k + o_k2[:, None] + o_t[None, :] * (HV * K)
            b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_gk_last2 = tl.load(p_gk_last + o_k2, mask=m_k2, other=0.0).to(tl.float32)
            b_h2 *= exp2(b_gk_last2)[:, None]
            b_h2 = tl.dot(b_k, b_v, b_h2)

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


def chunk_kda_fwd_h_o(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    Aqk: torch.Tensor,
    gk: torch.Tensor | None = None,
    gk_last: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    chunk_size: int = 64,
    use_cp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, HV, K = q.shape
    assert K <= 128, f"chunk_kda_fwd_h_o only supports K <= 128, got {K}"
    assert gk is not None or gk_last is not None, "Either `gk` or `gk_last` must be provided."
    V = u.shape[-1]
    if scale is None:
        scale = K ** -0.5
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    if cu_seqlens is not None and gk_last is not None and chunk_offsets is None:
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, chunk_size)

    # varlen calls keep zeros: vllm pads u, and the graph path skips padding chunks;
    # otherwise the kernel writes every element of o
    o = torch.zeros_like(u) if cu_seqlens is not None else torch.empty_like(u)
    final_state = (
        q.new_zeros((N, HV, V, K) if state_v_first else (N, HV, K, V), dtype=torch.float32)
        if output_final_state else None
    )

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * HV,)

    chunk_kda_fwd_kernel_h_o[grid](
        q=q,
        k=k,
        w=w,
        u=u,
        Aqk=Aqk,
        gk=gk,
        gk_last=gk_last,
        h0=initial_state,
        o=o,
        ht=final_state,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        HV=HV,
        K=K,
        V=V,
        BT=chunk_size,
        STATE_V_FIRST=state_v_first,
        USE_CP=use_cp,
    )
    return o, final_state
