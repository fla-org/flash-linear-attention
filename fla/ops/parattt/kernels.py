# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""
Chunkwise Triton kernels specialized for ParaTTT.

These kernels support native strictly-causal (shifted) reads without tensor rolls,
symmetric quadratic-form backward for `chunk_gated_delta_rule_kgrad`,
fused anchored-target WY recomputation and deferred shared-key WY backward,
and tile sizes tuned for both AMD CDNA and NVIDIA GPUs.
"""

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import (
    IS_AMD,
    IS_INTEL,
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    TRITON_ABOVE_3_4_0,
    TRITON_ABOVE_3_7_1,
    TRITON_ABOVE_3_8_0,
    autotune_cache_kwargs,
    check_shared_mem,
)

BLACKWELL_8_WARP_RACE = IS_NVIDIA_BLACKWELL and not TRITON_ABOVE_3_8_0

if IS_NVIDIA_BLACKWELL:
    _H_CONFIGS = [
        triton.Config({'BV': BV}, num_warps=2, num_stages=num_stages)
        for num_stages in [2, 3, 4]
        for BV in [32, 64]
    ]
elif IS_AMD:
    _H_CONFIGS = [
        triton.Config({'BV': 32}, num_warps=nw, num_stages=ns)
        for nw in [2, 4]
        for ns in [2, 3]
    ] + [
        triton.Config({'BV': 64}, num_warps=nw, num_stages=ns)
        for nw in [2, 4]
        for ns in [1, 2]
    ]
elif IS_INTEL:
    _H_CONFIGS = [
        triton.Config({'BV': 32}, num_warps=nw, num_stages=ns)
        for nw in [2, 4, 8, 16]
        for ns in [1, 2]
    ]
else:
    _H_CONFIGS = [
        triton.Config({'BV': BV}, num_warps=nw, num_stages=ns)
        for nw in [2, 4]
        for ns in ([2, 3, 4] if check_shared_mem('ampere') else [1, 2])
        for BV in ([32, 64] if check_shared_mem('ada') else [32])
    ]


def _prune_o_configs(configs, named_args, **kwargs):
    K = kwargs.get('K', named_args.get('K', 64))
    V = kwargs.get('V', named_args.get('V', 64))
    pruned = [c for c in configs if c.kwargs['BK'] <= max(64, K) and c.kwargs['BV'] <= max(64, V)]
    return pruned or configs


if IS_NVIDIA_BLACKWELL:
    _O_CONFIGS = [
        triton.Config({'BK': 64, 'BV': 64}, num_warps=4, num_stages=3),
        triton.Config({'BK': 32, 'BV': 32}, num_warps=2, num_stages=3),
    ]
elif IS_AMD:
    _O_CONFIGS = [
        triton.Config({'BK': 128, 'BV': 64}, num_warps=4, num_stages=2),
        triton.Config({'BK': 64, 'BV': 128}, num_warps=4, num_stages=2),
        triton.Config({'BK': 128, 'BV': 32}, num_warps=4, num_stages=2),
        triton.Config({'BK': 32, 'BV': 128}, num_warps=4, num_stages=2),
        triton.Config({'BK': 64, 'BV': 64}, num_warps=4, num_stages=2),
        triton.Config({'BK': 32, 'BV': 32}, num_warps=2, num_stages=2),
        triton.Config({'BK': 32, 'BV': 32}, num_warps=4, num_stages=2),
    ]
else:
    _O_CONFIGS = [
        triton.Config({'BK': 128, 'BV': 128}, num_warps=8, num_stages=3),
        triton.Config({'BK': 64, 'BV': 64}, num_warps=4, num_stages=3),
        triton.Config({'BK': 32, 'BV': 32}, num_warps=2, num_stages=3),
    ]

_DQKWG_NUM_WARPS = [2, 4] if (IS_NVIDIA_HOPPER or IS_NVIDIA_BLACKWELL or IS_AMD) else [2, 4, 8]
_DQKWG_NUM_STAGES = [1, 2] if IS_AMD else [2, 3, 4]
_WY_NUM_WARPS = [2] if IS_NVIDIA_BLACKWELL else [2, 4]
_WY_NUM_STAGES = [2, 4] if IS_NVIDIA_BLACKWELL else ([1, 2] if IS_AMD else [2, 3, 4])
_WY_TILE_SIZES = [(32, 32), (64, 64)] if (IS_AMD or check_shared_mem()) else [(32, 32)]
_WY_BWD_TILE_CONFIGS = [
    triton.Config({'BK': bk, 'BV': bv}, num_warps=num_warps, num_stages=num_stages)
    for bk, bv in _WY_TILE_SIZES
    for num_warps in _WY_NUM_WARPS
    for num_stages in _WY_NUM_STAGES
]
_SHARED_WY_BWD_TILE_CONFIGS = [
    triton.Config({'BK': bk}, num_warps=num_warps, num_stages=num_stages)
    for bk in ([32, 64] if (IS_AMD or check_shared_mem()) else [32])
    for num_warps in _WY_NUM_WARPS
    for num_stages in _WY_NUM_STAGES
]


def _prune_wy_bwd_configs(configs, named_args, **kwargs):
    K = kwargs.get('K', named_args.get('K', 64))
    V = kwargs.get('V', named_args.get('V', K))
    is_fp32 = kwargs.get('IS_FP32', named_args.get('IS_FP32', False))
    if is_fp32 and (IS_AMD or not check_shared_mem('hopper')):
        pruned = [
            c for c in configs
            if c.kwargs.get('BK', 32) <= 32 and c.kwargs.get('BV', 32) <= 32 and c.num_stages <= 2
        ]
    elif is_fp32:
        pruned = [
            c for c in configs
            if c.kwargs.get('BK', 32) <= max(32, K)
            and c.kwargs.get('BV', 32) <= max(32, V)
            and (c.num_stages <= 2 or (c.kwargs.get('BK', 32) <= 32 and c.kwargs.get('BV', 32) <= 32))
        ]
    else:
        pruned = [c for c in configs if c.kwargs.get('BK', 32) <= max(32, K) and c.kwargs.get('BV', 32) <= max(32, V)]
    return pruned or configs


def _tile_cap(is_16bit: bool, device_index: int | None = None) -> int:
    if check_shared_mem('hopper', device_index or 0):
        return 128 if is_16bit else 64
    if check_shared_mem('ampere', device_index or 0):
        return 128 if is_16bit else 64
    if IS_AMD:
        return 64 if is_16bit else 32
    if check_shared_mem('ada', device_index or 0):
        return 64 if is_16bit else 32
    return 32


# Chunk state recurrence (forward h and backward dhu)


@triton.heuristics({
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_H_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'IS_FP32'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_chunk_fwd_h_kernel(
    k,
    v,
    w,
    v_new,
    g,
    h,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    IS_FP32: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    h += (boh * H + i_h).to(tl.int64) * (K * V)
    v += (bos * H + i_h).to(tl.int64) * V
    v_new += (bos * H + i_h).to(tl.int64) * V
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    if STORE_FINAL_STATE:
        ht = ht + i_nh * (K * V)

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

    for i_t in range(NT):
        i_t64 = i_t.to(tl.int64)
        o_t = i_t64 * BT + tl.arange(0, BT)
        m_t = o_t < T
        h_off = i_t64 * (H * K * V)

        tl.store(
            h + h_off + o_k1[:, None] * V + o_v[None, :],
            b_h1.to(h.dtype.element_ty),
            mask=m_k1[:, None] & m_v[None, :],
        )
        if K > 64:
            tl.store(
                h + h_off + o_k2[:, None] * V + o_v[None, :],
                b_h2.to(h.dtype.element_ty),
                mask=m_k2[:, None] & m_v[None, :],
            )
        if K > 128:
            tl.store(
                h + h_off + o_k3[:, None] * V + o_v[None, :],
                b_h3.to(h.dtype.element_ty),
                mask=m_k3[:, None] & m_v[None, :],
            )
        if K > 192:
            tl.store(
                h + h_off + o_k4[:, None] * V + o_v[None, :],
                b_h4.to(h.dtype.element_ty),
                mask=m_k4[:, None] & m_v[None, :],
            )

        b_w = tl.load(w + o_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            b_w = tl.load(w + o_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h2.to(b_w.dtype), b_v)
        if K > 128:
            b_w = tl.load(w + o_t[:, None] * (H * K) + o_k3[None, :], mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h3.to(b_w.dtype), b_v)
        if K > 192:
            b_w = tl.load(w + o_t[:, None] * (H * K) + o_k4[None, :], mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v = tl.dot(b_w, b_h4.to(b_w.dtype), b_v)

        p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v
        tl.store(
            v_new + o_t[:, None] * (H * V) + o_v[None, :],
            b_v.to(v_new.dtype.element_ty),
            mask=m_t[:, None] & m_v[None, :],
        )

        last_idx = min((i_t64 + 1) * BT, T) - 1
        b_g_last = tl.load(g + (bos + last_idx).to(tl.int64) * H + i_h).to(tl.float32)
        b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
        b_v = (b_v * tl.where(m_t, exp2(b_g_last - b_g), 0.0)[:, None]).to(k.dtype.element_ty)
        b_g_last = exp2(b_g_last)

        b_h1 *= b_g_last
        b_k = tl.load(k + o_k1[:, None] + o_t[None, :] * (H * K), mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 = tl.dot(b_k, b_v, b_h1)
        if K > 64:
            b_h2 *= b_g_last
            b_k = tl.load(k + o_k2[:, None] + o_t[None, :] * (H * K), mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_h2 = tl.dot(b_k, b_v, b_h2)
        if K > 128:
            b_h3 *= b_g_last
            b_k = tl.load(k + o_k3[:, None] + o_t[None, :] * (H * K), mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_h3 = tl.dot(b_k, b_v, b_h3)
        if K > 192:
            b_h4 *= b_g_last
            b_k = tl.load(k + o_k4[:, None] + o_t[None, :] * (H * K), mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_h4 = tl.dot(b_k, b_v, b_h4)

    if STORE_FINAL_STATE:
        tl.store(ht + o_k1[:, None] * V + o_v[None, :], b_h1.to(ht.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            tl.store(ht + o_k2[:, None] * V + o_v[None, :], b_h2.to(ht.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
        if K > 128:
            tl.store(ht + o_k3[:, None] * V + o_v[None, :], b_h3.to(ht.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
        if K > 192:
            tl.store(ht + o_k4[:, None] * V + o_v[None, :], b_h4.to(ht.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])


def parattt_chunk_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T, H, K, V = *k.shape, u.shape[-1]
    assert K <= 256, "current kernel does not support head dimension larger than 256."
    BT = chunk_size
    if cu_seqlens is None:
        N, NT = B, triton.cdiv(T, BT)
        chunk_offsets = None
        h = k.new_empty(B, NT, H, K, V)
    else:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
        N = len(cu_seqlens) - 1
        NT = len(chunk_indices)
        h = k.new_empty(1, NT, H, K, V)
    v_new = torch.empty_like(u)
    ht = k.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None
    is_fp32 = k.element_size() == 4

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * H,)

    parattt_chunk_fwd_h_kernel[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        h=h,
        ht=ht,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        IS_FP32=is_fp32,
    )
    return h, v_new, ht


@triton.heuristics({
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_H_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'IS_FP32', 'NEGATE_QDO'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_chunk_bwd_dhu_kernel(
    q,
    k,
    w,
    g,
    dht,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    IS_FP32: tl.constexpr,
    NEGATE_QDO: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = i_n * T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    q += (bos * H + i_h).to(tl.int64) * K
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    do += (bos * H + i_h).to(tl.int64) * V
    dv += (bos * H + i_h).to(tl.int64) * V
    dv2 += (bos * H + i_h).to(tl.int64) * V
    dh += (boh * H + i_h).to(tl.int64) * (K * V)
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * (K * V)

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

    if USE_FINAL_STATE_GRADIENT:
        b_dh1 += tl.load(dht + o_k1[:, None] * V + o_v[None, :], mask=m_k1[:, None] & m_v[None, :], other=0.0)
        if K > 64:
            b_dh2 += tl.load(dht + o_k2[:, None] * V + o_v[None, :], mask=m_k2[:, None] & m_v[None, :], other=0.0)
        if K > 128:
            b_dh3 += tl.load(dht + o_k3[:, None] * V + o_v[None, :], mask=m_k3[:, None] & m_v[None, :], other=0.0)
        if K > 192:
            b_dh4 += tl.load(dht + o_k4[:, None] * V + o_v[None, :], mask=m_k4[:, None] & m_v[None, :], other=0.0)

    qdo_scale = -scale if NEGATE_QDO else scale

    for i_t in range(NT - 1, -1, -1):
        i_t64 = i_t.to(tl.int64)
        o_t = i_t64 * BT + tl.arange(0, BT)
        m_t = o_t < T
        dh_off = i_t64 * (H * K * V)

        tl.store(
            dh + dh_off + o_k1[:, None] * V + o_v[None, :],
            b_dh1.to(dh.dtype.element_ty),
            mask=m_k1[:, None] & m_v[None, :],
        )
        if K > 64:
            tl.store(
                dh + dh_off + o_k2[:, None] * V + o_v[None, :],
                b_dh2.to(dh.dtype.element_ty),
                mask=m_k2[:, None] & m_v[None, :],
            )
        if K > 128:
            tl.store(
                dh + dh_off + o_k3[:, None] * V + o_v[None, :],
                b_dh3.to(dh.dtype.element_ty),
                mask=m_k3[:, None] & m_v[None, :],
            )
        if K > 192:
            tl.store(
                dh + dh_off + o_k4[:, None] * V + o_v[None, :],
                b_dh4.to(dh.dtype.element_ty),
                mask=m_k4[:, None] & m_v[None, :],
            )

        last_idx = min((i_t64 + 1) * BT, T) - 1
        bg_last = tl.load(g + (bos + last_idx) * H + i_h).to(tl.float32)
        b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
        bg_last_exp = exp2(bg_last)
        b_g_exp = exp2(b_g)

        b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)

        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k1[None, :], mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))
        if K > 64:
            b_k = tl.load(k + o_t[:, None] * (H * K) + o_k2[None, :], mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)
        if K > 128:
            b_k = tl.load(k + o_t[:, None] * (H * K) + o_k3[None, :], mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)
        if K > 192:
            b_k = tl.load(k + o_t[:, None] * (H * K) + o_k4[None, :], mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

        b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0.0)[:, None]
        b_dv += tl.load(dv + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        tl.store(dv2 + o_t[:, None] * (H * V) + o_v[None, :], b_dv.to(dv2.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        b_dv_neg_t = (-b_dv).to(w.dtype.element_ty)
        b_do_t = b_do.to(q.dtype.element_ty)
        b_g_exp_s = b_g_exp * qdo_scale
        b_q = tl.load(q + o_k1[:, None] + o_t[None, :] * (H * K), mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_w = tl.load(w + o_k1[:, None] + o_t[None, :] * (H * K), mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_dh1 *= bg_last_exp
        b_q = (b_q * b_g_exp_s[None, :]).to(q.dtype.element_ty)
        b_dh1 = tl.dot(b_q, b_do_t, b_dh1)
        b_dh1 = tl.dot(b_w, b_dv_neg_t, b_dh1)

        if K > 64:
            b_q = tl.load(q + o_k2[:, None] + o_t[None, :] * (H * K), mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(w + o_k2[:, None] + o_t[None, :] * (H * K), mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_dh2 *= bg_last_exp
            b_q = (b_q * b_g_exp_s[None, :]).to(q.dtype.element_ty)
            b_dh2 = tl.dot(b_q, b_do_t, b_dh2)
            b_dh2 = tl.dot(b_w, b_dv_neg_t, b_dh2)
        if K > 128:
            b_q = tl.load(q + o_k3[:, None] + o_t[None, :] * (H * K), mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(w + o_k3[:, None] + o_t[None, :] * (H * K), mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_dh3 *= bg_last_exp
            b_q = (b_q * b_g_exp_s[None, :]).to(q.dtype.element_ty)
            b_dh3 = tl.dot(b_q, b_do_t, b_dh3)
            b_dh3 = tl.dot(b_w, b_dv_neg_t, b_dh3)
        if K > 192:
            b_q = tl.load(q + o_k4[:, None] + o_t[None, :] * (H * K), mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_w = tl.load(w + o_k4[:, None] + o_t[None, :] * (H * K), mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_dh4 *= bg_last_exp
            b_q = (b_q * b_g_exp_s[None, :]).to(q.dtype.element_ty)
            b_dh4 = tl.dot(b_q, b_do_t, b_dh4)
            b_dh4 = tl.dot(b_w, b_dv_neg_t, b_dh4)


def parattt_chunk_bwd_dhu(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
    dht: torch.Tensor | None,
    do: torch.Tensor,
    dv: torch.Tensor,
    scale: float = 1.0,
    negate_qdo: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *q.shape, do.shape[-1]
    assert K <= 256, "current kernel does not support head dimension larger than 256."
    BT = chunk_size
    if cu_seqlens is None:
        N, NT = B, triton.cdiv(T, BT)
        chunk_offsets = None
        dh = q.new_empty(B, NT, H, K, V)
    else:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
        N = len(cu_seqlens) - 1
        NT = len(chunk_indices)
        dh = q.new_empty(1, NT, H, K, V)
    dv2 = torch.empty_like(dv)
    is_fp32 = q.element_size() == 4

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * H,)

    parattt_chunk_bwd_dhu_kernel[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        dht=dht,
        do=do,
        dh=dh,
        dv=dv,
        dv2=dv2,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        IS_FP32=is_fp32,
        NEGATE_QDO=negate_qdo,
    )
    return dh, dv2


# Forward output reads (standard/shifted delta rule and kgrad with W2 offset)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_O_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'SHIFTED'],
    prune_configs_by={'early_config_prune': _prune_o_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_chunk_fwd_o_kernel(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SHIFTED: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * (K * V)

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_k = tl.load(k + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
        b_o = tl.dot(b_q, b_h.to(b_q.dtype), b_o)
        b_A = tl.dot(b_q, b_k.to(b_q.dtype), b_A)

    b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_o = b_o * exp2(b_g)[:, None]
    if SHIFTED:
        m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    else:
        m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_A = tl.where(m_A, b_A * exp2(b_g[:, None] - b_g[None, :]), 0.0)

    b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
    b_o = (b_o + tl.dot(b_A.to(b_v.dtype), b_v)) * scale
    tl.store(o + o_t[:, None] * (H * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


def parattt_chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    scale: float = 1.0,
    shifted: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, H, K, V = *q.shape, v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = torch.empty_like(v)

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * NT, B * H)

    parattt_chunk_fwd_o_kernel[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        SHIFTED=shifted,
    )
    return o


@triton.heuristics({
    'USE_OFFSET': lambda args: args['offset'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_O_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'USE_OFFSET'],
    prune_configs_by={'early_config_prune': _prune_o_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_chunk_kgrad_fwd_o_kernel(
    k,
    u,
    h,
    g,
    offset,
    e,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_OFFSET: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """
    Compute e_t = -(exp2(g_t) H_c + offset + sum_{j<t} exp2(g_t - g_j) k_j u_j^T) u_t.
    Loads u once per tile and fuses the strictly-causal mask and readout offset.
    """
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    k += (bos * H + i_h) * K
    u += (bos * H + i_h) * V
    e += (bos * H + i_h) * K
    h += (i_tg * H + i_h).to(tl.int64) * (K * V)
    if USE_OFFSET:
        offset += i_h * (K * V)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_g_exp = exp2(b_g)

    b_eh = tl.zeros([BT, BK], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        b_u = tl.load(u + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        b_ug = (b_u * b_g_exp[:, None]).to(b_u.dtype)
        b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
        b_eh = tl.dot(b_ug, tl.trans(b_h), b_eh)
        if USE_OFFSET:
            b_w = tl.load(offset + o_k[:, None] * V + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
            b_eh = tl.dot(b_u, tl.trans(b_w.to(b_u.dtype)), b_eh)
        b_A = tl.dot(b_u, tl.trans(b_u), b_A)

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_A = tl.where(m_A, b_A * exp2(b_g[:, None] - b_g[None, :]), 0.0)

    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
    b_e = -(b_eh + tl.dot(b_A.to(b_k.dtype), b_k))
    tl.store(e + o_t[:, None] * (H * K) + o_k[None, :], b_e.to(e.dtype.element_ty), mask=m_t[:, None] & m_k[None, :])


def parattt_chunk_kgrad_fwd_o(
    k: torch.Tensor,
    v_new: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    readout_offset: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, H, K, V = *k.shape, v_new.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    e = torch.empty_like(k)

    def grid(meta):
        return (triton.cdiv(K, meta['BK']) * NT, B * H)

    parattt_chunk_kgrad_fwd_o_kernel[grid](
        k=k,
        u=v_new,
        h=h,
        g=g,
        offset=readout_offset,
        e=e,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )
    return e


# Backward dv_local (standard/shifted delta rule and symmetric kgrad)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in _DQKWG_NUM_WARPS
        for num_stages in _DQKWG_NUM_STAGES
    ],
    key=['H', 'K', 'V', 'BT', 'BK', 'BV', 'SHIFTED'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_chunk_bwd_dv_local_kernel(
    q,
    k,
    g,
    do,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SHIFTED: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    do += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_q = tl.load(q + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_A = tl.dot(b_k, b_q, b_A)

    if SHIFTED:
        m_A = (o_t[:, None] < o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    else:
        m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_A = tl.where(m_A, b_A * exp2(b_g[None, :] - b_g[:, None]) * scale, 0.0).to(do.dtype.element_ty)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
        b_dv = tl.dot(b_A, b_do)
        tl.store(dv + o_t[:, None] * (H * V) + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


def parattt_chunk_bwd_dv_local(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    scale: float = 1.0,
    shifted: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, H, K, V = *k.shape, do.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    is_16bit = q.element_size() == 2 and k.element_size() == 2 and do.element_size() == 2
    cap = _tile_cap(is_16bit, k.device.index)
    BK = min(max(triton.next_power_of_2(K), 16), cap)
    BV = min(max(triton.next_power_of_2(V), 16), cap)

    dv = torch.empty_like(do)
    parattt_chunk_bwd_dv_local_kernel[(NT, B * H)](
        q=q,
        k=k,
        g=g,
        do=do,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        SHIFTED=shifted,
    )
    return dv


@triton.heuristics({
    'USE_OFFSET': lambda args: args['offset'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_O_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'USE_OFFSET'],
    prune_configs_by={'early_config_prune': _prune_o_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_chunk_kgrad_bwd_dv_local_kernel(
    de,
    k,
    u,
    h,
    g,
    offset,
    dv,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_OFFSET: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """
    Symmetric quadratic-form backward for kgrad:
    dv_s = -(exp2(g_s) H_c^T de_s + offset^T de_s + ((M + M^T) u)_s),
    where M_{t,j} = 1_{t>j} exp2(g_t - g_j) (de_t^T k_j).
    Replaces both `chunk_fwd_o` (for du) and `chunk_bwd_dv_local`, plus W2 offset and shifts.
    """
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    de += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    u += (bos * H + i_h) * V
    dv += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * (K * V)
    if USE_OFFSET:
        offset += i_h * (K * V)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_g_exp = exp2(b_g)

    b_dv = tl.zeros([BT, BV], dtype=tl.float32)
    b_M = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        b_de = tl.load(de + o_t[:, None] * (H * K) + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
        b_k = tl.load(k + o_k[:, None] + o_t[None, :] * (H * K), mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
        b_M = tl.dot(b_de, b_k, b_M)
        b_de_g = (b_de * b_g_exp[:, None]).to(b_de.dtype)
        b_dv = tl.dot(b_de_g, b_h.to(b_de.dtype), b_dv)
        if USE_OFFSET:
            b_w = tl.load(offset + o_k[:, None] * V + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
            b_dv = tl.dot(b_de, b_w.to(b_de.dtype), b_dv)

    m_lt = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_M = tl.where(m_lt, b_M * exp2(b_g[:, None] - b_g[None, :]), 0.0)
    b_Msym = (b_M + tl.trans(b_M)).to(u.dtype.element_ty)

    b_u = tl.load(u + o_t[:, None] * (H * V) + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0)
    b_dv = -(b_dv + tl.dot(b_Msym, b_u))
    tl.store(dv + o_t[:, None] * (H * V) + o_v[None, :], b_dv.to(dv.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])


def parattt_chunk_kgrad_bwd_dv_local(
    de: torch.Tensor,
    k: torch.Tensor,
    v_new: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    readout_offset: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, H, K, V = *k.shape, v_new.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    dv = torch.empty_like(v_new)

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * NT, B * H)

    parattt_chunk_kgrad_bwd_dv_local_kernel[grid](
        de=de,
        k=k,
        u=v_new,
        h=h,
        g=g,
        offset=readout_offset,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
    )
    return dv


# Backward dqkwg (standard/shifted delta rule and kgrad with do=-v, no dq)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BV': bv}, num_warps=num_warps, num_stages=num_stages)
        for bv in ([32, 64] if (IS_AMD or check_shared_mem('ada')) else [32])
        for num_warps in _DQKWG_NUM_WARPS
        for num_stages in _DQKWG_NUM_STAGES
    ],
    key=['H', 'K', 'V', 'BT', 'BK', 'SHIFTED', 'IS_KGRAD', 'IS_FP32'],
    prune_configs_by={'early_config_prune': _prune_wy_bwd_configs},
    restore_value=['dk', 'dw', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_chunk_bwd_dqkwg_kernel(
    q,
    k,
    v,
    g,
    h,
    do,
    dh,
    dq,
    dk,
    dw,
    dv,
    dg,
    cu_seqlens,
    chunk_indices,
    scale,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SHIFTED: tl.constexpr,
    IS_KGRAD: tl.constexpr,
    IS_FP32: tl.constexpr,
    ACCUM_DK: tl.constexpr,
    ACCUM_DW: tl.constexpr,
    ACCUM_DG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    all_bt = tl.full([], B, tl.int64) * T
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = i_b * T

    v += (bos * H + i_h) * V
    if not IS_KGRAD:
        do += (bos * H + i_h) * V
        dq += (bos * H + i_h) * K
    h += (i_tg * H + i_h).to(tl.int64) * (K * V)
    dh += (i_tg * H + i_h).to(tl.int64) * (K * V)
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dw += (bos * H + i_h) * K
    dv += (bos * H + i_h) * V
    dg += i_k * all_bt * H + bos * H + i_h

    b_dg_last = tl.zeros([1], dtype=tl.float32)
    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    b_dw = tl.zeros([BT, BK], dtype=tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    m_qk = m_t[:, None] & m_k[None, :]

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_hv = m_t[:, None] & m_v[None, :]
        m_h = m_v[:, None] & m_k[None, :]
        b_v = tl.load(v + o_t[:, None] * (H * V) + o_v[None, :], mask=m_hv, other=0.0)
        b_h = tl.load(h + o_v[:, None] + o_k[None, :] * V, mask=m_h, other=0.0)
        b_dh = tl.load(dh + o_v[:, None] + o_k[None, :] * V, mask=m_h, other=0.0)
        b_dg_last += tl.sum(b_h * b_dh)
        if IS_KGRAD:
            # do = -v; negate b_ds and b_dq once after the loop
            b_ds = tl.dot(b_v, tl.trans(b_v), b_ds)
            b_dq = tl.dot(b_v, b_h.to(b_v.dtype), b_dq)
        else:
            b_do = tl.load(do + o_t[:, None] * (H * V) + o_v[None, :], mask=m_hv, other=0.0)
            b_ds = tl.dot(b_do, tl.trans(b_v), b_ds)
            b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
        b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), b_dk)
        b_dv = tl.load(dv + o_t[:, None] * (H * V) + o_v[None, :], mask=m_hv, other=0.0)
        b_dw = tl.dot(b_dv.to(b_v.dtype), b_h.to(b_v.dtype), b_dw)

    p_dw = dw + o_t[:, None] * (H * K) + o_k[None, :]
    if ACCUM_DW:
        b_dw_out = tl.load(p_dw, mask=m_qk, other=0.0).to(tl.float32) - b_dw
    else:
        b_dw_out = -b_dw
    tl.store(p_dw, b_dw_out.to(dw.dtype.element_ty), mask=m_qk)

    tl.debug_barrier()
    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)

    if SHIFTED or IS_KGRAD:
        m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    else:
        m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])

    g += bos * H + i_h
    b_g = tl.load(g + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    b_g_last = tl.load(g + (min(i_t * BT + BT, T) - 1) * H).to(tl.float32)
    b_dg_last *= exp2(b_g_last)
    if IS_KGRAD:
        b_dq = (-b_dq) * exp2(b_g)[:, None]
        b_ds = tl.where(m_A, (-b_ds) * exp2(b_g[:, None] - b_g[None, :]), 0.0).to(b_k.dtype)
    else:
        b_dq = b_dq * exp2(b_g)[:, None] * scale
        b_ds = (tl.where(m_A, b_ds * exp2(b_g[:, None] - b_g[None, :]), 0.0) * scale).to(b_k.dtype)
    b_dk = b_dk * tl.where(m_t, exp2(b_g_last - b_g), 0.0)[:, None]
    b_dg_last += tl.sum(b_dk * b_k)

    b_dq = tl.dot(b_ds, b_k, b_dq)
    b_dk = tl.dot(tl.trans(b_ds), b_q, b_dk)
    b_dg = tl.sum(b_dq * b_q, axis=1) - tl.sum(b_dk * b_k, axis=1)
    b_dg = tl.where(o_t < min(i_t * BT + BT, T) - 1, b_dg, b_dg + b_dg_last)

    if not IS_KGRAD:
        tl.store(dq + o_t[:, None] * (H * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_qk)
    p_dk = dk + o_t[:, None] * (H * K) + o_k[None, :]
    if ACCUM_DK:
        b_dk += tl.load(p_dk, mask=m_qk, other=0.0).to(tl.float32)
    tl.store(p_dk, b_dk.to(dk.dtype.element_ty), mask=m_qk)
    p_dg = dg + o_t * H
    if ACCUM_DG:
        b_dg += tl.load(p_dg, mask=m_t, other=0.0).to(tl.float32)
    tl.store(p_dg, b_dg.to(dg.dtype.element_ty), mask=m_t)


def parattt_chunk_bwd_dqkwg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
    dv: torch.Tensor,
    do: torch.Tensor | None,
    dh: torch.Tensor,
    scale: float = 1.0,
    shifted: bool = False,
    is_kgrad: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    dk_out: torch.Tensor | None = None,
    dw_out: torch.Tensor | None = None,
    dg_out: torch.Tensor | None = None,
    accum_dk: bool = False,
    accum_dw: bool = False,
    accum_dg: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    if g is not None and IS_NVIDIA_HOPPER and TRITON_ABOVE_3_4_0 and not TRITON_ABOVE_3_7_1:
        raise RuntimeError(
            "Triton >= 3.4.0 and < 3.7.1 on Hopper GPUs produces incorrect results for "
            "gated chunk_bwd_dqkwg (see #640). Please upgrade Triton to >= 3.7.1 or "
            "install tilelang: `pip install tilelang`",
        )
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    is_16bit = all(x.element_size() == 2 for x in (q, k, v, do, h, dh, w, dv) if x is not None)
    cap_k = 128 if (IS_AMD and is_16bit) else _tile_cap(is_16bit, k.device.index)
    BK = min(max(triton.next_power_of_2(K), 16), cap_k)
    NK = triton.cdiv(K, BK)

    dq = None if is_kgrad else q.new_empty(B, T, H, K)
    dk = dk_out if dk_out is not None else k.new_empty(B, T, H, K)
    dw = dw_out if dw_out is not None else torch.empty_like(w)
    direct_dg = dg_out is not None and NK == 1
    dg = dg_out if direct_dg else torch.empty(NK, *g.shape, dtype=torch.float32, device=g.device)

    parattt_chunk_bwd_dqkwg_kernel[(NK * NT, B * H)](
        q=q,
        k=k,
        v=v,
        g=g,
        h=h,
        do=v if is_kgrad else do,
        dh=dh,
        dq=dk if is_kgrad else dq,
        dk=dk,
        dw=dw,
        dv=dv,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        B=B,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        SHIFTED=shifted,
        IS_KGRAD=is_kgrad,
        IS_FP32=not is_16bit,
        ACCUM_DK=accum_dk,
        ACCUM_DW=accum_dw,
        ACCUM_DG=accum_dg and direct_dg,
    )
    if direct_dg:
        dg_res = dg_out
    else:
        dg_part = dg[0] if NK == 1 else dg.sum(0)
        if dg_out is not None:
            if accum_dg:
                dg_out.add_(dg_part)
            else:
                dg_out.copy_(dg_part)
            dg_res = dg_out
        else:
            dg_res = dg_part
    return dq, dk, dw, dg_res


# WY forward/backward kernels (w-only, u-only, anchored u, shared key bwd)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in _WY_NUM_WARPS
        for num_stages in _WY_NUM_STAGES
    ],
    key=['H', 'K', 'BT', 'BK', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_compute_w_fwd_kernel(
    k,
    beta,
    g,
    A,
    w,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    b_b = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_g = exp2(tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32))
    b_bg = b_b * b_g
    b_A = tl.load(
        A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :],
        mask=m_t[:, None] & (o_A[None, :] < BT),
        other=0.0,
    )

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        b_k = tl.load(k + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :], mask=m_k, other=0.0)
        b_w = tl.dot(b_A, (b_k * b_bg[:, None]).to(b_k.dtype))
        tl.store(w + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :], b_w.to(w.dtype.element_ty), mask=m_k)


def parattt_compute_w_fwd(
    k: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    B, T, H, K = k.shape
    BT = A.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    w = torch.empty_like(k)
    parattt_compute_w_fwd_kernel[(NT, B * H)](
        k=k,
        beta=beta,
        g=g,
        A=A,
        w=w,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BK=64,
    )
    return w


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in _WY_NUM_WARPS
        for num_stages in _WY_NUM_STAGES
    ],
    key=['H', 'V', 'BT', 'BV', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_compute_u_fwd_kernel(
    v,
    beta,
    A,
    u,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    b_b = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_A = tl.load(
        A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :],
        mask=m_t[:, None] & (o_A[None, :] < BT),
        other=0.0,
    )

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        b_v = tl.load(v + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :], mask=m_v, other=0.0)
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        tl.store(u + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :], b_u.to(u.dtype.element_ty), mask=m_v)


def parattt_compute_u_fwd(
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    B, T, H, V = v.shape
    BT = A.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    u = torch.empty_like(v)
    parattt_compute_u_fwd_kernel[(NT, B * H)](
        v=v,
        beta=beta,
        A=A,
        u=u,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        V=V,
        BT=BT,
        BV=64,
    )
    return u


@triton.heuristics({
    'USE_R': lambda args: args['r'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in _WY_NUM_WARPS
        for num_stages in _WY_NUM_STAGES
    ],
    key=['H', 'V', 'BT', 'BV', 'USE_R', 'IS_VARLEN'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_anchored_u_fwd_kernel(
    p,
    r,
    beta,
    A,
    u,
    cu_seqlens,
    chunk_indices,
    sqrt_K,
    inv_sqrt_K,
    T,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_R: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """
    Fused anchored_target + u = A @ (beta * target):
    beta * (p * (sqrt_K / max(beta, 1e-12)) + r * inv_sqrt_K) = scale_p * p + (beta * inv_sqrt_K) * r.
    """
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    b_b = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_scale_p = tl.where(b_b >= 1e-12, sqrt_K, b_b * (sqrt_K * 1e12))
    b_scale_r = b_b * inv_sqrt_K
    b_A = tl.load(
        A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :],
        mask=m_t[:, None] & (o_A[None, :] < BT),
        other=0.0,
    )

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        b_p = tl.load(p + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :], mask=m_v, other=0.0).to(tl.float32)
        b_vb = b_p * b_scale_p[:, None]
        if USE_R:
            b_r = tl.load(r + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :], mask=m_v, other=0.0).to(tl.float32)
            b_vb += b_r * b_scale_r[:, None]
        b_u = tl.dot(b_A, b_vb.to(A.dtype.element_ty), allow_tf32=False)
        tl.store(u + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :], b_u.to(u.dtype.element_ty), mask=m_v)


def parattt_anchored_u_fwd(
    p: torch.Tensor,
    r: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    sqrt_K: float,
    inv_sqrt_K: float,
    out_dtype: torch.dtype,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    B, T, H, V = p.shape
    BT = A.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    u = torch.empty(B, T, H, V, device=p.device, dtype=out_dtype)
    parattt_anchored_u_fwd_kernel[(NT, B * H)](
        p=p,
        r=r,
        beta=beta,
        A=A,
        u=u,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        sqrt_K=sqrt_K,
        inv_sqrt_K=inv_sqrt_K,
        T=T,
        H=H,
        V=V,
        BT=BT,
        BV=64,
    )
    return u


@triton.heuristics({
    'USE_R': lambda args: args['r'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in _WY_NUM_WARPS
        for num_stages in _WY_NUM_STAGES
    ],
    key=['H', 'V', 'BT', 'BV', 'IS_VARLEN'],
    restore_value=['dA_u', 'db_u'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'BH_TOTAL'])
def parattt_anchored_u_bwd_stage1_kernel(
    p,
    r,
    beta,
    A,
    du,
    do,
    dA_u,
    dp,
    dr,
    db_u,
    dvb_buf,
    dv2_chunk,
    do2_chunk,
    cu_seqlens,
    chunk_indices,
    sqrt_K,
    inv_sqrt_K,
    T,
    BH_TOTAL,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_R: tl.constexpr,
    USE_DAMPING: tl.constexpr,
    ACCUM_DA: tl.constexpr,
    ACCUM_DB: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_tg = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        chunk_slot = i_tg * H + i_h
    else:
        i_t = i_tg
        bos = i_b * T
        chunk_slot = i_tg * BH_TOTAL + i_bh

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_AT = (o_A[:, None] < BT) & m_t[None, :]
    b_b = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_scale_p = tl.where(b_b >= 1e-12, sqrt_K, b_b * (sqrt_K * 1e12))
    b_scale_r = b_b * inv_sqrt_K
    b_dscale_p_db = tl.where(b_b >= 1e-12, 0.0, sqrt_K * 1e12)

    b_AT = tl.load(A + (bos * H + i_h) * BT + o_A[:, None] + o_t[None, :] * (H * BT), mask=m_AT, other=0.0)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    if not USE_DAMPING:
        b_db = tl.zeros([BT], dtype=tl.float32)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        off_tv = (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]

        b_p = tl.load(p + off_tv, mask=m_tv, other=0.0).to(tl.float32)
        b_vb = b_p * b_scale_p[:, None]
        if USE_R:
            b_r = tl.load(r + off_tv, mask=m_tv, other=0.0).to(tl.float32)
            b_vb += b_r * b_scale_r[:, None]
        b_du = tl.load(du + off_tv, mask=m_tv, other=0.0)
        b_dA = tl.dot(b_du, tl.trans(b_vb.to(b_du.dtype)), b_dA)
        b_dvb = tl.dot(b_AT, b_du.to(b_AT.dtype))

        if not USE_DAMPING:
            tl.store(dp + off_tv, (b_dvb * b_scale_p[:, None]).to(dp.dtype.element_ty), mask=m_tv)
            if USE_R:
                tl.store(dr + off_tv, (b_dvb * b_scale_r[:, None]).to(dr.dtype.element_ty), mask=m_tv)
            b_dtarg = b_p * b_dscale_p_db[:, None]
            if USE_R:
                b_dtarg += b_r * inv_sqrt_K
            b_db += tl.sum(b_dvb * b_dtarg, axis=1)
        else:
            tl.store(dvb_buf + off_tv, b_dvb, mask=m_tv)
            b_dv_raw = b_dvb * b_b[:, None]
            b_do = tl.load(do + off_tv, mask=m_tv, other=0.0).to(tl.float32)
            tl.store(dv2_chunk + chunk_slot * V + o_v, tl.sum(b_dv_raw * b_dv_raw, axis=0), mask=m_v)
            tl.store(do2_chunk + chunk_slot * V + o_v, tl.sum(b_do * b_do, axis=0), mask=m_v)

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_dA = tl.where(m_A, b_dA, 0.0)
    p_dA = dA_u + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :]
    m_dA = m_t[:, None] & (o_A[None, :] < BT)
    if ACCUM_DA:
        b_dA += tl.load(p_dA, mask=m_dA, other=0.0).to(tl.float32)
    tl.store(p_dA, b_dA.to(dA_u.dtype.element_ty), mask=m_dA)
    if not USE_DAMPING:
        p_db = db_u + (bos + o_t) * H + i_h
        if ACCUM_DB:
            b_db += tl.load(p_db, mask=m_t, other=0.0).to(tl.float32)
        tl.store(p_db, b_db.to(db_u.dtype.element_ty), mask=m_t)


@triton.jit
def parattt_reduce_varlen_norms_kernel(
    dv2_chunk,
    do2_chunk,
    chunk_offsets,
    dv2_buf,
    do2_buf,
    H: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    i_nh = tl.program_id(0).to(tl.int64)
    i_v = tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H
    c_start = tl.load(chunk_offsets + i_n).to(tl.int64)
    c_end = tl.load(chunk_offsets + i_n + 1).to(tl.int64)
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    b_dv2 = tl.zeros([BV], dtype=tl.float32)
    b_do2 = tl.zeros([BV], dtype=tl.float32)
    for c in tl.range(c_start, c_end):
        off = (c * H + i_h) * V + o_v
        b_dv2 += tl.load(dv2_chunk + off, mask=m_v, other=0.0)
        b_do2 += tl.load(do2_chunk + off, mask=m_v, other=0.0)
    tl.store(dv2_buf + i_nh * V + o_v, b_dv2, mask=m_v)
    tl.store(do2_buf + i_nh * V + o_v, b_do2, mask=m_v)


@triton.heuristics({
    'USE_R': lambda args: args['r'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=1)
        for num_warps in [2, 4]
    ],
    key=['H', 'V', 'BT', 'BV', 'IS_VARLEN'],
    restore_value=['db_u'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_anchored_u_bwd_damp_kernel(
    p,
    r,
    beta,
    dvb_buf,
    dv2_buf,
    do2_buf,
    dp,
    dr,
    db_u,
    cu_seqlens,
    chunk_indices,
    sqrt_K,
    inv_sqrt_K,
    damping,
    eps,
    T,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_R: tl.constexpr,
    ACCUM_DB: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        i_nh = i_n * H + i_h
    else:
        bos = i_b * T
        i_nh = i_bh

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    b_b = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_b_safe = tl.maximum(b_b, 1e-12)
    b_scale_p = tl.where(b_b >= 1e-12, sqrt_K, b_b * (sqrt_K * 1e12))
    b_scale_r = b_b * inv_sqrt_K
    b_p_over_b = sqrt_K / b_b_safe
    b_ge = b_b >= 1e-12
    b_db = tl.zeros([BT], dtype=tl.float32)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        off_tv = (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]

        b_dv2 = tl.load(dv2_buf + i_nh * V + o_v, mask=m_v, other=0.0)
        b_do2 = tl.load(do2_buf + i_nh * V + o_v, mask=m_v, other=0.0)
        b_inv_denom = tl.rsqrt(1.0 + damping * b_dv2 / (b_do2 + eps))

        b_dvb = tl.load(dvb_buf + off_tv, mask=m_tv, other=0.0)
        b_p = tl.load(p + off_tv, mask=m_tv, other=0.0).to(tl.float32)

        tl.store(dp + off_tv, (b_dvb * b_scale_p[:, None] * b_inv_denom[None, :]).to(dp.dtype.element_ty), mask=m_tv)
        b_db_coeff = tl.where(b_ge[:, None], 1.0 - b_inv_denom[None, :], 1.0)
        b_term = b_p * b_p_over_b[:, None] * b_db_coeff
        if USE_R:
            b_r = tl.load(r + off_tv, mask=m_tv, other=0.0).to(tl.float32)
            tl.store(dr + off_tv, (b_dvb * b_scale_r[:, None] * b_inv_denom[None, :]).to(dr.dtype.element_ty), mask=m_tv)
            b_term += b_r * inv_sqrt_K
        b_db += tl.sum(b_dvb * b_term, axis=1)

    p_db = db_u + (bos + o_t) * H + i_h
    if ACCUM_DB:
        b_db += tl.load(p_db, mask=m_t, other=0.0).to(tl.float32)
    tl.store(p_db, b_db.to(db_u.dtype.element_ty), mask=m_t)


def parattt_anchored_u_bwd(
    p: torch.Tensor,
    r: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    du: torch.Tensor,
    do: torch.Tensor,
    sqrt_K: float,
    inv_sqrt_K: float,
    dv_damping: float | None = None,
    dv_damping_eps: float = 1e-12,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    dA_out: torch.Tensor | None = None,
    db_out: torch.Tensor | None = None,
    accum_dA: bool = False,
    accum_db: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    B, T, H, V = p.shape
    BT = A.shape[-1]
    if cu_seqlens is not None:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    use_damping = dv_damping is not None and dv_damping > 0

    dA_u = dA_out if dA_out is not None else torch.empty_like(A)
    dp = torch.empty_like(p)
    dr = torch.empty_like(r) if r is not None else None
    db_u = db_out if db_out is not None else torch.empty_like(beta)

    if use_damping:
        dvb_buf = torch.empty(B, T, H, V, device=p.device, dtype=torch.float32)
        if cu_seqlens is None:
            dv2_chunk = torch.empty(NT, B * H, V, device=p.device, dtype=torch.float32)
            do2_chunk = torch.empty(NT, B * H, V, device=p.device, dtype=torch.float32)
        else:
            dv2_chunk = torch.empty(NT, H, V, device=p.device, dtype=torch.float32)
            do2_chunk = torch.empty(NT, H, V, device=p.device, dtype=torch.float32)
    else:
        dvb_buf = dv2_chunk = do2_chunk = None

    BV_stage1 = 32 if (p.element_size() == 4 and not IS_AMD) else min(64, max(32, triton.next_power_of_2(V)))
    parattt_anchored_u_bwd_stage1_kernel[(NT, B * H)](
        p=p,
        r=r,
        beta=beta,
        A=A,
        du=du,
        do=do,
        dA_u=dA_u,
        dp=dp,
        dr=dr,
        db_u=db_u,
        dvb_buf=dvb_buf,
        dv2_chunk=dv2_chunk,
        do2_chunk=do2_chunk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        sqrt_K=sqrt_K,
        inv_sqrt_K=inv_sqrt_K,
        T=T,
        BH_TOTAL=B * H,
        H=H,
        V=V,
        BT=BT,
        BV=BV_stage1,
        USE_DAMPING=use_damping,
        ACCUM_DA=accum_dA,
        ACCUM_DB=accum_db,
    )
    if use_damping:
        if cu_seqlens is None:
            dv2_buf = dv2_chunk.sum(0).view(B, H, V)
            do2_buf = do2_chunk.sum(0).view(B, H, V)
        else:
            dv2_buf = torch.empty(N, H, V, device=p.device, dtype=torch.float32)
            do2_buf = torch.empty(N, H, V, device=p.device, dtype=torch.float32)
            parattt_reduce_varlen_norms_kernel[(N * H, triton.cdiv(V, 64))](
                dv2_chunk=dv2_chunk,
                do2_chunk=do2_chunk,
                chunk_offsets=chunk_offsets,
                dv2_buf=dv2_buf,
                do2_buf=do2_buf,
                H=H,
                V=V,
                BV=64,
                num_warps=2,
            )
        parattt_anchored_u_bwd_damp_kernel[(NT, B * H)](
            p=p,
            r=r,
            beta=beta,
            dvb_buf=dvb_buf,
            dv2_buf=dv2_buf,
            do2_buf=do2_buf,
            dp=dp,
            dr=dr,
            db_u=db_u,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            sqrt_K=sqrt_K,
            inv_sqrt_K=inv_sqrt_K,
            damping=float(dv_damping),
            eps=float(dv_damping_eps),
            T=T,
            H=H,
            V=V,
            BT=BT,
            BV=64,
            ACCUM_DB=accum_db,
        )
    return dp, dr, db_u, dA_u


@triton.heuristics({
    'HAS_DA_U': lambda args: args['dA_u'] is not None,
    'HAS_DW': lambda args: args['dw'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_SHARED_WY_BWD_TILE_CONFIGS,
    key=['H', 'K', 'BT', 'IS_FP32', 'IS_VARLEN'],
    prune_configs_by={'early_config_prune': _prune_wy_bwd_configs},
    restore_value=['dk', 'db', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_shared_key_wy_bwd_kernel(
    k,
    beta,
    g,
    A,
    dA_u,
    dw,
    dk,
    db,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    HAS_DA_U: tl.constexpr,
    HAS_DW: tl.constexpr,
    IS_FP32: tl.constexpr,
    ACCUM_DK: tl.constexpr,
    ACCUM_DB: tl.constexpr,
    ACCUM_DG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """
    Backward through A = (I + tril(beta * K K^T * G))^{-1} and w = A @ (k * beta * exp2(g)),
    run once across all scans sharing the key factorization.
    """
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_AT = (o_A[:, None] < BT) & m_t[None, :]

    b_b = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_g_exp = exp2(b_g)
    b_AT = tl.load(A + (bos * H + i_h) * BT + o_A[:, None] + o_t[None, :] * (H * BT), mask=m_AT, other=0.0)

    b_db = tl.zeros([BT], dtype=tl.float32)
    b_dg = tl.zeros([BT], dtype=tl.float32)
    if HAS_DA_U:
        b_dA = tl.load(
            dA_u + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :],
            mask=m_t[:, None] & (o_A[None, :] < BT),
            other=0.0,
        ).to(tl.float32)
    else:
        b_dA = tl.zeros([BT, BT], dtype=tl.float32)

    if HAS_DW:
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = m_t[:, None] & (o_k[None, :] < K)
            off_k = (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
            b_k = tl.load(k + off_k, mask=m_k, other=0.0)
            b_kbg = b_k * (b_b * b_g_exp)[:, None]
            b_dw = tl.load(dw + off_k, mask=m_k, other=0.0)
            b_dA = tl.dot(b_dw, tl.trans(b_kbg).to(b_dw.dtype), b_dA)
            b_dkbg = tl.dot(b_AT, b_dw)
            b_dk = b_dkbg * (b_g_exp * b_b)[:, None]
            b_db += tl.sum(b_dkbg * b_k * b_g_exp[:, None], axis=1)
            b_dg += tl.sum(b_dkbg * b_kbg, axis=1)
            if ACCUM_DK:
                b_dk += tl.load(dk + off_k, mask=m_k, other=0.0).to(tl.float32)
            tl.store(dk + off_k, b_dk.to(dk.dtype.element_ty), mask=m_k)

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_dA = tl.where(m_A, b_dA, 0.0)
    b_dA = tl.dot(b_dA.to(b_AT.dtype), b_AT)
    b_dA = tl.dot(b_AT, b_dA.to(b_AT.dtype))
    b_dA *= exp2(b_g[:, None] - b_g[None, :])
    b_dA = tl.where(m_A, -b_dA, 0.0).to(k.dtype.element_ty)

    b_Kgram = tl.zeros([BT, BT], dtype=tl.float32)
    tl.debug_barrier()
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        off_k = (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(k + off_k, mask=m_k, other=0.0)
        b_kb = b_k * b_b[:, None]
        b_Kgram = tl.dot(b_k, tl.trans(b_k), b_Kgram)
        b_dkb = tl.dot(b_dA, b_k)
        b_db += tl.sum(b_dkb * b_k, axis=1)
        b_dk_new = b_dkb * b_b[:, None] + tl.trans(tl.dot(tl.trans(b_kb).to(b_dA.dtype), b_dA))
        if HAS_DW or ACCUM_DK:
            b_dk_new += tl.load(dk + off_k, mask=m_k, other=0.0).to(tl.float32)
        tl.store(dk + off_k, b_dk_new.to(dk.dtype.element_ty), mask=m_k)

    p_db = db + (bos + o_t) * H + i_h
    if ACCUM_DB:
        b_db += tl.load(p_db, mask=m_t, other=0.0).to(tl.float32)
    tl.store(p_db, b_db.to(db.dtype.element_ty), mask=m_t)
    b_AdA = b_dA * (b_Kgram * b_b[:, None])
    b_dg += tl.sum(b_AdA, axis=1) - tl.sum(b_AdA, axis=0)
    p_dg = dg + (bos + o_t) * H + i_h
    if ACCUM_DG:
        b_dg += tl.load(p_dg, mask=m_t, other=0.0).to(tl.float32)
    tl.store(p_dg, b_dg.to(dg.dtype.element_ty), mask=m_t)


def parattt_shared_key_wy_bwd(
    k: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    dA_u: torch.Tensor | None,
    dw: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    dk_out: torch.Tensor | None = None,
    db_out: torch.Tensor | None = None,
    dg_out: torch.Tensor | None = None,
    accum_dk: bool = False,
    accum_db: bool = False,
    accum_dg: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    BT = A.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    is_fp32 = k.element_size() == 4

    dk = dk_out if dk_out is not None else torch.empty_like(k)
    db = db_out if db_out is not None else torch.empty_like(beta)
    dg = dg_out if dg_out is not None else torch.empty_like(g)
    parattt_shared_key_wy_bwd_kernel[(NT, B * H)](
        k=k,
        beta=beta,
        g=g,
        A=A,
        dA_u=dA_u,
        dw=dw,
        dk=dk,
        db=db,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        BT=BT,
        IS_FP32=is_fp32,
        ACCUM_DK=accum_dk,
        ACCUM_DB=accum_db,
        ACCUM_DG=accum_dg,
    )
    return dk, db, dg


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_WY_BWD_TILE_CONFIGS,
    key=['H', 'K', 'V', 'BT', 'IS_FP32', 'IS_VARLEN'],
    prune_configs_by={'early_config_prune': _prune_wy_bwd_configs},
    restore_value=['dk', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def parattt_prepare_wy_repr_bwd_kernel(
    k,
    v,
    beta,
    g,
    A,
    dw,
    du,
    dk,
    dv,
    db,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_FP32: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """
    Full WY backward with BK=BV=64 enabled on AMD MI325X for 16-bit tensors,
    and in-place accumulation into caller-provided `dk` and `dg`.
    """
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_AT = (o_A[:, None] < BT) & m_t[None, :]

    b_b = tl.load(beta + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_g = tl.load(g + (bos + o_t) * H + i_h, mask=m_t, other=0.0).to(tl.float32)
    b_g_exp = exp2(b_g)
    b_AT = tl.load(A + (bos * H + i_h) * BT + o_A[:, None] + o_t[None, :] * (H * BT), mask=m_AT, other=0.0)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    b_db = tl.zeros([BT], dtype=tl.float32)
    b_dg = tl.zeros([BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        off_k = (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(k + off_k, mask=m_k, other=0.0)
        b_kbg = b_k * (b_b * b_g_exp)[:, None]
        b_dw = tl.load(dw + off_k, mask=m_k, other=0.0)
        b_dA = tl.dot(b_dw, tl.trans(b_kbg).to(b_dw.dtype), b_dA)
        b_dkbg = tl.dot(b_AT, b_dw)
        b_dk = b_dkbg * (b_g_exp * b_b)[:, None]
        b_db += tl.sum(b_dkbg * b_k * b_g_exp[:, None], axis=1)
        b_dg += tl.sum(b_dkbg * b_kbg, axis=1)
        # accumulate directly into existing dk from dqkwg
        b_dk += tl.load(dk + off_k, mask=m_k, other=0.0)
        tl.store(dk + off_k, b_dk.to(dk.dtype.element_ty), mask=m_k)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        off_v = (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(v + off_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_du = tl.load(du + off_v, mask=m_v, other=0.0)
        b_dA = tl.dot(b_du, tl.trans(b_vb), b_dA)
        b_dvb = tl.dot(b_AT, b_du)
        b_db += tl.sum(b_dvb * b_v, axis=1)
        tl.store(dv + off_v, (b_dvb * b_b[:, None]).to(dv.dtype.element_ty), mask=m_v)

    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_dA = tl.where(m_A, b_dA, 0.0)
    b_dA = tl.dot(b_dA.to(b_AT.dtype), b_AT)
    b_dA = tl.dot(b_AT, b_dA.to(b_AT.dtype))
    b_dA *= exp2(b_g[:, None] - b_g[None, :])
    b_dA = tl.where(m_A, -b_dA, 0.0).to(k.dtype.element_ty)

    b_Kgram = tl.zeros([BT, BT], dtype=tl.float32)
    tl.debug_barrier()
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        off_k = (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(k + off_k, mask=m_k, other=0.0)
        b_kb = b_k * b_b[:, None]
        b_Kgram = tl.dot(b_k, tl.trans(b_k), b_Kgram)
        b_dkb = tl.dot(b_dA, b_k)
        b_db += tl.sum(b_dkb * b_k, axis=1)
        b_dk = b_dkb * b_b[:, None] + tl.trans(tl.dot(tl.trans(b_kb).to(b_dA.dtype), b_dA))
        b_dk += tl.load(dk + off_k, mask=m_k, other=0.0)
        tl.store(dk + off_k, b_dk.to(dk.dtype.element_ty), mask=m_k)

    tl.store(db + (bos + o_t) * H + i_h, b_db.to(db.dtype.element_ty), mask=m_t)
    b_AdA = b_dA * (b_Kgram * b_b[:, None])
    p_dg = dg + (bos + o_t) * H + i_h
    b_dg += tl.sum(b_AdA, axis=1) - tl.sum(b_AdA, axis=0) + tl.load(p_dg, mask=m_t, other=0.0)
    tl.store(p_dg, b_dg.to(dg.dtype.element_ty), mask=m_t)


def parattt_prepare_wy_repr_bwd_inplace(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    dw: torch.Tensor,
    du: torch.Tensor,
    dk: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = A.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    is_fp32 = k.element_size() == 4 or v.element_size() == 4

    dv = torch.empty_like(v)
    db = torch.empty_like(beta)
    parattt_prepare_wy_repr_bwd_kernel[(NT, B * H)](
        k=k,
        v=v,
        beta=beta,
        g=g,
        A=A,
        dw=dw,
        du=du,
        dk=dk,
        dv=dv,
        db=db,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        IS_FP32=is_fp32,
    )
    return dk, dv, db, dg


# Split-K head-batched weight gradient matmul (zero-copy on [B, T, H, K])


@fla_cache_autotune(
    configs=[
        triton.Config({'BM': BM}, num_warps=num_warps, num_stages=num_stages)
        for BM in [64, 128]
        for num_warps in ([4] if BLACKWELL_8_WARP_RACE else [4, 8])
        for num_stages in ([1, 2] if IS_AMD else [2, 3])
    ],
    key=['H', 'K', 'V', 'BK', 'BV', 'IS_FP32'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['M', 'CHUNK_M'])
def parattt_head_grad_w_kernel(
    a,
    b,
    part,
    scale,
    M,
    CHUNK_M,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BM: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Compute part[s, h, k, v] = scale * sum_{m in slice s} a[m, h, k] * b[m, h, v]."""
    i_s = tl.program_id(0).to(tl.int64)
    i_kv = tl.program_id(1).to(tl.int64)
    i_h = tl.program_id(2).to(tl.int64)

    NV = tl.cdiv(V, BV)
    i_k = i_kv // NV
    i_v = i_kv % NV

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V

    m_start = i_s * CHUNK_M
    m_end = tl.minimum(m_start + CHUNK_M, M)

    acc = tl.zeros([BK, BV], dtype=tl.float32)
    for m_off in tl.range(m_start, m_end, BM):
        o_m = m_off + tl.arange(0, BM)
        m_m = o_m < m_end
        b_a = tl.load(a + (o_m * H + i_h)[:, None] * K + o_k[None, :], mask=m_m[:, None] & m_k[None, :], other=0.0)
        b_b = tl.load(b + (o_m * H + i_h)[:, None] * V + o_v[None, :], mask=m_m[:, None] & m_v[None, :], other=0.0)
        acc = tl.dot(tl.trans(b_a), b_b.to(b_a.dtype), acc)

    acc = acc * scale
    p_out = part + ((i_s * H + i_h) * K + o_k[:, None]) * V + o_v[None, :]
    tl.store(p_out, acc, mask=m_k[:, None] & m_v[None, :])


def parattt_head_grad_w(
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float = 1.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Compute `scale * einsum('...hk,...hv->hkv', a, b)` directly on `[B, T, H, K]` and `[B, T, H, V]`
    with split-K parallelism across the token dimension and zero input transposes/copies.
    """
    H, K = a.shape[-2], a.shape[-1]
    V = b.shape[-1]
    M = a.numel() // (H * K)
    a_c = a.contiguous()
    b_c = b.contiguous()
    is_fp32 = a_c.element_size() == 4
    cap = 64 if (not is_fp32 or check_shared_mem('ada')) else 32
    BK = min(max(triton.next_power_of_2(K), 16), cap)
    BV = min(max(triton.next_power_of_2(V), 16), cap)
    nk = triton.cdiv(K, BK)
    nv = triton.cdiv(V, BV)

    base_blocks = H * nk * nv
    target_blocks = 512 if IS_AMD else 256
    splits = max(1, min(32, triton.cdiv(M, 256), (target_blocks + base_blocks - 1) // max(base_blocks, 1)))
    chunk_m = triton.cdiv(M, splits)
    # align chunk_m to 64 when splitting so slices match BM
    if splits > 1:
        chunk_m = triton.cdiv(chunk_m, 64) * 64
        splits = triton.cdiv(M, chunk_m)

    part = torch.empty(splits, H, K, V, device=a.device, dtype=torch.float32)
    parattt_head_grad_w_kernel[(splits, nk * nv, H)](
        a=a_c,
        b=b_c,
        part=part,
        scale=float(scale),
        M=M,
        CHUNK_M=chunk_m,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        IS_FP32=is_fp32,
    )
    out = part[0] if splits == 1 else part.sum(0)
    return out.to(out_dtype) if out_dtype is not None else out
