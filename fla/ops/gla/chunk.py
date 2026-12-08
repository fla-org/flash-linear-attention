# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
from fla.ops.gla.chunk_bwd_h import chunk_gla_bwd_dh_dv
from fla.ops.gla.chunk_bwd_intra import (
    chunk_gla_bwd_dqk_intra,
    chunk_gla_bwd_dqkg_intra_safe,
    chunk_gla_bwd_kernel_intra,
    chunk_gla_bwd_kernel_intra_safe_gate,
)
from fla.ops.gla.chunk_fwd_h import chunk_gla_fwd_h_o
from fla.ops.gla.chunk_fwd_intra import chunk_gla_fwd_intra_gk
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.cumsum import chunk_local_cumsum
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import (
    IS_BF16X3_SUPPORTED,
    IS_NVIDIA,
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    IS_TF32_SUPPORTED,
    TRITON_ABOVE_3_6_0,
    TRITON_ABOVE_3_8_0,
    autotune_cache_kwargs,
    check_shared_mem,
    input_guard,
)

BK_LIST = [32, 64, 128] if check_shared_mem('ampere') else ([32, 64] if check_shared_mem() else [16, 32])
BV_LIST = [64, 128] if check_shared_mem('ampere') else [16, 32]
DV_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')
BWD_SAFE_MAX_CHUNKS = 1280 if IS_NVIDIA_BLACKWELL else 1024

__all__ = [
    'ChunkGLAFunction',
    'chunk_gla',
    'chunk_gla_bwd',
    'chunk_gla_bwd_dA',
    'chunk_gla_bwd_dqk_intra',
    'chunk_gla_bwd_dqkg',
    'chunk_gla_bwd_dv',
    'chunk_gla_bwd_kernel_dA',
    'chunk_gla_bwd_kernel_dv',
    'chunk_gla_bwd_kernel_inter',
    'chunk_gla_bwd_kernel_intra',
    'chunk_gla_bwd_kernel_intra_safe_gate',
    'chunk_gla_fwd',
    'chunk_gla_fwd_intra_gk',
    'chunk_gla_fwd_kernel_o',
    'chunk_gla_fwd_o_gk',
]


def _prune_gla_fwd_o_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    K, V = args['K'], args['V']
    min_bk = min(c.kwargs['BK'] for c in configs)
    min_bv = min(c.kwargs['BV'] for c in configs)
    max_bk = max(min_bk, triton.next_power_of_2(K))
    max_bv = max(min_bv, triton.next_power_of_2(V))
    return [
        c for c in configs
        if c.kwargs['BK'] <= max_bk and c.kwargs['BV'] <= max_bv
    ]


def _prune_gla_bwd_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    K, V = args['K'], args['V']
    min_bk = min(c.kwargs['BK'] for c in configs)
    min_bv = min(c.kwargs['BV'] for c in configs)
    max_bk = max(min_bk, triton.next_power_of_2(K))
    max_bv = max(min_bv, triton.next_power_of_2(V))
    return [
        c for c in configs
        if c.kwargs['BK'] <= max_bk and c.kwargs['BV'] <= max_bv
    ]


def _prune_gla_bwd_inter_configs(configs, nargs, **kwargs):
    configs = _prune_gla_bwd_configs(configs, nargs, **kwargs)
    args = {**(nargs or {}), **kwargs}
    if IS_NVIDIA_HOPPER and TRITON_ABOVE_3_6_0 and not TRITON_ABOVE_3_8_0 and args['STATE_V_FIRST']:
        # avoid a Hopper ptxas WGMMA miscompile: https://github.com/triton-lang/triton/issues/11366
        configs = [c for c in configs if c.kwargs['BK'] != 32 or c.num_warps != 4]
    return configs


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BK_LIST
        for BV in BV_LIST
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
        if not (BK == 128 and (num_warps < 4 or num_stages > 3 or (BV == 128 and num_stages > 2)))
    ],
    key=['BT', 'HV', 'STATE_V_FIRST', 'K', 'V'],
    prune_configs_by={'early_config_prune': _prune_gla_fwd_o_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_fwd_kernel_o(
    q,
    v,
    g,
    h,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        i_tg = i_t.to(tl.int64)
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = (i_b * NT + i_t).to(tl.int64)
        bos, eos = (i_b * T).to(tl.int64), (i_b * T + T).to(tl.int64)

    m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]

    q += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    v += (bos * HV + i_hv) * V
    o += (bos * HV + i_hv) * V
    h += (i_tg * HV + i_hv).to(tl.int64) * K * V
    A += (bos * HV + i_hv) * BT

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    o_i = tl.arange(0, BT)
    m_t = o_t < T
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]
    m_A = m_t[:, None] & m_s
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_qk = m_t[:, None] & m_k[None, :]
        p_q = q + o_t[:, None] * (H * K) + o_k[None, :]
        p_g = g + o_t[:, None] * (HV * K) + o_k[None, :]
        if STATE_V_FIRST:
            p_h = h + o_v[:, None] * K + o_k[None, :]
            m_h = m_v[:, None] & m_k[None, :]
        else:
            p_h = h + o_k[:, None] * V + o_v[None, :]
            m_h = m_k[:, None] & m_v[None, :]

        # [BT, BK]
        b_q = tl.load(p_q, mask=m_qk, other=0.0)
        b_g = tl.load(p_g, mask=m_qk, other=0.0).to(tl.float32)
        b_qg = (b_q * exp2(b_g)).to(b_q.dtype)
        b_h = tl.load(p_h, mask=m_h, other=0.0)
        if i_k >= 0:
            if STATE_V_FIRST:
                b_o = tl.dot(b_qg, tl.trans(b_h).to(b_qg.dtype), b_o)
            else:
                b_o = tl.dot(b_qg, b_h.to(b_qg.dtype), b_o)
    b_o *= scale
    p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
    p_o = o + o_t[:, None] * (HV * V) + o_v[None, :]
    p_A = A + o_t[:, None] * (HV * BT) + o_i[None, :]
    b_v = tl.load(p_v, mask=m_tv, other=0.0)
    b_A = tl.load(p_A, mask=m_A, other=0.0).to(b_v.dtype)
    b_o = tl.dot(b_A, b_v, b_o)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['BV', 'BT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_dA(
    v,
    do,
    dA,
    cu_seqlens,
    chunk_indices,
    scale,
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
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos

    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    o_t = i_t * BT + tl.arange(0, BT)
    o_i = tl.arange(0, BT)
    m_t = o_t < T
    m_A = m_t[:, None] & (o_i[None, :] < BT)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        p_do = do + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        p_v = v + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        b_dA = tl.dot(b_do, tl.trans(b_v), b_dA)

    p_dA = dA + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_i[None, :]
    m_s = tl.arange(0, BT)[:, None] >= tl.arange(0, BT)[None, :]
    b_dA = tl.where(m_s, b_dA * scale, 0.)
    tl.store(p_dA, b_dA.to(p_dA.dtype.element_ty), mask=m_A)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BK_LIST
        for BV in BV_LIST
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
        if not (BK == 128 and (num_warps < 4 or num_stages > 3 or (BV == 128 and num_stages > 2)))
    ] + [
        triton.Config({'BK': BK, 'BV': 128}, num_warps=4, num_stages=2, maxnreg=168)
        for BK in ([64, 128] if IS_NVIDIA and 128 in BV_LIST else [])
    ],
    key=['BT', 'STATE_V_FIRST', 'K', 'V'],
    prune_configs_by={'early_config_prune': _prune_gla_bwd_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_dv(
    k,
    g,
    A,
    do,
    dh,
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
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    i_v, i_t = unflatten_program_id(tl.cdiv(V, BV))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    o_i = tl.arange(0, BT)
    m_t = o_t < T
    m_v = o_v < V
    m_tv = m_t[:, None] & m_v[None, :]
    # load row-major A and transpose in registers so global memory reads stay coalesced
    p_A = A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_i[None, :]
    p_do = do + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
    p_dv = dv + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
    b_A = tl.load(p_A, mask=m_t[:, None], other=0.0).to(tl.float32)
    b_do = tl.load(p_do, mask=m_tv, other=0.0)

    m_A = (o_i[:, None] >= o_i[None, :]) & (m_t[:, None] & m_t[None, :])
    # bf16x3 matches FP32 precision for A^T @ do while executing on Tensor Cores instead of CUDA cores
    b_dv = tl.dot(tl.trans(tl.where(m_A, b_A, 0.0)), b_do.to(tl.float32), input_precision=DV_DOT_PRECISION)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]

        p_k = k + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_gk = g + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_gn = g + (bos + min(i_t * BT + BT, T) - 1) * H * K + i_h * K + o_k

        b_k = tl.load(p_k, mask=m_tk, other=0.0)
        b_gk = tl.load(p_gk, mask=m_tk, other=0.0).to(tl.float32)
        b_gn = tl.load(p_gn, mask=m_k, other=0.0).to(tl.float32)
        b_k = (b_k * tl.where(m_t[:, None], exp2(tl.where(m_t[:, None], b_gn[None, :] - b_gk, 0.0)), 0.0)).to(b_k.dtype)

        if STATE_V_FIRST:
            p_dh = dh + (i_tg * H + i_h) * K * V + o_v[:, None] * K + o_k[None, :]
            b_dh = tl.trans(tl.load(p_dh, mask=m_v[:, None] & m_k[None, :], other=0.0))
        else:
            p_dh = dh + (i_tg * H + i_h) * K * V + o_k[:, None] * V + o_v[None, :]
            b_dh = tl.load(p_dh, mask=m_k[:, None] & m_v[None, :], other=0.0)

        b_dv = tl.dot(b_k, b_dh.to(b_k.dtype), b_dv)

    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_tv)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BK_LIST
        for BV in BV_LIST
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
        if not (BK == 128 and (num_warps < 4 or num_stages > 3 or (BV == 128 and num_stages > 2)))
    ],
    key=['H', 'K', 'V', 'BT', 'IS_VARLEN', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_gla_bwd_inter_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_inter(
    q,
    k,
    v,
    g,
    h,
    do,
    dh,
    dq,
    dk,
    dq2,
    dk2,
    dg,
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
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    i_k, i_t = unflatten_program_id(tl.cdiv(K, BK))
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    g += (bos * H + i_h) * K
    h += (i_tg * H + i_h) * K * V
    do += (bos * H + i_h) * V
    dh += (i_tg * H + i_h) * K * V
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dq2 += (bos * H + i_h) * K
    dk2 += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    m_tk = m_t[:, None] & m_k[None, :]
    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_dgk = tl.zeros([BK], dtype=tl.float32)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
        p_do = do + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_tv, other=0.0)
        b_do = tl.load(p_do, mask=m_tv, other=0.0)
        if STATE_V_FIRST:
            m_vk = m_v[:, None] & m_k[None, :]
            b_h = tl.load(h + o_v[:, None] * K + o_k[None, :], mask=m_vk, other=0.0)
            b_dh = tl.load(dh + o_v[:, None] * K + o_k[None, :], mask=m_vk, other=0.0)
            b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
            b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
            b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), b_dk)
        else:
            # load [BK, BV] row-major coalesced and transpose in registers
            m_kv = m_k[:, None] & m_v[None, :]
            b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_kv, other=0.0)
            b_dh = tl.load(dh + o_k[:, None] * V + o_v[None, :], mask=m_kv, other=0.0)
            b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=1)
            b_dq = tl.dot(b_do, tl.trans(b_h).to(b_do.dtype), b_dq)
            b_dk = tl.dot(b_v, tl.trans(b_dh).to(b_v.dtype), b_dk)

    # load gate tiles after the V loop so they stay out of the matmul live range
    p_gk = g + o_t[:, None] * (H * K) + o_k[None, :]
    b_gk = tl.load(p_gk, mask=m_tk, other=0.0).to(tl.float32)
    p_gn = g + (min(T, i_t * BT + BT) - 1) * H * K + o_k
    b_gn = tl.load(p_gn, mask=m_k, other=0.0).to(tl.float32)
    b_dgk *= exp2(b_gn)
    b_dq = b_dq * (scale * tl.where(m_t[:, None], exp2(b_gk), 0.0))
    b_dk = b_dk * tl.where(m_t[:, None], exp2(tl.where(m_t[:, None], b_gn[None, :] - b_gk, 0.0)), 0.0)
    p_q = q + o_t[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
    p_dq = dq + o_t[:, None] * (H * K) + o_k[None, :]
    p_dk = dk + o_t[:, None] * (H * K) + o_k[None, :]
    b_q = tl.load(p_q, mask=m_tk, other=0.0)
    b_k = tl.load(p_k, mask=m_tk, other=0.0)
    b_dgk += tl.sum(b_dk * b_k, axis=0)
    b_dq += tl.load(p_dq, mask=m_tk, other=0.0)
    b_dk += tl.load(p_dk, mask=m_tk, other=0.0)

    # store dq2/dk2 before reverse cumsum to keep their live range out of the scan
    p_dq2 = dq2 + o_t[:, None] * (H * K) + o_k[None, :]
    p_dk2 = dk2 + o_t[:, None] * (H * K) + o_k[None, :]
    tl.store(p_dq2, b_dq.to(p_dq2.dtype.element_ty), mask=m_tk)
    tl.store(p_dk2, b_dk.to(p_dk2.dtype.element_ty), mask=m_tk)

    b_dg = b_q * b_dq - b_k * b_dk
    b_dg = tl.cumsum(tl.where(m_tk, b_dg, 0.0), axis=0, reverse=True) + b_dgk[None, :]
    p_dg = dg + o_t[:, None] * (H * K) + o_k[None, :]
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_tk)


@dispatch
def chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    scale: float,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
):
    B, T, H, K, HV, V = *q.shape, v.shape[2], v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    # varlen calls keep zeros: vllm pads v, and the graph path skips padding chunks;
    # otherwise the kernel writes every element of o
    o = torch.zeros_like(v) if cu_seqlens is not None else torch.empty_like(v)
    def grid(meta): return (triton.cdiv(V, meta['BV']) * NT, B * HV)
    chunk_gla_fwd_kernel_o[grid](
        q=q,
        v=v,
        g=g,
        h=h,
        o=o,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        USE_GRAPH=use_graph,
    )
    return o


@dispatch
def chunk_gla_bwd_dA(
    v: torch.Tensor,
    do: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, V = v.shape
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    max_bv = 128 if check_shared_mem('hopper', v.device.index) else 64
    BV = min(max_bv, max(16, triton.next_power_of_2(V)))

    dA = v.new_empty(B, T, H, BT, dtype=torch.float)
    if NT == 0:
        return dA
    grid = (NT, B * H)
    chunk_gla_bwd_kernel_dA[grid](
        v=v,
        do=do,
        dA=dA,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        V=V,
        BT=BT,
        BV=BV,
    )
    return dA


@dispatch
def chunk_gla_bwd_dv(
    k: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
):
    B, T, H, K, V = *k.shape, do.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dv = torch.empty_like(do)
    if NT == 0:
        return dv

    def grid(meta): return (triton.cdiv(V, meta['BV']) * NT, B * H)
    chunk_gla_bwd_kernel_dv[grid](
        k=k,
        g=g,
        A=A,
        do=do,
        dh=dh,
        dv=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
    )
    return dv


@dispatch
def chunk_gla_bwd_dqkg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = None,
):
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dg = torch.empty_like(g)
    dq2 = torch.empty_like(dq, dtype=output_dtype if output_dtype is not None else dq.dtype)
    dk2 = torch.empty_like(dk, dtype=output_dtype if output_dtype is not None else dk.dtype)
    if NT == 0:
        return dq2, dk2, dg

    def grid(meta): return (triton.cdiv(K, meta['BK']) * NT, B * H)
    chunk_gla_bwd_kernel_inter[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        h=h,
        do=do,
        dh=dh,
        dq=dq,
        dk=dk,
        dq2=dq2,
        dk2=dk2,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
    )
    return dq2, dk2, dg


def chunk_gla_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    return_h: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    if g_cumsum is None:
        g_cumsum = chunk_local_cumsum(
            g,
            chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    B, T, H, K = q.shape
    N = B if cu_seqlens is None else max(1, len(cu_seqlens) - 1)
    NT = (
        triton.cdiv(T, chunk_size)
        if cu_seqlens is None
        else (len(chunk_indices) if chunk_indices is not None else triton.cdiv(T, chunk_size) + N)
    )
    max_seq_chunks = NT if cu_seqlens is None else triton.cdiv(NT, N)

    can_fuse = IS_TF32_SUPPORTED and q.dtype in (torch.bfloat16, torch.float16) and q.dtype == k.dtype == v.dtype
    fuse_h_o = can_fuse and not return_h and K <= 64 and max_seq_chunks <= 16

    # intra A is kept in fp32
    A = chunk_gla_fwd_intra_gk(
        q=q,
        k=k,
        g=g_cumsum,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
    )

    if fuse_h_o:
        o, ht = chunk_gla_fwd_h_o(
            q=q,
            k=k,
            v=v,
            g=g_cumsum,
            A=A,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
        h = None
    else:
        h, ht = chunk_fwd_h(
            k=k,
            v=v,
            g=None,
            gk=g_cumsum,
            gv=None,
            h0=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            states_in_fp32=False,
            state_v_first=state_v_first,
            chunk_indices=chunk_indices,
        )
        o = chunk_gla_fwd_o_gk(
            q=q,
            v=v,
            g=g_cumsum,
            A=A,
            h=h,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            state_v_first=state_v_first,
        )
    return g_cumsum, A, h, ht, o


def chunk_gla_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor,
    h: torch.Tensor,
    A: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    output_dtype: torch.dtype | None = None,
):
    if g_cumsum is None:
        g_cumsum = chunk_local_cumsum(
            g,
            chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    B, T, H, K = q.shape
    V = v.shape[-1]
    N = B if cu_seqlens is None else max(1, len(cu_seqlens) - 1)
    NT = (
        triton.cdiv(T, chunk_size)
        if cu_seqlens is None
        else (len(chunk_indices) if chunk_indices is not None else triton.cdiv(T, chunk_size) + N)
    )
    max_seq_chunks = NT if cu_seqlens is None else triton.cdiv(NT, N)
    num_chunks = B * NT * H

    can_fuse = (
        IS_TF32_SUPPORTED
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == k.dtype == v.dtype == do.dtype
    )
    fuse_dh_dv = can_fuse and K <= 64 and max_seq_chunks <= 16
    fuse_dqkg_intra_safe = (
        can_fuse
        and safe_gate
        and chunk_size == 64
        and K <= 64
        and V <= 64
        and num_chunks <= BWD_SAFE_MAX_CHUNKS
    )

    if h is None:
        h, _ = chunk_fwd_h(
            k=k,
            v=v,
            g=None,
            gk=g_cumsum,
            gv=None,
            h0=initial_state,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            states_in_fp32=True,
            state_v_first=state_v_first,
            chunk_indices=chunk_indices,
        )

    if fuse_dh_dv:
        dh, dh0, dv = chunk_gla_bwd_dh_dv(
            q=q,
            k=k,
            g=g_cumsum,
            A=A,
            do=do,
            scale=scale,
            h0=initial_state,
            dht=dht,
            state_v_first=state_v_first,
            states_in_fp32=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
    else:
        dh, dh0 = chunk_bwd_dh(
            q=q,
            k=k,
            v=v,
            g=None,
            gk=g_cumsum,
            gv=None,
            do=do,
            h0=initial_state,
            dht=dht,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            states_in_fp32=True,
            state_v_first=state_v_first,
            chunk_indices=chunk_indices,
        )
        dv = chunk_gla_bwd_dv(
            k=k,
            g=g_cumsum,
            A=A,
            do=do,
            dh=dh,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            state_v_first=state_v_first,
        )

    if fuse_dqkg_intra_safe:
        dq, dk, dg = chunk_gla_bwd_dqkg_intra_safe(
            q=q,
            k=k,
            v=v,
            h=h,
            g=g_cumsum,
            do=do,
            dh=dh,
            scale=scale,
            lower_bound=lower_bound,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            output_dtype=output_dtype,
        )
    else:
        dA = chunk_gla_bwd_dA(
            v=v,
            do=do,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        dq, dk = chunk_gla_bwd_dqk_intra(
            q=q,
            k=k,
            g=g_cumsum,
            dA=dA,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
        )
        dq, dk, dg = chunk_gla_bwd_dqkg(
            q=q,
            k=k,
            v=v,
            h=h,
            g=g_cumsum,
            do=do,
            dh=dh,
            dq=dq,
            dk=dk,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            state_v_first=state_v_first,
            output_dtype=output_dtype,
        )
    return dq, dk, dv, dg, dh0


class ChunkGLAFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        q,
        k,
        v,
        g,
        scale,
        initial_state,
        output_final_state,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        return_intermediate_states,
        safe_gate,
        lower_bound,
    ):
        chunk_size = min(64, max(16, triton.next_power_of_2(q.shape[1])))
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens,
                chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
        else:
            chunk_indices = None

        g_cumsum, A, h, ht, o = chunk_gla_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            g_cumsum=None,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            return_h=return_intermediate_states,
        )
        if return_intermediate_states:
            return o, ht, h
        # recompute g_cumsum in bwd pass
        if g.dtype != torch.float:
            g_cumsum = None
        else:
            g = None
        ctx.save_for_backward(q, k, v, g, g_cumsum, initial_state, A, chunk_indices)
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        ctx.cu_seqlens = cu_seqlens
        ctx.state_v_first = state_v_first
        ctx.safe_gate = safe_gate
        ctx.lower_bound = lower_bound
        return o, ht

    @staticmethod
    @input_guard
    def backward(ctx, do, dht):
        q, k, v, g, g_cumsum, initial_state, A, chunk_indices = ctx.saved_tensors
        chunk_size, scale, cu_seqlens = ctx.chunk_size, ctx.scale, ctx.cu_seqlens
        dq, dk, dv, dg, dh0 = chunk_gla_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            g_cumsum=g_cumsum,
            scale=scale,
            initial_state=initial_state,
            h=None,
            A=A,
            do=do,
            dht=dht,
            state_v_first=ctx.state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=ctx.safe_gate,
            lower_bound=ctx.lower_bound,
            output_dtype=q.dtype if q.dtype == k.dtype else None,
        )
        return dq.to(q), dk.to(k), dv.to(v), dg, None, dh0, None, None, None, None, None, None, None


@torch.compiler.disable
def chunk_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: int | None = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    return_intermediate_states: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        g (torch.Tensor):
            Forget gates of shape `[B, T, H, K]`.
        scale (Optional[float]):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` (or `[N, H, V, K]` if `state_v_first=True`)
            for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`
            (or `[N, H, V, K]` if `state_v_first=True`). Default: `False`.
        state_v_first (Optional[bool]):
            Store the recurrent state in V-first `[V, K]` layout instead of the default `[K, V]`. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        return_intermediate_states (bool, Optional):
            Return the recurrent state entering each chunk as a third output.
            Requires `torch.no_grad()` or `torch.inference_mode()`; backward is unsupported. Default: `False`.
        safe_gate (bool, Optional):
            Enable Tensor Core acceleration on diagonal 16x16 intra-chunk blocks for bounded log-gates
            (e.g., ``g`` clamped to ``[lower_bound, 0]`` with ``lower_bound >= -5``). Default: `False`.
        lower_bound (Optional[float]):
            Optional log-space lower bound in ``[-5, 0)`` used to calibrate the causal diagonal anchor shift
            when ``safe_gate=True``. When ``None``, a default shift of 2.0 per step is used. Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` (or `[N, H, V, K]` if `state_v_first=True`)
            if `output_final_state=True` else `None`.
        h (torch.Tensor):
            Returned only when `return_intermediate_states=True`, with shape `[B, NT, H, K, V]`
            (or `[B, NT, H, V, K]` if `state_v_first=True`) and dtype `k.dtype`.
            Each entry is the state before its chunk; the first entry is the initial state or zero.
            The chunk size is `min(64, max(16, next_power_of_2(T)))` and `NT = ceil(T / chunk_size)`.
            For variable-length inputs, `B=1` and `NT` is the sum of per-sequence chunk counts,
            with entries ordered by sequence and then chunk. The final state is returned separately.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gla import chunk_gla
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = torch.randn(B, T, H, K, device='cuda')
        >>> v = torch.randn(B, T, H, V, device='cuda')
        >>> g = F.logsigmoid(torch.randn(B, T, H, K, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, device='cuda')
        >>> o, ht = chunk_gla(
            q, k, v, g,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, g = map(lambda x: rearrange(x, 'b t h d -> 1 (b t) h d'), (q, k, v, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = chunk_gla(
            q, k, v, g,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    if return_intermediate_states:
        assert not torch.is_grad_enabled(), "return_intermediate_states requires gradients to be disabled"
    if lower_bound is not None and not (-5 <= lower_bound < 0):
        raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if initial_state is not None:
        assert initial_state.dtype == torch.float32, "initial_state must be in float32."
    assert q.shape == k.shape == g.shape, "q, k, g must have the same shape."
    assert v.shape == (*q.shape[:3], v.shape[-1]), "v must be of shape (batch size, seq len, num of head, head dim)."
    return ChunkGLAFunction.apply(
        q,
        k,
        v,
        g,
        scale,
        initial_state,
        output_final_state,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        return_intermediate_states,
        safe_gate,
        lower_bound,
    )
