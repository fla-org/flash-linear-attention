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
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import (
    IS_BF16X3_SUPPORTED,
    IS_NVIDIA,
    IS_NVIDIA_BLACKWELL,
    autotune_cache_kwargs,
    check_shared_mem,
    maxnreg_kwargs,
)

# use bf16x3 on safe-gate diagonal blocks to match FP32 Tensor Core accuracy on long contexts
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')
BV_FUSED_LIST = [64] if check_shared_mem('ampere') else [32, 64]


def _prune_bwd_intra_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    max_bk = max(32, triton.next_power_of_2(args['K']))
    return [c for c in configs if c.kwargs['BK'] <= max_bk]


def _prune_bwd_dqkg_intra_safe_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    max_bv = max(min(BV_FUSED_LIST), triton.next_power_of_2(args['V']))
    return [c for c in configs if c.kwargs['BV'] <= max_bv]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK, num_warps in [(32, 2), (32, 4), (64, 2), (64, 4)]
        for num_stages in [2, 3]
    ],
    key=['K', 'NC', 'BT'],
    prune_configs_by={'early_config_prune': _prune_bwd_intra_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_intra(
    q,
    k,
    g,
    dA,
    dq,
    dk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Intra-chunk backward for arbitrary unbounded log-gates.

    Runs the future-block ``dk`` loop first with coalesced row loads + in-register transpose,
    and merges the diagonal ``dq``/``dk`` loops into one pass sharing a single ``exp2`` per step.
    """
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_k, i_i = i_kc // NC, i_kc % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos
    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    o_Ai = i_i * BC + o_i
    m_c = o_c < T
    m_Ai = o_Ai < BT
    m_ck = m_c[:, None] & m_k[None, :]
    i_te = min(i_ti + BC, T) - 1

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    dA += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K

    # run the future-block dk loop first while only b_dk is live to cut peak register pressure
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    NC_eff = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC_eff - 1:
        b_gn_end = tl.load(g + i_te * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC_eff):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = m_j[:, None] & m_Ai[None, :]

            b_q = tl.load(q + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
            b_gq = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_qg = b_q * tl.where(m_j[:, None], exp2(tl.where(m_j[:, None], b_gq - b_gn_end, 0.0)), 0.0)
            # load row-contiguous tiles and transpose in registers to keep dA loads coalesced
            b_dA = tl.trans(tl.load(dA + o_j[:, None] * (H * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dk = tl.dot(b_dA, b_qg, b_dk)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_gn = tl.load(g + i_ti * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
    if i_i > 0:
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            o_Aj = i_j * BC + o_i
            m_dAf = m_c[:, None] & (o_Aj[None, :] < BT)

            # prior sub-chunks (i_j < i_i) are strictly within T since i_ti < T
            b_k = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kg = b_k * exp2(b_gn - b_gk)
            b_dA = tl.load(dA + o_c[:, None] * (H * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
            b_dq = tl.dot(b_dA, b_kg, b_dq)

    b_g = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
    if i_i < NC_eff - 1:
        b_gn_end = tl.load(g + i_te * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_dk *= tl.where(m_c[:, None], exp2(tl.where(m_c[:, None], b_gn_end - b_g, 0.0)), 0.0)
    if i_i > 0:
        b_dq *= tl.where(m_c[:, None], exp2(tl.where(m_c[:, None], b_g - b_gn, 0.0)), 0.0)

    o_dA = o_c * (H * BT) + i_i * BC
    o_dAt = i_ti * (H * BT) + i_i * BC + o_i
    p_qj = q + i_ti * (H * K) + o_k
    p_kj = k + i_ti * (H * K) + o_k
    p_gkj = g + i_ti * (H * K) + o_k
    for j in range(0, min(BC, T - i_ti)):
        m_i = (o_i >= j) & m_c
        m_it = (o_i <= j) & m_c
        b_dAq = tl.load(dA + o_dA + j, mask=m_i, other=0.0)
        b_dAk = tl.load(dA + o_dAt + j * (H * BT), mask=m_it, other=0.0)
        b_qj = tl.load(p_qj, mask=m_k, other=0.0).to(tl.float32)
        b_kj = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
        # lower triangle (o_i >= j) uses G_i - G_j <= 0; upper triangle (o_i < j) uses G_j - G_i <= 0
        b_g_diff = tl.where(m_i[:, None], b_g - b_gkj[None, :], b_gkj[None, :] - b_g)
        b_g_exp = exp2(tl.where(m_c[:, None], b_g_diff, 0.0))
        b_dq += tl.where(m_i[:, None], b_dAq[:, None] * b_kj[None, :] * b_g_exp, 0.0)
        b_dk += tl.where(m_it[:, None], b_dAk[:, None] * b_qj[None, :] * b_g_exp, 0.0)
        p_qj += H * K
        p_kj += H * K
        p_gkj += H * K

    tl.store(dq + o_c[:, None] * (H * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_ck)
    tl.store(dk + o_c[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_ck)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK, num_warps in [(32, 1), (32, 2), (64, 2), (64, 4)]
        for num_stages in [2, 3]
    ] + [
        triton.Config({'BK': 64}, num_warps=4, num_stages=num_stages, maxnreg=128)
        for num_stages in ([2, 3] if IS_NVIDIA else [])
    ],
    key=['K', 'NC', 'BT'],
    prune_configs_by={'early_config_prune': _prune_bwd_intra_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_intra_safe_gate(
    q,
    k,
    g,
    dA,
    dq,
    dk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Intra-chunk backward using shifted-anchor Tensor Core dots on diagonal 16x16 blocks."""
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_k, i_i = i_kc // NC, i_kc % NC
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos
    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    o_Ai = i_i * BC + o_i
    m_c = o_c < T
    m_Ai = o_Ai < BT
    m_ck = m_c[:, None] & m_k[None, :]
    i_te = min(i_ti + BC, T) - 1

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    dA += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K

    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    NC_eff = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC_eff - 1:
        b_gn_end = tl.load(g + i_te * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC_eff):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = m_j[:, None] & m_Ai[None, :]

            b_q = tl.load(q + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
            b_gq = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_qg = b_q * tl.where(m_j[:, None], exp2(tl.where(m_j[:, None], b_gq - b_gn_end, 0.0)), 0.0)
            b_dA = tl.trans(tl.load(dA + o_j[:, None] * (H * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dk = tl.dot(b_dA, b_qg, b_dk)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_gn = tl.load(g + i_ti * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
    if i_i > 0:
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            o_Aj = i_j * BC + o_i
            m_dAf = m_c[:, None] & (o_Aj[None, :] < BT)

            b_k = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kg = b_k * exp2(b_gn - b_gk)
            b_dA = tl.load(dA + o_c[:, None] * (H * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
            b_dq = tl.dot(b_dA, b_kg, b_dq)

    b_g = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
    if i_i < NC_eff - 1:
        b_gn_end = tl.load(g + i_te * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_dk *= tl.where(m_c[:, None], exp2(tl.where(m_c[:, None], b_gn_end - b_g, 0.0)), 0.0)
    if i_i > 0:
        b_dq *= tl.where(m_c[:, None], exp2(tl.where(m_c[:, None], b_g - b_gn, 0.0)), 0.0)

    b_gn_diag = b_gn - 0.5 * (BC - 1) * GATE_SHIFT
    m_dAf = m_c[:, None] & m_Ai[None, :]
    b_dA = tl.load(dA + o_c[:, None] * (H * BT) + o_Ai[None, :], mask=m_dAf, other=0.0).to(tl.float32)
    m_i = (o_i[:, None] >= o_i[None, :]) & m_c[:, None] & m_c[None, :]
    b_dA = tl.where(m_i, b_dA, 0.0)

    b_g_diag = tl.where(m_c[:, None], b_g - b_gn_diag, 0.0)
    b_gq_diag = tl.where(m_c[:, None], exp2(b_g_diag), 0.0)
    b_gk_diag = tl.where(m_c[:, None], exp2(-b_g_diag), 0.0)

    b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_dq += tl.dot(b_dA, b_k * b_gk_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag
    tl.store(dq + o_c[:, None] * (H * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_ck)

    b_q = tl.load(q + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_dk += tl.dot(tl.trans(b_dA), b_q * b_gq_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gk_diag
    tl.store(dk + o_c[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_ck)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages, **maxnreg_kwargs)
        for BV in BV_FUSED_LIST
        for num_warps in ([2, 4] if IS_NVIDIA_BLACKWELL else [4])
        for num_stages in [2, 3]
    ],
    key=['H', 'K', 'V', 'BT', 'STATE_V_FIRST'],
    prune_configs_by={'early_config_prune': _prune_bwd_dqkg_intra_safe_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_dqkg_intra_safe(
    q,
    k,
    v,
    g,
    h,
    do,
    dh,
    dq,
    dk,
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
    GATE_SHIFT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Fuse ``dA = do @ v^T * scale``, inter-chunk ``dq/dk/dgk``, safe-gate intra ``dq/dk``, and reverse cumsum ``dg``.

    Intended for small head-dim / low-chunk-count regimes (``K <= 64, V <= 64``) where keeping ``dA`` in registers
    eliminates intermediate HBM buffers and kernel launches.
    """
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        T = T.to(tl.int64)
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    BC: tl.constexpr = 16
    i_tc0 = i_t * BT
    if i_tc0 >= T:
        return
    i_tc1 = i_tc0 + BC
    i_tc2 = i_tc0 + 2 * BC
    i_tc3 = i_tc0 + 3 * BC

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    o_j = tl.arange(0, 2 * BC)
    o_c01 = i_tc0 + o_j
    o_c23 = i_tc2 + o_j
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T
    m_ck01 = m_tc01[:, None] & m_k[None, :]
    m_ck23 = m_tc23[:, None] & m_k[None, :]
    last_idx = min(T, i_tc0 + BT) - 1

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    g += (bos * H + i_h) * K
    h += (i_tg * H + i_h) * K * V
    do += (bos * H + i_h) * V
    dh += (i_tg * H + i_h) * K * V
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K

    # accumulate inter-chunk (dq, dk, dgk) and register-resident dA blocks across V
    b_dA01 = tl.zeros([2 * BC, 2 * BC], dtype=tl.float32)
    b_dA20 = tl.zeros([2 * BC, 2 * BC], dtype=tl.float32)
    b_dA23 = tl.zeros([2 * BC, 2 * BC], dtype=tl.float32)
    b_dq01 = tl.zeros([2 * BC, BK], dtype=tl.float32)
    b_dk01 = tl.zeros([2 * BC, BK], dtype=tl.float32)
    b_dq23 = tl.zeros([2 * BC, BK], dtype=tl.float32)
    b_dk23 = tl.zeros([2 * BC, BK], dtype=tl.float32)
    b_dgk = tl.zeros([BK], dtype=tl.float32)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_cv01 = m_tc01[:, None] & m_v[None, :]
        b_v01 = tl.load(v + o_c01[:, None] * (H * V) + o_v[None, :], mask=m_cv01, other=0.0)
        b_do01 = tl.load(do + o_c01[:, None] * (H * V) + o_v[None, :], mask=m_cv01, other=0.0)
        b_v01_t = tl.trans(b_v01)
        b_dA01 = tl.dot(b_do01, b_v01_t, b_dA01)

        if STATE_V_FIRST:
            m_h = m_v[:, None] & m_k[None, :]
            b_h = tl.load(h + o_v[:, None] * K + o_k[None, :], mask=m_h, other=0.0)
            b_dh = tl.load(dh + o_v[:, None] * K + o_k[None, :], mask=m_h, other=0.0)
            b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=0)
            b_h_c = b_h.to(b_do01.dtype)
            b_dh_c = b_dh.to(b_v01.dtype)
        else:
            m_h = m_k[:, None] & m_v[None, :]
            b_h = tl.load(h + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
            b_dh = tl.load(dh + o_k[:, None] * V + o_v[None, :], mask=m_h, other=0.0)
            b_dgk += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32), axis=1)
            b_h_c = tl.trans(b_h).to(b_do01.dtype)
            b_dh_c = tl.trans(b_dh).to(b_v01.dtype)

        b_dq01 = tl.dot(b_do01, b_h_c, b_dq01)
        b_dk01 = tl.dot(b_v01, b_dh_c, b_dk01)

        if i_tc2 < T:
            m_cv23 = m_tc23[:, None] & m_v[None, :]
            b_v23 = tl.load(v + o_c23[:, None] * (H * V) + o_v[None, :], mask=m_cv23, other=0.0)
            b_do23 = tl.load(do + o_c23[:, None] * (H * V) + o_v[None, :], mask=m_cv23, other=0.0)
            b_dA20 = tl.dot(b_do23, b_v01_t, b_dA20)
            b_dA23 = tl.dot(b_do23, tl.trans(b_v23), b_dA23)
            b_dq23 = tl.dot(b_do23, b_h_c, b_dq23)
            b_dk23 = tl.dot(b_v23, b_dh_c, b_dk23)

    # apply inter-chunk gate scaling and combine with safe-gate intra backward
    m_lo = o_j < BC
    m_hi = o_j >= BC
    m_A_diag = (m_lo[:, None] == m_lo[None, :]) & (o_j[:, None] >= o_j[None, :])
    m_sub = m_hi[:, None] & m_lo[None, :]

    b_dA01 = tl.where((o_j[:, None] >= o_j[None, :]) & m_tc01[:, None] & m_tc01[None, :], b_dA01 * scale, 0.0)

    b_q01 = tl.load(q + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
    b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
    b_g01 = tl.load(g + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0).to(tl.float32)
    b_gn = tl.load(g + last_idx * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)

    b_dq01 = b_dq01 * (scale * tl.where(m_tc01[:, None], exp2(b_g01), 0.0))
    b_dk01 = b_dk01 * tl.where(m_tc01[:, None], exp2(tl.where(m_tc01[:, None], b_gn[None, :] - b_g01, 0.0)), 0.0)
    b_dgk = b_dgk * exp2(b_gn) + tl.sum(b_dk01 * b_k01, axis=0)

    b_gn0 = tl.load(g + i_tc0 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
    b_gn1 = tl.load(g + i_tc1 * (H * K) + o_k, mask=m_k & (i_tc1 < T), other=0.0).to(tl.float32)[None, :]
    b_gm01 = tl.where(m_tc01[:, None], b_g01 - (tl.where(m_lo[:, None], b_gn0, b_gn1) - 0.5 * (BC - 1) * GATE_SHIFT), 0.0)
    b_gq01 = tl.where(m_tc01[:, None], exp2(b_gm01), 0.0)
    b_gk01 = tl.where(m_tc01[:, None], exp2(-b_gm01), 0.0)
    b_dA01_diag = tl.where(m_A_diag, b_dA01, 0.0)
    b_dq01 += tl.dot(b_dA01_diag, b_k01 * b_gk01, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq01
    b_dk01 += tl.dot(tl.trans(b_dA01_diag), b_q01 * b_gq01, input_precision=SAFE_GATE_DOT_PRECISION) * b_gk01

    if i_tc1 < T:
        m_q10 = m_tc01 & m_hi
        m_k10 = m_tc01 & m_lo
        b_gqn10 = tl.where(m_q10[:, None], exp2(tl.where(m_q10[:, None], b_g01 - b_gn1, 0.0)), 0.0)
        b_gkn10 = tl.where(m_k10[:, None], exp2(tl.where(m_k10[:, None], b_gn1 - b_g01, 0.0)), 0.0)
        b_dA10 = tl.where(m_sub, b_dA01, 0.0)
        b_dq01 += tl.dot(b_dA10, b_k01 * b_gkn10) * b_gqn10
        b_dk01 += tl.dot(tl.trans(b_dA10), b_q01 * b_gqn10) * b_gkn10

    if i_tc2 < T:
        b_dA20 = tl.where(m_tc23[:, None] & m_tc01[None, :], b_dA20 * scale, 0.0)
        b_dA23 = tl.where((o_j[:, None] >= o_j[None, :]) & m_tc23[:, None] & m_tc23[None, :], b_dA23 * scale, 0.0)

        b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_g23 = tl.load(g + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0).to(tl.float32)

        b_dq23 = b_dq23 * (scale * tl.where(m_tc23[:, None], exp2(b_g23), 0.0))
        b_dk23 = b_dk23 * tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_gn[None, :] - b_g23, 0.0)), 0.0)
        b_dgk += tl.sum(b_dk23 * b_k23, axis=0)

        b_gn2 = tl.load(g + i_tc2 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_gn3 = tl.load(g + i_tc3 * (H * K) + o_k, mask=m_k & (i_tc3 < T), other=0.0).to(tl.float32)[None, :]

        # off-diagonal 32x32 block (20) anchored at G_32
        b_gqn20 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_g23 - b_gn2, 0.0)), 0.0)
        b_gkn20 = exp2(b_gn2 - b_g01)
        b_dq23 += tl.dot(b_dA20, b_k01 * b_gkn20) * b_gqn20
        b_dk01 += tl.dot(tl.trans(b_dA20), b_q23 * b_gqn20) * b_gkn20

        # diagonal 16x16 blocks (22, 33)
        b_gm23 = tl.where(m_tc23[:, None], b_g23 - (tl.where(m_lo[:, None], b_gn2, b_gn3) - 0.5 * (BC - 1) * GATE_SHIFT), 0.0)
        b_gq23 = tl.where(m_tc23[:, None], exp2(b_gm23), 0.0)
        b_gk23 = tl.where(m_tc23[:, None], exp2(-b_gm23), 0.0)
        b_dA23_diag = tl.where(m_A_diag, b_dA23, 0.0)
        b_dq23 += tl.dot(b_dA23_diag, b_k23 * b_gk23, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq23
        b_dk23 += tl.dot(tl.trans(b_dA23_diag), b_q23 * b_gq23, input_precision=SAFE_GATE_DOT_PRECISION) * b_gk23

        if i_tc3 < T:
            m_q32 = m_tc23 & m_hi
            m_k32 = m_tc23 & m_lo
            b_gqn32 = tl.where(m_q32[:, None], exp2(tl.where(m_q32[:, None], b_g23 - b_gn3, 0.0)), 0.0)
            b_gkn32 = tl.where(m_k32[:, None], exp2(tl.where(m_k32[:, None], b_gn3 - b_g23, 0.0)), 0.0)
            b_dA32 = tl.where(m_sub, b_dA23, 0.0)
            b_dq23 += tl.dot(b_dA32, b_k23 * b_gkn32) * b_gqn32
            b_dk23 += tl.dot(tl.trans(b_dA32), b_q23 * b_gqn32) * b_gkn32

        # store dq/dk early to shorten their live range before reverse cumsum
        tl.store(dq + o_c01[:, None] * (H * K) + o_k[None, :], b_dq01.to(dq.dtype.element_ty), mask=m_ck01)
        tl.store(dq + o_c23[:, None] * (H * K) + o_k[None, :], b_dq23.to(dq.dtype.element_ty), mask=m_ck23)
        tl.store(dk + o_c01[:, None] * (H * K) + o_k[None, :], b_dk01.to(dk.dtype.element_ty), mask=m_ck01)
        tl.store(dk + o_c23[:, None] * (H * K) + o_k[None, :], b_dk23.to(dk.dtype.element_ty), mask=m_ck23)

        b_dg01 = b_q01 * b_dq01 - b_k01 * b_dk01
        b_dg23 = b_q23 * b_dq23 - b_k23 * b_dk23
        b_dyg23 = tl.cumsum(tl.where(m_ck23, b_dg23, 0.0), axis=0, reverse=True)
        b_dyg23_first = tl.sum(tl.where((o_j == 0)[:, None], b_dyg23, 0.0), axis=0)[None, :]
        b_dyg01 = tl.cumsum(tl.where(m_ck01, b_dg01, 0.0), axis=0, reverse=True) + b_dyg23_first + b_dgk[None, :]
        b_dyg23 = b_dyg23 + b_dgk[None, :]
        tl.store(dg + o_c01[:, None] * (H * K) + o_k[None, :], b_dyg01.to(dg.dtype.element_ty), mask=m_ck01)
        tl.store(dg + o_c23[:, None] * (H * K) + o_k[None, :], b_dyg23.to(dg.dtype.element_ty), mask=m_ck23)
    else:
        tl.store(dq + o_c01[:, None] * (H * K) + o_k[None, :], b_dq01.to(dq.dtype.element_ty), mask=m_ck01)
        tl.store(dk + o_c01[:, None] * (H * K) + o_k[None, :], b_dk01.to(dk.dtype.element_ty), mask=m_ck01)
        b_dg01 = b_q01 * b_dq01 - b_k01 * b_dk01
        b_dyg01 = tl.cumsum(tl.where(m_ck01, b_dg01, 0.0), axis=0, reverse=True) + b_dgk[None, :]
        tl.store(dg + o_c01[:, None] * (H * K) + o_k[None, :], b_dyg01.to(dg.dtype.element_ty), mask=m_ck01)


@dispatch
def chunk_gla_bwd_dqk_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    dA: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
):
    B, T, H, K = q.shape
    BT = chunk_size
    BC = min(16, BT)

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)

    dq = torch.empty_like(q, dtype=torch.float)
    dk = torch.empty_like(k, dtype=torch.float)
    if NT == 0:
        return dq, dk

    def grid(meta): return (triton.cdiv(K, meta['BK']) * NC * NT, B * H)
    if safe_gate:
        chunk_gla_bwd_kernel_intra_safe_gate[grid](
            q=q,
            k=k,
            g=g,
            dA=dA,
            dq=dq,
            dk=dk,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            NC=NC,
            GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.0) * RCP_LN2,
        )
    else:
        chunk_gla_bwd_kernel_intra[grid](
            q=q,
            k=k,
            g=g,
            dA=dA,
            dq=dq,
            dk=dk,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            NC=NC,
        )
    return dq, dk


def chunk_gla_bwd_dqkg_intra_safe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    scale: float,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = chunk_size
    assert BT == 64, f"chunk_gla_bwd_dqkg_intra_safe requires chunk_size == 64, got {BT}"
    assert K <= 64 and V <= 64, f"chunk_gla_bwd_dqkg_intra_safe requires K <= 64 and V <= 64, got K={K}, V={V}"
    BK = max(32, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dq_dtype = output_dtype if output_dtype is not None else torch.float32
    dq = torch.empty_like(q, dtype=dq_dtype)
    dk = torch.empty_like(k, dtype=dq_dtype)
    dg = torch.empty_like(g)
    if NT == 0:
        return dq, dk, dg

    grid = (NT, B * H)
    chunk_gla_bwd_kernel_dqkg_intra_safe[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        h=h,
        do=do,
        dh=dh,
        dq=dq,
        dk=dk,
        dg=dg,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.0) * RCP_LN2,
        STATE_V_FIRST=state_v_first,
    )
    return dq, dk, dg
