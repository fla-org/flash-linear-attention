# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.kda.chunk_fwd_wy import chunk_kda_fwd_wy
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.ops.utils.solve_tril import (
    FLA_TRIL_PRECISION,
    forward_substitution_16x16,
    recursive_doubling_16x16,
)
from fla.utils import IS_AMD_RDNA4, IS_BF16X3_SUPPORTED, IS_NPU, IS_TF32_SUPPORTED, autotune_cache_kwargs

if os.environ.get('FLA_TRIL_PRECISION') is not None:
    if (
        (FLA_TRIL_PRECISION in ('tf32', 'tf32x3') and not IS_TF32_SUPPORTED)
        or (FLA_TRIL_PRECISION == 'bf16x3' and not IS_BF16X3_SUPPORTED)
    ):
        SOLVE_TRIL_DOT_PRECISION = tl.constexpr('ieee')
    else:
        SOLVE_TRIL_DOT_PRECISION = tl.constexpr(FLA_TRIL_PRECISION)
    SOLVE_TRIL_DIAG_PRECISION = SOLVE_TRIL_DOT_PRECISION
elif IS_TF32_SUPPORTED and IS_BF16X3_SUPPORTED:
    SOLVE_TRIL_DIAG_PRECISION = tl.constexpr('tf32x3')
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('bf16x3')
else:
    SOLVE_TRIL_DIAG_PRECISION = tl.constexpr('ieee')
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('tf32' if IS_TF32_SUPPORTED and not IS_NPU else 'ieee')
USE_RECURSIVE_DOUBLING = tl.constexpr(SOLVE_TRIL_DIAG_PRECISION.value != 'ieee')


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BH': BH}, num_warps=num_warps)
        for BH in [1, 2, 4, 8]
        for num_warps in [1, 2, 4, 8]
    ],
    key=["K", "H", "HV"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'N'])
def chunk_kda_fwd_kernel_intra_token_parallel(
    q,
    k,
    g,
    beta,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    N,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_hg, i_tg = unflatten_program_id(tl.cdiv(HV, BH))

    if IS_VARLEN:
        # static T may exceed the covered tokens; i_n would converge to N and read OOB
        if USE_GRAPH and i_tg >= tl.load(cu_seqlens + N).to(tl.int32):
            return
        i_n = 0
        left, right = 0, N

        # Unrolled binary search (max B=2^32)
        # We can limit iterations based on expected max batch size if needed
        # 20 iterations covers B=1M, usually enough
        for _ in range(20):
            if left < right:
                mid = (left + right) // 2
                if i_tg < tl.load(cu_seqlens + mid + 1).to(tl.int32):
                    right = mid
                else:
                    left = mid + 1
        i_n = left

        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        i_t = i_tg - bos
    else:
        bos = (i_tg // T) * T
        i_t = i_tg % T

    if i_t >= T:
        return

    i_c = i_t // BT
    i_s = (i_t % BT) // BC
    i_tc = i_c * BT
    i_ts = i_tc + i_s * BC

    G: tl.constexpr = HV // H

    q += bos * H*K
    k += bos * H*K
    g += bos * HV*K
    Aqk += bos * HV*BT
    Akk += bos * HV*BC
    beta += bos * HV

    o_hv = i_hg * BH + tl.arange(0, BH)
    o_h = o_hv // G
    o_k = tl.arange(0, BK)
    m_hv = o_hv < HV
    m_k = o_k < K
    m_hk = m_hv[:, None] & m_k[None, :]

    # q/k: [B, T, H, K], manual load via mapped qk head index
    p_qk = o_h[:, None] * K + o_k[None, :]
    b_q = tl.load(q + i_t * H * K + p_qk, mask=m_hk, other=0).to(tl.float32)
    b_k = tl.load(k + i_t * H * K + p_qk, mask=m_hk, other=0).to(tl.float32)

    # g: [B, T, HV, K], beta: [B, T, HV]
    p_g = g + i_t * HV * K + o_hv[:, None] * K + o_k[None, :]
    p_beta = beta + i_t * HV + o_hv
    b_g = tl.load(p_g, mask=m_hk, other=0.0).to(tl.float32)
    b_k = b_k * tl.load(p_beta, mask=m_hv, other=0.0).to(tl.float32)[:, None]

    for j in range(i_ts, min(i_t + 1, min(T, i_ts + BC))):
        b_kj = tl.load(k + j * H * K + p_qk, mask=m_hk, other=0).to(tl.float32)
        p_gj = g + j * HV * K + o_hv[:, None] * K + o_k[None, :]
        b_gj = tl.load(p_gj, mask=m_hk, other=0.0).to(tl.float32)

        b_kgj = tl.where(m_k[None, :], b_kj * exp2(b_g - b_gj), 0.0)
        b_Aqk = tl.sum(b_q * b_kgj, axis=1) * scale
        b_Akk = tl.sum(b_k * b_kgj, axis=1) * tl.where(j < i_t, 1.0, 0.0)

        tl.store(Aqk + i_t * HV * BT + o_hv * BT + j % BT, b_Aqk.to(Aqk.dtype.element_ty), mask=m_hv)
        tl.store(Akk + i_t * HV * BC + o_hv * BC + j - i_ts, b_Akk.to(Akk.dtype.element_ty), mask=m_hv)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=1, num_stages=num_stages)
        for BK in [32, 64]
        for num_stages in ([1] if IS_AMD_RDNA4 else [2, 3])
    ],
    key=['H', 'HV', 'K', 'BT', 'SAFE_GATE'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_fwd_kernel_intra_sub_chunk(
    q,
    k,
    g,
    beta,
    Aqk,
    Akkd,
    Akk,
    Ai,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Compute each ``2*BC x 2*BC`` diagonal sub-chunk of ``Aqk`` and inverted ``Akk``.

    With ``SAFE_GATE=True``, computes both ``BC x BC`` diagonal blocks and their off-diagonal pair in one pass;
    with ``SAFE_GATE=False``, loads precomputed diagonal blocks from ``Akkd`` and only computes the off-diagonal pair.
    For ``BT == 2*BC`` this completes the solve in one launch; for ``BT == 4*BC`` it also writes FP32 diagonal inverses
    to ``Ai`` and zeros the upper-right quadrant of ``Akk`` for ``chunk_kda_fwd_kernel_inter_solve``.
    """
    i_bh, i_i, i_t = unflatten_program_id(B * HV, BT // (2 * BC))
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
        bos, eos = i_b * T, i_b * T + T

    i_tc0 = i_t * BT + i_i * 2 * BC
    if i_tc0 >= T:
        return
    i_tc1 = i_tc0 + BC

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT
    if not SAFE_GATE:
        Akkd += (bos * HV + i_hv) * BC
    if BT > 2 * BC:
        Ai += (bos * HV + i_hv) * (2 * BC)

    o_i = tl.arange(0, BC)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T

    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    if SAFE_GATE:
        b_Aqk00 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk00 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Aqk11 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_ck0 = m_tc0[:, None] & m_k[None, :]
        m_ck1 = m_tc1[:, None] & m_k[None, :]

        b_k0 = tl.load(k + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_ck0, other=0.0)
        b_g0 = tl.load(g + o_c0[:, None] * (HV * K) + o_k[None, :], mask=m_ck0, other=0.0)
        b_gn1 = tl.load(g + i_tc1 * HV * K + o_k, mask=m_k & (i_tc1 < T), other=0.0)[None, :]

        if SAFE_GATE:
            b_gn0 = tl.load(g + i_tc0 * HV * K + o_k, mask=m_k, other=0.0)[None, :]
            b_gm0 = (b_g0 - (b_gn0 - 0.5 * (BC - 1) * GATE_SHIFT)).to(tl.float32)
            b_gq0 = tl.where(m_tc0[:, None], exp2(b_gm0), 0.0)
            b_kgt0 = tl.trans(b_k0 * tl.where(m_tc0[:, None], exp2(-b_gm0), 0.0))
            b_q0 = tl.load(q + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_ck0, other=0.0)
            b_Aqk00 = tl.dot(b_q0 * b_gq0, b_kgt0, b_Aqk00)
            b_Akk00 = tl.dot(b_k0 * b_gq0, b_kgt0, b_Akk00)

        b_kgt10 = tl.trans(b_k0 * tl.where(m_tc0[:, None] & (i_tc1 < T), exp2((b_gn1 - b_g0).to(tl.float32)), 0.0))

        b_k1 = tl.load(k + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0)
        b_g1 = tl.load(g + o_c1[:, None] * (HV * K) + o_k[None, :], mask=m_ck1, other=0.0)
        b_q1 = tl.load(q + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0)

        if SAFE_GATE:
            b_gm1 = (b_g1 - (b_gn1 - 0.5 * (BC - 1) * GATE_SHIFT)).to(tl.float32)
            b_gq1 = tl.where(m_tc1[:, None], exp2(b_gm1), 0.0)
            b_kgt1 = tl.trans(b_k1 * tl.where(m_tc1[:, None], exp2(-b_gm1), 0.0))
            b_Aqk11 = tl.dot(b_q1 * b_gq1, b_kgt1, b_Aqk11)
            b_Akk11 = tl.dot(b_k1 * b_gq1, b_kgt1, b_Akk11)

        b_gqn1 = tl.where(m_tc1[:, None], exp2((b_g1 - b_gn1).to(tl.float32)), 0.0)
        b_Aqk10 = tl.dot(b_q1 * b_gqn1, b_kgt10, b_Aqk10)
        b_Akk10 = tl.dot(b_k1 * b_gqn1, b_kgt10, b_Akk10)

    if SAFE_GATE:
        p_Aqk00 = Aqk + o_c0[:, None] * (HV * BT) + (i_i * 2 * BC + o_i)[None, :]
        tl.store(p_Aqk00, tl.where(m_Aqk, b_Aqk00 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc0[:, None])
    if i_tc1 < T:
        p_Aqk10 = Aqk + o_c1[:, None] * (HV * BT) + (i_i * 2 * BC + o_i)[None, :]
        tl.store(p_Aqk10, (b_Aqk10 * scale).to(Aqk.dtype.element_ty), mask=m_tc1[:, None])
        if SAFE_GATE:
            p_Aqk11 = Aqk + o_c1[:, None] * (HV * BT) + (i_i * 2 * BC + BC + o_i)[None, :]
            tl.store(p_Aqk11, tl.where(m_Aqk, b_Aqk11 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc1[:, None])

    if SAFE_GATE:
        b_b0 = tl.load(beta + o_c0 * HV, mask=m_tc0, other=0.0).to(tl.float32)
        b_Ai00 = -tl.where(m_Akk, b_Akk00 * b_b0[:, None], 0.0)
    else:
        p_Akkd0 = Akkd + o_c0[:, None] * (HV * BC) + o_i[None, :]
        b_Ai00 = -tl.where(m_Akk, tl.load(p_Akkd0, mask=m_tc0[:, None], other=0.0).to(tl.float32), 0.0)
    if USE_RECURSIVE_DOUBLING:
        b_Ai00 = recursive_doubling_16x16(b_Ai00, SOLVE_TRIL_DIAG_PRECISION)
    else:
        b_Ai00 = forward_substitution_16x16(Akkd, b_Ai00, i_tc0, T, HV, BC) + m_I

    p_Akk00 = Akk + o_c0[:, None] * (HV * BT) + (i_i * 2 * BC + o_i)[None, :]
    p_Akk01 = Akk + o_c0[:, None] * (HV * BT) + (i_i * 2 * BC + BC + o_i)[None, :]
    tl.store(p_Akk00, b_Ai00.to(Akk.dtype.element_ty), mask=m_tc0[:, None])
    tl.store(p_Akk01, tl.zeros([BC, BC], dtype=Akk.dtype.element_ty), mask=m_tc0[:, None])
    if BT > 2 * BC:
        p_Ai00 = Ai + o_c0[:, None] * (HV * 2 * BC) + o_i[None, :]
        p_Ai01 = Ai + o_c0[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :]
        tl.store(p_Ai00, b_Ai00, mask=m_tc0[:, None])
        tl.store(p_Ai01, tl.zeros([BC, BC], dtype=tl.float32), mask=m_tc0[:, None])

    if i_tc1 < T:
        b_b1 = tl.load(beta + o_c1 * HV, mask=m_tc1, other=0.0).to(tl.float32)
        b_Akk10 = b_Akk10 * b_b1[:, None]
        # absorb b_Ai00 before inverting b_Ai11 so the two 16x16 inverses do not overlap in registers
        b_Akk10 = tl.dot(b_Akk10, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION)

        if SAFE_GATE:
            b_Ai11 = -tl.where(m_Akk, b_Akk11 * b_b1[:, None], 0.0)
        else:
            p_Akkd1 = Akkd + o_c1[:, None] * (HV * BC) + o_i[None, :]
            b_Ai11 = -tl.where(m_Akk, tl.load(p_Akkd1, mask=m_tc1[:, None], other=0.0).to(tl.float32), 0.0)
        if USE_RECURSIVE_DOUBLING:
            b_Ai11 = recursive_doubling_16x16(b_Ai11, SOLVE_TRIL_DIAG_PRECISION)
        else:
            b_Ai11 = forward_substitution_16x16(Akkd, b_Ai11, i_tc1, T, HV, BC) + m_I
        b_Ai10 = -tl.dot(b_Ai11, b_Akk10, input_precision=SOLVE_TRIL_DOT_PRECISION)

        p_Akk10 = Akk + o_c1[:, None] * (HV * BT) + (i_i * 2 * BC + o_i)[None, :]
        p_Akk11 = Akk + o_c1[:, None] * (HV * BT) + (i_i * 2 * BC + BC + o_i)[None, :]
        tl.store(p_Akk10, b_Ai10.to(Akk.dtype.element_ty), mask=m_tc1[:, None])
        tl.store(p_Akk11, b_Ai11.to(Akk.dtype.element_ty), mask=m_tc1[:, None])
        if BT > 2 * BC:
            p_Ai10 = Ai + o_c1[:, None] * (HV * 2 * BC) + o_i[None, :]
            p_Ai11 = Ai + o_c1[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :]
            tl.store(p_Ai10, b_Ai10, mask=m_tc1[:, None])
            tl.store(p_Ai11, b_Ai11, mask=m_tc1[:, None])

    if BT > 2 * BC and i_i == 0:
        o_j = tl.arange(0, 2 * BC)
        o_c = i_tc0 + o_j
        p_Akk = Akk + o_c[:, None] * (HV * BT) + (2 * BC + o_j)[None, :]
        tl.store(p_Akk, tl.zeros([2 * BC, 2 * BC], dtype=Akk.dtype.element_ty), mask=(o_c < T)[:, None])


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK, num_warps in [(32, 1), (32, 2), (64, 2)]
        for num_stages in ([1] if IS_AMD_RDNA4 else [2, 3])
    ],
    key=['H', 'HV', 'K', 'BT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_fwd_kernel_inter_solve(
    q,
    k,
    g,
    beta,
    Aqk,
    Akk,
    Ai,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Compute the bottom-left ``(BT/2) x (BT/2)`` off-diagonal block of ``Aqk`` and merge ``Akk_inv``.

    Anchors at ``G[i_tc2]`` (strictly causal, both ``exp2`` factors in ``(0, 1]`` for non-increasing ``G``),
    then merges ``-(Ai23 @ Akk) @ Ai01`` using FP32 ``Ai`` from ``chunk_kda_fwd_kernel_intra_sub_chunk``.
    """
    i_bh, i_t = unflatten_program_id(B * HV)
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
        bos, eos = i_b * T, i_b * T + T

    BC: tl.constexpr = BT // 2
    i_tc0 = i_t * BT
    i_tc2 = i_tc0 + BC
    if i_tc2 >= T:
        return

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT
    Ai += (bos * HV + i_hv) * BC

    o_i = tl.arange(0, BC)
    o_c01 = i_tc0 + o_i
    o_c23 = i_tc2 + o_i
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T

    b_Aqk = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_ck01 = m_tc01[:, None] & m_k[None, :]
        m_ck23 = m_tc23[:, None] & m_k[None, :]

        b_gn2 = tl.load(g + i_tc2 * HV * K + o_k, mask=m_k, other=0.0)[None, :]
        b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
        b_g01 = tl.load(g + o_c01[:, None] * (HV * K) + o_k[None, :], mask=m_ck01, other=0.0)
        b_kgt01 = tl.trans(b_k01 * exp2((b_gn2 - b_g01).to(tl.float32)))

        b_g23 = tl.load(g + o_c23[:, None] * (HV * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_gqn23 = tl.where(m_tc23[:, None], exp2((b_g23 - b_gn2).to(tl.float32)), 0.0)
        b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_Aqk = tl.dot(b_q23 * b_gqn23, b_kgt01, b_Aqk)
        b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_Akk = tl.dot(b_k23 * b_gqn23, b_kgt01, b_Akk)

    p_Aqk = Aqk + o_c23[:, None] * (HV * BT) + o_i[None, :]
    tl.store(p_Aqk, (b_Aqk * scale).to(Aqk.dtype.element_ty), mask=m_tc23[:, None])

    b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0).to(tl.float32)
    b_Akk = b_Akk * b_b23[:, None]

    # multiply b_Ai23 first so b_Ai23 and b_Ai01 do not overlap in registers
    p_Ai23 = Ai + o_c23[:, None] * (HV * BC) + o_i[None, :]
    b_Ai23 = tl.load(p_Ai23, mask=m_tc23[:, None], other=0.0)
    b_Akk = tl.dot(b_Ai23, b_Akk, input_precision=SOLVE_TRIL_DOT_PRECISION)
    p_Ai01 = Ai + o_c01[:, None] * (HV * BC) + o_i[None, :]
    b_Ai01 = tl.load(p_Ai01, mask=m_tc01[:, None], other=0.0)
    b_Ai = -tl.dot(b_Akk, b_Ai01, input_precision=SOLVE_TRIL_DOT_PRECISION)
    p_Akk = Akk + o_c23[:, None] * (HV * BT) + o_i[None, :]
    tl.store(p_Akk, b_Ai.to(Akk.dtype.element_ty), mask=m_tc23[:, None])


@dispatch
def chunk_kda_fwd_intra_token_parallel(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    sub_chunk_size: int = 16,
    use_graph: bool = False,
) -> None:
    """
    Token-parallel implementation: each token gets its own thread block.
    Supports both fixed-length and variable-length sequences.
    Reduces wasted computation on padding.

    Writes directly to Aqk and Akk tensors (in-place).

    Args:
        q: [B, T, H, K]
        k: [B, T, H, K]
        gk: [B, T, HV, K] cumsum of gates (HV >= H for GVA)
        beta: [B, T, HV]
        Aqk: [B, T, HV, BT] output tensor to write to
        Akk: [B, T, HV, BC] output tensor for diagonal blocks (fp32)
        scale: attention scale
        chunk_size: BT (default 64)
        sub_chunk_size: BC (default 16)
    """
    B, T, H, K, HV = *q.shape, gk.shape[2]
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    BT = chunk_size
    BC = sub_chunk_size
    BK = triton.next_power_of_2(K)

    def grid(meta): return (B * T * triton.cdiv(HV, meta['BH']),)
    chunk_kda_fwd_kernel_intra_token_parallel[grid](
        q=q,
        k=k,
        g=gk,
        beta=beta,
        Aqk=Aqk,
        Akk=Akk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        N=N,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BK=BK,
        BT=BT,
        BC=BC,
        USE_GRAPH=use_graph,
    )
    return Aqk, Akk


@dispatch
def chunk_kda_fwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    use_graph: bool = False,
):
    """Compute intra-chunk factors, solve the triangular KDA system, and evaluate WY ``(w, u, qg, kg)``.

    Bounded log gates in safe_gate keep diagonal-block exponentials within FP32 range, allowing Tensor Core matmuls.
    A reference C near the middle of the cumulative gates G balances the query/key scaling factors:

        exp(G_i - G_j) = exp(G_i - C) * exp(C - G_j)

    v0.5.2 uses the middle token's gate, which reads future gates for earlier causal scores (x):

                                key token
                                0  1  2  3
                query token 0   x  .  .  .
                            1   x  x  .  .
                            2   o  o  o  .  <- C = G_2
                            3   o  o  o  o

    Dots are masked; x and o are retained. C cancels in exact arithmetic, but rounding can leak future gates into x.
    See https://drisspg.github.io/nuggets/KDA-Future-Token-Leakage

    Instead, use the first cumulative gate with a fixed shift toward an estimated midpoint (natural-log units):

        s = -lower_bound if lower_bound is supplied to intra, otherwise 2
        d = (BC - 1) * s / 2; C = G_0 - d

    For BC=16 and s=2, C = G_0 - 15. Including the RCP_LN2 conversion, the kernel's exp2 gives
    exp(G_i - G_0 + 15) for queries and exp(G_0 - G_i - 15) for keys.
    The default 2 is a heuristic for log gates concentrated near 0, with few near the lower bound;
    it limits the compensation to avoid over-scaling queries.
    chunk_kda uses this default for both fused and pre-computed gates. An explicit intra lower_bound sets s instead.
    Forward/backward keep the same fixed BC even for partial blocks, so appending tokens cannot move C.

    For actual log gates in [L, 0], the factor bounds are (BC=16, s=2, L=-5):

        max_i exp(G_i - C) <= exp(d) = exp(15 * 2 / 2) = exp(15) ~= 3.269e6
        max_i exp(C - G_i) <= exp(-(BC - 1) * L - d) = exp(-15 * (-5) - 15) = exp(60) ~= 1.142e26
    """
    B, T, H, K = k.shape
    HV = gk.shape[2]
    BT = chunk_size
    if BT not in (32, 64):
        raise ValueError(f"KDA intra chunk kernel only supports chunk_size 32 or 64, got {BT}.")
    BC = 16
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = BT // (2 * BC)

    Aqk = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Akk = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Akkd = None
    if not safe_gate:
        Akkd = torch.empty(B, T, HV, BC, device=k.device, dtype=torch.float32)
        Aqk, Akkd = chunk_kda_fwd_intra_token_parallel(
            q=q,
            k=k,
            gk=gk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akkd,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            sub_chunk_size=BC,
            use_graph=use_graph,
        )

    Ai = torch.empty(B, T, HV, 2 * BC, device=k.device, dtype=torch.float32) if BT > 2 * BC else None
    chunk_kda_fwd_kernel_intra_sub_chunk[(B * HV * NC * NT,)](
        q=q,
        k=k,
        g=gk,
        beta=beta,
        Aqk=Aqk,
        Akkd=Akkd,
        Akk=Akk,
        Ai=Ai,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        SAFE_GATE=safe_gate,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.0) * RCP_LN2,
        USE_GRAPH=use_graph,
    )
    del Akkd
    if BT > 2 * BC:
        chunk_kda_fwd_kernel_inter_solve[(B * HV * NT,)](
            q=q,
            k=k,
            g=gk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            Ai=Ai,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            B=B,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            USE_GRAPH=use_graph,
        )
        del Ai
    w, u, qg, kg = chunk_kda_fwd_wy(
        k=k,
        v=v,
        beta=beta,
        A=Akk,
        gk=gk,
        q=q if disable_recompute else None,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )
    return w, u, qg, kg, Aqk, Akk
