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
from fla.ops.kda.chunk_intra_token_parallel import chunk_kda_fwd_intra_token_parallel
from fla.ops.kda.wy_fast import recompute_w_u_fwd
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.ops.utils.solve_tril import (
    FLA_TRIL_PRECISION,
    forward_substitution_16x16,
    recursive_doubling_16x16,
)
from fla.utils import (
    IS_BF16X3_SUPPORTED,
    IS_NPU,
    IS_NVIDIA,
    IS_TF32_SUPPORTED,
    autotune_cache_kwargs,
    check_shared_mem,
)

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
# TF32 rounding makes safe-gate gradient error grow with context length; bf16x3 reduces it and runs faster than TF32.
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=1, num_stages=num_stages)
        for BK in [32, 64]
        for num_stages in [2, 3]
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
    to ``Ai`` and zeros the upper-right quadrant of ``Akk`` for ``chunk_kda_fwd_kernel_inter_solve_fused``.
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
        for num_stages in [2, 3]
    ],
    key=['H', 'HV', 'K', 'BT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_kda_fwd_kernel_inter_solve_fused(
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


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['BK', 'NC', 'BT', 'HV'],
    restore_value=['dq2', 'dk2', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_kda_bwd_kernel_intra(
    q,
    k,
    g,
    beta,
    dAqk,
    dAkk,
    dq,
    dk,
    dq2,
    dk2,
    dg,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    i_k, i_i = i_kc // NC, i_kc % NC

    total_tokens = B * T
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv

    dAqk += (bos * HV + i_hv) * BT
    dAkk += (bos * HV + i_hv) * BT
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dq2 += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    db += (i_k * total_tokens + bos) * HV + i_hv

    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    m_c = o_c < T
    m_ck = m_c[:, None] & m_k[None, :]
    m_dAf = m_c[:, None] & (o_i[None, :] < BT)
    p_g = g + o_c[:, None] * (HV*K) + o_k[None, :]
    b_g = tl.load(p_g, mask=m_ck, other=0.0).to(tl.float32)

    p_b = beta + o_c * HV
    b_b = tl.load(p_b, mask=m_c, other=0.0)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    if i_i > 0:
        # [1, BK]
        b_gn = tl.load(g + i_ti * HV*K + o_k, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            m_jk = (o_j < T)[:, None] & m_k[None, :]
            p_k = k + o_j[:, None] * (H*K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (HV*K) + o_k[None, :]
            p_dAqk = dAqk + o_c[:, None] * (HV*BT) + (i_j * BC + o_i)[None, :]
            p_dAkk = dAkk + o_c[:, None] * (HV*BT) + (i_j * BC + o_i)[None, :]
            # [BC, BK]
            b_k = tl.load(p_k, mask=m_jk, other=0.0)
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kg = b_k * exp2(b_gn - b_gk)
            # [BC, BC]
            b_dAqk = tl.load(p_dAqk, mask=m_dAf, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dAf, other=0.0)
            # [BC, BK]
            b_dq = tl.dot(b_dAqk, b_kg, b_dq)
            b_dk = tl.dot(b_dAkk, b_kg, b_dk)
        b_gqn = exp2(b_g - b_gn)
        b_dq *= b_gqn
        b_dk *= b_gqn

    o_i = tl.arange(0, BC)
    m_dA = (i_ti + o_i) < T
    o_dA = (i_ti + o_i) * HV*BT + i_i * BC
    p_kj = k + i_ti * H*K + o_k
    p_gkj = g + i_ti * HV*K + o_k

    p_q = q + o_c[:, None] * (H*K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H*K) + o_k[None, :]
    b_q = tl.load(p_q, mask=m_ck, other=0.0)
    b_k = tl.load(p_k, mask=m_ck, other=0.0)

    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
    o_dAt = i_ti * HV * BT + i_i * BC + o_i
    p_qj = q + i_ti * H * K + o_k
    p_bj = beta + i_ti * HV
    for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
        m_i = (o_i >= j) & m_dA
        m_it = (o_i <= j) & m_dA
        # [BC]
        b_dAqk = tl.load(dAqk + o_dA + j, mask=m_i, other=0.0)
        b_dAkk = tl.load(dAkk + o_dA + j, mask=m_i, other=0.0)
        b_dAqkt = tl.load(dAqk + o_dAt + j * HV * BT, mask=m_it, other=0.0)
        b_dAkkt = tl.load(dAkk + o_dAt + j * HV * BT, mask=m_it, other=0.0)
        # [BK]
        b_qj = tl.load(p_qj, mask=m_k, other=0.0).to(tl.float32)
        b_kj = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
        b_gkj = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
        b_bj = tl.load(p_bj).to(tl.float32)
        # [BC, BK]
        b_g_diff = tl.where((o_i >= j)[:, None], b_g - b_gkj[None, :], b_gkj[None, :] - b_g)
        b_g_exp = exp2(tl.where(m_dA[:, None], b_g_diff, 0.0))
        b_gqk = tl.where(m_i[:, None], b_g_exp, 0.0)
        b_dq += b_dAqk[:, None] * b_kj[None, :] * b_gqk
        b_dk += b_dAkk[:, None] * b_kj[None, :] * b_gqk
        b_gkq = tl.where(m_it[:, None], b_g_exp, 0.0)
        b_dkt += (b_dAqkt[:, None] * b_qj[None, :] + b_dAkkt[:, None] * (b_kj * b_bj)[None, :]) * b_gkq

        p_qj += H * K
        p_kj += H * K
        p_gkj += HV * K
        p_bj += HV

    b_db = tl.sum(b_dk * b_k, 1)
    b_dk *= b_b[:, None]

    p_dq = dq + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (HV*K) + o_k[None, :]
    p_db = db + o_c * HV

    b_dg = b_q * b_dq
    b_dq += tl.load(p_dq, mask=m_ck, other=0.0)
    tl.store(p_dq2, b_dq.to(p_dq2.dtype.element_ty), mask=m_ck)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_c)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        b_dkt2 = tl.zeros([BC, BK], dtype=tl.float32)
        # [1, BK]
        b_gn = tl.load(g + (min(i_ti + BC, T) - 1) * HV*K + o_k, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = (o_i[:, None] < BT) & m_j[None, :]
            p_q = q + o_j[:, None] * (H*K) + o_k[None, :]
            p_k = k + o_j[:, None] * (H*K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (HV*K) + o_k[None, :]
            p_b = beta + o_j * HV
            p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (HV*BT)
            p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (HV*BT)
            # [BC]
            b_b = tl.load(p_b, mask=m_j, other=0.0)
            # [BC, BK]
            b_q = tl.load(p_q, mask=m_jk, other=0.0)
            b_kb = tl.load(p_k, mask=m_jk, other=0.0) * b_b[:, None]
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0).to(tl.float32)
            # [BC, BC]
            b_dAqk = tl.load(p_dAqk, mask=m_dAj, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dAj, other=0.0)

            # [BC, BK]
            b_gkn = exp2(b_gk - b_gn)
            b_qg = b_q * tl.where(m_j[:, None], b_gkn, 0)
            b_kbg = b_kb * tl.where(m_j[:, None], b_gkn, 0)
            # [BC, BK]
            # (SY 09/17) important to not use bf16 here to have a good precision.
            b_dkt2 = tl.dot(b_dAqk, b_qg, b_dkt2)
            b_dkt2 = tl.dot(b_dAkk, b_kbg, b_dkt2)
        b_dkt += b_dkt2 * exp2(b_gn - b_g)
    p_dk = dk + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (HV*K) + o_k[None, :]

    b_dg += (b_dk - b_dkt) * b_k + tl.load(p_dg, mask=m_ck, other=0.0)
    b_dk += tl.load(p_dk, mask=m_ck, other=0.0)
    b_dk += b_dkt

    tl.store(p_dk2, b_dk.to(p_dk2.dtype.element_ty), mask=m_ck)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_ck)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4]
    ] + [
        triton.Config({}, num_warps=4, num_stages=num_stages, maxnreg=128)
        for num_stages in ([2, 3] if IS_NVIDIA else [])
    ],
    key=['BK', 'NC', 'BT', 'HV'],
    restore_value=['dq2', 'dk2', 'dg'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_kda_bwd_kernel_intra_safe_gate(
    q,
    k,
    g,
    beta,
    dAqk,
    dAkk,
    dq,
    dk,
    dq2,
    dk2,
    dg,
    db,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    i_k, i_i = i_kc // NC, i_kc % NC

    total_tokens = B * T
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv

    dAqk += (bos * HV + i_hv) * BT
    dAkk += (bos * HV + i_hv) * BT
    dq += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dq2 += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    db += (i_k * total_tokens + bos) * HV + i_hv

    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    o_Ai = i_i * BC + o_i
    m_c = o_c < T
    m_Ai = o_Ai < BT
    m_ck = m_c[:, None] & m_k[None, :]
    i_te = min(i_ti + BC, T) - 1

    # run the future-block dkt loop first while only b_dkt is live to cut peak register pressure
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        b_gn_end = tl.load(g + i_te * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dAj = m_j[:, None] & m_Ai[None, :]

            b_gk = tl.load(g + o_j[:, None] * (HV * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_gkn = tl.where(m_j[:, None], exp2(b_gk - b_gn_end), 0.0)
            b_q = tl.load(q + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
            # load row-contiguous tiles and transpose in registers to keep dA loads coalesced
            b_dAqk = tl.trans(tl.load(dAqk + o_j[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dkt = tl.dot(b_dAqk, b_q * b_gkn, b_dkt)

            b_b = tl.load(beta + o_j * HV, mask=m_j, other=0.0)
            b_kb = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0) * b_b[:, None]
            b_dAkk = tl.trans(tl.load(dAkk + o_j[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAj, other=0.0))
            b_dkt = tl.dot(b_dAkk, b_kb * b_gkn, b_dkt)

    b_dq = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk = tl.zeros([BC, BK], dtype=tl.float32)
    b_gn = tl.load(g + i_ti * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
    if i_i > 0:
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            o_Aj = i_j * BC + o_i
            m_dAf = m_c[:, None] & (o_Aj[None, :] < BT)

            # prior sub-chunks (i_j < i_i) are strictly within T since i_ti < T
            b_k = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_gk = tl.load(g + o_j[:, None] * (HV * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kg = b_k * exp2(b_gn - b_gk)
            b_dAqk = tl.load(dAqk + o_c[:, None] * (HV * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
            b_dAkk = tl.load(dAkk + o_c[:, None] * (HV * BT) + o_Aj[None, :], mask=m_dAf, other=0.0)
            b_dq = tl.dot(b_dAqk, b_kg, b_dq)
            b_dk = tl.dot(b_dAkk, b_kg, b_dk)

    b_g = tl.load(g + o_c[:, None] * (HV * K) + o_k[None, :], mask=m_ck, other=0.0).to(tl.float32)
    if i_i < NC - 1:
        b_gn_end = tl.load(g + i_te * HV * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_dkt *= exp2(b_gn_end - b_g)
    if i_i > 0:
        b_gqn = exp2(b_g - b_gn)
        b_dq *= b_gqn
        b_dk *= b_gqn

    b_b = tl.load(beta + o_c * HV, mask=m_c, other=0.0)
    b_q = tl.load(q + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)
    b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_ck, other=0.0)

    # match the forward anchor so shared query/key diagonal gate factors cancel
    b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT
    m_dAf = m_c[:, None] & m_Ai[None, :]
    b_dAqk = tl.load(dAqk + o_c[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAf, other=0.0).to(tl.float32)
    b_dAkk = tl.load(dAkk + o_c[:, None] * (HV * BT) + o_Ai[None, :], mask=m_dAf, other=0.0).to(tl.float32)

    m_i = (o_i[:, None] >= o_i[None, :]) & m_c[:, None] & m_c[None, :]
    b_dAqk = tl.where(m_i, b_dAqk, 0.0)
    b_dAkk = tl.where(m_i, b_dAkk, 0.0)
    b_g_diag = tl.where(m_c[:, None], b_g - b_gn, 0.0)
    b_gq_diag = tl.where(m_c[:, None], exp2(b_g_diag), 0.0)
    b_gk_diag = tl.where(m_c[:, None], exp2(-b_g_diag), 0.0)

    b_kg = b_k * b_gk_diag
    b_dq += tl.dot(b_dAqk, b_kg, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag
    b_dk += tl.dot(b_dAkk, b_kg, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag

    # finish and store dq before diagonal dkt dots to keep b_dq out of the peak live set
    p_dq = dq + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (HV * K) + o_k[None, :]
    p_db = db + o_c * HV

    b_dg = b_q * b_dq
    b_dq += tl.load(p_dq, mask=m_ck, other=0.0)
    tl.store(p_dq2, b_dq.to(p_dq2.dtype.element_ty), mask=m_ck)

    b_db = tl.sum(b_dk * b_k, axis=1)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_c)
    b_dk *= b_b[:, None]

    b_dkt_diag = tl.dot(tl.trans(b_dAqk), b_q * b_gq_diag, input_precision=SAFE_GATE_DOT_PRECISION)
    b_dkt_diag = tl.dot(
        tl.trans(b_dAkk),
        b_k * b_b[:, None] * b_gq_diag,
        acc=b_dkt_diag,
        input_precision=SAFE_GATE_DOT_PRECISION,
    )
    b_dkt += b_dkt_diag * b_gk_diag

    p_dk = dk + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (HV * K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (HV * K) + o_k[None, :]

    b_dg += (b_dk - b_dkt) * b_k + tl.load(p_dg, mask=m_ck, other=0.0)
    b_dk += tl.load(p_dk, mask=m_ck, other=0.0)
    b_dk += b_dkt

    tl.store(p_dk2, b_dk.to(p_dk2.dtype.element_ty), mask=m_ck)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_ck)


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
    """Compute intra-chunk factors and solve the triangular KDA system.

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
    B, T, H, K, HV = *k.shape, gk.shape[2]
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
    grid = (B * HV * NC * NT,)
    chunk_kda_fwd_kernel_intra_sub_chunk[grid](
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
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
        USE_GRAPH=use_graph,
    )
    if BT > 2 * BC:
        grid = (B * HV * NT,)
        chunk_kda_fwd_kernel_inter_solve_fused[grid](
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
    w, u, qg, kg = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=Akk,
        q=q if disable_recompute else None,
        gk=gk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )
    return w, u, qg, kg, Aqk, Akk


@dispatch
def chunk_kda_bwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_graph: bool = False,
    output_dtype: torch.dtype | None = None,
):
    B, T, H, K, HV = *k.shape, g.shape[2]
    BT = chunk_size
    BC = min(16, BT)
    BK = min(64 if check_shared_mem() else 32, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    if dg.dtype != torch.float:
        dg = dg.float()
    if use_graph:
        db2 = get_static_buffer("intra_db2", (NK, *beta.shape), torch.float, beta.device, zero=IS_NPU)
    else:
        db2 = beta.new_empty(NK, *beta.shape, dtype=torch.float)
    dq2 = dq if output_dtype is None or output_dtype == dq.dtype else dq.new_empty(dq.shape, dtype=output_dtype)
    dk2 = dk if output_dtype is None or output_dtype == dk.dtype else dk.new_empty(dk.shape, dtype=output_dtype)
    grid = (NK * NC * NT, B * HV)
    kernel = chunk_kda_bwd_kernel_intra_safe_gate if safe_gate else chunk_kda_bwd_kernel_intra
    gate_kwargs = {'GATE_SHIFT': (-lower_bound if lower_bound is not None else 2.0) * RCP_LN2} if safe_gate else {}
    kernel[grid](
        q=q,
        k=k,
        g=g,
        beta=beta,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dk=dk,
        dq2=dq2,
        dk2=dk2,
        dg=dg,
        db=db2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        **gate_kwargs,
        USE_GRAPH=use_graph,
    )
    db = db2.sum(0).add_(db)

    return dq2, dk2, db, dg
