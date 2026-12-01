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
from fla.ops.utils.op import exp2, gather, unflatten_program_id
from fla.ops.utils.solve_tril import (
    FLA_TRIL_PRECISION,
    forward_substitution_16x16,
    recursive_doubling_16x16,
)
from fla.utils import (
    IS_GATHER_SUPPORTED,
    IS_NPU,
    IS_TF32_SUPPORTED,
    TRITON_ABOVE_3_6_0,
    autotune_cache_kwargs,
    check_shared_mem,
)


def _resolve_solve_tril_precision() -> tuple[str, str]:
    if os.environ.get('FLA_TRIL_PRECISION') is not None:
        dot_precision = FLA_TRIL_PRECISION
    elif TRITON_ABOVE_3_6_0 and not IS_NPU:
        dot_precision = 'bf16x3'
    elif IS_TF32_SUPPORTED:
        dot_precision = 'tf32x3'
    else:
        dot_precision = 'ieee'
    if (
        (dot_precision in ('tf32', 'tf32x3') and not IS_TF32_SUPPORTED)
        or (dot_precision == 'bf16x3' and not (TRITON_ABOVE_3_6_0 and not IS_NPU))
    ):
        dot_precision = 'ieee'
    method = 'forward_substitution' if dot_precision == 'ieee' else 'recursive_doubling'
    return dot_precision, method


SOLVE_TRIL_DOT_PRECISION, SOLVE_TRIL_METHOD = _resolve_solve_tril_precision()
# TF32 rounding makes safe-gate gradient error grow with context length; bf16x3 reduces it and runs faster than TF32.
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if TRITON_ABOVE_3_6_0 and not IS_NPU else 'ieee')

################################################################################
# Hierarchical intra-chunk Aqk/Akk + triangular solve kernels
################################################################################


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=1, num_stages=num_stages)
        for BK in [32, 64]
        for num_stages in [2, 3]
    ],
    key=["K", "BT", "USE_SAFE_GATE", "DOT_PRECISION", "SOLVE_METHOD"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_kda_fwd_kernel_intra_32(
    q,
    k,
    g,
    beta,
    Aqk,
    Akkd,
    Akk,
    Mdiag,
    scale,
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
    IS_VARLEN: tl.constexpr,
    USE_SAFE_GATE: tl.constexpr,
    REUSE_GQ1: tl.constexpr,
    STORE_MDIAG: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    INV_SHIFT: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    SOLVE_METHOD: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """
    Compute each 32-token half-chunk (2x16 sub-chunks) of Aqk and inverted Akk.

    For BT=32 this completes the entire intra-chunk solve in a single launch.
    For BT=64 it runs both 32x32 diagonal blocks in parallel, zeros the upper-right
    32x32 quadrant of Akk, and writes FP32 diagonal inverses to Mdiag for the
    bottom-left 32x32 merge kernel.
    """
    pid = tl.program_id(0).to(tl.int64)
    BH = B * HV
    n_halves: tl.constexpr = BT // (2 * BC)
    i_bh = pid % BH
    i_ht = pid // BH
    i_half = i_ht % n_halves
    i_t = i_ht // n_halves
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

    half_in_chunk = i_half * (2 * BC)
    i_tc0 = i_t * BT + half_in_chunk
    if i_tc0 >= T:
        return
    i_tc1 = i_tc0 + BC
    has_tc1 = i_tc1 < T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT
    if not USE_SAFE_GATE:
        Akkd += (bos * HV + i_hv) * BC
    if STORE_MDIAG:
        Mdiag += (bos * HV + i_hv) * (2 * BC)

    o_i = tl.arange(0, BC)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T

    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    half_shift: tl.constexpr = 0.5 * (BC - 1) * GATE_SHIFT

    if USE_SAFE_GATE:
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
        b_gn1 = tl.load(g + i_tc1 * HV * K + o_k, mask=m_k & has_tc1, other=0.0)[None, :]

        if USE_SAFE_GATE:
            b_gn0 = tl.load(g + i_tc0 * HV * K + o_k, mask=m_k, other=0.0)[None, :]
            b_gm0 = (b_g0 - (b_gn0 - half_shift)).to(tl.float32)
            b_gq0 = tl.where(m_tc0[:, None], exp2(b_gm0), 0.0)
            b_kgt0 = tl.trans(b_k0 * tl.where(m_tc0[:, None], exp2(-b_gm0), 0.0))
            b_q0 = tl.load(q + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_ck0, other=0.0)
            b_Aqk00 = tl.dot(b_q0 * b_gq0, b_kgt0, b_Aqk00)
            b_Akk00 = tl.dot(b_k0 * b_gq0, b_kgt0, b_Akk00)
            if REUSE_GQ1:
                # Rescale b_kgt0 from anchor (gn0 - half_shift) to gn1, avoiding a second [16, BK] exp2 + transpose.
                b_s10 = exp2(tl.where(has_tc1, (b_gn1 - b_gn0 + half_shift).to(tl.float32), 0.0))
                b_kgt10 = b_kgt0 * tl.trans(b_s10)
            else:
                b_kgt10 = tl.trans(b_k0 * tl.where(m_tc0[:, None] & has_tc1, exp2((b_gn1 - b_g0).to(tl.float32)), 0.0))
        else:
            b_kgt10 = tl.trans(b_k0 * tl.where(m_tc0[:, None] & has_tc1, exp2((b_gn1 - b_g0).to(tl.float32)), 0.0))

        b_k1 = tl.load(k + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0)
        b_g1 = tl.load(g + o_c1[:, None] * (HV * K) + o_k[None, :], mask=m_ck1, other=0.0)
        b_q1 = tl.load(q + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0)

        if USE_SAFE_GATE:
            b_gm1 = (b_g1 - (b_gn1 - half_shift)).to(tl.float32)
            b_gq1 = tl.where(m_tc1[:, None], exp2(b_gm1), 0.0)
            b_kgt1 = tl.trans(b_k1 * tl.where(m_tc1[:, None], exp2(-b_gm1), 0.0))
            b_qg1 = b_q1 * b_gq1
            b_kg1 = b_k1 * b_gq1
            b_Aqk11 = tl.dot(b_qg1, b_kgt1, b_Aqk11)
            b_Akk11 = tl.dot(b_kg1, b_kgt1, b_Akk11)
            if REUSE_GQ1:
                # b_gq1 = exp2(b_g1 - b_gn1 + half_shift); undo the constant shift after the K-loop.
                b_Aqk10 = tl.dot(b_qg1, b_kgt10, b_Aqk10)
                b_Akk10 = tl.dot(b_kg1, b_kgt10, b_Akk10)
            else:
                b_gqn1 = tl.where(m_tc1[:, None], exp2((b_g1 - b_gn1).to(tl.float32)), 0.0)
                b_Aqk10 = tl.dot(b_q1 * b_gqn1, b_kgt10, b_Aqk10)
                b_Akk10 = tl.dot(b_k1 * b_gqn1, b_kgt10, b_Akk10)
        else:
            b_gqn1 = tl.where(m_tc1[:, None], exp2((b_g1 - b_gn1).to(tl.float32)), 0.0)
            b_Aqk10 = tl.dot(b_q1 * b_gqn1, b_kgt10, b_Aqk10)
            b_Akk10 = tl.dot(b_k1 * b_gqn1, b_kgt10, b_Akk10)

    if USE_SAFE_GATE:
        tl.store(
            Aqk + o_c0[:, None] * (HV * BT) + (half_in_chunk + o_i)[None, :],
            tl.where(m_Aqk, b_Aqk00 * scale, 0.0).to(Aqk.dtype.element_ty),
            mask=m_tc0[:, None],
        )
        if has_tc1:
            if REUSE_GQ1:
                b_Aqk10 = b_Aqk10 * (scale * INV_SHIFT)
            else:
                b_Aqk10 = b_Aqk10 * scale
            tl.store(
                Aqk + o_c1[:, None] * (HV * BT) + (half_in_chunk + o_i)[None, :],
                b_Aqk10.to(Aqk.dtype.element_ty),
                mask=m_tc1[:, None],
            )
            tl.store(
                Aqk + o_c1[:, None] * (HV * BT) + (half_in_chunk + BC + o_i)[None, :],
                tl.where(m_Aqk, b_Aqk11 * scale, 0.0).to(Aqk.dtype.element_ty),
                mask=m_tc1[:, None],
            )
    elif has_tc1:
        tl.store(
            Aqk + o_c1[:, None] * (HV * BT) + (half_in_chunk + o_i)[None, :],
            (b_Aqk10 * scale).to(Aqk.dtype.element_ty),
            mask=m_tc1[:, None],
        )

    if USE_SAFE_GATE:
        b_b0 = tl.load(beta + o_c0 * HV, mask=m_tc0, other=0.0).to(tl.float32)
        b_Ai00 = -tl.where(m_Akk, b_Akk00 * b_b0[:, None], 0.0)
    else:
        b_Ai00 = -tl.where(
            m_Akk,
            tl.load(Akkd + o_c0[:, None] * (HV * BC) + o_i[None, :], mask=m_tc0[:, None], other=0.0).to(tl.float32),
            0.0,
        )

    if SOLVE_METHOD == 'recursive_doubling':
        b_Ai00 = recursive_doubling_16x16(b_Ai00, DOT_PRECISION)
    elif USE_SAFE_GATE:
        for i in range(2, BC):
            m_r = (o_i == i)[:, None]
            b_a0 = tl.sum(tl.where(m_r, b_Ai00, 0.0), 0)
            b_a0 = b_a0 + tl.sum(b_a0[:, None] * b_Ai00, 0)
            b_Ai00 = tl.where(m_r, b_a0[None, :], b_Ai00)
        b_Ai00 += m_I
    else:
        b_Ai00 = forward_substitution_16x16(Akkd, b_Ai00, i_tc0, T, HV, BC) + m_I

    tl.store(
        Akk + o_c0[:, None] * (HV * BT) + (half_in_chunk + o_i)[None, :],
        b_Ai00.to(Akk.dtype.element_ty),
        mask=m_tc0[:, None],
    )
    tl.store(
        Akk + o_c0[:, None] * (HV * BT) + (half_in_chunk + BC + o_i)[None, :],
        tl.zeros([BC, BC], dtype=Akk.dtype.element_ty),
        mask=m_tc0[:, None],
    )
    if STORE_MDIAG:
        tl.store(
            Mdiag + o_c0[:, None] * (HV * 2 * BC) + o_i[None, :],
            b_Ai00,
            mask=m_tc0[:, None],
        )
        tl.store(
            Mdiag + o_c0[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :],
            tl.zeros([BC, BC], dtype=tl.float32),
            mask=m_tc0[:, None],
        )

    if has_tc1:
        b_b1 = tl.load(beta + o_c1 * HV, mask=m_tc1, other=0.0).to(tl.float32)
        if REUSE_GQ1:
            b_Akk10 = b_Akk10 * (b_b1 * INV_SHIFT)[:, None]
        else:
            b_Akk10 = b_Akk10 * b_b1[:, None]
        # Absorb b_Ai00 before inverting b_Ai11 so the two 16x16 inverses do not overlap in registers.
        b_Akk10 = tl.dot(b_Akk10, b_Ai00, input_precision=DOT_PRECISION)

        if USE_SAFE_GATE:
            b_Ai11 = -tl.where(m_Akk, b_Akk11 * b_b1[:, None], 0.0)
        else:
            b_Ai11 = -tl.where(
                m_Akk,
                tl.load(Akkd + o_c1[:, None] * (HV * BC) + o_i[None, :], mask=m_tc1[:, None], other=0.0).to(tl.float32),
                0.0,
            )

        if SOLVE_METHOD == 'recursive_doubling':
            b_Ai11 = recursive_doubling_16x16(b_Ai11, DOT_PRECISION)
        elif USE_SAFE_GATE:
            for i in range(2, BC):
                m_r = (o_i == i)[:, None]
                b_a1 = tl.sum(tl.where(m_r, b_Ai11, 0.0), 0)
                b_a1 = b_a1 + tl.sum(b_a1[:, None] * b_Ai11, 0)
                b_Ai11 = tl.where(m_r, b_a1[None, :], b_Ai11)
            b_Ai11 += m_I
        else:
            b_Ai11 = forward_substitution_16x16(Akkd, b_Ai11, i_tc1, T, HV, BC) + m_I

        b_Ai10 = -tl.dot(b_Ai11, b_Akk10, input_precision=DOT_PRECISION)

        tl.store(
            Akk + o_c1[:, None] * (HV * BT) + (half_in_chunk + o_i)[None, :],
            b_Ai10.to(Akk.dtype.element_ty),
            mask=m_tc1[:, None],
        )
        tl.store(
            Akk + o_c1[:, None] * (HV * BT) + (half_in_chunk + BC + o_i)[None, :],
            b_Ai11.to(Akk.dtype.element_ty),
            mask=m_tc1[:, None],
        )
        if STORE_MDIAG:
            tl.store(
                Mdiag + o_c1[:, None] * (HV * 2 * BC) + o_i[None, :],
                b_Ai10,
                mask=m_tc1[:, None],
            )
            tl.store(
                Mdiag + o_c1[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :],
                b_Ai11,
                mask=m_tc1[:, None],
            )

    if BT == 64 and i_half == 0:
        o_2c = tl.arange(0, 2 * BC)
        o_c01 = i_tc0 + o_2c
        tl.store(
            Akk + o_c01[:, None] * (HV * BT) + (2 * BC + o_2c)[None, :],
            tl.zeros([2 * BC, 2 * BC], dtype=Akk.dtype.element_ty),
            mask=(o_c01 < T)[:, None],
        )


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK, num_warps in [(32, 1), (32, 2), (64, 2)]
        for num_stages in [2, 3]
    ],
    key=["K", "DOT_PRECISION"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_kda_fwd_kernel_intra_64_merge(
    q,
    k,
    g,
    beta,
    Aqk,
    Mdiag,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    B2C: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """
    Compute the bottom-left 32x32 off-diagonal quadrant of Aqk and merge Akk_inv for BT=64.

    Anchors at G[i_tc2] (strictly causal, both exp2 factors in (0, 1] since G is non-increasing),
    then computes M_BL = -(M23 @ Akk23_01) @ M01 at DOT_PRECISION using FP32 Mdiag from the 32x32 pass.
    """
    pid = tl.program_id(0).to(tl.int64)
    BH = B * HV
    i_bh = pid % BH
    i_t = pid // BH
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

    i_tc0 = i_t * BT
    i_tc2 = i_tc0 + B2C
    if i_tc2 >= T:
        return

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT
    Mdiag += (bos * HV + i_hv) * B2C

    o_2c = tl.arange(0, B2C)
    o_c01 = i_tc0 + o_2c
    o_c23 = i_tc2 + o_2c
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T

    b_Aqk = tl.zeros([B2C, B2C], dtype=tl.float32)
    b_Akk = tl.zeros([B2C, B2C], dtype=tl.float32)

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

    tl.store(
        Aqk + o_c23[:, None] * (HV * BT) + o_2c[None, :],
        (b_Aqk * scale).to(Aqk.dtype.element_ty),
        mask=m_tc23[:, None],
    )

    b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0).to(tl.float32)
    b_Akk = b_Akk * b_b23[:, None]

    # Multiply M23 first so M23 and M01 do not overlap in registers.
    b_M23 = tl.load(Mdiag + o_c23[:, None] * (HV * B2C) + o_2c[None, :], mask=m_tc23[:, None], other=0.0)
    b_Akk = tl.dot(b_M23, b_Akk, input_precision=DOT_PRECISION)
    b_M01 = tl.load(Mdiag + o_c01[:, None] * (HV * B2C) + o_2c[None, :], mask=m_tc01[:, None], other=0.0)
    b_M_BL = -tl.dot(b_Akk, b_M01, input_precision=DOT_PRECISION)
    tl.store(
        Akk + o_c23[:, None] * (HV * BT) + o_2c[None, :],
        b_M_BL.to(Akk.dtype.element_ty),
        mask=m_tc23[:, None],
    )


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4]
    ],
    key=['BK', 'NC', 'BT', 'HV', 'SAFE_GATE'],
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
    dq2,
    dk,
    dk2,
    dg,
    dg2,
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
    SAFE_GATE: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GATHER: tl.constexpr,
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
    dq2 += (bos * HV + i_hv) * K
    dk += (bos * HV + i_hv) * K
    dk2 += (bos * HV + i_hv) * K
    dg += (bos * HV + i_hv) * K
    dg2 += (bos * HV + i_hv) * K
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

    b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)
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
            b_dq2 = tl.dot(b_dAqk, b_kg, b_dq2)
            b_dk2 = tl.dot(b_dAkk, b_kg, b_dk2)
        b_gqn = exp2(b_g - b_gn)
        b_dq2 *= b_gqn
        b_dk2 *= b_gqn

    o_i = tl.arange(0, BC)
    m_dA = (i_ti + o_i) < T
    o_dA = (i_ti + o_i) * HV*BT + i_i * BC
    p_kj = k + i_ti * H*K + o_k
    p_gkj = g + i_ti * HV*K + o_k

    p_q = q + o_c[:, None] * (H*K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H*K) + o_k[None, :]
    b_q = tl.load(p_q, mask=m_ck, other=0.0)
    b_k = tl.load(p_k, mask=m_ck, other=0.0)
    # match the forward anchor so shared query/key diagonal gate factors cancel
    if SAFE_GATE:
        if USE_GATHER:
            b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
        else:
            b_gn = tl.load(g + i_ti * HV*K + o_k, mask=m_k, other=0).to(tl.float32)[None, :]
        b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT

        p_dAqk = dAqk + o_c[:, None] * (HV*BT) + (i_i * BC + o_i)[None, :]
        p_dAkk = dAkk + o_c[:, None] * (HV*BT) + (i_i * BC + o_i)[None, :]
        b_dAqk_diag = tl.load(p_dAqk, mask=m_dAf, other=0.0).to(tl.float32)
        b_dAkk_diag = tl.load(p_dAkk, mask=m_dAf, other=0.0).to(tl.float32)

        m_i_diag = (o_i[:, None] >= o_i[None, :]) & m_c[:, None] & m_c[None, :]
        b_dAqk_diag = tl.where(m_i_diag, b_dAqk_diag, 0.)
        b_dAkk_diag = tl.where(m_i_diag, b_dAkk_diag, 0.)
        b_g_diag = tl.where(m_c[:, None], b_g - b_gn, 0.)
        b_gq_diag = tl.where(m_c[:, None], exp2(b_g_diag), 0.)
        b_gk_diag = tl.where(m_c[:, None], exp2(-b_g_diag), 0.)

        b_k_exp_diag = b_k * b_gk_diag
        b_dq2 += tl.dot(b_dAqk_diag, b_k_exp_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag
        b_dk2 += tl.dot(b_dAkk_diag, b_k_exp_diag, input_precision=SAFE_GATE_DOT_PRECISION) * b_gq_diag

        b_q_exp_diag = b_q * b_gq_diag
        b_kb_exp_diag = b_k * b_b[:, None] * b_gq_diag
        b_dkt_diag = (
            tl.dot(tl.trans(b_dAqk_diag), b_q_exp_diag, input_precision=SAFE_GATE_DOT_PRECISION)
            + tl.dot(tl.trans(b_dAkk_diag), b_kb_exp_diag, input_precision=SAFE_GATE_DOT_PRECISION)
        ) * b_gk_diag
    else:
        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            # [BC]
            b_dAqk = tl.load(dAqk + o_dA + j, mask=m_dA, other=0)
            b_dAkk = tl.load(dAkk + o_dA + j, mask=m_dA, other=0)
            # [BK]
            b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
            b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
            # [BC, BK]
            m_i = o_i[:, None] >= j
            # [BC, BK]
            b_gqk = exp2(b_g - b_gkj[None, :])
            b_dq2 += tl.where(m_i, b_dAqk[:, None] * b_kj[None, :] * b_gqk, 0.)
            b_dk2 += tl.where(m_i, b_dAkk[:, None] * b_kj[None, :] * b_gqk, 0.)

            p_kj += H*K
            p_gkj += HV*K

    b_db = tl.sum(b_dk2 * b_k, 1)
    b_dk2 *= b_b[:, None]

    p_dq = dq + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (HV*K) + o_k[None, :]
    p_db = db + o_c * HV

    b_dg2 = b_q * b_dq2
    b_dq2 = b_dq2 + tl.load(p_dq, mask=m_ck, other=0.0)
    tl.store(p_dq2, b_dq2.to(p_dq2.dtype.element_ty), mask=m_ck)
    tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_c)

    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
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
            b_dkt = tl.dot(b_dAqk, b_qg, b_dkt)
            b_dkt = tl.dot(b_dAkk, b_kbg, b_dkt)
        b_dkt *= exp2(b_gn - b_g)
    if SAFE_GATE:
        b_dkt += b_dkt_diag
    else:
        o_dA = i_ti * HV*BT + i_i * BC + o_i
        p_qj = q + i_ti * H*K + o_k
        p_kj = k + i_ti * H*K + o_k
        p_gkj = g + i_ti * HV*K + o_k
        p_bj = beta + i_ti * HV
        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            # [BC,]
            b_dAqk = tl.load(dAqk + o_dA + j * HV*BT)
            b_dAkk = tl.load(dAkk + o_dA + j * HV*BT)
            # [BK,]
            b_qj = tl.load(p_qj, mask=m_k, other=0).to(tl.float32)
            b_kbj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32) * tl.load(p_bj)
            b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
            # [BC, BK]
            m_i = o_i[:, None] <= j
            b_gkq = exp2(b_gkj[None, :] - b_g)
            b_dkt += tl.where(m_i, b_dAqk[:, None] * b_qj[None, :] * b_gkq, 0.)
            b_dkt += tl.where(m_i, b_dAkk[:, None] * b_kbj[None, :] * b_gkq, 0.)

            p_qj += H*K
            p_kj += H*K
            p_gkj += HV*K
            p_bj += HV
    p_dk = dk + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (HV*K) + o_k[None, :]
    p_dg2 = dg2 + o_c[:, None] * (HV*K) + o_k[None, :]

    b_dg2 += (b_dk2 - b_dkt) * b_k + tl.load(p_dg, mask=m_ck, other=0.0)
    b_dk2 += tl.load(p_dk, mask=m_ck, other=0.0)
    b_dk2 += b_dkt

    tl.store(p_dk2, b_dk2.to(p_dk2.dtype.element_ty), mask=m_ck)
    tl.store(p_dg2, b_dg2.to(p_dg2.dtype.element_ty), mask=m_ck)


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
    n_halves = BT // (2 * BC)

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

    gate_shift = (-lower_bound if lower_bound is not None else 2.) * RCP_LN2
    half_shift = 0.5 * (BC - 1) * gate_shift
    # Keep exp2(half_shift) <= 2^25 (~3.3e7) so reusing shifted q1/k1 for block 10 stays well within FP32 range.
    reuse_gq1 = safe_gate and (half_shift <= 25.0)
    inv_shift = 2.0 ** (-half_shift) if reuse_gq1 else 1.0
    Mdiag = torch.empty(B, T, HV, 2 * BC, device=k.device, dtype=torch.float32) if BT == 64 else None

    chunk_kda_fwd_kernel_intra_32[(B * HV * n_halves * NT,)](
        q=q,
        k=k,
        g=gk,
        beta=beta,
        Aqk=Aqk,
        Akkd=Akkd,
        Akk=Akk,
        Mdiag=Mdiag,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        USE_SAFE_GATE=safe_gate,
        REUSE_GQ1=reuse_gq1,
        STORE_MDIAG=BT == 64,
        GATE_SHIFT=gate_shift,
        INV_SHIFT=inv_shift,
        DOT_PRECISION=SOLVE_TRIL_DOT_PRECISION,
        SOLVE_METHOD=SOLVE_TRIL_METHOD,
        USE_GRAPH=use_graph,
    )
    if BT == 64:
        chunk_kda_fwd_kernel_intra_64_merge[(B * HV * NT,)](
            q=q,
            k=k,
            g=gk,
            beta=beta,
            Aqk=Aqk,
            Mdiag=Mdiag,
            Akk=Akk,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            B=B,
            T=T,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            B2C=2 * BC,
            DOT_PRECISION=SOLVE_TRIL_DOT_PRECISION,
            USE_GRAPH=use_graph,
        )
        del Mdiag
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

    if use_graph:
        dq2 = get_static_buffer("intra_dq2", tuple(dq.shape), dq.dtype, dq.device, zero=IS_NPU)
        dk2 = get_static_buffer("intra_dk2", tuple(dk.shape), dk.dtype, dk.device, zero=IS_NPU)
        db2 = get_static_buffer("intra_db2", (NK, *beta.shape), torch.float, beta.device, zero=IS_NPU)
        dg2 = get_static_buffer("intra_dg2", tuple(dg.shape), torch.float, dg.device)
    else:
        dq2 = torch.empty_like(dq)
        dk2 = torch.empty_like(dk)
        db2 = beta.new_empty(NK, *beta.shape, dtype=torch.float)
        dg2 = torch.empty_like(dg, dtype=torch.float)
    grid = (NK * NC * NT, B * HV)
    chunk_kda_bwd_kernel_intra[grid](
        q=q,
        k=k,
        g=g,
        beta=beta,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dq2=dq2,
        dk=dk,
        dk2=dk2,
        dg=dg,
        dg2=dg2,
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
        SAFE_GATE=safe_gate,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
        USE_GATHER=IS_GATHER_SUPPORTED,
        USE_GRAPH=use_graph,
    )
    dq = dq2
    dk = dk2
    db = db2.sum(0).add_(db)
    dg = dg2

    return dq, dk, db, dg
