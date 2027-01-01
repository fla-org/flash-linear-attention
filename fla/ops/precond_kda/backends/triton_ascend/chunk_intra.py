# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Migrated from fla/ops/precond_kda/chunk_intra.py for triton-ascend: kernel bodies are
# verbatim copies; the @triton.autotune spaces keep only the tile axes because
# num_warps/num_stages are unsupported on this backend (each pruned candidate was
# one full aarch64 compile, ~9x the necessary cold-compile cost).

"""Precond-KDA intra kernels adapted for triton-ascend on Ascend NPU."""

from __future__ import annotations

import warnings

import torch
import triton
import triton.language as tl

from fla.ops.precond_kda.backends.triton_ascend.chunk_intra_token_parallel import (
    chunk_precond_kda_fwd_intra_token_parallel,
)

# Direct `_npu` import: the dispatched mainline entry would re-enter dispatch
# only to route straight back into this backend (kda backend precedent).
from fla.ops.precond_kda.backends.triton_ascend.wy_fast import recompute_w_u_fwd_npu as recompute_w_u_fwd
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2, gather, unflatten_program_id
from fla.utils import IS_GATHER_SUPPORTED, ascend_compile_kwargs

# mainline picks tf32x3 on TF32-capable GPUs; triton-ascend accepts ieee/hf32 only
DEFAULT_SOLVE_TRIL_PRECISION = 'ieee'
# triton-ascend accepts 'ieee'/'hf32' only; the safe-gate dots keep full fp32 on Ascend.
SAFE_GATE_DOT_PRECISION = tl.constexpr('ieee')


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'BK': lambda args: min(triton.next_power_of_2(args['K']), 64),
})
@triton.jit(do_not_specialize=['T'])
def chunk_precond_kda_fwd_kernel_inter_solve_fused(
    q,
    k,           # Original k (for Akk row side)
    k_precond,   # Preconditioned k (for column side)
    g,
    beta,
    Aqk,
    Akk_diag,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SOLVE_TRIL_DOT_PRECISION: tl.constexpr = 'tf32x3',
    USE_SAFE_GATE: tl.constexpr = False,
):
    """
    Fused kernel: compute inter-subchunk Akk + solve_tril in one pass.
    Asymmetric version: Aqk = q @ k_precond^T, Akk = k @ k_precond^T
    Prerequisite: token_parallel has already computed diagonal Akk blocks in Akk_diag.

    This kernel:
    1. Computes off-diagonal Aqk blocks -> writes to global
    2. Computes off-diagonal Akk blocks -> keeps in registers
    3. Loads diagonal Akk blocks from Akk_diag (fp32)
    4. Does forward substitution on diagonals (skipped when USE_SAFE_GATE)
    5. Computes merged Akk_inv
    6. Writes Akk_inv to Akk
    """
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT >= T:
        return

    i_tc0 = i_t * BT
    i_tc1 = i_t * BT + BC
    i_tc2 = i_t * BT + 2 * BC
    i_tc3 = i_t * BT + 3 * BC

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    k_precond += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    Aqk += (bos * H + i_h) * BT
    Akk += (bos * H + i_h) * BT
    Akk_diag += (bos * H + i_h) * BC

    o_i = tl.arange(0, BC)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    o_c2 = i_tc2 + o_i
    o_c3 = i_tc3 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T
    m_tc2 = o_c2 < T
    m_tc3 = o_c3 < T

    b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)

    b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)

    b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)

    ################################################################################
    # 1. off-diagonal blocks - ASYMMETRIC: column uses k_precond, row uses k
    ################################################################################
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K

        # Column side: load k_precond transposed (for Aqk and Akk column)
        m_kc0 = m_k[:, None] & m_tc0[None, :]
        p_kp0 = k_precond + o_k[:, None] + o_c0[None, :] * (H*K)
        p_g0 = g + o_k[:, None] + o_c0[None, :] * (H*K)
        b_kpt0 = tl.load(p_kp0, mask=m_kc0, other=0.0).to(tl.float32)  # k_precond transposed
        b_gt0 = tl.load(p_g0, mask=m_kc0, other=0.0).to(tl.float32)

        b_kpt1, b_gt1 = b_kpt0, b_gt0
        b_kpt2, b_gt2 = b_kpt0, b_gt0

        if i_tc1 < T:
            # Row side: q for Aqk, original k for Akk
            m_c1k = m_tc1[:, None] & m_k[None, :]
            p_q1 = q + o_c1[:, None] * (H*K) + o_k[None, :]
            p_k1 = k + o_c1[:, None] * (H*K) + o_k[None, :]
            p_kp1 = k_precond + o_c1[:, None] * (H*K) + o_k[None, :]
            p_g1 = g + o_c1[:, None] * (H*K) + o_k[None, :]
            # [BC, BK]
            b_q1 = tl.load(p_q1, mask=m_c1k, other=0.0).to(tl.float32)
            b_k1 = tl.load(p_k1, mask=m_c1k, other=0.0).to(tl.float32)  # Original k for row
            b_kp1 = tl.load(p_kp1, mask=m_c1k, other=0.0).to(tl.float32)  # k_precond for column
            b_g1 = tl.load(p_g1, mask=m_c1k, other=0.0).to(tl.float32)
            # [BK, BC]
            b_kpt1 = tl.trans(b_kp1)  # k_precond transposed
            b_gt1 = tl.trans(b_g1)
            # [BK]
            b_gn1 = tl.load(g + i_tc1 * H * K + o_k, mask=m_k, other=0).to(tl.float32)
            # [BC, BK]
            b_gqn1 = tl.where(m_tc1[:, None], exp2(b_g1 - b_gn1[None, :]), 0)
            b_qg1 = b_q1 * b_gqn1
            b_kg1 = b_k1 * b_gqn1  # Original k for Akk row
            # [BK, BC]
            b_kpgt = b_kpt0 * exp2(b_gn1[:, None] - b_gt0)  # k_precond for column
            # [BC, BC]
            b_Aqk10 = tl.dot(b_qg1, b_kpgt, b_Aqk10)
            b_Akk10 = tl.dot(b_kg1, b_kpgt, b_Akk10)  # Asymmetric: k @ k_precond^T

        if i_tc2 < T:
            m_c2k = m_tc2[:, None] & m_k[None, :]
            p_q2 = q + o_c2[:, None] * (H*K) + o_k[None, :]
            p_k2 = k + o_c2[:, None] * (H*K) + o_k[None, :]
            p_kp2 = k_precond + o_c2[:, None] * (H*K) + o_k[None, :]
            p_g2 = g + o_c2[:, None] * (H*K) + o_k[None, :]

            b_q2 = tl.load(p_q2, mask=m_c2k, other=0.0).to(tl.float32)
            b_k2 = tl.load(p_k2, mask=m_c2k, other=0.0).to(tl.float32)
            b_kp2 = tl.load(p_kp2, mask=m_c2k, other=0.0).to(tl.float32)
            b_g2 = tl.load(p_g2, mask=m_c2k, other=0.0).to(tl.float32)
            b_kpt2 = tl.trans(b_kp2)
            b_gt2 = tl.trans(b_g2)

            b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0).to(tl.float32)
            b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0)
            b_qg2 = b_q2 * b_gqn2
            b_kg2 = b_k2 * b_gqn2
            b_kpgt = b_kpt0 * exp2(b_gn2[:, None] - b_gt0)
            b_Aqk20 = tl.dot(b_qg2, b_kpgt, b_Aqk20)
            b_Akk20 = tl.dot(b_kg2, b_kpgt, b_Akk20)

            b_kpgt = b_kpt1 * exp2(b_gn2[:, None] - b_gt1)
            b_Aqk21 = tl.dot(b_qg2, b_kpgt, b_Aqk21)
            b_Akk21 = tl.dot(b_kg2, b_kpgt, b_Akk21)

        if i_tc3 < T:
            m_c3k = m_tc3[:, None] & m_k[None, :]
            p_q3 = q + o_c3[:, None] * (H*K) + o_k[None, :]
            p_k3 = k + o_c3[:, None] * (H*K) + o_k[None, :]
            p_g3 = g + o_c3[:, None] * (H*K) + o_k[None, :]
            b_q3 = tl.load(p_q3, mask=m_c3k, other=0.0).to(tl.float32)
            b_k3 = tl.load(p_k3, mask=m_c3k, other=0.0).to(tl.float32)
            b_g3 = tl.load(p_g3, mask=m_c3k, other=0.0).to(tl.float32)

            b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0).to(tl.float32)
            b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0)
            b_qg3 = b_q3 * b_gqn3
            b_kg3 = b_k3 * b_gqn3
            b_kpgt = b_kpt0 * exp2(b_gn3[:, None] - b_gt0)
            b_Aqk30 = tl.dot(b_qg3, b_kpgt, b_Aqk30)
            b_Akk30 = tl.dot(b_kg3, b_kpgt, b_Akk30)

            b_kpgt = b_kpt1 * exp2(b_gn3[:, None] - b_gt1)
            b_Aqk31 = tl.dot(b_qg3, b_kpgt, b_Aqk31)
            b_Akk31 = tl.dot(b_kg3, b_kpgt, b_Akk31)

            b_kpgt = b_kpt2 * exp2(b_gn3[:, None] - b_gt2)
            b_Aqk32 = tl.dot(b_qg3, b_kpgt, b_Aqk32)
            b_Akk32 = tl.dot(b_kg3, b_kpgt, b_Akk32)

    ################################################################################
    # 2. save off-diagonal Aqk blocks and prepare Akk
    ################################################################################
    if i_tc1 < T:
        p_Aqk10 = Aqk + o_c1[:, None] * (H*BT) + o_i[None, :]
        tl.store(p_Aqk10, (b_Aqk10 * scale).to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BC))

        b_b1 = tl.load(beta + bos * H + i_h + o_c1*H, mask=m_tc1, other=0.0).to(tl.float32)
        b_Akk10 = b_Akk10 * b_b1[:, None]
    if i_tc2 < T:
        p_Aqk20 = Aqk + o_c2[:, None] * (H*BT) + o_i[None, :]
        p_Aqk21 = Aqk + o_c2[:, None] * (H*BT) + (o_i + BC)[None, :]
        tl.store(p_Aqk20, (b_Aqk20 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BC))
        tl.store(p_Aqk21, (b_Aqk21 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BC))

        b_b2 = tl.load(beta + bos * H + i_h + o_c2*H, mask=m_tc2, other=0.0).to(tl.float32)
        b_Akk20 = b_Akk20 * b_b2[:, None]
        b_Akk21 = b_Akk21 * b_b2[:, None]
    if i_tc3 < T:
        p_Aqk30 = Aqk + o_c3[:, None] * (H*BT) + o_i[None, :]
        p_Aqk31 = Aqk + o_c3[:, None] * (H*BT) + (o_i + BC)[None, :]
        p_Aqk32 = Aqk + o_c3[:, None] * (H*BT) + (o_i + 2*BC)[None, :]
        tl.store(p_Aqk30, (b_Aqk30 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BC))
        tl.store(p_Aqk31, (b_Aqk31 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BC))
        tl.store(p_Aqk32, (b_Aqk32 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BC))

        b_b3 = tl.load(beta + bos * H + i_h + o_c3*H, mask=m_tc3, other=0.0).to(tl.float32)
        b_Akk30 = b_Akk30 * b_b3[:, None]
        b_Akk31 = b_Akk31 * b_b3[:, None]
        b_Akk32 = b_Akk32 * b_b3[:, None]

    ################################################################################
    # 3. load diagonal Akk blocks
    ################################################################################
    p_Akk00 = Akk_diag + o_c0[:, None] * (H*BC) + o_i[None, :]
    p_Akk11 = Akk_diag + o_c1[:, None] * (H*BC) + o_i[None, :]
    p_Akk22 = Akk_diag + o_c2[:, None] * (H*BC) + o_i[None, :]
    p_Akk33 = Akk_diag + o_c3[:, None] * (H*BC) + o_i[None, :]
    b_Ai00 = tl.load(p_Akk00, mask=m_tc0[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
    b_Ai11 = tl.load(p_Akk11, mask=m_tc1[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
    b_Ai22 = tl.load(p_Akk22, mask=m_tc2[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
    b_Ai33 = tl.load(p_Akk33, mask=m_tc3[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)

    ################################################################################
    # 4. forward substitution on diagonals
    ################################################################################
    o_i = tl.arange(0, BC)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    if not USE_SAFE_GATE:
        b_Ai00 = -tl.where(m_A, b_Ai00, 0)
        b_Ai11 = -tl.where(m_A, b_Ai11, 0)
        b_Ai22 = -tl.where(m_A, b_Ai22, 0)
        b_Ai33 = -tl.where(m_A, b_Ai33, 0)

        for i in range(2, min(BC, T - i_tc0)):
            b_a00 = -tl.load(Akk_diag + (i_tc0 + i) * H*BC + o_i)
            b_a00 = tl.where(o_i < i, b_a00, 0.)
            b_a00 += tl.sum(b_a00[:, None] * b_Ai00, 0)
            b_Ai00 = tl.where((o_i == i)[:, None], b_a00, b_Ai00)
        for i in range(BC + 2, min(2*BC, T - i_tc0)):
            b_a11 = -tl.load(Akk_diag + (i_tc0 + i) * H*BC + o_i)
            b_a11 = tl.where(o_i < i - BC, b_a11, 0.)
            b_a11 += tl.sum(b_a11[:, None] * b_Ai11, 0)
            b_Ai11 = tl.where((o_i == i - BC)[:, None], b_a11, b_Ai11)
        for i in range(2*BC + 2, min(3*BC, T - i_tc0)):
            b_a22 = -tl.load(Akk_diag + (i_tc0 + i) * H*BC + o_i)
            b_a22 = tl.where(o_i < i - 2*BC, b_a22, 0.)
            b_a22 += tl.sum(b_a22[:, None] * b_Ai22, 0)
            b_Ai22 = tl.where((o_i == i - 2*BC)[:, None], b_a22, b_Ai22)
        for i in range(3*BC + 2, min(4*BC, T - i_tc0)):
            b_a33 = -tl.load(Akk_diag + (i_tc0 + i) * H*BC + o_i)
            b_a33 = tl.where(o_i < i - 3*BC, b_a33, 0.)
            b_a33 += tl.sum(b_a33[:, None] * b_Ai33, 0)
            b_Ai33 = tl.where((o_i == i - 3*BC)[:, None], b_a33, b_Ai33)

        b_Ai00 += m_I
        b_Ai11 += m_I
        b_Ai22 += m_I
        b_Ai33 += m_I

    ################################################################################
    # 5. compute merged inverse using off-diagonals
    ################################################################################

    # we used tf32 to maintain matrix inverse's precision whenever possible.
    b_Ai10 = -tl.dot(
        tl.dot(b_Ai11, b_Akk10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai00,
        input_precision=SOLVE_TRIL_DOT_PRECISION
    )
    b_Ai21 = -tl.dot(
        tl.dot(b_Ai22, b_Akk21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai11,
        input_precision=SOLVE_TRIL_DOT_PRECISION
    )
    b_Ai32 = -tl.dot(
        tl.dot(b_Ai33, b_Akk32, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai22,
        input_precision=SOLVE_TRIL_DOT_PRECISION
    )

    b_Ai20 = -tl.dot(
        b_Ai22,
        tl.dot(b_Akk20, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION) +
        tl.dot(b_Akk21, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION
    )
    b_Ai31 = -tl.dot(
        b_Ai33,
        tl.dot(b_Akk31, b_Ai11, input_precision=SOLVE_TRIL_DOT_PRECISION) +
        tl.dot(b_Akk32, b_Ai21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION
    )
    b_Ai30 = -tl.dot(
        b_Ai33,
        tl.dot(b_Akk30, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION) +
        tl.dot(b_Akk31, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION) +
        tl.dot(b_Akk32, b_Ai20, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION
    )

    ################################################################################
    # 6. store full Akk_inv to Akk
    ################################################################################
    m_col = o_i[None, :] < BC
    p_Akk00 = Akk + o_c0[:, None] * (H*BT) + o_i[None, :]
    p_Akk10 = Akk + o_c1[:, None] * (H*BT) + o_i[None, :]
    p_Akk11 = Akk + o_c1[:, None] * (H*BT) + (o_i + BC)[None, :]
    p_Akk20 = Akk + o_c2[:, None] * (H*BT) + o_i[None, :]
    p_Akk21 = Akk + o_c2[:, None] * (H*BT) + (o_i + BC)[None, :]
    p_Akk22 = Akk + o_c2[:, None] * (H*BT) + (o_i + 2*BC)[None, :]
    p_Akk30 = Akk + o_c3[:, None] * (H*BT) + o_i[None, :]
    p_Akk31 = Akk + o_c3[:, None] * (H*BT) + (o_i + BC)[None, :]
    p_Akk32 = Akk + o_c3[:, None] * (H*BT) + (o_i + 2*BC)[None, :]
    p_Akk33 = Akk + o_c3[:, None] * (H*BT) + (o_i + 3*BC)[None, :]

    tl.store(p_Akk00, b_Ai00.to(Akk.dtype.element_ty), mask=m_tc0[:, None] & m_col)
    tl.store(p_Akk10, b_Ai10.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & m_col)
    tl.store(p_Akk11, b_Ai11.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & m_col)
    tl.store(p_Akk20, b_Ai20.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
    tl.store(p_Akk21, b_Ai21.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
    tl.store(p_Akk22, b_Ai22.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & m_col)
    tl.store(p_Akk30, b_Ai30.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
    tl.store(p_Akk31, b_Ai31.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
    tl.store(p_Akk32, b_Ai32.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & m_col)
    tl.store(p_Akk33, b_Ai33.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & m_col)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_precond_kda_fwd_kernel_intra_sub_chunk(
    q,
    k,           # Original k (for Akk row side)
    k_precond,   # Preconditioned k (for column side)
    g,
    beta,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GATHER: tl.constexpr,
):
    """
    Asymmetric sub_chunk kernel for preconditioned KDA.
    Computes diagonal Aqk and Akk blocks using block-level dot products.
    Key difference from symmetric KDA: column side uses k_precond.
    """
    i_t, i_i, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_c = i_ti + tl.arange(0, BC)
    m_c = o_c < T

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    k_precond = k_precond + (bos * H + i_h) * K
    g = g + (bos * H + i_h) * K
    beta = beta + bos * H + i_h
    Aqk = Aqk + (bos * H + i_h) * BT
    Akk = Akk + (bos * H + i_h) * BC

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_ck = m_c[:, None] & m_k[None, :]
    p_q = q + o_c[:, None] * (H*K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H*K) + o_k[None, :]
    p_kp = k_precond + o_c[:, None] * (H*K) + o_k[None, :]
    p_g = g + o_c[:, None] * (H*K) + o_k[None, :]

    b_q = tl.load(p_q, mask=m_ck, other=0.0)
    b_k = tl.load(p_k, mask=m_ck, other=0.0)
    b_kp = tl.load(p_kp, mask=m_ck, other=0.0)
    b_g = tl.load(p_g, mask=m_ck, other=0.0)
    b_beta = tl.load(beta + o_c*H, mask=m_c, other=0.0)

    if USE_GATHER:
        b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
    else:
        b_gn = tl.load(g + i_ti * H*K + o_k, mask=m_k, other=0.0)[None, :]
    b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT

    b_gm = (b_g - b_gn).to(tl.float32)

    b_gq = tl.where(m_c[:, None], exp2(b_gm), 0.)
    b_gk = tl.where(m_c[:, None], exp2(-b_gm), 0.)

    # Asymmetric: column side uses k_precond
    b_kpgt = tl.trans(b_kp * b_gk)

    b_Aqk = tl.dot(b_q * b_gq, b_kpgt) * scale
    b_Akk = tl.dot(b_k * b_gq, b_kpgt) * b_beta[:, None]

    o_i = tl.arange(0, BC)
    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk, 0.0)

    p_Aqk = Aqk + o_c[:, None] * (H*BT) + (i_i * BC + o_i)[None, :]
    p_Akk = Akk + o_c[:, None] * (H*BC) + o_i[None, :]
    tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), mask=m_c[:, None] & (o_i[None, :] < BC))
    tl.store(p_Akk, b_Akk.to(Akk.dtype.element_ty), mask=m_c[:, None] & (o_i[None, :] < BC))

    tl.debug_barrier()

    ################################################################################
    # forward substitution
    ################################################################################

    b_Ai = -b_Akk
    for i in range(2, min(BC, T - i_ti)):
        b_a = -tl.load(Akk + (i_ti + i) * H*BC + o_i)
        b_a = tl.where(o_i < i, b_a, 0.)
        b_a += tl.sum(b_a[:, None] * b_Ai, 0)
        b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
    b_Ai += m_I
    tl.store(p_Akk, b_Ai.to(Akk.dtype.element_ty), mask=m_c[:, None] & (o_i[None, :] < BC))


def chunk_precond_kda_fwd_intra_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    k_precond: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    solve_tril_precision: str | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
):
    """
    Forward pass for preconditioned KDA intra-chunk.

    Args:
        q: [B, T, H, K] - queries
        k: [B, T, H, K] - original keys (for Akk row side, WY w computation)
        k_precond: [B, T, H, K] - preconditioned keys (for column side, kg output)
        v: [B, T, H, V] - values
        gk: [B, T, H, K] - cumsum of gates
        beta: [B, T, H] - beta scaling
        scale: attention scale

    Returns:
        w: [B, T, H, K] - WY w vector (uses original k)
        u: [B, T, H, V] - WY u vector
        kg: [B, T, H, K] - gated k_precond for hidden state update
        Aqk: [B, T, H, BT] - q @ k_precond^T attention matrix
        Akk: [B, T, H, BT] - k @ k_precond^T (asymmetric) for WY
    """
    # triton-ascend compiles 'ieee'/'hf32' only; tf32/tf32x3 are NVIDIA-only.
    if solve_tril_precision in ('tf32', 'tf32x3'):
        warnings.warn(
            f"solve_tril_precision '{solve_tril_precision}' is NVIDIA-only; "
            "falling back to 'hf32' on Ascend NPU",
            stacklevel=2,
        )
        solve_tril_precision = 'hf32'
    if solve_tril_precision is None:
        solve_tril_precision = DEFAULT_SOLVE_TRIL_PRECISION
    scale = float(scale)

    B, T, H, K = k.shape
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    BC = 16
    NC = triton.cdiv(BT, BC)

    Aqk = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)
    # Akk must be zero-initialized - kernel only writes lower triangular
    Akk = torch.zeros(B, T, H, BT, device=k.device, dtype=k.dtype)
    # Separate fp32 buffer for diagonal 16x16 blocks (for precision in solve_tril)
    Akk_diag = torch.empty(B, T, H, BC, device=k.device, dtype=torch.float32)

    # Step 1: Compute diagonal blocks into Akk_diag (fp32)
    if safe_gate:
        grid = (NT, NC, B * H)
        BK = triton.next_power_of_2(K)
        chunk_precond_kda_fwd_kernel_intra_sub_chunk[grid](
            q=q,
            k=k,
            k_precond=k_precond,
            g=gk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk_diag,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            BK=BK,
            GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
            USE_GATHER=IS_GATHER_SUPPORTED,
            **ascend_compile_kwargs(),
        )
    else:
        Aqk, Akk_diag = chunk_precond_kda_fwd_intra_token_parallel(
            q=q,
            k=k,
            k_precond=k_precond,
            gk=gk,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk_diag,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            sub_chunk_size=BC,
        )

    # Step 2: Fused inter + solve_tril
    grid = (NT, B * H)
    chunk_precond_kda_fwd_kernel_inter_solve_fused[grid](
        q=q,
        k=k,
        k_precond=k_precond,
        g=gk,
        beta=beta,
        Aqk=Aqk,
        Akk_diag=Akk_diag,
        Akk=Akk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        SOLVE_TRIL_DOT_PRECISION=solve_tril_precision,
        USE_SAFE_GATE=safe_gate,
        **ascend_compile_kwargs(),
    )

    # Step 3: WY representation
    # w uses original k (for read/correction), kg uses k_precond (for write/h update)
    w, u, _, kg = recompute_w_u_fwd(
        k=k,           # Original k for w
        k_precond=k_precond,  # k_precond for kg
        v=v,
        beta=beta,
        A=Akk,
        gk=gk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return w, u, kg, Aqk, Akk


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_precond_kda_bwd_kernel_intra(
    q,              # [B, T, H, K] - queries
    k,              # [B, T, H, K] - original k (for Akk row side)
    k_precond,      # [B, T, H, K] - preconditioned k (for column side)
    g,              # [B, T, H, K] - gate cumsum
    beta,           # [B, T, H]
    dAqk,           # [B, T, H, BT] - gradient of Aqk
    dAkk,           # [B, T, H, BT] - gradient of Akk (asymmetric)
    dq,             # [B, T, H, K] - input: accumulated dq
    dq2,            # [B, T, H, K] - output: updated dq
    dk,             # [B, T, H, K] - input: accumulated dk (original k)
    dk2,            # [B, T, H, K] - output: updated dk
    dk_precond,     # [B, T, H, K] - input: accumulated dk_precond
    dk_precond2,    # [B, T, H, K] - output: updated dk_precond
    dg,             # [B, T, H, K] - input: accumulated dg
    dg2,            # [B, T, H, K] - output: updated dg
    db,             # [NK, B, T, H] - output: accumulated dbeta
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_GATE: tl.constexpr = False,
    GATE_SHIFT: tl.constexpr = 2. * RCP_LN2,
    USE_GATHER: tl.constexpr = False,
):
    """
    Asymmetric intra backward for preconditioned KDA.

    Key differences from symmetric KDA:
    - Row side of Akk uses original k
    - Column side uses k_precond
    - dAkk flows to both dk (row) and dk_precond (column)
    - dAqk flows to dq (row) and dk_precond (column)

    Forward:
        Aqk[t, s] = q[t] @ k_precond[s]^T * exp(g[t] - g[s]) * beta[s]  (for t >= s)
        Akk[t, s] = k[t] @ k_precond[s]^T * exp(g[t] - g[s]) * beta[s]  (for t > s)
    """
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_k = i_kc // NC
    i_i = i_kc % NC

    all_BT = B * T

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_i = tl.arange(0, BC)
    m_k = o_k < K
    o_ti = i_ti + o_i
    m_ti = o_ti < T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    k_precond += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    beta += bos * H + i_h
    dAqk += (bos * H + i_h) * BT
    dAkk += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dq2 += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dk2 += (bos * H + i_h) * K
    dk_precond += (bos * H + i_h) * K
    dk_precond2 += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K
    dg2 += (bos * H + i_h) * K
    db += (i_k * all_BT + bos) * H + i_h  # Like KDA line 416

    p_g = g + o_ti[:, None] * (H*K) + o_k[None, :]
    b_g = tl.load(p_g, mask=m_ti[:, None] & m_k[None, :], other=0.0).to(tl.float32)
    b_b = tl.load(beta + o_ti*H, mask=m_ti, other=0.0).to(tl.float32)

    p_gn_start = g + i_ti * H*K + o_k
    b_gn_start = tl.load(p_gn_start, mask=m_k, other=0).to(tl.float32)

    b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

    for i_j in range(0, i_i):
        o_cj = i_t * BT + i_j * BC + o_i
        m_cj = o_cj < T
        p_kp = k_precond + o_cj[:, None] * (H*K) + o_k[None, :]
        p_gk = g + o_cj[:, None] * (H*K) + o_k[None, :]
        p_dAqk = dAqk + o_ti[:, None] * (H*BT) + (i_j * BC + o_i)[None, :]
        p_dAkk = dAkk + o_ti[:, None] * (H*BT) + (i_j * BC + o_i)[None, :]
        # [BC, BK]
        b_kp = tl.load(p_kp, mask=m_cj[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_gk = tl.load(p_gk, mask=m_cj[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_kpg = b_kp * exp2(b_gn_start[None, :] - b_gk)
        # [BC, BC]
        b_dAqk = tl.load(p_dAqk, mask=m_ti[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        b_dAkk = tl.load(p_dAkk, mask=m_ti[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        # [BC, BK]
        b_dq2 = tl.dot(b_dAqk, b_kpg, b_dq2)
        b_dk2 = tl.dot(b_dAkk, b_kpg, b_dk2)

    b_gqn = exp2(b_g - b_gn_start[None, :])
    b_dq2 *= b_gqn
    b_dk2 *= b_gqn

    o_dA = (i_ti + o_i) * H*BT + i_i * BC
    p_kpj = k_precond + i_ti * H*K + o_k
    p_gkj = g + i_ti * H*K + o_k
    m_dA = (i_ti + o_i) < T

    p_q = q + o_ti[:, None] * (H*K) + o_k[None, :]
    p_k = k + o_ti[:, None] * (H*K) + o_k[None, :]
    b_q = tl.load(p_q, mask=m_ti[:, None] & m_k[None, :], other=0.0).to(tl.float32)
    b_k = tl.load(p_k, mask=m_ti[:, None] & m_k[None, :], other=0.0).to(tl.float32)

    p_kp_diag = k_precond + o_ti[:, None] * (H*K) + o_k[None, :]
    b_kp_diag = tl.load(p_kp_diag, mask=m_ti[:, None] & m_k[None, :], other=0.0).to(tl.float32)

    if SAFE_GATE:
        # Vectorized upper diagonal (dq2/dk2): column side uses k_precond
        if USE_GATHER:
            b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
        else:
            b_gn = tl.load(g + i_ti * H*K + o_k, mask=m_k, other=0)[None, :]
        b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT

        p_dAqk = dAqk + o_ti[:, None] * (H*BT) + (i_i * BC + o_i)[None, :]
        p_dAkk = dAkk + o_ti[:, None] * (H*BT) + (i_i * BC + o_i)[None, :]
        b_dAqk_diag_qk = tl.load(p_dAqk, mask=m_ti[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
        b_dAkk_diag_qk = tl.load(p_dAkk, mask=m_ti[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)

        m_i_diag_qk = (o_i[:, None] > o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_qk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_qk = tl.where(m_i_diag_qk, b_dAqk_diag_qk, 0.)
        b_dAkk_diag_qk = tl.where(m_i_diag_qk, b_dAkk_diag_qk, 0.)
        b_g_diag_qk = tl.where(m_j_diag_qk, b_g - b_gn, 0.)
        exp_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(b_g_diag_qk), 0.)
        exp_neg_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(-b_g_diag_qk), 0.)

        # Asymmetric: column side uses k_precond
        b_kp_exp_diag_qk = b_kp_diag * exp_neg_b_g_diag_qk
        b_dq2 += tl.dot(b_dAqk_diag_qk, b_kp_exp_diag_qk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_b_g_diag_qk
        b_dk2 += tl.dot(b_dAkk_diag_qk, b_kp_exp_diag_qk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_b_g_diag_qk
    else:
        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            b_dAqk_val = tl.load(dAqk + o_dA + j, mask=m_dA, other=0).to(tl.float32)
            b_dAkk_val = tl.load(dAkk + o_dA + j, mask=m_dA, other=0).to(tl.float32)

            b_kpj = tl.load(p_kpj, mask=m_k, other=0).to(tl.float32)
            b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)

            # same as o_i > j, which makes this backend's compiler emit a slower loop
            m_ij = o_i[:, None] >= j + 1
            b_kpgj = b_kpj[None, :] * exp2(b_g - b_gkj[None, :])
            b_dq2 += tl.where(m_ij, b_dAqk_val[:, None] * b_kpgj, 0.)
            b_dk2 += tl.where(m_ij, b_dAkk_val[:, None] * b_kpgj, 0.)

            p_kpj += H*K
            p_gkj += H*K

    b_db = tl.sum(b_dk2 * b_k, 1)
    p_db = db + o_ti*H
    tl.store(p_db, b_db.to(db.dtype.element_ty), mask=m_ti)
    b_dk2 *= b_b[:, None]

    m_tik = m_ti[:, None] & m_k[None, :]
    p_dq = dq + o_ti[:, None] * (H*K) + o_k[None, :]
    p_dq2 = dq2 + o_ti[:, None] * (H*K) + o_k[None, :]

    # i == j terms of dAqk cancel in dg2 only up to fp32 rounding, which dominates under strong decay: keep them out of dg2
    b_dAqk_ii = tl.load(dAqk + o_dA + o_i, mask=m_dA, other=0.0).to(tl.float32)
    b_dg2 = b_q * b_dq2
    b_dq2 += b_dAqk_ii[:, None] * b_kp_diag
    b_dq2 = b_dq2 + tl.load(p_dq, mask=m_tik, other=0.0)
    tl.store(p_dq2, b_dq2.to(dq2.dtype.element_ty), mask=m_tik)

    tl.debug_barrier()
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)  # Final dk_precond (with beta from rows)

    # keep int64: `i_t` is int64 for pointer arithmetic, and the loop
    # counter below must match the type of its int64 initial value `i_i + 1`
    NC_actual = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC_actual - 1:
        p_gn_t = g + (min(i_ti + BC, T) - 1) * H*K + o_k
        b_gn_t = tl.load(p_gn_t, mask=m_k, other=0).to(tl.float32)

        for i_j in range(i_i + 1, NC_actual):
            o_rj = i_t*BT + i_j*BC + o_i
            m_rj = o_rj < T
            p_q_t = q + o_rj[:, None] * (H*K) + o_k[None, :]
            p_k_t = k + o_rj[:, None] * (H*K) + o_k[None, :]
            p_gk_t = g + o_rj[:, None] * (H*K) + o_k[None, :]
            p_b_row = beta + o_rj*H  # beta at ROW positions
            p_dAqk_t = dAqk + (i_i*BC + o_i)[:, None] + o_rj[None, :] * (H*BT)
            p_dAkk_t = dAkk + (i_i*BC + o_i)[:, None] + o_rj[None, :] * (H*BT)
            m_dA_t = (o_i[:, None] < BC) & m_rj[None, :]

            # [BC]
            b_b_row = tl.load(p_b_row, mask=m_rj, other=0.0).to(tl.float32)  # beta from ROW positions
            # [BC, BK]
            b_q_t = tl.load(p_q_t, mask=m_rj[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_k_t = tl.load(p_k_t, mask=m_rj[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_gk_t = tl.load(p_gk_t, mask=m_rj[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            # [BC, BC]
            b_dAqk_t = tl.load(p_dAqk_t, mask=m_dA_t, other=0.0).to(tl.float32)
            b_dAkk_t = tl.load(p_dAkk_t, mask=m_dA_t, other=0.0).to(tl.float32)

            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            # [BC, BK]
            b_gkn_t = tl.where(m_j[:, None], exp2(b_gk_t - b_gn_t[None, :]), 0)
            b_qg_t = b_q_t * b_gkn_t
            b_kg_t = b_k_t * b_gkn_t * b_b_row[:, None]  # beta from ROW positions
            # [BC, BK]
            b_dkt = tl.dot(b_dAqk_t, b_qg_t, b_dkt)
            b_dkt = tl.dot(b_dAkk_t, b_kg_t, b_dkt)

        b_dkt *= exp2(b_gn_t[None, :] - b_g)

    if SAFE_GATE:
        # Vectorized lower diagonal (dkt): row side uses q and k*beta
        if USE_GATHER:
            b_gn_t2 = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
        else:
            b_gn_t2 = tl.load(g + i_ti * H*K + o_k, mask=m_k, other=0).to(tl.float32)[None, :]
        b_gn_t2 = b_gn_t2 - 0.5 * (BC - 1) * GATE_SHIFT
        p_q_diag = q + o_ti[:, None] * (H*K) + o_k[None, :]
        b_q_diag = tl.load(p_q_diag, mask=m_ti[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_b_diag = tl.load(beta + o_ti*H, mask=m_ti, other=0.0).to(tl.float32)

        p_dAqk_diag_kk = dAqk + (i_i * BC + o_i)[:, None] + o_ti[None, :] * (H*BT)
        p_dAkk_diag_kk = dAkk + (i_i * BC + o_i)[:, None] + o_ti[None, :] * (H*BT)
        m_dA_kk = (o_i[:, None] < BC) & m_ti[None, :]
        b_dAqk_diag_kk = tl.load(p_dAqk_diag_kk, mask=m_dA_kk, other=0.0).to(tl.float32)
        b_dAkk_diag_kk = tl.load(p_dAkk_diag_kk, mask=m_dA_kk, other=0.0).to(tl.float32)

        m_i_diag_kk = (o_i[:, None] < o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_kk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_kk = tl.where(m_i_diag_kk, b_dAqk_diag_kk, 0.)
        b_dAkk_diag_kk = tl.where(m_i_diag_kk, b_dAkk_diag_kk, 0.)
        # ensure numerical stability
        b_g_diag_kk = tl.where(m_j_diag_kk, b_g - b_gn_t2, 0.)
        exp_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(b_g_diag_kk), 0.)
        exp_neg_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(-b_g_diag_kk), 0.)

        # Row-side values: q (for Aqk) and k*beta (for Akk)
        b_q_exp = b_q_diag * exp_b_g_diag_kk
        b_kb_exp = b_k * b_b_diag[:, None] * exp_b_g_diag_kk

        b_dkt += tl.dot(b_dAqk_diag_kk, b_q_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_b_g_diag_kk
        b_dkt += tl.dot(b_dAkk_diag_kk, b_kb_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_b_g_diag_kk
    else:
        o_dA_t = i_ti * H*BT + i_i * BC + o_i
        p_qj = q + i_ti * H*K + o_k
        p_kj = k + i_ti * H*K + o_k
        p_gkj_t = g + i_ti * H*K + o_k
        p_bj = beta + i_ti * H

        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            # [BC]
            b_dAqk_t = tl.load(dAqk + o_dA_t + j * H*BT).to(tl.float32)
            b_dAkk_t = tl.load(dAkk + o_dA_t + j * H*BT).to(tl.float32)
            # [BK]
            b_qj = tl.load(p_qj, mask=m_k, other=0).to(tl.float32)
            b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
            b_gkj_t = tl.load(p_gkj_t, mask=m_k, other=0).to(tl.float32)
            b_bj = tl.load(p_bj).to(tl.float32)  # beta at row position j
            # [BC, BK]
            m_ij = o_i[:, None] < j
            b_gkq_t = exp2(b_gkj_t[None, :] - b_g)
            # k with beta from ROW position, q without beta (Aqk has no beta)
            b_dkt += tl.where(m_ij, (b_dAkk_t[:, None] * b_kj[None, :] * b_bj +
                              b_dAqk_t[:, None] * b_qj[None, :]) * b_gkq_t, 0.)

            p_qj += H*K
            p_kj += H*K
            p_gkj_t += H*K
            p_bj += H

    p_kp_local = k_precond + o_ti[:, None] * (H*K) + o_k[None, :]
    b_kp_local = tl.load(p_kp_local, mask=m_tik, other=0.0).to(tl.float32)

    p_dk = dk + o_ti[:, None] * (H*K) + o_k[None, :]
    p_dk2 = dk2 + o_ti[:, None] * (H*K) + o_k[None, :]
    p_dk_precond = dk_precond + o_ti[:, None] * (H*K) + o_k[None, :]
    p_dk_precond2 = dk_precond2 + o_ti[:, None] * (H*K) + o_k[None, :]
    p_dg = dg + o_ti[:, None] * (H*K) + o_k[None, :]
    p_dg2 = dg2 + o_ti[:, None] * (H*K) + o_k[None, :]

    b_dg2 += b_dk2 * b_k - b_dkt * b_kp_local + tl.load(p_dg, mask=m_tik, other=0.0)
    b_dkt += b_dAqk_ii[:, None] * b_q
    b_dk2 += tl.load(p_dk, mask=m_tik, other=0.0)
    b_dk_precond2 = b_dkt + tl.load(p_dk_precond, mask=m_tik, other=0.0)

    tl.store(p_dk2, b_dk2.to(dk2.dtype.element_ty), mask=m_tik)
    tl.store(p_dk_precond2, b_dk_precond2.to(dk_precond2.dtype.element_ty), mask=m_tik)
    tl.store(p_dg2, b_dg2.to(dg2.dtype.element_ty), mask=m_tik)


def chunk_precond_kda_bwd_intra_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    k_precond: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dk_precond: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
):
    """
    Asymmetric intra backward for preconditioned KDA.
    """
    B, T, H, K = k.shape
    BT = chunk_size
    BC = min(16, BT)
    BK = min(32, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    dq2 = torch.empty_like(q)
    dk2 = torch.empty_like(k)
    dk_precond2 = torch.empty_like(k_precond)
    db2 = beta.new_empty(NK, *beta.shape, dtype=torch.float)
    dg2 = torch.empty_like(dg, dtype=torch.float)

    grid = (NK * NC * NT, B * H)
    chunk_precond_kda_bwd_kernel_intra[grid](
        q=q,
        k=k,
        k_precond=k_precond,
        g=g,
        beta=beta,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dq2=dq2,
        dk=dk,
        dk2=dk2,
        dk_precond=dk_precond,
        dk_precond2=dk_precond2,
        dg=dg,
        dg2=dg2,
        db=db2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        SAFE_GATE=safe_gate,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
        USE_GATHER=IS_GATHER_SUPPORTED,
        **ascend_compile_kwargs(),
    )

    dq = dq2
    dk = dk2
    dk_precond = dk_precond2
    db = db2.sum(0).add_(db)
    return dq, dk, dk_precond, db, dg2
