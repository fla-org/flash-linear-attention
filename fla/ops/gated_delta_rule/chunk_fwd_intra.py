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
from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
from fla.ops.utils import prepare_chunk_indices, solve_tril
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp, exp2, unflatten_program_id
from fla.ops.utils.softplus import softplus
from fla.ops.utils.solve_tril import (
    FLA_TRIL_PRECISION,
    forward_substitution_16x16,
    recursive_doubling_16x16,
)
from fla.utils import (
    IS_INTEL,
    IS_NPU,
    IS_NVIDIA_HOPPER,
    IS_TF32_SUPPORTED,
    TRITON_ABOVE_3_6_0,
    autotune_cache_kwargs,
    check_shared_mem,
)

_RCP_LN2 = tl.constexpr(RCP_LN2)

if os.environ.get('FLA_TRIL_PRECISION') is not None:
    if (
        (FLA_TRIL_PRECISION in ('tf32', 'tf32x3') and not IS_TF32_SUPPORTED)
        or (FLA_TRIL_PRECISION == 'bf16x3' and not (TRITON_ABOVE_3_6_0 and not IS_NPU))
    ):
        SOLVE_TRIL_DOT_PRECISION = tl.constexpr('ieee')
    else:
        SOLVE_TRIL_DOT_PRECISION = tl.constexpr(FLA_TRIL_PRECISION)
    SOLVE_TRIL_DIAG_PRECISION = SOLVE_TRIL_DOT_PRECISION
elif TRITON_ABOVE_3_6_0 and IS_TF32_SUPPORTED and not IS_NPU:
    SOLVE_TRIL_DIAG_PRECISION = tl.constexpr('tf32x3')
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('bf16x3')
else:
    SOLVE_TRIL_DIAG_PRECISION = tl.constexpr('ieee')
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('tf32' if IS_TF32_SUPPORTED and not IS_NPU else 'ieee')
USE_RECURSIVE_DOUBLING = tl.constexpr(SOLVE_TRIL_DIAG_PRECISION.value != 'ieee')

BK_BV_LIST = [(64, 64), (128, 64), (64, 128)] if check_shared_mem('ampere') else [(32, 32), (64, 64)]


def prune_inter_solve_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    min_bk = min(c.kwargs['BK'] for c in configs)
    min_bv = min(c.kwargs['BV'] for c in configs)
    max_bk = max(min_bk, triton.next_power_of_2(args['K']))
    max_bv = max(min_bv, triton.next_power_of_2(args['V']))
    return [
        c for c in configs
        if c.kwargs['BK'] <= max_bk and c.kwargs['BV'] <= max_bv
    ]


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=1, num_stages=num_stages)
        for BK in [32, 64]
        for num_stages in [2, 3]
    ],
    key=['H', 'HV', 'K', 'BT', 'USE_G'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk(
    k,
    g,
    beta,
    A,
    Ai,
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
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Compute each ``2*BC x 2*BC`` diagonal sub-chunk of ``(I + A)^{-1}``.

    For ``BT == 2*BC`` this completes the solve in one launch; for ``BT == 4*BC`` it also writes
    FP32 diagonal inverses to ``Ai`` and zeros the upper-right quadrant of ``A`` for
    ``chunk_gated_delta_rule_fwd_kernel_inter_solve``.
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

    k += (bos * H + i_h) * K
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    if USE_G:
        g += bos * HV + i_hv
    if BT > 2 * BC:
        Ai += (bos * HV + i_hv) * (2 * BC)

    o_i = tl.arange(0, BC)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T

    m_d = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_ck0 = m_tc0[:, None] & m_k[None, :]
        p_k0 = k + o_c0[:, None] * (H * K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_ck0, other=0.0)
        b_kt0 = tl.trans(b_k0)
        b_A00 = tl.dot(b_k0, b_kt0, b_A00)

        if i_tc1 < T:
            m_ck1 = m_tc1[:, None] & m_k[None, :]
            p_k1 = k + o_c1[:, None] * (H * K) + o_k[None, :]
            b_k1 = tl.load(p_k1, mask=m_ck1, other=0.0)
            b_A11 = tl.dot(b_k1, tl.trans(b_k1), b_A11)
            b_A10 = tl.dot(b_k1, b_kt0, b_A10)

    b_b0 = tl.load(beta + o_c0 * HV, mask=m_tc0, other=0.0).to(tl.float32)
    if USE_G:
        b_g0 = tl.load(g + o_c0 * HV, mask=m_tc0, other=0.0).to(tl.float32)
        b_A00 *= tl.where(m_d & m_tc0[:, None] & m_tc0[None, :], exp2(b_g0[:, None] - b_g0[None, :]), 0.0)
    else:
        b_A00 = tl.where(m_d & m_tc0[:, None] & m_tc0[None, :], b_A00, 0.0)
    b_Ai00 = -b_A00 * b_b0[:, None]
    if USE_RECURSIVE_DOUBLING:
        b_Ai00 = recursive_doubling_16x16(b_Ai00, SOLVE_TRIL_DIAG_PRECISION)
    else:
        b_Ai00 = forward_substitution_16x16(None, b_Ai00, i_tc0, T, HV, BC) + m_I

    p_A00 = A + o_c0[:, None] * (HV * BT) + (i_i * 2 * BC + o_i)[None, :]
    p_A01 = A + o_c0[:, None] * (HV * BT) + (i_i * 2 * BC + BC + o_i)[None, :]
    tl.store(p_A00, b_Ai00.to(A.dtype.element_ty), mask=m_tc0[:, None])
    tl.store(p_A01, tl.zeros([BC, BC], dtype=A.dtype.element_ty), mask=m_tc0[:, None])
    if BT > 2 * BC:
        p_Ai00 = Ai + o_c0[:, None] * (HV * 2 * BC) + o_i[None, :]
        p_Ai01 = Ai + o_c0[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :]
        tl.store(p_Ai00, b_Ai00, mask=m_tc0[:, None])
        tl.store(p_Ai01, tl.zeros([BC, BC], dtype=tl.float32), mask=m_tc0[:, None])

    if i_tc1 < T:
        b_b1 = tl.load(beta + o_c1 * HV, mask=m_tc1, other=0.0).to(tl.float32)
        if USE_G:
            b_g1 = tl.load(g + o_c1 * HV, mask=m_tc1, other=0.0).to(tl.float32)
            b_A10 *= tl.where(m_tc1[:, None] & m_tc0[None, :], exp2(b_g1[:, None] - b_g0[None, :]), 0.0)
            b_A11 *= tl.where(m_d & m_tc1[:, None] & m_tc1[None, :], exp2(b_g1[:, None] - b_g1[None, :]), 0.0)
        else:
            b_A10 = tl.where(m_tc1[:, None] & m_tc0[None, :], b_A10, 0.0)
            b_A11 = tl.where(m_d & m_tc1[:, None] & m_tc1[None, :], b_A11, 0.0)
        b_A10 = b_A10 * b_b1[:, None]
        # absorb b_Ai00 before inverting b_Ai11 so the two 16x16 inverses do not overlap in registers
        b_A10 = tl.dot(b_A10, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION)

        b_Ai11 = -b_A11 * b_b1[:, None]
        if USE_RECURSIVE_DOUBLING:
            b_Ai11 = recursive_doubling_16x16(b_Ai11, SOLVE_TRIL_DIAG_PRECISION)
        else:
            b_Ai11 = forward_substitution_16x16(None, b_Ai11, i_tc1, T, HV, BC) + m_I
        b_Ai10 = -tl.dot(b_Ai11, b_A10, input_precision=SOLVE_TRIL_DOT_PRECISION)

        p_A10 = A + o_c1[:, None] * (HV * BT) + (i_i * 2 * BC + o_i)[None, :]
        p_A11 = A + o_c1[:, None] * (HV * BT) + (i_i * 2 * BC + BC + o_i)[None, :]
        tl.store(p_A10, b_Ai10.to(A.dtype.element_ty), mask=m_tc1[:, None])
        tl.store(p_A11, b_Ai11.to(A.dtype.element_ty), mask=m_tc1[:, None])
        if BT > 2 * BC:
            p_Ai10 = Ai + o_c1[:, None] * (HV * 2 * BC) + o_i[None, :]
            p_Ai11 = Ai + o_c1[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :]
            tl.store(p_Ai10, b_Ai10, mask=m_tc1[:, None])
            tl.store(p_Ai11, b_Ai11, mask=m_tc1[:, None])

    if BT > 2 * BC and i_i == 0:
        o_j = tl.arange(0, 2 * BC)
        o_c = i_tc0 + o_j
        p_A = A + o_c[:, None] * (HV * BT) + (2 * BC + o_j)[None, :]
        tl.store(p_A, tl.zeros([2 * BC, 2 * BC], dtype=A.dtype.element_ty), mask=(o_c < T)[:, None])


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK, BV in BK_BV_LIST
        for num_warps in [2, 4]
        for num_stages in [1, 2, 3]
        if not (num_stages == 1 and not (BK == 64 and BV == 64 and num_warps == 2))
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G'],
    prune_configs_by={'early_config_prune': prune_inter_solve_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gated_delta_rule_fwd_kernel_inter_solve(
    k,
    v,
    g,
    beta,
    A,
    Ai,
    w,
    u,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Merge the bottom-left ``(BT/2) x (BT/2)`` block of ``(I + A)^{-1}`` and compute ``w`` and ``u``.

    Using the block structure ``A = [[Ai01, 0], [Ai20, Ai23]]`` directly in registers avoids
    re-reading ``A`` from HBM and skips multiplying the zero upper-right quadrant.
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
    if i_tc0 >= T:
        return
    i_tc2 = i_tc0 + BC

    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    Ai += (bos * HV + i_hv) * BC
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    if USE_G:
        g += bos * HV + i_hv

    o_i = tl.arange(0, BC)
    o_c01 = i_tc0 + o_i
    o_c23 = i_tc2 + o_i
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T

    b_b01 = tl.load(beta + o_c01 * HV, mask=m_tc01, other=0.0)
    p_Ai01 = Ai + o_c01[:, None] * (HV * BC) + o_i[None, :]
    b_Ai01 = tl.load(p_Ai01, mask=m_tc01[:, None], other=0.0)
    if USE_G:
        b_g01 = tl.load(g + o_c01 * HV, mask=m_tc01, other=0.0)

    if i_tc2 >= T:
        b_A01 = b_Ai01.to(k.dtype.element_ty)
        if USE_G:
            b_g01_exp = exp2(b_g01)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_ck01 = m_tc01[:, None] & (o_k[None, :] < K)
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_kb01 = b_k01 * b_b01[:, None]
            if USE_G:
                b_kb01 *= b_g01_exp[:, None]
            b_w01 = tl.dot(b_A01, b_kb01.to(b_k01.dtype))
            tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_cv01 = m_tc01[:, None] & (o_v[None, :] < V)
            p_v01 = v + o_c01[:, None] * (HV * V) + o_v[None, :]
            p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
            b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
            b_u01 = tl.dot(b_A01, (b_v01 * b_b01[:, None]).to(b_v01.dtype), allow_tf32=False)
            tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
        return

    b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0)
    if USE_G:
        b_g23 = tl.load(g + o_c23 * HV, mask=m_tc23, other=0.0)

    if K <= BK:
        o_k = tl.arange(0, BK)
        m_k = o_k < K
        m_ck01 = m_tc01[:, None] & m_k[None, :]
        m_ck23 = m_tc23[:, None] & m_k[None, :]
        p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
        p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
        b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
        b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
        b_A20 = tl.dot(b_k23, tl.trans(b_k01))
    else:
        b_A20 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
            b_A20 = tl.dot(b_k23, tl.trans(b_k01), b_A20)

    if USE_G:
        b_A20 *= tl.where(
            m_tc23[:, None] & m_tc01[None, :],
            exp2(b_g23.to(tl.float32)[:, None] - b_g01.to(tl.float32)[None, :]),
            0.0,
        )
    else:
        b_A20 = tl.where(m_tc23[:, None] & m_tc01[None, :], b_A20, 0.0)
    b_A20 = b_A20 * b_b23.to(tl.float32)[:, None]

    p_Ai23 = Ai + o_c23[:, None] * (HV * BC) + o_i[None, :]
    b_Ai23 = tl.load(p_Ai23, mask=m_tc23[:, None], other=0.0)
    b_A20 = tl.dot(b_Ai23, b_A20, input_precision=SOLVE_TRIL_DOT_PRECISION)
    b_Ai20 = -tl.dot(b_A20, b_Ai01, input_precision=SOLVE_TRIL_DOT_PRECISION)
    p_A20 = A + o_c23[:, None] * (HV * BT) + o_i[None, :]
    tl.store(p_A20, b_Ai20.to(p_A20.dtype.element_ty), mask=m_tc23[:, None])

    b_A01 = b_Ai01.to(k.dtype.element_ty)
    b_A23 = b_Ai23.to(k.dtype.element_ty)
    b_A20 = b_Ai20.to(k.dtype.element_ty)
    if USE_G:
        b_g01_exp = exp2(b_g01)
        b_g23_exp = exp2(b_g23)

    if K <= BK:
        p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
        p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
        b_kb01 = b_k01 * b_b01[:, None]
        b_kb23 = b_k23 * b_b23[:, None]
        if USE_G:
            b_kb01 *= b_g01_exp[:, None]
            b_kb23 *= b_g23_exp[:, None]
        b_kb01 = b_kb01.to(b_k01.dtype)
        b_kb23 = b_kb23.to(b_k23.dtype)
        b_w01 = tl.dot(b_A01, b_kb01)
        b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
        tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
        tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)
    else:
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
            b_kb01 = b_k01 * b_b01[:, None]
            b_kb23 = b_k23 * b_b23[:, None]
            if USE_G:
                b_kb01 *= b_g01_exp[:, None]
                b_kb23 *= b_g23_exp[:, None]
            b_kb01 = b_kb01.to(b_k01.dtype)
            b_kb23 = b_kb23.to(b_k23.dtype)
            b_w01 = tl.dot(b_A01, b_kb01)
            b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
            tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
            tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_cv01 = m_tc01[:, None] & m_v[None, :]
        m_cv23 = m_tc23[:, None] & m_v[None, :]
        p_v01 = v + o_c01[:, None] * (HV * V) + o_v[None, :]
        p_v23 = v + o_c23[:, None] * (HV * V) + o_v[None, :]
        p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
        p_u23 = u + o_c23[:, None] * (HV * V) + o_v[None, :]
        b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
        b_v23 = tl.load(p_v23, mask=m_cv23, other=0.0)
        b_vb01 = (b_v01 * b_b01[:, None]).to(b_v01.dtype)
        b_vb23 = (b_v23 * b_b23[:, None]).to(b_v23.dtype)
        b_u01 = tl.dot(b_A01, b_vb01, allow_tf32=False)
        b_u23 = tl.dot(b_A23, b_vb23, tl.dot(b_A20, b_vb01, allow_tf32=False), allow_tf32=False)
        tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
        tl.store(p_u23, b_u23.to(p_u23.dtype.element_ty), mask=m_cv23)


@dispatch
def chunk_gated_delta_rule_fwd_intra(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    GDN intra-chunk forward: fused or unfused kkt + solve_tril + chunk_gated_delta_rule_fwd_wy.

    For ``chunk_size == 64`` (non-Intel GPUs), runs a two-stage hierarchical solve with
    ``chunk_gated_delta_rule_fwd_wy`` fused into the inter-block merge. For ``chunk_size == 32``, runs the
    fused 32x32 solve followed by ``chunk_gated_delta_rule_fwd_wy``. For ``chunk_size == 16`` (and Intel GPUs),
    falls back to ``chunk_scaled_dot_kkt_fwd``, ``solve_tril``, and ``chunk_gated_delta_rule_fwd_wy``.

    Args:
        k (torch.Tensor):
            The key tensor of shape `[B, T, H, K]`.
        v (torch.Tensor):
            The value tensor of shape `[B, T, HV, V]`.
        g (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, HV]`. Default: `None`.
        beta (torch.Tensor):
            The beta tensor of shape `[B, T, HV]`.
        cu_seqlens (torch.LongTensor):
            The cumulative sequence lengths. Default: `None`.
        chunk_size (int):
            The chunk size. Default: 64.
        chunk_indices (torch.LongTensor):
            Precomputed chunk indices. Default: `None`.
        use_graph (bool, Optional):
            Whether `chunk_indices` is a fixed-shape table whose sentinel rows the kernels skip. Default: `False`.

    Returns:
        w (torch.Tensor): shape `[B, T, HV, K]`
        u (torch.Tensor): shape `[B, T, HV, V]`
        A (torch.Tensor): shape `[B, T, HV, BT]`, the solved (I+A)^{-1} matrix
    """
    if chunk_size not in (16, 32, 64):
        raise ValueError(f'`chunk_size` must be 16, 32, or 64, got {chunk_size}.')

    B, T, H, K, HV, V = *k.shape, v.shape[2], v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    if BT in (32, 64) and not IS_INTEL:
        BC = 16
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        NC = BT // (2 * BC)
        A = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
        Ai = torch.empty(B, T, HV, 2 * BC, device=k.device, dtype=torch.float32) if BT > 2 * BC else None
        chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk[(B * HV * NC * NT,)](
            k=k,
            g=g,
            beta=beta,
            A=A,
            Ai=Ai,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            B=B,
            T=T,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            BC=BC,
            USE_GRAPH=use_graph,
        )
        if BT > 2 * BC:
            w = k.new_empty(B, T, HV, K)
            u = torch.empty_like(v)
            chunk_gated_delta_rule_fwd_kernel_inter_solve[(B * HV * NT,)](
                k=k,
                v=v,
                g=g,
                beta=beta,
                A=A,
                Ai=Ai,
                w=w,
                u=u,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                B=B,
                T=T,
                H=H,
                HV=HV,
                K=K,
                V=V,
                BT=BT,
                USE_GRAPH=use_graph,
            )
            return w, u, A
    else:
        A = chunk_scaled_dot_kkt_fwd(
            k=k,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=BT,
            output_dtype=torch.float32,
            use_graph=use_graph,
        )
        A = solve_tril(
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=k.dtype,
            use_graph=use_graph,
        )

    w, u = chunk_gated_delta_rule_fwd_wy(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )
    return w, u, A


INTRA_WY_BKV_LIST = [64, 128] if check_shared_mem('ampere') else [64]


def _prune_fwd_intra_wy_configs(configs, named_args, **kwargs):
    args = {**(named_args or {}), **kwargs}
    max_bk = max(64, triton.next_power_of_2(args['K']))
    max_bv = max(64, triton.next_power_of_2(args['V']))
    return [
        c for c in configs
        if c.kwargs['BK'] <= max_bk and c.kwargs['BV'] <= max_bv
    ]


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK, 'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in INTRA_WY_BKV_LIST
        for BV in INTRA_WY_BKV_LIST
        for num_warps in ([4, 8] if IS_NVIDIA_HOPPER else [2, 4, 8])
        for num_stages in [2, 3]
        if num_warps >= 4 or (BK == 64 and BV == 64)
        if not (num_warps == 8 and (BK < 128 or BV < 128))
        if not (BK == 128 and BV == 128 and num_stages > 2)
    ],
    key=['K', 'V', 'BT'],
    prune_configs_by={'early_config_prune': _prune_fwd_intra_wy_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gated_delta_rule_fwd_kernel_intra_wy(
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    A,
    w,
    u,
    g_out,
    beta_out,
    beta_scale,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GATE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Fuse beta sigmoid, gate cumsum, hierarchical 64x64 ``(I + A)^{-1}`` solve, and WY ``w, u`` into one CTA."""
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
        T = T.to(tl.int64)
        bos, eos = i_b * T, i_b * T + T

    BC: tl.constexpr = 16
    i_tc0 = i_t * BT
    if i_tc0 >= T:
        return
    i_tc1 = i_tc0 + BC
    i_tc2 = i_tc0 + 2 * BC
    i_tc3 = i_tc0 + 3 * BC

    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    if USE_G:
        g += bos * HV + i_hv
        g_out += bos * HV + i_hv
    if USE_BETA_SIGMOID:
        beta_out += bos * HV + i_hv

    o_j = tl.arange(0, 2 * BC)
    o_c01 = i_tc0 + o_j
    o_c23 = i_tc2 + o_j
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T

    m_lo = o_j < BC
    m_hi = o_j >= BC
    m_diag = (m_lo[:, None] == m_lo[None, :]) & (o_j[:, None] >= o_j[None, :])
    m_sub = m_hi[:, None] & m_lo[None, :]
    m_blk = tl.arange(0, 2)[:, None, None, None] == tl.arange(0, 2)[None, None, :, None]
    o_i = tl.arange(0, BC)
    m_Akk = o_i[None, :, None] > o_i[None, None, :]

    b_b01 = tl.load(beta + o_c01 * HV, mask=m_tc01, other=0.0).to(tl.float32)
    if USE_BETA_SIGMOID:
        b_b01 = beta_scale * tl.sigmoid(b_b01)
        tl.store(beta_out + o_c01 * HV, b_b01.to(beta_out.dtype.element_ty), mask=m_tc01)

    if USE_G:
        b_g01 = tl.load(g + o_c01 * HV, mask=m_tc01, other=0.0).to(tl.float32)
        if USE_GATE:
            b_A_gate = exp(tl.load(A_log + i_hv).to(tl.float32)) if USE_A else 1.0
            if USE_BIAS:
                b_bias = tl.load(dt_bias + i_hv).to(tl.float32)
                b_g01 = b_g01 + b_bias
            b_g01 = -b_A_gate * softplus(b_g01)
        b_g01 = tl.cumsum(tl.where(m_tc01, b_g01, 0.0), axis=0) * _RCP_LN2
        tl.store(g_out + o_c01 * HV, b_g01.to(g_out.dtype.element_ty), mask=m_tc01)

    if K <= BK:
        o_k = tl.arange(0, BK)
        m_k = o_k < K
        m_ck01 = m_tc01[:, None] & m_k[None, :]
        b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
        b_Akk01 = tl.dot(b_k01, tl.trans(b_k01))
    else:
        b_Akk01 = tl.zeros([2 * BC, 2 * BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_ck01 = m_tc01[:, None] & (o_k[None, :] < K)
            b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
            b_Akk01 = tl.dot(b_k01, tl.trans(b_k01), b_Akk01)

    m_d01 = (o_j[:, None] > o_j[None, :]) & (m_tc01[:, None] & m_tc01[None, :])
    if USE_G:
        b_Akk01 = tl.where(m_d01, b_Akk01 * exp2(tl.where(m_d01, b_g01[:, None] - b_g01[None, :], 0.0)), 0.0)
    else:
        b_Akk01 = tl.where(m_d01, b_Akk01, 0.0)
    b_Akk01 = b_Akk01 * b_b01[:, None]

    b_Akk01_diag = tl.sum(tl.where(m_blk, b_Akk01.reshape(2, BC, 2, BC), 0.0), axis=2)
    b_Ai01_diag = recursive_doubling_16x16(-tl.where(m_Akk, b_Akk01_diag, 0.0), SOLVE_TRIL_DIAG_PRECISION)
    b_Ai01 = tl.where(
        m_diag,
        tl.broadcast_to(b_Ai01_diag.reshape(2 * BC, 1, BC), (2 * BC, 2, BC)).reshape(2 * BC, 2 * BC),
        0.0,
    )
    if i_tc1 < T:
        b_Akk10 = -tl.where(m_sub, b_Akk01, 0.0)
        b_Ai01 = tl.dot(
            tl.dot(b_Ai01, b_Akk10, input_precision=SOLVE_TRIL_DOT_PRECISION),
            b_Ai01,
            b_Ai01,
            input_precision=SOLVE_TRIL_DOT_PRECISION,
        )

    b_zero = tl.zeros([2 * BC, 2 * BC], dtype=A.dtype.element_ty)
    tl.store(A + o_c01[:, None] * (HV * BT) + o_j[None, :], b_Ai01.to(A.dtype.element_ty), mask=m_tc01[:, None])
    tl.store(A + o_c01[:, None] * (HV * BT) + (2 * BC + o_j)[None, :], b_zero, mask=m_tc01[:, None])
    b_A01 = b_Ai01.to(k.dtype.element_ty)

    if i_tc2 >= T:
        if USE_G:
            b_g01_exp = tl.where(m_tc01, exp2(b_g01), 0.0)
        if K <= BK:
            b_kb01 = b_k01 * b_b01[:, None]
            if USE_G:
                b_kb01 *= b_g01_exp[:, None]
            b_w01 = tl.dot(b_A01, b_kb01.to(b_k01.dtype))
            tl.store(w + o_c01[:, None] * (HV * K) + o_k[None, :], b_w01.to(w.dtype.element_ty), mask=m_ck01)
        else:
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_ck01 = m_tc01[:, None] & (o_k[None, :] < K)
                b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
                b_kb01 = b_k01 * b_b01[:, None]
                if USE_G:
                    b_kb01 *= b_g01_exp[:, None]
                b_w01 = tl.dot(b_A01, b_kb01.to(b_k01.dtype))
                tl.store(w + o_c01[:, None] * (HV * K) + o_k[None, :], b_w01.to(w.dtype.element_ty), mask=m_ck01)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_cv01 = m_tc01[:, None] & (o_v[None, :] < V)
            b_v01 = tl.load(v + o_c01[:, None] * (HV * V) + o_v[None, :], mask=m_cv01, other=0.0)
            b_u01 = tl.dot(b_A01, (b_v01 * b_b01[:, None]).to(b_v01.dtype), allow_tf32=False)
            tl.store(u + o_c01[:, None] * (HV * V) + o_v[None, :], b_u01.to(u.dtype.element_ty), mask=m_cv01)
        return

    b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0).to(tl.float32)
    if USE_BETA_SIGMOID:
        b_b23 = beta_scale * tl.sigmoid(b_b23)
        tl.store(beta_out + o_c23 * HV, b_b23.to(beta_out.dtype.element_ty), mask=m_tc23)

    if USE_G:
        b_g01_last = tl.sum(tl.where(o_j == 2 * BC - 1, b_g01, 0.0), axis=0)
        b_g23 = tl.load(g + o_c23 * HV, mask=m_tc23, other=0.0).to(tl.float32)
        if USE_GATE:
            if USE_BIAS:
                b_g23 = b_g23 + b_bias
            b_g23 = -b_A_gate * softplus(b_g23)
        b_g23 = b_g01_last + tl.cumsum(tl.where(m_tc23, b_g23, 0.0), axis=0) * _RCP_LN2
        tl.store(g_out + o_c23 * HV, b_g23.to(g_out.dtype.element_ty), mask=m_tc23)

    if K <= BK:
        m_ck23 = m_tc23[:, None] & m_k[None, :]
        b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
        b_Akk23 = tl.dot(b_k23, tl.trans(b_k23))
        b_Akk20 = tl.dot(b_k23, tl.trans(b_k01))
    else:
        b_Akk23 = tl.zeros([2 * BC, 2 * BC], dtype=tl.float32)
        b_Akk20 = tl.zeros([2 * BC, 2 * BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
            b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
            b_Akk23 = tl.dot(b_k23, tl.trans(b_k23), b_Akk23)
            b_Akk20 = tl.dot(b_k23, tl.trans(b_k01), b_Akk20)

    m_d23 = (o_j[:, None] > o_j[None, :]) & (m_tc23[:, None] & m_tc23[None, :])
    m_20 = m_tc23[:, None] & m_tc01[None, :]
    if USE_G:
        b_Akk23 = tl.where(m_d23, b_Akk23 * exp2(tl.where(m_d23, b_g23[:, None] - b_g23[None, :], 0.0)), 0.0)
        b_Akk20 = tl.where(m_20, b_Akk20 * exp2(tl.where(m_20, b_g23[:, None] - b_g01[None, :], 0.0)), 0.0)
    else:
        b_Akk23 = tl.where(m_d23, b_Akk23, 0.0)
        b_Akk20 = tl.where(m_20, b_Akk20, 0.0)
    b_Akk23 = b_Akk23 * b_b23[:, None]
    b_Akk20 = b_Akk20 * b_b23[:, None]

    b_Akk23_diag = tl.sum(tl.where(m_blk, b_Akk23.reshape(2, BC, 2, BC), 0.0), axis=2)
    b_Ai23_diag = recursive_doubling_16x16(-tl.where(m_Akk, b_Akk23_diag, 0.0), SOLVE_TRIL_DIAG_PRECISION)
    b_Ai23 = tl.where(
        m_diag,
        tl.broadcast_to(b_Ai23_diag.reshape(2 * BC, 1, BC), (2 * BC, 2, BC)).reshape(2 * BC, 2 * BC),
        0.0,
    )
    if i_tc3 < T:
        b_Akk32 = -tl.where(m_sub, b_Akk23, 0.0)
        b_Ai23 = tl.dot(
            tl.dot(b_Ai23, b_Akk32, input_precision=SOLVE_TRIL_DOT_PRECISION),
            b_Ai23,
            b_Ai23,
            input_precision=SOLVE_TRIL_DOT_PRECISION,
        )

    b_Ai20 = -tl.dot(
        tl.dot(b_Ai23, b_Akk20, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai01,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )

    tl.store(A + o_c23[:, None] * (HV * BT) + o_j[None, :], b_Ai20.to(A.dtype.element_ty), mask=m_tc23[:, None])
    tl.store(A + o_c23[:, None] * (HV * BT) + (2 * BC + o_j)[None, :], b_Ai23.to(A.dtype.element_ty), mask=m_tc23[:, None])
    b_A23 = b_Ai23.to(k.dtype.element_ty)
    b_A20 = b_Ai20.to(k.dtype.element_ty)

    if USE_G:
        b_g01_exp = exp2(b_g01)
        b_g23_exp = tl.where(m_tc23, exp2(b_g23), 0.0)

    if K <= BK:
        b_kb01 = b_k01 * b_b01[:, None]
        b_kb23 = b_k23 * b_b23[:, None]
        if USE_G:
            b_kb01 *= b_g01_exp[:, None]
            b_kb23 *= b_g23_exp[:, None]
        b_kb01 = b_kb01.to(b_k01.dtype)
        b_kb23 = b_kb23.to(b_k23.dtype)
        b_w01 = tl.dot(b_A01, b_kb01)
        b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
        tl.store(w + o_c01[:, None] * (HV * K) + o_k[None, :], b_w01.to(w.dtype.element_ty), mask=m_ck01)
        tl.store(w + o_c23[:, None] * (HV * K) + o_k[None, :], b_w23.to(w.dtype.element_ty), mask=m_ck23)
    else:
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_ck01, other=0.0)
            b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
            b_kb01 = b_k01 * b_b01[:, None]
            b_kb23 = b_k23 * b_b23[:, None]
            if USE_G:
                b_kb01 *= b_g01_exp[:, None]
                b_kb23 *= b_g23_exp[:, None]
            b_kb01 = b_kb01.to(b_k01.dtype)
            b_kb23 = b_kb23.to(b_k23.dtype)
            b_w01 = tl.dot(b_A01, b_kb01)
            b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
            tl.store(w + o_c01[:, None] * (HV * K) + o_k[None, :], b_w01.to(w.dtype.element_ty), mask=m_ck01)
            tl.store(w + o_c23[:, None] * (HV * K) + o_k[None, :], b_w23.to(w.dtype.element_ty), mask=m_ck23)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_cv01 = m_tc01[:, None] & m_v[None, :]
        m_cv23 = m_tc23[:, None] & m_v[None, :]
        b_v01 = tl.load(v + o_c01[:, None] * (HV * V) + o_v[None, :], mask=m_cv01, other=0.0)
        b_v23 = tl.load(v + o_c23[:, None] * (HV * V) + o_v[None, :], mask=m_cv23, other=0.0)
        b_vb01 = (b_v01 * b_b01[:, None]).to(b_v01.dtype)
        b_vb23 = (b_v23 * b_b23[:, None]).to(b_v23.dtype)
        b_u01 = tl.dot(b_A01, b_vb01, allow_tf32=False)
        b_u23 = tl.dot(b_A23, b_vb23, tl.dot(b_A20, b_vb01, allow_tf32=False), allow_tf32=False)
        tl.store(u + o_c01[:, None] * (HV * V) + o_v[None, :], b_u01.to(u.dtype.element_ty), mask=m_cv01)
        tl.store(u + o_c23[:, None] * (HV * V) + o_v[None, :], b_u23.to(u.dtype.element_ty), mask=m_cv23)


def chunk_gated_delta_rule_fwd_intra_wy(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    beta_scale: float = 1.0,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    assert chunk_size == 64, f"chunk_gated_delta_rule_fwd_intra_wy only supports chunk_size=64, got {chunk_size}"
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    A = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    w = k.new_empty(B, T, HV, K)
    u = torch.empty_like(v)
    g_out = (
        (torch.zeros_like if use_graph else torch.empty_like)(g, dtype=torch.float32)
        if g is not None
        else None
    )
    beta_out = (
        (torch.zeros_like if use_graph else torch.empty_like)(beta, dtype=torch.float32)
        if use_beta_sigmoid_in_kernel
        else beta
    )
    if NT == 0:
        return w, u, A, g_out, beta_out

    chunk_gated_delta_rule_fwd_kernel_intra_wy[(B * HV * NT,)](
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log if use_gate_in_kernel else None,
        dt_bias=dt_bias if use_gate_in_kernel else None,
        A=A,
        w=w,
        u=u,
        g_out=g_out,
        beta_out=beta_out,
        beta_scale=beta_scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        USE_GATE=use_gate_in_kernel,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
        USE_GRAPH=use_graph,
    )
    return w, u, A, g_out, beta_out
