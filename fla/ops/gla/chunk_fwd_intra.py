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
from fla.utils import IS_BF16X3_SUPPORTED, autotune_cache_kwargs

# bf16x3 matches FP32 precision on Tensor Cores for shifted-anchor diagonal blocks without slowing down the kernel.
SAFE_GATE_DOT_PRECISION = tl.constexpr('bf16x3' if IS_BF16X3_SUPPORTED else 'ieee')


def _prune_fwd_intra_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    max_bk = max(32, triton.next_power_of_2(args['K']))
    return [c for c in configs if c.kwargs['BK'] <= max_bk]


def _prune_diag_configs(configs, nargs, **kwargs):
    args = {**(nargs or {}), **kwargs}
    max_bh = max(1, triton.next_power_of_2(args['H']))
    return [c for c in configs if c.kwargs['BH'] <= max_bh]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK in [32, 64]
        for num_warps in [1, 2]
        for num_stages in [2, 3]
    ],
    key=['H', 'K', 'BT'],
    prune_configs_by={'early_config_prune': _prune_fwd_intra_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_fwd_kernel_intra_sub_chunk(
    q,
    k,
    g,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Compute each ``2*BC x 2*BC`` diagonal sub-chunk of ``A`` (or the ``BC x BC`` block when ``BT == BC``) for ``safe_gate=True``.

    Diagonal ``BC x BC`` blocks use the causal first-row shifted anchor ``C_m = G_{16m} - 0.5 * (BC - 1) * s`` with
    ``bf16x3`` dots, while off-diagonal ``(1, 0)`` blocks anchor at the query block start so both ``exp2`` factors
    stay in ``(0, 1]``.
    """
    NC: tl.constexpr = 1 if BT == BC else BT // (2 * BC)
    i_bh, i_i, i_t = unflatten_program_id(B * H, NC)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        T = T.to(tl.int64)
        bos, eos = i_b * T, i_b * T + T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    A += (bos * H + i_h) * BT

    o_i = tl.arange(0, BC)
    m_A = o_i[:, None] >= o_i[None, :]

    if BT == BC:
        i_tc0 = i_t * BT
        if i_tc0 >= T:
            return
        o_c0 = i_tc0 + o_i
        m_tc0 = o_c0 < T
        b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck0 = m_tc0[:, None] & m_k[None, :]
            b_gn0 = tl.load(g + i_tc0 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
            b_g0 = tl.load(g + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_ck0, other=0.0).to(tl.float32)
            b_gm0 = b_g0 - (b_gn0 - 0.5 * (BC - 1) * GATE_SHIFT)
            b_gq0 = tl.where(m_tc0[:, None], exp2(tl.where(m_tc0[:, None], b_gm0, 0.0)), 0.0)
            b_kgt0 = tl.trans(
                tl.load(k + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_ck0, other=0.0)
                * tl.where(m_tc0[:, None], exp2(tl.where(m_tc0[:, None], -b_gm0, 0.0)), 0.0),
            )
            b_q0 = tl.load(q + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_ck0, other=0.0)
            b_A00 = tl.dot(b_q0 * b_gq0, b_kgt0, b_A00, input_precision=SAFE_GATE_DOT_PRECISION)
        tl.store(
            A + o_c0[:, None] * (H * BT) + o_i[None, :],
            tl.where(m_A, b_A00 * scale, 0.0).to(A.dtype.element_ty),
            mask=m_tc0[:, None],
        )
        return

    i_tc0 = i_t * BT + i_i * 2 * BC
    if i_tc0 >= T:
        return
    i_tc1 = i_tc0 + BC

    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T

    b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_ck0 = m_tc0[:, None] & m_k[None, :]
        m_ck1 = m_tc1[:, None] & m_k[None, :]

        b_k0 = tl.load(k + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_ck0, other=0.0)
        b_g0 = tl.load(g + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_ck0, other=0.0).to(tl.float32)
        b_gn0 = tl.load(g + i_tc0 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_gn1 = tl.load(g + i_tc1 * (H * K) + o_k, mask=m_k & (i_tc1 < T), other=0.0).to(tl.float32)[None, :]

        b_gm0 = b_g0 - (b_gn0 - 0.5 * (BC - 1) * GATE_SHIFT)
        b_gq0 = tl.where(m_tc0[:, None], exp2(tl.where(m_tc0[:, None], b_gm0, 0.0)), 0.0)
        b_kgt0 = tl.trans(b_k0 * tl.where(m_tc0[:, None], exp2(tl.where(m_tc0[:, None], -b_gm0, 0.0)), 0.0))
        b_q0 = tl.load(q + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_ck0, other=0.0)
        b_A00 = tl.dot(b_q0 * b_gq0, b_kgt0, b_A00, input_precision=SAFE_GATE_DOT_PRECISION)

        m_k10 = m_tc0[:, None] & (i_tc1 < T)
        b_kgt10 = tl.trans(b_k0 * tl.where(m_k10, exp2(tl.where(m_k10, b_gn1 - b_g0, 0.0)), 0.0))

        b_g1 = tl.load(g + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0).to(tl.float32)
        b_q1 = tl.load(q + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0)
        b_k1 = tl.load(k + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0)

        b_gm1 = b_g1 - (b_gn1 - 0.5 * (BC - 1) * GATE_SHIFT)
        b_gq1 = tl.where(m_tc1[:, None], exp2(tl.where(m_tc1[:, None], b_gm1, 0.0)), 0.0)
        b_kgt1 = tl.trans(b_k1 * tl.where(m_tc1[:, None], exp2(tl.where(m_tc1[:, None], -b_gm1, 0.0)), 0.0))
        b_A11 = tl.dot(b_q1 * b_gq1, b_kgt1, b_A11, input_precision=SAFE_GATE_DOT_PRECISION)

        b_gqn1 = tl.where(m_tc1[:, None], exp2(tl.where(m_tc1[:, None], b_g1 - b_gn1, 0.0)), 0.0)
        b_A10 = tl.dot(b_q1 * b_gqn1, b_kgt10, b_A10)

    tl.store(
        A + o_c0[:, None] * (H * BT) + (i_i * 2 * BC + o_i)[None, :],
        tl.where(m_A, b_A00 * scale, 0.0).to(A.dtype.element_ty),
        mask=m_tc0[:, None],
    )
    # zero strictly upper-right BC x BC block (0, 1)
    tl.store(
        A + o_c0[:, None] * (H * BT) + (i_i * 2 * BC + BC + o_i)[None, :],
        tl.zeros([BC, BC], dtype=A.dtype.element_ty),
        mask=m_tc0[:, None],
    )
    if i_tc1 < T:
        tl.store(
            A + o_c1[:, None] * (H * BT) + (i_i * 2 * BC + o_i)[None, :],
            (b_A10 * scale).to(A.dtype.element_ty),
            mask=m_tc1[:, None],
        )
        tl.store(
            A + o_c1[:, None] * (H * BT) + (i_i * 2 * BC + BC + o_i)[None, :],
            tl.where(m_A, b_A11 * scale, 0.0).to(A.dtype.element_ty),
            mask=m_tc1[:, None],
        )
    if BT > 2 * BC and i_i == 0:
        o_j = tl.arange(0, 2 * BC)
        o_c = i_tc0 + o_j
        tl.store(
            A + o_c[:, None] * (H * BT) + (2 * BC + o_j)[None, :],
            tl.zeros([2 * BC, 2 * BC], dtype=A.dtype.element_ty),
            mask=(o_c < T)[:, None],
        )


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK, num_warps in [(32, 1), (32, 2), (64, 2), (64, 4)]
        for num_stages in [2, 3]
    ],
    key=['H', 'K', 'BT', 'INCLUDE_SUB'],
    prune_configs_by={'early_config_prune': _prune_fwd_intra_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_fwd_kernel_intra_inter(
    q,
    k,
    g,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    INCLUDE_SUB: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Compute off-diagonal sub-blocks of ``A`` anchored at each query block start.

    With ``INCLUDE_SUB=False`` (paired with ``chunk_gla_fwd_kernel_intra_sub_chunk``), computes only the bottom-left
    ``(BT/2) x (BT/2)`` block. With ``INCLUDE_SUB=True`` (``safe_gate=False``), computes all off-diagonal sub-blocks
    and zeros strictly upper-right blocks in a single launch.
    """
    i_bh, i_t = unflatten_program_id(B * H)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        T = T.to(tl.int64)
        bos, eos = i_b * T, i_b * T + T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    A += (bos * H + i_h) * BT

    i_tc0 = i_t * BT
    if not INCLUDE_SUB:
        HALF: tl.constexpr = BT // 2
        i_tc2 = i_tc0 + HALF
        if i_tc2 >= T:
            return
        o_h = tl.arange(0, HALF)
        o_c01 = i_tc0 + o_h
        o_c23 = i_tc2 + o_h
        m_tc23 = o_c23 < T
        b_A = tl.zeros([HALF, HALF], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            b_gn2 = tl.load(g + i_tc2 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
            b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_g01 = tl.load(g + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kgt01 = tl.trans(b_k01 * exp2(b_gn2 - b_g01))
            b_g23 = tl.load(g + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0).to(tl.float32)
            b_gqn23 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_g23 - b_gn2, 0.0)), 0.0)
            b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
            b_A = tl.dot(b_q23 * b_gqn23, b_kgt01, b_A)
        tl.store(A + o_c23[:, None] * (H * BT) + o_h[None, :], (b_A * scale).to(A.dtype.element_ty), mask=m_tc23[:, None])
        return

    if i_tc0 >= T:
        return
    BC: tl.constexpr = 16
    o_i = tl.arange(0, BC)
    i_tc1 = i_tc0 + BC
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T

    # zero strictly upper-right (0, 1) block
    tl.store(A + o_c0[:, None] * (H * BT) + (BC + o_i)[None, :],
             tl.zeros([BC, BC], dtype=A.dtype.element_ty), mask=m_tc0[:, None])

    if BT == 32:
        if i_tc1 >= T:
            return
        b_A10 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck1 = m_tc1[:, None] & m_k[None, :]
            b_gn1 = tl.load(g + i_tc1 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
            b_k0 = tl.load(k + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_g0 = tl.load(g + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kgt10 = tl.trans(b_k0 * exp2(b_gn1 - b_g0))
            b_g1 = tl.load(g + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0).to(tl.float32)
            b_gqn10 = tl.where(m_tc1[:, None], exp2(tl.where(m_tc1[:, None], b_g1 - b_gn1, 0.0)), 0.0)
            b_q1 = tl.load(q + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0)
            b_A10 = tl.dot(b_q1 * b_gqn10, b_kgt10, b_A10)
        tl.store(A + o_c1[:, None] * (H * BT) + o_i[None, :], (b_A10 * scale).to(A.dtype.element_ty), mask=m_tc1[:, None])
        return

    # BT == 64: zero upper-right (0..31, 32..63) and (32..47, 48..63) blocks
    o_h = tl.arange(0, 2 * BC)
    i_tc2 = i_tc0 + 2 * BC
    i_tc3 = i_tc0 + 3 * BC
    o_c01 = i_tc0 + o_h
    o_c23 = i_tc2 + o_h
    o_c2 = i_tc2 + o_i
    o_c3 = i_tc3 + o_i
    m_tc23 = o_c23 < T
    m_tc3 = o_c3 < T

    tl.store(
        A + o_c01[:, None] * (H * BT) + (2 * BC + o_h)[None, :],
        tl.zeros([2 * BC, 2 * BC], dtype=A.dtype.element_ty),
        mask=(o_c01 < T)[:, None],
    )
    if i_tc2 < T:
        tl.store(
            A + o_c2[:, None] * (H * BT) + (3 * BC + o_i)[None, :],
            tl.zeros([BC, BC], dtype=A.dtype.element_ty),
            mask=(o_c2 < T)[:, None],
        )
    if i_tc1 >= T:
        return

    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A20 = tl.zeros([2 * BC, 2 * BC], dtype=tl.float32)
    b_A32 = tl.zeros([BC, BC], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_ck1 = m_tc1[:, None] & m_k[None, :]

        b_gn1 = tl.load(g + i_tc1 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
        b_k0 = tl.load(k + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
        b_g0 = tl.load(g + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
        b_kgt10 = tl.trans(b_k0 * exp2(b_gn1 - b_g0))
        b_g1 = tl.load(g + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0).to(tl.float32)
        b_gqn10 = tl.where(m_tc1[:, None], exp2(tl.where(m_tc1[:, None], b_g1 - b_gn1, 0.0)), 0.0)
        b_q1 = tl.load(q + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_ck1, other=0.0)
        b_A10 = tl.dot(b_q1 * b_gqn10, b_kgt10, b_A10)

        if i_tc2 < T:
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            b_gn2 = tl.load(g + i_tc2 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
            b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_g01 = tl.load(g + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kgt01 = tl.trans(b_k01 * exp2(b_gn2 - b_g01))
            b_g23 = tl.load(g + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0).to(tl.float32)
            b_gqn23 = tl.where(m_tc23[:, None], exp2(tl.where(m_tc23[:, None], b_g23 - b_gn2, 0.0)), 0.0)
            b_q23 = tl.load(q + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_ck23, other=0.0)
            b_A20 = tl.dot(b_q23 * b_gqn23, b_kgt01, b_A20)

        if i_tc3 < T:
            m_ck3 = m_tc3[:, None] & m_k[None, :]
            b_gn3 = tl.load(g + i_tc3 * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
            b_k2 = tl.load(k + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0)
            b_g2 = tl.load(g + o_c2[:, None] * (H * K) + o_k[None, :], mask=m_k[None, :], other=0.0).to(tl.float32)
            b_kgt32 = tl.trans(b_k2 * exp2(b_gn3 - b_g2))
            b_g3 = tl.load(g + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_ck3, other=0.0).to(tl.float32)
            b_gqn32 = tl.where(m_tc3[:, None], exp2(tl.where(m_tc3[:, None], b_g3 - b_gn3, 0.0)), 0.0)
            b_q3 = tl.load(q + o_c3[:, None] * (H * K) + o_k[None, :], mask=m_ck3, other=0.0)
            b_A32 = tl.dot(b_q3 * b_gqn32, b_kgt32, b_A32)

    tl.store(A + o_c1[:, None] * (H * BT) + o_i[None, :], (b_A10 * scale).to(A.dtype.element_ty), mask=m_tc1[:, None])
    if i_tc2 < T:
        tl.store(A + o_c23[:, None] * (H * BT) + o_h[None, :], (b_A20 * scale).to(A.dtype.element_ty), mask=m_tc23[:, None])
    if i_tc3 < T:
        tl.store(A + o_c3[:, None] * (H * BT) + (2 * BC + o_i)[None, :],
                 (b_A32 * scale).to(A.dtype.element_ty), mask=m_tc3[:, None])


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BH': BH}, num_warps=num_warps)
        for BH in [1, 2, 4]
        for num_warps in [1, 2, 4]
    ],
    key=['H', 'K', 'BT'],
    prune_configs_by={'early_config_prune': _prune_diag_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gla_fwd_kernel_intra_diag(
    q,
    k,
    g,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Balanced paired token-parallel causal diagonal ``BC x BC`` kernel for arbitrary unbounded log-gates.

    Pairs row ``l`` with row ``BC - 1 - l`` inside each ``BC`` sub-chunk so every program executes
    a nearly uniform number of causal steps while reusing ``k_j``/``g_j`` across the shared prefix ``j <= l``.
    """
    HALF_BC: tl.constexpr = BC // 2
    NC: tl.constexpr = BT // BC
    i_hg, i_lps, i_bt = unflatten_program_id(tl.cdiv(H, BH), HALF_BC * NC)
    i_lp = i_lps % HALF_BC
    i_s = i_lps // HALF_BC
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_bt * 2).to(tl.int32)
        i_t_chunk = tl.load(chunk_indices + i_bt * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        T = T.to(tl.int64)
        NT = tl.cdiv(T, BT)
        i_b = i_bt // NT
        i_t_chunk = i_bt % NT
        bos = i_b * T

    i_ts = i_t_chunk * BT + i_s * BC
    i_ta = i_ts + i_lp
    i_tb = i_ts + (BC - 1 - i_lp)
    if i_ta >= T:
        return

    q += bos * (H * K)
    k += bos * (H * K)
    g += bos * (H * K)
    A += bos * (H * BT)

    o_h = i_hg * BH + tl.arange(0, BH)
    m_h = o_h < H
    o_sub = tl.arange(0, BC)

    # zero strictly upper-triangular entries within the diagonal BCxBC block in coalesced stores
    tl.store(
        A + i_ta * (H * BT) + o_h[:, None] * BT + (i_s * BC + o_sub)[None, :],
        tl.zeros([BH, BC], dtype=A.dtype.element_ty),
        mask=m_h[:, None] & (o_sub[None, :] > i_lp),
    )
    if i_tb < T:
        tl.store(
            A + i_tb * (H * BT) + o_h[:, None] * BT + (i_s * BC + o_sub)[None, :],
            tl.zeros([BH, BC], dtype=A.dtype.element_ty),
            mask=m_h[:, None] & (o_sub[None, :] > (BC - 1 - i_lp)),
        )

    if K <= BK:
        o_k = tl.arange(0, BK)
        m_k = o_k < K
        m_hk = m_h[:, None] & m_k[None, :]
        p_hk = o_h[:, None] * K + o_k[None, :]
        b_qa = tl.load(q + i_ta * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32) * scale
        b_ga = tl.load(g + i_ta * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
        b_qb = tl.load(q + i_tb * (H * K) + p_hk, mask=m_hk & (i_tb < T), other=0.0).to(tl.float32) * scale
        b_gb = tl.load(g + i_tb * (H * K) + p_hk, mask=m_hk & (i_tb < T), other=0.0).to(tl.float32)

        for j in range(i_ts, i_ta + 1):
            b_kj = tl.load(k + j * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
            b_gj = tl.load(g + j * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
            b_Aa = tl.sum(b_qa * b_kj * exp2(b_ga - b_gj), axis=1)
            tl.store(A + i_ta * (H * BT) + o_h * BT + (j - i_t_chunk * BT), b_Aa.to(A.dtype.element_ty), mask=m_h)
            if i_tb < T:
                b_Ab = tl.sum(b_qb * b_kj * exp2(b_gb - b_gj), axis=1)
                tl.store(A + i_tb * (H * BT) + o_h * BT + (j - i_t_chunk * BT), b_Ab.to(A.dtype.element_ty), mask=m_h)

        if i_tb < T:
            for j in range(i_ta + 1, i_tb + 1):
                b_kj = tl.load(k + j * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                b_gj = tl.load(g + j * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                b_Ab = tl.sum(b_qb * b_kj * exp2(b_gb - b_gj), axis=1)
                tl.store(A + i_tb * (H * BT) + o_h * BT + (j - i_t_chunk * BT), b_Ab.to(A.dtype.element_ty), mask=m_h)
    else:
        for j in range(i_ts, i_ta + 1):
            b_Aa = tl.zeros([BH], dtype=tl.float32)
            b_Ab = tl.zeros([BH], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_hk = m_h[:, None] & m_k[None, :]
                p_hk = o_h[:, None] * K + o_k[None, :]
                b_kj = tl.load(k + j * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                b_gj = tl.load(g + j * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                b_qa = tl.load(q + i_ta * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                b_ga = tl.load(g + i_ta * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                b_Aa += tl.sum(b_qa * b_kj * exp2(b_ga - b_gj), axis=1)
                if i_tb < T:
                    b_qb = tl.load(q + i_tb * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                    b_gb = tl.load(g + i_tb * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                    b_Ab += tl.sum(b_qb * b_kj * exp2(b_gb - b_gj), axis=1)
            tl.store(A + i_ta * (H * BT) + o_h * BT + (j - i_t_chunk * BT), (b_Aa * scale).to(A.dtype.element_ty), mask=m_h)
            if i_tb < T:
                tl.store(A + i_tb * (H * BT) + o_h * BT + (j - i_t_chunk * BT),
                         (b_Ab * scale).to(A.dtype.element_ty), mask=m_h)

        if i_tb < T:
            for j in range(i_ta + 1, i_tb + 1):
                b_Ab = tl.zeros([BH], dtype=tl.float32)
                for i_k in range(tl.cdiv(K, BK)):
                    o_k = i_k * BK + tl.arange(0, BK)
                    m_k = o_k < K
                    m_hk = m_h[:, None] & m_k[None, :]
                    p_hk = o_h[:, None] * K + o_k[None, :]
                    b_kj = tl.load(k + j * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                    b_gj = tl.load(g + j * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                    b_qb = tl.load(q + i_tb * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                    b_gb = tl.load(g + i_tb * (H * K) + p_hk, mask=m_hk, other=0.0).to(tl.float32)
                    b_Ab += tl.sum(b_qb * b_kj * exp2(b_gb - b_gj), axis=1)
                tl.store(A + i_tb * (H * BT) + o_h * BT + (j - i_t_chunk * BT),
                         (b_Ab * scale).to(A.dtype.element_ty), mask=m_h)


@dispatch
def chunk_gla_fwd_intra_gk(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
):
    B, T, H, K = k.shape
    BT = chunk_size
    if BT not in (16, 32, 64):
        raise ValueError(f"GLA intra chunk kernel only supports chunk_size in (16, 32, 64), got {BT}.")

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    A = q.new_empty(B, T, H, BT, dtype=torch.float)
    if NT == 0:
        return A

    BC = 16
    if safe_gate:
        NC = 1 if BT == BC else BT // (2 * BC)
        chunk_gla_fwd_kernel_intra_sub_chunk[(B * H * NC * NT,)](
            q=q,
            k=k,
            g=g,
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            T=T,
            B=B,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.0) * RCP_LN2,
        )
        if BT > 2 * BC:
            chunk_gla_fwd_kernel_intra_inter[(B * H * NT,)](
                q=q,
                k=k,
                g=g,
                A=A,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                scale=scale,
                T=T,
                B=B,
                H=H,
                K=K,
                BT=BT,
                INCLUDE_SUB=False,
            )
    else:
        if BT > BC:
            chunk_gla_fwd_kernel_intra_inter[(B * H * NT,)](
                q=q,
                k=k,
                g=g,
                A=A,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                scale=scale,
                T=T,
                B=B,
                H=H,
                K=K,
                BT=BT,
                INCLUDE_SUB=True,
            )
        BK = min(128, max(16, triton.next_power_of_2(K)))
        HALF_BC = BC // 2
        NC_diag = BT // BC
        def grid(meta): return (triton.cdiv(H, meta['BH']) * HALF_BC * NC_diag * B * NT,)
        chunk_gla_fwd_kernel_intra_diag[grid](
            q=q,
            k=k,
            g=g,
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            T=T,
            B=B,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            BK=BK,
        )
    return A
