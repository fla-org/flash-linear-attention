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
from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd
from fla.ops.utils import prepare_chunk_indices, solve_tril
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.ops.utils.solve_tril import (
    FLA_TRIL_PRECISION,
    forward_substitution_16x16,
    recursive_doubling_16x16,
)
from fla.utils import IS_INTEL, IS_NPU, IS_TF32_SUPPORTED, TRITON_ABOVE_3_6_0, autotune_cache_kwargs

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


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK in [32, 64]
        for num_warps in [1, 2]
        for num_stages in [2, 3]
    ],
    key=['H', 'HV', 'K', 'BT', 'USE_G'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gated_delta_rule_fwd_kernel_kkt_solve_sub(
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
):
    """Compute each ``2*BC x 2*BC`` diagonal sub-chunk of ``(I + A)^{-1}``.

    For ``BT == 2*BC`` this completes the solve in one launch; for ``BT == 4*BC`` it also writes
    FP32 diagonal inverses to ``Ai`` and zeros the upper-right quadrant of ``A`` for
    ``chunk_gated_delta_rule_fwd_kernel_kkt_solve_inter``.
    """
    i_bh, i_i, i_t = unflatten_program_id(B * HV, BT // (2 * BC))
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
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
        b_k0 = tl.load(k + o_c0[:, None] * (H * K) + o_k[None, :], mask=m_tc0[:, None] & m_k[None, :], other=0.0)
        b_k0_t = tl.trans(b_k0)
        b_A00 = tl.dot(b_k0, b_k0_t, b_A00)

        if i_tc1 < T:
            b_k1 = tl.load(k + o_c1[:, None] * (H * K) + o_k[None, :], mask=m_tc1[:, None] & m_k[None, :], other=0.0)
            b_A11 = tl.dot(b_k1, tl.trans(b_k1), b_A11)
            b_A10 = tl.dot(b_k1, b_k0_t, b_A10)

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
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=num_stages)
        for BK, num_warps in [(32, 1), (32, 2), (64, 2), (64, 4)]
        for num_stages in [2, 3]
    ],
    key=['H', 'HV', 'K', 'BT', 'USE_G'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gated_delta_rule_fwd_kernel_kkt_solve_inter(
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
    BK: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Compute the bottom-left ``(BT/2) x (BT/2)`` off-diagonal block of ``(I + A)^{-1}``.

    Merges ``-(Ai23 @ A20) @ Ai01`` using FP32 ``Ai`` from ``chunk_gated_delta_rule_fwd_kernel_kkt_solve_sub``.
    """
    i_bh, i_t = unflatten_program_id(B * HV)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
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

    k += (bos * H + i_h) * K
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    Ai += (bos * HV + i_hv) * BC
    if USE_G:
        g += bos * HV + i_hv

    o_i = tl.arange(0, BC)
    o_c01 = i_tc0 + o_i
    o_c23 = i_tc2 + o_i
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T

    b_A = tl.zeros([BC, BC], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        b_k01 = tl.load(k + o_c01[:, None] * (H * K) + o_k[None, :], mask=m_tc01[:, None] & m_k[None, :], other=0.0)
        b_k23 = tl.load(k + o_c23[:, None] * (H * K) + o_k[None, :], mask=m_tc23[:, None] & m_k[None, :], other=0.0)
        b_A = tl.dot(b_k23, tl.trans(b_k01), b_A)

    if USE_G:
        b_g01 = tl.load(g + o_c01 * HV, mask=m_tc01, other=0.0).to(tl.float32)
        b_g23 = tl.load(g + o_c23 * HV, mask=m_tc23, other=0.0).to(tl.float32)
        b_A *= tl.where(m_tc23[:, None] & m_tc01[None, :], exp2(b_g23[:, None] - b_g01[None, :]), 0.0)
    else:
        b_A = tl.where(m_tc23[:, None] & m_tc01[None, :], b_A, 0.0)

    b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0).to(tl.float32)
    b_A = b_A * b_b23[:, None]

    # multiply b_Ai23 first so b_Ai23 and b_Ai01 do not overlap in registers
    b_Ai23 = tl.load(Ai + o_c23[:, None] * (HV * BC) + o_i[None, :], mask=m_tc23[:, None], other=0.0)
    b_A = tl.dot(b_Ai23, b_A, input_precision=SOLVE_TRIL_DOT_PRECISION)
    b_Ai01 = tl.load(Ai + o_c01[:, None] * (HV * BC) + o_i[None, :], mask=m_tc01[:, None], other=0.0)
    b_Ai = -tl.dot(b_A, b_Ai01, input_precision=SOLVE_TRIL_DOT_PRECISION)
    tl.store(A + o_c23[:, None] * (HV * BT) + o_i[None, :], b_Ai.to(A.dtype.element_ty), mask=m_tc23[:, None])


@dispatch
def chunk_gated_delta_rule_fwd_intra(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    GDN intra-chunk forward: fused or unfused kkt + solve_tril + recompute_w_u.

    For ``chunk_size`` in ``(32, 64)``, this uses the hierarchical fused kkt + solve_tril path.
    For ``chunk_size == 16`` (and Intel GPUs), it computes the mathematically equivalent
    representation with ``chunk_scaled_dot_kkt_fwd`` followed by ``solve_tril``.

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

    Returns:
        w (torch.Tensor): shape `[B, T, HV, K]`
        u (torch.Tensor): shape `[B, T, HV, V]`
        A (torch.Tensor): shape `[B, T, HV, BT]`, the solved (I+A)^{-1} matrix
    """
    if chunk_size not in (16, 32, 64):
        raise ValueError(f"`chunk_size` must be 16, 32, or 64, got {chunk_size}.")

    B, T, H, K, HV = *k.shape, beta.shape[2]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    if BT in (32, 64) and not IS_INTEL:
        BC = 16
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        NC = BT // (2 * BC)
        A = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
        Ai = torch.empty(B, T, HV, 2 * BC, device=k.device, dtype=torch.float32) if BT > 2 * BC else None
        chunk_gated_delta_rule_fwd_kernel_kkt_solve_sub[(B * HV * NC * NT,)](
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
        )
        if BT > 2 * BC:
            chunk_gated_delta_rule_fwd_kernel_kkt_solve_inter[(B * HV * NT,)](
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
            )
    else:
        A = chunk_scaled_dot_kkt_fwd(
            k=k,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=BT,
            output_dtype=torch.float32,
        )
        A = solve_tril(
            A=A,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=k.dtype,
        )

    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return w, u, A
