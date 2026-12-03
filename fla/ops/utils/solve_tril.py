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
from fla.ops.utils.index import prepare_chunk_indices
from fla.ops.utils.op import make_tensor_descriptor
from fla.utils import (
    IS_BF16X3_SUPPORTED,
    IS_TF32_SUPPORTED,
    IS_TMA_SUPPORTED,
    autotune_cache_kwargs,
    input_guard,
)

TRIL_PRECISIONS = ('ieee', 'tf32', 'tf32x3', 'bf16x3')
TRIL_METHODS = ('forward_substitution', 'recursive_doubling')
FLA_TRIL_PRECISION = os.environ.get('FLA_TRIL_PRECISION', 'ieee')
assert FLA_TRIL_PRECISION in TRIL_PRECISIONS, (
    f"FLA_TRIL_PRECISION must be one of {TRIL_PRECISIONS}, but got {FLA_TRIL_PRECISION}"
)


@triton.jit
def forward_substitution_16x16(
    A,
    b_A,
    row_base,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_OFFSET: tl.constexpr = 0,
    col_offset=0,
    MASK_ROW: tl.constexpr = True,
):
    """Compute the strictly lower part ``L = (I - b_A)^{-1} - I`` on a ``[16, 16]`` tile via forward substitution.

    Maintains ``L = M - I`` in ``b_A`` (initialized to ``N = -tril(A, -1)``) and sweeps
    ``i = BLOCK_OFFSET + 2, ..., min(BLOCK_OFFSET + 16, T - row_base) - 1`` (local rows 0 and 1 are
    already exact since ``M_{0,:} = e_0`` and ``M_{1,0} = -A_{1,0}``)::

          c: 0 1 2 3 4 5 6 7 ... f
        r=0: . . . . . . . .     .   init (rows 0, 1 already exact)
        r=1: L . . . . . . .     .
        r=2: L L . . . . . .     .   solved strictly lower rows L_{:i, :i}
        r=3: L L L . . . . .     .
        r=4: L L L L . . . .     .
        r=5: a a a a a . . .     .   <- step i: a <- a + a @ L_{:i, :i} = a @ M_{:i, :i}
        r=6: N N N N N N . .     .   unsolved rows (initial N; swept i = 2..f)
        r=7: N N N N N N N .     .
        ...: N N N N N N N N ... .

    Because ``b_A`` stores ``L = M - I`` (zero diagonal), ``b_a + b_a @ L = b_a @ (I + L) = b_a @ M``;
    the caller adds ``I`` once after all diagonal blocks finish.
    """
    o_i = tl.arange(0, 16)
    for i in range(BLOCK_OFFSET + 2, min(BLOCK_OFFSET + 16, T - row_base)):
        # [16]
        if A is None:
            b_a = tl.sum(tl.where((o_i == i - BLOCK_OFFSET)[:, None], b_A, 0.), 0)
        else:
            b_a = -tl.load(A + (row_base + i) * H * BT + o_i + BLOCK_OFFSET + col_offset)
            if MASK_ROW:
                b_a = tl.where(o_i < i - BLOCK_OFFSET, b_a, 0.)
        b_a += tl.sum(b_a[:, None] * b_A, 0)
        b_A = tl.where((o_i == i - BLOCK_OFFSET)[:, None], b_a, b_A)
    return b_A


@triton.jit
def recursive_doubling_16x16(
    b_A,
    DOT_PRECISION: tl.constexpr,
):
    """Invert ``(I - b_A)`` on a strictly lower-triangular ``[16, 16]`` or batched ``[B, 16, 16]`` tile via recursive block doubling.

    Given ``N = b_A`` with ``N[r, c] = 0`` for ``r <= c``, partition ``N`` into disjoint bottom-left
    sub-blocks ``N_0 (0), N_1 (1), N_2 (2), N_3 (3)`` at block sizes ``2, 4, 8, 16`` (``I`` = diagonal 1)::

          c: 0 1 2 3 4 5 6 7  8 ... f
        r=0: I . . . . . . .  .     .
        r=1: 0 I . . . . . .  .     .
        r=2: 1 1 I . . . . .  .     .
        r=3: 1 1 0 I . . . .  .     .
        r=4: 2 2 2 2 I . . .  .     .
        r=5: 2 2 2 2 0 I . .  .     .
        r=6: 2 2 2 2 1 1 I .  .     .
        r=7: 2 2 2 2 1 1 0 I  .     .
        ...: 3 3 3 3 3 3 3 3  (same 8x8)

    Double the exact block-diagonal inverse across levels::

        M_1     = I + N_0                         (2x2 blocks)
        M_{k+1} = M_k + (M_k @ N_k) @ M_k         (k = 1, 2, 3 -> 4x4, 8x8, 16x16)

    Each step applies the exact block lower-triangular Schur inverse
    ``[[L_1, 0], [-N_k, L_2]]^{-1} = [[L_1^{-1}, 0], [L_2^{-1} N_k L_1^{-1}, L_2^{-1}]]``,
    so every intermediate ``M_k`` stays bounded as the exact ``2^k x 2^k`` block-diagonal inverse.
    Out-of-bounds tail rows zeroed in ``b_A`` form identity rows and do not affect valid rows.
    """
    o = tl.arange(0, 16)
    if len(b_A.shape) == 3:
        r = o[None, :, None]
        c = o[None, None, :]
    else:
        r = o[:, None]
        c = o[None, :]
    m_I = r == c

    # 1 -> 2: bottom-left 1x1 of each 2x2 diagonal block (same 2x2 block index, r > c)
    m1 = ((r >> 1) == (c >> 1)) & (r > c)
    b_M = tl.where(m_I, 1.0, tl.where(m1, b_A, 0.0))

    # 2 -> 4: bottom-left 2x2 of each 4x4 block (same 4x4 block, lower half of rows & left half of cols)
    m2 = ((r >> 2) == (c >> 2)) & (((r >> 1) & 1) == 1) & (((c >> 1) & 1) == 0)
    b_M = tl.dot(tl.dot(b_M, tl.where(m2, b_A, 0.0), input_precision=DOT_PRECISION), b_M, b_M, input_precision=DOT_PRECISION)

    # 4 -> 8: bottom-left 4x4 of each 8x8 block (same 8x8 block, lower half of rows & left half of cols)
    m4 = ((r >> 3) == (c >> 3)) & (((r >> 2) & 1) == 1) & (((c >> 2) & 1) == 0)
    b_M = tl.dot(tl.dot(b_M, tl.where(m4, b_A, 0.0), input_precision=DOT_PRECISION), b_M, b_M, input_precision=DOT_PRECISION)

    # 8 -> 16: bottom-left 8x8 of the 16x16 block
    m8 = (r >= 8) & (c < 8)
    b_M = tl.dot(tl.dot(b_M, tl.where(m8, b_A, 0.0), input_precision=DOT_PRECISION), b_M, b_M, input_precision=DOT_PRECISION)
    return b_M


def _prune_solve_tril_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    # recursive block doubling has no loop to software-pipeline, so num_stages is invariant.
    if args.get('METHOD') == 'recursive_doubling':
        return [c for c in configs if c.num_stages == 2 and c.num_warps <= 4]
    return configs


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4, 5]
    ],
    key=['H', 'BT', 'IS_VARLEN', 'DOT_PRECISION', 'METHOD'],
    prune_configs_by={'early_config_prune': _prune_solve_tril_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def solve_tril_16x16_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    USE_TMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    METHOD: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    A = A + (bos*H + i_h) * BT
    Ai = Ai + (bos*H + i_h) * 16

    offset = (i_t * 16) % BT
    o_t = (i_t * 16 + o_i).to(tl.int64)
    m_t = o_t < T
    if not USE_TMA:
        p_A = A + o_t[:, None] * (H*BT) + (o_i + offset)[None, :]
        # [16, 16]
        b_A = tl.load(p_A, mask=m_t[:, None], other=0.0).to(tl.float32)
        b_A = tl.where(m_A, b_A, 0)
    else:
        desc = make_tensor_descriptor(A, [T, BT], [H*BT, 1], [16, 16])
        desc_o = make_tensor_descriptor(Ai, [T, 16], [H*16, 1], [16, 16])
        b_A = desc.load([i_t * 16, offset]).to(tl.float32)
        b_A = tl.where(m_A, b_A, 0)
    b_A = -b_A

    if METHOD == 'recursive_doubling':
        b_A = recursive_doubling_16x16(b_A, DOT_PRECISION)
    else:
        b_A = forward_substitution_16x16(A, b_A, i_t * 16, T, H, BT, col_offset=offset) + m_I
    if not USE_TMA:
        p_Ai = Ai + o_t[:, None] * (H*16) + o_i[None, :]
        tl.store(p_Ai, b_A.to(p_Ai.dtype.element_ty, fp_downcast_rounding="rtne"), mask=m_t[:, None])
    else:
        desc_o.store([i_t * 16, 0], b_A.to(desc_o.dtype, fp_downcast_rounding="rtne"))


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4, 5]
    ],
    key=['H', 'BT', 'IS_VARLEN', 'DOT_PRECISION', 'METHOD'],
    prune_configs_by={'early_config_prune': _prune_solve_tril_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def merge_16x16_to_32x32_inverse_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    USE_TMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    METHOD: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    A += (bos * H + i_h) * BT
    Ai += (bos * H + i_h) * BT

    o_t = (i_t * BT + o_i).to(tl.int64)
    if not USE_TMA:
        p_A_11 = A + o_t[:, None] * (H*BT) + o_i[None, :]
        p_A_22 = A + (o_t[:, None] + 16) * (H*BT) + (o_i[None, :] + 16)
        b_Ai_11 = tl.load(p_A_11, mask=(o_t[:, None] < T), other=0.0).to(tl.float32)
        b_Ai_22 = tl.load(p_A_22, mask=(o_t[:, None] + 16 < T), other=0.0).to(tl.float32)
    else:
        desc = make_tensor_descriptor(A, [T, BT], [H*BT, 1], [16, 16])
        desc_o = make_tensor_descriptor(Ai, [T, BT], [H*BT, 1], [16, 16])
        b_Ai_11 = desc.load([i_t * BT + 0, 0]).to(tl.float32)
        b_Ai_22 = desc.load([i_t * BT + 16, 16]).to(tl.float32)

    # [16, 16]
    b_Ai_11 = -tl.where(m_A, b_Ai_11, 0)
    b_Ai_22 = -tl.where(m_A, b_Ai_22, 0)

    if METHOD == 'recursive_doubling':
        b_Ai_11 = recursive_doubling_16x16(b_Ai_11, DOT_PRECISION)
        b_Ai_22 = recursive_doubling_16x16(b_Ai_22, DOT_PRECISION)
    else:
        b_Ai_11 = forward_substitution_16x16(A, b_Ai_11, i_t * BT, T, H, BT, 0, MASK_ROW=False)
        b_Ai_22 = forward_substitution_16x16(A, b_Ai_22, i_t * BT, T, H, BT, 16, MASK_ROW=False)
        b_Ai_11 += m_I
        b_Ai_22 += m_I

    if not USE_TMA:
        p_A_21 = A + (o_t[:, None] + 16) * (H*BT) + o_i[None, :]
        b_A_21 = tl.load(p_A_21, mask=(o_t[:, None] + 16 < T), other=0.0).to(tl.float32)
    else:
        b_A_21 = desc.load([i_t * BT + 16, 0]).to(tl.float32)

    b_Ai_21 = -tl.dot(tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION), b_Ai_11, input_precision=DOT_PRECISION)

    if not USE_TMA:
        p_Ai_11 = Ai + o_t[:, None] * (H*BT) + o_i[None, :]
        p_Ai_21 = Ai + (o_t[:, None] + 16) * (H*BT) + o_i[None, :]
        p_Ai_22 = Ai + (o_t[:, None] + 16) * (H*BT) + (o_i[None, :] + 16)
        tl.store(p_Ai_11, b_Ai_11.to(p_Ai_11.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] < T))
        tl.store(p_Ai_22, b_Ai_22.to(p_Ai_22.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 16 < T))
        tl.store(p_Ai_21, b_Ai_21.to(p_Ai_21.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 16 < T))
    else:
        desc_o.store([i_t * BT + 0, 0], b_Ai_11.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 16, 0], b_Ai_21.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 16, 16], b_Ai_22.to(desc_o.dtype, fp_downcast_rounding="rtne"))


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [1, 2, 4, 8]
        for num_stages in [2, 3, 4, 5]
    ],
    key=['H', 'BT', 'IS_VARLEN', 'DOT_PRECISION', 'METHOD'],
    prune_configs_by={'early_config_prune': _prune_solve_tril_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def merge_16x16_to_64x64_inverse_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    USE_TMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    METHOD: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    A += (bos * H + i_h) * BT
    Ai += (bos * H + i_h) * BT

    o_t = (i_t * BT + o_i).to(tl.int64)
    if not USE_TMA:
        p_A_11 = A + o_t[:, None] * (H*BT) + o_i[None, :]
        p_A_22 = A + (o_t[:, None] + 16) * (H*BT) + (o_i[None, :] + 16)
        p_A_33 = A + (o_t[:, None] + 32) * (H*BT) + (o_i[None, :] + 32)
        p_A_44 = A + (o_t[:, None] + 48) * (H*BT) + (o_i[None, :] + 48)
        b_Ai_11 = tl.load(p_A_11, mask=(o_t[:, None] < T), other=0.0).to(tl.float32)
        b_Ai_22 = tl.load(p_A_22, mask=(o_t[:, None] + 16 < T), other=0.0).to(tl.float32)
        b_Ai_33 = tl.load(p_A_33, mask=(o_t[:, None] + 32 < T), other=0.0).to(tl.float32)
        b_Ai_44 = tl.load(p_A_44, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)
    else:
        desc = make_tensor_descriptor(A, [T, BT], [H*BT, 1], [16, 16])
        desc_o = make_tensor_descriptor(Ai, [T, BT], [H*BT, 1], [16, 16])
        b_Ai_11 = desc.load([i_t * BT + 0, 0]).to(tl.float32)
        b_Ai_22 = desc.load([i_t * BT + 16, 16]).to(tl.float32)
        b_Ai_33 = desc.load([i_t * BT + 32, 32]).to(tl.float32)
        b_Ai_44 = desc.load([i_t * BT + 48, 48]).to(tl.float32)

    # [16, 16]
    b_Ai_11 = -tl.where(m_A, b_Ai_11, 0)
    b_Ai_22 = -tl.where(m_A, b_Ai_22, 0)
    b_Ai_33 = -tl.where(m_A, b_Ai_33, 0)
    b_Ai_44 = -tl.where(m_A, b_Ai_44, 0)

    if METHOD == 'recursive_doubling':
        b_Ai_11 = recursive_doubling_16x16(b_Ai_11, DOT_PRECISION)
        b_Ai_22 = recursive_doubling_16x16(b_Ai_22, DOT_PRECISION)
        b_Ai_33 = recursive_doubling_16x16(b_Ai_33, DOT_PRECISION)
        b_Ai_44 = recursive_doubling_16x16(b_Ai_44, DOT_PRECISION)
    else:
        b_Ai_11 = forward_substitution_16x16(A, b_Ai_11, i_t * BT, T, H, BT, 0)
        b_Ai_22 = forward_substitution_16x16(A, b_Ai_22, i_t * BT, T, H, BT, 16)
        b_Ai_33 = forward_substitution_16x16(A, b_Ai_33, i_t * BT, T, H, BT, 32)
        b_Ai_44 = forward_substitution_16x16(A, b_Ai_44, i_t * BT, T, H, BT, 48)
        b_Ai_11 += m_I
        b_Ai_22 += m_I
        b_Ai_33 += m_I
        b_Ai_44 += m_I

    if not USE_TMA:
        p_A_21 = A + (o_t[:, None] + 16) * (H*BT) + o_i[None, :]
        p_A_31 = A + (o_t[:, None] + 32) * (H*BT) + o_i[None, :]
        p_A_32 = A + (o_t[:, None] + 32) * (H*BT) + (o_i[None, :] + 16)
        p_A_41 = A + (o_t[:, None] + 48) * (H*BT) + o_i[None, :]
        p_A_42 = A + (o_t[:, None] + 48) * (H*BT) + (o_i[None, :] + 16)
        p_A_43 = A + (o_t[:, None] + 48) * (H*BT) + (o_i[None, :] + 32)
        b_A_21 = tl.load(p_A_21, mask=(o_t[:, None] + 16 < T), other=0.0).to(tl.float32)
        b_A_31 = tl.load(p_A_31, mask=(o_t[:, None] + 32 < T), other=0.0).to(tl.float32)
        b_A_32 = tl.load(p_A_32, mask=(o_t[:, None] + 32 < T), other=0.0).to(tl.float32)
        b_A_41 = tl.load(p_A_41, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)
        b_A_42 = tl.load(p_A_42, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)
        b_A_43 = tl.load(p_A_43, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)
    else:
        b_A_21 = desc.load([i_t * BT + 16, 0]).to(tl.float32)
        b_A_31 = desc.load([i_t * BT + 32, 0]).to(tl.float32)
        b_A_32 = desc.load([i_t * BT + 32, 16]).to(tl.float32)
        b_A_41 = desc.load([i_t * BT + 48, 0]).to(tl.float32)
        b_A_42 = desc.load([i_t * BT + 48, 16]).to(tl.float32)
        b_A_43 = desc.load([i_t * BT + 48, 32]).to(tl.float32)

    b_Ai_21 = -tl.dot(tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION), b_Ai_11, input_precision=DOT_PRECISION)
    b_Ai_32 = -tl.dot(tl.dot(b_Ai_33, b_A_32, input_precision=DOT_PRECISION), b_Ai_22, input_precision=DOT_PRECISION)
    b_Ai_43 = -tl.dot(tl.dot(b_Ai_44, b_A_43, input_precision=DOT_PRECISION), b_Ai_33, input_precision=DOT_PRECISION)

    b_Ai_31 = -tl.dot(
        b_Ai_33,
        tl.dot(b_A_31, b_Ai_11, input_precision=DOT_PRECISION) +
        tl.dot(b_A_32, b_Ai_21, input_precision=DOT_PRECISION),
        input_precision=DOT_PRECISION,
    )
    b_Ai_42 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_42, b_Ai_22, input_precision=DOT_PRECISION) +
        tl.dot(b_A_43, b_Ai_32, input_precision=DOT_PRECISION),
        input_precision=DOT_PRECISION,
    )
    b_Ai_41 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_41, b_Ai_11, input_precision=DOT_PRECISION) +
        tl.dot(b_A_42, b_Ai_21, input_precision=DOT_PRECISION) +
        tl.dot(b_A_43, b_Ai_31, input_precision=DOT_PRECISION),
        input_precision=DOT_PRECISION,
    )

    if not USE_TMA:
        p_Ai_11 = Ai + o_t[:, None] * (H*BT) + o_i[None, :]
        p_Ai_22 = Ai + (o_t[:, None] + 16) * (H*BT) + (o_i[None, :] + 16)
        p_Ai_33 = Ai + (o_t[:, None] + 32) * (H*BT) + (o_i[None, :] + 32)
        p_Ai_44 = Ai + (o_t[:, None] + 48) * (H*BT) + (o_i[None, :] + 48)
        p_Ai_21 = Ai + (o_t[:, None] + 16) * (H*BT) + o_i[None, :]
        p_Ai_31 = Ai + (o_t[:, None] + 32) * (H*BT) + o_i[None, :]
        p_Ai_32 = Ai + (o_t[:, None] + 32) * (H*BT) + (o_i[None, :] + 16)
        p_Ai_41 = Ai + (o_t[:, None] + 48) * (H*BT) + o_i[None, :]
        p_Ai_42 = Ai + (o_t[:, None] + 48) * (H*BT) + (o_i[None, :] + 16)
        p_Ai_43 = Ai + (o_t[:, None] + 48) * (H*BT) + (o_i[None, :] + 32)
        tl.store(p_Ai_11, b_Ai_11.to(p_Ai_11.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] < T))
        tl.store(p_Ai_22, b_Ai_22.to(p_Ai_22.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 16 < T))
        tl.store(p_Ai_33, b_Ai_33.to(p_Ai_33.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 32 < T))
        tl.store(p_Ai_44, b_Ai_44.to(p_Ai_44.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 48 < T))
        tl.store(p_Ai_21, b_Ai_21.to(p_Ai_21.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 16 < T))
        tl.store(p_Ai_31, b_Ai_31.to(p_Ai_31.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 32 < T))
        tl.store(p_Ai_32, b_Ai_32.to(p_Ai_32.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 32 < T))
        tl.store(p_Ai_41, b_Ai_41.to(p_Ai_41.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 48 < T))
        tl.store(p_Ai_42, b_Ai_42.to(p_Ai_42.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 48 < T))
        tl.store(p_Ai_43, b_Ai_43.to(p_Ai_43.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 48 < T))
    else:
        desc_o.store([i_t * BT + 0, 0], b_Ai_11.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 16, 16], b_Ai_22.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 32, 32], b_Ai_33.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 48, 48], b_Ai_44.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 16, 0], b_Ai_21.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 32, 0], b_Ai_31.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 32, 16], b_Ai_32.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 48, 0], b_Ai_41.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 48, 16], b_Ai_42.to(desc_o.dtype, fp_downcast_rounding="rtne"))
        desc_o.store([i_t * BT + 48, 32], b_Ai_43.to(desc_o.dtype, fp_downcast_rounding="rtne"))


@dispatch
@input_guard
def solve_tril(
    A: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    dot_precision: str | None = None,
    method: str | None = None,
    use_graph: bool = False,
) -> torch.Tensor:
    """Compute ``M = (I + A)^{-1}`` for a block-wise strictly lower-triangular matrix ``A`` (``A.triu() == 0``).

    Supported block sizes are ``BT in {16, 32, 64}`` for both dense ``[B, T, H, BT]`` and packed variable-length
    (``cu_seqlens``) inputs.

    Algorithms:
        1. Diagonal 16x16 blocks ``M_{bb} = (I + A_{bb})^{-1}``:
           - ``'forward_substitution'`` (default for ``dot_precision='ieee'``):
             Row-wise scalar FP32 recurrence for ``i = 0, ..., 15``,
             ``M_{i, :i} = -A_{i, :i} - A_{i, :i} @ M_{:i, :i}``, ``M_{i, i} = 1``.
           - ``'recursive_doubling'`` (default for non-``'ieee'`` precisions):
             Let ``N = -A_{bb}``. Starting from ``M_1 = I + N_0`` (2x2 blocks), double across
             ``2 -> 4 -> 8 -> 16`` via ``M_{k+1} = M_k + (M_k @ N_k) @ M_k`` using 6 ``tl.dot`` calls
             at ``dot_precision``, where ``N_k`` is the bottom-left ``2^{k-1} x 2^{k-1}`` sub-block of each
             ``2^k x 2^k`` block.
        2. Off-diagonal 16x16 block merge (``BT in {32, 64}``):
           Block forward substitution using ``tl.dot`` at ``dot_precision``,
           ``M_{ij} = -M_{ii} @ sum_{k=j}^{i-1} (A_{ik} @ M_{kj})`` for ``i > j``.

    Supported ``dot_precision`` modes (also configurable via ``FLA_TRIL_PRECISION``, default ``'ieee'``):
        - ``'ieee'``: Full FP32 IEEE 754 ``tl.dot`` (default).
        - ``'tf32x3'``: 3-pass TF32 emulation on NVIDIA Ampere+ Tensor Cores (FP32-level accuracy).
        - ``'bf16x3'``: 3-pass BF16 emulation on Triton >= 3.6 (NVIDIA Ampere+, AMD, and Intel backends).
        - ``'tf32'``: Single-pass TF32 on NVIDIA Ampere+ Tensor Cores (fastest, 10-bit mantissa).
        Modes unsupported by the active hardware or Triton version fall back to ``'ieee'``.

    Args:
        A (torch.Tensor):
            Strictly lower-triangular block tensor of shape ``[B, T, H, BT]``, with ``BT in {16, 32, 64}``.
        cu_seqlens (torch.Tensor, Optional):
            Cumulative sequence lengths of shape ``[N + 1]`` for packed variable-length inputs. Default: `None`.
        chunk_indices (torch.LongTensor, Optional):
            Precomputed chunk indices for variable-length sequences. Default: `None`.
        output_dtype (torch.dtype, Optional):
            Output tensor dtype. If `None`, matches ``A.dtype``. Default: `torch.float`.
        dot_precision (str, Optional):
            FP32 ``tl.dot`` precision (``'ieee'``, ``'tf32'``, ``'tf32x3'``, or ``'bf16x3'``).
            If `None`, uses ``FLA_TRIL_PRECISION`` (default ``'ieee'``). Default: `None`.
        method (str, Optional):
            Diagonal 16x16 inversion algorithm (``'forward_substitution'`` or ``'recursive_doubling'``).
            If `None`, uses ``'forward_substitution'`` for ``'ieee'`` and ``'recursive_doubling'`` otherwise.
            Default: `None`.
        use_graph (bool, Optional):
            Whether ``chunk_indices`` is a fixed-shape table whose sentinel rows the kernels skip. Default: `False`.

    Returns:
        torch.Tensor:
            ``(I + A)^{-1}`` with the same shape as ``A`` and dtype ``output_dtype``.
    """
    assert A.shape[-1] in [16, 32, 64]
    output_dtype = A.dtype if output_dtype is None else output_dtype

    dot_precision = FLA_TRIL_PRECISION if dot_precision is None else dot_precision
    if dot_precision not in TRIL_PRECISIONS:
        raise ValueError(f"dot_precision must be one of {TRIL_PRECISIONS}, got {dot_precision!r}")
    if (
        (dot_precision in ('tf32', 'tf32x3') and not IS_TF32_SUPPORTED)
        or (dot_precision == 'bf16x3' and not IS_BF16X3_SUPPORTED)
    ):
        dot_precision = 'ieee'

    if method is None:
        method = 'forward_substitution' if dot_precision == 'ieee' else 'recursive_doubling'
    elif method not in TRIL_METHODS:
        raise ValueError(f"method must be one of {TRIL_METHODS}, got {method!r}")

    B, T, H, BT = A.shape
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)

    Ai = torch.zeros_like(A, dtype=output_dtype)
    if BT == 16:
        merge_fn = solve_tril_16x16_kernel
    elif BT == 32:
        merge_fn = merge_16x16_to_32x32_inverse_kernel
    elif BT == 64:
        merge_fn = merge_16x16_to_64x64_inverse_kernel

    merge_fn[NT, B * H](
        A=A,
        Ai=Ai,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        BT=BT,
        USE_TMA=IS_TMA_SUPPORTED,
        DOT_PRECISION=dot_precision,
        METHOD=method,
        USE_GRAPH=use_graph,
    )
    return Ai
