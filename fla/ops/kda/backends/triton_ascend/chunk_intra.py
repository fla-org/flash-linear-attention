# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""KDA chunk intra kernels for triton-ascend on Ascend NPU."""

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.backends.triton_ascend.chunk_delta_h import _pad_head_dim, mload, mstore, time_axis_needs_mask
from fla.ops.kda.backends.triton_ascend import chunk_fwd_wy
from fla.ops.kda.backends.triton_ascend.chunk_fwd_wy import chunk_kda_fwd_wy_npu as _chunk_kda_fwd_wy_npu
from fla.ops.kda.chunk_bwd_intra import chunk_kda_bwd_intra
from fla.ops.kda.chunk_fwd_intra import chunk_kda_fwd_intra, chunk_kda_fwd_intra_token_parallel
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.graph import get_static_buffer
from fla.ops.utils.index import ensure_cu_seqlens_cpu, partition_chunk_indices_full_tail
from fla.ops.utils.op import exp2
from fla.utils import ascend_compile_kwargs, ascend_disable_dynamiccv, autotune_cache_kwargs, input_guard
from fla.utils.ascend_ub_manager import (
    ASCEND_MAX_GRID_DIM,
    compute_row_tile_block_size,
    get_npu_properties,
    get_ub_manager,
    max_grid_axis_chunks,
)


@triton.jit
def dma_rows(ptr, origin, rows, stride, MASK_DMA: tl.constexpr):
    """Token-axis offset.

    Aligned tiles add the int64 origin to the pointer first and keep ``rows``
    int32, so Ascend emits one block DMA. An int64 row vector scalarizes it.
    Masked tiles keep a single offset so the tail predicate still matches.
    """
    if MASK_DMA:
        return ptr + origin * stride + rows * stride
    return (ptr + origin * stride) + rows * stride


SUB_CHUNK_SIZE = 32
NUM_WARPS_SUB = 2
NUM_WARPS_INTER = 2
_BC = 32


def _gate_shift(lower_bound: float | None, bc: int) -> float:
    """Per-step log gate assumed by the fixed anchor.

    BC=16 is calibrated at 2 nats/step. A 32-wide block has to assume the
    safe floor of -5 when the caller does not forward ``lower_bound``:
    a saturated gate otherwise overflows ``exp2``. The anchor is still the
    first gate minus this shift, so it does not read a future token.
    """
    if lower_bound is not None:
        step = -lower_bound
    elif bc >= 32:
        step = 5.0
    else:
        step = 2.0
    return step * RCP_LN2


# live-tile count scales with NC: BC=32/NC=2 holds half the tiles of the stock
# BC=16/NC=4 layout (one rhs pair + q/k/g rows instead of three pairs), so the
# stock 14.0 budget halves to 7.0 while keeping BK at 128.
INTER_MEM_MULT = 7.0
SAFETY_MARGIN = 0.80
FALLBACK_BK = 16
MAX_INTER_BK = 128
# limit programs per launch to stay within Ascend AICore task time.
KDA_LAUNCH_BLOCK_BUDGET = 4096


# disable auto-multi-buffer and AutoBlockify on the fused inter launch
INTER_COMPILE_KWARGS = ascend_compile_kwargs(blacklist_auto_blockify=True)


def _aligned_tile_mask(
    T: int,
    BT: int,
    K: int,
    BK: int,
    cu_seqlens: torch.LongTensor | None,
) -> bool:
    """Keep the DMA predicate unless every launched tile sits inside T and K."""
    if time_axis_needs_mask(T, BT, cu_seqlens):
        return True
    return K % BK != 0


@cache
def _get_inter_bk(K: int, *, ub_capacity_bits: int) -> int:
    # the budget keys the cache; the shared helper owns the resource calculation.
    return compute_row_tile_block_size(
        row_dim=SUB_CHUNK_SIZE,
        fixed_dim=K,
        memory_multiplier=INTER_MEM_MULT,
        tiling_row=False,
        safety_margin=SAFETY_MARGIN,
        fallback=FALLBACK_BK,
        min_block=16,
        max_block=min(MAX_INTER_BK, triton.next_power_of_2(K)),
    )


def get_inter_bk(K: int) -> int:
    return _get_inter_bk(K, ub_capacity_bits=get_ub_manager().ub_capacity_bits)


def _chunk_kda_fwd_wy(*args, **kwargs):
    return _chunk_kda_fwd_wy_npu(*args, **kwargs)


def _launch_full_tail_chunks(
    launcher,
    kernel,
    *,
    partitions: tuple[torch.Tensor | None, torch.Tensor | None] | None,
    nt: int,
    kernel_kwargs: dict,
    **launch_kwargs,
) -> None:
    """Keep launch tiling intact while specializing only proven full chunks."""
    if partitions is None:
        launcher(kernel, nt=nt, kernel_kwargs=kernel_kwargs, **launch_kwargs)
        return

    for indices, is_tail in zip(partitions, (False, True)):
        if indices is None or len(indices) == 0:
            continue
        kwargs = dict(kernel_kwargs)
        kwargs['chunk_indices'] = indices
        # Even full chunks need predicates for padded feature/subchunk tiles.
        kwargs['MASK_DMA'] = (
            is_tail
            or kwargs['BT'] % kwargs['BC'] != 0
            or kwargs.get('K', 1) % kwargs.get('BK', 1) != 0
        )
        launcher(kernel, nt=len(indices), kernel_kwargs=kwargs, **launch_kwargs)


def _launch_sub_chunk_kernel(
    kernel,
    *,
    nt: int,
    nc: int,
    bh_total: int,
    kernel_kwargs: dict,
) -> None:
    budget = KDA_LAUNCH_BLOCK_BUDGET
    kernel_kwargs.update(ascend_disable_dynamiccv())
    chunk_indices = kernel_kwargs.get('chunk_indices')
    cu_seqlens = kernel_kwargs.get('cu_seqlens')
    nt_step = nt if nt * nc * bh_total <= budget else max(1, budget // max(nc * bh_total, 1))
    for nt_off in range(0, nt, nt_step):
        nt_len = min(nt_step, nt - nt_off)
        if cu_seqlens is not None and chunk_indices is not None:
            kernel_kwargs['chunk_indices'] = chunk_indices[nt_off:nt_off + nt_len]
            kernel_kwargs['NT_OFFSET'] = 0
        else:
            kernel_kwargs['NT_OFFSET'] = nt_off
        nc_budget = max(1, budget // max(nt_len * bh_total, 1))
        max_nc = min(
            nc_budget,
            max_grid_axis_chunks(nc, nt_len * bh_total, max_grid=ASCEND_MAX_GRID_DIM),
        )
        for nc_off in range(0, nc, max_nc):
            nc_len = min(max_nc, nc - nc_off)
            kernel_kwargs['NC_OFFSET'] = nc_off
            bh_budget = max(1, budget // max(nt_len * nc_len, 1))
            max_bh = min(
                bh_budget,
                max_grid_axis_chunks(bh_total, nt_len * nc_len, max_grid=ASCEND_MAX_GRID_DIM),
            )
            for bh_off in range(0, bh_total, max_bh):
                bh_len = min(max_bh, bh_total - bh_off)
                kernel_kwargs['BH_OFFSET'] = bh_off
                kernel[(nt_len, nc_len, bh_len)](num_warps=NUM_WARPS_SUB, **kernel_kwargs)


def launch_sub_chunk_kernel(kernel, *, nt: int, nc: int, bh_total: int, kernel_kwargs: dict) -> None:
    _launch_sub_chunk_kernel(kernel, nt=nt, nc=nc, bh_total=bh_total, kernel_kwargs=kernel_kwargs)


def launch_inter_kernel(
    kernel,
    *,
    nt: int,
    bh_total: int,
    kernel_kwargs: dict,
) -> None:
    budget = KDA_LAUNCH_BLOCK_BUDGET
    chunk_indices = kernel_kwargs.get('chunk_indices')
    cu_seqlens = kernel_kwargs.get('cu_seqlens')
    nt_step = nt if nt * bh_total <= budget else max(1, min(nt, budget // max(bh_total, 1)))
    for nt_off in range(0, nt, nt_step):
        nt_len = min(nt_step, nt - nt_off)
        if cu_seqlens is not None and chunk_indices is not None:
            kernel_kwargs['chunk_indices'] = chunk_indices[nt_off:nt_off + nt_len]
            kernel_kwargs['NT_OFFSET'] = 0
        else:
            kernel_kwargs['NT_OFFSET'] = nt_off
        bh_budget = max(1, budget // max(nt_len, 1))
        max_bh = min(
            bh_budget,
            max_grid_axis_chunks(bh_total, nt_len, max_grid=ASCEND_MAX_GRID_DIM),
        )
        for bh_off in range(0, bh_total, max_bh):
            bh_len = min(max_bh, bh_total - bh_off)
            kernel_kwargs['BH_OFFSET'] = bh_off
            kernel[(nt_len, bh_len)](
                num_warps=NUM_WARPS_INTER,
                **kernel_kwargs,
                **INTER_COMPILE_KWARGS,
                **ascend_disable_dynamiccv(),
            )


@triton.jit(do_not_specialize=['T', 'NT_OFFSET', 'NC_OFFSET', 'BH_OFFSET'])
def chunk_kda_fwd_kernel_diag_solve_npu(
    Akkd,
    cu_seqlens,
    chunk_indices,
    T,
    HV: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    MASK_DMA: tl.constexpr,
    NT_OFFSET,
    NC_OFFSET,
    BH_OFFSET,
    USE_GRAPH: tl.constexpr = False,
):
    """Per-subchunk lower-triangular forward substitution into Akkd.

    Run before inter_solve so the fused inter kernel only merges off-diagonal
    blocks, keeping scalar BC loops off the large (NT, BH) grid.
    """
    i_t = tl.program_id(0) + NT_OFFSET
    i_i = tl.program_id(1) + NC_OFFSET
    i_bh = tl.program_id(2) + BH_OFFSET
    i_b, i_hv = i_bh // HV, i_bh % HV

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    i_ti = tl.cast(i_t, tl.int64) * BT + i_i * BC
    if i_ti >= T:
        return

    Akkd = Akkd + (bos * HV + i_hv) * BC
    o_i = tl.arange(0, BC)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    rows = tl.arange(0, BC)
    if MASK_DMA:
        m_t = (i_ti + rows) < T
    else:
        m_t = rows < BC
    o_i_2 = tl.arange(0, BC)
    m_i_2 = (o_i_2 >= 0) & (o_i_2 < BC)
    m_p_Akk = m_t[:, None] & m_i_2[None, :]
    p_Akk = dma_rows(Akkd, i_ti, rows[:, None], HV * BC, MASK_DMA) + o_i_2[None, :]
    b_Akk = mload(p_Akk, m_p_Akk, MASK_DMA).to(tl.float32)
    b_Ai = -tl.where(m_A, b_Akk, 0)
    for i in range(2, min(BC, T - i_ti)):
        b_a = -tl.load(Akkd + (i_ti + i).to(tl.int64) * HV * BC + o_i)
        b_a = tl.where(o_i < i, b_a, 0.)
        b_a += tl.sum(b_a[:, None] * b_Ai, 0)
        b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
    b_Ai += m_I
    mstore(p_Akk, b_Ai.to(Akkd.dtype.element_ty), m_p_Akk, MASK_DMA)


@triton.jit(do_not_specialize=['T', 'NT_OFFSET', 'NC_OFFSET', 'BH_OFFSET'])
def chunk_kda_fwd_kernel_intra_sub_chunk_npu(
    q,
    k,
    g,
    beta,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    MASK_DMA: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    NT_OFFSET,
    NC_OFFSET,
    BH_OFFSET,
    USE_GRAPH: tl.constexpr = False,
):
    i_t = tl.program_id(0) + NT_OFFSET
    i_i = tl.program_id(1) + NC_OFFSET
    i_bh = tl.program_id(2) + BH_OFFSET
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    i_ti = tl.cast(i_t, tl.int64) * BT + i_i * BC
    if i_ti >= T:
        return

    rows = tl.arange(0, BC)
    if MASK_DMA:
        m_c = (i_ti + rows) < T
    else:
        m_c = rows < BC
    m_t = m_c

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    g = g + (bos * HV + i_hv) * K
    beta = beta + (bos * HV + i_hv)
    Aqk = Aqk + (bos * HV + i_hv) * BT
    Akk = Akk + (bos * HV + i_hv) * BC

    o_i_2 = tl.arange(0, BK)
    m_i_2 = (o_i_2 >= 0) & (o_i_2 < K)
    m_p_q = m_t[:, None] & m_i_2[None, :]
    p_q = dma_rows(q, i_ti, rows[:, None], H * K, MASK_DMA) + o_i_2[None, :]
    p_k = dma_rows(k, i_ti, rows[:, None], H * K, MASK_DMA) + o_i_2[None, :]
    p_g = dma_rows(g, i_ti, rows[:, None], HV * K, MASK_DMA) + o_i_2[None, :]

    p_beta = dma_rows(beta, i_ti, rows, HV, MASK_DMA)

    b_q = mload(p_q, m_p_q, MASK_DMA)
    b_k = mload(p_k, m_p_q, MASK_DMA)
    b_g = mload(p_g, m_p_q, MASK_DMA)
    b_beta = mload(p_beta, m_t, MASK_DMA)

    # First gate of the tile, shifted toward the block center. Matches bwd.
    p_gn = g + i_ti * HV * K + tl.arange(0, BK)
    b_gn = mload(p_gn, tl.arange(0, BK) < K, MASK_DMA)
    b_gn = b_gn[None, :] - 0.5 * (BC - 1) * GATE_SHIFT

    b_gm = (b_g - b_gn).to(tl.float32)

    b_gq = tl.where(m_c[:, None], exp2(b_gm), 0.)
    b_gk = tl.where(m_c[:, None], exp2(-b_gm), 0.)

    b_kgt = tl.trans(b_k * b_gk)

    b_Aqk = tl.dot(b_q * b_gq, b_kgt, allow_tf32=False) * scale
    b_Akk = tl.dot(b_k * b_gq, b_kgt, allow_tf32=False) * b_beta[:, None]

    o_i = tl.arange(0, BC)
    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk, 0.0)

    o_t_2 = i_i * BC + tl.arange(0, BC)
    m_t_2 = (o_t_2 >= 0) & (o_t_2 < BT)
    m_p_Aqk = m_t[:, None] & m_t_2[None, :]
    p_Aqk = dma_rows(Aqk, i_ti, rows[:, None], HV * BT, MASK_DMA) + o_t_2[None, :]
    o_i_3 = tl.arange(0, BC)
    m_i_3 = (o_i_3 >= 0) & (o_i_3 < BC)
    m_p_Akk = m_t[:, None] & m_i_3[None, :]
    p_Akk = dma_rows(Akk, i_ti, rows[:, None], HV * BC, MASK_DMA) + o_i_3[None, :]
    mstore(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), m_p_Aqk, MASK_DMA)
    mstore(p_Akk, b_Akk.to(Akk.dtype.element_ty), m_p_Akk, MASK_DMA)


@triton.jit(do_not_specialize=['T', 'NT_OFFSET', 'BH_OFFSET'])
def chunk_kda_fwd_kernel_inter_solve_npu(
    q,
    k,
    g,
    beta,
    Aqk,
    Akkd,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    NC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    MASK_DMA: tl.constexpr,
    NT_OFFSET,
    BH_OFFSET,
    USE_GRAPH: tl.constexpr = False,
    PACKED_MATRICES: tl.constexpr = False,
):
    # Diagonal Akkd blocks are inverted by diag_solve before this kernel.
    i_t = tl.program_id(0) + NT_OFFSET
    i_bh = tl.program_id(1) + BH_OFFSET
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    if tl.cast(i_t, tl.int64) * BT >= T:
        return

    i_tc0 = tl.cast(i_t, tl.int64) * BT
    i_tc1 = tl.cast(i_t, tl.int64) * BT + BC
    i_tc2 = tl.cast(i_t, tl.int64) * BT + 2 * BC
    i_tc3 = tl.cast(i_t, tl.int64) * BT + 3 * BC

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT
    Akkd += (bos * HV + i_hv) * BC

    o_i = tl.arange(0, BC)
    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T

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

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_k2 = m_k[None, :]

        b_k0 = mload(dma_rows(k, i_tc0, o_i[:, None], H * K, MASK_DMA) + o_k[None, :],
                     m_tc0[:, None] & m_k2, MASK_DMA).to(tl.float32)
        b_g0 = mload(dma_rows(g, i_tc0, o_i[:, None], HV * K, MASK_DMA) + o_k[None, :],
                     m_tc0[:, None] & m_k2, MASK_DMA).to(tl.float32)

        p_q1 = q + tl.cast(i_tc1, tl.int64) * (H * K)
        p_k1 = k + tl.cast(i_tc1, tl.int64) * (H * K)
        p_g1 = g + tl.cast(i_tc1, tl.int64) * (HV * K)
        b_q1 = mload(p_q1 + o_i[:, None] * (H * K) + o_k[None, :], m_tc1[:, None] & m_k2, MASK_DMA).to(tl.float32)
        b_k1 = mload(p_k1 + o_i[:, None] * (H * K) + o_k[None, :], m_tc1[:, None] & m_k2, MASK_DMA).to(tl.float32)
        b_g1 = mload(p_g1 + o_i[:, None] * (HV * K) + o_k[None, :], m_tc1[:, None] & m_k2, MASK_DMA).to(tl.float32)
        b_gn1 = mload(g + i_tc1.to(tl.int64) * HV * K + o_k, m_k & (i_tc1 < T), MASK_DMA).to(tl.float32)
        b_gqn = tl.where(m_tc1[:, None], exp2(b_g1 - b_gn1[None, :]), 0)
        b_kgt = tl.trans(b_k0 * exp2(b_gn1[None, :] - b_g0))
        b_Aqk10 = tl.dot(b_q1 * b_gqn, b_kgt, b_Aqk10, allow_tf32=False)
        b_Akk10 = tl.dot(b_k1 * b_gqn, b_kgt, b_Akk10, allow_tf32=False)

        if NC >= 3:
            p_q2 = q + tl.cast(i_tc2, tl.int64) * (H * K)
            p_k2 = k + tl.cast(i_tc2, tl.int64) * (H * K)
            p_g2 = g + tl.cast(i_tc2, tl.int64) * (HV * K)
            b_q2 = mload(p_q2 + o_i[:, None] * (H * K) + o_k[None, :], m_tc2[:, None] & m_k2, MASK_DMA).to(tl.float32)
            b_k2 = mload(p_k2 + o_i[:, None] * (H * K) + o_k[None, :], m_tc2[:, None] & m_k2, MASK_DMA).to(tl.float32)
            b_g2 = mload(p_g2 + o_i[:, None] * (HV * K) + o_k[None, :], m_tc2[:, None] & m_k2, MASK_DMA).to(tl.float32)
            b_gn2 = mload(g + i_tc2.to(tl.int64) * HV * K + o_k, m_k & (i_tc2 < T), MASK_DMA).to(tl.float32)
            b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0)
            b_qg2 = b_q2 * b_gqn2
            b_kg2 = b_k2 * b_gqn2
            b_kgt = tl.trans(b_k0 * exp2(b_gn2[None, :] - b_g0))
            b_Aqk20 = tl.dot(b_qg2, b_kgt, b_Aqk20, allow_tf32=False)
            b_Akk20 = tl.dot(b_kg2, b_kgt, b_Akk20, allow_tf32=False)
            b_kgt = tl.trans(b_k1 * exp2(b_gn2[None, :] - b_g1))
            b_Aqk21 = tl.dot(b_qg2, b_kgt, b_Aqk21, allow_tf32=False)
            b_Akk21 = tl.dot(b_kg2, b_kgt, b_Akk21, allow_tf32=False)

            if NC >= 4:
                p_q3 = q + tl.cast(i_tc3, tl.int64) * (H * K)
                p_k3 = k + tl.cast(i_tc3, tl.int64) * (H * K)
                p_g3 = g + tl.cast(i_tc3, tl.int64) * (HV * K)
                b_q3 = mload(p_q3 + o_i[:, None] * (H * K) + o_k[None, :],
                             m_tc3[:, None] & m_k2, MASK_DMA).to(tl.float32)
                b_k3 = mload(p_k3 + o_i[:, None] * (H * K) + o_k[None, :],
                             m_tc3[:, None] & m_k2, MASK_DMA).to(tl.float32)
                b_g3 = mload(p_g3 + o_i[:, None] * (HV * K) + o_k[None, :],
                             m_tc3[:, None] & m_k2, MASK_DMA).to(tl.float32)
                b_gn3 = mload(g + i_tc3.to(tl.int64) * HV * K + o_k, m_k & (i_tc3 < T), MASK_DMA).to(tl.float32)
                b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0)
                b_qg3 = b_q3 * b_gqn3
                b_kg3 = b_k3 * b_gqn3
                b_kgt = tl.trans(b_k0 * exp2(b_gn3[None, :] - b_g0))
                b_Aqk30 = tl.dot(b_qg3, b_kgt, b_Aqk30, allow_tf32=False)
                b_Akk30 = tl.dot(b_kg3, b_kgt, b_Akk30, allow_tf32=False)
                b_kgt = tl.trans(b_k1 * exp2(b_gn3[None, :] - b_g1))
                b_Aqk31 = tl.dot(b_qg3, b_kgt, b_Aqk31, allow_tf32=False)
                b_Akk31 = tl.dot(b_kg3, b_kgt, b_Akk31, allow_tf32=False)
                b_kgt = tl.trans(b_k2 * exp2(b_gn3[None, :] - b_g2))
                b_Aqk32 = tl.dot(b_qg3, b_kgt, b_Aqk32, allow_tf32=False)
                b_Akk32 = tl.dot(b_kg3, b_kgt, b_Akk32, allow_tf32=False)

    p_Aqk1 = dma_rows(Aqk, i_tc1, o_i[:, None], HV * BT, MASK_DMA)
    mstore(p_Aqk1 + o_i[None, :], (b_Aqk10 * scale).to(Aqk.dtype.element_ty), m_tc1[:, None], MASK_DMA)

    b_b1 = mload(beta + (bos * HV + i_hv) + tl.cast(i_tc1, tl.int64) * HV + o_i * HV, m_tc1, MASK_DMA).to(tl.float32)
    b_Akk10 = b_Akk10 * b_b1[:, None]
    if NC >= 3:
        p_Aqk2 = dma_rows(Aqk, i_tc2, o_i[:, None], HV * BT, MASK_DMA)
        mstore(p_Aqk2 + o_i[None, :], (b_Aqk20 * scale).to(Aqk.dtype.element_ty), m_tc2[:, None], MASK_DMA)
        mstore(p_Aqk2 + BC + o_i[None, :], (b_Aqk21 * scale).to(Aqk.dtype.element_ty), m_tc2[:, None], MASK_DMA)

        b_b2 = mload(beta + (bos * HV + i_hv) + tl.cast(i_tc2, tl.int64)
                     * HV + o_i * HV, m_tc2, MASK_DMA).to(tl.float32)
        b_Akk20 = b_Akk20 * b_b2[:, None]
        b_Akk21 = b_Akk21 * b_b2[:, None]
    if NC >= 4:
        p_Aqk3 = dma_rows(Aqk, i_tc3, o_i[:, None], HV * BT, MASK_DMA)
        mstore(p_Aqk3 + o_i[None, :], (b_Aqk30 * scale).to(Aqk.dtype.element_ty), m_tc3[:, None], MASK_DMA)
        mstore(p_Aqk3 + BC + o_i[None, :], (b_Aqk31 * scale).to(Aqk.dtype.element_ty), m_tc3[:, None], MASK_DMA)
        mstore(p_Aqk3 + 2 * BC + o_i[None, :], (b_Aqk32 * scale).to(Aqk.dtype.element_ty), m_tc3[:, None], MASK_DMA)

        b_b3 = mload(beta + (bos * HV + i_hv) + tl.cast(i_tc3, tl.int64)
                     * HV + o_i * HV, m_tc3, MASK_DMA).to(tl.float32)
        b_Akk30 = b_Akk30 * b_b3[:, None]
        b_Akk31 = b_Akk31 * b_b3[:, None]
        b_Akk32 = b_Akk32 * b_b3[:, None]

    p_Akkd0 = dma_rows(Akkd, i_tc0, o_i[:, None], HV * BC, MASK_DMA)
    p_Akkd1 = dma_rows(Akkd, i_tc1, o_i[:, None], HV * BC, MASK_DMA)
    b_Ai00 = mload(p_Akkd0 + o_i[None, :], m_tc0[:, None], MASK_DMA).to(tl.float32)
    b_Ai11 = mload(p_Akkd1 + o_i[None, :], m_tc1[:, None], MASK_DMA).to(tl.float32)
    if NC >= 3:
        p_Akkd2 = dma_rows(Akkd, i_tc2, o_i[:, None], HV * BC, MASK_DMA)
        b_Ai22 = mload(p_Akkd2 + o_i[None, :], m_tc2[:, None], MASK_DMA).to(tl.float32)
    if NC >= 4:
        p_Akkd3 = dma_rows(Akkd, i_tc3, o_i[:, None], HV * BC, MASK_DMA)
        b_Ai33 = mload(p_Akkd3 + o_i[None, :], m_tc3[:, None], MASK_DMA).to(tl.float32)

    b_Ai10 = -tl.dot(
        tl.dot(b_Ai11, b_Akk10, allow_tf32=False),
        b_Ai00,
        allow_tf32=False,
    )

    if NC >= 3:
        b_Ai21 = -tl.dot(
            tl.dot(b_Ai22, b_Akk21, allow_tf32=False),
            b_Ai11,
            allow_tf32=False,
        )
        b_Ai20 = -tl.dot(
            b_Ai22,
            tl.dot(b_Akk20, b_Ai00, allow_tf32=False) +
            tl.dot(b_Akk21, b_Ai10, allow_tf32=False),
            allow_tf32=False,
        )
    if NC >= 4:
        b_Ai32 = -tl.dot(
            tl.dot(b_Ai33, b_Akk32, allow_tf32=False),
            b_Ai22,
            allow_tf32=False,
        )
        b_Ai31 = -tl.dot(
            b_Ai33,
            tl.dot(b_Akk31, b_Ai11, allow_tf32=False) +
            tl.dot(b_Akk32, b_Ai21, allow_tf32=False),
            allow_tf32=False,
        )
        b_Ai30 = -tl.dot(
            b_Ai33,
            tl.dot(b_Akk30, b_Ai00, allow_tf32=False) +
            tl.dot(b_Akk31, b_Ai10, allow_tf32=False) +
            tl.dot(b_Akk32, b_Ai20, allow_tf32=False),
            allow_tf32=False,
        )

    if PACKED_MATRICES:
        tl.static_assert(NC == 2)
        # Each program owns both diagonal tiles. The earlier kernel wrote Aqk
        # there, so preserve its diagonal and put the transposed unit solve above it.
        p_Aqk0 = dma_rows(Aqk, i_tc0, o_i[:, None], HV * BT, MASK_DMA)
        p_00 = p_Aqk0 + o_i[None, :]
        p_11 = p_Aqk1 + BC + o_i[None, :]
        b_q00 = mload(p_00, m_tc0[:, None], MASK_DMA)
        b_q11 = mload(p_11, m_tc1[:, None], MASK_DMA)
        upper = o_i[:, None] < o_i[None, :]
        b_p00 = tl.where(upper, tl.trans(b_Ai00), b_q00.to(tl.float32))
        b_p11 = tl.where(upper, tl.trans(b_Ai11), b_q11.to(tl.float32))
        # Invalid columns of the last partial tile must stay zero.
        b_p01 = tl.where(m_tc1[None, :], tl.trans(b_Ai10), 0.)
        mstore(p_00, b_p00.to(Aqk.dtype.element_ty), m_tc0[:, None], MASK_DMA)
        mstore(p_11, b_p11.to(Aqk.dtype.element_ty), m_tc1[:, None], MASK_DMA)
        mstore(p_Aqk0 + BC + o_i[None, :], b_p01.to(Aqk.dtype.element_ty), m_tc0[:, None], MASK_DMA)
    else:
        p_Akk0 = dma_rows(Akk, i_tc0, o_i[:, None], HV * BT, MASK_DMA)
        p_Akk1 = dma_rows(Akk, i_tc1, o_i[:, None], HV * BT, MASK_DMA)
        p_Akk2 = dma_rows(Akk, i_tc2, o_i[:, None], HV * BT, MASK_DMA)
        p_Akk3 = dma_rows(Akk, i_tc3, o_i[:, None], HV * BT, MASK_DMA)

        mstore(p_Akk0 + o_i[None, :], b_Ai00.to(Akk.dtype.element_ty), m_tc0[:, None], MASK_DMA)
        mstore(p_Akk1 + o_i[None, :], b_Ai10.to(Akk.dtype.element_ty), m_tc1[:, None], MASK_DMA)
        mstore(p_Akk1 + BC + o_i[None, :], b_Ai11.to(Akk.dtype.element_ty), m_tc1[:, None], MASK_DMA)
        if NC >= 3:
            mstore(p_Akk2 + o_i[None, :], b_Ai20.to(Akk.dtype.element_ty), m_tc2[:, None], MASK_DMA)
            mstore(p_Akk2 + BC + o_i[None, :], b_Ai21.to(Akk.dtype.element_ty), m_tc2[:, None], MASK_DMA)
            mstore(p_Akk2 + 2 * BC + o_i[None, :], b_Ai22.to(Akk.dtype.element_ty), m_tc2[:, None], MASK_DMA)
        if NC >= 4:
            mstore(p_Akk3 + o_i[None, :], b_Ai30.to(Akk.dtype.element_ty), m_tc3[:, None], MASK_DMA)
            mstore(p_Akk3 + BC + o_i[None, :], b_Ai31.to(Akk.dtype.element_ty), m_tc3[:, None], MASK_DMA)
            mstore(p_Akk3 + 2 * BC + o_i[None, :], b_Ai32.to(Akk.dtype.element_ty), m_tc3[:, None], MASK_DMA)
            mstore(p_Akk3 + 3 * BC + o_i[None, :], b_Ai33.to(Akk.dtype.element_ty), m_tc3[:, None], MASK_DMA)


@input_guard
def _chunk_kda_fwd_matrices(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_graph: bool = False,
    packed_matrices: bool = False,
):
    B, T, H, K, HV = *k.shape, gk.shape[2]
    BT = chunk_size
    if BT not in (32, 64):
        raise ValueError(f"KDA intra chunk kernel only supports chunk_size 32 or 64, got {BT}.")
    # BC=32 tiles need NC>=2 (chunk_size 32 keeps BC=16).
    # BC=32 tile envelope: sub BK is next_pow2(K), and [32, 512] sub tiles exceed the
    # UB budget (compile failure) - keep stock BC=16 for K > 256.
    # safe_gate uses the same tile. The anchor stays the first gate plus a fixed
    # shift, so a wider block does not read a future gate. At lower_bound=-5 the
    # half-span is about 2^112; both scale vectors stay finite in fp32, and the
    # upper triangle is masked after the dot.
    BC = _BC if (BT >= 64 and K <= 256) else 16
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    is_varlen = cu_seqlens is not None
    partitions = None
    if is_varlen and not use_graph:
        # Both helpers cache the host metadata; graph capture keeps device indices.
        partitions = partition_chunk_indices_full_tail(
            chunk_indices, ensure_cu_seqlens_cpu(cu_seqlens), BT,
        )

    Aqk = torch.zeros(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Akk = Aqk if packed_matrices else torch.zeros(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Akkd = torch.zeros(B, T, HV, BC, device=k.device, dtype=torch.float32)

    if safe_gate:
        # the UB model for sub tiles is never binding for K<=128 (returns next_pow2(K)
        # unchanged); for K>128 it would shrink BK to 128 and change the Akkd accumulation
        # path (fp16 varlen tolerance) - so pin the stock next_pow2 for all K.
        sub_bk = triton.next_power_of_2(K)
        _launch_full_tail_chunks(
            _launch_sub_chunk_kernel,
            chunk_kda_fwd_kernel_intra_sub_chunk_npu,
            partitions=partitions,
            nt=NT,
            nc=NC,
            bh_total=B * HV,
            kernel_kwargs=dict(
                q=q,
                k=k,
                g=gk,
                beta=beta,
                Aqk=Aqk,
                Akk=Akkd,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                T=T,
                H=H,
                HV=HV,
                K=K,
                BT=BT,
                BC=BC,
                BK=sub_bk,
                GATE_SHIFT=_gate_shift(lower_bound, BC),
                IS_VARLEN=is_varlen,
                MASK_DMA=_aligned_tile_mask(T, BT, K, sub_bk, cu_seqlens),
                USE_GRAPH=use_graph,
                NT_OFFSET=0,
                NC_OFFSET=0,
                BH_OFFSET=0,
            ),
        )
    else:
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

    # Invert diagonal Akkd blocks first; inter then only merges off-diagonals.
    _launch_full_tail_chunks(
        _launch_sub_chunk_kernel,
        chunk_kda_fwd_kernel_diag_solve_npu,
        partitions=partitions,
        nt=NT,
        nc=NC,
        bh_total=B * HV,
        kernel_kwargs=dict(
            Akkd=Akkd,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            HV=HV,
            BT=BT,
            BC=BC,
            IS_VARLEN=is_varlen,
            MASK_DMA=time_axis_needs_mask(T, BT, cu_seqlens),
            USE_GRAPH=use_graph,
            NT_OFFSET=0,
            NC_OFFSET=0,
            BH_OFFSET=0,
        ),
    )

    inter_bk = get_inter_bk(K)
    _launch_full_tail_chunks(
        launch_inter_kernel,
        chunk_kda_fwd_kernel_inter_solve_npu,
        partitions=partitions,
        nt=NT,
        bh_total=B * HV,
        kernel_kwargs=dict(
            q=q,
            k=k,
            g=gk,
            beta=beta,
            Aqk=Aqk,
            Akkd=Akkd,
            Akk=Akk,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            BC=BC,
            NC=NC,
            BK=inter_bk,
            PACKED_MATRICES=packed_matrices,
            IS_VARLEN=is_varlen,
            MASK_DMA=_aligned_tile_mask(T, BT, K, inter_bk, cu_seqlens),
            USE_GRAPH=use_graph,
            NT_OFFSET=0,
            BH_OFFSET=0,
        ),
    )
    return Aqk, Akk


@triton.jit(do_not_specialize=['B', 'T', 'NT_TOTAL', 'UB_CAPACITY'])
def chunk_kda_bwd_kernel_intra_npu(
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
    K_OUT: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    MASK_DMA: tl.constexpr,
    FULL_TIME: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    NT_TOTAL,
    UB_CAPACITY,
    USE_GRAPH: tl.constexpr = False,
    LOOP_UNROLL: tl.constexpr = 1,
):
    NC = tl.cdiv(BT, BC)
    i_core = tl.program_id(0)
    num_core = tl.num_programs(0)
    # widen before multiplying; the task decomposition stays in int64 end to end
    task_num = tl.cast(NT_TOTAL, tl.int64) * NC * B * HV
    BH_TOTAL = B * HV
    for i_task in tl.range(i_core, task_num, num_core):
        i_bh = i_task % BH_TOTAL
        i_tc = i_task // BH_TOTAL
        i_t = i_tc % NT_TOTAL
        i_i0 = i_tc // NT_TOTAL
        i_b, i_hv = i_bh // HV, i_bh % HV
        i_h = i_hv // (HV // H)

        m_valid = True
        if cu_seqlens is not None:
            i_n, i_t = tl.load(chunk_indices + i_t * 2), tl.load(chunk_indices + i_t * 2 + 1)
            if USE_GRAPH:
                # graph padding uses [-1, 0]; exclude it before sequence-dependent memory accesses.
                m_valid = i_n >= 0
        # skip only this task: returning would drop later valid tasks assigned to this core.
        if m_valid:
            if cu_seqlens is not None:
                # int64 guarantees: cu_seqlens may arrive as int32 and chunk_indices
                # follows its dtype, but the global offsets must stay 64-bit
                bos, eos = tl.cast(tl.load(cu_seqlens + i_n), tl.int64), tl.cast(tl.load(cu_seqlens + i_n + 1), tl.int64)
            else:
                bos = tl.cast(i_b, tl.int64) * T
                eos = bos + T
            # T is a loop-carried arg (int32); the reassignment must keep its type.
            T = tl.cast(eos - bos, tl.int32)

            # rebind pointers per task (ptr-arg += inside the task loop would both
            # accumulate offsets across tasks and break loop-carried typecheck)
            o_h = (bos * H + i_h) * K
            o_hv = bos * HV + i_hv
            p_q = q + o_h
            p_k = k + o_h
            p_g = g + o_hv * K
            p_beta = beta + o_hv
            p_dAqk = dAqk + o_hv * BT
            p_dAkk = dAkk + o_hv * BT
            p_dq = dq + o_hv * K
            p_dq2 = dq2 + o_hv * K_OUT
            p_dk = dk + o_hv * K
            p_dk2 = dk2 + o_hv * K_OUT
            p_dg = dg + o_hv * K
            p_dg2 = dg2 + o_hv * K_OUT
            p_db = db + o_hv

            o_k = tl.arange(0, BK)
            o_i = tl.arange(0, BC)
            m_k = o_k < K
            if FULL_TIME:
                NC_LOC = NC
            else:
                NC_LOC = min(NC, tl.cdiv(T - tl.cast(i_t, tl.int64) * BT, BC))
            i_i = i_i0
            if i_i0 < NC_LOC:
                i_ti = tl.cast(i_t, tl.int64) * BT + i_i * BC
                m_row = (i_ti + o_i) < T
                m_ik = m_row[:, None] & m_k[None, :]
                o_row = i_i * BC + o_i

                b_g = mload(dma_rows(p_g, i_ti, o_i[:, None], HV * K, MASK_DMA) + o_k[None, :], m_ik, MASK_DMA).to(tl.float32)
                b_b = mload(p_beta + i_ti * HV + o_i * HV, m_row, MASK_DMA)
                b_q = mload(dma_rows(p_q, i_ti, o_i[:, None], H * K, MASK_DMA) + o_k[None, :], m_ik, MASK_DMA)
                b_k = mload(dma_rows(p_k, i_ti, o_i[:, None], H * K, MASK_DMA) + o_k[None, :], m_ik, MASK_DMA)

                b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
                b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

                # ---- inter blocks (j < i) ----
                if i_i > 0:
                    b_gn = mload(p_g + i_ti * HV * K + o_k, m_k, MASK_DMA).to(tl.float32)[None, :]
                    for i_j in range(0, i_i):
                        i_tj = tl.cast(i_t, tl.int64) * BT + i_j * BC
                        m_rowj = (i_tj + o_i) < T
                        m_ikj = m_rowj[:, None] & m_k[None, :]
                        b_kj = mload(dma_rows(p_k, i_tj, o_i[:, None], H * K, MASK_DMA) + o_k[None, :], m_ikj, MASK_DMA)
                        b_gkj = mload(dma_rows(p_g, i_tj, o_i[:, None], HV * K, MASK_DMA) + o_k[None, :], m_ikj, MASK_DMA)
                        b_kg = b_kj * exp2(b_gn - b_gkj.to(tl.float32))
                        m_ij = m_row[:, None] & ((i_j * BC + o_i)[None, :] < BT)
                        b_dAqk = mload(dma_rows(p_dAqk, i_ti, o_i[:, None], HV * BT, MASK_DMA) +
                                       (i_j * BC + o_i)[None, :], m_ij, MASK_DMA)
                        b_dAkk = mload(dma_rows(p_dAkk, i_ti, o_i[:, None], HV * BT, MASK_DMA) +
                                       (i_j * BC + o_i)[None, :], m_ij, MASK_DMA)
                        b_kg = b_kg.to(tl.float32)
                        b_dq2 = tl.dot(b_dAqk.to(tl.float32), b_kg, b_dq2, allow_tf32=False)
                        b_dk2 = tl.dot(b_dAkk.to(tl.float32), b_kg, b_dk2, allow_tf32=False)
                    b_gqn = exp2(b_g - b_gn)
                    b_dq2 *= b_gqn
                    b_dk2 *= b_gqn

                # query-side diagonal. Same anchor as the forward kernel.
                # dA @ (k * exp2(anchor - g)) * exp2(g - anchor).
                if SAFE_GATE:
                    b_gm = mload(p_g + i_ti * HV * K + o_k, m_k, MASK_DMA).to(tl.float32)[None, :]
                    b_gm = b_gm - 0.5 * (BC - 1) * GATE_SHIFT
                    col = i_i * BC + o_i
                    m_diag = m_row[:, None] & (col[None, :] < BT)
                    if MASK_DMA:
                        m_diag = m_diag & m_row[None, :]
                    b_dAqk_d = mload(
                        dma_rows(p_dAqk, i_ti, o_i[:, None], HV * BT, MASK_DMA) + col[None, :],
                        m_diag, MASK_DMA,
                    ).to(tl.float32)
                    b_dAkk_d = mload(
                        dma_rows(p_dAkk, i_ti, o_i[:, None], HV * BT, MASK_DMA) + col[None, :],
                        m_diag, MASK_DMA,
                    ).to(tl.float32)
                    m_i = (o_i[:, None] > o_i[None, :]) & m_row[:, None]
                    if MASK_DMA:
                        m_i = m_i & m_row[None, :]
                    b_dAqk_d = tl.where(m_i, b_dAqk_d, 0.)
                    b_dAkk_d = tl.where(m_i, b_dAkk_d, 0.)
                    b_gd = tl.where(m_row[:, None], b_g - b_gm, 0.)
                    b_gk = tl.where(m_row[:, None], exp2(-b_gd), 0.)
                    b_gq = tl.where(m_row[:, None], exp2(b_gd), 0.)
                    b_k_exp = b_k.to(tl.float32) * b_gk
                    b_dq2 += tl.dot(b_dAqk_d, b_k_exp, allow_tf32=False) * b_gq
                    b_dk2 += tl.dot(b_dAkk_d, b_k_exp, allow_tf32=False) * b_gq
                else:
                    # pairwise per-column diag for unbounded (non-safe) gates
                    o_dA_c = i_ti * (HV * BT) + o_i * (HV * BT) + i_i * BC
                    for j in tl.range(0, min(BC, T - tl.cast(i_t, tl.int64) * BT - i_i * BC), loop_unroll_factor=LOOP_UNROLL):
                        b_dAqk_j = mload(p_dAqk + o_dA_c + j, m_row, MASK_DMA)
                        b_dAkk_j = mload(p_dAkk + o_dA_c + j, m_row, MASK_DMA)
                        b_kj = mload(p_k + i_ti * (H * K) + j * (H * K) + o_k, m_k, MASK_DMA).to(tl.float32)
                        b_gkj = mload(p_g + i_ti * (HV * K) + j * (HV * K) + o_k, m_k, MASK_DMA).to(tl.float32)
                        # Keep both strict triangles in this form so Triton-Ascend can lower them to range slices.
                        m_i = o_i[:, None] >= (j + 1)
                        b_gqk = exp2(b_g - b_gkj[None, :])
                        b_dq2 += tl.where(m_i, b_dAqk_j[:, None] * b_kj[None, :] * b_gqk, 0.)
                        b_dk2 += tl.where(m_i, b_dAkk_j[:, None] * b_kj[None, :] * b_gqk, 0.)

                # ---- first-half outputs: dq2/db (past + diag contributions) ----
                # Dot N-padding past K can be NaN; don't let it poison the K reduction.
                b_db = tl.sum(tl.where(m_k[None, :], b_dk2 * b_k.to(tl.float32), 0), 1)
                b_dk2 = b_dk2 * b_b.to(tl.float32)[:, None]
                # the diagonal has unit decay, so it contributes to dq and dk but has zero gate derivative
                b_dAqk_ii = mload(p_dAqk + i_ti * (HV * BT) + o_i * (HV * BT) + o_row, m_row, MASK_DMA).to(tl.float32)
                b_dg2 = b_q.to(tl.float32) * b_dq2
                b_dq2 += b_dAqk_ii[:, None] * b_k.to(tl.float32)
                b_dq2 += mload(dma_rows(p_dq, i_ti, o_i[:, None], HV * K, MASK_DMA) +
                               o_k[None, :], m_ik, MASK_DMA).to(tl.float32)
                MASK_OUTPUT: tl.constexpr = MASK_DMA or K_OUT != K
                m_output = m_row[:, None] & (o_k[None, :] < K_OUT)
                mstore(dma_rows(p_dq2, i_ti, o_i[:, None], HV * K_OUT, MASK_OUTPUT) +
                       o_k[None, :], b_dq2.to(dq2.dtype.element_ty), m_output, MASK_OUTPUT)
                mstore(p_db + i_ti * HV + o_i * HV, b_db.to(tl.float32), m_row, MASK_DMA)

                # ---- future blocks (j > i) and diag-kk: dkt contribution ----
                b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
                if i_i < NC_LOC - 1:
                    b_gn_f = mload(p_g + (min(i_ti + BC, T) - 1) * HV * K + o_k, m_k, MASK_DMA).to(tl.float32)[None, :]
                    for i_j in range(i_i + 1, NC_LOC):
                        i_tj = tl.cast(i_t, tl.int64) * BT + i_j * BC
                        m_rowj = (i_tj + o_i) < T
                        m_ikj = m_rowj[:, None] & m_k[None, :]
                        b_qf = mload(dma_rows(p_q, i_tj, o_i[:, None], H * K, MASK_DMA) + o_k[None, :], m_ikj, MASK_DMA)
                        b_kf = mload(dma_rows(p_k, i_tj, o_i[:, None], H * K, MASK_DMA) + o_k[None, :], m_ikj, MASK_DMA)
                        b_gkf = mload(dma_rows(p_g, i_tj, o_i[:, None], HV * K, MASK_DMA) +
                                      o_k[None, :], m_ikj, MASK_DMA).to(tl.float32)
                        b_bf = mload(p_beta + i_tj * HV + o_i * HV, m_rowj, MASK_DMA)
                        # dA is row-major [query, key]. Load that tile, then transpose
                        # so the dot contracts over queries. A strided transpose
                        # gather scalarizes the DMA.
                        m_nat = m_rowj[:, None] & (o_row[None, :] < BT)
                        b_dAqk_nat = mload(
                            dma_rows(p_dAqk, i_tj, o_i[:, None], HV * BT, MASK_DMA) + o_row[None, :],
                            m_nat, MASK_DMA,
                        )
                        b_dAkk_nat = mload(
                            dma_rows(p_dAkk, i_tj, o_i[:, None], HV * BT, MASK_DMA) + o_row[None, :],
                            m_nat, MASK_DMA,
                        )
                        b_dAqk_f = tl.trans(b_dAqk_nat)
                        b_dAkk_f = tl.trans(b_dAkk_nat)
                        b_gkn = exp2(b_gkf - b_gn_f)
                        b_qg = b_qf * tl.where(m_rowj[:, None], b_gkn, 0)
                        b_kbg = b_kf * b_bf.to(tl.float32)[:, None] * tl.where(m_rowj[:, None], b_gkn, 0)
                        b_dkt = tl.dot(b_dAqk_f.to(tl.float32), b_qg.to(tl.float32), b_dkt, allow_tf32=False)
                        b_dkt = tl.dot(b_dAkk_f.to(tl.float32), b_kbg.to(tl.float32), b_dkt, allow_tf32=False)
                    b_dkt *= exp2(b_gn_f - b_g)

                # future-side diagonal. Same anchor. Load dA row-major and transpose;
                # output rows are keys, so the rhs is the query tile.
                if SAFE_GATE:
                    b_gm = mload(p_g + i_ti * HV * K + o_k, m_k, MASK_DMA).to(tl.float32)[None, :]
                    b_gm = b_gm - 0.5 * (BC - 1) * GATE_SHIFT
                    col = i_i * BC + o_i
                    m_nat = m_row[:, None] & (col[None, :] < BT)
                    if MASK_DMA:
                        m_nat = m_nat & m_row[None, :]
                    b_dAqk_nat = mload(
                        dma_rows(p_dAqk, i_ti, o_i[:, None], HV * BT, MASK_DMA) + col[None, :],
                        m_nat, MASK_DMA,
                    ).to(tl.float32)
                    b_dAkk_nat = mload(
                        dma_rows(p_dAkk, i_ti, o_i[:, None], HV * BT, MASK_DMA) + col[None, :],
                        m_nat, MASK_DMA,
                    ).to(tl.float32)
                    m_i = (o_i[:, None] > o_i[None, :]) & m_row[:, None]
                    if MASK_DMA:
                        m_i = m_i & m_row[None, :]
                    b_dAqk_t = tl.trans(tl.where(m_i, b_dAqk_nat, 0.))
                    b_dAkk_t = tl.trans(tl.where(m_i, b_dAkk_nat, 0.))
                    b_gd = tl.where(m_row[:, None], b_g - b_gm, 0.)
                    b_gq = tl.where(m_row[:, None], exp2(b_gd), 0.)
                    b_gk = tl.where(m_row[:, None], exp2(-b_gd), 0.)
                    b_q_exp = b_q.to(tl.float32) * b_gq
                    b_kb_exp = b_k.to(tl.float32) * b_b.to(tl.float32)[:, None] * b_gq
                    b_dkt += tl.dot(b_dAqk_t, b_q_exp, allow_tf32=False) * b_gk
                    b_dkt += tl.dot(b_dAkk_t, b_kb_exp, allow_tf32=False) * b_gk
                else:
                    # pairwise per-column diag (future side) for unbounded gates
                    for j in tl.range(0, min(BC, T - tl.cast(i_t, tl.int64) * BT - i_i * BC), loop_unroll_factor=LOOP_UNROLL):
                        b_dAqk_j = tl.load(p_dAqk + i_ti * (HV * BT) + j * (HV * BT) + i_i * BC + o_i)
                        b_dAkk_j = tl.load(p_dAkk + i_ti * (HV * BT) + j * (HV * BT) + i_i * BC + o_i)
                        b_qj = mload(p_q + i_ti * (H * K) + j * (H * K) + o_k, m_k, MASK_DMA).to(tl.float32)
                        b_kbj = mload(p_k + i_ti * (H * K) + j * (H * K) + o_k, m_k,
                                      MASK_DMA).to(tl.float32) * tl.load(p_beta + (i_ti + j) * HV)
                        b_gkj = mload(p_g + i_ti * (HV * K) + j * (HV * K) + o_k, m_k, MASK_DMA).to(tl.float32)
                        m_i = (o_i[:, None] + 1) <= j
                        b_gkq = exp2(b_gkj[None, :] - b_g)
                        b_dkt += tl.where(m_i, b_dAqk_j[:, None] * b_qj[None, :] * b_gkq, 0.)
                        b_dkt += tl.where(m_i, b_dAkk_j[:, None] * b_kbj[None, :] * b_gkq, 0.)

                # ---- second-half outputs: dk2/dg2 (adds future/dkt contributions) ----
                b_dg2 += (b_dk2 - b_dkt) * b_k.to(tl.float32) + mload(
                    dma_rows(p_dg, i_ti, o_i[:, None], HV * K, MASK_DMA) + o_k[None, :], m_ik, MASK_DMA)
                b_dk2 += b_dAqk_ii[:, None] * b_q.to(tl.float32)
                b_dk2 += mload(dma_rows(p_dk, i_ti, o_i[:, None], HV * K, MASK_DMA) +
                               o_k[None, :], m_ik, MASK_DMA).to(tl.float32)
                b_dk2 += b_dkt
                mstore(dma_rows(p_dk2, i_ti, o_i[:, None], HV * K_OUT, MASK_OUTPUT) +
                       o_k[None, :], b_dk2.to(dk2.dtype.element_ty), m_output, MASK_OUTPUT)
                mstore(dma_rows(p_dg2, i_ti, o_i[:, None], HV * K_OUT, MASK_OUTPUT) +
                       o_k[None, :], b_dg2, m_output, MASK_OUTPUT)


def chunk_kda_fwd_intra_verifier(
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
) -> tuple[bool, str | None]:
    chunk_size = 64 if chunk_size is None else int(chunk_size)
    if chunk_size not in (32, 64):
        return False, f'KDA Ascend intra only supports chunk_size in (32, 64), got {chunk_size}'
    return True, None


@register(chunk_kda_fwd_intra, backend=TritonAscendBackend, verifier=chunk_kda_fwd_intra_verifier)
@input_guard
def chunk_kda_fwd_intra_npu(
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
    packed_matrices: bool = False,
):
    B, T, H, K, HV = *k.shape, gk.shape[2]
    BT = chunk_size
    if cu_seqlens is not None or T % BT != 0:
        Aqk, Akk = _chunk_kda_fwd_matrices(
            packed_matrices=packed_matrices,
            q=q,
            k=k,
            gk=gk,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_graph=use_graph,
        )
        w, u, qg, kg = _chunk_kda_fwd_wy(
            packed_matrices=packed_matrices,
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
    if BT not in (32, 64):
        raise ValueError(f"KDA intra chunk kernel only supports chunk_size 32 or 64, got {BT}.")
    # BC=32 tiles need NC>=2 (chunk_size 32 keeps BC=16).
    # BC=32 tile envelope: sub BK is next_pow2(K), and [32, 512] sub tiles exceed the
    # UB budget (compile failure) - keep stock BC=16 for K > 256.
    BC = SUB_CHUNK_SIZE if (BT >= 64 and K <= 256) else 16
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    is_varlen = cu_seqlens is not None

    Aqk = torch.zeros(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Akk = torch.zeros(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Akkd = torch.zeros(B, T, HV, BC, device=k.device, dtype=torch.float32)

    if safe_gate:
        # the UB model for sub tiles is never binding for K<=128 (returns next_pow2(K)
        # unchanged); for K>128 it would shrink BK to 128 and change the Akkd accumulation
        # path (fp16 varlen tolerance) - so pin the stock next_pow2 for all K.
        sub_bk = triton.next_power_of_2(K)
        launch_sub_chunk_kernel(
            chunk_kda_fwd_kernel_intra_sub_chunk_npu,
            nt=NT,
            nc=NC,
            bh_total=B * HV,
            kernel_kwargs=dict(
                q=q,
                k=k,
                g=gk,
                beta=beta,
                Aqk=Aqk,
                Akk=Akkd,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                T=T,
                H=H,
                HV=HV,
                K=K,
                BT=BT,
                BC=BC,
                BK=sub_bk,
                GATE_SHIFT=_gate_shift(lower_bound, BC),
                IS_VARLEN=is_varlen,
                MASK_DMA=_aligned_tile_mask(T, BT, K, sub_bk, cu_seqlens),
                USE_GRAPH=use_graph,
                NT_OFFSET=0,
                NC_OFFSET=0,
                BH_OFFSET=0,
            ),
        )
    else:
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

    # Invert diagonal Akkd blocks first; inter then only merges off-diagonals.
    launch_sub_chunk_kernel(
        chunk_kda_fwd_kernel_diag_solve_npu,
        nt=NT,
        nc=NC,
        bh_total=B * HV,
        kernel_kwargs=dict(
            Akkd=Akkd,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            HV=HV,
            BT=BT,
            BC=BC,
            IS_VARLEN=is_varlen,
            MASK_DMA=time_axis_needs_mask(T, BT, cu_seqlens),
            USE_GRAPH=use_graph,
            NT_OFFSET=0,
            NC_OFFSET=0,
            BH_OFFSET=0,
        ),
    )

    inter_bk = get_inter_bk(K)
    launch_inter_kernel(
        chunk_kda_fwd_kernel_inter_solve_npu,
        nt=NT,
        bh_total=B * HV,
        kernel_kwargs=dict(
            q=q,
            k=k,
            g=gk,
            beta=beta,
            Aqk=Aqk,
            Akkd=Akkd,
            Akk=Akk,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
            BC=BC,
            NC=NC,
            BK=inter_bk,
            IS_VARLEN=is_varlen,
            MASK_DMA=_aligned_tile_mask(T, BT, K, inter_bk, cu_seqlens),
            USE_GRAPH=use_graph,
            NT_OFFSET=0,
            BH_OFFSET=0,
        ),
    )
    w, u, qg, kg = chunk_fwd_wy.chunk_kda_fwd_wy_npu(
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


def prune_bwd_intra_configs(configs, nargs, **kwargs):
    compile_kwargs = ascend_disable_dynamiccv()
    for config in configs:
        config.kwargs.update(compile_kwargs)
    args = {**nargs, **kwargs}
    # retain the validated 8-row fallback when UB detection is unavailable.
    limit = compute_row_tile_block_size(
        row_dim=args['BT'],
        fixed_dim=args['BK'],
        memory_multiplier=12.0,
        safety_margin=0.75,
        fallback=8,
        min_block=8,
        max_block=args['BT'],
    )
    return [config for config in configs
            if config.kwargs.get('BC') in (8, 16, 32) and config.kwargs['BC'] <= limit
            and config.kwargs.get('LOOP_UNROLL', 1) in (1, 2)
            and (config.kwargs.get('multibuffer', True),
                 config.kwargs.get('set_workspace_multibuffer')) in ((True, None), (False, 1))]


_autotuned_bwd_intra = fla_cache_autotune(
    configs=[triton.Config({'BC': bc, 'LOOP_UNROLL': factor, **compile_options})
             for bc in (8, 16, 32) for factor in (1, 2)
             for compile_options in ({}, ascend_compile_kwargs())],
    key=['B', 'T', 'NT_TOTAL', 'UB_CAPACITY', 'H', 'HV', 'K', 'K_OUT',
         'BT', 'BK', 'MASK_DMA', 'FULL_TIME', 'SAFE_GATE', 'USE_GRAPH'],
    prune_configs_by={'early_config_prune': prune_bwd_intra_configs},
    **autotune_cache_kwargs,
)(chunk_kda_bwd_kernel_intra_npu)


def chunk_kda_bwd_intra_verifier(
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
) -> tuple[bool, str | None]:
    chunk_size = 64 if chunk_size is None else int(chunk_size)
    if chunk_size not in (32, 64):
        return False, f'KDA Ascend intra only supports chunk_size in (32, 64), got {chunk_size}'
    # beyond the single-block UB envelope dispatch falls back to the mainline kernel
    K = int(k.shape[-1])
    limit = 512 if safe_gate else 256
    if triton.next_power_of_2(K) > limit:
        return False, f'KDA Ascend bwd_intra only supports K <= {limit} with safe_gate={safe_gate}, got K={K}'
    return True, None


@register(chunk_kda_bwd_intra, backend=TritonAscendBackend, verifier=chunk_kda_bwd_intra_verifier)
@input_guard(no_guard_contiguous=['dq', 'dk', 'dg'])
def chunk_kda_bwd_intra_npu(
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
    BK = triton.next_power_of_2(K)
    output_width = dq.shape[-1]
    if (safe_gate and cu_seqlens is None and not use_graph and T % BT == 0 and K < BK <= 128
            and all(getattr(x, '_fla_ascend_zero_pad', None) is not None for x in (dq, dk, dg))):
        return chunk_kda_bwd_intra_npu(
            q=_pad_head_dim(q, BK),
            k=_pad_head_dim(k, BK),
            g=_pad_head_dim(g, BK),
            beta=beta,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=dq,
            dk=dk,
            db=db,
            dg=dg,
            chunk_size=BT,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            output_dtype=output_dtype,
        )
    # padded inputs can feed the Cube while stores retain the caller's contiguous width.
    dq, dk, dg = tuple(_pad_head_dim(x, K) if output_width < K else x.contiguous() for x in (dq, dk, dg))
    if (safe_gate and BK > 512) or (not safe_gate and BK > 256):
        # Outside the validated single-block UB envelope. The dispatch verifier
        # routes these calls to the mainline kernel already; this covers direct
        # callers of the backend function.
        from fla.ops.kda.chunk_bwd_intra import chunk_kda_bwd_intra as _mainline_bwd_intra
        # __wrapped__ skips re-dispatch back into this backend; bare fn when dispatch is disabled
        return getattr(_mainline_bwd_intra, '__wrapped__', _mainline_bwd_intra)(
            q=q,
            k=k,
            g=g,
            beta=beta,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=dq,
            dk=dk,
            db=db,
            dg=dg,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_graph=use_graph,
            output_dtype=output_dtype,
        )
    # fixed safe-gate and graph launches retain their validated UB envelope.
    if safe_gate:
        BC = min(32, BT) if (BT >= 64 and BK <= 256) else min(16, BT)
    else:
        BC = min(16, BT) if BK <= 128 else min(8, BT)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    if use_graph:
        dq2 = get_static_buffer("intra_dq2", tuple(dq.shape), dq.dtype, dq.device, zero=True)
        dk2 = get_static_buffer("intra_dk2", tuple(dk.shape), dk.dtype, dk.device, zero=True)
        # single slab: the persistent kernel accumulates db internally, unlike the NK-slab GPU kernel
        db2 = get_static_buffer("intra_db2", (1, *beta.shape), torch.float, beta.device, zero=True)
        dg2 = get_static_buffer("intra_dg2", tuple(dg.shape), torch.float, dg.device, zero=True)
    else:
        dq2 = dq.new_empty(B, T, HV, output_width)
        dk2 = dk.new_empty(B, T, HV, output_width)
        db2 = beta.new_empty(1, *beta.shape, dtype=torch.float)
        dg2 = dg.new_empty(B, T, HV, output_width, dtype=torch.float)
    num_core = get_npu_properties()['num_aicore']
    compile_kwargs = {}
    if cu_seqlens is None and T % BT == 0:
        compile_kwargs.update(ascend_compile_kwargs(blacklist_auto_blockify=True))
    elif (not use_graph and BT == 64 and K == output_width == 128 and cu_seqlens is not None
          and not time_axis_needs_mask(T, BT, cu_seqlens, ensure_cu_seqlens_cpu(cu_seqlens))):
        compile_kwargs.update(ascend_compile_kwargs())
    # graph capture cannot benchmark configurations.
    kernel = chunk_kda_bwd_kernel_intra_npu if safe_gate or use_graph else _autotuned_bwd_intra
    launch_kwargs = {'BC': BC, **compile_kwargs} if safe_gate or use_graph else {}
    kernel[(num_core,)](
        NT_TOTAL=NT,
        UB_CAPACITY=0 if safe_gate or use_graph else get_ub_manager().ub_capacity_bits,
        q=q, k=k, g=g, beta=beta, dAqk=dAqk, dAkk=dAkk,
        dq=dq, dq2=dq2, dk=dk, dk2=dk2, dg=dg, dg2=dg2, db=db2,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        B=B, T=T, H=H, HV=HV, K=K, K_OUT=output_width, BT=BT, BK=BK,
        SAFE_GATE=safe_gate,
        GATE_SHIFT=_gate_shift(lower_bound, BC),
        MASK_DMA=_aligned_tile_mask(T, BT, K, BK, cu_seqlens) or BT % BC != 0,
        FULL_TIME=cu_seqlens is None and T % BT == 0,
        USE_GRAPH=use_graph,
        **launch_kwargs,
    )
    if output_dtype is not None:
        if dq2.dtype != output_dtype:
            dq2 = dq2.to(output_dtype)
        if dk2.dtype != output_dtype:
            dk2 = dk2.to(output_dtype)
    return dq2, dk2, db2.sum(0).add_(db), dg2
