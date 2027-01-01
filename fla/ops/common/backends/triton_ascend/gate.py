# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Shared gate kernels for Ascend NPU."""

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.gate import (
    chunk_gate_cumsum_bwd,
    chunk_gate_cumsum_fwd,
    fused_beta_sigmoid_bwd,
    fused_beta_sigmoid_fwd,
)
from fla.ops.utils.cumsum import chunk_local_cumsum
from fla.ops.utils.index import prepare_chunk_indices
from fla.ops.utils.op import exp
from fla.ops.utils.softplus import softplus
from fla.utils import get_multiprocessor_count, input_guard
from fla.utils.ascend_ub_manager import (
    ASCEND_MAX_GRID_DIM,
    compute_activation_block_size,
    compute_row_tile_block_size,
    get_ub_manager,
)

# peak live fp32 [BT, tile] buffers including tl.cumsum compiler temporaries.
CHUNK_CUMSUM_FWD_MEM_MULT = 8.0
CHUNK_CUMSUM_BWD_MEM_MULT = 10.0
SAFETY_MARGIN = 0.85
FALLBACK_TILE = 32


def _beta_sigmoid_launch_config(n_elements: int, is_backward: bool = False) -> tuple[tuple[int], int]:
    block = compute_activation_block_size(total_elements=n_elements, is_backward=is_backward, max_grid=ASCEND_MAX_GRID_DIM)
    return (triton.cdiv(n_elements, block),), block


@triton.jit
def fused_beta_sigmoid_fwd_kernel(x, y, scale, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < n_elements
    b_x = tl.load(x + offs, mask=mask, other=0).to(tl.float32)
    b_y = scale * tl.sigmoid(b_x)
    tl.store(y + offs, b_y.to(y.dtype.element_ty), mask=mask)


@triton.jit
def fused_beta_sigmoid_bwd_kernel(x, dy, dx, scale, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < n_elements
    b_x = tl.load(x + offs, mask=mask, other=0).to(tl.float32)
    b_dy = tl.load(dy + offs, mask=mask, other=0).to(tl.float32)
    # avoid cancellation in 1 - sigmoid(x) when the gate saturates
    b_r = tl.exp(-tl.abs(b_x))
    b_inv = 1.0 / (1.0 + b_r)
    b_dx = b_dy * scale * b_r * (b_inv * b_inv)
    tl.store(dx + offs, b_dx.to(dx.dtype.element_ty), mask=mask)


@register(fused_beta_sigmoid_fwd, backend=TritonAscendBackend)
@torch.compiler.disable
def fused_beta_sigmoid_fwd_npu(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    x = x.contiguous()
    y = torch.empty_like(x, dtype=torch.float32)
    n_elements = x.numel()
    grid, block = _beta_sigmoid_launch_config(n_elements=n_elements, is_backward=False)
    fused_beta_sigmoid_fwd_kernel[grid](x=x, y=y, scale=scale, n_elements=n_elements, BLOCK_SIZE=block)
    return y


@register(fused_beta_sigmoid_bwd, backend=TritonAscendBackend)
@torch.compiler.disable
def fused_beta_sigmoid_bwd_npu(x: torch.Tensor, dy: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    x = x.contiguous()
    dy = dy.contiguous()
    dx = torch.empty_like(x)
    n_elements = x.numel()
    grid, block = _beta_sigmoid_launch_config(n_elements=n_elements, is_backward=True)
    fused_beta_sigmoid_bwd_kernel[grid](x=x, dy=dy, dx=dx, scale=scale, n_elements=n_elements, BLOCK_SIZE=block)
    return dx


@cache
def _get_chunk_cumsum_tile(BT: int, dim: int, *, is_backward: bool, ub_capacity_bits: int) -> int:
    # ub_capacity_bits keys the cache; the shared helper owns the resource calculation
    mem_mult = CHUNK_CUMSUM_BWD_MEM_MULT if is_backward else CHUNK_CUMSUM_FWD_MEM_MULT
    return compute_row_tile_block_size(
        row_dim=BT,
        fixed_dim=dim,
        memory_multiplier=mem_mult,
        tiling_row=False,
        safety_margin=SAFETY_MARGIN,
        dtype_size=4,
        fallback=FALLBACK_TILE,
        min_block=1,
        max_block=triton.next_power_of_2(dim),
    )


def _compute_bwd_split_plan(total_chunks: int, total_tiles: int, num_core: int) -> tuple[int, int, int]:
    """Return ``(n_t_splits, total_tasks, grid_size)`` minimizing peak per-core chunk load."""
    min_splits = min(total_chunks, max(1, triton.cdiv(num_core, total_tiles)))
    max_splits = min(
        total_chunks,
        max(min_splits, triton.cdiv(4 * num_core, total_tiles), 8 if total_tiles < 4 * num_core else 1),
    )
    best_splits = min_splits
    best_load = None
    for splits in range(min_splits, max_splits + 1):
        load = triton.cdiv(total_tiles * splits, num_core) * triton.cdiv(total_chunks, splits)
        if best_load is None or load < best_load:
            best_load = load
            best_splits = splits
    total_tasks = total_tiles * best_splits
    grid_size = min(num_core, total_tasks)
    return best_splits, total_tasks, grid_size


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'NT', 'task_num', 'num_core'])
def chunk_gate_cumsum_fwd_scalar_kernel(
    g,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    NT,
    task_num,
    num_core,
    H: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    core_id = tl.program_id(0)
    T64 = tl.cast(T, tl.int64)
    NT64 = tl.cast(NT, tl.int64)
    NH = tl.cdiv(H, BH)
    t_local = tl.arange(0, BT)
    h_local = tl.arange(0, BH)

    for tid in tl.range(core_id, task_num, num_core):
        task_id = tl.cast(tid, tl.int64)
        i_h_blk = task_id % NH
        i_bt = task_id // NH
        i_t = i_bt % NT64
        i_b = i_bt // NT64

        is_valid = True
        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
            if USE_GRAPH:
                is_valid = i_n >= 0
        if is_valid:
            if IS_VARLEN:
                i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
                bos = tl.load(cu_seqlens + i_n).to(tl.int64)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
                T_seq = eos - bos
            else:
                i_t_local = i_t
                bos = i_b * T64
                T_seq = T64

            o_h = tl.cast(i_h_blk, tl.int32) * BH + h_local
            m_t = (i_t_local * BT + t_local) < T_seq
            m_h = o_h < H
            m_th = m_t[:, None] & m_h[None, :]
            base = (bos + i_t_local * BT) * H + i_h_blk * BH
            offs = t_local[:, None] * H + h_local[None, :]
            p_g = g + base + offs
            p_o = o + base + offs

            # [BT, BH]
            b_g = tl.load(p_g, mask=m_th, other=0.0).to(tl.float32)
            if USE_BIAS:
                b_bias = tl.load(dt_bias + o_h, mask=m_h, other=0.0).to(tl.float32)
                b_g = b_g + b_bias[None, :]
            if USE_A:
                b_A = exp(tl.load(A_log + o_h, mask=m_h, other=0.0).to(tl.float32))
                if not USE_LOWER_BOUND:
                    b_gate = -b_A[None, :] * softplus(b_g)
                else:
                    b_gate = lower_bound * tl.sigmoid(b_A[None, :] * b_g)
            else:
                if not USE_LOWER_BOUND:
                    b_gate = -softplus(b_g)
                else:
                    b_gate = lower_bound * tl.sigmoid(b_g)
            if REVERSE:
                b_gate = tl.where(m_th, b_gate, 0.0)

            b_o = tl.cumsum(b_gate, axis=0, reverse=REVERSE)
            if USE_SCALE:
                b_o *= scale
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_th)


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'NT', 'task_num', 'num_core'])
def chunk_gate_cumsum_fwd_vector_kernel(
    g,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    NT,
    task_num,
    num_core,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    core_id = tl.program_id(0)
    T64 = tl.cast(T, tl.int64)
    NT64 = tl.cast(NT, tl.int64)
    NS = tl.cdiv(S, BS)
    t_local = tl.arange(0, BT)
    s_local = tl.arange(0, BS)

    for tid in tl.range(core_id, task_num, num_core):
        task_id = tl.cast(tid, tl.int64)
        i_s = task_id % NS
        rem = task_id // NS
        i_h = rem % H
        rem = rem // H
        i_t = rem % NT64
        i_b = rem // NT64

        is_valid = True
        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
            if USE_GRAPH:
                is_valid = i_n >= 0
        if is_valid:
            if IS_VARLEN:
                i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
                bos = tl.load(cu_seqlens + i_n).to(tl.int64)
                eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
                T_seq = eos - bos
            else:
                i_t_local = i_t
                bos = i_b * T64
                T_seq = T64

            o_s = tl.cast(i_s, tl.int32) * BS + s_local
            m_t = (i_t_local * BT + t_local) < T_seq
            m_s_col = o_s < S
            m_ts = m_t[:, None] & m_s_col[None, :]
            base = ((bos + i_t_local * BT) * H + i_h) * S + i_s * BS
            offs = t_local[:, None] * (H * S) + s_local[None, :]
            p_g = g + base + offs
            p_o = o + base + offs

            # [BT, BS]
            b_g = tl.load(p_g, mask=m_ts, other=0.0).to(tl.float32)
            if USE_BIAS:
                b_bias = tl.load(dt_bias + i_h * S + o_s, mask=m_s_col, other=0.0).to(tl.float32)
                b_g = b_g + b_bias[None, :]
            if USE_A:
                b_A = exp(tl.load(A_log + i_h).to(tl.float32))
            else:
                b_A = 1.0
            if not USE_LOWER_BOUND:
                b_gate = -b_A * softplus(b_g)
            else:
                b_gate = lower_bound * tl.sigmoid(b_A * b_g)
            if REVERSE:
                b_gate = tl.where(m_ts, b_gate, 0.0)

            b_o = tl.cumsum(b_gate, axis=0, reverse=REVERSE)
            if USE_SCALE:
                b_o *= scale
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_ts)


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'NT', 'total_chunks', 'n_t_splits', 'task_num', 'num_core'])
def chunk_gate_cumsum_bwd_scalar_kernel(
    dyg,
    g,
    A_log,
    dt_bias,
    dg,
    dA,
    dbias,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    NT,
    total_chunks,
    n_t_splits,
    task_num,
    num_core,
    H: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    core_id = tl.program_id(0)
    T64 = tl.cast(T, tl.int64)
    NT64 = tl.cast(NT, tl.int64)
    NH = tl.cdiv(H, BH)
    t_local = tl.arange(0, BT)
    h_local = tl.arange(0, BH)

    for tid in tl.range(core_id, task_num, num_core):
        i_h_blk = tid % NH
        i_split = tid // NH
        i_h_blk64 = tl.cast(i_h_blk, tl.int64)
        i_split64 = tl.cast(i_split, tl.int64)

        o_h = i_h_blk * BH + h_local
        m_h = o_h < H
        if USE_BIAS:
            b_bias = tl.load(dt_bias + o_h, mask=m_h, other=0.0).to(tl.float32)
            acc_dbias = tl.zeros([BH], dtype=tl.float32)
        if USE_A:
            b_A = exp(tl.load(A_log + o_h, mask=m_h, other=0.0).to(tl.float32))
            acc_dA = tl.zeros([BH], dtype=tl.float32)

        base_chunks = total_chunks // n_t_splits
        extra_chunks = total_chunks % n_t_splits
        chunk_start = i_split * base_chunks + tl.minimum(i_split, extra_chunks)
        chunk_end = chunk_start + base_chunks + tl.where(i_split < extra_chunks, 1, 0)

        for chunk_id in tl.range(chunk_start, chunk_end):
            chunk_id64 = tl.cast(chunk_id, tl.int64)
            i_t = chunk_id64 % NT64
            i_b = chunk_id64 // NT64

            is_valid = True
            if IS_VARLEN:
                i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
                if USE_GRAPH:
                    is_valid = i_n >= 0
            if is_valid:
                if IS_VARLEN:
                    i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
                    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
                    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
                    T_seq = eos - bos
                else:
                    i_t_local = i_t
                    bos = i_b * T64
                    T_seq = T64

                m_t = (i_t_local * BT + t_local) < T_seq
                m_th = m_t[:, None] & m_h[None, :]
                base = (bos + i_t_local * BT) * H + i_h_blk64 * BH
                offs = t_local[:, None] * H + h_local[None, :]
                p_dyg = dyg + base + offs
                p_g = g + base + offs
                p_dg = dg + base + offs

                # [BT, BH]
                b_dyg = tl.load(p_dyg, mask=m_th, other=0.0).to(tl.float32)
                b_dyg = tl.cumsum(b_dyg, axis=0, reverse=REVERSE)
                if USE_SCALE:
                    b_dyg *= scale
                b_dyg = tl.where(m_th, b_dyg, 0.0)

                b_g = tl.load(p_g, mask=m_th, other=0.0).to(tl.float32)
                if USE_BIAS:
                    b_g = b_g + b_bias[None, :]

                if not USE_LOWER_BOUND:
                    if USE_A:
                        # accumulate unscaled softplus products and apply -b_A once after the loop
                        acc_dA += tl.sum(tl.where(m_th, b_dyg * softplus(b_g), 0.0), axis=0)
                        b_dg = -b_A[None, :] * (b_dyg * tl.sigmoid(b_g))
                    else:
                        b_dg = -(b_dyg * tl.sigmoid(b_g))
                else:
                    if USE_A:
                        b_inner = b_A[None, :] * b_g
                    else:
                        b_inner = b_g
                    # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
                    b_r = tl.exp(-tl.abs(b_inner))
                    b_inv = 1.0 / (1.0 + b_r)
                    b_dsig = b_r * (b_inv * b_inv)
                    if USE_A:
                        b_dg = b_dyg * (lower_bound * b_dsig) * b_A[None, :]
                        acc_dA += tl.sum(tl.where(m_th, b_dg * b_g, 0.0), axis=0)
                    else:
                        b_dg = b_dyg * (lower_bound * b_dsig)

                tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_th)
                if USE_BIAS:
                    acc_dbias += tl.sum(tl.where(m_th, b_dg, 0.0), axis=0)

        if USE_A:
            if not USE_LOWER_BOUND:
                acc_dA = -b_A * acc_dA
            tl.store(dA + i_split64 * H + o_h, acc_dA, mask=m_h)
        if USE_BIAS:
            tl.store(dbias + i_split64 * H + o_h, acc_dbias, mask=m_h)


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'NT', 'total_chunks', 'n_t_splits', 'task_num', 'num_core'])
def chunk_gate_cumsum_bwd_vector_kernel(
    dyg,
    g,
    A_log,
    dt_bias,
    dg,
    dA,
    dbias,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    NT,
    total_chunks,
    n_t_splits,
    task_num,
    num_core,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    core_id = tl.program_id(0)
    T64 = tl.cast(T, tl.int64)
    NT64 = tl.cast(NT, tl.int64)
    NS = tl.cdiv(S, BS)
    total_hs = H * NS
    t_local = tl.arange(0, BT)
    s_local = tl.arange(0, BS)

    for tid in tl.range(core_id, task_num, num_core):
        i_hs = tid % total_hs
        i_split = tid // total_hs
        i_s = i_hs % NS
        i_h = i_hs // NS
        i_s64 = tl.cast(i_s, tl.int64)
        i_h64 = tl.cast(i_h, tl.int64)
        i_split64 = tl.cast(i_split, tl.int64)

        o_s = i_s * BS + s_local
        m_s_col = o_s < S
        if USE_BIAS:
            b_bias = tl.load(dt_bias + i_h64 * S + o_s, mask=m_s_col, other=0.0).to(tl.float32)
            acc_dbias = tl.zeros([BS], dtype=tl.float32)
        if USE_A:
            b_A = exp(tl.load(A_log + i_h64).to(tl.float32))
            acc_dA = tl.zeros([BS], dtype=tl.float32)
        else:
            b_A = 1.0

        base_chunks = total_chunks // n_t_splits
        extra_chunks = total_chunks % n_t_splits
        chunk_start = i_split * base_chunks + tl.minimum(i_split, extra_chunks)
        chunk_end = chunk_start + base_chunks + tl.where(i_split < extra_chunks, 1, 0)

        for chunk_id in tl.range(chunk_start, chunk_end):
            chunk_id64 = tl.cast(chunk_id, tl.int64)
            i_t = chunk_id64 % NT64
            i_b = chunk_id64 // NT64

            is_valid = True
            if IS_VARLEN:
                i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
                if USE_GRAPH:
                    is_valid = i_n >= 0
            if is_valid:
                if IS_VARLEN:
                    i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
                    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
                    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
                    T_seq = eos - bos
                else:
                    i_t_local = i_t
                    bos = i_b * T64
                    T_seq = T64

                m_t = (i_t_local * BT + t_local) < T_seq
                m_ts = m_t[:, None] & m_s_col[None, :]
                base = ((bos + i_t_local * BT) * H + i_h64) * S + i_s64 * BS
                offs = t_local[:, None] * (H * S) + s_local[None, :]
                p_dyg = dyg + base + offs
                p_g = g + base + offs
                p_dg = dg + base + offs

                # [BT, BS]
                b_dyg = tl.load(p_dyg, mask=m_ts, other=0.0).to(tl.float32)
                b_dyg = tl.cumsum(b_dyg, axis=0, reverse=REVERSE)
                if USE_SCALE:
                    b_dyg *= scale
                b_dyg = tl.where(m_ts, b_dyg, 0.0)

                b_g = tl.load(p_g, mask=m_ts, other=0.0).to(tl.float32)
                if USE_BIAS:
                    b_g = b_g + b_bias[None, :]

                if not USE_LOWER_BOUND:
                    if USE_A:
                        # accumulate unscaled softplus products and apply -b_A once after the loop
                        acc_dA += tl.sum(tl.where(m_ts, b_dyg * softplus(b_g), 0.0), axis=0)
                    b_dg = -b_A * (b_dyg * tl.sigmoid(b_g))
                else:
                    b_inner = b_A * b_g
                    # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
                    b_r = tl.exp(-tl.abs(b_inner))
                    b_inv = 1.0 / (1.0 + b_r)
                    b_dsig = b_r * (b_inv * b_inv)
                    b_dg = b_dyg * (lower_bound * b_dsig) * b_A
                    if USE_A:
                        acc_dA += tl.sum(tl.where(m_ts, b_dg * b_g, 0.0), axis=0)

                tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_ts)
                if USE_BIAS:
                    acc_dbias += tl.sum(tl.where(m_ts, b_dg, 0.0), axis=0)

        if USE_A:
            b_dA_out = tl.sum(acc_dA, axis=0)
            if not USE_LOWER_BOUND:
                b_dA_out = -b_A * b_dA_out
            tl.store(dA + (i_split64 * NS + i_s64) * H + i_h64, b_dA_out)
        if USE_BIAS:
            tl.store(dbias + (i_split64 * H + i_h64) * S + o_s, acc_dbias, mask=m_s_col)


@register(chunk_gate_cumsum_fwd, backend=TritonAscendBackend)
@input_guard
def chunk_gate_cumsum_fwd_npu(
    g: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    lower_bound: float | None = None,
    reverse: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    use_gate: bool = True,
    use_graph: bool = False,
) -> torch.Tensor:
    if not use_gate:
        return chunk_local_cumsum(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )
    if cu_seqlens is not None:
        assert g.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1), "chunk_size must be a power of 2"
    if g.ndim not in (3, 4):
        raise ValueError(f"Unsupported input shape {g.shape}, expected (B, T, H) or (B, T, H, S)")

    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    B, T, H = g.shape[:3]
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = (torch.zeros_like if use_graph else torch.empty_like)(g, dtype=output_dtype or g.dtype)
    if NT == 0 or g.numel() == 0:
        return o

    ub_capacity_bits = get_ub_manager().ub_capacity_bits
    num_core = get_multiprocessor_count(g.device.index)
    if g.ndim == 3:
        BH = _get_chunk_cumsum_tile(BT, H, is_backward=False, ub_capacity_bits=ub_capacity_bits)
        task_num = B * NT * triton.cdiv(H, BH)
        grid_size = min(num_core, task_num)
        chunk_gate_cumsum_fwd_scalar_kernel[(grid_size,)](
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            o=o,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            NT=NT,
            task_num=task_num,
            num_core=grid_size,
            H=H,
            BT=BT,
            BH=BH,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )
    else:
        S = g.shape[3]
        BS = _get_chunk_cumsum_tile(BT, S, is_backward=False, ub_capacity_bits=ub_capacity_bits)
        task_num = B * NT * H * triton.cdiv(S, BS)
        grid_size = min(num_core, task_num)
        chunk_gate_cumsum_fwd_vector_kernel[(grid_size,)](
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            o=o,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            NT=NT,
            task_num=task_num,
            num_core=grid_size,
            H=H,
            S=S,
            BT=BT,
            BS=BS,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )
    return o


@register(chunk_gate_cumsum_bwd, backend=TritonAscendBackend)
@input_guard
def chunk_gate_cumsum_bwd_npu(
    dg: torch.Tensor,
    g: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    lower_bound: float | None = None,
    reverse: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = None,
    use_gate: bool = True,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if not use_gate:
        dg_out = chunk_local_cumsum(
            g=dg,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype if output_dtype is not None else torch.float,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )
        return dg_out, None, None
    if g is None:
        raise ValueError("`g` must be provided when `use_gate=True`.")
    if g.shape != dg.shape:
        raise ValueError(f"Shape mismatch between `g` {g.shape} and `dg` {dg.shape}.")
    if cu_seqlens is not None:
        assert dg.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1), "chunk_size must be a power of 2"
    if dg.ndim not in (3, 4):
        raise ValueError(f"Unsupported input shape {dg.shape}, expected (B, T, H) or (B, T, H, S)")

    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    B, T, H = dg.shape[:3]
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    dg_out = (torch.zeros_like if use_graph else torch.empty_like)(g, dtype=output_dtype or g.dtype)
    if NT == 0 or g.numel() == 0:
        dA = torch.zeros_like(A_log) if A_log is not None else None
        dbias = torch.zeros_like(dt_bias) if dt_bias is not None else None
        return dg_out, dA, dbias

    ub_capacity_bits = get_ub_manager().ub_capacity_bits
    num_core = get_multiprocessor_count(g.device.index)
    total_chunks = B * NT

    if dg.ndim == 3:
        BH = _get_chunk_cumsum_tile(BT, H, is_backward=True, ub_capacity_bits=ub_capacity_bits)
        NH = triton.cdiv(H, BH)
        n_t_splits, task_num, grid_size = _compute_bwd_split_plan(total_chunks, NH, num_core)
        dA = dg.new_empty(n_t_splits, H, dtype=torch.float32) if A_log is not None else None
        dbias = dg.new_empty(n_t_splits, H, dtype=torch.float32) if dt_bias is not None else None
        chunk_gate_cumsum_bwd_scalar_kernel[(grid_size,)](
            dyg=dg,
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            dg=dg_out,
            dA=dA,
            dbias=dbias,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            NT=NT,
            total_chunks=total_chunks,
            n_t_splits=n_t_splits,
            task_num=task_num,
            num_core=grid_size,
            H=H,
            BT=BT,
            BH=BH,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )
    else:
        S = dg.shape[3]
        BS = _get_chunk_cumsum_tile(BT, S, is_backward=True, ub_capacity_bits=ub_capacity_bits)
        NS = triton.cdiv(S, BS)
        n_t_splits, task_num, grid_size = _compute_bwd_split_plan(total_chunks, H * NS, num_core)
        dA = dg.new_empty(n_t_splits * NS, H, dtype=torch.float32) if A_log is not None else None
        dbias = dg.new_empty(n_t_splits, H * S, dtype=torch.float32) if dt_bias is not None else None
        chunk_gate_cumsum_bwd_vector_kernel[(grid_size,)](
            dyg=dg,
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            dg=dg_out,
            dA=dA,
            dbias=dbias,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            NT=NT,
            total_chunks=total_chunks,
            n_t_splits=n_t_splits,
            task_num=task_num,
            num_core=grid_size,
            H=H,
            S=S,
            BT=BT,
            BS=BS,
            REVERSE=reverse,
            USE_GRAPH=use_graph,
        )

    if A_log is not None:
        dA = (dA.squeeze(0) if dA.shape[0] == 1 else dA.sum(0)).view_as(A_log).type_as(A_log)
    if dt_bias is not None:
        dbias = (dbias.squeeze(0) if dbias.shape[0] == 1 else dbias.sum(0)).view_as(dt_bias).to(dt_bias)
    return dg_out, dA, dbias
