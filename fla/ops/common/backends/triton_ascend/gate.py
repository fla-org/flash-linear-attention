# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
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
from fla.utils import input_guard
from fla.utils.ascend_ub_manager import (
    ASCEND_MAX_GRID_DIM,
    compute_activation_block_size,
    compute_row_tile_block_size,
    compute_ub_block_size,
    get_ub_manager,
    launch_grid_chunked,
)

NUM_WARPS = 4
GATE_BWD_MEM_MULT = 5.0
CHUNK_CUMSUM_MEM_MULT = 8.0
SAFETY_MARGIN = 0.85
FALLBACK_BT = 32
FALLBACK_BS = 32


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
    b_y = tl.sigmoid(b_x)
    b_dx = b_dy * scale * b_y * (1.0 - b_y)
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
def get_chunk_cumsum_bs(BT: int, S: int, *, ub_capacity_bits: int) -> int:
    # ub_capacity_bits keys the cache; the shared helper owns the resource calculation
    return compute_row_tile_block_size(
        row_dim=BT,
        fixed_dim=S,
        memory_multiplier=CHUNK_CUMSUM_MEM_MULT,
        tiling_row=False,
        safety_margin=SAFETY_MARGIN,
        dtype_size=4,
        fallback=FALLBACK_BS,
        min_block=1,
        max_block=triton.next_power_of_2(S),
    )


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'NT_OFFSET', 'BH_OFFSET'])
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
    NT_OFFSET,
    BH_OFFSET,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_bh = tl.program_id(1).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_g = g + bos * H + i_h + o_t * H
    p_o = o + bos * H + i_h + o_t * H

    # [BT]
    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    if USE_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h).to(tl.float32)
    if USE_A:
        b_A = exp(tl.load(A_log + i_h).to(tl.float32))
    else:
        b_A = 1.0
    if not USE_LOWER_BOUND:
        b_gate = -b_A * softplus(b_g)
    else:
        b_gate = lower_bound * tl.sigmoid(b_A * b_g)
    if REVERSE:
        b_gate = tl.where(m_t, b_gate, 0.0)

    b_o = tl.cumsum(b_gate, axis=0, reverse=REVERSE)
    if USE_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'S_OFFSET', 'NT_OFFSET', 'BH_OFFSET'])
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
    S_OFFSET,
    NT_OFFSET,
    BH_OFFSET,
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
    i_s = tl.program_id(0).to(tl.int64) + S_OFFSET
    i_t = tl.program_id(1).to(tl.int64) + NT_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    o_s = i_s * BS + tl.arange(0, BS)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)
    p_g = g + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_o = o + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]

    # [BT, BS]
    b_g = tl.load(p_g, mask=m_s, other=0.0).to(tl.float32)
    if USE_BIAS:
        b_bias = tl.load(dt_bias + i_h * S + o_s, mask=o_s < S, other=0.0).to(tl.float32)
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
        b_gate = tl.where(m_s, b_gate, 0.0)

    b_o = tl.cumsum(b_gate, axis=0, reverse=REVERSE)
    if USE_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_s)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@triton.jit(do_not_specialize=['T', 'N_SEQS', 'NT_OFFSET', 'H_OFFSET'])
def chunk_gate_cumsum_bwd_scalar_kernel(
    dyg,
    g,
    A_log,
    dt_bias,
    dg,
    dA,
    dbias,
    cu_seqlens,
    lower_bound,
    T,
    N_SEQS,
    NT_OFFSET,
    H_OFFSET,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_h = tl.program_id(1).to(tl.int64) + H_OFFSET

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_dyg = dyg + i_h + o_t * H
    p_g = g + i_h + o_t * H
    p_dg = dg + i_h + o_t * H

    # The packed cumsum only writes rows below the last sequence offset.
    m_valid = m_t
    if IS_VARLEN:
        valid_T = tl.load(cu_seqlens + N_SEQS)
        m_valid = m_valid & (o_t < valid_T)
    b_dyg = tl.load(p_dyg, mask=m_valid, other=0.0).to(tl.float32)
    b_g = tl.load(p_g, mask=m_valid, other=0.0).to(tl.float32)
    if USE_GRAPH:
        # zero graph-padding rows where stage-1 cumsum wrote 0 so NaN/inf in g cannot poison dA/dbias
        b_g = tl.where(b_dyg != 0.0, b_g, 0.0)
    if USE_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h).to(tl.float32)
    if USE_A:
        b_A = exp(tl.load(A_log + i_h).to(tl.float32))
    else:
        b_A = 1.0
    if not USE_LOWER_BOUND:
        b_dg = -b_A * (b_dyg * tl.sigmoid(b_g))
        if USE_A:
            b_dA = b_dyg * (-b_A * softplus(b_g))
    else:
        b_inner = b_A * b_g
        # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
        b_r = tl.exp(-tl.abs(b_inner))
        b_inv = 1.0 / (1.0 + b_r)
        b_dsig = b_r * (b_inv * b_inv)
        b_dg = b_dyg * (lower_bound * b_dsig) * b_A
        if USE_A:
            b_dA = b_dg * b_g

    if IS_VARLEN:
        b_dg = tl.where(m_valid, b_dg, 0.0)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)
    if USE_A:
        if IS_VARLEN:
            b_dA = tl.where(m_valid, b_dA, 0.0)
        tl.store(dA + i_t * H + i_h, tl.sum(b_dA, 0))
    if USE_BIAS:
        tl.store(dbias + i_t * H + i_h, tl.sum(b_dg, 0))


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@triton.jit(do_not_specialize=['T', 'N_SEQS', 'NT_OFFSET', 'H_OFFSET'])
def chunk_gate_cumsum_bwd_vector_kernel(
    dyg,
    g,
    A_log,
    dt_bias,
    dg,
    dA,
    dbias,
    cu_seqlens,
    lower_bound,
    T,
    N_SEQS,
    NT_OFFSET,
    H_OFFSET,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_h = tl.program_id(1).to(tl.int64) + H_OFFSET

    o_t = i_t * BT + tl.arange(0, BT)
    o_s = tl.arange(0, BS)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)
    p_dyg = dyg + i_h * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_g = g + i_h * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_dg = dg + i_h * S + o_t[:, None] * (H * S) + o_s[None, :]

    # The packed cumsum only writes rows below the last sequence offset.
    m_valid = m_s
    if IS_VARLEN:
        valid_T = tl.load(cu_seqlens + N_SEQS)
        m_valid = m_valid & (o_t[:, None] < valid_T)
    b_dyg = tl.load(p_dyg, mask=m_valid, other=0.0).to(tl.float32)
    b_g = tl.load(p_g, mask=m_valid, other=0.0).to(tl.float32)
    if USE_GRAPH:
        # zero graph-padding rows where stage-1 cumsum wrote 0 so NaN/inf in g cannot poison dA/dbias
        b_g = tl.where(b_dyg != 0.0, b_g, 0.0)
    if USE_BIAS:
        b_bias = tl.load(dt_bias + i_h * S + o_s, mask=o_s < S, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]
    if USE_A:
        b_A = exp(tl.load(A_log + i_h).to(tl.float32))
    else:
        b_A = 1.0
    if not USE_LOWER_BOUND:
        b_dg = -b_A * (b_dyg * tl.sigmoid(b_g))
        if USE_A:
            b_dA = b_dyg * (-b_A * softplus(b_g))
    else:
        b_inner = b_A * b_g
        # avoid cancellation in 1 - sigmoid(z) when the bounded gate saturates
        b_r = tl.exp(-tl.abs(b_inner))
        b_inv = 1.0 / (1.0 + b_r)
        b_dsig = b_r * (b_inv * b_inv)
        b_dg = b_dyg * (lower_bound * b_dsig) * b_A
        if USE_A:
            b_dA = b_dg * b_g

    if IS_VARLEN:
        b_dg = tl.where(m_valid, b_dg, 0.0)
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_s)
    if USE_A:
        if IS_VARLEN:
            b_dA = tl.where(m_valid, b_dA, 0.0)
        tl.store(dA + i_t * H + i_h, tl.sum(tl.sum(b_dA, 1), 0))
    if USE_BIAS:
        tl.store(dbias + (i_t * H + i_h) * S + o_s, tl.sum(b_dg, 0), mask=o_s < S)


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
    if NT == 0:
        return o

    kernel_kwargs = dict(
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        o=o,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        lower_bound=lower_bound,
        T=T,
        NT_OFFSET=0,
        BH_OFFSET=0,
        H=H,
        BT=BT,
        REVERSE=reverse,
        USE_GRAPH=use_graph,
    )
    if g.ndim == 3:
        kernel = chunk_gate_cumsum_fwd_scalar_kernel
        grid = (NT, B * H)
        offset_keys = ('NT_OFFSET', 'BH_OFFSET')
    else:
        S = g.shape[3]
        BS = get_chunk_cumsum_bs(BT, S, ub_capacity_bits=get_ub_manager().ub_capacity_bits)
        kernel = chunk_gate_cumsum_fwd_vector_kernel
        grid = (triton.cdiv(S, BS), NT, B * H)
        offset_keys = ('S_OFFSET', 'NT_OFFSET', 'BH_OFFSET')
        kernel_kwargs.update(S_OFFSET=0, S=S, BS=BS)

    launch_grid_chunked(
        kernel=kernel,
        grid=grid,
        offset_keys=offset_keys,
        kernel_kwargs=kernel_kwargs,
        budget=ASCEND_MAX_GRID_DIM,
        compile_kwargs={'num_warps': NUM_WARPS},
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
    # gate parameter reductions read the full capacity, including unused varlen rows
    use_graph = use_graph or (use_gate and cu_seqlens is not None)
    dg_cs = chunk_local_cumsum(
        g=dg,
        chunk_size=chunk_size,
        reverse=reverse,
        scale=scale,
        cu_seqlens=cu_seqlens,
        output_dtype=(output_dtype if (not use_gate and output_dtype is not None) else torch.float),
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )
    if not use_gate:
        return dg_cs, None, None
    if g is None:
        raise ValueError("`g` must be provided when `use_gate=True`.")
    if g.shape != dg.shape:
        raise ValueError(f"Shape mismatch between `g` {g.shape} and `dg` {dg.shape}.")
    if dg.ndim not in (3, 4):
        raise ValueError(f"Unsupported input shape {dg.shape}, expected (B, T, H) or (B, T, H, S)")

    dg_out = torch.empty_like(g, dtype=output_dtype or g.dtype)
    if g.numel() == 0:
        dA = torch.zeros_like(A_log) if A_log is not None else None
        dbias = torch.zeros_like(dt_bias) if dt_bias is not None else None
        return dg_out, dA, dbias

    if dg.ndim == 3:
        H = g.shape[-1]
        T = g.numel() // H
        BT = compute_ub_block_size(
            T,
            GATE_BWD_MEM_MULT,
            safety_margin=SAFETY_MARGIN,
            dtype_size=4,
            fallback=FALLBACK_BT,
            desired=min(triton.next_power_of_2(T), FALLBACK_BT),
        )
        NT = triton.cdiv(T, BT)
        dA = g.new_empty(NT, H, dtype=torch.float32) if A_log is not None else None
        dbias = g.new_empty(NT, H, dtype=torch.float32) if dt_bias is not None else None
        kernel = chunk_gate_cumsum_bwd_scalar_kernel
        extra = {}
    else:
        H, S = g.shape[-2:]
        T = g.numel() // (H * S)
        BT = compute_row_tile_block_size(
            row_dim=T,
            fixed_dim=S,
            memory_multiplier=GATE_BWD_MEM_MULT,
            tiling_row=True,
            safety_margin=SAFETY_MARGIN,
            dtype_size=4,
            fallback=FALLBACK_BT,
            max_block=FALLBACK_BT,
        )
        NT = triton.cdiv(T, BT)
        dA = g.new_empty(NT, H, dtype=torch.float32) if A_log is not None else None
        dbias = g.new_empty(NT, H * S, dtype=torch.float32) if dt_bias is not None else None
        kernel = chunk_gate_cumsum_bwd_vector_kernel
        extra = dict(S=S, BS=triton.next_power_of_2(S))

    launch_grid_chunked(
        kernel=kernel,
        grid=(NT, H),
        offset_keys=('NT_OFFSET', 'H_OFFSET'),
        kernel_kwargs=dict(
            dyg=dg_cs,
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            dg=dg_out,
            dA=dA,
            dbias=dbias,
            cu_seqlens=cu_seqlens,
            lower_bound=lower_bound,
            T=T,
            N_SEQS=len(cu_seqlens) - 1 if cu_seqlens is not None else 0,
            NT_OFFSET=0,
            H_OFFSET=0,
            H=H,
            BT=BT,
            USE_GRAPH=use_graph,
            **extra,
        ),
        budget=ASCEND_MAX_GRID_DIM,
        compile_kwargs={'num_warps': NUM_WARPS},
    )

    dA = dA.sum(0).view_as(A_log).type_as(A_log) if A_log is not None else None
    dbias = dbias.sum(0).view_as(dt_bias).to(dt_bias) if dt_bias is not None else None
    return dg_out, dA, dbias
