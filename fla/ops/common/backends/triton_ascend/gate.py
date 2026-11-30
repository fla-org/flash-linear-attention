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
    _gate_bwd,
    _gate_fwd,
    chunk_gate_cumsum_bwd,
    chunk_gate_cumsum_fwd,
    fused_beta_sigmoid_bwd,
    fused_beta_sigmoid_fwd,
)
from fla.ops.utils.cumsum import chunk_local_cumsum
from fla.ops.utils.index import prepare_chunk_indices
from fla.ops.utils.op import exp
from fla.utils import input_guard
from fla.utils.ascend_ub_manager import (
    ASCEND_MAX_GRID_DIM,
    compute_activation_block_size,
    compute_row_tile_block_size,
    compute_ub_block_size,
    get_ub_manager,
    max_grid_axis_chunks,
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


def _get_gate_bwd_bt_scalar(T: int) -> int:
    return compute_ub_block_size(
        T,
        GATE_BWD_MEM_MULT,
        safety_margin=SAFETY_MARGIN,
        dtype_size=4,
        fallback=FALLBACK_BT,
        desired=min(triton.next_power_of_2(T), FALLBACK_BT),
    )


def _get_gate_bwd_bt_vector(T: int, S: int) -> int:
    return compute_row_tile_block_size(
        row_dim=T,
        fixed_dim=S,
        memory_multiplier=GATE_BWD_MEM_MULT,
        tiling_row=True,
        safety_margin=SAFETY_MARGIN,
        dtype_size=4,
        fallback=FALLBACK_BT,
        max_block=FALLBACK_BT,
    )


@triton.heuristics({
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_gate_cumsum_fwd_scalar_kernel_npu(
    g,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    NT_OFFSET: tl.constexpr,
    BH_OFFSET: tl.constexpr,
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
        T = (eos - bos).to(tl.int32)
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = (o_t >= 0) & (o_t < T)
    p_g = g + bos * H + i_h + o_t * H
    p_o = o + bos * H + i_h + o_t * H

    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h).to(tl.float32)
    b_A = exp(tl.load(A_log + i_h).to(tl.float32)) if HAS_A else 1.0
    b_gate = _gate_fwd(b_g, b_A, lower_bound, USE_LOWER_BOUND)

    if REVERSE:
        b_gate = tl.where(m_t, b_gate, 0.0)
        b_o = tl.cumsum(b_gate, axis=0, reverse=True)
    else:
        b_o = tl.cumsum(b_gate, axis=0)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)


@triton.heuristics({
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'HAS_SCALE': lambda args: args['scale'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_gate_cumsum_fwd_vector_kernel_npu(
    g,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    NT_OFFSET: tl.constexpr,
    BH_OFFSET: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_s = tl.program_id(0).to(tl.int64)
    i_t = tl.program_id(1).to(tl.int64) + NT_OFFSET
    i_bh = tl.program_id(2).to(tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = (o_t >= 0) & (o_t < T)
    o_s = i_s * BS + tl.arange(0, BS)
    m_s = (o_s >= 0) & (o_s < S)
    m_p = m_t[:, None] & m_s[None, :]
    p_g = g + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_o = o + (bos * H + i_h) * S + o_t[:, None] * (H * S) + o_s[None, :]

    b_g = tl.load(p_g, mask=m_p, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_bias = tl.load(dt_bias + i_h * S + o_s, mask=m_s, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]
    b_A = exp(tl.load(A_log + i_h).to(tl.float32)) if HAS_A else 1.0
    b_gate = _gate_fwd(b_g, b_A, lower_bound, USE_LOWER_BOUND)

    if REVERSE:
        b_gate = tl.where(m_p, b_gate, 0.0)
        b_o = tl.cumsum(b_gate, axis=0, reverse=True)
    else:
        b_o = tl.cumsum(b_gate, axis=0)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_p)


@triton.heuristics({
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_gate_bwd_scalar_kernel_npu(
    g,
    A_log,
    dt_bias,
    dyg,
    dg,
    dA,
    dbias,
    lower_bound,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    NT_OFFSET: tl.constexpr,
    H_OFFSET: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_h = tl.program_id(1).to(tl.int64) + H_OFFSET

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = (o_t >= 0) & (o_t < T)
    p_g = g + i_h + o_t * H
    p_dg = dg + i_h + o_t * H
    p_dyg = dyg + i_h + o_t * H

    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    b_dyg = tl.load(p_dyg, mask=m_t, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h).to(tl.float32)
    b_A = exp(tl.load(A_log + i_h).to(tl.float32)) if HAS_A else 1.0
    b_dg, b_dA = _gate_bwd(b_g, b_dyg, b_A, lower_bound, HAS_A, USE_LOWER_BOUND)

    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_t)
    if HAS_A:
        tl.store(dA + i_t * H + i_h, tl.sum(b_dA, 0))
    if HAS_BIAS:
        tl.store(dbias + i_t * H + i_h, tl.sum(b_dg, 0))


@triton.heuristics({
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_gate_bwd_vector_kernel_npu(
    g,
    A_log,
    dt_bias,
    dyg,
    dg,
    dA,
    dbias,
    lower_bound,
    T,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    NT_OFFSET: tl.constexpr,
    H_OFFSET: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64) + NT_OFFSET
    i_h = tl.program_id(1).to(tl.int64) + H_OFFSET

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = (o_t >= 0) & (o_t < T)
    o_s = tl.arange(0, BS)
    m_s = (o_s >= 0) & (o_s < S)
    m_p = m_t[:, None] & m_s[None, :]
    p_g = g + i_h * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_dg = dg + i_h * S + o_t[:, None] * (H * S) + o_s[None, :]
    p_dyg = dyg + i_h * S + o_t[:, None] * (H * S) + o_s[None, :]

    b_g = tl.load(p_g, mask=m_p, other=0.0).to(tl.float32)
    b_dyg = tl.load(p_dyg, mask=m_p, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_bias = tl.load(dt_bias + i_h * S + o_s, mask=m_s, other=0.0).to(tl.float32)
        b_g = b_g + b_bias[None, :]
    b_A = exp(tl.load(A_log + i_h).to(tl.float32)) if HAS_A else 1.0
    b_dg, b_dA = _gate_bwd(b_g, b_dyg, b_A, lower_bound, HAS_A, USE_LOWER_BOUND)

    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_p)
    if HAS_A:
        tl.store(dA + i_t * H + i_h, tl.sum(tl.sum(b_dA, 1), 0))
    if HAS_BIAS:
        tl.store(dbias + (i_t * H + i_h) * S + o_s, tl.sum(b_dg, 0), mask=m_s)


def _launch_gate_chunk_cumsum_scalar(
    *,
    g: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    o: torch.Tensor,
    scale: float | None,
    cu_seqlens: torch.LongTensor | None,
    chunk_indices: torch.LongTensor | None,
    lower_bound: float | None,
    T: int,
    B: int,
    H: int,
    BT: int,
    NT: int,
    reverse: bool,
    use_graph: bool,
) -> None:
    bh_total = B * H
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
        H=H,
        BT=BT,
        REVERSE=reverse,
        USE_GRAPH=use_graph,
        num_warps=NUM_WARPS,
    )
    max_nt = max_grid_axis_chunks(NT, bh_total, max_grid=ASCEND_MAX_GRID_DIM)
    for nt_off in range(0, NT, max_nt):
        nt_len = min(max_nt, NT - nt_off)
        if cu_seqlens is not None:
            kernel_kwargs['chunk_indices'] = chunk_indices[nt_off:nt_off + nt_len]
            kernel_kwargs['NT_OFFSET'] = 0
        else:
            kernel_kwargs['chunk_indices'] = chunk_indices
            kernel_kwargs['NT_OFFSET'] = nt_off
        max_bh = max_grid_axis_chunks(bh_total, nt_len, max_grid=ASCEND_MAX_GRID_DIM)
        for bh_off in range(0, bh_total, max_bh):
            bh_len = min(max_bh, bh_total - bh_off)
            kernel_kwargs['BH_OFFSET'] = bh_off
            chunk_gate_cumsum_fwd_scalar_kernel_npu[(nt_len, bh_len)](**kernel_kwargs)


def _launch_gate_chunk_cumsum_vector(
    *,
    g: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    o: torch.Tensor,
    scale: float | None,
    cu_seqlens: torch.LongTensor | None,
    chunk_indices: torch.LongTensor | None,
    lower_bound: float | None,
    T: int,
    B: int,
    H: int,
    S: int,
    BT: int,
    BS: int,
    NT: int,
    reverse: bool,
    use_graph: bool,
) -> None:
    bh_total = B * H
    ns = triton.cdiv(S, BS)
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
        H=H,
        S=S,
        BT=BT,
        BS=BS,
        REVERSE=reverse,
        USE_GRAPH=use_graph,
        num_warps=NUM_WARPS,
    )
    max_nt = max_grid_axis_chunks(NT, ns * bh_total, max_grid=ASCEND_MAX_GRID_DIM)
    for nt_off in range(0, NT, max_nt):
        nt_len = min(max_nt, NT - nt_off)
        if cu_seqlens is not None:
            kernel_kwargs['chunk_indices'] = chunk_indices[nt_off:nt_off + nt_len]
            kernel_kwargs['NT_OFFSET'] = 0
        else:
            kernel_kwargs['chunk_indices'] = chunk_indices
            kernel_kwargs['NT_OFFSET'] = nt_off
        max_bh = max_grid_axis_chunks(bh_total, ns * nt_len, max_grid=ASCEND_MAX_GRID_DIM)
        for bh_off in range(0, bh_total, max_bh):
            bh_len = min(max_bh, bh_total - bh_off)
            kernel_kwargs['BH_OFFSET'] = bh_off
            chunk_gate_cumsum_fwd_vector_kernel_npu[(ns, nt_len, bh_len)](**kernel_kwargs)


def _launch_gate_bwd(kernel, *, NT: int, H: int, kernel_kwargs: dict) -> None:
    max_nt = max_grid_axis_chunks(NT, H, max_grid=ASCEND_MAX_GRID_DIM)
    for nt_off in range(0, NT, max_nt):
        nt_len = min(max_nt, NT - nt_off)
        max_h = max_grid_axis_chunks(H, nt_len, max_grid=ASCEND_MAX_GRID_DIM)
        for h_off in range(0, H, max_h):
            h_len = min(max_h, H - h_off)
            kernel[(nt_len, h_len)](
                **kernel_kwargs,
                NT_OFFSET=nt_off,
                H_OFFSET=h_off,
            )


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

    if g.ndim == 3:
        _launch_gate_chunk_cumsum_scalar(
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            o=o,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            B=B,
            H=H,
            BT=BT,
            NT=NT,
            reverse=reverse,
            use_graph=use_graph,
        )
    else:
        S = g.shape[3]
        BS = get_chunk_cumsum_bs(BT, S, ub_capacity_bits=get_ub_manager().ub_capacity_bits)
        _launch_gate_chunk_cumsum_vector(
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            o=o,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
            T=T,
            B=B,
            H=H,
            S=S,
            BT=BT,
            BS=BS,
            NT=NT,
            reverse=reverse,
            use_graph=use_graph,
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
        BT = _get_gate_bwd_bt_scalar(T)
        NT = triton.cdiv(T, BT)
        dA = g.new_empty(NT, H, dtype=torch.float32) if A_log is not None else None
        dbias = g.new_empty(NT, H, dtype=torch.float32) if dt_bias is not None else None
        _launch_gate_bwd(
            chunk_gate_bwd_scalar_kernel_npu,
            NT=NT,
            H=H,
            kernel_kwargs=dict(
                g=g,
                A_log=A_log,
                dt_bias=dt_bias,
                dyg=dg_cs,
                dg=dg_out,
                dA=dA,
                dbias=dbias,
                lower_bound=lower_bound,
                T=T,
                H=H,
                BT=BT,
                num_warps=NUM_WARPS,
            ),
        )
    else:
        H, S = g.shape[-2:]
        T = g.numel() // (H * S)
        BT = _get_gate_bwd_bt_vector(T, S)
        NT = triton.cdiv(T, BT)
        dA = g.new_empty(NT, H, dtype=torch.float32) if A_log is not None else None
        dbias = g.new_empty(NT, H * S, dtype=torch.float32) if dt_bias is not None else None
        _launch_gate_bwd(
            chunk_gate_bwd_vector_kernel_npu,
            NT=NT,
            H=H,
            kernel_kwargs=dict(
                g=g,
                A_log=A_log,
                dt_bias=dt_bias,
                dyg=dg_cs,
                dg=dg_out,
                dA=dA,
                dbias=dbias,
                lower_bound=lower_bound,
                T=T,
                H=H,
                S=S,
                BT=BT,
                BS=triton.next_power_of_2(S),
                num_warps=NUM_WARPS,
            ),
        )

    dA = dA.sum(0).view_as(A_log).type_as(A_log) if A_log is not None else None
    dbias = dbias.sum(0).view_as(dt_bias).to(dt_bias) if dt_bias is not None else None
    return dg_out, dA, dbias
