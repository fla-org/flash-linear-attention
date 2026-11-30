# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Shared gate kernels for Ascend NPU."""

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
from fla.utils import input_guard
from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM, compute_activation_block_size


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


def _chunk_gate_cumsum_fwd_npu_verifier(
    g: torch.Tensor,
    chunk_size: int,
    scale: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    reverse: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    use_gate: bool = True,
    use_graph: bool = False,
) -> tuple[bool, str | None]:
    if not use_gate:
        return True, None
    if reverse:
        return False, "TritonAscend chunk_gate_cumsum_fwd does not support reverse=True with use_gate=True"
    if g.ndim == 3:
        if A_log is None:
            return False, "TritonAscend 3D chunk_gate_cumsum_fwd requires A_log"
        if lower_bound is not None:
            return False, "TritonAscend 3D chunk_gate_cumsum_fwd does not support lower_bound"
        if use_graph:
            return False, "TritonAscend 3D chunk_gate_cumsum_fwd does not support use_graph=True"
        return True, None
    if g.ndim == 4:
        return True, None
    return False, f"Unsupported input ndim {g.ndim}"


@register(chunk_gate_cumsum_fwd, backend=TritonAscendBackend, verifier=_chunk_gate_cumsum_fwd_npu_verifier)
@input_guard
def chunk_gate_cumsum_fwd_npu(
    g: torch.Tensor,
    chunk_size: int,
    scale: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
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
    if g.ndim == 3:
        from fla.ops.gated_delta_rule.backends.triton_ascend.gate import gdn_gate_chunk_cumsum_npu

        return gdn_gate_chunk_cumsum_npu(
            g=g,
            A_log=A_log,
            chunk_size=chunk_size,
            scale=scale,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=output_dtype,
        )
    from fla.ops.kda.backends.triton_ascend.gate import kda_gate_chunk_cumsum_npu

    return kda_gate_chunk_cumsum_npu(
        g=g,
        A_log=A_log,
        chunk_size=chunk_size,
        scale=scale,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        output_dtype=output_dtype,
        chunk_indices=chunk_indices,
        lower_bound=lower_bound,
        use_graph=use_graph,
    )


def _chunk_gate_cumsum_bwd_npu_verifier(
    dg: torch.Tensor,
    chunk_size: int,
    g: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    scale: float | None = None,
    reverse: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = None,
    use_gate: bool = True,
    use_graph: bool = False,
) -> tuple[bool, str | None]:
    if not use_gate:
        return True, None
    if g is None:
        return False, "g must be provided when use_gate=True"
    if dg.ndim == 3:
        if A_log is None:
            return False, "TritonAscend 3D chunk_gate_cumsum_bwd requires A_log"
        if lower_bound is not None:
            return False, "TritonAscend 3D chunk_gate_cumsum_bwd does not support lower_bound"
        if use_graph:
            return False, "TritonAscend 3D chunk_gate_cumsum_bwd does not support use_graph=True"
        return True, None
    if dg.ndim == 4:
        return True, None
    return False, f"Unsupported input ndim {dg.ndim}"


@register(chunk_gate_cumsum_bwd, backend=TritonAscendBackend, verifier=_chunk_gate_cumsum_bwd_npu_verifier)
@input_guard
def chunk_gate_cumsum_bwd_npu(
    dg: torch.Tensor,
    chunk_size: int,
    g: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    scale: float | None = None,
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
    if dg.ndim == 3:
        from fla.ops.gated_delta_rule.backends.triton_ascend.gate import gdn_gate_bwd_npu

        dg_out, dA, dbias = gdn_gate_bwd_npu(g=g, A_log=A_log, dt_bias=dt_bias, dyg=dg_cs)
    else:
        from fla.ops.kda.backends.triton_ascend.gate import kda_gate_bwd_npu

        dg_out, dA, dbias = kda_gate_bwd_npu(
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            dyg=dg_cs,
            lower_bound=lower_bound,
        )
    if output_dtype is not None and dg_out.dtype != output_dtype:
        dg_out = dg_out.to(output_dtype)
    return dg_out, dA, dbias
