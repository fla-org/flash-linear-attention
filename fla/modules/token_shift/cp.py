# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fla.modules.token_shift.ops import token_shift_bwd, token_shift_fwd
from fla.ops.cp.comm import send_recv
from fla.ops.utils import prepare_chunk_indices
from fla.utils import input_guard

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


class TokenShiftCPFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        x: torch.Tensor,
        cp_context: FLACPContext,
        chunk_indices: torch.LongTensor | None = None,
        chunk_size: int = 64,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError(f"CP requires input shape [1, T, D], got {tuple(x.shape)}.")
        cu_seqlens = cp_context.cu_seqlens
        cu_seqlens_cpu = cp_context.cu_seqlens_cpu
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )

        group = cp_context.group
        cache = None
        if group is not None:
            prev_last = send_recv(x[0, -1:].contiguous(), group)
            has_prev = not cp_context.is_first_rank and (cp_context.pre_num_conv_tokens or 0) > 0
            if has_prev:
                N = len(cu_seqlens) - 1
                cache = x.new_zeros(N, x.shape[-1])
                cache[0] = prev_last[0]

        y, _ = token_shift_fwd(
            x=x,
            cu_seqlens=cu_seqlens,
            cache=cache,
            output_cache=False,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        ctx.cu_seqlens = cu_seqlens
        ctx.cu_seqlens_cpu = cu_seqlens_cpu
        ctx.chunk_indices = chunk_indices
        ctx.chunk_size = chunk_size
        ctx.group = group
        ctx.output_dcache = cache is not None
        return y

    @staticmethod
    @input_guard
    def backward(
        ctx,
        dy: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        dx, dcache = token_shift_bwd(
            dy=dy,
            dcache_out=None,
            cu_seqlens=ctx.cu_seqlens,
            cu_seqlens_cpu=ctx.cu_seqlens_cpu,
            chunk_indices=ctx.chunk_indices,
            output_dcache=ctx.output_dcache,
            chunk_size=ctx.chunk_size,
        )
        if ctx.group is not None:
            dprev = dcache[0:1].contiguous() if dcache is not None else dx.new_zeros(1, dx.shape[-1])
            recv_grad = send_recv(dprev, ctx.group, reverse=True)
            dx[0, -1].add_(recv_grad[0])
        return dx, None, None, None


@torch.compiler.disable
def token_shift_cp(
    x: torch.Tensor,
    cp_context: FLACPContext,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    """Apply token shift with cross-rank boundary and gradient exchange.

    Args:
        x (torch.Tensor):
            Local input tensor of shape `[1, T, D]`.
        cp_context (FLACPContext):
            CP context containing local `cu_seqlens` and process group metadata.
        chunk_indices (torch.LongTensor, Optional):
            Precomputed chunk indices for variable-length sequences. Default: `None`.

    Returns:
        torch.Tensor:
            Local shifted delta tensor of shape `[1, T, D]`.
    """
    if cp_context is None:
        raise ValueError("`cp_context` must be provided for `token_shift_cp`.")
    if cp_context.cu_seqlens is None:
        raise ValueError("`cp_context.cu_seqlens` must be provided for `token_shift_cp`.")
    return TokenShiftCPFunction.apply(x, cp_context, chunk_indices)
