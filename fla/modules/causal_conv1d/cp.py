# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fla.ops.cp.comm import send_recv_history
from fla.ops.utils import prepare_chunk_indices
from fla.utils import input_guard

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


@torch.compiler.disable
@input_guard(no_guard_contiguous=['x'])
def causal_conv1d_cp(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    chunk_indices: torch.Tensor | None = None,
    cp_context: FLACPContext | None = None,
    chunk_size: int | None = None,
    backend: str = 'triton',
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply causal convolution with cross-rank history and gradient exchange.

    Args:
        x (torch.Tensor):
            Local input of shape `[1, T, D]`.
        weight (torch.Tensor):
            Convolution weights of shape `[D, W]`.
        bias (torch.Tensor, Optional):
            Bias of shape `[D]`. Default: `None`.
        activation (str, Optional):
            Output activation: `None`, `silu`, or `swish`. Default: `None`.
        chunk_indices (torch.Tensor, Optional):
            Precomputed chunk indices for the Triton backend. Default: `None`.
        cp_context (FLACPContext, Optional):
            Required CP context with cumulative sequence lengths and convolution width. Default: `None`.
        chunk_size (int, Optional):
            Triton chunk size; `None` selects 64. Default: `None`.
        backend (str, Optional):
            Convolution backend: `triton`, `cuda`, or `mix`. `mix` retains the Triton CP path.
            CUDA requires contiguous layout, width 2–4, and at least `W - 1` tokens per rank. Default: `'triton'`.
        residual (torch.Tensor, Optional):
            Residual added to the output, of shape `[1, T, D]`. Default: `None`.

    Returns:
        torch.Tensor:
            Local output of shape `[1, T, D]`.
    """
    if cp_context is None:
        raise ValueError("`cp_context` must be provided for `causal_conv1d_cp`.")
    if cp_context.conv1d_kernel_size is None:
        raise ValueError("`cp_context.conv1d_kernel_size` must be provided for `causal_conv1d_cp`.")
    if cp_context.cu_seqlens is None:
        raise ValueError("`cp_context.cu_seqlens` must be provided for `causal_conv1d_cp`.")
    if backend == 'mix':
        backend = 'triton'
    if backend not in ('triton', 'cuda'):
        raise ValueError(f"Unsupported CP convolution backend: {backend!r}; expected 'triton', 'cuda', or 'mix'.")
    if backend == 'cuda':
        from fla.modules.causal_conv1d.backends.cuda.cp import causal_conv1d_cuda_cp

        return causal_conv1d_cuda_cp(
            x=x,
            weight=weight,
            bias=bias,
            residual=residual,
            activation=activation,
            cp_context=cp_context,
        )

    # import here to avoid circular dependency
    from fla.modules.causal_conv1d.ops import CausalConv1dFunction

    chunk_size = chunk_size or 64
    cu_seqlens = cp_context.cu_seqlens
    cu_seqlens_cpu = cp_context.cu_seqlens_cpu
    if chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

    x, initial_state = send_recv_history(x=x, cp_context=cp_context, length=weight.shape[-1] - 1)
    if initial_state is not None:
        initial_state = F.pad(initial_state.transpose(1, 2), (1, 0))

    y, _ = CausalConv1dFunction.apply(
        x,
        weight,
        bias,
        residual,
        initial_state,
        False,
        activation,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        chunk_size,
    )
    return y
