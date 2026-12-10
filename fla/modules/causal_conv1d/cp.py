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

from fla.ops.cp.comm import exchange_cp_halo, send_recv, send_recv_zigzag
from fla.ops.utils import prepare_chunk_indices

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def _pack_conv_state_row(heads: torch.Tensor, valid_len: int, W: int) -> torch.Tensor:
    """Slice valid head tokens and left-pad `[L, D]` to `[1, D, W]`."""
    L = heads.shape[0]
    src = heads if valid_len == L else heads[L - valid_len:]
    return F.pad(src.T, (W - valid_len, 0)).unsqueeze(0)


def _prepare_initial_state_for_cp(
    x: torch.Tensor,
    weight: torch.Tensor,
    cp_context: FLACPContext,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exchange boundary tokens with neighbors and pack `[N, D, W]` initial state."""
    W = weight.shape[-1]
    group = cp_context.group
    if group is None or W == 1:
        return x, None

    if x.ndim != 3 or x.shape[0] != 1:
        raise ValueError(f"CP requires input shape [1, T, D], got {tuple(x.shape)}.")
    N = len(cp_context.cu_seqlens) - 1
    D = weight.shape[0]

    if cp_context.layout == 'zigzag':
        part_len = cp_context.part_len
        if part_len < W - 1:
            raise ValueError(
                f"zigzag CP requires part_len ({part_len}) >= conv1d_kernel_size - 1 ({W - 1}); "
                "increase total tokens or reduce world size"
            )
        x, front_head, back_head = send_recv_zigzag(x=x, group=group, length=W - 1)
        front_valid = 0 if cp_context.is_first_by_part[0] else min(W - 1, cp_context.pre_num_conv_tokens_by_part[0])
        back_valid = 0 if cp_context.is_first_by_part[1] else min(W - 1, cp_context.pre_num_conv_tokens_by_part[1])
        if front_valid == 0 and back_valid == 0:
            return x, None
        row_front = (
            _pack_conv_state_row(heads=front_head[0], valid_len=front_valid, W=W)
            if front_valid > 0 else x.new_zeros(1, D, W)
        )
        row_back = (
            _pack_conv_state_row(heads=back_head[0], valid_len=back_valid, W=W)
            if back_valid > 0 else x.new_zeros(1, D, W)
        )
        front_num_seqs = cp_context.front_num_seqs
        back_num_seqs = N - front_num_seqs
        parts = [row_front]
        if front_num_seqs > 1:
            parts.append(x.new_zeros(front_num_seqs - 1, D, W))
        parts.append(row_back)
        if back_num_seqs > 1:
            parts.append(x.new_zeros(back_num_seqs - 1, D, W))
        return x, torch.cat(parts, dim=0)

    valid_len = 0 if cp_context.is_first_rank else min(W - 1, cp_context.pre_num_conv_tokens or 0)
    if cp_context.state_method == 'p2p':
        x, heads = exchange_cp_halo(x=x, context=cp_context, length=W - 1)
    else:
        x, heads = send_recv(x=x, group=group, length=W - 1)
    if valid_len == 0:
        return x, None
    row0 = _pack_conv_state_row(heads=heads[0], valid_len=valid_len, W=W)
    return x, torch.cat((row0, x.new_zeros(N - 1, D, W)), dim=0) if N > 1 else row0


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
        raise ValueError("cp_context must be provided for causal_conv1d_cp")

    assert cp_context.conv1d_kernel_size is not None, "conv1d_kernel_size must be provided for causal_conv1d_cp"
    assert cp_context.cu_seqlens is not None, "cu_seqlens must be provided for causal_conv1d_cp"
    if backend == 'mix':
        backend = 'triton'
    if backend not in ('triton', 'cuda'):
        raise ValueError(f"Unsupported CP convolution backend: {backend!r}; expected 'triton', 'cuda', or 'mix'")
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
        chunk_indices = prepare_chunk_indices(
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )

    x, initial_state = _prepare_initial_state_for_cp(x=x, weight=weight, cp_context=cp_context)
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
