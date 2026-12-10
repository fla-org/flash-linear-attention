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

from fla.ops.cp.comm import send_recv, send_recv_zigzag

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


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

    # import here to avoid circular dependency
    from fla.modules.token_shift.ops import token_shift

    cu_seqlens = cp_context.cu_seqlens
    group = cp_context.group
    cache = None
    if group is not None:
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError(f"CP requires input shape [1, T, D], got {tuple(x.shape)}.")
        N = len(cu_seqlens) - 1
        D = x.shape[-1]
        if cp_context.layout == 'zigzag':
            x, front, back = send_recv_zigzag(x=x, group=group, length=1)
            has_front = not cp_context.is_first_by_part[0] and cp_context.pre_num_conv_tokens_by_part[0] > 0
            has_back = not cp_context.is_first_by_part[1] and cp_context.pre_num_conv_tokens_by_part[1] > 0
            if has_front or has_back:
                front_num_seqs = cp_context.front_num_seqs
                back_num_seqs = N - front_num_seqs
                front_cache = F.pad(front[0], (0, 0, 0, front_num_seqs - 1)) if has_front else x.new_zeros(front_num_seqs, D)
                back_cache = F.pad(back[0], (0, 0, 0, back_num_seqs - 1)) if has_back else x.new_zeros(back_num_seqs, D)
                cache = torch.cat((front_cache, back_cache), dim=0)
        else:
            x, recv = send_recv(x=x, group=group, length=1)
            if not cp_context.is_first_rank and (cp_context.pre_num_conv_tokens or 0) > 0:
                cache = F.pad(recv[0], (0, 0, 0, N - 1)) if N > 1 else recv[0]

    return token_shift(
        x=x,
        cu_seqlens=cu_seqlens,
        cache=cache,
        output_cache=False,
        chunk_indices=chunk_indices,
        cu_seqlens_cpu=cp_context.cu_seqlens_cpu,
    )
