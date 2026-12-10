# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fla.ops.cp.comm import send_recv_history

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

    x, cache = send_recv_history(x=x, cp_context=cp_context, length=1)
    if cache is not None:
        cache = cache.squeeze(1)
    return token_shift(
        x=x,
        cu_seqlens=cp_context.cu_seqlens,
        cache=cache,
        output_cache=False,
        chunk_indices=chunk_indices,
        cu_seqlens_cpu=cp_context.cu_seqlens_cpu,
    )
