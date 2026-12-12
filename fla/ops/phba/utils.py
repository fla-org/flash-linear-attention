# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""PHBA input validation and gradient alignment."""

from __future__ import annotations

import torch

ALIGNMENT_BYTES = 16


def fail(reason: str, message: str) -> RuntimeError:
    return RuntimeError(f"[{reason}] {message}")


def prepare_grad_output(grad_out: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Validate the output gradient and copy unaligned views into fresh storage.

    A contiguous view can still be unaligned; contiguity alone does not satisfy the alignment contract.
    """
    if grad_out.dtype != out.dtype:
        raise fail("dtype_mismatch", f"dO dtype {grad_out.dtype} does not match output dtype {out.dtype}")
    if tuple(grad_out.shape) != tuple(out.shape):
        raise fail("invalid_shape", f"dO shape {tuple(grad_out.shape)} does not match output shape {tuple(out.shape)}")
    if grad_out.stride(-1) == 1 and grad_out.data_ptr() % ALIGNMENT_BYTES == 0:
        return grad_out
    fresh = torch.empty(grad_out.shape, dtype=grad_out.dtype, device=grad_out.device)
    fresh.copy_(grad_out)
    return fresh
