# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""Validate the full bitmap/indexed QSA contract before loading kernels."""

import math

import torch


def validate(q, k, v, scale, indexed):
    if not math.isfinite(scale) or abs(scale) > math.log(2):
        raise ValueError("scale must be finite with abs(scale) <= log(2)")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise NotImplementedError("This QSA backend requires BF16 inputs")
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape:
        raise ValueError("Requires rank-three Q/K/V and matching K/V")
    rows, heads, dim = q.shape
    if not 17 <= rows <= 513 or dim != 256 or k.shape != (rows, heads // 12, 256):
        raise ValueError("Qualified for T=17..513, dimension 256, and 12Q/1KV or 24Q/2KV")
    if heads not in ((12,) if indexed else (12, 24)):
        raise ValueError("Unsupported QSA head geometry")
    for tensor in (q, k, v):
        if not tensor.is_cuda or tensor.device != q.device or not tensor.is_contiguous() or tensor.data_ptr() % 16:
            raise ValueError("Requires contiguous aligned tensors on one CUDA device")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise ValueError("This QSA backend is forward-only")
    props = torch.cuda.get_device_properties(q.device)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        raise ValueError("Qualified only on B300 SM103 with 148 SMs")


def metadata(tensor, shape, dtype, device):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
        or tensor.data_ptr() % 16 != 0
    ):
        raise ValueError("Unsupported QSA metadata shape, dtype, device, stride or alignment")


def qsa_forward(
    q,
    k,
    v,
    sel_blocks,
    lo,
    hi,
    blk_base,
    tok_base,
    block_first,
    block_last,
    scale=1 / 16,
    block_size=4,
):
    """Compute packed bitmap QSA; see the operator README for metadata preconditions."""
    if block_size != 4:
        raise ValueError("block_size must be 4")
    validate(q, k, v, scale, False)
    if sel_blocks.ndim != 2 or sel_blocks.shape[1] < 1:
        raise ValueError("sel_blocks must be a nonempty block bitmap")
    rows, blocks = q.shape[0], sel_blocks.shape[1]
    metadata(sel_blocks, (rows, blocks), torch.uint8, q.device)
    for tensor in (lo, hi, blk_base, tok_base):
        metadata(tensor, (rows,), torch.int32, q.device)
    for tensor in (block_first, block_last):
        metadata(tensor, (blocks,), torch.int32, q.device)
    from fla.ops.qsa.backends.qsa_cuda.kernel import run

    with torch.cuda.device(q.device):
        return run(q, k, v, sel_blocks, lo, hi, blk_base, tok_base, scale, False)


def qsa_indexed_forward(q, k, v, indices, scale=1 / 16):
    """Compute QSA from four-slot blocks of absolute token indices (-1 is padding)."""
    validate(q, k, v, scale, True)
    if indices.ndim != 2 or not 1 <= indices.shape[1] <= 2052 or indices.shape[1] % 4:
        raise ValueError("indices width must be a positive multiple of four, at most 2052")
    metadata(indices, (q.shape[0], indices.shape[1]), torch.int32, q.device)
    dummy = indices.view(-1)[: q.shape[0]]
    from fla.ops.qsa.backends.qsa_cuda.kernel import run

    with torch.cuda.device(q.device):
        return run(q, k, v, indices, dummy, dummy, dummy, dummy, scale, True)
