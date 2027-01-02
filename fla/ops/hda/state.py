# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# HDA contributions (c) 2027 Vladislav Balashov (XRedMzK), available under MIT or CC BY 4.0.

import math
from typing import NamedTuple

import torch


class HDAState(NamedTuple):
    """HDA 2.0 state per sequence and value head. Only the matrix carries gradients."""

    matrix: torch.Tensor
    tags: torch.Tensor
    meta: torch.Tensor

    @property
    def nbytes(self) -> int:
        return sum(x.nbytes for x in self)


def fields(d: int, dtype: torch.dtype) -> int:
    return 3 + d // 32 + (2 if dtype == torch.float64 else 1)


def validate_offsets(B, T, device, cu_seqlens):
    offsets = None
    if cu_seqlens is not None:
        if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.layout != torch.strided:
            raise TypeError("cu_seqlens must be a strided tensor")
        if B != 1 or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError("Packed HDA requires B = 1 and one-dimensional cu_seqlens with at least two entries")
        if cu_seqlens.dtype not in (torch.int32, torch.int64) or cu_seqlens.device != device:
            raise ValueError("cu_seqlens must be int32 or int64 on the input device")
        offsets = cu_seqlens.tolist()
        if offsets[0] != 0 or offsets[-1] != T or any(x >= y for x, y in zip(offsets, offsets[1:])):
            raise ValueError("cu_seqlens must be strictly increasing from 0 to T")
    return offsets


def validate(q, k, v, g, beta, scale, initial_state, cu_seqlens):
    inputs = (q, k, v, g, beta)
    if any(not isinstance(x, torch.Tensor) or x.layout != torch.strided for x in inputs):
        raise TypeError("HDA expects strided tensors")
    if q.ndim != 4 or q.shape != k.shape or v.ndim != 4 or v.shape != g.shape or beta.shape != v.shape[:-1]:
        raise ValueError("Expected q, k [B,T,H,D], v, g [B,T,HV,D] and beta [B,T,HV]")
    B, T, H, D = q.shape
    HV = v.shape[2]
    if min(B, T, H, HV) < 1 or D not in (64, 128) or HV % H or v.shape != (B, T, HV, D):
        raise ValueError("HDA requires nonempty inputs, D = 64 or 128 and HV divisible by H")
    if q.dtype != k.dtype or q.dtype != v.dtype or v.dtype not in (torch.float32, torch.bfloat16, torch.float64):
        raise TypeError("Expected matching FP32, BF16 or FP64 q, k and v")
    if any(x.dtype not in (v.dtype, torch.float32) for x in (g, beta)):
        raise TypeError("g and beta must use the input dtype or FP32")
    if any(x.device != v.device for x in inputs):
        raise ValueError("All inputs must be on the same device")
    if scale is not None and not math.isfinite(scale):
        raise ValueError("scale must be finite")
    offsets = validate_offsets(B, T, v.device, cu_seqlens)
    n = B if offsets is None else len(offsets) - 1
    if initial_state is not None:
        if not isinstance(initial_state, HDAState):
            raise TypeError("initial_state must be an HDAState")
        dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
        spec = (
            ((n, HV, D, D), dtype),
            ((n, HV, fields(D, dtype), 64), torch.int32),
            ((n, HV, 2), torch.int32),
        )
        for name, x, (shape, dt) in zip(initial_state._fields, initial_state, spec, strict=True):
            if not isinstance(x, torch.Tensor) or x.shape != shape or x.device != v.device or x.dtype != dt:
                raise ValueError(f"Expected state.{name} of shape {shape} and dtype {dt} on {v.device}")
            if x.layout != torch.strided:
                raise ValueError("HDA requires strided state tensors")
    return D ** -0.5 if scale is None else float(scale), offsets


def segmented(function, inputs, initial_state, output_final_state, offsets):
    if offsets is None:
        return function(*inputs, initial_state, output_final_state)
    outputs, states = [], []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        state = None if initial_state is None else HDAState(*(x[i:i+1] for x in initial_state))
        y, state = function(*(x[:, start:end] for x in inputs), state, output_final_state)
        outputs.append(y)
        if output_final_state:
            states.append(state)
    final = HDAState(*(torch.cat(part) for part in zip(*states, strict=True))) if output_final_state else None
    return torch.cat(outputs, dim=1), final
