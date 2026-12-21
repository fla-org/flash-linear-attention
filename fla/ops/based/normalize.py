# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.utils import input_guard


def sum_splits(x: torch.Tensor) -> torch.Tensor:
    return x[0] if x.shape[0] == 1 else x.sum(0)


@triton.jit
def based_normalize_bwd_kernel(
    O, Denom, DY, DO, DZ,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    denom = tl.load(Denom + row).to(tl.float32)
    lane = tl.arange(0, BV)
    dz = tl.zeros((BV,), dtype=tl.float32)
    for block in range(tl.cdiv(V, BV)):
        col = block * BV + lane
        offset = row * V + col
        o = tl.load(O + offset, mask=col < V, other=0).to(tl.float32)
        dy = tl.load(DY + offset, mask=col < V, other=0).to(tl.float32)
        tl.store(DO + offset, (dy / denom).to(DO.dtype.element_ty), mask=col < V)
        dz -= dy * ((o / denom) / denom)
    tl.store(DZ + row, tl.sum(dz, axis=0).to(DZ.dtype.element_ty))


class BasedNormalizeFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, o, z, dtype):
        denom = z + 1e-6
        ctx.save_for_backward(o, denom)
        return torch.div(o, denom.unsqueeze(-1), out=torch.empty_like(o, dtype=dtype))

    @staticmethod
    @input_guard
    def backward(ctx, dy):
        o, denom = ctx.saved_tensors
        do = torch.empty_like(o)
        dz = torch.empty_like(denom)
        if o.numel():
            v = o.shape[-1]
            based_normalize_bwd_kernel[(denom.numel(),)](
                o, denom, dy, do, dz,
                V=v, BV=min(256, triton.next_power_of_2(v)),
            )
        else:
            dz.zero_()
        return do, dz, None
