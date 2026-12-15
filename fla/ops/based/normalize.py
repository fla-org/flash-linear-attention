# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.utils import IS_ASCEND_950, input_guard


def prepare_based_inputs(q, k, v, block_size):
    # Ascend 950 can leave masked gradient lanes undefined in the last backward tile.
    pad = -q.shape[1] % block_size if IS_ASCEND_950 and torch.is_grad_enabled() else 0
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    if pad and (q.requires_grad or k.requires_grad or v.requires_grad):
        q, k, v = (torch.nn.functional.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    return q, k, v


def sum_splits(x: torch.Tensor) -> torch.Tensor:
    return x[0] if x.shape[0] == 1 else x.sum(0)


@triton.jit
def based_normalize_bwd_kernel(
    O, Denom, DY, DO, DZ,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    denom = tl.load(Denom + row)
    lane = tl.arange(0, BV)
    dz = tl.full((BV,), 0, O.dtype.element_ty)
    for block in range(tl.cdiv(V, BV)):
        col = block * BV + lane
        offset = row * V + col
        o = tl.load(O + offset, mask=col < V, other=0)
        dy = tl.load(DY + offset, mask=col < V, other=0).to(o.dtype)
        tl.store(DO + offset, dy / denom, mask=col < V)
        dz -= dy * ((o / denom) / denom)
    tl.store(DZ + row, tl.sum(dz, axis=0))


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
