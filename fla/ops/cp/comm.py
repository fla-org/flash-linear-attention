# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


def all_gather_into_tensor(
    inp: torch.Tensor,
    out: torch.Tensor | None = None,
    group: ProcessGroup | None = None,
    async_op: bool = False
) -> tuple[torch.Tensor, dist.Work | None]:
    """
    All-gather a tensor across ranks.

    Args:
        inp: Input tensor to gather
        out: Optional output tensor of shape [world_size, *inp.shape]
        group: Process group
        async_op: Whether to perform async operation

    Returns:
        Tuple of (output tensor, handle if async_op else None)
    """
    world_size = dist.get_world_size(group=group)
    if out is None:
        out = torch.empty(world_size, *inp.shape, device=inp.device, dtype=inp.dtype)
    handle = dist.all_gather_into_tensor(out, inp, group=group, async_op=async_op)
    return out, handle


def send_recv(
    send_tensor: torch.Tensor,
    group: ProcessGroup | None,
    *,
    reverse: bool = False,
) -> torch.Tensor:
    """Send a tensor to the adjacent rank and receive from the opposite neighbor.

    Example for ``world_size = 4`` with per-rank inputs ``x0..x3``::

        reverse=False (fwd):  [0]  r0 --x0--> r1 --x1--> r2 --x2--> r3
        reverse=True  (bwd):       r0 <--x1-- r1 <--x2-- r2 <--x3-- r3  [0]
    """
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    gathered, _ = all_gather_into_tensor(send_tensor, group=group, async_op=False)
    if not reverse:
        return torch.zeros_like(send_tensor) if rank == 0 else gathered[rank - 1].clone()
    return torch.zeros_like(send_tensor) if rank == world_size - 1 else gathered[rank + 1].clone()
