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

from fla.utils import input_guard

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from fla.ops.cp.context import FLACPContext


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


def _send_recv(
    x: torch.Tensor,
    group: ProcessGroup | None = None,
    reverse: bool = False,
) -> tuple[torch.Tensor, bool]:
    group = dist.group.WORLD if group is None else group
    world_size = dist.get_world_size(group=group)
    if world_size == 1:
        return torch.zeros_like(x), False

    rank = dist.get_rank(group=group)
    if not reverse:
        send_peer = rank + 1 if rank < world_size - 1 else None
        recv_peer = rank - 1 if rank > 0 else None
    else:
        send_peer = rank - 1 if rank > 0 else None
        recv_peer = rank + 1 if rank < world_size - 1 else None

    # sparse splits dispatch coalesced neighbor send/recv on the group communicator in one call
    in_splits = [1 if i == send_peer else 0 for i in range(world_size)]
    out_splits = [1 if i == recv_peer else 0 for i in range(world_size)]
    send_buf = x.unsqueeze(0) if send_peer is not None else x.new_empty(0, *x.shape)
    recv_buf = x.new_empty(1, *x.shape) if recv_peer is not None else x.new_empty(0, *x.shape)
    dist.all_to_all_single(
        output=recv_buf,
        input=send_buf,
        output_split_sizes=out_splits,
        input_split_sizes=in_splits,
        group=group,
    )
    if recv_peer is None:
        return torch.zeros_like(x), False
    return recv_buf.squeeze(0), True


def _send_recv_zigzag(
    front: torch.Tensor,
    back: torch.Tensor,
    group: ProcessGroup | None = None,
    reverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, bool, bool]:
    group = dist.group.WORLD if group is None else group
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)
    send_next, send_prev = (back, front) if reverse else (front, back)
    if world_size == 1:
        if reverse:
            return send_next.clone(), torch.zeros_like(send_next), True, False
        return torch.zeros_like(send_next), send_next.clone(), False, True

    in_splits = [0] * world_size
    out_splits = [0] * world_size
    if rank == 0:
        in_splits[1] = 1
        out_splits[1] = 1
        send_buf = send_next.unsqueeze(0)
        recv_buf = send_next.new_empty(1, *send_next.shape)
    elif rank == world_size - 1:
        in_splits[rank - 1] = 1
        out_splits[rank - 1] = 1
        send_buf = send_prev.unsqueeze(0)
        recv_buf = send_prev.new_empty(1, *send_prev.shape)
    else:
        in_splits[rank - 1] = 1
        in_splits[rank + 1] = 1
        out_splits[rank - 1] = 1
        out_splits[rank + 1] = 1
        send_buf = torch.stack((send_prev, send_next), dim=0)
        recv_buf = send_buf.new_empty(2, *send_next.shape)

    dist.all_to_all_single(
        output=recv_buf,
        input=send_buf,
        output_split_sizes=out_splits,
        input_split_sizes=in_splits,
        group=group,
    )

    if rank == 0:
        recv_prev = torch.zeros_like(send_next)
        recv_next = recv_buf[0]
    elif rank == world_size - 1:
        recv_prev = recv_buf[0]
        recv_next = send_next.clone()
    else:
        recv_prev = recv_buf[0]
        recv_next = recv_buf[1]

    if reverse:
        return recv_next, recv_prev, True, rank > 0
    return recv_prev, recv_next, rank > 0, True


class SendRecvFunction(torch.autograd.Function):

    @staticmethod
    @input_guard(no_guard_contiguous=['x'])
    def forward(
        ctx,
        x: torch.Tensor,
        group: ProcessGroup | None = None,
        length: int | None = None,
        dim: int = 1,
        reverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ctx.group = group
        ctx.length = length
        ctx.reverse = reverse
        if length is None:
            recv, _ = _send_recv(x=x.contiguous(), group=group, reverse=reverse)
            return recv

        dim = dim % x.ndim
        T = x.shape[dim]
        if length <= 0:
            raise ValueError(f"`length` must be positive, got {length}.")
        if length > T:
            raise ValueError(f"Dimension {dim} size ({T}) must be at least `length` ({length}).")

        start = 0 if reverse else T - length
        boundary = x.narrow(dim, start, length).contiguous()
        recv, _ = _send_recv(x=boundary, group=group, reverse=reverse)

        ctx.dim = dim
        ctx.start = start
        ctx.x_shape = x.shape
        ctx.boundary_shape = boundary.shape
        return x.view_as(x), recv

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def backward(
        ctx,
        *grads: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None, None, None]:
        if ctx.length is None:
            (drecv,) = grads
            dx, _ = _send_recv(x=drecv.contiguous(), group=ctx.group, reverse=not ctx.reverse)
            return dx, None, None, None, None

        dx, drecv = grads
        if drecv is None:
            drecv = dx.new_zeros(ctx.boundary_shape)
        else:
            drecv = drecv.contiguous()
        dboundary, has_recv = _send_recv(x=drecv, group=ctx.group, reverse=not ctx.reverse)
        if dx is None:
            dx = dboundary.new_zeros(ctx.x_shape)
        elif has_recv and any(s == 0 for s in dx.stride()):
            dx = dx.clone()
        if has_recv:
            dx.narrow(ctx.dim, ctx.start, ctx.length).add_(dboundary)
        return dx, None, None, None, None


def send_recv(
    x: torch.Tensor,
    group: ProcessGroup | None = None,
    *,
    length: int | None = None,
    dim: int = 1,
    reverse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exchange a tensor or its boundary slice with adjacent ranks via differentiable neighbor communication.

    When `length` is `None`, the full tensor `x` is sent and `recv` is returned.
    When `length` is specified, the boundary slice of `length` elements along `dim` is exchanged and `(x_view, recv)`
    is returned so backward merges the neighbor gradient directly into `dx` without `SliceBackward` full-tensor allocation.
    In `length` mode, `dx` is updated in place on the boundary slice, so `x_view` should feed an op returning an unshared `dx`.

    Example for `world_size = 4` with per-rank inputs `x0..x3`:

        reverse=False (fwd):  [0]  r0 --x0--> r1 --x1--> r2 --x2--> r3
        reverse=True  (bwd):       r0 <--x1-- r1 <--x2-- r2 <--x3-- r3  [0]

    Args:
        x (torch.Tensor):
            Local tensor to exchange, or full sequence tensor when `length` is provided.
        group (ProcessGroup, Optional):
            Process group for communication. Uses `dist.group.WORLD` when `None`. Default: `None`.
        length (int, Optional):
            Number of boundary elements along `dim` to exchange; exchanges the full tensor when `None`. Default: `None`.
        dim (int, Optional):
            Dimension along which `x` is sliced when `length` is specified. Default: 1.
        reverse (bool, Optional):
            Whether to send to `rank - 1` and receive from `rank + 1` (using leading elements when `length` is set).
            Default: `False`.

    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            Received tensor `recv` when `length` is `None`, or `(x_view, recv)` when `length` is provided.
    """
    return SendRecvFunction.apply(x, group, length, dim, reverse)


class SendRecvZigzagFunction(torch.autograd.Function):

    @staticmethod
    @input_guard(no_guard_contiguous=['x'])
    def forward(
        ctx,
        x: torch.Tensor,
        group: ProcessGroup | None = None,
        length: int = 1,
        dim: int = 1,
        reverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dim = dim % x.ndim
        T = x.shape[dim]
        if length <= 0:
            raise ValueError(f"`length` must be positive, got {length}.")
        if T % 2 != 0:
            raise ValueError(f"Dimension {dim} size ({T}) must be even for zigzag exchange.")
        part_len = T // 2
        if length > part_len:
            raise ValueError(f"Zigzag half-length ({part_len}) must be at least `length` ({length}).")

        front_start = 0 if reverse else part_len - length
        back_start = part_len if reverse else T - length
        front = x.narrow(dim, front_start, length).contiguous()
        back = x.narrow(dim, back_start, length).contiguous()
        front_recv, back_recv, _, _ = _send_recv_zigzag(front=front, back=back, group=group, reverse=reverse)

        ctx.group = group
        ctx.dim = dim
        ctx.front_start = front_start
        ctx.back_start = back_start
        ctx.length = length
        ctx.reverse = reverse
        ctx.x_shape = x.shape
        ctx.boundary_shape = front.shape
        return x.view_as(x), front_recv, back_recv

    @staticmethod
    @input_guard(no_guard_contiguous=['dx'])
    def backward(
        ctx,
        dx: torch.Tensor | None,
        dfront: torch.Tensor | None,
        dback: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None, None, None]:
        ref = dx if dx is not None else (dfront if dfront is not None else dback)
        if dfront is None:
            dfront = ref.new_zeros(ctx.boundary_shape)
        if dback is None:
            dback = ref.new_zeros(ctx.boundary_shape)
        dfront_tail, dback_tail, has_front, has_back = _send_recv_zigzag(
            front=dfront,
            back=dback,
            group=ctx.group,
            reverse=not ctx.reverse,
        )
        if dx is None:
            dx = dfront_tail.new_zeros(ctx.x_shape)
        elif (has_front or has_back) and any(s == 0 for s in dx.stride()):
            dx = dx.clone()
        if has_front:
            dx.narrow(ctx.dim, ctx.front_start, ctx.length).add_(dfront_tail)
        if has_back:
            dx.narrow(ctx.dim, ctx.back_start, ctx.length).add_(dback_tail)
        return dx, None, None, None, None


def send_recv_zigzag(
    x: torch.Tensor,
    group: ProcessGroup | None = None,
    *,
    length: int,
    dim: int = 1,
    reverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exchange front and back zigzag boundary slices of `x` along `dim` with adjacent chain neighbors.

    Rank `r` holds chain slots `r` (first half along `dim`) and `2 * world_size - 1 - r` (second half along `dim`).
    Returns `(x_view, front_recv, back_recv)` so backward merges both neighbor gradients in place into `dx` without
    `SliceBackward` full-tensor allocation; `x_view` should feed an op returning an unshared `dx`.

    Example for `world_size = 4` (chain `f0 -> f1 -> f2 -> f3 -> b3 -> b2 -> b1 -> b0`):

        reverse=False (fwd, returns `(x_view, front_recv, back_recv)`):
            front:  [0]  r0 --f0--> r1 --f1--> r2 --f2--> r3
                                                           | local copy (f3 -> b3)
            back:        r0 <--b1-- r1 <--b2-- r2 <--b3-- r3

        reverse=True  (bwd, accumulates `(dfront, dback)` into `dx`):
            front:       r0 <--df1- r1 <--df2- r2 <--df3- r3
                                                           ^ local copy (db3 -> df3)
            back:   [0]  r0 --db0-> r1 --db1-> r2 --db2-> r3

    Args:
        x (torch.Tensor):
            Local zigzag sequence tensor whose size along `dim` is `2 * part_len`.
        group (ProcessGroup, Optional):
            Process group for communication. Uses `dist.group.WORLD` when `None`. Default: `None`.
        length (int):
            Number of boundary elements per half along `dim` to exchange.
        dim (int, Optional):
            Dimension along which `x` is partitioned. Default: 1.
        reverse (bool, Optional):
            Whether to perform the reverse-direction chain exchange. Default: `False`.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            `(x_view, front_recv, back_recv)` where `x_view` shares storage with `x`.
    """
    return SendRecvZigzagFunction.apply(x, group, length, dim, reverse)


def check_p2p_backend(group: ProcessGroup, device: torch.device) -> None:
    """Reject unsupported transports before posting any point-to-point operation."""
    if device.type != 'npu' or dist.get_backend(group) != 'hccl':
        raise NotImplementedError("State P2P currently requires the Ascend HCCL backend.")


def _exchange_cp_halo(
    tensor: torch.Tensor,
    group: ProcessGroup,
    is_first_rank: bool,
    is_last_rank: bool,
    forward: bool,
) -> torch.Tensor:
    rank = dist.get_rank(group)
    source = rank - 1 if forward else rank + 1
    target = rank + 1 if forward else rank - 1
    receive = not (is_first_rank if forward else is_last_rank)
    send = not (is_last_rank if forward else is_first_rank)
    incoming = torch.zeros_like(tensor)
    handles = []
    if receive:
        handles.append(dist.irecv(incoming, dist.get_global_rank(group, source), group=group))
    if send:
        handles.append(dist.isend(tensor, dist.get_global_rank(group, target), group=group))
    for handle in handles:
        handle.wait()
    return incoming


class ExchangeCPHaloFunction(torch.autograd.Function):

    @staticmethod
    @input_guard(no_guard_contiguous=['x'])
    def forward(
        ctx,
        x: torch.Tensor,
        context: FLACPContext,
        length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T = x.shape[1]
        if length <= 0:
            raise ValueError(f"`length` must be positive, got {length}.")
        if length > T:
            raise ValueError("Neighbor halo exchange requires at least kernel_size - 1 local tokens.")
        group = context.group
        check_p2p_backend(group, x.device)
        start = T - length
        boundary = x.narrow(1, start, length).contiguous()
        recv = _exchange_cp_halo(boundary, group, context.is_first_rank, context.is_last_rank, forward=True)

        ctx.group = group
        ctx.is_first_rank = context.is_first_rank
        ctx.is_last_rank = context.is_last_rank
        ctx.start = start
        ctx.length = length
        ctx.x_shape = x.shape
        ctx.boundary_shape = boundary.shape
        return x.view_as(x), recv

    @staticmethod
    @input_guard(no_guard_contiguous=True)
    def backward(
        ctx,
        dx: torch.Tensor | None,
        drecv: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None]:
        if drecv is None:
            drecv = dx.new_zeros(ctx.boundary_shape)
        else:
            drecv = drecv.contiguous()
        dboundary = _exchange_cp_halo(drecv, ctx.group, ctx.is_first_rank, ctx.is_last_rank, forward=False)
        if dx is None:
            dx = dboundary.new_zeros(ctx.x_shape)
        elif not ctx.is_last_rank and any(s == 0 for s in dx.stride()):
            dx = dx.clone()
        if not ctx.is_last_rank:
            dx.narrow(1, ctx.start, ctx.length).add_(dboundary)
        return dx, None, None


def exchange_cp_halo(
    x: torch.Tensor,
    context: FLACPContext,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exchange trailing halo slices only between ranks sharing a document, returning `(x_view, recv)`.

    Backward sends the received slice's gradient to the previous document neighbor and accumulates
    the next neighbor's gradient into `dx` in place, so every rank enters the exchange symmetrically.
    """
    return ExchangeCPHaloFunction.apply(x, context, length)
