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
import torch.nn.functional as F

from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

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


class SendRecvFunction(torch.autograd.Function):

    @staticmethod
    def exchange(
        x: torch.Tensor,
        group: ProcessGroup | None = None,
        reverse: bool = False,
    ) -> torch.Tensor | None:
        world_size = dist.get_world_size(group=group)
        if world_size == 1:
            return None

        rank = dist.get_rank(group=group)
        if not reverse:
            send_rank = rank + 1 if rank < world_size - 1 else None
            recv_rank = rank - 1 if rank > 0 else None
        else:
            send_rank = rank - 1 if rank > 0 else None
            recv_rank = rank + 1 if rank < world_size - 1 else None

        # sparse splits dispatch coalesced neighbor send/recv on the group communicator in one call
        input_split_sizes = [0] * world_size
        output_split_sizes = [0] * world_size
        if send_rank is not None:
            input_split_sizes[send_rank] = 1
        if recv_rank is not None:
            output_split_sizes[recv_rank] = 1
        send_tensor = x.unsqueeze(0) if send_rank is not None else x.new_empty(0, *x.shape)
        recv_tensor = x.new_empty(1 if recv_rank is not None else 0, *x.shape)
        dist.all_to_all_single(
            output=recv_tensor,
            input=send_tensor,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return recv_tensor.squeeze(0) if recv_rank is not None else None

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        x: torch.Tensor,
        group: ProcessGroup | None = None,
        reverse: bool = False,
    ) -> torch.Tensor:
        ctx.group = group
        ctx.reverse = reverse
        ctx.x_shape = x.shape
        ctx.dtype = x.dtype
        ctx.device = x.device
        recv = SendRecvFunction.exchange(x=x, group=group, reverse=reverse)
        return torch.zeros_like(x) if recv is None else recv

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        drecv: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None]:
        if drecv is None:
            drecv = torch.zeros(ctx.x_shape, dtype=ctx.dtype, device=ctx.device)
        dx = SendRecvFunction.exchange(x=drecv, group=ctx.group, reverse=not ctx.reverse)
        return (torch.zeros_like(drecv) if dx is None else dx), None, None


class SendRecvSliceFunction(torch.autograd.Function):

    @staticmethod
    @input_guard(no_guard_contiguous=['x'])
    @autocast_custom_fwd
    def forward(
        ctx,
        x: torch.Tensor,
        group: ProcessGroup | None = None,
        length: int = 1,
        dim: int = 1,
        reverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dim = dim % x.ndim
        T = x.shape[dim]
        if length <= 0:
            raise ValueError(f"`length` must be positive, got {length}.")
        if length > T:
            raise ValueError(f"Dimension {dim} size ({T}) must be at least `length` ({length}).")

        start = 0 if reverse else T - length
        send = x.narrow(dim=dim, start=start, length=length).contiguous()
        recv = SendRecvFunction.exchange(x=send, group=group, reverse=reverse)
        if recv is None:
            recv = torch.zeros_like(send)

        ctx.group = group
        ctx.dim = dim
        ctx.start = start
        ctx.length = length
        ctx.reverse = reverse
        ctx.x_shape = x.shape
        ctx.slice_shape = send.shape
        ctx.dtype = x.dtype
        ctx.device = x.device
        return x.view_as(x), recv

    @staticmethod
    @input_guard(no_guard_contiguous=['dx'])
    @autocast_custom_bwd
    def backward(
        ctx,
        dx: torch.Tensor | None,
        drecv: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None, None, None]:
        dtype = dx.dtype if dx is not None else ctx.dtype
        device = dx.device if dx is not None else ctx.device
        if drecv is None:
            drecv = torch.zeros(ctx.slice_shape, dtype=dtype, device=device)
        dsend = SendRecvFunction.exchange(x=drecv, group=ctx.group, reverse=not ctx.reverse)
        if dx is None:
            dx = torch.zeros(ctx.x_shape, dtype=drecv.dtype, device=drecv.device)
        elif dsend is not None and any(s == 0 for s in dx.stride()):
            dx = dx.clone()
        if dsend is not None:
            dx.narrow(dim=ctx.dim, start=ctx.start, length=ctx.length).add_(dsend)
        return dx, None, None, None, None


@torch.compiler.disable
def send_recv(
    x: torch.Tensor,
    group: ProcessGroup | None = None,
    *,
    length: int | None = None,
    dim: int = 1,
    reverse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exchange a tensor or its boundary slice with adjacent ranks via differentiable neighbor communication.

    When `length` is `None`, the full tensor `x` is exchanged and `recv` is returned.
    When `length` is set, the boundary slice of `length` elements along `dim` is exchanged and `(x_view, recv)` is returned.
    In slice mode, backward updates `dx` in place on the exchanged slice,
    so `x_view` should feed an op returning an unshared `dx`.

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
            Whether to send to `rank - 1` and receive from `rank + 1`, using leading elements when `length` is set.
            Default: `False`.

    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            Received tensor `recv` when `length` is `None`, or `(x_view, recv)` when `length` is provided.
    """
    if length is None:
        return SendRecvFunction.apply(x, group, reverse)
    return SendRecvSliceFunction.apply(x, group, length, dim, reverse)


class SendRecvZigzagFunction(torch.autograd.Function):

    @staticmethod
    def exchange(
        front: torch.Tensor,
        back: torch.Tensor,
        group: ProcessGroup | None = None,
        reverse: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        send_next, send_prev = (back, front) if reverse else (front, back)
        if world_size == 1:
            return (send_next.clone(), None) if reverse else (None, send_next.clone())

        input_split_sizes = [0] * world_size
        output_split_sizes = [0] * world_size
        if rank == 0:
            input_split_sizes[1] = 1
            output_split_sizes[1] = 1
            send_tensor = send_next.unsqueeze(0)
            recv_tensor = send_next.new_empty(1, *send_next.shape)
        elif rank == world_size - 1:
            input_split_sizes[rank - 1] = 1
            output_split_sizes[rank - 1] = 1
            send_tensor = send_prev.unsqueeze(0)
            recv_tensor = send_prev.new_empty(1, *send_prev.shape)
        else:
            input_split_sizes[rank - 1] = 1
            input_split_sizes[rank + 1] = 1
            output_split_sizes[rank - 1] = 1
            output_split_sizes[rank + 1] = 1
            send_tensor = torch.stack((send_prev, send_next), dim=0)
            recv_tensor = send_tensor.new_empty(2, *send_next.shape)

        dist.all_to_all_single(
            output=recv_tensor,
            input=send_tensor,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )

        if rank == 0:
            recv_prev, recv_next = None, recv_tensor[0]
        elif rank == world_size - 1:
            recv_prev, recv_next = recv_tensor[0], send_next.clone()
        else:
            recv_prev, recv_next = recv_tensor[0], recv_tensor[1]

        return (recv_next, recv_prev) if reverse else (recv_prev, recv_next)

    @staticmethod
    @input_guard(no_guard_contiguous=['x'])
    @autocast_custom_fwd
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
        front = x.narrow(dim=dim, start=front_start, length=length).contiguous()
        back = x.narrow(dim=dim, start=back_start, length=length).contiguous()
        front_recv, back_recv = SendRecvZigzagFunction.exchange(front=front, back=back, group=group, reverse=reverse)
        if front_recv is None:
            front_recv = torch.zeros_like(front)
        if back_recv is None:
            back_recv = torch.zeros_like(back)

        ctx.group = group
        ctx.dim = dim
        ctx.front_start = front_start
        ctx.back_start = back_start
        ctx.length = length
        ctx.reverse = reverse
        ctx.x_shape = x.shape
        ctx.slice_shape = front.shape
        ctx.dtype = x.dtype
        ctx.device = x.device
        return x.view_as(x), front_recv, back_recv

    @staticmethod
    @input_guard(no_guard_contiguous=['dx'])
    @autocast_custom_bwd
    def backward(
        ctx,
        dx: torch.Tensor | None,
        dfront: torch.Tensor | None,
        dback: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None, None, None]:
        ref = dx if dx is not None else (dfront if dfront is not None else dback)
        dtype = ref.dtype if ref is not None else ctx.dtype
        device = ref.device if ref is not None else ctx.device
        if dfront is None:
            dfront = torch.zeros(ctx.slice_shape, dtype=dtype, device=device)
        if dback is None:
            dback = torch.zeros(ctx.slice_shape, dtype=dtype, device=device)
        dfront_recv, dback_recv = SendRecvZigzagFunction.exchange(
            front=dfront,
            back=dback,
            group=ctx.group,
            reverse=not ctx.reverse,
        )
        if dx is None:
            dx = torch.zeros(ctx.x_shape, dtype=dfront.dtype, device=dfront.device)
        elif (dfront_recv is not None or dback_recv is not None) and any(s == 0 for s in dx.stride()):
            dx = dx.clone()
        if dfront_recv is not None:
            dx.narrow(dim=ctx.dim, start=ctx.front_start, length=ctx.length).add_(dfront_recv)
        if dback_recv is not None:
            dx.narrow(dim=ctx.dim, start=ctx.back_start, length=ctx.length).add_(dback_recv)
        return dx, None, None, None, None


@torch.compiler.disable
def send_recv_zigzag(
    x: torch.Tensor,
    group: ProcessGroup | None = None,
    *,
    length: int = 1,
    dim: int = 1,
    reverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exchange front and back zigzag boundary slices of `x` along `dim` with adjacent chain neighbors.

    Rank `r` holds chain slots `r` (first half along `dim`) and `2 * world_size - 1 - r` (second half along `dim`).
    Backward updates `dx` in place on the exchanged slices, so `x_view` should feed an op returning an unshared `dx`.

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
        length (int, Optional):
            Number of boundary elements per half along `dim` to exchange. Default: 1.
        dim (int, Optional):
            Dimension along which `x` is partitioned. Default: 1.
        reverse (bool, Optional):
            Whether to perform the reverse-direction chain exchange. Default: `False`.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            `(x_view, front_recv, back_recv)` corresponding to `x` and the received front and back boundary slices.
    """
    return SendRecvZigzagFunction.apply(x, group, length, dim, reverse)


def send_recv_history(
    x: torch.Tensor,
    cp_context: FLACPContext,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exchange up to `length` preceding same-sequence tokens per local sequence for context parallelism.

    Positions before a local sequence's global start are zero-padded.

    Args:
        x (torch.Tensor):
            Local packed input tensor of shape `[1, T, D]`.
        cp_context (FLACPContext):
            CP context carrying the process group, layout, local `cu_seqlens`, and preceding-token counts.
        length (int):
            Number of preceding tokens required before each local sequence.

    Returns:
        tuple[torch.Tensor, torch.Tensor | None]:
            `(x_view, history)` where `history` has shape `[N, length, D]`, or `(x, None)` when no tokens cross a boundary.
    """
    group = cp_context.group
    if group is None or length == 0:
        return x, None
    if x.ndim != 3 or x.shape[0] != 1:
        raise ValueError(f"CP requires input shape [1, T, D], got {tuple(x.shape)}.")

    N = len(cp_context.cu_seqlens) - 1
    D = x.shape[-1]
    if cp_context.layout != 'zigzag':
        x, recv = send_recv(x=x, group=group, length=length)
        valid_len = 0 if cp_context.is_first_rank else min(length, cp_context.pre_num_conv_tokens or 0)
        if valid_len == 0:
            return x, None
        if valid_len == length and N == 1:
            return x, recv
        return x, F.pad(recv[:, -valid_len:], (0, 0, length - valid_len, 0, 0, N - 1))

    x, front, back = send_recv_zigzag(x=x, group=group, length=length)
    front_valid = 0 if cp_context.is_first_by_part[0] else min(length, cp_context.pre_num_conv_tokens_by_part[0])
    back_valid = 0 if cp_context.is_first_by_part[1] else min(length, cp_context.pre_num_conv_tokens_by_part[1])
    if front_valid == 0 and back_valid == 0:
        return x, None

    front_num_seqs = cp_context.front_num_seqs
    back_num_seqs = N - front_num_seqs
    front_pad = (0, 0, length - front_valid, 0, 0, front_num_seqs - 1)
    back_pad = (0, 0, length - back_valid, 0, 0, back_num_seqs - 1)
    front_part = F.pad(front[:, -front_valid:], front_pad) if front_valid > 0 else x.new_zeros(front_num_seqs, length, D)
    back_part = F.pad(back[:, -back_valid:], back_pad) if back_valid > 0 else x.new_zeros(back_num_seqs, length, D)
    return x, torch.cat((front_part, back_part), dim=0)
