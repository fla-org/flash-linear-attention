# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Compare differentiable CP neighbor exchange outputs and gradients against reference slices."""

import pytest
import torch
import torch.distributed as dist

from fla.ops.cp.comm import send_recv, send_recv_zigzag
from fla.utils import assert_close, device
from tests.cp.utils import split_group


def run_send_recv(rank, world_size, reverse, group_size, dtype):
    group = split_group(rank=rank, world_size=world_size, group_size=group_size) if group_size else dist.group.WORLD
    torch.manual_seed(42 + (rank // group_size if group_size else 0))
    rank, world_size = dist.get_rank(group=group), dist.get_world_size(group=group)

    x = torch.randn(world_size, 1, 16, 32, device=device, dtype=dtype)
    drecv = torch.randn_like(x)
    x_local = x[rank].clone().requires_grad_()
    recv = send_recv(x=x_local, group=group, reverse=reverse)
    (recv * drecv[rank]).sum().backward()

    recv_rank = rank + 1 if reverse else rank - 1
    send_rank = rank - 1 if reverse else rank + 1
    ref_recv = x[recv_rank] if 0 <= recv_rank < world_size else torch.zeros_like(x_local)
    ref_dx = drecv[send_rank] if 0 <= send_rank < world_size else torch.zeros_like(x_local)
    assert torch.equal(recv, ref_recv)
    assert torch.equal(x_local.grad, ref_dx)


def run_send_recv_slice(rank, world_size, shape, length, dim, reverse, non_contiguous, group_size, dtype):
    group = split_group(rank=rank, world_size=world_size, group_size=group_size) if group_size else dist.group.WORLD
    torch.manual_seed(42 + (rank // group_size if group_size else 0))
    rank, world_size = dist.get_rank(group=group), dist.get_world_size(group=group)

    start = 0 if reverse else shape[dim] - length
    x = torch.randn(world_size, *shape, device=device, dtype=dtype)
    dx = torch.randn_like(x)
    drecv = torch.randn_like(x.narrow(dim=dim + 1, start=start, length=length), memory_format=torch.contiguous_format)
    x_local = x[rank].clone()
    if non_contiguous:
        x_local = torch.stack((x_local, torch.zeros_like(x_local)), dim=-1)[..., 0]
    x_local.requires_grad_()

    x_view, recv = send_recv(x=x_local, group=group, length=length, dim=dim, reverse=reverse)
    ((x_view * dx[rank]).sum() + (recv * drecv[rank]).sum()).backward()

    recv_rank = rank + 1 if reverse else rank - 1
    send_rank = rank - 1 if reverse else rank + 1
    ref_recv = (
        x[recv_rank].narrow(dim=dim, start=start, length=length)
        if 0 <= recv_rank < world_size else torch.zeros_like(recv)
    )
    ref_dx = dx[rank].clone()
    if 0 <= send_rank < world_size:
        ref_dx.narrow(dim=dim, start=start, length=length).add_(drecv[send_rank])
    assert torch.equal(x_view, x[rank])
    assert torch.equal(recv, ref_recv)
    assert_close('dx', ref_dx, x_local.grad, ratio=0.001 if dtype == torch.float32 else 0.005)


def run_send_recv_zigzag(rank, world_size, shape, length, dim, reverse, non_contiguous, group_size, dtype):
    group = split_group(rank=rank, world_size=world_size, group_size=group_size) if group_size else dist.group.WORLD
    torch.manual_seed(42 + (rank // group_size if group_size else 0))
    rank, world_size = dist.get_rank(group=group), dist.get_world_size(group=group)

    num_chunks = 2 * world_size
    part_len = shape[dim]
    start = 0 if reverse else part_len - length
    chunks = torch.randn(num_chunks, *shape, device=device, dtype=dtype)
    dx_chunks = torch.randn_like(chunks)
    drecv_chunks = torch.randn_like(
        chunks.narrow(dim=dim + 1, start=start, length=length),
        memory_format=torch.contiguous_format,
    )

    front_idx = rank
    back_idx = num_chunks - 1 - rank
    x_ref = torch.cat((chunks[front_idx], chunks[back_idx]), dim=dim)
    dx_ref = torch.cat((dx_chunks[front_idx], dx_chunks[back_idx]), dim=dim)
    x_local = x_ref.clone()
    if non_contiguous:
        x_local = torch.stack((x_local, torch.zeros_like(x_local)), dim=-1)[..., 0]
    x_local.requires_grad_()

    x_view, front_recv, back_recv = send_recv_zigzag(x=x_local, group=group, length=length, dim=dim, reverse=reverse)
    loss = (
        (x_view * dx_ref).sum()
        + (front_recv * drecv_chunks[front_idx]).sum()
        + (back_recv * drecv_chunks[back_idx]).sum()
    )
    loss.backward()

    offset = 1 if reverse else -1
    ref_front = (
        chunks[front_idx + offset].narrow(dim=dim, start=start, length=length)
        if 0 <= front_idx + offset < num_chunks else torch.zeros_like(front_recv)
    )
    ref_back = (
        chunks[back_idx + offset].narrow(dim=dim, start=start, length=length)
        if 0 <= back_idx + offset < num_chunks else torch.zeros_like(back_recv)
    )
    if 0 <= front_idx - offset < num_chunks:
        dx_ref.narrow(dim=dim, start=start, length=length).add_(drecv_chunks[front_idx - offset])
    if 0 <= back_idx - offset < num_chunks:
        dx_ref.narrow(dim=dim, start=part_len + start, length=length).add_(drecv_chunks[back_idx - offset])
    assert torch.equal(x_view, x_ref)
    assert torch.equal(front_recv, ref_front)
    assert torch.equal(back_recv, ref_back)
    assert_close('dx', dx_ref, x_local.grad, ratio=0.001 if dtype == torch.float32 else 0.005)


def run_send_recv_backward(rank, world_size):
    torch.manual_seed(42)
    x = torch.randn(world_size, 1, 16, 32, device=device)
    dx = torch.randn_like(x)
    drecv = torch.randn(world_size, 1, 3, 32, device=device)
    dfront = torch.randn_like(drecv)
    dback = torch.randn_like(drecv)

    # broadcast dx from sum() must be cloned before in-place slice accumulation
    x_local = x[rank].clone().requires_grad_()
    x_view, recv = send_recv(x=x_local, length=3)
    (x_view.sum() + (recv * drecv[rank]).sum()).backward()
    ref_dx = torch.ones_like(x_local)
    if rank == 0:
        ref_dx[:, -3:].add_(drecv[1])
    assert_close('dx', ref_dx, x_local.grad, ratio=0.001)

    # unused recv passes drecv=None into backward while keeping the collective matched
    x_local = x[rank].clone().requires_grad_()
    x_view, _ = send_recv(x=x_local, length=3)
    (x_view * dx[rank]).sum().backward()
    assert_close('dx', dx[rank], x_local.grad, ratio=0.001)

    # unused x_view passes dx=None into zigzag backward
    x_local = x[rank].clone().requires_grad_()
    _, front_recv, back_recv = send_recv_zigzag(x=x_local, length=3)
    ((front_recv * dfront[rank]).sum() + (back_recv * dback[rank]).sum()).backward()
    ref_dx = torch.zeros_like(x_local)
    if rank == 0:
        ref_dx[:, 5:8].add_(dfront[1])
    else:
        ref_dx[:, 5:8].add_(dback[1])
        ref_dx[:, -3:].add_(dback[0])
    assert_close('dx', ref_dx, x_local.grad, ratio=0.001)


@pytest.mark.skipif(device not in ('cuda', 'npu'), reason='requires CUDA, ROCm, or Ascend devices')
@pytest.mark.parametrize(
    ('world_size', 'reverse', 'group_size', 'dtype'),
    [
        pytest.param(2, False, None, torch.float32, id='cp2'),
        pytest.param(4, True, None, torch.bfloat16, id='cp4-reverse-bf16'),
        pytest.param(4, False, 2, torch.float32, id='cp4-subgroup2'),
    ],
)
def test_send_recv(run_distributed, world_size, reverse, group_size, dtype):
    run_distributed(worker=run_send_recv, world_size=world_size, reverse=reverse, group_size=group_size, dtype=dtype)


@pytest.mark.skipif(device not in ('cuda', 'npu'), reason='requires CUDA, ROCm, or Ascend devices')
@pytest.mark.parametrize(
    ('world_size', 'shape', 'length', 'dim', 'reverse', 'non_contiguous', 'group_size', 'dtype'),
    [
        pytest.param(1, (1, 16, 32), 3, 1, False, False, None, torch.float32, id='cp1'),
        pytest.param(2, (1, 16, 32), 3, 1, False, True, None, torch.bfloat16, id='cp2-strided-bf16'),
        pytest.param(4, (1, 16, 32), 3, 1, False, False, None, torch.float32, id='cp4'),
        pytest.param(4, (1, 16, 12, 8), 3, 2, True, True, None, torch.float32, id='cp4-reverse-dim2'),
        pytest.param(4, (1, 16, 32), 3, 1, False, False, 2, torch.bfloat16, id='cp4-subgroup2-bf16'),
    ],
)
def test_send_recv_slice(run_distributed, world_size, shape, length, dim, reverse, non_contiguous, group_size, dtype):
    run_distributed(
        worker=run_send_recv_slice,
        world_size=world_size,
        shape=shape,
        length=length,
        dim=dim,
        reverse=reverse,
        non_contiguous=non_contiguous,
        group_size=group_size,
        dtype=dtype,
    )


@pytest.mark.skipif(device not in ('cuda', 'npu'), reason='requires CUDA, ROCm, or Ascend devices')
@pytest.mark.parametrize(
    ('world_size', 'shape', 'length', 'dim', 'reverse', 'non_contiguous', 'group_size', 'dtype'),
    [
        pytest.param(1, (1, 8, 32), 3, 1, False, False, None, torch.float32, id='cp1'),
        pytest.param(1, (1, 8, 32), 2, 1, True, False, None, torch.float32, id='cp1-reverse'),
        pytest.param(2, (1, 8, 32), 3, 1, False, True, None, torch.bfloat16, id='cp2-strided-bf16'),
        pytest.param(4, (1, 8, 32), 3, 1, False, False, None, torch.float32, id='cp4'),
        pytest.param(4, (1, 6, 8, 8), 2, 2, True, True, None, torch.bfloat16, id='cp4-reverse-dim2'),
        pytest.param(4, (1, 8, 32), 3, 1, False, False, 2, torch.float32, id='cp4-subgroup2'),
    ],
)
def test_send_recv_zigzag(run_distributed, world_size, shape, length, dim, reverse, non_contiguous, group_size, dtype):
    run_distributed(
        worker=run_send_recv_zigzag,
        world_size=world_size,
        shape=shape,
        length=length,
        dim=dim,
        reverse=reverse,
        non_contiguous=non_contiguous,
        group_size=group_size,
        dtype=dtype,
    )


@pytest.mark.skipif(device not in ('cuda', 'npu'), reason='requires CUDA, ROCm, or Ascend devices')
def test_send_recv_backward(run_distributed):
    run_distributed(worker=run_send_recv_backward, world_size=2)


@pytest.mark.parametrize(
    ('op', 'shape', 'length', 'match'),
    [
        pytest.param(send_recv, (1, 8, 4), 0, 'must be positive', id='send-recv-zero-length'),
        pytest.param(send_recv, (1, 4, 4), 5, 'must be at least', id='send-recv-exceeds-dim'),
        pytest.param(send_recv_zigzag, (1, 7, 4), 1, 'must be even', id='zigzag-odd-dim'),
        pytest.param(send_recv_zigzag, (1, 6, 4), 4, 'half-length', id='zigzag-exceeds-half'),
    ],
)
def test_send_recv_invalid(op, shape, length, match):
    with pytest.raises(ValueError, match=match):
        op(x=torch.zeros(*shape), length=length)
