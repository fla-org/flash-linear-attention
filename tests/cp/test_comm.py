# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Compare CP neighbor communication outputs and gradients against shifted full-tensor references."""

import pytest
import torch
import torch.distributed as dist

from fla.ops.cp.comm import send_recv, send_recv_zigzag
from fla.utils import assert_close, device
from tests.cp.utils import split_group


def _shift_reference(x: torch.Tensor, length: int | None, dim: int, reverse: bool) -> torch.Tensor:
    src = x if length is None else x.narrow(dim=dim, start=0 if reverse else x.shape[dim] - length, length=length)
    zero = torch.zeros_like(src[:1])
    return torch.cat((src[1:], zero), dim=0) if reverse else torch.cat((zero, src[:-1]), dim=0)


def _run_send_recv(
    rank: int,
    world_size: int,
    group_size: int | None,
    shape: tuple[int, ...],
    length: int | None,
    dim: int,
    reverse: bool,
    non_contiguous: bool,
    dtype: torch.dtype,
    zigzag: bool = False,
) -> None:
    group = dist.group.WORLD
    if group_size is not None:
        group = split_group(rank=rank, world_size=world_size, group_size=group_size)
        # offset seed per subgroup so cross-group leaks cannot match identical tensors
        torch.manual_seed(42 + rank // group_size)
        rank, world_size = dist.get_rank(group=group), group_size
    else:
        torch.manual_seed(42)

    num_chunks = 2 * world_size if zigzag else world_size
    chunks = torch.randn(num_chunks, *shape, device=device, dtype=dtype)
    dx = torch.randn_like(chunks)

    chunks_ref = chunks.clone().requires_grad_()
    recv_ref = _shift_reference(x=chunks_ref, length=length, dim=dim + 1, reverse=reverse)
    drecv = torch.randn_like(recv_ref)
    loss_ref = (recv_ref * drecv).sum()
    if length is not None:
        loss_ref = loss_ref + (chunks_ref * dx).sum()
    loss_ref.backward()

    front_idx, back_idx = rank, num_chunks - 1 - rank
    x_ref = torch.cat((chunks[front_idx], chunks[back_idx]), dim=dim) if zigzag else chunks[rank]
    dx_local = torch.cat((dx[front_idx], dx[back_idx]), dim=dim) if zigzag else dx[rank]
    dx_ref = torch.cat((chunks_ref.grad[front_idx], chunks_ref.grad[back_idx]), dim=dim) if zigzag else chunks_ref.grad[rank]

    x_local = x_ref.clone()
    if non_contiguous:
        x_local = torch.stack((x_local, torch.zeros_like(x_local)), dim=-1)[..., 0]
    x_local.requires_grad_()

    if zigzag:
        x_view, front_recv, back_recv = send_recv_zigzag(x=x_local, group=group, length=length, dim=dim, reverse=reverse)
        assert torch.equal(x_view, x_ref)
        assert torch.equal(front_recv, recv_ref.detach()[front_idx])
        assert torch.equal(back_recv, recv_ref.detach()[back_idx])
        loss = (x_view * dx_local).sum() + (front_recv * drecv[front_idx]).sum() + (back_recv * drecv[back_idx]).sum()
    elif length is None:
        recv = send_recv(x=x_local, group=group, reverse=reverse)
        assert torch.equal(recv, recv_ref.detach()[rank])
        loss = (recv * drecv[rank]).sum()
    else:
        x_view, recv = send_recv(x=x_local, group=group, length=length, dim=dim, reverse=reverse)
        assert torch.equal(x_view, x_ref)
        assert torch.equal(recv, recv_ref.detach()[rank])
        loss = (x_view * dx_local).sum() + (recv * drecv[rank]).sum()

    loss.backward()
    assert_close('dx', dx_ref, x_local.grad, ratio=0.001 if dtype == torch.float32 else 0.005)


def _run_send_recv_backward(rank: int, world_size: int) -> None:
    torch.manual_seed(42)
    x = torch.randn(world_size, 1, 16, 32, device=device)
    dx = torch.randn_like(x)
    drecv = torch.randn(world_size, 1, 3, 32, device=device)

    # broadcast dx from sum() must be cloned before in-place slice accumulation
    x_ref = x.clone().requires_grad_()
    (x_ref.sum() + (_shift_reference(x=x_ref, length=3, dim=2, reverse=False) * drecv).sum()).backward()
    x_local = x[rank].clone().requires_grad_()
    x_view, recv = send_recv(x=x_local, length=3)
    (x_view.sum() + (recv * drecv[rank]).sum()).backward()
    assert_close('dx', x_ref.grad[rank], x_local.grad, ratio=0.001)

    # unused recv passes drecv=None into backward while keeping the collective matched
    x_local = x[rank].clone().requires_grad_()
    x_view, _ = send_recv(x=x_local, length=3)
    (x_view * dx[rank]).sum().backward()
    assert_close('dx', dx[rank], x_local.grad, ratio=0.001)

    # unused x_view passes dx=None into zigzag backward
    chunks = torch.randn(2 * world_size, 1, 8, 32, device=device)
    drecv_chunks = torch.randn(2 * world_size, 1, 3, 32, device=device)
    chunks_ref = chunks.clone().requires_grad_()
    (_shift_reference(x=chunks_ref, length=3, dim=2, reverse=False) * drecv_chunks).sum().backward()
    front_idx, back_idx = rank, 2 * world_size - 1 - rank
    x_local = torch.cat((chunks[front_idx], chunks[back_idx]), dim=1).requires_grad_()
    _, front_recv, back_recv = send_recv_zigzag(x=x_local, length=3)
    ((front_recv * drecv_chunks[front_idx]).sum() + (back_recv * drecv_chunks[back_idx]).sum()).backward()
    dx_ref = torch.cat((chunks_ref.grad[front_idx], chunks_ref.grad[back_idx]), dim=1)
    assert_close('dx', dx_ref, x_local.grad, ratio=0.001)


@pytest.mark.skipif(device not in ('cuda', 'npu'), reason='requires CUDA, ROCm, or Ascend devices')
@pytest.mark.parametrize(
    ('world_size', 'group_size', 'reverse', 'dtype'),
    [
        pytest.param(2, None, False, torch.float32, id='cp2'),
        pytest.param(4, None, True, torch.bfloat16, id='cp4-reverse-bf16'),
        pytest.param(4, 2, False, torch.float32, id='cp4-subgroup2'),
    ],
)
def test_send_recv(run_distributed, world_size: int, group_size: int | None, reverse: bool, dtype: torch.dtype) -> None:
    run_distributed(
        worker=_run_send_recv,
        world_size=world_size,
        group_size=group_size,
        shape=(1, 16, 32),
        length=None,
        dim=1,
        reverse=reverse,
        non_contiguous=False,
        dtype=dtype,
    )


@pytest.mark.skipif(device not in ('cuda', 'npu'), reason='requires CUDA, ROCm, or Ascend devices')
@pytest.mark.parametrize(
    ('world_size', 'group_size', 'shape', 'length', 'dim', 'reverse', 'non_contiguous', 'dtype'),
    [
        pytest.param(1, None, (1, 16, 32), 3, 1, False, False, torch.float32, id='cp1'),
        pytest.param(2, None, (1, 16, 32), 3, 1, False, True, torch.bfloat16, id='cp2-strided-bf16'),
        pytest.param(4, None, (1, 16, 12, 8), 3, 2, True, True, torch.float32, id='cp4-reverse-dim2'),
        pytest.param(4, 2, (1, 16, 32), 3, 1, False, False, torch.bfloat16, id='cp4-subgroup2-bf16'),
    ],
)
def test_send_recv_slice(
    run_distributed,
    world_size: int,
    group_size: int | None,
    shape: tuple[int, ...],
    length: int,
    dim: int,
    reverse: bool,
    non_contiguous: bool,
    dtype: torch.dtype,
) -> None:
    run_distributed(
        worker=_run_send_recv,
        world_size=world_size,
        group_size=group_size,
        shape=shape,
        length=length,
        dim=dim,
        reverse=reverse,
        non_contiguous=non_contiguous,
        dtype=dtype,
    )


@pytest.mark.skipif(device not in ('cuda', 'npu'), reason='requires CUDA, ROCm, or Ascend devices')
@pytest.mark.parametrize(
    ('world_size', 'group_size', 'shape', 'length', 'dim', 'reverse', 'non_contiguous', 'dtype'),
    [
        pytest.param(1, None, (1, 8, 32), 3, 1, False, False, torch.float32, id='cp1'),
        pytest.param(1, None, (1, 8, 32), 2, 1, True, False, torch.float32, id='cp1-reverse'),
        pytest.param(2, None, (1, 8, 32), 3, 1, False, True, torch.bfloat16, id='cp2-strided-bf16'),
        pytest.param(4, None, (1, 6, 8, 8), 2, 2, True, True, torch.bfloat16, id='cp4-reverse-dim2-bf16'),
        pytest.param(4, 2, (1, 8, 32), 3, 1, False, False, torch.float32, id='cp4-subgroup2'),
    ],
)
def test_send_recv_zigzag(
    run_distributed,
    world_size: int,
    group_size: int | None,
    shape: tuple[int, ...],
    length: int,
    dim: int,
    reverse: bool,
    non_contiguous: bool,
    dtype: torch.dtype,
) -> None:
    run_distributed(
        worker=_run_send_recv,
        world_size=world_size,
        group_size=group_size,
        shape=shape,
        length=length,
        dim=dim,
        reverse=reverse,
        non_contiguous=non_contiguous,
        dtype=dtype,
        zigzag=True,
    )


@pytest.mark.skipif(device not in ('cuda', 'npu'), reason='requires CUDA, ROCm, or Ascend devices')
def test_send_recv_backward(run_distributed) -> None:
    run_distributed(worker=_run_send_recv_backward, world_size=2)


@pytest.mark.parametrize(
    ('op', 'shape', 'length', 'match'),
    [
        pytest.param(send_recv, (1, 8, 4), 0, 'must be positive', id='send-recv-zero-length'),
        pytest.param(send_recv, (1, 4, 4), 5, 'must be at least', id='send-recv-exceeds-dim'),
        pytest.param(send_recv_zigzag, (1, 7, 4), 1, 'must be even', id='zigzag-odd-dim'),
        pytest.param(send_recv_zigzag, (1, 6, 4), 4, 'half-length', id='zigzag-exceeds-half'),
    ],
)
def test_send_recv_invalid(op, shape: tuple[int, ...], length: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        op(x=torch.zeros(*shape), length=length)
