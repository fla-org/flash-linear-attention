# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Compare differentiable CP neighbor exchange outputs and gradients against global references."""

from __future__ import annotations

import pytest
import torch

from fla.ops.cp.comm import send_recv, send_recv_zigzag
from fla.utils import assert_close, device, device_torch_lib
from tests.cp.utils import create_subgroup


def _run_send_recv(
    rank: int,
    world_size: int,
    subgroup_size: int | None,
    length: int | None,
    dim: int,
    reverse: bool,
    non_contiguous: bool,
    grad_mode: str,
    dtype: torch.dtype,
) -> None:
    group, group_rank, group_size, group_id = create_subgroup(rank=rank, world_size=world_size, subgroup_size=subgroup_size)
    # offset seed per subgroup so independent subgroups hold distinct data
    torch.manual_seed(42 + group_id)
    shape = (1, 16, 12, 8) if dim == 2 else (1, 16, 32)
    x = torch.randn(group_size, *shape, device=device, dtype=dtype)
    dx = torch.randn_like(x)
    recv_shape = list(shape)
    if length is not None:
        recv_shape[dim] = length
    drecv = torch.randn(group_size, *recv_shape, device=device, dtype=dtype)

    x_local = x[group_rank].clone()
    if non_contiguous:
        x_local = torch.stack((x_local, torch.zeros_like(x_local)), dim=-1)[..., 0]
    x_local.requires_grad_()

    recv_rank = group_rank + 1 if reverse else group_rank - 1
    send_rank = group_rank - 1 if reverse else group_rank + 1
    has_recv = 0 <= recv_rank < group_size
    has_send = 0 <= send_rank < group_size

    if length is None:
        recv = send_recv(x=x_local, group=group, reverse=reverse)
        ref_recv = x[recv_rank] if has_recv else torch.zeros_like(x[group_rank])
        assert torch.equal(recv, ref_recv)

        (recv * drecv[group_rank]).sum().backward()
        ref_dx = drecv[send_rank] if has_send else torch.zeros_like(x[group_rank])
        assert torch.equal(x_local.grad, ref_dx)
        return

    start = 0 if reverse else shape[dim] - length
    x_view, recv = send_recv(x=x_local, group=group, length=length, dim=dim, reverse=reverse)
    ref_recv = x[recv_rank].narrow(dim=dim, start=start, length=length) if has_recv else torch.zeros_like(recv)
    assert torch.equal(x_view, x[group_rank])
    assert torch.equal(recv, ref_recv)

    if grad_mode == 'broadcast':
        loss = x_view.sum() + (recv * drecv[group_rank]).sum()
        ref_dx = torch.ones_like(x[group_rank])
        has_recv_grad = True
    elif grad_mode == 'no_recv_grad':
        loss = (x_view * dx[group_rank]).sum()
        ref_dx = dx[group_rank].clone()
        has_recv_grad = False
    else:
        loss = (x_view * dx[group_rank]).sum() + (recv * drecv[group_rank]).sum()
        ref_dx = dx[group_rank].clone()
        has_recv_grad = True

    loss.backward()
    if has_recv_grad and has_send:
        ref_dx.narrow(dim=dim, start=start, length=length).add_(drecv[send_rank])
    assert torch.isfinite(x_local.grad).all()
    assert_close('dx', ref_dx, x_local.grad, ratio=0.001 if dtype == torch.float32 else 0.005)


def _run_send_recv_zigzag(
    rank: int,
    world_size: int,
    subgroup_size: int | None,
    length: int,
    dim: int,
    reverse: bool,
    non_contiguous: bool,
    grad_mode: str,
    dtype: torch.dtype,
) -> None:
    group, group_rank, group_size, group_id = create_subgroup(rank=rank, world_size=world_size, subgroup_size=subgroup_size)
    torch.manual_seed(42 + group_id)
    num_slots = 2 * group_size
    part_len = 8
    slot_shape = (1, 6, part_len, 8) if dim == 2 else (1, part_len, 32)
    slots = torch.randn(num_slots, *slot_shape, device=device, dtype=dtype)
    dx_slots = torch.randn_like(slots)
    recv_shape = list(slot_shape)
    recv_shape[dim] = length
    drecv_slots = torch.randn(num_slots, *recv_shape, device=device, dtype=dtype)

    front_slot = group_rank
    back_slot = num_slots - 1 - group_rank
    x_expected = torch.cat((slots[front_slot], slots[back_slot]), dim=dim)
    x_local = x_expected.clone()
    if non_contiguous:
        x_local = torch.stack((x_local, torch.zeros_like(x_local)), dim=-1)[..., 0]
    x_local.requires_grad_()

    x_view, front_recv, back_recv = send_recv_zigzag(x=x_local, group=group, length=length, dim=dim, reverse=reverse)
    start = 0 if reverse else part_len - length
    step = 1 if reverse else -1
    ref_front = (
        slots[front_slot + step].narrow(dim=dim, start=start, length=length)
        if 0 <= front_slot + step < num_slots else torch.zeros_like(front_recv)
    )
    ref_back = (
        slots[back_slot + step].narrow(dim=dim, start=start, length=length)
        if 0 <= back_slot + step < num_slots else torch.zeros_like(back_recv)
    )
    assert torch.equal(x_view, x_expected)
    assert torch.equal(front_recv, ref_front)
    assert torch.equal(back_recv, ref_back)

    dx_local = torch.cat((dx_slots[front_slot], dx_slots[back_slot]), dim=dim)
    if grad_mode == 'no_x_grad':
        loss = (front_recv * drecv_slots[front_slot]).sum() + (back_recv * drecv_slots[back_slot]).sum()
        ref_dx = torch.zeros_like(dx_local)
    else:
        loss = (
            (x_view * dx_local).sum()
            + (front_recv * drecv_slots[front_slot]).sum()
            + (back_recv * drecv_slots[back_slot]).sum()
        )
        ref_dx = dx_local.clone()

    loss.backward()
    if 0 <= front_slot - step < num_slots:
        ref_dx.narrow(dim=dim, start=start, length=length).add_(drecv_slots[front_slot - step])
    if 0 <= back_slot - step < num_slots:
        ref_dx.narrow(dim=dim, start=part_len + start, length=length).add_(drecv_slots[back_slot - step])

    assert torch.isfinite(x_local.grad).all()
    assert_close('dx', ref_dx, x_local.grad, ratio=0.001 if dtype == torch.float32 else 0.005)


@pytest.mark.parametrize(
    ('world_size', 'subgroup_size', 'length', 'dim', 'reverse', 'non_contiguous', 'grad_mode', 'dtype'),
    [
        pytest.param(2, None, None, 1, False, False, 'both', torch.float32, id='cp2-full'),
        pytest.param(4, None, None, 1, True, False, 'both', torch.bfloat16, id='cp4-full-reverse'),
        pytest.param(4, 2, None, 1, False, False, 'both', torch.float32, id='cp4-subgroup-full'),
        pytest.param(1, None, 3, 1, False, False, 'both', torch.float32, id='cp1-slice'),
        pytest.param(2, None, 3, 1, False, True, 'both', torch.bfloat16, id='cp2-slice-strided'),
        pytest.param(4, None, 3, 1, False, False, 'both', torch.float32, id='cp4-slice'),
        pytest.param(4, None, 3, 2, True, True, 'both', torch.float32, id='cp4-slice-reverse-dim2'),
        pytest.param(4, 2, 3, 1, False, False, 'both', torch.bfloat16, id='cp4-subgroup-slice'),
        pytest.param(2, None, 3, 1, False, False, 'broadcast', torch.float32, id='cp2-slice-broadcast-dx'),
        pytest.param(2, None, 3, 1, False, False, 'no_recv_grad', torch.float32, id='cp2-slice-no-recv-grad'),
    ],
)
def test_send_recv(
    run_distributed,
    world_size: int,
    subgroup_size: int | None,
    length: int | None,
    dim: int,
    reverse: bool,
    non_contiguous: bool,
    grad_mode: str,
    dtype: torch.dtype,
) -> None:
    if device not in ('cuda', 'npu') or device_torch_lib.device_count() < world_size:
        pytest.skip(f'Requires {world_size} CUDA, ROCm, or Ascend devices')
    run_distributed(
        worker=_run_send_recv,
        world_size=world_size,
        subgroup_size=subgroup_size,
        length=length,
        dim=dim,
        reverse=reverse,
        non_contiguous=non_contiguous,
        grad_mode=grad_mode,
        dtype=dtype,
    )


@pytest.mark.parametrize(
    ('world_size', 'subgroup_size', 'length', 'dim', 'reverse', 'non_contiguous', 'grad_mode', 'dtype'),
    [
        pytest.param(1, None, 3, 1, False, False, 'both', torch.float32, id='cp1'),
        pytest.param(1, None, 2, 1, True, False, 'both', torch.float32, id='cp1-reverse'),
        pytest.param(2, None, 3, 1, False, True, 'both', torch.bfloat16, id='cp2-strided'),
        pytest.param(4, None, 3, 1, False, False, 'both', torch.float32, id='cp4'),
        pytest.param(4, None, 2, 2, True, True, 'both', torch.bfloat16, id='cp4-reverse-dim2'),
        pytest.param(4, 2, 3, 1, False, False, 'both', torch.float32, id='cp4-subgroup'),
        pytest.param(2, None, 3, 1, False, False, 'no_x_grad', torch.float32, id='cp2-no-x-grad'),
    ],
)
def test_send_recv_zigzag(
    run_distributed,
    world_size: int,
    subgroup_size: int | None,
    length: int,
    dim: int,
    reverse: bool,
    non_contiguous: bool,
    grad_mode: str,
    dtype: torch.dtype,
) -> None:
    if device not in ('cuda', 'npu') or device_torch_lib.device_count() < world_size:
        pytest.skip(f'Requires {world_size} CUDA, ROCm, or Ascend devices')
    run_distributed(
        worker=_run_send_recv_zigzag,
        world_size=world_size,
        subgroup_size=subgroup_size,
        length=length,
        dim=dim,
        reverse=reverse,
        non_contiguous=non_contiguous,
        grad_mode=grad_mode,
        dtype=dtype,
    )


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
    x = torch.zeros(*shape)
    with pytest.raises(ValueError, match=match):
        op(x=x, length=length)
