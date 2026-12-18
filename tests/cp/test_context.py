# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from types import SimpleNamespace

import pytest
import torch

from fla.ops.cp import context
from fla.ops.cp.context import build_cp_context, get_cp_cu_seqlens


@pytest.mark.parametrize(
    ('total_tokens', 'world_size'),
    [
        pytest.param(10, 3, id='remainder'),
        pytest.param(14, 4, id='remainder-varlen'),
    ],
)
def test_get_cp_cu_seqlens_invalid_total(total_tokens: int, world_size: int):
    cu_seqlens = torch.tensor([0, total_tokens], dtype=torch.long)

    with pytest.raises(
        ValueError,
        match=rf"`total_tokens` \({total_tokens}\) must be divisible by `world_size` \({world_size}\)",
    ):
        get_cp_cu_seqlens(cu_seqlens, world_size=world_size, rank=0)


def test_get_cp_cu_seqlens_empty_partition():
    total_tokens = 2
    world_size = 3
    cu_seqlens = torch.tensor([0, total_tokens], dtype=torch.long)

    with pytest.raises(
        ValueError,
        match=rf"`total_tokens` \({total_tokens}\) must be at least `world_size` \({world_size}\)",
    ):
        get_cp_cu_seqlens(cu_seqlens, world_size=world_size, rank=0)


def test_get_cp_cu_seqlens_varlen():
    context = get_cp_cu_seqlens(
        cu_seqlens=torch.tensor([0, 5, 12], dtype=torch.long),
        world_size=3,
        rank=1,
    )

    assert context.cu_seqlens_cpu.tolist() == [0, 1, 4]
    assert context.pre_num_conv_tokens == 4
    assert context.pre_num_ranks == 1
    assert not context.is_first_rank
    assert context.post_num_ranks == 1
    assert not context.is_last_rank


@pytest.mark.parametrize('use_tf32x3', [False, True])
def test_precision_keyword(use_tf32x3: bool, monkeypatch):
    monkeypatch.setattr(context.dist, 'get_world_size', lambda group: 2)
    monkeypatch.setattr(context.dist, 'get_rank', lambda group: 0)
    kwargs = dict(cu_seqlens=torch.tensor([0, 256]), group=object(), use_tf32x3_affine_chain=use_tf32x3)
    if use_tf32x3:
        cp_context = build_cp_context(**kwargs)
        assert not hasattr(cp_context, 'use_tf32x3_affine_chain')
    else:
        with pytest.raises(ValueError, match='use_tf32x3_affine_chain=False'):
            build_cp_context(**kwargs)


@pytest.mark.parametrize(
    ('is_nvidia', 'is_npu', 'device_name', 'capability', 'supported'),
    [
        pytest.param(True, False, 'cuda:1', (7, 5), False, id='turing'),
        pytest.param(True, False, 'cuda:1', (8, 0), True, id='ampere'),
        pytest.param(False, False, 'cuda:1', (9, 0), False, id='amd'),
        pytest.param(False, False, 'cpu', (0, 0), False, id='cpu'),
        pytest.param(False, True, 'npu:1', None, True, id='ascend'),
    ],
)
def test_device_requirement(is_nvidia, is_npu, device_name, capability, supported, monkeypatch):
    monkeypatch.setattr(context, 'IS_NVIDIA', is_nvidia)
    monkeypatch.setattr(context, 'IS_NPU', is_npu)
    device = SimpleNamespace(type='npu', index=1) if is_npu else torch.device(device_name)
    checked_devices = []

    def get_capability(device_index):
        checked_devices.append(device_index)
        return capability

    monkeypatch.setattr(context, 'get_device_capability', get_capability)
    if supported:
        context._check_cp_device(device)
    else:
        with pytest.raises(RuntimeError, match='compute capability >= 8.0'):
            context._check_cp_device(device)
    assert checked_devices == ([1] if is_nvidia else [])


def test_recursive_doubling_context_copy():
    ctx = get_cp_cu_seqlens(torch.tensor([0, 5, 12]), world_size=3, rank=1,
                            state_method='recursive_doubling')
    copied = ctx.copy_for_backward()
    assert copied.state_method == 'recursive_doubling'
    assert copied.cu_seqlens_cpu.tolist() == [0, 1, 4]
    with pytest.raises(NotImplementedError, match='contiguous'):
        get_cp_cu_seqlens(torch.tensor([0, 12]), world_size=3, rank=1,
                          state_method='recursive_doubling', layout='zigzag')


@pytest.mark.parametrize(('size', 'offsets'), [(1, [0, 8]), (3, [0, 5, 16, 24]), (8, [0, 19, 32, 33, 64])])
def test_segmented_scan_edges(size, offsets):
    from fla.ops.cp.recursive_doubling import scan_edges

    contexts = [get_cp_cu_seqlens(torch.tensor(offsets), world_size=size, rank=r) for r in range(size)]
    for forward in (True, False):
        plans = [list(scan_edges(ctx, rank, size, forward)) for rank, ctx in enumerate(contexts)]
        maps = [[rank] for rank in range(size)]
        for step in range(len(plans[0])):
            sends = {(rank, p[step][1]) for rank, p in enumerate(plans) if p[step][1] is not None}
            receives = {(p[step][0], rank) for rank, p in enumerate(plans) if p[step][0] is not None}
            assert sends == receives
            if step < len(plans[0]) - 1:
                maps = [(maps[p[step][0]] if p[step][0] is not None else []) + maps[rank]
                        for rank, p in enumerate(plans)]
        for rank, (ctx, plan) in enumerate(zip(contexts, plans)):
            source = plan[-1][0]
            actual = [] if source is None else maps[source]
            expected = (list(range(rank - ctx.pre_num_ranks, rank)) if forward else
                        list(range(rank + ctx.post_num_ranks, rank, -1)))
            assert actual == expected
