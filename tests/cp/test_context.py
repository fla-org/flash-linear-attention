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
    assert context.needs_comm is True
    assert context.any_needs_m is False
    assert context.needs_m is False


@pytest.mark.parametrize(
    ('lengths', 'world_size', 'layout', 'expected_comm', 'expected_any_m', 'expected_needs_m'),
    [
        pytest.param([128, 384], 1, 'contiguous', False, False, [False], id='cp1-contiguous'),
        pytest.param([512, 512], 2, 'contiguous', False, False, [False, False], id='cp2-boundary-aligned'),
        pytest.param([300, 400, 324], 2, 'contiguous', True, False, [False, False], id='cp2-cut'),
        pytest.param([10240], 4, 'contiguous', True, True, [False, True, True, False], id='cp4-single'),
        # rank 2 has is_first=False and is_last=False, yet splits two sequences so it needs no transition matrix M
        pytest.param([7000, 3240], 4, 'contiguous', True, True, [False, True, False, False], id='cp4-packed-rank2-split'),
        pytest.param([512, 512], 1, 'zigzag', False, False, [(False, False)], id='cp1-zigzag-aligned'),
        pytest.param([1024], 1, 'zigzag', True, False, [(False, False)], id='cp1-zigzag-single'),
        pytest.param([1024], 2, 'zigzag', True, True, [(False, False), (True, True)], id='cp2-zigzag-single'),
        pytest.param(
            [256, 256, 256, 256],
            4,
            'zigzag',
            True,
            False,
            [(False, False)] * 4,
            id='cp4-zigzag-span2',
        ),
        pytest.param(
            [150, 260, 300, 314],
            4,
            'zigzag',
            True,
            True,
            [(False, False), (False, True), (True, False), (False, True)],
            id='cp4-zigzag-mixed-parts',
        ),
    ],
)
def test_get_cp_cu_seqlens_pruning_flags(
    lengths: list[int],
    world_size: int,
    layout: str,
    expected_comm: bool,
    expected_any_m: bool,
    expected_needs_m: list,
):
    cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.long)
    for rank in range(world_size):
        ctx = get_cp_cu_seqlens(cu_seqlens, world_size=world_size, rank=rank, layout=layout)
        assert ctx.needs_comm is expected_comm
        assert ctx.any_needs_m is expected_any_m
        if layout == 'contiguous':
            assert ctx.needs_m is expected_needs_m[rank]
            assert ctx.needs_m_by_part is None
        else:
            assert ctx.needs_m is None
            assert ctx.needs_m_by_part == expected_needs_m[rank]


def test_cp_context_manual_init_defaults():
    ctx_default = context.FLACPContext(group=object())
    assert ctx_default.needs_comm is True
    assert ctx_default.any_needs_m is True
    assert ctx_default.needs_m is True

    ctx_single = context.FLACPContext(
        group=object(),
        cu_seqlens=torch.tensor([0, 128], dtype=torch.int32),
        is_first_rank=False,
        is_last_rank=False,
    )
    assert ctx_single.needs_m is True

    ctx_multi = context.FLACPContext(
        group=object(),
        cu_seqlens=torch.tensor([0, 64, 128], dtype=torch.int32),
        is_first_rank=False,
        is_last_rank=False,
    )
    assert ctx_multi.needs_m is False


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
