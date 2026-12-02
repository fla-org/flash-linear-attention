# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from types import SimpleNamespace

import pytest
import torch

from fla.ops.cp import comm, context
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


@pytest.mark.parametrize(
    ('offsets', 'world_size'),
    [
        pytest.param([0, 20], 5, id='single-sequence'),
        pytest.param([0, 9, 20], 4, id='head-tail-reset'),
        pytest.param([0, 4, 8, 12, 16], 4, id='all-disconnected'),
        pytest.param([0, 1, 7, 14, 20], 5, id='multiple-short-sequences'),
        pytest.param([0, 4, 12, 16], 4, id='zero-count-participants'),
    ],
)
def test_sparse_summary_exchange(offsets, world_size, monkeypatch):
    torch.manual_seed(42)
    length = offsets[-1] // world_size
    head_docs = [next(i for i, end in enumerate(offsets[1:]) if rank * length < end) for rank in range(world_size)]
    tail_docs = [next(i for i, end in enumerate(offsets[1:]) if (rank + 1) * length <= end) for rank in range(world_size)]
    edges = [[int(src < dst and tail_docs[src] == head_docs[dst]) for dst in range(world_size)]
             for src in range(world_size)]
    summaries = torch.randn(world_size, 2, 3, 5, dtype=torch.float64) * .1
    active = any(any(row) for row in edges)
    calls = []
    for rank in range(world_size):
        ctx = get_cp_cu_seqlens(
            cu_seqlens=torch.tensor(offsets),
            world_size=world_size,
            rank=rank,
            group=object(),
            summary_exchange='alltoallv',
        )
        plan = ctx.summary_exchange_plan
        assert plan.send_counts == tuple(edges[rank])
        assert plan.recv_counts == tuple(row[rank] for row in edges)
        assert plan.active == active
        assert ctx.copy_for_backward().summary_exchange_plan is plan
        for forward in (True, False):
            sends = edges[rank] if forward else [row[rank] for row in edges]
            receives = [row[rank] for row in edges] if forward else edges[rank]
            sources = [peer for peer, count in enumerate(receives) if count]

            def exchange(output, input, output_split_sizes, input_split_sizes, group):
                assert input_split_sizes == sends
                assert output_split_sizes == receives
                assert group is ctx.group
                assert input.shape[0] == sum(sends)
                assert torch.equal(input, summaries[rank].expand(sum(sends), -1, -1, -1))
                output.copy_(summaries[sources])
                calls.append((rank, forward))

            monkeypatch.setattr(comm.dist, 'all_to_all_single', exchange)
            received, merge_rank = comm.exchange_cp_summaries(inp=summaries[rank], context=ctx, forward=forward)
            assert torch.equal(received, summaries[sources])
            actual = torch.zeros(2, 3, 2, dtype=torch.float64)
            expected = torch.zeros_like(actual)
            count = len(sources)
            for step, source in enumerate(sources if forward else sources[::-1]):
                index = merge_rank - count + step if forward else merge_rank + count - step
                actual = received[index, ..., 2:] @ actual + received[index, ..., :2]
                expected = summaries[source, ..., 2:] @ expected + summaries[source, ..., :2]
            assert torch.equal(actual, expected)
    assert len(calls) == (2 * world_size if active else 0)


@pytest.mark.parametrize(
    ('layout', 'summary_exchange'),
    [
        pytest.param('zigzag', 'alltoallv', id='sparse-zigzag'),
        pytest.param('contiguous', 'invalid', id='unknown-exchange'),
    ],
)
def test_sparse_summary_exchange_invalid(layout, summary_exchange):
    with pytest.raises(ValueError, match='summary|Sparse'):
        get_cp_cu_seqlens(
            cu_seqlens=torch.tensor([0, 16]),
            world_size=4,
            rank=0,
            layout=layout,
            summary_exchange=summary_exchange,
        )
