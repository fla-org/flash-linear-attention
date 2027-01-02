# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Checkpoint replay should restore the original CP entry without a second forward exchange."""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from fla.ops.cp import build_cp_context, cp_recompute_context_fn
from fla.ops.cp.checkpoint_state_cache import _cache_cp_entry
from fla.ops.cp.context import get_cp_cu_seqlens
from fla.utils import IS_NPU, device


@pytest.fixture
def cp_checkpoint_case():
    contexts = [get_cp_cu_seqlens(torch.tensor([0, 6, 7, 8]), world_size=2, rank=1, group=object()) for _ in range(2)]
    calls, scopes, completions = [], [], []

    @_cache_cp_entry
    def prepare(k, w, u, g=None, gk=None, bg=None, v=None, initial_state=None,
                cu_seqlens=None, chunk_size=64, state_v_first=False, use_graph=False, context=None):
        calls.append(context)
        entry = k.new_zeros((3, 1, 2, 2))
        entry[0] = k.detach().mean()
        return entry

    def context_fn():
        pair = cp_recompute_context_fn()
        scopes.append(weakref.ref(pair[1]))
        return pair

    def region(x):
        for ctx in contexts:
            entry = prepare(x, x, x, context=ctx, cu_seqlens=ctx.cu_seqlens)
            # Local consumers may mutate their entry without altering the snapshot.
            entry.add_(1)
            x = (x + entry.sum()).sin()
        # Checkpoint may stop replay before this call.
        prepare(x, x, x, context=contexts[-1])
        completions.append(True)
        return x

    def snapshots():
        return [weakref.ref(item[1]) for scope in scopes if scope() is not None for item in scope().entries]

    return SimpleNamespace(
        contexts=contexts, calls=calls, scopes=scopes, completions=completions,
        context_fn=context_fn, region=region, snapshots=snapshots,
    )


@pytest.mark.parametrize('early_stop', [False, True], ids=['complete-replay', 'early-stop'])
def test_cp_recompute_checkpoint_lifecycle(cp_checkpoint_case, early_stop):
    case = cp_checkpoint_case
    inputs = [torch.full((1, 4, 1, 2), value, dtype=torch.float64, requires_grad=True) for value in (.1, .2)]
    references = [x.detach().clone().requires_grad_() for x in inputs]
    expected = [case.region(x) for x in references]
    for output in expected:
        output.sum().backward()
    case.calls.clear()
    case.completions.clear()
    with set_checkpoint_early_stop(early_stop):
        outputs = [checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn) for x in inputs]
    saved = case.snapshots()
    replay_scopes = [scope() for scope in case.scopes]
    per_checkpoint = 3
    assert len(saved) == 2 * per_checkpoint
    assert all(ref().shape == (1, 1, 2, 2) for ref in saved)
    assert all(torch.equal(output, reference) for output, reference in zip(outputs, expected))
    outputs[1].sum().backward()
    assert all(ref() is not None for ref in saved[:per_checkpoint])
    assert all(ref() is None for ref in saved[per_checkpoint:])
    outputs[0].sum().backward()
    assert all(torch.equal(x.grad, reference.grad) for x, reference in zip(inputs, references))
    assert len(case.calls) == 6
    assert all(scope.position == (2 if early_stop else 3) for scope in replay_scopes)
    assert len(case.completions) == (2 if early_stop else 4)
    assert all(ref() is None for ref in saved)
    unused = checkpoint(case.region, inputs[0], use_reentrant=False, context_fn=case.context_fn)
    discarded = case.snapshots()
    assert len(discarded) == per_checkpoint
    del unused
    gc.collect()
    assert all(ref() is None for ref in discarded)


@pytest.mark.parametrize(
    ('failure', 'error'),
    [
        ('forward', 'test failure'),
        ('replay', 'test failure'),
        ('metadata', 'context metadata'),
        ('repeated', 'one replay'),
        ('nested', 'Nested CP'),
    ],
)
def test_cp_recompute_failure_releases_entries(cp_checkpoint_case, failure, error):
    case = cp_checkpoint_case
    fail = failure == 'forward'
    saved = []

    def region(x):
        result = case.region(x)
        if not saved:
            saved.extend(case.snapshots())
        if fail:
            raise RuntimeError('test failure after state preparation')
        if failure == 'nested':
            return checkpoint(case.region, result, use_reentrant=False, context_fn=case.context_fn)
        return result

    x = torch.ones(1, 4, 1, 2, requires_grad=True)
    with pytest.raises(RuntimeError, match=error), set_checkpoint_early_stop(False):
        output = checkpoint(region, x, use_reentrant=False, context_fn=case.context_fn)
        if failure == 'metadata':
            case.contexts[0].cu_seqlens.add_(0)
        elif failure == 'repeated':
            output.sum().backward(retain_graph=True)
        fail = failure == 'replay'
        output.sum().backward()
    assert len(saved) == 3 and all(ref() is None for ref in saved)
    checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn).sum().backward()


def _check_entry_replay(rank, world_size):
    from fla.ops.cp.backends.triton_ascend import chunk_delta_h
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.kda import chunk_kda

    torch.manual_seed(42 + rank)
    T, H, D = 512, 4, 128
    cu = torch.tensor([0, T + 37, world_size * T], dtype=torch.long, device=device)
    ctx = build_cp_context(cu, group=dist.group.WORLD)
    q, k = [F.normalize(torch.randn(1, T, H, D, device=device), dim=-1).bfloat16() for _ in range(2)]
    v = torch.randn_like(q)
    beta = torch.rand(1, T, H, device=device, dtype=torch.bfloat16)
    do = torch.randn_like(v)

    for op in (chunk_kda, chunk_gated_delta_rule):
        shape = q.shape if op is chunk_kda else q.shape[:-1]
        g = F.logsigmoid(torch.randn(shape, device=device)) * 0.05
        inputs = [x.requires_grad_() for x in (q, k, v, g, beta)]

        def core(q, k, v, g, beta, fn=op):
            return fn(q=q, k=k, v=v, g=g, beta=beta, cp_context=ctx)[0]

        def run(**kwargs):
            with patch.object(chunk_delta_h, 'all_gather_into_tensor', wraps=chunk_delta_h.all_gather_into_tensor) as gather:
                out = checkpoint(core, *inputs, use_reentrant=False, **kwargs)
                grads = torch.autograd.grad(out, inputs, do)
            return (out, *grads), gather.call_count

        reference, reference_calls = run()
        actual, cached_calls = run(context_fn=cp_recompute_context_fn)
        # Ordinary checkpointing replays the forward gather. Both paths need the backward gather.
        assert (reference_calls, cached_calls) == (3, 2)
        for expected, result in zip(reference, actual):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.skipif(not IS_NPU, reason='requires Triton-Ascend CP')
def test_cp_recompute_ascend(run_distributed):
    run_distributed(_check_entry_replay, world_size=2)
