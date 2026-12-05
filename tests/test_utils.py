# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import ctypes
import warnings
from contextlib import nullcontext

import pytest
import torch

from fla import utils
from fla.utils.env import CU_LIMIT_STACK_SIZE, cuda_driver, cuda_stack_limit


def test_assert_close_accepts_close_tensors_and_rejects_mismatch():
    ref = torch.tensor([1.0, 2.0, 3.0])
    tri = ref + 1e-7

    utils.assert_close('close', ref, tri, 1e-3)

    with pytest.raises(AssertionError, match='mismatch'):
        utils.assert_close('mismatch', ref, ref + 1.0, 1e-3)


def test_tensor_cache_uses_identity_until_disabled(monkeypatch):
    calls = {'count': 0}

    @utils.tensor_cache
    def cached_add_one(x):
        calls['count'] += 1
        return x + 1

    x = torch.tensor([1.0])
    y = cached_add_one(x)

    assert cached_add_one(x) is y
    assert calls['count'] == 1

    z = x.clone()
    assert cached_add_one(z) is not y
    assert calls['count'] == 2

    monkeypatch.setattr(utils, 'FLA_DISABLE_TENSOR_CACHE', True)
    assert cached_add_one(x) is not y
    assert calls['count'] == 3


@pytest.mark.parametrize(
    ('inference', 'via_view', 'keyword', 'call_in_inference'),
    [
        pytest.param(False, False, False, False, id='ordinary'),
        pytest.param(False, True, False, False, id='view'),
        pytest.param(False, False, True, False, id='keyword'),
        pytest.param(True, False, True, False, id='inference-tensor'),
        pytest.param(False, False, False, True, id='ordinary-in-inference-mode'),
    ],
)
def test_tensor_cache_recomputes_after_mutation(inference, via_view, keyword, call_in_inference):
    @utils.tensor_cache
    def cached_add_one(x):
        return x + 1

    with torch.inference_mode(inference):
        base = torch.tensor([1.0, 2.0])
        x = base[1:] if via_view else base
        with torch.inference_mode() if call_in_inference else nullcontext():
            before = cached_add_one(x=x) if keyword else cached_add_one(x)
            base.add_(3)
            after = cached_add_one(x=x) if keyword else cached_add_one(x)

        torch.testing.assert_close(after, x + 1)
        assert not torch.equal(before, after)


def test_input_guard_makes_tensors_contiguous_except_skipped():
    @utils.input_guard
    def guarded(x, y=None):
        return x, y

    x = torch.randn(2, 3).t()
    y = torch.randn(4, 5).t()
    guarded_x, guarded_y = guarded(x, y)

    assert guarded_x.is_contiguous()
    assert guarded_y.is_contiguous()

    @utils.input_guard(no_guard_contiguous=['y'])
    def skip_y(x, y=None):
        return x, y

    skipped_x, skipped_y = skip_y(x, y)
    assert skipped_x.is_contiguous()
    assert not skipped_y.is_contiguous()

    @utils.input_guard(no_guard_contiguous=('y',))
    def skip_y_with_tuple(x, y=None):
        return x, y

    skipped_x_tuple, skipped_y_tuple = skip_y_with_tuple(x, y)
    assert skipped_x_tuple.is_contiguous()
    assert not skipped_y_tuple.is_contiguous()


def test_deprecate_kwarg_renames_old_keyword_and_warns():
    @utils.deprecate_kwarg('old_value', version='9.9.0', new_name='new_value')
    def fn(new_value=None):
        return new_value

    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always')
        assert fn(old_value=42) == 42

    assert len(records) == 1
    assert issubclass(records[0].category, FutureWarning)
    assert 'old_value' in str(records[0].message)


def test_deprecate_kwarg_can_raise_when_both_names_are_set():
    @utils.deprecate_kwarg('old_value', version='9.9.0', new_name='new_value', raise_if_both_names=True)
    def fn(new_value=None):
        return new_value

    with pytest.raises(ValueError, match='Both `old_value` and `new_value`'):
        fn(old_value=1, new_value=2)


@pytest.mark.skipif(not utils.IS_NVIDIA, reason='The stack limit belongs to a CUDA context')
def test_restore_cuda_stack_gives_back_what_a_candidate_grew():
    """A candidate that spills makes the driver grow every thread's stack; its benchmark must not leave it grown."""
    torch.zeros(1, device=utils.device)
    limit, grown = cuda_stack_limit(), []

    def candidate():
        # what launching a kernel whose frame exceeds the limit makes the driver do
        cuda_driver().cuCtxSetLimit(CU_LIMIT_STACK_SIZE, ctypes.c_size_t(limit + 1024))
        grown.append(cuda_stack_limit())

    utils.restore_cuda_stack()(candidate, quantiles=None)

    assert grown and min(grown) == limit + 1024
    assert cuda_stack_limit() == limit


def test_restore_cuda_stack_leaves_other_backends_alone(monkeypatch):
    monkeypatch.setattr('fla.utils.env.cuda_driver', lambda: None)
    do_bench = object()

    assert utils.restore_cuda_stack(do_bench) is do_bench
    assert utils.restore_cuda_stack() is None


def test_public_utils_are_reexported():
    for name in (
        'assert_close',
        'autotune_cache_kwargs',
        'check_shared_mem',
        'check_transformers_version',
        'device',
        'device_platform',
        'input_guard',
        'is_nvidia_hopper',
        'supports_transformers_next_sequence_length',
        'tensor_cache',
    ):
        assert hasattr(utils, name), name
