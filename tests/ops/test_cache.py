# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import ast
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl

from fla.modules.causal_conv1d.ops import causal_conv1d_bwd_kernel, causal_conv1d_fwd_kernel
from fla.modules.norm.l2norm import l2norm_bwd_kernel, l2norm_fwd_kernel
from fla.modules.token_shift import token_shift_bwd_kernel_long, token_shift_fwd_kernel_long
from fla.ops.gla.chunk import chunk_gla_bwd_kernel_inter
from fla.ops.utils import cache as cache_module
from fla.ops.utils.cache import AutotuneKey, fla_cache_autotune
from fla.utils import device


# Multiple configs are required to actually exercise the autotune benchmark path, which is where Triton's default pre_hook
# clones each `restore_value` argument and previously crashed when the argument was None.
@fla_cache_autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=8),
    ],
    key=['N'],
    restore_value=['x'],
)
@triton.jit
def _optional_restore_kernel(x, y, N, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    if x is not None:
        tl.store(y + idx, tl.load(x + idx, mask=mask), mask=mask)
    else:
        tl.store(y + idx, tl.zeros_like(idx), mask=mask)


@pytest.mark.skipif(
    not torch.cuda.is_available() and device != "npu",
    reason="requires CUDA or NPU",
)
def test_fla_cache_autotune_handles_none_restore_value():
    """A None argument listed in restore_value must not crash autotuning.

    Triton's default pre_hook clones every ``restore_value`` argument during benchmarking;
    if the argument is None this raises ``AttributeError: 'NoneType' object has no attribute 'clone'``.
    CachedAutotuner installs None-safe pre/post hooks to avoid this;
    the test exercises the multi-config (benchmark) path so the pre_hook is actually invoked.
    """
    N = 1024
    y = torch.zeros(N, dtype=torch.int32, device=device)

    # Baseline: restore-value arg is a real tensor — should produce ones.
    x = torch.ones(N, dtype=torch.int32, device=device)
    _optional_restore_kernel[(triton.cdiv(N, 128),)](x, y, N)
    assert torch.equal(y, torch.ones(N, dtype=torch.int32, device=device))

    # Use a different key so the benchmark path runs again, this time with the restore_value arg set to None.
    # Pre-fix this raised AttributeError: 'NoneType' object has no attribute 'clone'.
    M = 2048
    y2 = torch.full((M,), 7, dtype=torch.int32, device=device)
    _optional_restore_kernel[(triton.cdiv(M, 128),)](None, y2, M)
    assert torch.equal(y2, torch.zeros(M, dtype=torch.int32, device=device))


@pytest.mark.parametrize("autotuner", [
    pytest.param(causal_conv1d_fwd_kernel.fn, id="causal_conv1d_fwd"),
    pytest.param(causal_conv1d_bwd_kernel.fn, id="causal_conv1d_bwd"),
    pytest.param(token_shift_fwd_kernel_long.fn, id="token_shift_fwd_long"),
    pytest.param(token_shift_bwd_kernel_long.fn, id="token_shift_bwd_long"),
    pytest.param(l2norm_fwd_kernel, id="l2norm_fwd"),
    pytest.param(l2norm_bwd_kernel, id="l2norm_bwd"),
])
def test_kernels_do_not_take_unused_nb(autotuner):
    """Changing the row-count bucket must not require a new tuning round or JIT specialization."""
    assert 'NB' not in autotuner.keys
    assert 'NB' not in autotuner.arg_names


@pytest.mark.parametrize(
    ('BK', 'num_warps', 'accepted'),
    [
        pytest.param(32, 4, False, id='unsafe-wgmma'),
        pytest.param(64, 2, False, id='oversized-key-tile'),
        pytest.param(32, 2, True, id='builtin-config'),
        pytest.param(16, 4, True, id='external-config'),
    ],
)
def test_gla_cached_config_respects_pruning(monkeypatch, BK, num_warps, accepted):
    autotuner = chunk_gla_bwd_kernel_inter.fn
    configs = [triton.Config({'BK': bk, 'BV': 64}, num_warps=2, num_stages=2) for bk in (32, 64)]
    cfg = triton.Config({'BK': BK, 'BV': 64}, num_warps=num_warps, num_stages=2)
    key = AutotuneKey(autotune_key=(64, True, 32, 64))
    monkeypatch.setattr('fla.ops.gla.chunk.IS_NVIDIA_HOPPER', True)
    monkeypatch.setattr('fla.ops.gla.chunk.TRITON_ABOVE_3_6_0', True)
    monkeypatch.setattr('fla.ops.gla.chunk.TRITON_ABOVE_3_8_0', False)
    monkeypatch.setattr(autotuner, 'configs', configs)
    monkeypatch.setattr(autotuner, 'cache', {key.autotune_key: cfg})
    monkeypatch.setattr('fla.ops.utils.cache.load_cached_config', lambda kernel_name, key: {
        'kwargs': cfg.kwargs,
        'num_warps': cfg.num_warps,
        'num_stages': cfg.num_stages,
        'num_ctas': 1,
    })

    autotuner.maybe_load_cached_config(key=key, nargs={}, runtime_kwargs={'K': 32, 'V': 64, 'STATE_V_FIRST': True})

    if accepted:
        assert autotuner.cache[key.autotune_key].all_kwargs() == cfg.all_kwargs()
    else:
        assert key.autotune_key not in autotuner.cache


@pytest.mark.parametrize('supports_triton_3_4', [False, True], ids=['triton-3.3', 'triton-3.4+'])
def test_fla_cache_autotune_guards_do_bench_and_cache_results(monkeypatch, supports_triton_3_4):
    recorded = {}

    if supports_triton_3_4:
        class DummyAutotuner:
            def __init__(
                self, fn, arg_names, configs, key, reset_to_zero, restore_value,
                pre_hook=None, post_hook=None, prune_configs_by=None,
                warmup=None, rep=None, use_cuda_graph=False, do_bench=None, cache_results=False,
            ):
                recorded['do_bench'] = do_bench
                recorded['cache_results'] = cache_results
    else:
        class DummyAutotuner:
            def __init__(
                self, fn, arg_names, configs, key, reset_to_zero, restore_value,
                pre_hook=None, post_hook=None, prune_configs_by=None,
                warmup=None, rep=None, use_cuda_graph=False,
            ):
                recorded['called'] = True

    class DummyCachedAutotuner(DummyAutotuner):
        def __init__(self, fn, arg_names, configs, key, reset_to_zero, restore_value, **kwargs):
            super().__init__(fn, arg_names, configs, key, reset_to_zero, restore_value, **kwargs)

    class DummyKernel:
        __name__ = 'dummy_kernel'
        arg_names = ['x']

    marker = object()
    monkeypatch.setattr(cache_module, 'Autotuner', DummyAutotuner)
    monkeypatch.setattr(cache_module, 'CachedAutotuner', DummyCachedAutotuner)
    monkeypatch.setattr(cache_module, 'TRITON_ABOVE_3_4_0', supports_triton_3_4)

    decorated = fla_cache_autotune(
        configs=[triton.Config({}, num_warps=4)],
        key=['x'],
        do_bench=marker,
        cache_results=True,
    )(DummyKernel())
    assert isinstance(decorated, DummyCachedAutotuner)
    if supports_triton_3_4:
        assert recorded == {'do_bench': marker, 'cache_results': True}
    else:
        assert recorded == {'called': True}


def test_triton_autotune_decorators_do_not_pass_unguarded_do_bench():
    root = Path(__file__).resolve().parents[2]
    offenders = []
    for path in sorted((root / 'fla').rglob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == 'autotune'
                    and isinstance(dec.func.value, ast.Name)
                    and dec.func.value.id == 'triton'
                ):
                    for kw in dec.keywords:
                        if kw.arg == 'do_bench':
                            offenders.append(f'{path.relative_to(root)}:{dec.lineno}')
    assert not offenders, f'Direct @triton.autotune(do_bench=...) breaks Triton 3.3: {offenders}'
