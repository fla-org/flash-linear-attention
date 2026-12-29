# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import sys
from functools import cache
from types import SimpleNamespace

import pytest
import torch

from fla import backends
from fla.ops.mamba2 import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined, selective_state_update
from fla.ops.mamba2.backends import mamba_ssm as mamba_ssm_backend
from fla.ops.mamba2.naive import naive_mamba_chunk_scan, naive_selective_state_update
from fla.ops.mamba2.third_party.mamba_ssm.ops.triton import ssd_combined
from fla.utils import assert_close, device


@pytest.fixture(autouse=True)
def use_vendored_kernels(monkeypatch):
    monkeypatch.setenv('FLA_MAMBA_SSM', '0')


@pytest.mark.skipif(device != 'cuda', reason='Mamba2 SSD kernels require CUDA')
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'G', 'P', 'N', 'chunk_size', 'D_has_hdim', 'use_z', 'use_initial_state', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-G{}-P{}-N{}-chunk{}-D_has_hdim{}-z{}-h0{}-{}".format(*test))
        for test in [
            # a single partial chunk
            (1, 63, 2, 1, 64, 16, 64, False, False, False, torch.float32),
            # grouped heads and a partial last chunk
            (2, 300, 4, 2, 64, 64, 64, False, True, True, torch.float32),
            # a scalar D per head shared by several head_dim tiles in the backward
            (2, 512, 4, 1, 128, 128, 256, False, False, False, torch.bfloat16),
            (2, 1000, 8, 4, 64, 128, 256, True, True, False, torch.bfloat16),
            (1, 2000, 4, 4, 32, 64, 128, True, False, True, torch.float16),
        ]
    ],
)
def test_mamba_chunk_scan_combined(
    B: int,
    T: int,
    H: int,
    G: int,
    P: int,
    N: int,
    chunk_size: int,
    D_has_hdim: bool,
    use_z: bool,
    use_initial_state: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    x = torch.randn(B, T, H, P, dtype=dtype, device=device).requires_grad_(True)
    dt = (torch.randn(B, T, H, device=device) - 2).to(dtype).requires_grad_(True)
    A = torch.empty(H, device=device).uniform_(-16, -1).requires_grad_(True)
    b = torch.randn(B, T, G, N, dtype=dtype, device=device).requires_grad_(True)
    c = torch.randn(B, T, G, N, dtype=dtype, device=device).requires_grad_(True)
    D = torch.randn(*((H, P) if D_has_hdim else (H,)), device=device).requires_grad_(True)
    z = torch.randn(B, T, H, P, dtype=dtype, device=device).requires_grad_(True) if use_z else None
    dt_bias = torch.randn(H, device=device).requires_grad_(True)
    h0 = torch.randn(B, H, P, N, device=device).requires_grad_(True) if use_initial_state else None
    inputs = {'x': x, 'dt': dt, 'A': A, 'B': b, 'C': c, 'D': D, 'z': z, 'dt_bias': dt_bias, 'initial_states': h0}
    leaves = {name: tensor for name, tensor in inputs.items() if tensor is not None}

    ref, ref_ht = naive_mamba_chunk_scan(**inputs, dt_softplus=True)
    do, dht = torch.randn_like(ref), torch.randn_like(ref_ht)
    ((ref * do).sum() + (ref_ht * dht).sum()).backward()
    ref_grads = {name: tensor.grad for name, tensor in leaves.items()}
    for tensor in leaves.values():
        tensor.grad = None

    tri, tri_ht = mamba_chunk_scan_combined(**inputs, chunk_size=chunk_size, dt_softplus=True, return_final_states=True)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    for name, tensor in leaves.items():
        assert_close(f'd{name}', ref_grads[name], tensor.grad, 0.005)


@pytest.mark.skipif(device != 'cuda', reason='Mamba2 SSD kernels require CUDA')
@pytest.mark.parametrize(
    ('B', 'H', 'G', 'P', 'N', 'tie_hdim', 'use_z', 'dtype'),
    [
        pytest.param(*test, id="B{}-H{}-G{}-P{}-N{}-tie_hdim{}-z{}-{}".format(*test))
        for test in [
            # per-head A, dt and dt_bias broadcast over head_dim, as `fla.layers.mamba2` passes them
            (2, 4, 1, 64, 16, True, False, torch.float32),
            (3, 8, 4, 64, 128, True, True, torch.bfloat16),
            # per-channel parameters and the 8-warp config for N > 128
            (1, 4, 2, 128, 256, False, True, torch.float16),
        ]
    ],
)
def test_selective_state_update(B: int, H: int, G: int, P: int, N: int, tie_hdim: bool, use_z: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    state = torch.randn(B, H, P, N, dtype=dtype, device=device)
    x = torch.randn(B, H, P, dtype=dtype, device=device)
    b = torch.randn(B, G, N, dtype=dtype, device=device)
    c = torch.randn(B, G, N, dtype=dtype, device=device)
    D = torch.randn(H, P, device=device)
    z = torch.randn(B, H, P, dtype=dtype, device=device) if use_z else None
    if tie_hdim:
        A = -torch.empty(H, device=device).uniform_(1, 16)[:, None, None].expand(H, P, N)
        dt = (torch.randn(B, H, device=device) - 2).to(dtype)[:, :, None].expand(B, H, P)
        dt_bias = torch.randn(H, device=device)[:, None].expand(H, P)
    else:
        A = -torch.empty(H, P, N, device=device).uniform_(1, 16)
        dt = (torch.randn(B, H, P, device=device) - 2).to(dtype)
        dt_bias = torch.randn(H, P, device=device)
    inputs = {'x': x, 'dt': dt, 'A': A, 'B': b, 'C': c, 'D': D, 'z': z, 'dt_bias': dt_bias, 'dt_softplus': True}

    ref, ref_state = naive_selective_state_update(state, **inputs)
    tri = selective_state_update(state, **inputs)

    assert_close('o', ref, tri, 0.005)
    assert_close('state', ref_state, state, 0.005)


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize('route', ['default', 'disabled', 'unavailable', 'broken-install'])
def test_mamba_ssm_dispatch(monkeypatch, route):
    MambaSSMBackend = mamba_ssm_backend.MambaSSMBackend
    if route == 'default':
        monkeypatch.delenv('FLA_MAMBA_SSM')
    elif route != 'disabled':
        monkeypatch.setenv('FLA_MAMBA_SSM', '1')
    calls = []

    def kernel(name):
        def call(*args, **kwargs):
            calls.append((name, args, kwargs))
            return name
        return call

    if route == 'broken-install':
        # `mamba_ssm` is found but fails to import; a fresh cache keeps the result out of other tests
        monkeypatch.setattr(backends, 'find_spec_cached', lambda name: object())
        monkeypatch.setitem(sys.modules, 'mamba_ssm', None)
        monkeypatch.setattr(mamba_ssm_backend, '_import_kernels', cache(mamba_ssm_backend._import_kernels.__wrapped__))
    else:
        monkeypatch.setattr(MambaSSMBackend, 'is_available', classmethod(lambda cls: route != 'unavailable'))
        names = ('mamba_chunk_scan_combined', 'mamba_split_conv1d_scan_combined', 'selective_state_update')
        kernels = SimpleNamespace(**{name: kernel(name) for name in names})
        monkeypatch.setattr(mamba_ssm_backend, '_import_kernels', lambda: (kernels, kernels))
    monkeypatch.setattr(ssd_combined.MambaChunkScanCombinedFn, 'apply', kernel('vendored'))

    result = mamba_chunk_scan_combined('x', 'dt', 'A', 'B', 'C', 64, D='D')
    if route == 'default':
        assert result == 'mamba_chunk_scan_combined'
        assert calls == [('mamba_chunk_scan_combined', ('x', 'dt', 'A', 'B', 'C', 64), {'D': 'D'})]
        assert mamba_split_conv1d_scan_combined('zxbcdt', ngroups=2) == 'mamba_split_conv1d_scan_combined'
        assert selective_state_update('state', z='z') == 'selective_state_update'
        assert calls[1:] == [
            ('mamba_split_conv1d_scan_combined', ('zxbcdt',), {'ngroups': 2}),
            ('selective_state_update', ('state',), {'z': 'z'}),
        ]
    else:
        assert result == 'vendored'
        assert [name for name, *_ in calls] == ['vendored']
