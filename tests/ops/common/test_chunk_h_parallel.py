# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.common.chunk_h import chunk_bwd_dh as chunk_bwd_dh_ref
from fla.ops.common.chunk_h import chunk_bwd_kernel_dh, chunk_fwd_kernel_h
from fla.ops.common.chunk_h import chunk_fwd_h as chunk_fwd_h_ref
from fla.ops.common.chunk_h_parallel import (
    chunk_bwd_dh as chunk_bwd_dh_parallel,
)
from fla.ops.common.chunk_h_parallel import (
    chunk_bwd_kernel_dh_parallel,
    chunk_bwd_kernel_dh_reduction,
    chunk_fwd_kernel_h_parallel,
    chunk_fwd_kernel_h_reduction,
)
from fla.ops.common.chunk_h_parallel import (
    chunk_fwd_h as chunk_fwd_h_parallel,
)
from fla.ops.common.chunk_h_split import chunk_bwd_dh as chunk_bwd_dh_split
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.constant import RCP_LN2
from fla.utils import assert_close, device


def _find_autotuner(kernel):
    fn = kernel
    while fn is not None:
        if hasattr(fn, 'configs') and hasattr(fn, 'cache'):
            return fn
        fn = getattr(fn, 'fn', None)
    return None


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'use_g', 'use_gk', 'varlen'),
    [
        pytest.param(2, 256, 2, 64, 64, True, False, False, id='dense-g'),
        pytest.param(2, 256, 2, 64, 64, False, True, False, id='dense-gk'),
        pytest.param(1, 256, 2, 64, 64, True, False, True, id='varlen-g'),
    ],
)
def test_chunk_h_parallel_cold_autotune_matches_sequential(
    monkeypatch: pytest.MonkeyPatch,
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    use_g: bool,
    use_gk: bool,
    varlen: bool,
):
    torch.manual_seed(42)
    dtype = torch.float32
    cu_seqlens = torch.tensor([0, 128, T], dtype=torch.long, device=device) if varlen else None
    N = B if cu_seqlens is None else len(cu_seqlens) - 1

    monkeypatch.setattr('fla.utils.testing.FLA_CI_ENV', False)

    # Narrow producer/reference configs to 1 for fast CI execution while keeping
    # multiple configs on the in-place reduction kernels to exercise autotuning.
    bench_calls = {'fwd': 0, 'bwd': 0}

    def _track_bench(tuner, key: str):
        orig_bench = tuner._bench

        def _counted_bench(*args, **kwargs):
            bench_calls[key] += 1
            return orig_bench(*args, **kwargs)

        monkeypatch.setattr(tuner, '_bench', _counted_bench)

    for kernel, n_configs, track_key in (
        (chunk_fwd_kernel_h, 1, None),
        (chunk_bwd_kernel_dh, 1, None),
        (chunk_fwd_kernel_h_parallel, 1, None),
        (chunk_bwd_kernel_dh_parallel, 1, None),
        (chunk_fwd_kernel_h_reduction, 4, 'fwd'),
        (chunk_bwd_kernel_dh_reduction, 4, 'bwd'),
    ):
        tuner = _find_autotuner(kernel)
        if tuner is not None:
            monkeypatch.setattr(tuner, 'configs', tuner.configs[:n_configs])
            monkeypatch.setattr(tuner, 'cache', {})
            monkeypatch.setattr(tuner, 'cache_results', False, raising=False)
            if track_key is not None:
                _track_bench(tuner, track_key)

    q = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
    do = torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1
    g = -torch.rand(B, T, H, device=device, dtype=torch.float32) * 0.1 if use_g else None
    gk = -torch.rand(B, T, H, K, device=device, dtype=torch.float32) * 0.1 if use_gk else None
    h0 = torch.randn(N, H, K, V, device=device, dtype=torch.float32) * 0.1
    dht = torch.randn(N, H, K, V, device=device, dtype=torch.float32) * 0.1
    scale = K ** -0.5

    # chunk_h uses exp2 (base-2 log decay), whereas chunk_h_parallel uses exp (natural log decay).
    g_ref = g * RCP_LN2 if g is not None else None
    gk_ref = gk * RCP_LN2 if gk is not None else None

    ref_h, ref_ht = chunk_fwd_h_ref(
        k=k,
        v=v,
        g=g_ref,
        gk=gk_ref,
        h0=h0,
        output_final_state=True,
        states_in_fp32=True,
        cu_seqlens=cu_seqlens,
        chunk_size=64,
    )
    ref_dh, ref_dh0 = chunk_bwd_dh_ref(
        q=q,
        k=k,
        v=v,
        do=do,
        h0=h0,
        dht=dht,
        scale=scale,
        g=g_ref,
        gk=gk_ref,
        states_in_fp32=True,
        cu_seqlens=cu_seqlens,
        chunk_size=64,
    )

    # First iteration runs cold multi-config autotuning on the in-place
    # reduction kernels; second iteration verifies the cached warm path.
    cold_h, cold_ht = chunk_fwd_h_parallel(
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=None,
        h0=h0,
        output_final_state=True,
        states_in_fp32=True,
        cu_seqlens=cu_seqlens,
        chunk_size=64,
    )
    cold_dh, cold_dh0 = chunk_bwd_dh_parallel(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=None,
        do=do,
        h0=h0,
        dht=dht,
        scale=scale,
        states_in_fp32=True,
        cu_seqlens=cu_seqlens,
        chunk_size=64,
    )
    assert bench_calls == {'fwd': 4, 'bwd': 4}

    warm_h, warm_ht = chunk_fwd_h_parallel(
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=None,
        h0=h0,
        output_final_state=True,
        states_in_fp32=True,
        cu_seqlens=cu_seqlens,
        chunk_size=64,
    )
    warm_dh, warm_dh0 = chunk_bwd_dh_parallel(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=None,
        do=do,
        h0=h0,
        dht=dht,
        scale=scale,
        states_in_fp32=True,
        cu_seqlens=cu_seqlens,
        chunk_size=64,
    )
    assert bench_calls == {'fwd': 4, 'bwd': 4}

    # Cold autotune must be bit-consistent with the warm cached path and match sequential chunk_h.
    assert_close('cold-vs-warm h', warm_h, cold_h, ratio=1e-5)
    assert_close('cold-vs-warm ht', warm_ht, cold_ht, ratio=1e-5)
    assert_close('cold-vs-warm dh', warm_dh, cold_dh, ratio=1e-5)
    assert_close('cold-vs-warm dh0', warm_dh0, cold_dh0, ratio=1e-5)
    assert_close(' h', ref_h, cold_h, ratio=1e-3)
    assert_close('ht', ref_ht, cold_ht, ratio=1e-3)
    assert_close('dh', ref_dh, cold_dh, ratio=1e-3)
    assert_close('dh0', ref_dh0, cold_dh0, ratio=1e-3)


@pytest.mark.parametrize(
    ('state_v_first', 'varlen', 'state_heads'),
    [
        pytest.param(False, False, 'kv', id='dense-kv'),
        pytest.param(False, True, 'q', id='varlen-q'),
        pytest.param(True, False, 'q', id='dense-vfirst-q'),
        pytest.param(True, True, 'kv', id='varlen-vfirst-kv'),
    ],
)
def test_chunk_bwd_dh_gqa_matches_expanded_reference(
    state_v_first: bool,
    varlen: bool,
    state_heads: str,
):
    torch.manual_seed(42)
    B, T, H, HQ, K, V = (1, 96, 2, 6, 32, 32) if varlen else (3, 64, 2, 6, 32, 32)
    NG = HQ // H
    BT = 16
    cu_seqlens = torch.tensor([0, 32, 64, T], dtype=torch.long, device=device) if varlen else None
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    state_shape = (V, K) if state_v_first else (K, V)

    q = torch.randn(B, T, HQ, K, device=device, dtype=torch.float32) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32) * 0.1
    do = torch.randn(B, T, HQ, V, device=device, dtype=torch.float32) * 0.1
    g = -torch.rand(B, T, H, device=device, dtype=torch.float32) * 0.1
    scale = K ** -0.5

    n_state_heads = H if state_heads == 'kv' else HQ
    h0 = torch.randn(N, n_state_heads, *state_shape, device=device, dtype=torch.float32) * 0.1
    dht = torch.randn(N, n_state_heads, *state_shape, device=device, dtype=torch.float32) * 0.1

    # Build exact HQ == H reference by expanding KV/gate heads and placing per-KV dht in slot 0.
    k_exp = k.repeat_interleave(NG, dim=2)
    v_exp = v.repeat_interleave(NG, dim=2)
    g_exp = g.repeat_interleave(NG, dim=2)
    h0_exp = h0.repeat_interleave(NG, dim=1) if state_heads == 'kv' else h0
    if state_heads == 'kv':
        dht_exp = dht.new_zeros(N, H, NG, *state_shape)
        dht_exp[:, :, 0] = dht
        dht_exp = dht_exp.view(N, HQ, *state_shape)
    else:
        dht_exp = dht

    ref_dh, ref_dh0_hq = chunk_bwd_dh_ref(
        q=q,
        k=k_exp,
        v=v_exp,
        do=do,
        h0=h0_exp,
        dht=dht_exp,
        scale=scale,
        g=g_exp * RCP_LN2,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        states_in_fp32=True,
    )
    ref_dh0 = ref_dh0_hq.view(N, H, NG, *state_shape).sum(dim=2) if state_heads == 'kv' else ref_dh0_hq

    got_dh, got_dh0 = chunk_bwd_dh_ref(
        q=q,
        k=k,
        v=v,
        do=do,
        h0=h0,
        dht=dht,
        scale=scale,
        g=g * RCP_LN2,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        states_in_fp32=True,
    )
    assert_close('chunk_h gqa dh', ref_dh, got_dh, ratio=1e-5)
    assert_close('chunk_h gqa dh0', ref_dh0, got_dh0, ratio=1e-5)

    if not state_v_first:
        got_dh_p, got_dh0_p = chunk_bwd_dh_parallel(
            q=q,
            k=k,
            v=v,
            g=g,
            gk=None,
            gv=None,
            do=do,
            h0=h0,
            dht=dht,
            scale=scale,
            states_in_fp32=True,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
        )
        assert_close('chunk_h_parallel gqa dh', ref_dh, got_dh_p, ratio=1e-3)
        assert_close('chunk_h_parallel gqa dh0', ref_dh0, got_dh0_p, ratio=1e-3)

        split_size = 32
        split_offsets = prepare_chunk_offsets(cu_seqlens, split_size) if cu_seqlens is not None else None
        split_indices = prepare_chunk_indices(cu_seqlens, split_size) if cu_seqlens is not None else None
        got_dhr_s, got_dh0_s = chunk_bwd_dh_split(
            q=q,
            k=k,
            v=v,
            g=g,
            gk=None,
            gv=None,
            do=do,
            h0=h0,
            dht=dht,
            scale=scale,
            cu_seqlens=cu_seqlens,
            split_offsets=split_offsets,
            split_indices=split_indices,
            chunk_size=BT,
            split_size=split_size,
            states_in_fp32=True,
        )
        ref_dhr_s, ref_dh0_s_hq = chunk_bwd_dh_split(
            q=q,
            k=k_exp,
            v=v_exp,
            g=g_exp,
            gk=None,
            gv=None,
            do=do,
            h0=h0_exp,
            dht=dht_exp,
            scale=scale,
            cu_seqlens=cu_seqlens,
            split_offsets=split_offsets,
            split_indices=split_indices,
            chunk_size=BT,
            split_size=split_size,
            states_in_fp32=True,
        )
        ref_dh0_s = ref_dh0_s_hq.view(N, H, NG, K, V).sum(dim=2) if state_heads == 'kv' else ref_dh0_s_hq
        assert_close('chunk_h_split gqa dhr', ref_dhr_s, got_dhr_s, ratio=1e-5)
        assert_close('chunk_h_split gqa dh0', ref_dh0_s, got_dh0_s, ratio=1e-5)
        assert_close('chunk_h_split vs chunk_h dh0', ref_dh0, got_dh0_s, ratio=1e-3)
