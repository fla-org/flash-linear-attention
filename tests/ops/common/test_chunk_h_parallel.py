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


def _naive_chunk_bwd_dh(
    q: torch.Tensor,
    do: torch.Tensor,
    g: torch.Tensor,
    dht: torch.Tensor | None,
    scale: float,
    chunk_size: int,
    state_v_first: bool,
    cu_seqlens: list[int] | None,
    state_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent fp32 reference for chunk_bwd_dh supporting GQA (HQ >= H)."""
    B, T, HQ, K = q.shape
    V = do.shape[-1]
    H = g.shape[2]
    NG = HQ // H
    BT = chunk_size
    state_shape = (V, K) if state_v_first else (K, V)

    q_f = q.float()
    do_f = do.float()
    g_f = g.float()
    dht_f = dht.float() if dht is not None else None

    if cu_seqlens is None:
        segments = [(b, 0, T) for b in range(B)]
        ns_per_seq = [(T + BT - 1) // BT] * B
        total_ns = ns_per_seq[0]
        dh = torch.zeros(B, total_ns, state_heads, *state_shape, dtype=torch.float32, device=q.device)
    else:
        segments = [(0, cu_seqlens[i], cu_seqlens[i + 1]) for i in range(len(cu_seqlens) - 1)]
        ns_per_seq = [(eos - bos + BT - 1) // BT for _, bos, eos in segments]
        total_ns = sum(ns_per_seq)
        dh = torch.zeros(1, total_ns, state_heads, *state_shape, dtype=torch.float32, device=q.device)

    N = len(segments)
    dh0 = torch.zeros(N, state_heads, *state_shape, dtype=torch.float32, device=q.device)
    boh = 0
    for i_n, (b_idx, bos, eos) in enumerate(segments):
        nt = ns_per_seq[i_n]
        b_dh = (
            dht_f[i_n].clone()
            if dht_f is not None
            else torch.zeros(state_heads, *state_shape, dtype=torch.float32, device=q.device)
        )
        if state_v_first:
            b_dh = b_dh.transpose(-1, -2).contiguous()
        for i_t in range(nt - 1, -1, -1):
            stored = b_dh.transpose(-1, -2) if state_v_first else b_dh
            if cu_seqlens is None:
                dh[b_idx, i_t] = stored
            else:
                dh[0, boh + i_t] = stored
            t0 = bos + i_t * BT
            t1 = min(t0 + BT, eos)
            q_c = q_f[b_idx, t0:t1] * scale  # [L, HQ, K]
            do_c = do_f[b_idx, t0:t1]  # [L, HQ, V]
            g_c = g_f[b_idx, t0:t1]  # [L, H]
            g_last = g_f[b_idx, t1 - 1]  # [H]
            q_g = q_c * torch.exp2(g_c.repeat_interleave(NG, dim=1))[:, :, None]
            contrib_hq = torch.einsum('lhk,lhv->hkv', q_g, do_c)  # [HQ, K, V]
            if state_heads == H and NG > 1:
                decay = torch.exp2(g_last)[:, None, None]
                b_dh = b_dh * decay + contrib_hq.view(H, NG, K, V).sum(dim=1)
            else:
                decay = torch.exp2(g_last.repeat_interleave(NG))[:, None, None]
                b_dh = b_dh * decay + contrib_hq
        dh0[i_n] = b_dh.transpose(-1, -2) if state_v_first else b_dh
        boh += nt
    return dh, dh0


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HQ', 'K', 'V', 'state_v_first', 'cu_seqlens', 'state_heads', 'with_h0'),
    [
        pytest.param(2, 64, 2, 6, 32, 32, False, None, 'kv', True, id='dense-gqa-kv-state'),
        pytest.param(2, 48, 1, 4, 32, 32, True, None, 'kv', True, id='dense-mqa-vfirst'),
        pytest.param(1, 80, 2, 4, 32, 32, False, [0, 32, 32, 80], 'kv', True, id='varlen-gqa-empty-seg'),
        pytest.param(2, 48, 2, 4, 32, 32, False, None, 'kv', False, id='dense-gqa-no-h0'),
        pytest.param(2, 48, 2, 4, 32, 32, False, None, 'hq', True, id='dense-gqa-hq-state'),
    ],
)
def test_chunk_bwd_dh_gqa(
    B: int,
    T: int,
    H: int,
    HQ: int,
    K: int,
    V: int,
    state_v_first: bool,
    cu_seqlens: list[int] | None,
    state_heads: str,
    with_h0: bool,
):
    torch.manual_seed(42)
    cu = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None
    N = B if cu is None else len(cu_seqlens) - 1
    state_shape = (V, K) if state_v_first else (K, V)
    n_state_heads = H if state_heads == 'kv' else HQ

    q = torch.randn(B, T, HQ, K, device=device, dtype=torch.bfloat16) * 0.1
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16) * 0.1
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16) * 0.1
    do = torch.randn(B, T, HQ, V, device=device, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(B, T, H, device=device, dtype=torch.float32) * 0.1
    h0 = (
        torch.randn(N, n_state_heads, *state_shape, device=device, dtype=torch.float32) * 0.1
        if with_h0
        else None
    )
    dht = torch.randn(N, n_state_heads, *state_shape, device=device, dtype=torch.float32) * 0.1
    scale = K ** -0.5

    tri_dh, tri_dh0 = chunk_bwd_dh_ref(
        q=q,
        k=k,
        v=v,
        do=do,
        h0=h0,
        dht=dht,
        scale=scale,
        g=g,
        state_v_first=state_v_first,
        cu_seqlens=cu,
        chunk_size=16,
        states_in_fp32=True,
    )
    ref_dh, ref_dh0 = _naive_chunk_bwd_dh(
        q=q,
        do=do,
        g=g,
        dht=dht,
        scale=scale,
        chunk_size=16,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        state_heads=n_state_heads,
    )

    assert tri_dh.shape == ref_dh.shape
    assert_close('dh', ref_dh, tri_dh, ratio=1e-3)
    if with_h0:
        assert tri_dh0 is not None and tri_dh0.shape == ref_dh0.shape
        assert_close('dh0', ref_dh0, tri_dh0, ratio=1e-3)
    else:
        assert tri_dh0 is None

    if state_heads == 'hq':
        with pytest.raises(AssertionError, match='same number of heads'):
            chunk_bwd_dh_ref(
                q=q,
                k=k,
                v=v,
                do=do,
                h0=h0[:, :H].contiguous(),
                dht=dht,
                scale=scale,
                g=g,
                state_v_first=state_v_first,
                cu_seqlens=cu,
                chunk_size=16,
                states_in_fp32=True,
            )
