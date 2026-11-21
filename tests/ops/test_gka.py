# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gka import chunk_gka, fused_recurrent_gka, naive_recurrent_gka, naive_recurrent_gka_chebyshev
from fla.ops.gka.fused_recurrent import fused_recurrent_gka_fwd
from fla.utils import IS_NPU, assert_close, device


def tol(base: float, dtype: torch.dtype) -> float:
    # bf16 rounds 8x more coarsely than fp16 (7 vs 10 mantissa bits), and the errors scale with it
    return base * 8 if dtype == torch.bfloat16 else base


def make_inputs(B, T, H, K, V, gates, use_alpha, use_initial_state, dtype, N=None):
    N = B if N is None else N
    q = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1)
    k = F.normalize(torch.randn(B, T, H, K), p=2, dim=-1) * torch.rand(B, T, H, 1).sigmoid()
    v = torch.randn(B, T, H, V)
    g = torch.empty(B, T, H).uniform_(0.8, 0.99).log() if gates in ('tied', 'g_only', 'separate') else None
    gk = g if gates == 'tied' else (torch.empty(B, T, H).uniform_(0.8, 0.99).log() if gates == 'separate' else None)
    alpha = torch.rand(B, T, H).sigmoid() if use_alpha else None
    initial_state = None
    if use_initial_state:
        k0 = F.normalize(torch.randn(N, 8, H, K), p=2, dim=-1)
        initial_state = (torch.einsum('nthi,nthj->nhij', k0, k0), torch.randn(N, H, K, V) * 0.1)
        initial_state = tuple(s.to(device) for s in initial_state)
    q, k, v = (x.to(device, dtype) for x in (q, k, v))
    g, gk, alpha = (x.to(device) if x is not None else None for x in (g, gk, alpha))
    return q, k, v, g, gk, alpha, initial_state


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'gates', 'use_alpha', 'use_initial_state', 'dtype', 'num_iter'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-{}-alpha{}-h0{}-{}-iter{}".format(*test))
        for test in [
            (1, 63, 1, 64, 64, 'tied', True, False, torch.float, 5),
            (1, 65, 1, 65, 64, 'tied', True, True, torch.float, 5),
            (2, 500, 4, 60, 60, 'tied', True, True, torch.float, 30),
            (2, 1024, 4, 128, 128, 'tied', False, True, torch.float, 30),
            (2, 256, 4, 64, 100, 'g_only', True, True, torch.float, 30),
            (2, 256, 4, 100, 64, 'none', True, False, torch.float, 30),
            (2, 1024, 4, 128, 128, 'tied', True, True, torch.float16, 30),
            (2, 500, 4, 64, 64, 'g_only', True, True, torch.float16, 5),
            (2, 256, 4, 64, 64, 'separate', True, True, torch.float, 30),
            (2, 1024, 4, 128, 128, 'tied', True, True, torch.bfloat16, 30),
            (2, 500, 4, 64, 64, 'separate', True, True, torch.bfloat16, 5),
        ]
    ],
)
def test_chunk_fwd(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    gates: str,
    use_alpha: bool,
    use_initial_state: bool,
    dtype: torch.dtype,
    num_iter: int,
    monkeypatch,
):
    """`chunk_gka`'s outputs and final states must match `naive_recurrent_gka_chebyshev` at the same `num_iter`."""
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        from fla.ops.gka.backends.triton_ascend import chunk_solve_fwd

        solve_fwd = Mock(wraps=chunk_solve_fwd._run_chunk_solve)
        monkeypatch.setattr(chunk_solve_fwd, '_run_chunk_solve', solve_fwd)

    torch.manual_seed(42)
    q, k, v, g, gk, alpha, initial_state = make_inputs(B, T, H, K, V, gates, use_alpha, use_initial_state, dtype)

    with torch.no_grad():
        tri, (tri_hkk, tri_hkv) = chunk_gka(
            q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True,
            num_iter=num_iter,
        )
        if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
            if K <= 64:
                solve_fwd.assert_not_called()
            else:
                solve_fwd.assert_called_once()
        ref, (ref_hkk, ref_hkv) = naive_recurrent_gka_chebyshev(
            q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True,
            num_iter=num_iter,
        )

    # compare in float32: the RMS in `assert_close` overflows when taken in float16
    assert_close('o', ref.float(), tri.float(), tol(0.01, dtype))
    assert_close('h_kk_final', ref_hkk, tri_hkk, tol(0.005, dtype))
    assert_close('h_kv_final', ref_hkv, tri_hkv, tol(0.005, dtype))


@pytest.mark.parametrize(
    ('H', 'K', 'gates', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-K{}-{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (3, 50, 'tied', [0, 15], torch.float),
            (4, 64, 'tied', [0, 14, 121, 421, 500], torch.float),
            (4, 100, 'g_only', [0, 256, 500, 1000], torch.float),
            (4, 128, 'none', [0, 15, 100, 300, 1200, 2000], torch.float16),
            (4, 64, 'separate', [0, 14, 121, 421, 500], torch.float),
            (4, 128, 'tied', [0, 15, 100, 300, 1200, 2000], torch.bfloat16),
        ]
    ],
)
def test_chunk_varlen_fwd(
    H: int,
    K: int,
    gates: str,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    monkeypatch,
):
    """Packed sequences must match `naive_recurrent_gka_chebyshev` run on each sequence separately."""
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        from fla.ops.gka.backends.triton_ascend import chunk_solve_fwd

        solve_fwd = Mock(wraps=chunk_solve_fwd._run_chunk_solve)
        monkeypatch.setattr(chunk_solve_fwd, '_run_chunk_solve', solve_fwd)

    torch.manual_seed(42)
    T, N = cu_seqlens[-1], len(cu_seqlens) - 1
    q, k, v, g, gk, alpha, initial_state = make_inputs(1, T, H, K, K, gates, True, True, dtype, N=N)
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.long, device=device)

    with torch.no_grad():
        tri, (tri_hkk, tri_hkv) = chunk_gka(
            q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True,
            cu_seqlens=cu_seqlens,
        )
        if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
            if K <= 64:
                solve_fwd.assert_not_called()
            else:
                solve_fwd.assert_called_once()
        refs, ref_hkks, ref_hkvs = [], [], []
        for i in range(N):
            bos, eos = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
            ref, (ref_hkk, ref_hkv) = naive_recurrent_gka_chebyshev(
                *(x[:, bos:eos] for x in (q, k, v)),
                *(x[:, bos:eos] if x is not None else None for x in (g, gk, alpha)),
                initial_state=tuple(s[i:i + 1] for s in initial_state),
                output_final_state=True,
            )
            refs.append(ref)
            ref_hkks.append(ref_hkk)
            ref_hkvs.append(ref_hkv)

    assert_close('o', torch.cat(refs, 1).float(), tri.float(), tol(0.01, dtype))
    assert_close('h_kk_final', torch.cat(ref_hkks, 0), tri_hkk, tol(0.005, dtype))
    assert_close('h_kv_final', torch.cat(ref_hkvs, 0), tri_hkv, tol(0.005, dtype))


def _leaves(q, k, v, g, gk, alpha, initial_state):
    """Fresh leaf tensors; a tied `gk` stays the same tensor as `g` so both gradients accumulate into one leaf."""
    q, k, v = (x.detach().clone().requires_grad_() for x in (q, k, v))
    tied = gk is not None and gk is g
    g = g.detach().clone().requires_grad_() if g is not None else None
    gk = g if tied else (gk.detach().clone().requires_grad_() if gk is not None else None)
    alpha = alpha.detach().clone().requires_grad_() if alpha is not None else None
    if initial_state is not None:
        initial_state = tuple(s.detach().clone().requires_grad_() for s in initial_state)
    return q, k, v, g, gk, alpha, initial_state


def _grads(fn, q, k, v, g, gk, alpha, initial_state, do, dht, **kwargs):
    q, k, v, g, gk, alpha, initial_state = _leaves(q, k, v, g, gk, alpha, initial_state)
    o, (h_kk, h_kv) = fn(
        q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True, **kwargs,
    )
    ((o.float() * do).sum() + (h_kk * dht[0]).sum() + (h_kv * dht[1]).sum()).backward()
    grads = {'dq': q.grad, 'dk': k.grad, 'dv': v.grad}
    if g is not None:
        grads['dg'] = g.grad
    if gk is not None and gk is not g:
        grads['dgk'] = gk.grad
    if alpha is not None:
        grads['dalpha'] = alpha.grad
    if initial_state is not None:
        grads['dh0_kk'], grads['dh0_kv'] = (s.grad for s in initial_state)
    return o, (h_kk, h_kv), grads


def _random_dht(N, H, K, V):
    return torch.randn(N, H, K, K, device=device) * 0.1, torch.randn(N, H, K, V, device=device) * 0.1


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'gates', 'use_alpha', 'use_initial_state', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-{}-alpha{}-h0{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 64, 'tied', True, False, torch.float),
            (2, 500, 4, 60, 60, 'tied', True, True, torch.float),
            (2, 256, 4, 128, 128, 'tied', False, True, torch.float),
            (2, 256, 4, 64, 100, 'g_only', True, True, torch.float),
            (2, 256, 4, 100, 64, 'none', True, True, torch.float),
            (2, 256, 4, 128, 128, 'tied', True, True, torch.float16),
            (2, 256, 4, 64, 64, 'separate', True, True, torch.float),
            (2, 256, 4, 128, 128, 'tied', True, True, torch.bfloat16),
            (2, 256, 4, 64, 64, 'separate', True, True, torch.bfloat16),
        ]
    ],
)
def test_chunk_bwd(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    gates: str,
    use_alpha: bool,
    use_initial_state: bool,
    dtype: torch.dtype,
):
    """All gradients must match the exact-solve `naive_recurrent_gka`, for a loss on the outputs and both final states."""
    torch.manual_seed(42)
    inputs = make_inputs(B, T, H, K, V, gates, use_alpha, use_initial_state, dtype)
    do = torch.randn(B, T, H, V, device=device)
    dht = _random_dht(B, H, K, V)

    _, (tri_hkk, tri_hkv), tri = _grads(chunk_gka, *inputs, do, dht)
    _, (ref_hkk, ref_hkv), ref = _grads(naive_recurrent_gka, *inputs, do, dht)

    assert_close('h_kk_final', ref_hkk, tri_hkk, tol(0.005, dtype))
    assert_close('h_kv_final', ref_hkv, tri_hkv, tol(0.005, dtype))
    assert ref.keys() == tri.keys()
    for name in ref:
        assert_close(name, ref[name].float(), tri[name].float(), tol(0.02 if name in ('dg', 'dgk', 'dh0_kk') else 0.01, dtype))


@pytest.mark.parametrize(
    ('H', 'K', 'gates', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-K{}-{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (3, 50, 'tied', [0, 15], torch.float),
            (4, 64, 'tied', [0, 14, 121, 300, 400], torch.float),
            (4, 100, 'g_only', [0, 200, 256, 500], torch.float),
            (4, 128, 'tied', [0, 15, 100, 300], torch.float16),
            (4, 64, 'separate', [0, 14, 121, 300, 400], torch.float),
            (4, 128, 'tied', [0, 15, 100, 300], torch.bfloat16),
        ]
    ],
)
@pytest.mark.smoke
def test_chunk_varlen_bwd(
    H: int,
    K: int,
    gates: str,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    monkeypatch,
):
    """All gradients for packed sequences must match `naive_recurrent_gka` run on each sequence separately."""
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        from fla.ops.gka.backends.triton_ascend import chunk_solve_bwd

        solve_bwd = Mock(wraps=chunk_solve_bwd.chunk_gka_solve_bwd_npu)
        monkeypatch.setattr(chunk_solve_bwd, 'chunk_gka_solve_bwd_npu', solve_bwd)

    torch.manual_seed(42)
    T, N = cu_seqlens[-1], len(cu_seqlens) - 1
    inputs = make_inputs(1, T, H, K, K, gates, True, True, dtype, N=N)
    do = torch.randn(1, T, H, K, device=device)
    dht = _random_dht(N, H, K, K)
    cu = torch.tensor(cu_seqlens, dtype=torch.long, device=device)

    _, _, tri = _grads(chunk_gka, *inputs, do, dht, cu_seqlens=cu)
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        solve_bwd.assert_called_once()

    # the reference runs each sequence separately on slices of the same leaves
    q, k, v, g, gk, alpha, initial_state = _leaves(*inputs)
    loss = 0
    for i in range(N):
        bos, eos = cu_seqlens[i], cu_seqlens[i + 1]
        o, (h_kk, h_kv) = naive_recurrent_gka(
            *(x[:, bos:eos] for x in (q, k, v)),
            *(x[:, bos:eos] if x is not None else None for x in (g, gk, alpha)),
            initial_state=tuple(s[i:i + 1] for s in initial_state),
            output_final_state=True,
        )
        loss = loss + (o.float() * do[:, bos:eos]).sum() + (h_kk * dht[0][i]).sum() + (h_kv * dht[1][i]).sum()
    loss.backward()
    ref = {'dq': q.grad, 'dk': k.grad, 'dv': v.grad, 'dg': g.grad, 'dalpha': alpha.grad}
    if gk is not None and gk is not g:
        ref['dgk'] = gk.grad
    ref['dh0_kk'], ref['dh0_kv'] = (s.grad for s in initial_state)

    assert ref.keys() == tri.keys()
    for name in ref:
        assert_close(name, ref[name].float(), tri[name].float(), tol(0.02 if name in ('dg', 'dgk', 'dh0_kk') else 0.01, dtype))


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'gates', 'split'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-{}-split{}".format(*test))
        for test in [
            (2, 300, 4, 64, 'tied', 100),
            (2, 300, 4, 64, 'tied', 128),
            (2, 300, 4, 100, 'g_only', 37),
            (2, 300, 4, 64, 'none', 200),
            (2, 300, 4, 64, 'separate', 100),
        ]
    ],
)
def test_chunk_state_chaining(
    B: int,
    T: int,
    H: int,
    K: int,
    gates: str,
    split: int,
):
    """Two calls chained through the final states must match one call, which covers dh0, dht, and the tail chunk."""
    torch.manual_seed(42)
    inputs = make_inputs(B, T, H, K, K, gates, True, True, torch.float)
    do = torch.randn(B, T, H, K, device=device)
    dht = _random_dht(B, H, K, K)

    full, (full_hkk, full_hkv), ref = _grads(chunk_gka, *inputs, do, dht)

    q, k, v, g, gk, alpha, initial_state = _leaves(*inputs)

    def part(sl):
        sliced = (x[:, sl] if x is not None else None for x in (q, k, v, g, gk, alpha))
        return dict(zip(('q', 'k', 'v', 'g', 'gk', 'alpha'), sliced))
    first, state = chunk_gka(**part(slice(0, split)), initial_state=initial_state, output_final_state=True)
    second, (h_kk, h_kv) = chunk_gka(**part(slice(split, None)), initial_state=state, output_final_state=True)
    o = torch.cat([first, second], dim=1)
    ((o * do).sum() + (h_kk * dht[0]).sum() + (h_kv * dht[1]).sum()).backward()
    tri = {'dq': q.grad, 'dk': k.grad, 'dv': v.grad, 'dalpha': alpha.grad}
    if g is not None:
        tri['dg'] = g.grad
    tri['dh0_kk'], tri['dh0_kv'] = (s.grad for s in initial_state)

    assert_close('o', full, o, 0.005)
    assert_close('h_kk_final', full_hkk, h_kk, 0.005)
    assert_close('h_kv_final', full_hkv, h_kv, 0.005)
    for name in tri:
        assert_close(name, ref[name], tri[name], 0.01)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'gates'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-{}".format(*test))
        for test in [
            (2, 300, 4, 64, 'tied'),
            (2, 300, 4, 60, 'none'),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason='Ascend dispatch uses the same implementation for split and fused')
def test_chunk_bwd_split_matches_fused(
    B: int,
    T: int,
    H: int,
    K: int,
    gates: str,
):
    """The two-launch per-chunk backward (used for float32 with K > 64) must reproduce the single launch."""
    from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
    from fla.ops.gka.chunk_solve_bwd import chunk_gka_solve_bwd
    from fla.ops.gka.chunk_solve_fwd import chunk_gka_solve_fwd
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2

    torch.manual_seed(42)
    q, k, _, _, gk, _, initial_state = make_inputs(B, T, H, K, K, gates, False, True, torch.float)
    gk = chunk_local_cumsum(gk, chunk_size=64, scale=RCP_LN2) if gk is not None else None
    h, _ = chunk_fwd_h(k=k, v=k, g=gk, h0=initial_state[0], chunk_size=64)
    x, fro = chunk_gka_solve_fwd(q, k, h, gk=gk)
    dq, _ = chunk_gka_solve_fwd(torch.randn_like(x), k, h, gk=gk, fro=fro)
    dh, _ = chunk_bwd_dh(q=dq, k=k, v=k, do=x, h0=None, dht=torch.randn_like(initial_state[0]), scale=1., g=gk)

    fused = chunk_gka_solve_bwd(k, x, dq, h, dh, fro, gk=gk, output_dh0=True, split=False)
    split = chunk_gka_solve_bwd(k, x, dq, h, dh, fro, gk=gk, output_dh0=True, split=True)
    for name, ref, tri in zip(('dk', 'dg', 'dh0_lamb'), fused, split):
        if ref is None:
            assert tri is None
        else:
            assert_close(name, ref, tri, 1e-5)


@pytest.mark.skipif(not IS_NPU, reason='Ascend dispatch requires NPU')
@pytest.mark.parametrize(
    ('K', 'gates'),
    [
        pytest.param(60, 'tied', id='K60-tied'),
        pytest.param(64, 'tied', id='K64-tied'),
        pytest.param(65, 'tied', id='K65-tied'),
        pytest.param(128, 'tied', id='K128-tied'),
        pytest.param(128, 'none', id='K128-none'),
    ],
)
def test_ascend_chunk_bwd_against_naive(K, gates, monkeypatch):
    """Check chunk GKA states and gradients on NPU against the naive reference."""
    from fla.ops.gka.backends.triton_ascend import chunk_solve_bwd

    solve_bwd = Mock(wraps=chunk_solve_bwd.chunk_gka_solve_bwd_npu)
    monkeypatch.setattr(chunk_solve_bwd, 'chunk_gka_solve_bwd_npu', solve_bwd)

    torch.manual_seed(42)
    B, T, H = 1, 65, 1
    inputs = make_inputs(B, T, H, K, K, gates, True, True, torch.float)
    do = torch.randn(B, T, H, K, device=device)
    dht = _random_dht(B, H, K, K)
    _, (tri_hkk, tri_hkv), tri = _grads(chunk_gka, *inputs, do, dht)
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        solve_bwd.assert_called_once()
    _, (ref_hkk, ref_hkv), ref = _grads(naive_recurrent_gka, *inputs, do, dht)

    assert_close('h_kk_final', ref_hkk, tri_hkk, 0.005)
    assert_close('h_kv_final', ref_hkv, tri_hkv, 0.005)
    assert ref.keys() == tri.keys()
    for name in ref:
        assert_close(name, ref[name].float(), tri[name].float(), 0.02 if name in ('dg', 'dgk', 'dh0_kk') else 0.01)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'gates', 'use_alpha', 'use_initial_state', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-{}-alpha{}-h0{}-{}".format(*test))
        for test in [
            (1, 1, 1, 64, 64, 'tied', True, True, torch.float),
            (2, 7, 4, 60, 60, 'tied', True, True, torch.float),
            (2, 100, 4, 128, 128, 'tied', False, True, torch.float),
            (2, 50, 4, 100, 64, 'none', True, False, torch.float),
            (2, 64, 4, 64, 100, 'g_only', True, True, torch.float16),
            (2, 64, 4, 64, 64, 'separate', True, True, torch.float),
            (2, 100, 4, 128, 128, 'tied', True, True, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    gates: str,
    use_alpha: bool,
    use_initial_state: bool,
    dtype: torch.dtype,
    monkeypatch,
):
    """`fused_recurrent_gka`'s outputs and final states must match `naive_recurrent_gka_chebyshev` at the same `num_iter`."""
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        from fla.ops.gka.backends.triton_ascend import fused_recurrent

        fused_solve = Mock(wraps=fused_recurrent._run_fused_solve)
        monkeypatch.setattr(fused_recurrent, '_run_fused_solve', fused_solve)

    torch.manual_seed(42)
    q, k, v, g, gk, alpha, initial_state = make_inputs(B, T, H, K, V, gates, use_alpha, use_initial_state, dtype)

    tri, (tri_hkk, tri_hkv) = fused_recurrent_gka(
        q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True,
    )
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        fused_solve.assert_called_once()
    ref, (ref_hkk, ref_hkv) = naive_recurrent_gka_chebyshev(
        q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True,
    )

    # fp16 needs 3e-3 for `o` at K = 128 (measured 2.3e-3), and bf16 rounds 8x more coarsely
    assert_close('o', ref.float(), tri.float(), 0.024 if dtype == torch.bfloat16 else 0.002)
    assert_close('h_kk_final', ref_hkk, tri_hkk, tol(0.001, dtype))
    assert_close('h_kv_final', ref_hkv, tri_hkv, tol(0.001, dtype))


@pytest.mark.parametrize(
    ('H', 'K', 'gates', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-K{}-{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 64, 'tied', [0, 1, 8, 40, 100], torch.float),
            (4, 100, 'g_only', [0, 30, 31, 90], torch.float16),
            (4, 64, 'separate', [0, 1, 8, 40, 100], torch.float),
            (4, 100, 'g_only', [0, 30, 31, 90], torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_varlen(
    H: int,
    K: int,
    gates: str,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    monkeypatch,
):
    """Packed sequences must match `naive_recurrent_gka_chebyshev` run on each sequence separately."""
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        from fla.ops.gka.backends.triton_ascend import fused_recurrent

        fused_solve = Mock(wraps=fused_recurrent._run_fused_solve)
        monkeypatch.setattr(fused_recurrent, '_run_fused_solve', fused_solve)

    torch.manual_seed(42)
    T, N = cu_seqlens[-1], len(cu_seqlens) - 1
    q, k, v, g, gk, alpha, initial_state = make_inputs(1, T, H, K, K, gates, True, True, dtype, N=N)

    tri, (tri_hkk, tri_hkv) = fused_recurrent_gka(
        q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, initial_state=initial_state, output_final_state=True,
        cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.long, device=device),
    )
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        fused_solve.assert_called_once()
    refs, ref_hkks, ref_hkvs = [], [], []
    for i in range(N):
        bos, eos = cu_seqlens[i], cu_seqlens[i + 1]
        ref, (ref_hkk, ref_hkv) = naive_recurrent_gka_chebyshev(
            *(x[:, bos:eos] for x in (q, k, v)),
            *(x[:, bos:eos] if x is not None else None for x in (g, gk, alpha)),
            initial_state=tuple(s[i:i + 1] for s in initial_state),
            output_final_state=True,
        )
        refs.append(ref)
        ref_hkks.append(ref_hkk)
        ref_hkvs.append(ref_hkv)

    # fp16 needs 3e-3 for `o` at K = 128 (measured 2.3e-3), and bf16 rounds 8x more coarsely
    assert_close('o', torch.cat(refs, 1).float(), tri.float(), 0.024 if dtype == torch.bfloat16 else 0.002)
    assert_close('h_kk_final', torch.cat(ref_hkks, 0), tri_hkk, tol(0.001, dtype))
    assert_close('h_kv_final', torch.cat(ref_hkvs, 0), tri_hkv, tol(0.001, dtype))


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'gates', 'prefill'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-{}-prefill{}".format(*test))
        for test in [
            (2, 140, 4, 64, 'tied', 100),
            (2, 80, 4, 128, 'g_only', 64),
            (1, 40, 2, 60, 'none', 1),
        ]
    ],
)
def test_fused_recurrent_decode_after_chunk_prefill(
    B: int,
    T: int,
    H: int,
    K: int,
    gates: str,
    prefill: int,
    monkeypatch,
):
    """Prefill with `chunk_gka`, then decode one token at a time: must match `chunk_gka` on the whole sequence."""
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        from fla.ops.gka.backends.triton_ascend import fused_recurrent

        fused_solve = Mock(wraps=fused_recurrent._run_fused_solve)
        monkeypatch.setattr(fused_recurrent, '_run_fused_solve', fused_solve)

    torch.manual_seed(42)
    q, k, v, g, gk, alpha, initial_state = make_inputs(B, T, H, K, K, gates, True, True, torch.float)

    def step(sl):
        sliced = (x[:, sl] if x is not None else None for x in (q, k, v, g, gk, alpha))
        return dict(zip(('q', 'k', 'v', 'g', 'gk', 'alpha'), sliced))

    ref, (ref_hkk, ref_hkv) = chunk_gka(**step(slice(None)), initial_state=initial_state, output_final_state=True)
    o, state = chunk_gka(**step(slice(0, prefill)), initial_state=initial_state, output_final_state=True)
    outputs = [o]
    for t in range(prefill, T):
        o, state = fused_recurrent_gka(**step(slice(t, t + 1)), initial_state=state, output_final_state=True)
        outputs.append(o)
    if IS_NPU and os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        assert fused_solve.call_count == T - prefill

    assert_close('o', ref, torch.cat(outputs, 1), 0.01)
    assert_close('h_kk_final', ref_hkk, state[0], 0.005)
    assert_close('h_kv_final', ref_hkv, state[1], 0.005)


def test_fused_recurrent_has_no_backward():
    q, k, v, g, gk, alpha, _ = make_inputs(1, 8, 2, 32, 32, 'tied', True, False, torch.float)
    q.requires_grad_()
    o, _ = fused_recurrent_gka(q, k, v, g=g, gk=gk, alpha=alpha)
    with pytest.raises(NotImplementedError, match='inference-only'):
        o.sum().backward()


def test_unsupported_inputs():
    q, k, v, g, gk, alpha, initial_state = make_inputs(2, 64, 2, 32, 32, 'tied', True, True, torch.float)
    with pytest.raises(ValueError, match='head dim K of at most 128'):
        big = torch.randn(1, 16, 1, 256, device=device)
        chunk_gka(big, big, big)
    with pytest.raises(ValueError, match='batch size is expected to be 1'):
        chunk_gka(q, k, v, g=g, gk=gk, cu_seqlens=torch.tensor([0, 64], dtype=torch.long, device=device))
    with pytest.raises(ValueError, match='initial_state'):
        chunk_gka(q, k, v, g=g, gk=gk, initial_state=tuple(s[:1] for s in initial_state))
    with pytest.raises(ValueError, match='`gk` must have shape'):
        chunk_gka(q, k, v, g=g, gk=gk[..., :1])
    for fn in (chunk_gka, fused_recurrent_gka):
        with pytest.raises(ValueError, match='`num_iter` must be at least 1'):
            fn(q, k, v, g=g, gk=gk, num_iter=0)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(('K', 'V'), [(32, 64), (64, 16)])
def test_chunk_small_head_dim_backward_raises(K: int, V: int, dtype: torch.dtype):
    q, k, v, g, gk, alpha, _ = make_inputs(1, 64, 2, K, V, 'tied', True, False, dtype)
    with torch.no_grad():
        chunk_gka(q, k, v, g=g, gk=gk, alpha=alpha)
    q, k, v = (x.requires_grad_() for x in (q, k, v))
    o, (_, h_kv) = chunk_gka(q, k, v, g=g, gk=gk, alpha=alpha, output_final_state=True)
    # refused before chunk_simple_gla's backward kernels launch, through the output and through the final state
    with pytest.raises(RuntimeError, match='not supported for K='):
        o.float().sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError, match='not supported for K='):
        h_kv.sum().backward()


@pytest.mark.parametrize(
    ('dtype', 'shift'),
    [
        pytest.param(torch.bfloat16, 1.0, id='bf16-accumulation'),
        pytest.param(torch.float16, 4.5, id='fp16-overflow'),
    ],
)
def test_chunk_solve_fwd_fp32_fro_reduction(dtype: torch.dtype, shift: float):
    """`tl.sum(b_h * b_h)` in `chunk_gka_solve_fwd` must reduce in fp32 to avoid fp16 overflow and bf16 drift."""
    from fla.ops.gka.chunk_solve_fwd import chunk_gka_solve_fwd

    torch.manual_seed(42)
    B, T, H, K = 1, 64, 2, 128
    q = torch.randn(B, T, H, K, dtype=dtype, device=device) * 0.2
    k = torch.zeros(B, T, H, K, dtype=dtype, device=device)
    h = (torch.randn(B, 1, H, K, K, dtype=torch.float32, device=device) * 0.5 + shift).to(dtype)
    gk = torch.zeros(B, T, H, dtype=torch.float32, device=device)

    x, fro = chunk_gka_solve_fwd(q, k, h, gk=gk)
    fro_ref = torch.sqrt((h.double() * h.double()).sum(dim=(-2, -1))).expand(B, T, H).float()

    assert torch.isfinite(fro).all(), 'fro contains non-finite values'
    assert torch.isfinite(x).all(), 'x contains non-finite values'
    assert_close('fro', fro_ref, fro, 1e-4)


@pytest.mark.parametrize('K', [64, 128])
def test_chunk_fwd_fp16_large_state_matches_recurrent(K: int):
    """Unnormalized fp16 keys accumulate large `H` states where fp16 `||H||_F^2` would overflow."""
    torch.manual_seed(42)
    B, T, H = 1, 256, 2
    q = torch.randn(B, T, H, K, dtype=torch.float16, device=device)
    k = torch.randn(B, T, H, K, dtype=torch.float16, device=device)
    v = torch.randn(B, T, H, K, dtype=torch.float16, device=device)
    g = torch.full((B, T, H), -0.01, dtype=torch.float32, device=device)

    with torch.no_grad():
        tri, _ = chunk_gka(q=q, k=k, v=v, g=g)
        ref, _ = fused_recurrent_gka(q=q, k=k, v=v, g=g)

    assert torch.isfinite(tri).all(), 'chunk_gka output contains non-finite values'
    assert_close('o', ref.float(), tri.float(), 0.02)


@pytest.mark.parametrize(
    ('dtype', 'shift'),
    [
        pytest.param(torch.bfloat16, 0.5, id='bf16-accumulation'),
        pytest.param(torch.float16, 5.0, id='fp16-overflow'),
    ],
)
def test_chunk_solve_bwd_fp32_dh_h_reduction(dtype: torch.dtype, shift: float):
    """`tl.sum(b_dh * b_h)` in `chunk_gka_solve_bwd` must reduce in fp32."""
    from fla.ops.gka.chunk_solve_bwd import chunk_gka_solve_bwd

    torch.manual_seed(42)
    B, T, H, K = 1, 64, 2, 64
    k = torch.zeros(B, T, H, K, dtype=dtype, device=device)
    x = torch.zeros(B, T, H, K, dtype=dtype, device=device)
    dq = torch.zeros(B, T, H, K, dtype=dtype, device=device)
    fro = torch.ones(B, T, H, dtype=torch.float32, device=device)
    gk = torch.zeros(B, T, H, dtype=torch.float32, device=device)
    h = (torch.randn(B, 1, H, K, K, dtype=torch.float32, device=device) * 0.1 + shift).to(dtype)
    dh = (torch.randn(B, 1, H, K, K, dtype=torch.float32, device=device) * 0.1 + shift).to(dtype)

    _, dg, _ = chunk_gka_solve_bwd(k, x, dq, h, dh, fro, gk=gk)
    dg_last_ref = -(h.double() * dh.double()).sum(dim=(-2, -1))[:, 0, :].float()

    assert torch.isfinite(dg).all(), 'dg contains non-finite values'
    assert_close('dg_last', dg_last_ref, dg[:, -1, :], 1e-4)


@pytest.mark.parametrize(
    ('dtype', 'scale'),
    [
        pytest.param(torch.bfloat16, 1.0, id='bf16-accumulation'),
        pytest.param(torch.float16, 30.0, id='fp16-overflow'),
    ],
)
def test_chunk_solve_bwd_fp32_dq_x_reduction(dtype: torch.dtype, scale: float):
    """`tl.sum(b_dq * b_x, axis=1)` in `chunk_gka_solve_bwd` must reduce in fp32."""
    from fla.ops.gka.chunk_solve_bwd import chunk_gka_solve_bwd

    torch.manual_seed(42)
    B, T, H, K = 1, 64, 2, 128
    ridge_ratio = 0.02
    k = torch.zeros(B, T, H, K, dtype=dtype, device=device)
    x = (torch.randn(B, T, H, K, dtype=torch.float32, device=device) * 0.1 + scale).to(dtype)
    dq = (torch.randn(B, T, H, K, dtype=torch.float32, device=device) * 0.1 + scale).to(dtype)
    h = torch.zeros(B, 1, H, K, K, dtype=dtype, device=device)
    dh = torch.zeros(B, 1, H, K, K, dtype=dtype, device=device)
    fro = torch.ones(B, T, H, dtype=torch.float32, device=device)
    gk = torch.zeros(B, T, H, dtype=torch.float32, device=device)

    _, dg, _ = chunk_gka_solve_bwd(k, x, dq, h, dh, fro, gk=gk, ridge_ratio=ridge_ratio)
    dg_ref = -(ridge_ratio * (dq.double() * x.double()).sum(dim=-1)).float()

    assert torch.isfinite(dg).all(), 'dg contains non-finite values'
    assert_close('dg', dg_ref, dg, 1e-4)


@pytest.mark.parametrize(
    ('T', 'gates', 'cu_seqlens', 'use_initial_state'),
    [
        pytest.param(64, 'none', None, False, id='dense-none'),
        pytest.param(65, 'tied', None, True, id='dense-tied-h0'),
        pytest.param(64, 'tied', [0, 17, 64], False, id='varlen-tied'),
    ],
)
def test_chunk_fp16_small_keys(T: int, gates: str, cu_seqlens: list[int] | None, use_initial_state: bool):
    """Squared Gram entries below fp16's min subnormal (2^-24) must keep `fro` nonzero in fp32."""
    from fla.ops.gka.chunk_solve_fwd import chunk_gka_solve_fwd

    torch.manual_seed(42)
    B, H, K, V = 1, 2, 64, 64
    dtype = torch.float16
    q = torch.zeros(B, T, H, K, dtype=dtype, device=device)
    k = torch.zeros(B, T, H, K, dtype=dtype, device=device)
    v = torch.zeros(B, T, H, V, dtype=dtype, device=device)
    q[..., 0] = 1.
    k[..., 0] = v[..., 0] = 2. ** -7
    g = torch.full((B, T, H), -0.01, dtype=torch.float32, device=device) if gates == 'tied' else None
    gk = g if gates == 'tied' else None
    initial_state = None
    if use_initial_state:
        h_kk0 = torch.zeros(B, H, K, K, dtype=torch.float32, device=device)
        h_kv0 = torch.zeros(B, H, K, V, dtype=torch.float32, device=device)
        h_kk0[..., 0, 0] = 2. ** -14
        h_kv0[..., 0, 0] = 2. ** -14
        initial_state = (h_kk0, h_kv0)
    bounds = cu_seqlens or [0, T]
    cu = torch.tensor(bounds, dtype=torch.long, device=device) if cu_seqlens is not None else None
    inputs = (q, k, v, g, gk, None, initial_state)
    do = torch.randn(B, T, H, V, device=device)
    dht = _random_dht(len(bounds) - 1, H, K, V)

    if gates == 'none':
        h = torch.zeros(B, 1, H, K, K, dtype=dtype, device=device)
        x, fro = chunk_gka_solve_fwd(q=q, k=k, h=h)
        fro_ref = (torch.arange(1, T + 1, device=device, dtype=torch.float32) * 2. ** -14)[None, :, None].expand(B, T, H)
        assert torch.isfinite(fro).all(), 'fro contains non-finite values'
        assert torch.isfinite(x).all(), 'x contains non-finite values'
        assert_close('fro', fro_ref, fro, 1e-4)

    tri_o, (tri_hkk, tri_hkv), tri = _grads(chunk_gka, *inputs, do, dht, cu_seqlens=cu)

    refs_o, refs_hkk, refs_hkv = [], [], []
    q_ref, k_ref, v_ref, g_ref, gk_ref, _, h0_ref = _leaves(*inputs)
    loss = 0
    for i in range(len(bounds) - 1):
        bos, eos = bounds[i], bounds[i + 1]
        h0_seq = tuple(s[i:i + 1] for s in initial_state) if initial_state is not None else None
        h0_ref_seq = tuple(s[i:i + 1] for s in h0_ref) if h0_ref is not None else None
        with torch.no_grad():
            ref_o, (ref_hkk, ref_hkv) = naive_recurrent_gka_chebyshev(
                q=q[:, bos:eos],
                k=k[:, bos:eos],
                v=v[:, bos:eos],
                g=g[:, bos:eos] if g is not None else None,
                gk=gk[:, bos:eos] if gk is not None else None,
                initial_state=h0_seq,
                output_final_state=True,
            )
        refs_o.append(ref_o)
        refs_hkk.append(ref_hkk)
        refs_hkv.append(ref_hkv)

        o, (h_kk, h_kv) = naive_recurrent_gka(
            q=q_ref[:, bos:eos],
            k=k_ref[:, bos:eos],
            v=v_ref[:, bos:eos],
            g=g_ref[:, bos:eos] if g_ref is not None else None,
            gk=gk_ref[:, bos:eos] if gk_ref is not None else None,
            initial_state=h0_ref_seq,
            output_final_state=True,
        )
        loss = loss + (o.float() * do[:, bos:eos]).sum() + (h_kk * dht[0][i]).sum() + (h_kv * dht[1][i]).sum()
    loss.backward()
    ref = {'dq': q_ref.grad, 'dk': k_ref.grad, 'dv': v_ref.grad}
    if g_ref is not None:
        ref['dg'] = g_ref.grad
    if h0_ref is not None:
        ref['dh0_kk'], ref['dh0_kv'] = (s.grad for s in h0_ref)

    assert torch.isfinite(tri_o).all(), 'chunk_gka output contains non-finite values'
    assert_close('o', torch.cat(refs_o, 1).float(), tri_o.float(), tol(0.01, dtype))
    assert_close('h_kk_final', torch.cat(refs_hkk, 0), tri_hkk, tol(0.005, dtype))
    assert_close('h_kv_final', torch.cat(refs_hkv, 0), tri_hkv, tol(0.005, dtype))
    assert ref.keys() == tri.keys()
    for name in ref:
        assert torch.isfinite(tri[name]).all(), f'{name} contains non-finite values'
        assert_close(name, ref[name].float(), tri[name].float(), tol(0.02 if name in ('dg', 'dgk', 'dh0_kk') else 0.01, dtype))


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (16, 1, 4, 64, 64, None, torch.bfloat16),
            (2, 300, 4, 64, 64, None, torch.float),
            (1, 400, 4, 64, 64, [0, 15, 250, 400], torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_inplace_out(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    q, k, v, g, gk, alpha, initial_state = make_inputs(B, T, H, K, V, 'tied', True, True, dtype, N=N)
    h_kk0, h_kv0 = initial_state
    if cu_seqlens is not None:
        cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.long, device=device)

    kwargs = dict(
        q=q, k=k, v=v, g=g, gk=gk, alpha=alpha, scale=K ** -0.5, ridge_ratio=0.02, num_iter=30,
        cu_seqlens=cu_seqlens,
    )
    ref, ref_hkk, ref_hkv = fused_recurrent_gka_fwd(h_kk0=h_kk0, h_kv0=h_kv0, output_final_state=True, **kwargs)
    out = torch.empty_like(ref)
    tri, tri_hkk, tri_hkv = fused_recurrent_gka_fwd(h_kk0=h_kk0, h_kv0=h_kv0, output_final_state=True, out=out, **kwargs)

    assert tri.data_ptr() == out.data_ptr()
    assert torch.equal(ref, tri)
    assert torch.equal(ref_hkk, tri_hkk)
    assert torch.equal(ref_hkv, tri_hkv)
