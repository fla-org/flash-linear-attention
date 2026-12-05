# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import inspect
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fla import backends
from fla.ops.rwkv6 import chunk_rwkv6
from fla.ops.rwkv6.chunk import chunk_rwkv6_fwd_intra
from fla.ops.rwkv6.fused_recurrent import fused_recurrent_rwkv6
from fla.utils import assert_close, device, device_platform


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize(
    ('T', 'lengths'),
    [(3, None), (17, None), (65, None), (86, [1, 3, 17, 65])],
)
def test_fused_recurrent_gradients(T: int, lengths: list[int] | None, reverse: bool):
    torch.manual_seed(42)
    scalar = T == 3 and lengths is None
    H, K, V = (1, 1, 1) if scalar else (2, 3, 5)
    N = 1 if lengths is None else len(lengths)
    q, k = [torch.randn(1, T, H, K, device=device) for _ in range(2)]
    v = torch.randn(1, T, H, V, device=device)
    w = F.logsigmoid(torch.randn_like(q))
    u = torch.randn(H, K, device=device)
    h0 = torch.randn(N, H, K, V, device=device)
    do = torch.randn_like(v)
    if scalar:
        q.fill_(1)
        k.fill_(1)
        v.fill_(1)
        w.fill_(-torch.log(torch.tensor(2.)).item())
        u.zero_()
        h0.zero_()
        do.fill_(1)
    inputs = tuple(x.requires_grad_() for x in (q, k, v, w, u, h0))
    rq, rk, rv, rw, ru, rh0 = tuple(x.detach().cpu().double().requires_grad_() for x in inputs)
    bounds = [0, *torch.tensor([T] if lengths is None else lengths).cumsum(0).tolist()]
    scale = 1. if scalar else K ** -0.5
    outputs, states = [], []
    for n, (bos, eos) in enumerate(zip(bounds[:-1], bounds[1:])):
        state = rh0[n]
        segment = [None] * (eos - bos)
        for t in (range(eos - 1, bos - 1, -1) if reverse else range(bos, eos)):
            kv = rk[0, t, :, :, None] * rv[0, t, :, None, :]
            segment[t - bos] = ((state + ru[..., None] * kv) * rq[0, t, :, :, None] * scale).sum(-2)
            state = state * rw[0, t].exp()[..., None] + kv
        outputs.extend(segment)
        states.append(state)
    ref = torch.stack(outputs)[None]
    ref_ht = torch.stack(states)
    ref_grads = torch.autograd.grad(ref, (rq, rk, rv, rw, ru, rh0), do.cpu().double())
    cu_seqlens = None if lengths is None else torch.tensor(bounds, device=device, dtype=torch.int64)
    actual, actual_ht = fused_recurrent_rwkv6(
        r=q,
        k=k,
        v=v,
        w=w,
        u=u,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        reverse=reverse,
        cu_seqlens=cu_seqlens,
    )
    actual_grads = torch.autograd.grad(actual, inputs, do)
    for name, expected, got in [('o', ref, actual), ('ht', ref_ht, actual_ht)]:
        assert torch.isfinite(got).all()
        assert_close(name, expected.to(got), got, 1e-3)
    for name, expected, got in zip(('dq', 'dk', 'dv', 'dw', 'du', 'dh0'), ref_grads, actual_grads):
        assert torch.isfinite(got).all()
        assert_close(name, expected.to(got), got, 1e-3)
    if scalar:
        torch.testing.assert_close(actual_grads[3].flatten(), w.new_tensor([0., .5, 0.]), rtol=0, atol=0)


@pytest.mark.skipif(
    device_platform == 'intel',
    reason="Intel Triton Failure",
)
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 15, 2, 60, 1.0, torch.float16),
            (3, 60, 3, 64, 0.1, torch.float16),
            (3, 64, 2, 64, 1, torch.float16),
            (3, 64, 2, 64, 1, torch.bfloat16),
            (4, 500, 3, 256, 1, torch.float16),
            (4, 1000, 4, 64, 10, torch.float16),
            (4, 2048, 4, 64, 1, torch.float16),
            (4, 2048, 4, 256, 1, torch.float16),
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'

    q = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    w = F.logsigmoid(torch.randn((B, T, H, D), dtype=dtype, device=device)) / gate_logit_normalizer

    u = torch.randn(H, D, dtype=dtype, device=device).requires_grad_(True)
    h0 = torch.randn(B, H, D, D, dtype=dtype, device=device).requires_grad_()
    w = w.requires_grad_()
    do = torch.randn_like(v)

    ref, ref_ht = fused_recurrent_rwkv6(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        u.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
    )
    ref, _ = fused_recurrent_rwkv6(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        u.clone(),
        initial_state=h0.clone(),
        output_final_state=False,
    )

    ((ref * do).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dw, w.grad = w.grad.clone(), None
    ref_du, u.grad = u.grad.clone(), None
    ref_dh0, h0.grad = h0.grad.clone(), None

    # triton implementation
    tri, tri_ht = chunk_rwkv6(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        u.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
    )
    ((tri * do).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dw, w.grad = w.grad.clone(), None
    tri_du, u.grad = u.grad.clone(), None
    tri_dh0, h0.grad = h0.grad.clone(), None

    assert_close('o', ref, tri, 0.004)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('dw', ref_dw, tri_dw, 0.005)
    assert_close('du', ref_du, tri_du, 0.005)
    assert_close('dh0', ref_dh0, tri_dh0, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'gate_logit_normalizer', 'dtype', 'chunk_size'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-gate{}-{}-chunk{}".format(*test))
        for chunk_size in [16, 32, 64]
        for test in [
            (1, 64, 2, 32, 1.0, torch.float32, chunk_size),
        ]
    ],
)
def test_chunk_with_chunk_size(
    B: int,
    T: int,
    H: int,
    D: int,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
    chunk_size: int,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    w = F.logsigmoid(torch.randn(B, T, H, D, dtype=dtype, device=device)) / gate_logit_normalizer
    u = torch.randn(H, D, dtype=dtype, device=device)
    h0 = torch.randn(B, H, D, D, dtype=dtype, device=device)
    do = torch.randn_like(v)

    def run_ref():
        q_, k_, v_, w_, u_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, w, u, h0))
        _, ht = fused_recurrent_rwkv6(q_, k_, v_, w_, u_, initial_state=h0_, output_final_state=True)
        o, _ = fused_recurrent_rwkv6(q_, k_, v_, w_, u_, initial_state=h0_, output_final_state=False)
        (o * do).sum().backward()
        return o, ht, q_.grad, k_.grad, v_.grad, w_.grad, u_.grad, h0_.grad

    def run_tri(chunk_size: int):
        q_, k_, v_, w_, u_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, w, u, h0))
        o, ht = chunk_rwkv6(q_, k_, v_, w_, u_, initial_state=h0_, output_final_state=True, chunk_size=chunk_size)
        (o * do).sum().backward()
        return o, ht, q_.grad, k_.grad, v_.grad, w_.grad, u_.grad, h0_.grad

    ref_o, ref_ht, ref_dq, ref_dk, ref_dv, ref_dw, ref_du, ref_dh0 = run_ref()
    tri_o, tri_ht, tri_dq, tri_dk, tri_dv, tri_dw, tri_du, tri_dh0 = run_tri(chunk_size)

    assert_close(f'o@{chunk_size}', ref_o, tri_o, 0.005)
    assert_close(f'ht@{chunk_size}', ref_ht, tri_ht, 0.005)
    assert_close(f'dq@{chunk_size}', ref_dq, tri_dq, 0.005)
    assert_close(f'dk@{chunk_size}', ref_dk, tri_dk, 0.005)
    assert_close(f'dv@{chunk_size}', ref_dv, tri_dv, 0.005)
    assert_close(f'dw@{chunk_size}', ref_dw, tri_dw, 0.005)
    assert_close(f'du@{chunk_size}', ref_du, tri_du, 0.005)
    assert_close(f'dh0@{chunk_size}', ref_dh0, tri_dh0, 0.005)


@pytest.mark.parametrize(
    ('H', 'D', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 64, [0, 15], torch.float16),
            (4, 64, [0, 256, 500, 1000], torch.float16),
            (4, 100, [0, 15, 100, 300, 1200, 2000], torch.float16),
        ]
    ],
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    N = len(cu_seqlens) - 1
    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    w = F.logsigmoid(torch.randn((1, T, H, D), dtype=dtype, device=device)).requires_grad_(True)
    u = torch.randn(H, D, dtype=dtype, device=device).requires_grad_(True)
    h0 = torch.randn((N, H, D, D), dtype=dtype, device=device).requires_grad_()
    do = torch.randn_like(v)

    ref, ref_ht = fused_recurrent_rwkv6(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        u.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    ref, _ = fused_recurrent_rwkv6(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        u.clone(),
        initial_state=h0.clone(),
        output_final_state=False,
        cu_seqlens=cu_seqlens,
    )
    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dw, w.grad = w.grad.clone(), None
    ref_du, u.grad = u.grad.clone(), None
    ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_ht = chunk_rwkv6(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        u.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    tri.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dw, w.grad = w.grad.clone(), None
    tri_du, u.grad = u.grad.clone(), None
    tri_dh0, h0.grad = h0.grad.clone(), None
    assert_close('o', ref, tri, 0.004)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('dw', ref_dw, tri_dw, 0.005)
    assert_close('du', ref_du, tri_du, 0.005)
    assert_close('dh0', ref_dh0, tri_dh0, 0.005)


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_chunk_tilelang_backend():
    if not backends.TileLangBackend.is_available():
        pytest.skip('TileLang is unavailable')
    from fla.ops.rwkv6.backends.tilelang import chunk_rwkv6_fwd_intra_tilelang

    candidate = backends._function_registries[inspect.unwrap(chunk_rwkv6_fwd_intra)]._backends['tilelang']
    assert candidate.implementation is chunk_rwkv6_fwd_intra_tilelang
    assert candidate.default_enable is False


@pytest.mark.parametrize(
    ('D', 'accepted', 'reason'),
    [
        (64, True, None),
        (128, False, 'TileLang RWKV6 intra backend currently supports the D=64 benchmark bucket only, got K=128'),
    ],
)
def test_chunk_tilelang_verifier(D, accepted, reason):
    if not backends.TileLangBackend.is_available():
        pytest.skip('TileLang is unavailable')
    from fla.ops.rwkv6.backends.tilelang import chunk_rwkv6_fwd_intra_verifier

    q = SimpleNamespace(dtype=torch.bfloat16, is_cuda=True, shape=(1, 64, 2, D), ndim=4)
    k = SimpleNamespace(dtype=torch.bfloat16, shape=q.shape)
    gi = SimpleNamespace(dtype=torch.float32, shape=q.shape)
    ge = SimpleNamespace(dtype=torch.float32, shape=q.shape)
    u = SimpleNamespace(dtype=torch.bfloat16, shape=(2, D))
    assert chunk_rwkv6_fwd_intra_verifier(q=q, k=k, gi=gi, ge=ge, u=u, scale=1.0) == (accepted, reason)
