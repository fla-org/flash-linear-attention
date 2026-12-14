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


@pytest.mark.parametrize('is_varlen', [False, True])
def test_fused_recurrent_reverse_gate_gradient(is_varlen: bool):
    T = 6 if is_varlen else 3
    x = torch.ones(1, T, 1, 1, device=device, dtype=torch.float32)
    w = torch.full_like(x, -torch.log(torch.tensor(2.)).item(), requires_grad=True)
    cu_seqlens = torch.tensor([0, 3, 6], device=device, dtype=torch.int64) if is_varlen else None
    o, _ = fused_recurrent_rwkv6(
        r=x,
        k=x,
        v=x,
        w=w,
        u=x.new_zeros(1, 1),
        scale=1.,
        reverse=True,
        cu_seqlens=cu_seqlens,
    )
    dw, = torch.autograd.grad(o.sum(), w)
    torch.testing.assert_close(o.flatten(), x.new_tensor([1.5, 1., 0.]).repeat(T // 3), rtol=0, atol=0)
    torch.testing.assert_close(dw.flatten(), x.new_tensor([0., .5, 0.]).repeat(T // 3), rtol=0, atol=0)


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


@pytest.mark.parametrize(
    ('T', 'K', 'V', 'chunk_size'),
    [
        pytest.param(32, 32, 32, 32, id='T32-K32-V32-C32'),
        pytest.param(8, 260, 16, 16, id='T8-K260-V16-C16'),
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk_large_bh(T: int, K: int, V: int, chunk_size: int):
    torch.manual_seed(42)
    B, H = 2048, 32
    r = torch.randn((B, T, H, K), dtype=torch.bfloat16, device=device, requires_grad=True)
    k = torch.randn((B, T, H, K), dtype=torch.bfloat16, device=device, requires_grad=True)
    v = torch.randn((B, T, H, V), dtype=torch.bfloat16, device=device, requires_grad=True)
    w = F.logsigmoid(torch.randn((B, T, H, K), dtype=torch.bfloat16, device=device)).detach().requires_grad_(True)
    u = torch.randn((H, K), dtype=torch.bfloat16, device=device, requires_grad=True)
    do = torch.randn((B, T, H, V), dtype=torch.bfloat16, device=device)

    idx = [0, B - 1]
    r_ref = r.detach()[idx].clone().requires_grad_(True)
    k_ref = k.detach()[idx].clone().requires_grad_(True)
    v_ref = v.detach()[idx].clone().requires_grad_(True)
    w_ref = w.detach()[idx].clone().requires_grad_(True)
    u_ref = u.detach().clone().requires_grad_(True)
    ref, _ = chunk_rwkv6(r=r_ref, k=k_ref, v=v_ref, w=w_ref, u=u_ref, chunk_size=chunk_size)
    ref.backward(do[idx])

    tri, _ = chunk_rwkv6(r=r, k=k, v=v, w=w, u=u, chunk_size=chunk_size)
    tri.backward(do)

    assert_close('o', ref, tri[idx], 0.005)
    assert_close('dr', r_ref.grad, r.grad[idx], 0.005)
    assert_close('dk', k_ref.grad, k.grad[idx], 0.005)
    assert_close('dv', v_ref.grad, v.grad[idx], 0.005)
    assert_close('dw', w_ref.grad, w.grad[idx], 0.005)
