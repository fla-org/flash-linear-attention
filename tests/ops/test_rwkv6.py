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


def naive_recurrent_rwkv6_fp64(r, k, v, w, u, scale, initial_state, reverse, cu_seqlens):
    B, T, H, K, V = *r.shape, v.shape[-1]
    if cu_seqlens is None:
        segments = [(b, 0, T) for b in range(B)]
    else:
        segments = [(0, bos, eos) for bos, eos in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist())]
    o, hts = torch.zeros_like(v), []
    for n, (b, bos, eos) in enumerate(segments):
        h = initial_state[n] if initial_state is not None else v.new_zeros(H, K, V)
        for t in (range(eos - 1, bos - 1, -1) if reverse else range(bos, eos)):
            kv = k[b, t, :, :, None] * v[b, t, :, None, :]
            o[b, t] = ((h + u[..., None] * kv) * r[b, t, :, :, None] * scale).sum(-2)
            h = h * w[b, t].exp()[..., None] + kv
        hts.append(h)
    return o, torch.stack(hts)


@pytest.mark.parametrize(
    ('T', 'K', 'V', 'reverse', 'use_do', 'use_h0', 'varlen', 'dtype'),
    [
        pytest.param(*test, id="T{}-K{}-V{}-reverse{}-do{}-h0{}-varlen{}-{}".format(*test))
        for test in [
            (1, 32, 32, False, False, True, False, torch.float32),
            (130, 60, 100, True, True, True, False, torch.float32),
            (64, 60, 100, False, False, True, True, torch.float32),
            (64, 32, 32, True, True, False, True, torch.float32),
            (33, 60, 100, False, True, True, False, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_final_state_gradient(
    T: int,
    K: int,
    V: int,
    reverse: bool,
    use_do: bool,
    use_h0: bool,
    varlen: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    B, H = 1 if varlen else 2, 3
    cu_seqlens = torch.tensor([0, 0, 1, 18, 18, 51, T], dtype=torch.long, device=device) if varlen else None
    N = len(cu_seqlens) - 1 if varlen else B
    r = torch.randn(B, T, H, K, device=device) * 0.5
    k = torch.randn(B, T, H, K, device=device) * 0.5
    v = torch.randn(B, T, H, V, device=device) * 0.5
    w = F.logsigmoid(torch.randn(B, T, H, K, device=device)) * 0.5
    u = torch.randn(H, K, device=device) * 0.5
    h0 = (torch.randn(N, H, K, V, device=device) * 0.5).to(dtype) if use_h0 else None
    do = torch.randn(B, T, H, V, device=device) * 0.5
    # Exercise non-contiguous dht on multi-tile cases to cover dht.contiguous().
    dht_raw = torch.randn(N, H, V, K, device=device) * 0.5
    dht = dht_raw.transpose(-1, -2) if V > 64 else dht_raw.transpose(-1, -2).contiguous()
    inputs = [x.to(dtype) for x in (r, k, v, w, u)] + ([h0] if use_h0 else [])

    tri_inputs = [x.clone().requires_grad_() for x in inputs]
    tri, tri_ht = fused_recurrent_rwkv6(
        *tri_inputs[:5],
        scale=K ** -0.5,
        initial_state=tri_inputs[5] if use_h0 else None,
        output_final_state=True,
        reverse=reverse,
        cu_seqlens=cu_seqlens,
    )
    tri_loss = (tri_ht * dht).sum() + ((tri * do.to(dtype)).sum() if use_do else 0)
    tri_grads = torch.autograd.grad(tri_loss, tri_inputs)

    # the FP64 reference runs on the CPU so the comparison is free of device TF32/FP64 support
    ref_inputs = [x.detach().cpu().double().requires_grad_() for x in inputs]
    ref, ref_ht = naive_recurrent_rwkv6_fp64(
        *ref_inputs[:5],
        scale=K ** -0.5,
        initial_state=ref_inputs[5] if use_h0 else None,
        reverse=reverse,
        cu_seqlens=cu_seqlens.cpu() if varlen else None,
    )
    ref_loss = (ref_ht * dht.cpu().double()).sum() + ((ref * do.to(dtype).cpu().double()).sum() if use_do else 0)
    ref_grads = torch.autograd.grad(ref_loss, ref_inputs, materialize_grads=True)

    ratio = 1e-4 if dtype == torch.float32 else 0.005
    assert_close('o', ref, tri.cpu(), ratio)
    assert_close('ht', ref_ht, tri_ht.cpu(), ratio)
    for name, ref_grad, tri_grad in zip(('dr', 'dk', 'dv', 'dw', 'du', 'dh0'), ref_grads, tri_grads):
        assert_close(name, ref_grad, tri_grad.cpu(), ratio)


@pytest.mark.parametrize(
    ('K', 'V'),
    [
        pytest.param(*test, id="K{}-V{}".format(*test))
        for test in [
            (32, 32),
            (64, 128),
        ]
    ],
)
def test_fused_recurrent_t1_no_initial_state_dw_zero(K: int, V: int):
    torch.manual_seed(42)
    B, T, H = 1, 1, 1
    r = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
    k = torch.randn(B, T, H, K, device=device, dtype=torch.float32)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32)
    w = torch.zeros(B, T, H, K, device=device, dtype=torch.float32, requires_grad=True)
    u = torch.zeros(H, K, device=device, dtype=torch.float32)
    _, ht = fused_recurrent_rwkv6(r, k, v, w, u, output_final_state=True)
    dw, = torch.autograd.grad(ht.sum(), w)
    torch.testing.assert_close(dw, torch.zeros_like(dw), rtol=0, atol=0)


@pytest.mark.parametrize(
    ('T', 'use_h0', 'reverse'),
    [
        pytest.param(*test, id="T{}-h0{}-reverse{}".format(*test))
        for test in [
            (1, True, False),
            (1, True, True),
            (2, False, False),
            (2, False, True),
        ]
    ],
)
def test_fused_recurrent_strong_decay_final_state_dw(T: int, use_h0: bool, reverse: bool):
    B, H, K, V = 1, 1, 60, 100
    r = torch.ones(B, T, H, K, device=device, dtype=torch.float32)
    k = torch.ones(B, T, H, K, device=device, dtype=torch.float32)
    v = torch.ones(B, T, H, V, device=device, dtype=torch.float32)
    w = torch.full((B, T, H, K), -17.0, device=device, dtype=torch.float32, requires_grad=True)
    u = torch.zeros(H, K, device=device, dtype=torch.float32)
    h0 = torch.ones(B, H, K, V, device=device, dtype=torch.float32) if use_h0 else None
    _, ht = fused_recurrent_rwkv6(
        r,
        k,
        v,
        w,
        u,
        scale=1.0,
        initial_state=h0,
        output_final_state=True,
        reverse=reverse,
    )
    dw, = torch.autograd.grad(ht.sum(), w)
    expected = torch.zeros_like(dw)
    last = 0 if reverse else T - 1
    expected[:, last] = V * torch.exp(torch.tensor(-17.0, device=device, dtype=torch.float32))
    torch.testing.assert_close(dw, expected, rtol=1e-4, atol=1e-9)


def test_fused_recurrent_final_state_inplace_mutation_safe():
    torch.manual_seed(42)
    B, T, H, K, V = 1, 8, 2, 32, 32
    base = [
        torch.randn(B, T, H, K, device=device, dtype=torch.float32),
        torch.randn(B, T, H, K, device=device, dtype=torch.float32),
        torch.randn(B, T, H, V, device=device, dtype=torch.float32),
        F.logsigmoid(torch.randn(B, T, H, K, device=device, dtype=torch.float32)),
        torch.randn(H, K, device=device, dtype=torch.float32),
    ]
    ref_in = [x.clone().requires_grad_(True) for x in base]
    ref_o, _ = fused_recurrent_rwkv6(*ref_in, output_final_state=True)
    ref_grads = torch.autograd.grad(ref_o.sum(), ref_in)

    mut_in = [x.clone().requires_grad_(True) for x in base]
    mut_o, mut_ht = fused_recurrent_rwkv6(*mut_in, output_final_state=True)
    mut_ht.zero_()
    mut_grads = torch.autograd.grad(mut_o.sum(), mut_in)

    for g, ref_g in zip(mut_grads, ref_grads):
        torch.testing.assert_close(g, ref_g, rtol=0, atol=0)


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


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'cu_seqlens', 'dtype'),
    [
        (2, 64, 2, 8, 64, None, torch.bfloat16),
        (2, 64, 2, 4, 64, None, torch.float32),
        (2, 63, 2, 7, 64, None, torch.bfloat16),
        (1, 64, 2, 8, 64, [0, 17, 64], torch.bfloat16),
    ],
    ids=[
        'bf16-dense-K8-V64',
        'fp32-dense-K4-V64',
        'bf16-dense-K7-V64',
        'bf16-varlen-K8-V64',
    ],
)
def test_chunk_small_head_dim(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.int32, device=device) if cu_seqlens is not None else None
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B

    q = torch.randn((B, T, H, K), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, K), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, V), dtype=dtype, device=device).requires_grad_()
    w = F.logsigmoid(torch.randn((B, T, H, K), dtype=dtype, device=device)).requires_grad_(True)
    u = torch.randn(H, K, dtype=dtype, device=device).requires_grad_(True)
    h0 = torch.randn((N, H, K, V), dtype=dtype, device=device).requires_grad_()
    do = torch.randn_like(v)

    ref, ref_ht = fused_recurrent_rwkv6(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        u.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
    )
    ref, _ = fused_recurrent_rwkv6(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        u.clone(),
        initial_state=h0.clone(),
        output_final_state=False,
        cu_seqlens=cu_seqlens_t,
    )
    ((ref * do).sum()).backward()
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
        cu_seqlens=cu_seqlens_t,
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
