# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gla import chunk_gla, fused_recurrent_gla
from fla.ops.gla.chunk import chunk_gla_bwd_dv
from fla.ops.gla.naive import naive_recurrent_gla
from fla.utils import IS_NPU, assert_close, device, device_platform


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 1, torch.float),
            (2, 1024, 4, 60, 1, torch.float),
            (2, 1024, 8, 128, 0.1, torch.float),
            (2, 1024, 8, 128, 1, torch.float),
            (2, 1024, 8, 128, 10, torch.float),
            (4, 2048, 8, 64, 1, torch.float),
            (2, 1024, 8, 128, 0.1, torch.float16),
            (2, 1024, 8, 128, 10, torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    D: int,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)

    q = torch.rand((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.rand((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.rand((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    g = (F.logsigmoid(torch.rand((B, T, H, D), dtype=dtype, device=device)) / gate_logit_normalizer).requires_grad_()
    h0 = torch.rand(B, H, D, D, device=device).requires_grad_()
    do = torch.randn_like(v)
    dht = torch.randn((B, H, D, D), dtype=dtype, device=device)

    ref, ref_ht = naive_recurrent_gla(
        q=q,
        k=k,
        v=v,
        gk=g,
        initial_state=h0,
        output_final_state=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dg, g.grad = g.grad.clone(), None
    ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_ht = fused_recurrent_gla(
        q=q,
        k=k,
        v=v,
        gk=g,
        initial_state=h0,
        output_final_state=True,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dg, g.grad = g.grad.clone(), None
    tri_dh0, h0.grad = h0.grad.clone(), None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('dg', ref_dg, tri_dg, 0.005)
    assert_close('dh0', ref_dh0, tri_dh0, 0.005)

    out = torch.empty_like(v)
    with pytest.raises(NotImplementedError):
        fused_recurrent_gla(q=q, k=k, v=v, gk=g, initial_state=h0, output_final_state=True, out=out)
    with torch.no_grad():
        o_out, ht_out = fused_recurrent_gla(q=q, k=k, v=v, gk=g, initial_state=h0, output_final_state=True, out=out)
        strided_out = torch.empty(B, T, H, D, 2, dtype=dtype, device=device)[..., 0]
        with pytest.raises(AssertionError):
            fused_recurrent_gla(q=q, k=k, v=v, gk=g, initial_state=h0, out=strided_out)
    assert o_out.data_ptr() == out.data_ptr()
    assert_close('o_out', ref, o_out, 0.005)
    assert_close('ht_out', ref_ht, ht_out, 0.005)


@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
@pytest.mark.parametrize(('dtype', 'state_v_first', 'K', 'V', 'cu_seqlens'), [
    pytest.param(torch.float32, False, 32, 48, None, id='dense-fp32-key-first'),
    pytest.param(torch.float16, True, 32, 48, None, id='dense-fp16-value-first'),
    pytest.param(torch.float32, True, 48, 35, None, id='dense-fp32-value-tail'),
    pytest.param(torch.float16, False, 48, 35, None, id='dense-fp16-value-tail'),
    pytest.param(torch.float32, True, 48, 35, [0, 0, 1, 17, 65], id='packed-fp32-empty-sequence'),
])
def test_chunk_asymmetric_tail(dtype, state_v_first, K, V, cu_seqlens=None):
    """Check all gradients with a one-token tail and different key/value widths."""
    torch.manual_seed(42)
    B, T, H = (2 if cu_seqlens is None else 1), 65, 2
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    logits = torch.randn(B, T, H, K)
    z = logits.logcumsumexp(1)
    normalized = (logits - z).exp()
    gates = torch.cat((z[:, :1], z[:, :-1]), dim=1) - z
    if K == 48:
        normalized = torch.randn_like(logits)
        gates = F.logsigmoid(torch.randn_like(logits))
    q = torch.randn(B, T, H, K).softmax(-1).to(device=device, dtype=dtype).requires_grad_()
    k = normalized.to(device=device, dtype=dtype).requires_grad_()
    v = torch.randn(B, T, H, V, device=device, dtype=dtype).requires_grad_()
    g = gates.to(device=device).requires_grad_()
    h0 = torch.randn(N, H, K, V, device=device, requires_grad=True)
    inputs = (q, k, v, g, h0)
    cpu_inputs = tuple(value.detach().float().cpu().requires_grad_() for value in inputs)
    if cu_seqlens is None:
        ref, ref_ht = naive_recurrent_gla(
            *cpu_inputs[:3], gk=cpu_inputs[3], initial_state=cpu_inputs[4], output_final_state=True,
        )
    else:
        sequences = [
            naive_recurrent_gla(
                *(x[:, bos:eos] for x in cpu_inputs[:3]),
                gk=cpu_inputs[3][:, bos:eos],
                initial_state=cpu_inputs[4][i:i+1],
                output_final_state=True,
            )
            for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:]))
        ]
        ref = torch.cat([out for out, _ in sequences], dim=1)
        ref_ht = torch.cat([ht for _, ht in sequences], dim=0)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ref_grads = torch.autograd.grad((ref * do.float().cpu()).sum() + (ref_ht * dht.cpu()).sum(), cpu_inputs)
    initial = h0.transpose(-1, -2).contiguous() if state_v_first else h0
    saved = tuple(value.detach().clone() for value in (*inputs, initial))
    tri, tri_ht = chunk_gla(
        q, k, v, g, initial_state=initial, output_final_state=True, state_v_first=state_v_first,
        cu_seqlens=torch.tensor(cu_seqlens, device=device, dtype=torch.int32) if cu_seqlens is not None else None,
    )
    tri_ht = tri_ht.transpose(-1, -2) if state_v_first else tri_ht
    tri_grads = torch.autograd.grad((tri * do).sum() + (tri_ht * dht).sum(), inputs)
    assert_close('o', ref, tri.float().cpu(), 0.005)
    assert_close('ht', ref_ht, tri_ht.cpu(), 0.005)
    for name, expected, actual in zip(('dq', 'dk', 'dv', 'dg', 'dh0'), ref_grads, tri_grads):
        assert torch.isfinite(actual).all()
        assert_close(name, expected, actual.float().cpu(), 0.005)
    for expected, actual in zip(saved, (*inputs, initial)):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 256, 4, 64, torch.float),
            (2, 1024, 4, 128, torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_fused_recurrent_state_v_first(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)

    q = torch.rand((B, T, H, D), dtype=dtype, device=device)
    k = torch.rand((B, T, H, D), dtype=dtype, device=device)
    v = torch.rand((B, T, H, D), dtype=dtype, device=device)
    g = F.logsigmoid(torch.rand((B, T, H, D), dtype=dtype, device=device))
    h0 = torch.rand(B, H, D, D, device=device)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run(state_v_first: bool):
        q_, k_, v_, g_ = (x.detach().clone().requires_grad_() for x in (q, k, v, g))
        h0_in = h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()
        dht_in = dht.transpose(-1, -2).contiguous() if state_v_first else dht
        h0_in = h0_in.requires_grad_()
        out, ht = fused_recurrent_gla(
            q=q_, k=k_, v=v_, gk=g_,
            initial_state=h0_in,
            output_final_state=True,
            state_v_first=state_v_first,
        )
        ((out * do).sum() + (ht * dht_in).sum()).backward()
        return out, ht, q_.grad, k_.grad, v_.grad, g_.grad, h0_in.grad

    ref_o, ref_ht, ref_dq, ref_dk, ref_dv, ref_dg, ref_dh0 = run(False)
    tri_o, tri_ht, tri_dq, tri_dk, tri_dv, tri_dg, tri_dh0 = run(True)

    assert_close('o', ref_o, tri_o, 0.005)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('dg', ref_dg, tri_dg, 0.005)
    assert_close('dh0', ref_dh0, tri_dh0.transpose(-1, -2), 0.005)

    # the legacy `transpose_state_layout` kwarg maps to `state_v_first` with a warning,
    # and passing both names at once is rejected
    with pytest.warns(DeprecationWarning):
        fused_recurrent_gla(q, k, v, gk=g, transpose_state_layout=True)
    with pytest.raises(ValueError):
        fused_recurrent_gla(q, k, v, gk=g, state_v_first=True, transpose_state_layout=True)


@pytest.mark.parametrize(
    ('H', 'D', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 64, [0, 15], torch.float),
            (4, 64, [0, 256, 500, 1000], torch.float),
            (4, 100, [0, 15, 100, 300, 1200, 2000], torch.float),
            (4, 64, [0, 1, 100, 300, 1200, 2048], torch.float16),
            (4, 128, [0, 200, 512, 1200, 2048], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_fused_recurrent_varlen(
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)

    N = len(cu_seqlens) - 1
    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    q = torch.rand((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.rand((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.rand((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    g = F.logsigmoid(torch.rand((1, T, H, D), dtype=dtype, device=device)).requires_grad_()
    h0 = torch.rand(N, H, D, D, device=device).requires_grad_()
    do = torch.randn_like(v)
    dht = torch.randn((N, H, D, D), dtype=dtype, device=device)

    refs, ref_hts = [], []
    for i in range(N):
        ref, ref_ht = naive_recurrent_gla(
            q=q[:, cu_seqlens[i]:cu_seqlens[i+1]],
            k=k[:, cu_seqlens[i]:cu_seqlens[i+1]],
            v=v[:, cu_seqlens[i]:cu_seqlens[i+1]],
            gk=g[:, cu_seqlens[i]:cu_seqlens[i+1]],
            initial_state=h0[i],
            output_final_state=True,
        )
        refs.append(ref)
        ref_hts.append(ref_ht)
    ref = torch.cat(refs, dim=1)
    ref_ht = torch.cat(ref_hts, dim=0)

    ((ref * do).sum() + (ref_ht * dht).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dg, g.grad = g.grad.clone(), None
    ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_ht = fused_recurrent_gla(
        q=q,
        k=k,
        v=v,
        gk=g,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dg, g.grad = g.grad.clone(), None
    tri_dh0, h0.grad = h0.grad.clone(), None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('dg', ref_dg, tri_dg, 0.005)
    assert_close('dh0', ref_dh0, tri_dh0, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 1, torch.float16),
            (2, 1024, 4, 60, 1, torch.float16),
            (2, 1024, 8, 128, 0.1, torch.float16),
            (2, 1024, 8, 128, 1, torch.float16),
            (2, 1024, 8, 128, 10, torch.float16),
            (4, 2048, 8, 64, 1, torch.float16),
            (1, 128, 4, 256, 1, torch.float16),
            (1, 64, 2, 320, 1, torch.float16),
            (1, 128, 4, 512, 1, torch.bfloat16),
            (2, 125, 3, 7, 1, torch.float16),
            (1, 64, 2, 32, 1, torch.float32),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
    gate_logit_normalizer: float,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    # [B, T, H, D]
    q = torch.rand((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.rand((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.rand((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    g = (F.logsigmoid(torch.rand((B, T, H, D), dtype=dtype, device=device)) / gate_logit_normalizer).requires_grad_()
    h0 = torch.rand((B, H, D, D), dtype=torch.float32, device=device).requires_grad_()
    do = torch.randn_like(v)
    dht = torch.randn((B, H, D, D), dtype=torch.float32, device=device)

    tri, tri_ht = chunk_gla(
        q=q,
        k=k,
        v=v,
        g=g,
        initial_state=h0,
        output_final_state=True,
    )
    ((tri * do).sum() + (tri_ht * dht).sum().to(do.dtype)).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dg, g.grad = g.grad.clone(), None
    tri_dh0, h0.grad = h0.grad.clone(), None

    ref, ref_ht = fused_recurrent_gla(
        q=q,
        k=k,
        v=v,
        gk=g,
        initial_state=h0,
        output_final_state=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dg, g.grad = g.grad.clone(), None
    ref_dh0, h0.grad = h0.grad.clone(), None

    assert_close('o', ref, tri, 0.004)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('dg', ref_dg, tri_dg, 0.005)
    assert_close('dh0', ref_dh0, tri_dh0, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-{}".format(*test))
        for test in [
            (2, 256, 4, 64, 64, torch.float),
            (2, 1024, 4, 128, 128, torch.float16),
            (2, 256, 4, 32, 64, torch.float),
            (4, 1024, 4, 32, 64, torch.float16),
            (4, 1024, 4, 32, 64, torch.bfloat16),
            (2, 256, 4, 128, 256, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk_state_v_first(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'

    q = torch.rand((B, T, H, K), dtype=dtype, device=device)
    k = torch.rand((B, T, H, K), dtype=dtype, device=device)
    v = torch.rand((B, T, H, V), dtype=dtype, device=device)
    g = F.logsigmoid(torch.rand((B, T, H, K), dtype=dtype, device=device))
    h0 = torch.rand(B, H, K, V, dtype=torch.float32, device=device)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run(state_v_first: bool):
        q_, k_, v_, g_ = (x.detach().clone().requires_grad_() for x in (q, k, v, g))
        # the [V, K] state layout takes a transposed initial state / final-state gradient
        h0_in = h0.transpose(-1, -2).contiguous() if state_v_first else h0.clone()
        dht_in = dht.transpose(-1, -2).contiguous() if state_v_first else dht
        h0_in = h0_in.requires_grad_()
        out, ht = chunk_gla(
            q=q_, k=k_, v=v_, g=g_,
            initial_state=h0_in,
            output_final_state=True,
            state_v_first=state_v_first,
        )
        ((out * do).sum() + (ht * dht_in).sum()).backward()
        return out, ht, q_.grad, k_.grad, v_.grad, g_.grad, h0_in.grad

    ref_o, ref_ht, ref_dq, ref_dk, ref_dv, ref_dg, ref_dh0 = run(False)
    tri_o, tri_ht, tri_dq, tri_dk, tri_dv, tri_dg, tri_dh0 = run(True)

    assert_close('o', ref_o, tri_o, 0.005)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('dg', ref_dg, tri_dg, 0.005)
    assert_close('dh0', ref_dh0, tri_dh0.transpose(-1, -2), 0.005)


@pytest.mark.parametrize(
    ('H', 'K', 'V', 'cu_seqlens', 'dtype', 'state_v_first'),
    [
        pytest.param(*test, id="H{}-K{}-V{}-cu_seqlens{}-{}-state_v_first{}".format(*test))
        for test in [
            (4, 64, 64, [0, 15], torch.float16, False),
            (4, 64, 64, [0, 0, 16], torch.float16, False),
            (4, 64, 64, [0, 256, 500, 1000], torch.float16, False),
            (4, 100, 100, [0, 15, 100, 300, 1200, 2000], torch.float16, False),
            (4, 32, 64, [0, 1024, 2048, 3072, 4096], torch.bfloat16, True),
            (4, 32, 64, [0, 1, 63, 128, 257], torch.float16, True),
            (4, 64, 7, [0, 15, 100, 200], torch.float16, False),
            (4, 7, 64, [0, 15, 100, 200], torch.float16, False),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    K: int,
    V: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    state_v_first: bool,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'

    N = len(cu_seqlens) - 1
    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    q = torch.rand((1, T, H, K), dtype=dtype, device=device).requires_grad_()
    k = torch.rand((1, T, H, K), dtype=dtype, device=device).requires_grad_()
    v = torch.rand((1, T, H, V), dtype=dtype, device=device).requires_grad_()
    g = F.logsigmoid(torch.rand((1, T, H, K), dtype=dtype, device=device)).requires_grad_()
    state_shape = (N, H, V, K) if state_v_first else (N, H, K, V)
    h0 = torch.rand(state_shape, dtype=torch.float32, device=device).requires_grad_()
    do = torch.randn_like(v)
    dht = torch.rand(state_shape, dtype=torch.float32, device=device)

    ref, ref_ht = fused_recurrent_gla(
        q=q,
        k=k,
        v=v,
        gk=g,
        initial_state=h0,
        output_final_state=True,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )

    ((ref * do).sum() + (ref_ht * dht).sum().to(do.dtype)).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dg, g.grad = g.grad.clone(), None
    ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_ht = chunk_gla(
        q=q,
        k=k,
        v=v,
        g=g,
        initial_state=h0,
        output_final_state=True,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dg, g.grad = g.grad.clone(), None
    tri_dh0, h0.grad = h0.grad.clone(), None

    assert_close('o', ref, tri, 0.004)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('dg', ref_dg, tri_dg, 0.005)
    assert_close('dh0', ref_dh0, tri_dh0, 0.005)


def padded_tokens(x):
    storage = torch.full((1, x.shape[1] + 64, *x.shape[2:]), float('nan'), dtype=x.dtype, device=x.device)
    logical = storage[:, :x.shape[1]]
    logical.copy_(x)
    return logical


@pytest.mark.skipif(not IS_NPU, reason='Ascend GLA dv tail regression')
@pytest.mark.parametrize(('dtype', 'state_v_first', 'K', 'V'), [
    pytest.param(torch.float32, False, 32, 48, id='fp32-key-first'),
    pytest.param(torch.float16, True, 32, 48, id='fp16-value-first'),
    pytest.param(torch.float32, True, 48, 35, id='fp32-value-tail'),
])
def test_gla_dv_packed_poisoned_tail(dtype, state_v_first, K, V):
    torch.manual_seed(42)
    offsets = [0, 1, 17, 65]
    H, BT = 2, 64
    k = padded_tokens(torch.randn(1, 65, H, K, device=device, dtype=dtype))
    do = padded_tokens(torch.randn(1, 65, H, V, device=device, dtype=dtype))
    A = padded_tokens(torch.zeros(1, 65, H, BT, device=device, dtype=dtype))
    g = padded_tokens(torch.zeros_like(k, dtype=torch.float32))
    dh = torch.randn(1, 3, H, K, V, device=device)
    expected = torch.zeros_like(do)
    for i, (bos, eos) in enumerate(zip(offsets[:-1], offsets[1:])):
        length = eos - bos
        local_A = torch.randn(H, length, length, device=device, dtype=dtype).tril().transpose(0, 1)
        A[0, bos:eos, :, :length] = local_A
        local_g = F.logsigmoid(torch.randn(length, H, K, device=device)).cumsum(0) / torch.log(torch.tensor(2., device=device))
        g[0, bos:eos] = local_g
        intra = torch.einsum('jht,jhv->thv', local_A.float(), do[0, bos:eos].float())
        weighted_k = k[0, bos:eos].float() * (local_g[-1:] - local_g).exp2()
        inter = torch.einsum('thk,hkv->thv', weighted_k, dh[0, i])
        expected[0, bos:eos] = (intra + inter).to(dtype)
    dh_input = dh.transpose(-1, -2).contiguous() if state_v_first else dh
    inputs = (k, g, A, do, dh_input)
    saved = tuple(x.clone() for x in inputs)
    actual = chunk_gla_bwd_dv(
        k=k, g=g, A=A, do=do, dh=dh_input, state_v_first=state_v_first,
        cu_seqlens=torch.tensor(offsets, device=device, dtype=torch.int32), chunk_size=BT,
    )
    assert_close('dv', expected, actual, 0.005)
    assert torch.isfinite(actual).all()
    for before, after in zip(saved, inputs):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
