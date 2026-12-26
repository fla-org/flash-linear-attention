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
from fla.ops.gla.naive import naive_recurrent_gla
from fla.utils import IS_NPU, assert_close, device, device_platform
from tests.ops.base import ChunkOpTestBase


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


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 256, 4, 64, torch.float),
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


_tester = ChunkOpTestBase()


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 128, 4, 512, 1, torch.bfloat16),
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
    pairs = _tester.autograd(
        fused_recurrent_gla,
        chunk_gla,
        dict(dq=q, dk=k, dv=v, dg=g, dh0=h0),
        dict(q=q, k=k, v=v, gk=g, initial_state=h0, output_final_state=True),
        dict(q=q, k=k, v=v, g=g, initial_state=h0, output_final_state=True),
        lambda out: (out[0] * do).sum() + (out[1] * dht).sum(),
        out_names=('o', 'ht'),
        tri_loss_fn=lambda out: (out[0] * do).sum() + (out[1] * dht).sum().to(do.dtype),
    )
    assert_close('o', *pairs['o'], 0.004)
    assert_close('ht', *pairs['ht'], 0.005)
    assert_close('dq', *pairs['dq'], 0.005)
    assert_close('dk', *pairs['dk'], 0.005)
    assert_close('dv', *pairs['dv'], 0.005)
    assert_close('dg', *pairs['dg'], 0.005)
    assert_close('dh0', *pairs['dh0'], 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-{}".format(*test))
        for test in [
            (2, 256, 4, 64, 64, torch.float),
            (2, 256, 4, 32, 64, torch.float),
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
            (4, 32, 64, [0, 1024, 2048, 3072, 4096], torch.bfloat16, True),
            (4, 32, 64, [0, 1, 63, 128, 257], torch.bfloat16, True),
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
    pairs = _tester.autograd(
        fused_recurrent_gla,
        chunk_gla,
        dict(dq=q, dk=k, dv=v, dg=g, dh0=h0),
        dict(
            q=q, k=k, v=v, gk=g, initial_state=h0, output_final_state=True,
            state_v_first=state_v_first, cu_seqlens=cu_seqlens,
        ),
        dict(
            q=q, k=k, v=v, g=g, initial_state=h0, output_final_state=True,
            state_v_first=state_v_first, cu_seqlens=cu_seqlens,
        ),
        lambda out: (out[0] * do).sum() + (out[1] * dht).sum().to(do.dtype),
        out_names=('o', 'ht'),
        tri_loss_fn=lambda out: (out[0] * do).sum() + (out[1] * dht).sum(),
    )
    assert_close('o', *pairs['o'], 0.004)
    assert_close('ht', *pairs['ht'], 0.005)
    assert_close('dq', *pairs['dq'], 0.005)
    assert_close('dk', *pairs['dk'], 0.005)
    assert_close('dv', *pairs['dv'], 0.005)
    assert_close('dg', *pairs['dg'], 0.005)
    assert_close('dh0', *pairs['dh0'], 0.005)


@pytest.mark.skipif(not IS_NPU, reason='Ascend chunk state masked tail regression')
def test_chunk_masked_tail():
    # Poison one row outside the logical sequence but inside the allocation.
    # Masked rows must not affect the state or its gradients.
    q, k, v, do = [torch.ones(1, 64, 1, 64, dtype=torch.bfloat16, device=device) for _ in range(4)]
    q[:, -1] = k[:, -1] = float('nan')
    v[:, -1] = do[:, -1] = 0
    q, k, v, do = (x[:, :63] for x in (q, k, v, do))
    g = torch.zeros_like(q)
    h0 = torch.zeros(1, 1, 64, 64, dtype=torch.float32, device=device)
    inputs = tuple(x.requires_grad_() for x in (q, k, v, g, h0))
    grads = (do, torch.zeros_like(h0))

    ref = naive_recurrent_gla(q, k, v, g, initial_state=h0, output_final_state=True)
    ref_grads = torch.autograd.grad(ref, inputs, grads)
    out = chunk_gla(q, k, v, g, initial_state=h0, output_final_state=True)
    out_grads = torch.autograd.grad(out, inputs, grads)

    assert_close('o', ref[0], out[0], 0.004)
    assert_close('ht', ref[1], out[1], 0.005)
    for name, expected, actual in zip(('dq', 'dk', 'dv', 'dg', 'dh0'), ref_grads, out_grads):
        assert_close(name, expected, actual, 0.005)


@pytest.mark.parametrize(
    ('op', 'T', 'update'),
    [
        pytest.param(fused_recurrent_gla, 8192, -0.97, id='fused_recurrent-T8192'),
        pytest.param(chunk_gla, 4097, -0.9995, id='chunk-T4097'),
    ],
)
@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
def test_near_unit_decay_fp64(op, T: int, update: float, monkeypatch):
    torch.manual_seed(42)
    monkeypatch.setenv('TRITON_F32_DEFAULT', 'ieee')
    B, H, D = 2, 4, 64
    q, k, v = (torch.randn(B, T, H, D) for _ in range(3))
    g = torch.empty_like(q).uniform_(-1e-3, -1e-4)
    h0 = torch.randn(B, H, D, D)
    do, dht = torch.randn(T), torch.randn(D)

    # exp(-2**-27) rounds to one in FP32, but its decay over a full chunk is representable
    g[..., ::2] = -(2 ** -27)
    # nearly cancel one carry and isolate its residual in the last output
    h0[0, 0, 0, 0] = 1
    k[0, :, 0, 0] = 0
    k[0, -2, 0, 0] = update
    v[0, -2, 0, 0] = 1
    q[0, -1, 0] = 0
    q[0, -1, 0, 0] = D ** 0.5

    inputs = [t.to(device).requires_grad_() for t in (q, k, v, g, h0)]
    tri, tri_ht = op(*inputs[:4], initial_state=inputs[4], output_final_state=True)
    tri, tri_ht = tri[0, :, 0, 0], tri_ht[0, 0, :, 0]
    dq, dk, dv, dg, dh0 = torch.autograd.grad((tri, tri_ht), inputs, (do.to(device), dht.to(device)))

    # one value column evolves independently, so its FP64 recurrence needs only T x D states
    column = (q[0, :, 0], k[0, :, 0], v[0, :, 0, :1], g[0, :, 0], h0[0, 0, :, 0])
    q, k, v, g, h0 = (t.double().requires_grad_() for t in column)
    decay = g.cumsum(0).exp()
    h = decay * (h0 + (k * v / decay).cumsum(0))
    ref = (q * h).sum(-1) * D ** -0.5
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dh0 = torch.autograd.grad((ref, h[-1]), (q, k, v, g, h0), (do.double(), dht.double()))

    steps = [127, T // 2, T - 1]
    for name, expected, actual in [
        ('o', ref, tri),
        ('dq', ref_dq[:, :2], dq[0, :, 0, :2]),
        ('dk', ref_dk[:, :2], dk[0, :, 0, :2]),
        ('dv', ref_dv[:, 0], dv[0, :, 0, 0]),
        ('dg', ref_dg[:, :2], dg[0, :, 0, :2]),
    ]:
        actual = actual.detach().cpu().double()
        assert torch.isfinite(actual).all(), name
        assert_close(name, expected, actual, 0.004)
        torch.testing.assert_close(actual[steps], expected[steps], rtol=0.004, atol=1e-6, msg=lambda msg: f'{name}: {msg}')
    assert_close('ht', h[-1], tri_ht.cpu(), 0.005)
    assert_close('dh0', ref_dh0, dh0[0, 0, :, 0].cpu(), 0.005)
