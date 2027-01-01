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
            (4, 512, 512, [0, 65, 128, 193, 256], torch.bfloat16, True),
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
    ('B', 'T', 'H', 'K', 'V', 'dtype', 'run_bwd'),
    [
        pytest.param(2048, 32, 32, 32, 32, torch.bfloat16, True, id='B2048-T32-H32-K32-V32-bf16-fwdbwd'),
        pytest.param(2048, 16, 32, 272, 16, torch.bfloat16, False, id='B2048-T16-H32-K272-V16-bf16-split-fwd'),
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk_large_bh_grid(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    dtype: torch.dtype,
    run_bwd: bool,
):
    """B * H >= 65536 must launch cleanly without hitting CUDA's 65535 gridY/gridZ limit."""
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'

    q = torch.randn((B, T, H, K), dtype=dtype, device=device, requires_grad=run_bwd)
    k = torch.randn((B, T, H, K), dtype=dtype, device=device, requires_grad=run_bwd)
    v = torch.randn((B, T, H, V), dtype=dtype, device=device, requires_grad=run_bwd)
    g = F.logsigmoid(torch.randn((B, T, H, K), dtype=dtype, device=device)).detach().requires_grad_(run_bwd)

    if run_bwd:
        do = torch.randn_like(v)
        tri, _ = chunk_gla(q=q, k=k, v=v, g=g)
        (tri * do).sum().backward()
        tri_dq, tri_dk, tri_dv, tri_dg = q.grad, k.grad, v.grad, g.grad
    else:
        with torch.no_grad():
            tri, _ = chunk_gla(q=q, k=k, v=v, g=g)

    # Verify both leading and trailing batch slices past the 65535 head boundary against fused_recurrent_gla.
    for sl in (slice(0, 2), slice(B - 2, B)):
        q_s = q.detach()[sl].clone().requires_grad_(run_bwd)
        k_s = k.detach()[sl].clone().requires_grad_(run_bwd)
        v_s = v.detach()[sl].clone().requires_grad_(run_bwd)
        g_s = g.detach()[sl].clone().requires_grad_(run_bwd)
        if run_bwd:
            ref_s, _ = fused_recurrent_gla(q=q_s, k=k_s, v=v_s, gk=g_s)
            (ref_s * do[sl]).sum().backward()
            assert_close('o', ref_s, tri[sl], 0.005)
            assert_close('dq', q_s.grad, tri_dq[sl], 0.005)
            assert_close('dk', k_s.grad, tri_dk[sl], 0.005)
            assert_close('dv', v_s.grad, tri_dv[sl], 0.005)
            assert_close('dg', g_s.grad, tri_dg[sl], 0.005)
        else:
            with torch.no_grad():
                ref_s, _ = fused_recurrent_gla(q=q_s, k=k_s, v=v_s, gk=g_s)
            assert_close('o', ref_s, tri[sl], 0.005)
