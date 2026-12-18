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

from fla.ops.gsa import chunk_gsa, fused_recurrent_gsa
from fla.ops.gsa.chunk_bwd import chunk_gsa_bwd_k
from fla.ops.gsa.chunk_fwd import chunk_gsa_fwd_k
from fla.ops.gsa.gate import fused_additive_gate
from fla.ops.gsa.naive import naive_recurrent_gsa
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.utils import IS_NPU, assert_close, check_shared_mem, device, device_platform


@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
@pytest.mark.parametrize('packed', [
    pytest.param(False, id='dense'),
    pytest.param(True, id='packed-empty-sequence'),
])
def test_chunk_fp16_cancellation(packed):
    torch.manual_seed(42)
    T = 2 if packed else 1
    q = torch.full((1, T, 1, 64), 150., device=device, dtype=torch.float16).requires_grad_()
    k = torch.cat((torch.full_like(q[..., :32], 150.), torch.full_like(q[..., :32], -150.)), dim=-1).requires_grad_()
    v = torch.ones((1, T, 1, 32), device=device, dtype=torch.float16).requires_grad_()
    s = torch.ones_like(v).requires_grad_()
    g = torch.zeros_like(s).requires_grad_()
    inputs = (q, k, v, s, g)
    offsets = [0, 0, 1, 2] if packed else [0, T]
    reference = torch.cat([
        naive_recurrent_gsa(q=q[:, bos:eos], k=k[:, bos:eos], v=v[:, bos:eos], s=s[:, bos:eos], g=g[:, bos:eos])[0]
        for bos, eos in zip(offsets[:-1], offsets[1:]) if bos < eos
    ], dim=1)
    expected = torch.autograd.grad(reference.sum(), inputs)
    actual, _ = chunk_gsa(
        q=q,
        k=k,
        v=v,
        s=s,
        g=g,
        state_v_first=packed,
        cu_seqlens=torch.tensor(offsets, device=device, dtype=torch.int32) if packed else None,
    )
    gradients = torch.autograd.grad(actual.sum(), inputs)
    assert torch.isfinite(actual).all()
    assert_close('o', reference, actual, 0.005)
    for name, ref, tri in zip(('dq', 'dk', 'dv', 'ds', 'dg'), expected, gradients):
        assert torch.isfinite(tri).all(), f'nonfinite {name}'
        assert_close(name, ref, tri, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'V', 'M', 'gate_logit_normalizer', 'dtype', 'state_v_first'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-V{}-M{}-gate_logit_normalizer{}-{}-state_v_first{}".format(*test))
        for test in [
            (1, 63, 1, 64, 64, 32, 1, torch.float, False),
            (1, 1, 2, 32, 32, 32, 8, torch.float16, True),
            (1, 65, 2, 60, 60, 96, 8, torch.float, True),
            (1, 65, 2, 60, 60, 32, 8, torch.bfloat16, True),
            (2, 1024, 4, 60, 60, 64, 1, torch.float, False),
            (2, 1024, 8, 128, 128, 64, 0.1, torch.float, True),
            (2, 1024, 8, 128, 128, 32, 1, torch.float, False),
            (2, 1024, 8, 128, 128, 64, 1, torch.float, False),
            (2, 1024, 8, 128, 128, 64, 10, torch.float, False),
            (4, 2048, 8, 64, 64, 64, 1, torch.float, False),
            (2, 1024, 8, 128, 128, 64, 0.1, torch.float16, True),
            (2, 1024, 8, 128, 128, 64, 10, torch.float16, False),
            (2, 65, 2, 32, 48, 32, None, torch.float32, False),
            (2, 65, 2, 32, 48, 32, None, torch.float16, True),
            (2, 65, 2, 32, 48, 32, None, torch.bfloat16, True),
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
    V: int,
    M: int,
    gate_logit_normalizer: float | None,
    dtype: torch.dtype,
    state_v_first: bool,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'

    q = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, V), dtype=dtype, device=device).requires_grad_()
    s = torch.randn((B, T, H, M), dtype=dtype, device=device).requires_grad_()
    g = None
    if gate_logit_normalizer is not None:
        g = (F.logsigmoid(torch.randn((B, T, H, M), dtype=dtype, device=device)) / gate_logit_normalizer).requires_grad_()
    hk0 = torch.randn(B, H, D, M, device=device).requires_grad_()
    hv0 = torch.randn(B, H, M, V, device=device).requires_grad_()
    do = torch.randn_like(v)
    dhkt = torch.randn_like(hk0)
    dhvt = torch.randn_like(hv0)

    ref_s, ref_g = s, g
    if g is None:
        z = s.float().logcumsumexp(1)
        ref_s = (s.float() - z).exp().to(dtype)
        ref_g = torch.cat((z[:, :1], z[:, :-1]), dim=1) - z
    ref, (ref_hkt, ref_hvt) = naive_recurrent_gsa(
        q=q,
        k=k,
        v=v,
        s=ref_s,
        g=ref_g,
        initial_state=(hk0, hv0),
        output_final_state=True,
    )
    ((ref * do).sum() + (ref_hkt * dhkt).sum() + (ref_hvt * dhvt).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_ds, s.grad = s.grad.clone(), None
    if g is not None:
        ref_dg, g.grad = g.grad.clone(), None
    ref_dhk0, hk0.grad = hk0.grad.clone(), None
    ref_dhv0, hv0.grad = hv0.grad.clone(), None

    initial_state = (hk0, hv0)
    if state_v_first:
        initial_state = tuple(h.transpose(-1, -2).contiguous() for h in initial_state)
    tri, (tri_hkt, tri_hvt) = fused_recurrent_gsa(
        q=q,
        k=k,
        v=v,
        s=s,
        g=g,
        initial_state=initial_state,
        output_final_state=True,
        state_v_first=state_v_first,
    )
    if state_v_first:
        tri_hkt, tri_hvt = tri_hkt.transpose(-1, -2), tri_hvt.transpose(-1, -2)
    ((tri * do).sum() + (tri_hkt * dhkt).sum() + (tri_hvt * dhvt).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_ds, s.grad = s.grad.clone(), None
    if g is not None:
        tri_dg, g.grad = g.grad.clone(), None
    tri_dhk0, hk0.grad = hk0.grad.clone(), None
    tri_dhv0, hv0.grad = hv0.grad.clone(), None

    assert_close('o', ref, tri, 0.005)
    assert_close('hkt', ref_hkt, tri_hkt, 0.005)
    assert_close('hvt', ref_hvt, tri_hvt, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('ds', ref_ds, tri_ds, 0.005)
    if g is not None:
        assert_close('dg', ref_dg, tri_dg, 0.005)
    assert_close('dhk0', ref_dhk0, tri_dhk0, 0.005)
    assert_close('dhv0', ref_dhv0, tri_dhv0, 0.005)


@pytest.mark.parametrize(
    ('H', 'D', 'V', 'M', 'cu_seqlens', 'gate_logit_normalizer', 'dtype', 'state_v_first'),
    [
        pytest.param(*test, id="H{}-D{}-V{}-M{}-cu_seqlens{}-gate_logit_normalizer{}-{}-state_v_first{}".format(*test))
        for test in [
            (4, 64, 64, 64, [0, 15], 1, torch.float, False),
            (2, 60, 60, 32, [0, 1, 17, 65], 1, torch.bfloat16, True),
            (4, 64, 64, 64, [0, 256, 500, 1000], 1, torch.float, False),
            (4, 100, 100, 64, [0, 15, 100, 300, 1200, 2000], 1, torch.float, True),
            (4, 64, 64, 64, [0, 1, 100, 300, 1200, 2048], 1, torch.float16, True),
            (4, 128, 128, 64, [0, 200, 512, 1200, 2048], 1, torch.float16, False),
            (2, 32, 48, 32, [0, 1, 17, 65], None, torch.float32, False),
            (2, 32, 48, 32, [0, 1, 17, 65], None, torch.float16, True),
            (2, 32, 48, 32, [0, 1, 17, 65], None, torch.bfloat16, True),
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
    V: int,
    M: int,
    cu_seqlens: list[int],
    gate_logit_normalizer: float | None,
    dtype: torch.dtype,
    state_v_first: bool,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    N = len(cu_seqlens) - 1
    T = cu_seqlens[-1]

    q = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((1, T, H, V), dtype=dtype, device=device).requires_grad_()
    s = torch.randn((1, T, H, M), dtype=dtype, device=device).requires_grad_()
    g = None
    if gate_logit_normalizer is not None:
        g = (F.logsigmoid(torch.randn((1, T, H, M), dtype=dtype, device=device)) / gate_logit_normalizer).requires_grad_()
    hk0 = torch.randn(N, H, D, M, device=device).requires_grad_()
    hv0 = torch.randn(N, H, M, V, device=device).requires_grad_()
    dhkt = torch.randn_like(hk0)
    dhvt = torch.randn_like(hv0)

    do = torch.randn_like(v)
    refs, ref_hkts, ref_hvts = [], [], []
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        ref_s = s[:, bos:eos]
        ref_g = g[:, bos:eos] if g is not None else None
        if ref_g is None:
            z = ref_s.float().logcumsumexp(1)
            ref_s = (ref_s.float() - z).exp().to(dtype)
            ref_g = torch.cat((z[:, :1], z[:, :-1]), dim=1) - z
        ref, (ref_hkt, ref_hvt) = naive_recurrent_gsa(
            q=q[:, bos:eos],
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            s=ref_s,
            g=ref_g,
            initial_state=(hk0[i:i+1], hv0[i:i+1]),
            output_final_state=True,
        )
        refs.append(ref)
        ref_hkts.append(ref_hkt)
        ref_hvts.append(ref_hvt)
    ref = torch.cat(refs, dim=1)
    ref_hkt = torch.cat(ref_hkts, dim=0)
    ref_hvt = torch.cat(ref_hvts, dim=0)
    ((ref * do).sum() + (ref_hkt * dhkt).sum() + (ref_hvt * dhvt).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_ds, s.grad = s.grad.clone(), None
    if g is not None:
        ref_dg, g.grad = g.grad.clone(), None
    ref_dhk0, hk0.grad = hk0.grad.clone(), None
    ref_dhv0, hv0.grad = hv0.grad.clone(), None

    initial_state = (hk0, hv0)
    if state_v_first:
        initial_state = tuple(h.transpose(-1, -2).contiguous() for h in initial_state)
    tri, (tri_hkt, tri_hvt) = fused_recurrent_gsa(
        q=q,
        k=k,
        v=v,
        s=s,
        g=g,
        initial_state=initial_state,
        output_final_state=True,
        state_v_first=state_v_first,
        cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.int32, device=device),
    )
    if state_v_first:
        tri_hkt, tri_hvt = tri_hkt.transpose(-1, -2), tri_hvt.transpose(-1, -2)
    ((tri * do).sum() + (tri_hkt * dhkt).sum() + (tri_hvt * dhvt).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_ds, s.grad = s.grad.clone(), None
    if g is not None:
        tri_dg, g.grad = g.grad.clone(), None
    tri_dhk0, hk0.grad = hk0.grad.clone(), None
    tri_dhv0, hv0.grad = hv0.grad.clone(), None

    assert_close('o', ref, tri, 0.005)
    assert_close('hkt', ref_hkt, tri_hkt, 0.005)
    assert_close('hvt', ref_hvt, tri_hvt, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('ds', ref_ds, tri_ds, 0.005)
    if g is not None:
        assert_close('dg', ref_dg, tri_dg, 0.005)
    assert_close('dhk0', ref_dhk0, tri_dhk0, 0.005)
    assert_close('dhv0', ref_dhv0, tri_dhv0, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HQ', 'D', 'V', 'M', 'gate_logit_normalizer', 'dtype', 'checkpoint_level', 'chunk_size', 'state_v_first'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HQ{}-D{}-V{}-M{}-gate{}-{}-checkpoint{}-chunk{}-state_v_first{}".format(*test))
        for test in [
            (1, 63, 1, 1, 64, 64, 32, 1, torch.float16, 2, 64, True),
            (2, 1024, 4, 4, 60, 60, 64, 1, torch.float16, 2, 64, True),
            (2, 1024, 4, 4, 256, 256, 64, 1, torch.float16, 2, 64, False),
            (2, 1024, 4, 4, 128, 128, 64, 0.1, torch.float, 2, 64, True),
            (2, 1024, 4, 4, 128, 128, 128, 1, torch.float16, 2, 64, True),
            (2, 1024, 4, 4, 128, 128, 64, 10, torch.float16, 2, 64, False),
            (2, 65, 2, 2, 32, 48, 32, None, torch.float32, 2, 64, False),
            (2, 65, 2, 2, 32, 48, 32, None, torch.float16, 2, 64, True),
            (2, 65, 2, 2, 32, 48, 32, None, torch.bfloat16, 2, 64, True),
            (1, 65, 2, 4, 32, 48, 32, 1, torch.float16, 0, 64, True),
            (1, 65, 2, 4, 32, 48, 32, 1, torch.float16, 1, 64, True),
            (1, 65, 2, 4, 32, 48, 32, 1, torch.float16, 2, 64, True),
            (1, 64, 2, 2, 32, 32, 32, 1, torch.float32, 0, 16, True),
            (1, 64, 2, 2, 32, 32, 32, 1, torch.float32, 1, 16, False),
            (1, 64, 2, 2, 32, 32, 32, 1, torch.float32, 2, 16, False),
            (1, 64, 2, 2, 32, 32, 32, 1, torch.float32, 0, 32, False),
            (1, 64, 2, 2, 32, 32, 32, 1, torch.float32, 1, 32, True),
            (1, 64, 2, 2, 32, 32, 32, 1, torch.float32, 2, 32, False),
            (1, 64, 2, 2, 32, 32, 32, 1, torch.float32, 0, 64, False),
            (1, 64, 2, 2, 32, 32, 32, 1, torch.float32, 1, 64, False),
            (1, 64, 2, 2, 32, 32, 32, 1, torch.float32, 2, 64, True),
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
    HQ: int,
    D: int,
    V: int,
    M: int,
    gate_logit_normalizer: float | None,
    dtype: torch.dtype,
    checkpoint_level: int,
    chunk_size: int,
    state_v_first: bool,
):
    if (D > 64 or M > 64) and check_shared_mem('hopper') is False:
        pytest.skip(reason='Current CI do not support this config')
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'

    q = torch.randn((B, T, HQ, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, V), dtype=dtype, device=device).requires_grad_()
    s = torch.randn((B, T, H, M), dtype=dtype, device=device).requires_grad_()
    g = None
    if gate_logit_normalizer is not None:
        g = (F.logsigmoid(torch.randn((B, T, H, M), dtype=dtype, device=device)) / gate_logit_normalizer).requires_grad_()
    hk0 = torch.randn(B, H, D, M, device=device).requires_grad_()
    hv0 = torch.randn(B, H, M, V, device=device).requires_grad_()
    dhkt = torch.randn_like(hk0)
    dhvt = torch.randn_like(hv0)

    do = torch.randn(*q.shape[:3], V, dtype=dtype, device=device)
    ref_s, ref_g = s, g
    if g is None:
        z = s.float().logcumsumexp(1)
        ref_s = (s.float() - z).exp().to(dtype)
        ref_g = torch.cat((z[:, :1], z[:, :-1]), dim=1) - z
    ref, (ref_hkt, ref_hvt) = naive_recurrent_gsa(
        q=q,
        k=k,
        v=v,
        s=ref_s,
        g=ref_g,
        scale=D**-0.5,
        initial_state=(hk0, hv0),
        output_final_state=True,
    )
    ((ref * do).sum() + (ref_hkt * dhkt).sum() + (ref_hvt * dhvt).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_ds, s.grad = s.grad.clone(), None
    if g is not None:
        ref_dg, g.grad = g.grad.clone(), None
    ref_dhk0, hk0.grad = hk0.grad.clone(), None
    ref_dhv0, hv0.grad = hv0.grad.clone(), None

    initial_state = (hk0, hv0)
    if state_v_first:
        initial_state = tuple(h.transpose(-1, -2).contiguous() for h in initial_state)
    tri, (tri_hkt, tri_hvt) = chunk_gsa(
        q=q,
        k=k,
        v=v,
        s=s,
        g=g,
        scale=D**-0.5,
        initial_state=initial_state,
        output_final_state=True,
        state_v_first=state_v_first,
        checkpoint_level=checkpoint_level,
        chunk_size=chunk_size,
    )
    if state_v_first:
        tri_hkt, tri_hvt = tri_hkt.transpose(-1, -2), tri_hvt.transpose(-1, -2)
    ((tri * do).sum() + (tri_hkt * dhkt).sum() + (tri_hvt * dhvt).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_ds, s.grad = s.grad.clone(), None
    if g is not None:
        tri_dg, g.grad = g.grad.clone(), None
    tri_dhk0, hk0.grad = hk0.grad.clone(), None
    tri_dhv0, hv0.grad = hv0.grad.clone(), None

    assert_close('o', ref, tri, 0.005)
    assert_close('hkt', ref_hkt, tri_hkt, 0.005)
    assert_close('hvt', ref_hvt, tri_hvt, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('ds', ref_ds, tri_ds, 0.005 if g is None or dtype == torch.float32 else 0.008)
    if g is not None:
        assert_close('dg', ref_dg, tri_dg, 0.005 if dtype == torch.float32 else 0.008)
    assert_close('dhk0', ref_dhk0, tri_dhk0, 0.005)
    assert_close('dhv0', ref_dhv0, tri_dhv0, 0.005)


@pytest.mark.parametrize(
    ('H', 'HQ', 'D', 'V', 'M', 'cu_seqlens', 'gate_logit_normalizer', 'dtype', 'checkpoint_level', 'state_v_first'),
    [
        pytest.param(*test, id="H{}-HQ{}-D{}-V{}-M{}-cu_seqlens{}-gate{}-{}-checkpoint{}-state_v_first{}".format(*test))
        for test in [
            (4, 4, 64, 64, 64, [0, 15], 1, torch.float16, 2, False),
            (4, 4, 64, 64, 64, [0, 256, 500, 1000], 1, torch.float16, 2, True),
            (4, 4, 100, 100, 64, [0, 15, 100, 300, 1200, 2000], 1, torch.float16, 2, True),
            (2, 2, 32, 48, 32, [0, 1, 17, 65], None, torch.float32, 2, False),
            (2, 2, 32, 48, 32, [0, 1, 17, 65], None, torch.float16, 2, True),
            (2, 2, 32, 48, 32, [0, 1, 17, 65], None, torch.bfloat16, 2, True),
            (2, 4, 32, 48, 32, [0, 1, 17, 65], 1, torch.float16, 0, True),
            (2, 4, 32, 48, 32, [0, 1, 17, 65], 1, torch.float16, 1, True),
            (2, 4, 32, 48, 32, [0, 1, 17, 65], 1, torch.float16, 2, True),
            (2, 2, 33, 48, 32, [0, 0, 1, 17, 65], 1, torch.float16, 2, True),
            (2, 2, 33, 48, 32, [0, 1, 17, 65], 1, torch.float32, 2, False),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    HQ: int,
    D: int,
    V: int,
    M: int,
    cu_seqlens: list[int],
    gate_logit_normalizer: float | None,
    dtype: torch.dtype,
    checkpoint_level: int,
    state_v_first: bool,
):
    if (D > 64 or M > 64) and check_shared_mem('hopper') is False:
        pytest.skip(reason='Current CI do not support this config')
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    N = len(cu_seqlens) - 1
    T = cu_seqlens[-1]

    q = torch.randn((1, T, HQ, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((1, T, H, V), dtype=dtype, device=device).requires_grad_()
    s = torch.randn((1, T, H, M), dtype=dtype, device=device).requires_grad_()
    g = None
    if gate_logit_normalizer is not None:
        g = (F.logsigmoid(torch.randn((1, T, H, M), dtype=dtype, device=device)) / gate_logit_normalizer).requires_grad_()
    hk0 = torch.randn(N, H, D, M, device=device).requires_grad_()
    hv0 = torch.randn(N, H, M, V, device=device).requires_grad_()
    dhkt = torch.randn_like(hk0)
    dhvt = torch.randn_like(hv0)

    do = torch.randn(*q.shape[:3], V, dtype=dtype, device=device)

    refs, ref_hkts, ref_hvts = [], [], []
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:])):
        ref_s = s[:, bos:eos]
        ref_g = g[:, bos:eos] if g is not None else None
        if ref_g is None:
            z = ref_s.float().logcumsumexp(1)
            ref_s = (ref_s.float() - z).exp().to(dtype)
            ref_g = torch.cat((z[:, :1], z[:, :-1]), dim=1) - z
        ref, (ref_hkt, ref_hvt) = naive_recurrent_gsa(
            q=q[:, bos:eos],
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            s=ref_s,
            g=ref_g,
            initial_state=(hk0[i:i+1], hv0[i:i+1]),
            output_final_state=True,
        )
        refs.append(ref)
        ref_hkts.append(ref_hkt)
        ref_hvts.append(ref_hvt)
    ref = torch.cat(refs, dim=1)
    ref_hkt = torch.cat(ref_hkts, dim=0)
    ref_hvt = torch.cat(ref_hvts, dim=0)
    ((ref * do).sum() + (ref_hkt * dhkt).sum() + (ref_hvt * dhvt).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_ds, s.grad = s.grad.clone(), None
    if g is not None:
        ref_dg, g.grad = g.grad.clone(), None
    ref_dhk0, hk0.grad = hk0.grad.clone(), None
    ref_dhv0, hv0.grad = hv0.grad.clone(), None

    initial_state = (hk0, hv0)
    if state_v_first:
        initial_state = tuple(h.transpose(-1, -2).contiguous() for h in initial_state)
    tri, (tri_hkt, tri_hvt) = chunk_gsa(
        q=q,
        k=k,
        v=v,
        s=s,
        g=g,
        scale=D**-0.5,
        initial_state=initial_state,
        output_final_state=True,
        state_v_first=state_v_first,
        checkpoint_level=checkpoint_level,
        cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.int32, device=device),
    )
    if state_v_first:
        tri_hkt, tri_hvt = tri_hkt.transpose(-1, -2), tri_hvt.transpose(-1, -2)
    ((tri * do).sum() + (tri_hkt * dhkt).sum() + (tri_hvt * dhvt).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_ds, s.grad = s.grad.clone(), None
    if g is not None:
        tri_dg, g.grad = g.grad.clone(), None
    tri_dhk0, hk0.grad = hk0.grad.clone(), None
    tri_dhv0, hv0.grad = hv0.grad.clone(), None

    assert_close('o', ref, tri, 0.005 if g is None else 0.004)
    assert_close('hkt', ref_hkt, tri_hkt, 0.005)
    assert_close('hvt', ref_hvt, tri_hvt, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)
    assert_close('ds', ref_ds, tri_ds, 0.008 if HQ != H else 0.005)
    if g is not None:
        assert_close('dg', ref_dg, tri_dg, 0.008 if HQ != H else 0.005)
    assert_close('dhk0', ref_dhk0, tri_dhk0, 0.005)
    assert_close('dhv0', ref_dhv0, tri_dhv0, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HQ', 'D', 'M', 'dtype', 'has_initial_state', 'output_final_state', 'state_v_first'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HQ{}-D{}-M{}-{}-initial{}-final{}-state_v_first{}".format(*test))
        for test in [
            (2, 63, 1, 2, 64, 32, torch.float, True, True, False),
            (2, 17, 2, 4, 60, 48, torch.float, True, True, True),
            (2, 200, 2, 8, 64, 64, torch.float, True, True, False),
            (2, 256, 4, 16, 128, 64, torch.float, True, True, True),
            (2, 1, 2, 2, 16, 8, torch.float, False, False, True),
            (2, 1, 2, 2, 16, 8, torch.float, False, True, True),
            (2, 1, 2, 2, 16, 8, torch.float, True, False, True),
            (2, 1, 2, 2, 16, 8, torch.float, True, True, True),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
@torch.no_grad()
def test_fused_recurrent_inference(
    B: int,
    T: int,
    H: int,
    HQ: int,
    D: int,
    M: int,
    dtype: torch.dtype,
    has_initial_state: bool,
    output_final_state: bool,
    state_v_first: bool,
):
    torch.manual_seed(42)

    q = torch.randn((B, T, HQ, D), dtype=dtype, device=device)
    k = torch.randn((B, T, H, D), dtype=dtype, device=device)
    v = torch.randn((B, T, H, D), dtype=dtype, device=device)
    s = torch.randn((B, T, H, M), dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn((B, T, H, M), dtype=dtype, device=device))
    h0 = None
    if has_initial_state:
        hk0 = torch.randn(B, H, D, M, dtype=dtype, device=device)
        hv0 = torch.randn(B, H, M, D, dtype=dtype, device=device)
        h0 = (hk0, hv0)

    ref, ref_state = naive_recurrent_gsa(
        q=q,
        k=k,
        v=v,
        s=s,
        g=g,
        initial_state=h0,
        output_final_state=output_final_state,
    )
    if h0 is not None:
        if state_v_first:
            h0 = tuple(h.transpose(-1, -2).contiguous() for h in h0)
        hk0, hv0 = h0
        hk0_copy, hv0_copy = hk0.clone(), hv0.clone()
    ht = h0
    for i in range(T):
        tri, ht = fused_recurrent_gsa(
            q=q[:, i:i+1],
            k=k[:, i:i+1],
            v=v[:, i:i+1],
            s=s[:, i:i+1],
            g=g[:, i:i+1],
            initial_state=ht,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
        )
        assert_close('o', ref[:, i:i+1], tri, 0.005)

    if output_final_state:
        hkt, hvt = (h.transpose(-1, -2) for h in ht) if state_v_first else ht
        assert_close('hkt', ref_state[0], hkt, 0.005)
        assert_close('hvt', ref_state[1], hvt, 0.005)
    else:
        assert ht == [None, None]
    if has_initial_state:
        torch.testing.assert_close(hk0, hk0_copy, rtol=0, atol=0)
        torch.testing.assert_close(hv0, hv0_copy, rtol=0, atol=0)
        if output_final_state:
            assert ht[0].data_ptr() != hk0.data_ptr()
            assert ht[1].data_ptr() != hv0.data_ptr()


@pytest.mark.skipif(not IS_NPU, reason='Ascend GSA forward accumulator regression')
@pytest.mark.parametrize(
    ('T', 'K', 'V', 'dtype', 'state_v_first', 'chunk_size', 'offsets'),
    [
        pytest.param(63, 64, 32, torch.float16, True, 64, None, id='dense-fp16-tail-vfirst'),
        pytest.param(65, 33, 48, torch.float32, False, 64, None, id='dense-fp32-odd-key'),
        pytest.param(65, 33, 48, torch.float16, True, 32, [0, 1, 17, 65], id='packed-fp16-subchunks'),
        pytest.param(17, 32, 32, torch.float32, True, 16, None, id='dense-fp32-one-token-tail'),
        pytest.param(129, 60, 64, torch.float16, True, 64, None, id='dense-fp16-multi-chunk-tail'),
    ],
)
def test_chunk_stages(T, K, V, dtype, state_v_first, chunk_size, offsets):
    torch.manual_seed(42)
    B, H = (2 if offsets is None else 1), 2
    q = torch.randn(B, T, H, K, dtype=dtype, device=device)
    k = torch.randn_like(q)
    v = torch.randn(B, T, H, V, dtype=dtype, device=device)
    gates = F.logsigmoid(torch.randn_like(v)).float()
    segments = [(b, 0, T) for b in range(B)] if offsets is None else [
        (0, bos, eos) for bos, eos in zip(offsets[:-1], offsets[1:])
    ]
    h0 = torch.randn(len(segments), H, K, V, device=device)
    q_cpu, k_cpu, v_cpu, g_cpu = (x.float().cpu().requires_grad_() for x in (q, k, v, gates))
    cpu_h0 = h0.cpu().requires_grad_()
    ref = torch.zeros_like(v_cpu)
    states = []
    for n, (b, bos, eos) in enumerate(segments):
        state = cpu_h0[n]
        for t in range(bos, eos):
            state = state * g_cpu[b, t].exp().unsqueeze(-2) + k_cpu[b, t].unsqueeze(-1) * v_cpu[b, t].unsqueeze(-2)
            ref[b, t] = (state * q_cpu[b, t].unsqueeze(-1)).sum(-2) * K**-0.5
        states.append(state)
    do, dht = torch.randn_like(v), torch.randn_like(h0)
    ref_grads = torch.autograd.grad(
        (ref * do.float().cpu()).sum() + (torch.stack(states) * dht.cpu()).sum(),
        (q_cpu, k_cpu, v_cpu, g_cpu, cpu_h0),
    )
    cu_seqlens = torch.tensor(offsets, device=device, dtype=torch.int32) if offsets is not None else None
    cumulative = chunk_local_cumsum(gates, chunk_size=chunk_size, scale=RCP_LN2, cu_seqlens=cu_seqlens)
    initial = h0.transpose(-1, -2).contiguous() if state_v_first else h0
    inputs = (q, k, v, cumulative, initial)
    saved = tuple(x.clone() for x in inputs)
    h, ht, out = chunk_gsa_fwd_k(
        q=q, k=k, v=v, g=cumulative, scale=K**-0.5, h0=initial,
        output_final_state=True, state_v_first=state_v_first,
        cu_seqlens=cu_seqlens, chunk_size=chunk_size,
    )
    actual_grads = chunk_gsa_bwd_k(
        q=q, k=k, v=v, g=cumulative, h=h, h0=initial, o=out, do=do,
        dht=dht.transpose(-1, -2).contiguous() if state_v_first else dht,
        dg=torch.zeros_like(cumulative), scale=K**-0.5,
        state_v_first=state_v_first, cu_seqlens=cu_seqlens, chunk_size=chunk_size,
    )
    if state_v_first:
        actual_grads = (*actual_grads[:-1], actual_grads[-1].transpose(-1, -2))
    for name, expected, actual in zip(('dq', 'dk', 'dv', 'dg', 'dh0'), ref_grads, actual_grads):
        assert torch.isfinite(actual).all(), f"nonfinite {name}"
        assert_close(name, expected, actual.float().cpu(), 0.005)
    ht = ht.transpose(-1, -2) if state_v_first else ht
    assert_close('o', ref, out.float().cpu(), 0.005)
    assert_close('ht', torch.stack(states), ht.cpu(), 0.005)
    assert torch.isfinite(out).all() and torch.isfinite(ht).all()
    for expected, actual in zip(saved, inputs):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not IS_NPU, reason='Ascend additive-gate compilation and gradient regression')
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'dtype', 'has_state', 'offsets', 'amplitude'),
    [
        pytest.param(2, 65, 2, 32, torch.float32, False, None, 1., id='dense-fp32-tail'),
        pytest.param(2, 65, 3, 35, torch.float16, True, None, 20., id='dense-fp16-carry-wide-logits'),
        pytest.param(1, 33, 1, 48, torch.bfloat16, False, None, 1., id='dense-bf16-tail'),
        pytest.param(1, 65, 2, 32, torch.float32, True, [0, 0, 1, 17, 65], 1., id='packed-fp32-empty-carry'),
        pytest.param(1, 65, 2, 33, torch.float16, True, [0, 0, 1, 17, 65], 20., id='packed-fp16-wide-logits'),
    ],
)
def test_additive_gate_state_and_gradients(B, T, H, K, dtype, has_state, offsets, amplitude):
    torch.manual_seed(42)
    x = (torch.randn(B, T, H, K, device=device, dtype=dtype) * amplitude).requires_grad_()
    segments = [(i, 0, T) for i in range(B)] if offsets is None else [(0, a, b) for a, b in zip(offsets[:-1], offsets[1:])]
    state = torch.randn(len(segments), 1, H, K, device=device, requires_grad=True) if has_state else None
    cpu_x = x.detach().float().cpu().requires_grad_()
    cpu_state = state.detach().cpu().requires_grad_() if state is not None else None
    normalized, gates, finals = [], [], []
    for n, (batch, bos, eos) in enumerate(segments):
        values = cpu_x[batch:batch + 1, bos:eos]
        if cpu_state is None:
            z = values.logcumsumexp(1)
            previous = torch.cat((z[:, :1], z[:, :-1]), dim=1)
        else:
            prefix = cpu_state[n:n + 1]
            z = torch.cat((prefix, values), dim=1).logcumsumexp(1)[:, 1:]
            previous = torch.cat((prefix, z), dim=1)[:, :eos - bos]
        normalized.append((values - z).exp().to(dtype))
        gates.append((previous - z).to(dtype))
        finals.append(z[:, -1:] if eos > bos else cpu_state[n:n + 1])
    axis = 0 if offsets is None else 1
    expected = (torch.cat(normalized, dim=axis), torch.cat(gates, dim=axis), torch.cat(finals, dim=0))
    upstream = tuple(torch.randn_like(value) for value in expected)
    cpu_inputs = (cpu_x, cpu_state) if cpu_state is not None else (cpu_x,)
    ref_grads = torch.autograd.grad(sum((value * grad).sum() for value, grad in zip(expected, upstream)), cpu_inputs)
    saved = tuple(value.detach().clone() for value in ((x, state) if state is not None else (x,)))
    actual = fused_additive_gate(
        x, initial_state=state,
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device) if offsets is not None else None,
    )
    inputs = (x, state) if state is not None else (x,)
    actual_grads = torch.autograd.grad(
        sum((value * grad.to(device)).sum() for value, grad in zip(actual, upstream)), inputs,
    )
    for name, ref, tri in zip(('normalized', 'gates', 'final_state'), expected, actual):
        assert torch.isfinite(tri).all()
        assert_close(name, ref, tri.cpu(), 0.005)
    for name, ref, tri in zip(('dx', 'dinitial_state'), ref_grads, actual_grads):
        assert torch.isfinite(tri).all()
        assert_close(name, ref, tri.float().cpu(), 0.005)
    for before, after in zip(saved, inputs):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
