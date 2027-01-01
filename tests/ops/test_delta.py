# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.delta_rule import chunk_delta_rule, fused_recurrent_delta_rule
from fla.ops.delta_rule.fused_recurrent import fused_recurrent_delta_rule_fwd
from fla.ops.delta_rule.naive import delta_rule_recurrence
from fla.utils import assert_close, device, device_platform


@pytest.mark.parametrize(('V', 'cu_seqlens'), [(64, None), (45, [0, 3, 10, 17]), (32, None)])
def test_fused_recurrent_vector_beta(V, cu_seqlens):
    torch.manual_seed(42)
    B, T, H, K = 2 if cu_seqlens is None else 1, 17, 2, 16
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    q, k = [F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1) for _ in range(2)]
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16)
    beta = torch.randn_like(v).sigmoid()
    h0 = torch.randn(N, H, K, V, device=device, dtype=torch.float32)
    inputs = tuple(x.requires_grad_() for x in (q, k, v, beta, h0))
    do, dht = torch.randn_like(v), torch.randn_like(h0)
    if V > 32:
        # isolate the value tiles missed by the old beta-gradient store.
        do[..., :32] = 0
        dht[..., :32] = 0

    boundaries = [0, T] if cu_seqlens is None else cu_seqlens
    ref, ref_ht = [], []
    for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        o, ht = delta_rule_recurrence(
            q=q[:, start:end].transpose(1, 2),
            k=k[:, start:end].transpose(1, 2),
            v=v[:, start:end].transpose(1, 2),
            beta=beta[:, start:end].transpose(1, 2),
            initial_state=h0 if cu_seqlens is None else h0[i:i+1],
        )
        ref.append(o.transpose(1, 2))
        ref_ht.append(ht)
    ref, ref_ht = torch.cat(ref, dim=1), torch.cat(ref_ht, dim=0)
    tri, tri_ht = fused_recurrent_delta_rule(
        q=q, k=k, v=v, beta=beta, initial_state=h0, output_final_state=True,
        cu_seqlens=None if cu_seqlens is None else torch.tensor(cu_seqlens, device=device, dtype=torch.int32),
    )
    ref_grads = torch.autograd.grad((ref, ref_ht), inputs, (do, dht))
    tri_grads = torch.autograd.grad((tri, tri_ht), inputs, (do, dht))
    for name, expected, actual, tolerance in zip(
        ('o', 'ht', 'dq', 'dk', 'dv', 'db', 'dh0'),
        (ref, ref_ht, *ref_grads), (tri, tri_ht, *tri_grads),
        (0.006, 0.006, 0.008, 0.008, 0.008, 0.008, 0.008),
    ):
        assert torch.isfinite(actual).all(), name
        assert_close(name, expected, actual, tolerance)


@pytest.mark.parametrize(
    ('V', 'cu_seqlens', 'headwise_beta', 'h0_requires_grad'),
    [
        pytest.param(64, None, False, False, id='scalar-dense-nograd-h0'),
        pytest.param(64, [0, 3, 10, 17], False, False, id='scalar-varlen-nograd-h0'),
        pytest.param(45, None, True, False, id='headwise-dense-nograd-h0'),
        pytest.param(45, [0, 3, 10, 17], True, False, id='headwise-varlen-nograd-h0'),
        pytest.param(64, None, False, True, id='scalar-dense-grad-h0'),
    ],
)
def test_fused_recurrent_initial_state_grad(V: int, cu_seqlens: list[int] | None, headwise_beta: bool, h0_requires_grad: bool):
    torch.manual_seed(42)
    B, T, H, K = 2 if cu_seqlens is None else 1, 17, 2, 16
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1).requires_grad_()
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16), dim=-1).requires_grad_()
    v = torch.randn(B, T, H, V, device=device, dtype=torch.bfloat16, requires_grad=True)
    beta_shape = (B, T, H, V) if headwise_beta else (B, T, H)
    beta = torch.randn(beta_shape, device=device, dtype=torch.bfloat16).sigmoid().requires_grad_()
    h0 = torch.randn(N, H, K, V, device=device, dtype=torch.float32, requires_grad=h0_requires_grad)
    do, dht = torch.randn_like(v), torch.randn_like(h0)

    boundaries = [0, T] if cu_seqlens is None else cu_seqlens
    ref, ref_ht = [], []
    for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        o, ht = delta_rule_recurrence(
            q=q[:, start:end].transpose(1, 2),
            k=k[:, start:end].transpose(1, 2),
            v=v[:, start:end].transpose(1, 2),
            beta=beta[:, start:end].transpose(1, 2),
            initial_state=h0 if cu_seqlens is None else h0[i:i+1],
        )
        ref.append(o.transpose(1, 2))
        ref_ht.append(ht)
    ref, ref_ht = torch.cat(ref, dim=1), torch.cat(ref_ht, dim=0)
    ((ref * do).sum() + (ref_ht * dht).sum()).backward()
    ref_grads = tuple(x.grad for x in (q, k, v, beta, h0) if x.requires_grad)
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None

    tri, tri_ht = fused_recurrent_delta_rule(
        q=q, k=k, v=v, beta=beta, initial_state=h0, output_final_state=True,
        cu_seqlens=None if cu_seqlens is None else torch.tensor(cu_seqlens, device=device, dtype=torch.int32),
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()
    tri_grads = tuple(x.grad for x in (q, k, v, beta, h0) if x.requires_grad)
    names = ('o', 'ht', 'dq', 'dk', 'dv', 'db', 'dh0')
    tolerances = (0.006, 0.006, 0.008, 0.008, 0.008, 0.008, 0.008)
    if not h0_requires_grad:
        assert h0.grad is None
        names = names[:-1]
        tolerances = tolerances[:-1]

    for name, expected, actual, tolerance in zip(names, (ref, ref_ht, *ref_grads), (tri, tri_ht, *tri_grads), tolerances):
        assert actual is not None, name
        assert torch.isfinite(actual).all(), name
        assert_close(name, expected, actual, tolerance)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'use_qk_l2norm_in_kernel', 'dtype', 'V'),
    [
        pytest.param(1, 63, 1, 64, 1, False, torch.bfloat16, 64, id='B1-T63-H1-D64-scale1-False'),
        pytest.param(2, 100, 4, 60, 0.1, False, torch.bfloat16, 60, id='B2-T100-H4-D60-scale0.1-False'),
        pytest.param(2, 1000, 3, 128, 0.1, False, torch.bfloat16, 128, id='B2-T1000-H3-D128-scale0.1-False'),
        pytest.param(2, 1024, 4, 128, 1, True, torch.bfloat16, 128, id='B2-T1024-H4-D128-scale1-True'),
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
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
    V: int,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, V, dtype=dtype)
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn(B, H, D, V, dtype=torch.float32)
    q, k, v, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, h0))
    do = torch.rand_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None

    ref, ref_ht = fused_recurrent_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad

    assert_close('o', ref, tri, 0.006)
    assert_close('ht', ref_ht, tri_ht, 0.006)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.008)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'dtype', 'chunk_size'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-{}-chunk{}".format(*test))
        for chunk_size in [16, 32, 64]
        for test in [
            (1, 64, 2, 32, 0.1, torch.bfloat16, chunk_size),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk_with_chunk_size(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    dtype: torch.dtype,
    chunk_size: int,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    beta = torch.randn(B, T, H, dtype=dtype, device=device).sigmoid()
    h0 = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run_ref():
        q_, k_, v_, beta_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, beta, h0))
        o, ht = fused_recurrent_delta_rule(
            q=F.normalize(q_, p=2, dim=-1),
            k=F.normalize(k_, p=2, dim=-1),
            v=v_,
            beta=beta_,
            scale=scale,
            output_final_state=True,
            initial_state=h0_,
        )
        ((o * do).sum() + (ht * dht).sum()).backward()
        return o, ht, q_.grad, k_.grad, v_.grad, beta_.grad, h0_.grad

    def run_tri(chunk_size: int):
        q_, k_, v_, beta_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, beta, h0))
        o, ht = chunk_delta_rule(
            q=F.normalize(q_, p=2, dim=-1),
            k=F.normalize(k_, p=2, dim=-1),
            v=v_,
            beta=beta_,
            scale=scale,
            output_final_state=True,
            initial_state=h0_,
            chunk_size=chunk_size,
        )
        ((o * do).sum() + (ht * dht).sum()).backward()
        return o, ht, q_.grad, k_.grad, v_.grad, beta_.grad, h0_.grad

    ref_o, ref_ht, ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = run_ref()
    tri_o, tri_ht, tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dh0 = run_tri(chunk_size)

    assert_close(f'o@{chunk_size}', ref_o, tri_o, 0.006)
    assert_close(f'ht@{chunk_size}', ref_ht, tri_ht, 0.006)
    assert_close(f'dq@{chunk_size}', ref_dq, tri_dq, 0.008)
    assert_close(f'dk@{chunk_size}', ref_dk, tri_dk, 0.008)
    assert_close(f'dv@{chunk_size}', ref_dv, tri_dv, 0.008)
    assert_close(f'db@{chunk_size}', ref_dbeta, tri_dbeta, 0.008)
    assert_close(f'dh0@{chunk_size}', ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ('H', 'D', 'cu_seqlens', 'dtype'),
    [
        (2, 64, [0, 15], torch.bfloat16),
        (3, 60, [0, 111, 500], torch.bfloat16),
        (3, 64, [0, 256, 500, 900, 1000], torch.bfloat16),
        (4, 100, [0, 15, 100, 300, 1200, 1599, 1800, 2000], torch.bfloat16),
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn((1, T, H, D), dtype=dtype)
    beta = torch.randn(1, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=dtype)
    q, k, v, beta, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, h0))
    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    ref, ref_ht = fused_recurrent_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        output_final_state=True,
        initial_state=h0.clone(),
        cu_seqlens=cu_seqlens,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad

    tri, tri_ht = chunk_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        output_final_state=True,
        initial_state=h0.clone(),
        cu_seqlens=cu_seqlens,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.008)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'cu_seqlens', 'dtype'),
    [
        pytest.param(16, 1, 4, 128, None, torch.bfloat16, id='decode'),
        pytest.param(1, 400, 4, 64, [0, 15, 250, 400], torch.bfloat16, id='varlen'),
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    D: int,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, H, dtype=dtype, device=device).sigmoid()
    if cu_seqlens is not None:
        cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=device)

    kwargs = dict(q=q, k=k, v=v, beta=beta, scale=D ** -0.5, cu_seqlens=cu_seqlens)
    ref, ref_u, ref_ht = fused_recurrent_delta_rule_fwd(initial_state=h0.clone(), output_final_state=True, **kwargs)
    state = h0.clone()
    out = torch.empty_like(v)
    tri, tri_u, tri_ht = fused_recurrent_delta_rule_fwd(initial_state=state, inplace_final_state=True, out=out, **kwargs)

    assert tri.data_ptr() == out.data_ptr()
    assert tri_ht.data_ptr() == state.data_ptr()
    assert torch.equal(ref, tri)
    assert torch.equal(ref_u, tri_u)
    assert torch.equal(ref_ht, state)

    # Inference needs the output and state but no value residual.
    y, u, ht = fused_recurrent_delta_rule_fwd(initial_state=h0, output_final_state=True, save_u=False, **kwargs)
    assert u is None
    assert torch.equal(y, ref)
    assert torch.equal(ht, ref_ht)

    for enabled in (True, False):
        with torch.set_grad_enabled(enabled):
            x = q.detach().requires_grad_(not enabled)
            y, ht = fused_recurrent_delta_rule(
                x, k, v, beta, initial_state=h0, output_final_state=True, cu_seqlens=cu_seqlens,
            )
        assert torch.equal(y, ref)
        assert torch.equal(ht, ref_ht)
