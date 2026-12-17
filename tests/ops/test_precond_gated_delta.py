# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Tests for preconditioned gated delta rule kernel

import math
import os

import pytest
import torch
import torch.nn.functional as F

from fla.ops.atk import chunk_atk_fwd
from fla.ops.precond_gated_delta_rule import (
    chunk_precond_gated_delta_rule,
    fused_recurrent_precond_gated_delta_rule,
)
from fla.ops.precond_gated_delta_rule.fused_recurrent import fused_recurrent_precond_gated_delta_rule_fwd
from fla.ops.precond_gated_delta_rule.naive import naive_recurrent_precond_gated_delta_rule
from fla.utils import IS_NPU, assert_close, device


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend ATK path requires NPU')
def test_chunk_atk_fwd_small_feature_dim():
    torch.manual_seed(42)
    B, T, H, D = 1, 35, 1, 8
    x = 1.5
    eps = 1e-6
    k = torch.randn(B, T, H, D, dtype=torch.float32, device=device)
    beta = torch.rand(B, T, H, dtype=torch.float32, device=device)
    log_g = -torch.rand(B, T, H, dtype=torch.float32, device=device) * 0.1
    log_atk_scale = torch.zeros(H, dtype=torch.float32, device=device)

    actual_kp, actual_state = chunk_atk_fwd(
        k=k,
        beta=beta,
        log_g=log_g,
        output_final_state=True,
        x=x,
        eps=eps,
        log_atk_scale=log_atk_scale,
    )

    state = torch.zeros(B, H, D, dtype=torch.float32, device=device)
    expected_kp = []
    for t in range(T):
        state = log_g[:, t, :, None].exp() * state + beta[:, t, :, None] * k[:, t].square()
        r = torch.log(state + eps) - log_atk_scale[None, :, None]
        s = r / (1 + r.abs())
        expected_kp.append(k[:, t] * torch.exp(-math.log(x) * s))
    expected_kp = torch.stack(expected_kp, dim=1)

    assert_close('k_precond', expected_kp, actual_kp, 1e-5)
    assert_close('final_state', state, actual_state, 1e-5)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-gln{}-{}".format(*test))
        for test in [
            (1, 63, 1, 1, 64, 1, torch.float),
            (2, 500, 4, 4, 60, 1, torch.float),
            (2, 1000, 2, 8, 128, 0.1, torch.float),
            (3, 1024, 2, 2, 128, 1, torch.float),
            (4, 1024, 3, 3, 128, 10, torch.float),
            (4, 2048, 4, 4, 64, 1, torch.float),
            (2, 1024, 4, 4, 128, 0.1, torch.float16),
            (2, 1024, 4, 8, 128, 10, torch.float16),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    x = 1.5

    q = torch.randn(B, T, H, D, dtype=torch.float32)
    k = torch.randn(B, T, H, D, dtype=torch.float32)
    v = torch.randn(B, T, HV, D, dtype=dtype)
    # ATK preconditions the keys: all ATK-side tensors carry H (key) heads
    beta_atk = torch.rand(B, T, H, dtype=dtype).sigmoid()
    beta = torch.rand(B, T, HV, dtype=dtype).sigmoid()
    g_atk = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32)) / gate_logit_normalizer
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32)) / gate_logit_normalizer
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32)
    A0 = torch.zeros(B, H, D, dtype=torch.float32)

    log_atk_scale = torch.rand(H, dtype=torch.float32) - 1.0

    q, k, v, beta_atk, beta, g_atk, g, h0, A0, log_atk_scale = map(
        lambda t: t.to(device).requires_grad_(False),
        (q, k, v, beta_atk, beta, g_atk, g, h0, A0, log_atk_scale)
    )

    # Reference implementation: manually L2 normalize; the naive reference
    # applies the GVA repeat internally when HV > H
    ref, ref_ht, ref_at = naive_recurrent_precond_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1).to(dtype),
        k=F.normalize(k.clone(), p=2, dim=-1).to(dtype),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        x=x,
        log_atk_scale=log_atk_scale.clone(),
        initial_state=h0.clone(),
        initial_A_state=A0.clone(),
        output_final_state=True,
    )

    # Kernel implementation: L2 norm done inside kernel
    tri, tri_ht, _ = fused_recurrent_precond_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        initial_A_state=A0.clone(),
        use_qk_l2norm_in_kernel=True,
        output_final_state=True,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
    )

    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)

    state = h0.clone()
    out = torch.empty_like(v)
    o_out, ht_out, at_out = fused_recurrent_precond_gated_delta_rule_fwd(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        initial_state=state,
        initial_A_state=A0.clone(),
        scale=D ** -0.5,
        use_qk_l2norm_in_kernel=True,
        output_final_state=True,
        inplace_final_state=True,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
        out=out,
    )
    assert o_out.data_ptr() == out.data_ptr()
    assert ht_out.data_ptr() == state.data_ptr()
    assert_close('o_out', ref, o_out, 0.002)
    assert_close('ht_out', ref_ht, ht_out, 0.002)
    assert_close('at_out', ref_at, at_out, 0.002)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'gate_logit_normalizer', 'mask_p', 'use_qk_l2norm_in_kernel', 'dtype', 'V'),
    [
        pytest.param(
            *test, test[3],
            id="B{}-T{}-H{}-D{}-scale{}-gln{}-mask_p{}-qk_l2norm{}-{}".format(*test),
        )
        for test in [
            (2, 75, 4, 64, 1, 0.01, 0, False, torch.float16),
            (2, 500, 3, 60, 1, 1, 0, False, torch.float16),
            (2, 1000, 3, 64, 0.1, 1, 0.5, False, torch.float16),
            (3, 1024, 4, 100, 1, 0.1, 0, False, torch.float16),
            (4, 1024, 4, 128, 0.1, 1, 0, False, torch.float16),
            (4, 1024, 4, 128, 0.1, 1, 0, True, torch.float16),
            (2, 1500, 4, 128, 0.1, 10, 0, False, torch.float16),
            (4, 2048, 8, 64, 0.1, 1, 0, False, torch.float16),
            (1, 75, 1, 129, 0.1, 1, 0, False, torch.float16),
            (1, 33, 1, 256, 0.1, 1, 0, False, torch.float16),
            (1, 129, 1, 256, 0.1, 1, 0, False, torch.float16),
        ]
    ] + [
        pytest.param(2, 65, 2, 96, 0.1, 1, 0.5, True, torch.float32, 32, id="fp32-rectangular-tail"),
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    mask_p: float,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
    V: int,
):
    torch.manual_seed(42)
    x = 1.5

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, V, dtype=dtype)
    beta_atk = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    beta = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    g_atk = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32))
    g_atk = g_atk / gate_logit_normalizer
    g_atk = g_atk * (torch.rand_like(g_atk) > mask_p)
    g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32))
    g = g / gate_logit_normalizer
    g = g * (torch.rand_like(g) > mask_p)
    h0 = torch.zeros(B, H, D, V, dtype=torch.float32)

    log_atk_scale = torch.rand(H, dtype=torch.float32) - 1.0

    q, k, v, beta_atk, beta, g_atk, g, h0 = map(
        lambda t: t.to(device).requires_grad_(True),
        (q, k, v, beta_atk, beta, g_atk, g, h0)
    )
    log_atk_scale = log_atk_scale.to(device).requires_grad_(True)

    tri, tri_ht_h, _ = chunk_precond_gated_delta_rule(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        log_atk_scale=log_atk_scale.clone(),
        x=x,
    )

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht_h * dht).sum()).backward(retain_graph=True)

    tri_dq, tri_dk, tri_dv = q.grad, k.grad, v.grad
    tri_dbeta_atk, tri_dbeta = beta_atk.grad, beta.grad
    tri_dg_atk, tri_dg = g_atk.grad, g.grad
    tri_dh0 = h0.grad
    tri_d_log_atk_scale = log_atk_scale.grad

    q.grad = k.grad = v.grad = beta_atk.grad = beta.grad = None
    g_atk.grad = g.grad = h0.grad = None
    log_atk_scale.grad = None

    ref, ref_ht, _ = naive_recurrent_precond_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
    )

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)

    ref_dq, ref_dk, ref_dv = q.grad, k.grad, v.grad
    ref_dbeta_atk, ref_dbeta = beta_atk.grad, beta.grad
    ref_dg_atk, ref_dg = g_atk.grad, g.grad
    ref_dh0 = h0.grad
    ref_d_log_atk_scale = log_atk_scale.grad

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht_h, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('dbeta_atk', ref_dbeta_atk, tri_dbeta_atk, 0.02)
    assert_close('dg_atk', ref_dg_atk, tri_dg_atk, 0.02)
    assert_close('dbeta', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    assert_close('d_log_atk_scale', ref_d_log_atk_scale, tri_d_log_atk_scale, 0.02)


@pytest.mark.parametrize(
    ('H', 'D', 'mask_p', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, torch.float16, id=f"H{test[0]}-D{test[1]}-mask{test[2]}-seqs{len(test[3])-1}")
        for test in [
            (4, 60, 0, [0, 15]),
            (4, 64, 0, [0, 256, 500, 1000]),
            (4, 64, 0.5, [0, 256, 500, 1000]),
            (4, 100, 0, [0, 15, 100, 300, 1200, 2000]),
            (1, 129, 0, [0, 75, 110]),
            (1, 256, 0, [0, 75, 110]),
        ]
    ] + [
        pytest.param(4, 128, 0, cu_seqlens, dtype, id=f"packed-{layout}-{dtype}")
        for layout, cu_seqlens in [('aligned', [0, 64, 128]), ('segment-tails', [0, 63, 128])]
        for dtype in (torch.float16, torch.bfloat16)
    ],
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    x = 1.5

    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.rand((1, T, H, D), dtype=dtype)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.rand((1, T, H, D), dtype=dtype)
    beta_atk = torch.rand(1, T, H, dtype=dtype).sigmoid()
    beta = torch.rand(1, T, H, dtype=dtype).sigmoid()
    g_atk = F.logsigmoid(torch.rand(1, T, H, dtype=torch.float32)) * 0.5
    g_atk = g_atk * (torch.rand_like(g_atk) > mask_p)
    g = F.logsigmoid(torch.rand(1, T, H, dtype=torch.float32)) * 0.5
    g = g * (torch.rand_like(g) > mask_p)
    h0 = torch.zeros((N, H, D, D), dtype=torch.float32)

    log_atk_scale = torch.rand(H, dtype=torch.float32) - 1.0

    q, k, v, beta_atk, beta, g_atk, g, h0 = map(
        lambda t: t.to(device).requires_grad_(True),
        (q, k, v, beta_atk, beta, g_atk, g, h0)
    )
    log_atk_scale = log_atk_scale.to(device).requires_grad_(True)

    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    # Kernel forward
    tri, tri_ht_h, _ = chunk_precond_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
        log_atk_scale=log_atk_scale.clone(),
        x=x,
    )

    # Backward
    ((tri * do).sum() + (tri_ht_h * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv = q.grad, k.grad, v.grad
    tri_dbeta_atk, tri_dbeta = beta_atk.grad, beta.grad
    tri_dg_atk, tri_dg = g_atk.grad, g.grad
    tri_dh0 = h0.grad
    tri_d_log_atk_scale = log_atk_scale.grad

    # Clear gradients
    q.grad = k.grad = v.grad = beta_atk.grad = beta.grad = None
    g_atk.grad = g.grad = h0.grad = None
    log_atk_scale.grad = None

    # Reference: process each segment separately
    ref_list = []
    ref_ht_list = []
    for i in range(N):
        start, end = cu_seqlens[i], cu_seqlens[i + 1]
        ref_i, ref_ht_i, _ = naive_recurrent_precond_gated_delta_rule(
            q=q[:, start:end],
            k=k[:, start:end],
            v=v[:, start:end],
            g_atk=g_atk[:, start:end],
            g=g[:, start:end],
            beta_atk=beta_atk[:, start:end],
            beta=beta[:, start:end],
            x=x,
            log_atk_scale=log_atk_scale.clone(),
            initial_state=h0[i],
            output_final_state=True,
        )
        ref_list.append(ref_i)
        ref_ht_list.append(ref_ht_i)

    ref = torch.cat(ref_list, 1)
    ref_ht = torch.cat(ref_ht_list, 0)

    # Reference backward
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv = q.grad, k.grad, v.grad
    ref_dbeta_atk, ref_dbeta = beta_atk.grad, beta.grad
    ref_dg_atk, ref_dg = g_atk.grad, g.grad
    ref_dh0 = h0.grad
    ref_d_log_atk_scale = log_atk_scale.grad

    # Assertions
    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht_h, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.007)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.007)
    assert_close('dbeta_atk', ref_dbeta_atk, tri_dbeta_atk, 0.015)
    assert_close('dg_atk', ref_dg_atk, tri_dg_atk, 0.015)
    assert_close('dbeta', ref_dbeta, tri_dbeta, 0.015)
    assert_close('dg', ref_dg, tri_dg, 0.015)
    assert_close('dh0', ref_dh0, tri_dh0, 0.007)
    assert_close('d_log_atk_scale', ref_d_log_atk_scale, tri_d_log_atk_scale, 0.02)


@pytest.mark.parametrize(
    ('H', 'D', 'mask_p', 'cu_seqlens', 'dtype'),
    [pytest.param(*test, id=f"H{test[0]}-D{test[1]}-mask{test[2]}-seqs{len(test[3]) - 1}-{test[4]}")
     for test in [
         (4, 60, 0, [0, 8192], torch.float16),
         (4, 60, 0, [0, 15], torch.float16),
         (4, 64, 0, [0, 256, 500, 1000], torch.float16),
         (4, 64, 0.5, [0, 256, 500, 1000], torch.float16),
         (4, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.float16),
    ]],
)
@torch.inference_mode()
def test_chunk_varlen_prefill(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    x = 1.5

    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.randn((1, T, H, D), dtype=dtype).to(device)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype).to(device)
    v = torch.randn((1, T, H, D), dtype=dtype).to(device)
    beta_atk = torch.rand(1, T, H, dtype=dtype).sigmoid().to(device)
    beta = torch.rand(1, T, H, dtype=dtype).sigmoid().to(device)
    g_atk = F.logsigmoid(torch.rand(1, T, H, dtype=torch.float32)).to(device) * 0.5
    g_atk = g_atk * (torch.rand_like(g_atk) > mask_p)
    g = F.logsigmoid(torch.rand(1, T, H, dtype=torch.float32)).to(device) * 0.5
    g = g * (torch.rand_like(g) > mask_p)
    h0 = torch.randn((N, H, D, D), dtype=torch.float32).to(device)
    log_atk_scale = (torch.rand(H, dtype=torch.float32) - 1.0).to(device)

    tri, tri_ht, _ = chunk_precond_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
        log_atk_scale=log_atk_scale.clone(),
        x=x,
    )

    ref_list = []
    ref_ht_list = []
    for i in range(N):
        start, end = cu_seqlens[i], cu_seqlens[i + 1]
        ref_i, ref_ht_i, _ = naive_recurrent_precond_gated_delta_rule(
            q=q[:, start:end],
            k=k[:, start:end],
            v=v[:, start:end],
            g_atk=g_atk[:, start:end],
            g=g[:, start:end],
            beta_atk=beta_atk[:, start:end],
            beta=beta[:, start:end],
            x=x,
            log_atk_scale=log_atk_scale.clone(),
            initial_state=h0[i],
            output_final_state=True,
        )
        ref_list.append(ref_i)
        ref_ht_list.append(ref_ht_i)

    ref = torch.cat(ref_list, 1)
    ref_ht = torch.cat(ref_ht_list, 0)

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'gate_logit_normalizer', 'dtype'),
    [pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-gln{}-{}".format(*test))
     for test in [
         (1, 63, 1, 64, 1, 1, torch.float16),
         (2, 500, 3, 60, 1, 1, torch.float16),
         (3, 1024, 4, 128, 0.1, 1, torch.float16),
         (4, 2048, 8, 64, 0.1, 1, torch.float16),
    ]],
)
def test_chunk_transpose_state(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    x = 1.5

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    beta_atk = torch.rand(B, T, H, dtype=dtype).sigmoid()
    beta = torch.rand(B, T, H, dtype=dtype).sigmoid()
    g_atk = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32)) / gate_logit_normalizer
    g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32)) / gate_logit_normalizer
    log_atk_scale = torch.rand(H, dtype=torch.float32) - 1.0
    # Non-zero initial state to exercise the transpose load path
    h0_kv = torch.randn(B, H, D, D, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()

    q, k, v, beta_atk, beta, g_atk, g, log_atk_scale, h0_kv, h0_vk = map(
        lambda t: t.to(device).requires_grad_(True),
        (q, k, v, beta_atk, beta, g_atk, g, log_atk_scale, h0_kv, h0_vk)
    )

    do = torch.randn_like(v)
    dht_vk = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    dht_kv = dht_vk.transpose(-1, -2).contiguous()

    # transposed layout
    tri, tri_ht, _ = chunk_precond_gated_delta_rule(
        q=q.clone(), k=k.clone(), v=v.clone(),
        g_atk=g_atk.clone(), g=g.clone(),
        beta_atk=beta_atk.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        log_atk_scale=log_atk_scale.clone(),
        x=x,
        transpose_state_layout=True,
    )
    ((tri * do).sum() + (tri_ht * dht_vk).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv = q.grad, k.grad, v.grad
    tri_dbeta_atk, tri_dbeta = beta_atk.grad, beta.grad
    tri_dg_atk, tri_dg = g_atk.grad, g.grad
    tri_d_log_atk_scale = log_atk_scale.grad
    tri_dh0 = h0_vk.grad
    q.grad = k.grad = v.grad = beta_atk.grad = beta.grad = None
    g_atk.grad = g.grad = log_atk_scale.grad = h0_vk.grad = None

    # standard layout (reference)
    ref, ref_ht, _ = chunk_precond_gated_delta_rule(
        q=q.clone(), k=k.clone(), v=v.clone(),
        g_atk=g_atk.clone(), g=g.clone(),
        beta_atk=beta_atk.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        log_atk_scale=log_atk_scale.clone(),
        x=x,
        transpose_state_layout=False,
    )
    ((ref * do).sum() + (ref_ht * dht_kv).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv = q.grad, k.grad, v.grad
    ref_dbeta_atk, ref_dbeta = beta_atk.grad, beta.grad
    ref_dg_atk, ref_dg = g_atk.grad, g.grad
    ref_d_log_atk_scale = log_atk_scale.grad
    ref_dh0 = h0_kv.grad

    # Tolerance is 1e-3 rather than 1e-4 (upstream GDN uses 1e-4). The transposed and
    # non-transposed code paths exercise different tile orderings in the chunk backward,
    # and fp16 accumulation in the ATK-extended reductions amplifies tiny per-tile rounding
    # differences that upstream GDN's simpler backward avoids. Observed worst ratios under
    # 1e-4 are ~6.6e-4 (dh0) and ~2e-4 (dg); 1e-3 gives headroom.
    assert_close('o', ref, tri, 1e-3)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-3)
    assert_close('dq', ref_dq, tri_dq, 1e-3)
    assert_close('dk', ref_dk, tri_dk, 1e-3)
    assert_close('dv', ref_dv, tri_dv, 1e-3)
    assert_close('dbeta_atk', ref_dbeta_atk, tri_dbeta_atk, 1e-3)
    assert_close('dbeta', ref_dbeta, tri_dbeta, 1e-3)
    assert_close('dg_atk', ref_dg_atk, tri_dg_atk, 1e-3)
    assert_close('dg', ref_dg, tri_dg, 1e-3)
    assert_close('d_log_atk_scale', ref_d_log_atk_scale, tri_d_log_atk_scale, 1e-3)
    assert_close('dh0', ref_dh0, tri_dh0.transpose(-1, -2), 1e-3)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'gate_logit_normalizer', 'dtype'),
    [pytest.param(*test, id="B{}-T{}-H{}-D{}-gln{}-{}".format(*test))
     for test in [
         (1, 63, 1, 64, 1, torch.float32),
         (2, 500, 4, 60, 1, torch.float32),
         (2, 1000, 2, 128, 0.1, torch.float32),
         (3, 1024, 2, 128, 1, torch.float32),
    ]],
)
def test_fused_recurrent_transpose_state(
    B: int,
    T: int,
    H: int,
    D: int,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    x = 1.5

    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    beta_atk = torch.rand(B, T, H, dtype=dtype).sigmoid()
    beta = torch.rand(B, T, H, dtype=dtype).sigmoid()
    g_atk = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32)) / gate_logit_normalizer
    g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32)) / gate_logit_normalizer
    log_atk_scale = torch.rand(H, dtype=torch.float32) - 1.0
    h0_kv = torch.randn(B, H, D, D, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    A0 = torch.zeros(B, H, D, dtype=torch.float32)

    q, k, v, beta_atk, beta, g_atk, g, log_atk_scale, h0_kv, h0_vk, A0 = map(
        lambda t: t.to(device).requires_grad_(False),
        (q, k, v, beta_atk, beta, g_atk, g, log_atk_scale, h0_kv, h0_vk, A0)
    )

    ref, ref_ht, _ = fused_recurrent_precond_gated_delta_rule(
        q=q.clone(), k=k.clone(), v=v.clone(),
        g_atk=g_atk.clone(), g=g.clone(),
        beta_atk=beta_atk.clone(), beta=beta.clone(),
        initial_state=h0_kv.clone(),
        initial_A_state=A0.clone(),
        output_final_state=True,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
        transpose_state_layout=False,
    )

    tri, tri_ht, _ = fused_recurrent_precond_gated_delta_rule(
        q=q.clone(), k=k.clone(), v=v.clone(),
        g_atk=g_atk.clone(), g=g.clone(),
        beta_atk=beta_atk.clone(), beta=beta.clone(),
        initial_state=h0_vk.clone(),
        initial_A_state=A0.clone(),
        output_final_state=True,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
        transpose_state_layout=True,
    )

    assert_close('o', ref, tri, 1e-4)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-4)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-{}".format(*test))
        for test in [
            (2, 500, 2, 4, 64, torch.float16),
            (2, 1024, 2, 8, 128, torch.float16),
            (3, 1000, 4, 8, 100, torch.float16),
        ]
    ],
)
def test_chunk_gva(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    dtype: torch.dtype,
):
    """GVA (HV > H): chunk kernel against the naive reference, forward and backward."""
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    x = 1.5
    scale = D ** -0.5

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, HV, D, dtype=dtype)
    # ATK preconditions the keys: all ATK-side tensors carry H (key) heads
    beta_atk = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    beta = torch.rand(B, T, HV, dtype=torch.float).sigmoid()
    g_atk = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32))
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    h0 = torch.zeros(B, HV, D, D, dtype=torch.float32)
    log_atk_scale = torch.rand(H, dtype=torch.float32) - 1.0

    q, k, v, beta_atk, beta, g_atk, g, h0, log_atk_scale = map(
        lambda t: t.to(device).requires_grad_(True),
        (q, k, v, beta_atk, beta, g_atk, g, h0, log_atk_scale)
    )

    tri, tri_ht, _ = chunk_precond_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
    )

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)

    tri_dq, tri_dk, tri_dv = q.grad, k.grad, v.grad
    tri_dbeta_atk, tri_dbeta = beta_atk.grad, beta.grad
    tri_dg_atk, tri_dg = g_atk.grad, g.grad
    tri_dh0 = h0.grad
    tri_d_log_atk_scale = log_atk_scale.grad

    q.grad = k.grad = v.grad = beta_atk.grad = beta.grad = None
    g_atk.grad = g.grad = h0.grad = None
    log_atk_scale.grad = None

    # the naive reference applies the GVA repeat internally when HV > H
    ref, ref_ht, _ = naive_recurrent_precond_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
    )

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', q.grad, tri_dq, 0.008)
    assert_close('dk', k.grad, tri_dk, 0.008)
    assert_close('dv', v.grad, tri_dv, 0.008)
    assert_close('dbeta_atk', beta_atk.grad, tri_dbeta_atk, 0.02)
    assert_close('dg_atk', g_atk.grad, tri_dg_atk, 0.02)
    assert_close('dbeta', beta.grad, tri_dbeta, 0.02)
    assert_close('dg', g.grad, tri_dg, 0.02)
    assert_close('dh0', h0.grad, tri_dh0, 0.008)
    assert_close('d_log_atk_scale', log_atk_scale.grad, tri_d_log_atk_scale, 0.02)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 500, 3, 64, torch.float16),
            (2, 1024, 4, 128, torch.float16),
        ]
    ],
)
def test_chunk_A_state(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    """End-to-end A-state: nonzero initial_A_state, the returned `at` is asserted,
    and the gradient flowing in through `at` (dat) is checked against the naive
    reference together with `dh0_atk`."""
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    x = 1.5
    scale = D ** -0.5

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    beta_atk = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    beta = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    g_atk = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32))
    g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32))
    h0 = torch.zeros(B, H, D, D, dtype=torch.float32)
    A0 = torch.rand(B, H, D, dtype=torch.float32)
    log_atk_scale = torch.rand(H, dtype=torch.float32) - 1.0

    q, k, v, beta_atk, beta, g_atk, g, h0, A0, log_atk_scale = map(
        lambda t: t.to(device).requires_grad_(True),
        (q, k, v, beta_atk, beta, g_atk, g, h0, A0, log_atk_scale)
    )

    tri, tri_ht, tri_at = chunk_precond_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        initial_A_state=A0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
    )

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    dat = torch.randn(B, H, D, dtype=torch.float32, device=device)
    ((tri * do).sum() + (tri_ht * dht).sum() + (tri_at.float() * dat).sum()).backward(retain_graph=True)

    tri_dq, tri_dk, tri_dv = q.grad, k.grad, v.grad
    tri_dbeta_atk, tri_dg_atk = beta_atk.grad, g_atk.grad
    tri_dh0, tri_dA0 = h0.grad, A0.grad
    tri_d_log_atk_scale = log_atk_scale.grad

    q.grad = k.grad = v.grad = beta_atk.grad = beta.grad = None
    g_atk.grad = g.grad = h0.grad = A0.grad = None
    log_atk_scale.grad = None

    ref, ref_ht, ref_at = naive_recurrent_precond_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g_atk=g_atk.clone(),
        g=g.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
        initial_state=h0.clone(),
        initial_A_state=A0.clone(),
        output_final_state=True,
    )

    ((ref * do).sum() + (ref_ht * dht).sum() + (ref_at.float() * dat).sum()).backward(retain_graph=True)

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert tri_at.dtype == torch.float32
    assert_close('at', ref_at, tri_at, 0.005)
    assert_close('dq', q.grad, tri_dq, 0.008)
    assert_close('dk', k.grad, tri_dk, 0.008)
    assert_close('dv', v.grad, tri_dv, 0.008)
    assert_close('dbeta_atk', beta_atk.grad, tri_dbeta_atk, 0.02)
    assert_close('dg_atk', g_atk.grad, tri_dg_atk, 0.02)
    assert_close('dh0', h0.grad, tri_dh0, 0.008)
    assert_close('dh0_atk', A0.grad, tri_dA0, 0.02)
    assert_close('d_log_atk_scale', log_atk_scale.grad, tri_d_log_atk_scale, 0.02)


@pytest.mark.parametrize('with_initial_A_state', [True, False], ids=['initial_A_state', 'no_initial_A_state'])
def test_chunk_varlen_empty_A_state(with_initial_A_state: bool):
    torch.manual_seed(42)
    H, D = 1, 16
    cu_seqlens = [0, 0, 3, 3, 5, 5]
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.rand(1, T, H, D, dtype=torch.float16)
    k = torch.rand(1, T, H, D, dtype=torch.float16)
    v = torch.rand(1, T, H, D, dtype=torch.float16)
    g_atk = F.logsigmoid(torch.randn(1, T, H, dtype=torch.float32))
    g = F.logsigmoid(torch.randn(1, T, H, dtype=torch.float32))
    beta_atk = torch.rand(1, T, H, dtype=torch.float32).sigmoid()
    beta = torch.rand(1, T, H, dtype=torch.float32).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=torch.float32)
    A0 = torch.rand(N, H, D, dtype=torch.float32) if with_initial_A_state else None
    log_atk_scale = torch.rand(H, dtype=torch.float32) - 1.0
    q, k, v, g_atk, g, beta_atk, beta, h0, log_atk_scale = tuple(
        t.to(device).requires_grad_(True)
        for t in (q, k, v, g_atk, g, beta_atk, beta, h0, log_atk_scale)
    )
    if A0 is not None:
        A0 = A0.to(device).requires_grad_(True)
    inputs = (q, k, v, g_atk, g, beta_atk, beta, h0, log_atk_scale)
    if A0 is not None:
        inputs = (*inputs[:-1], A0, inputs[-1])

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    dat = torch.randn(N, H, D, dtype=torch.float32, device=device)
    tri, tri_ht, tri_at = chunk_precond_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g_atk=g_atk,
        g=g,
        beta_atk=beta_atk,
        beta=beta,
        initial_state=h0,
        initial_A_state=A0,
        output_final_state=True,
        cu_seqlens=torch.tensor(cu_seqlens, device=device),
        x=1.5,
        log_atk_scale=log_atk_scale,
    )
    tri_grads = torch.autograd.grad(
        (tri * do).sum() + (tri_ht * dht).sum() + (tri_at.float() * dat).sum(),
        inputs,
    )

    refs, refs_ht, refs_at = [], [], []
    for i, (bos, eos) in enumerate(zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True)):
        ref_i, ref_ht_i, ref_at_i = naive_recurrent_precond_gated_delta_rule(
            q=q[:, bos:eos],
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            g_atk=g_atk[:, bos:eos],
            g=g[:, bos:eos],
            beta_atk=beta_atk[:, bos:eos],
            beta=beta[:, bos:eos],
            initial_state=h0[i:i + 1],
            initial_A_state=None if A0 is None else A0[i:i + 1],
            output_final_state=True,
            x=1.5,
            log_atk_scale=log_atk_scale,
        )
        refs.append(ref_i)
        refs_ht.append(ref_ht_i)
        refs_at.append(ref_at_i)
    ref = torch.cat(refs, dim=1)
    ref_ht = torch.cat(refs_ht)
    ref_at = torch.cat(refs_at)
    ref_grads = torch.autograd.grad(
        (ref * do).sum() + (ref_ht * dht).sum() + (ref_at * dat).sum(),
        inputs,
    )

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert tri_at.dtype == torch.float32
    assert_close('at', ref_at, tri_at, 0.005)
    names = ('dq', 'dk', 'dv', 'dg_atk', 'dg', 'dbeta_atk', 'dbeta', 'dh0')
    if with_initial_A_state:
        names += ('dh0_atk',)
    names += ('d_log_atk_scale',)
    for name, ref_grad, tri_grad in zip(names, ref_grads, tri_grads, strict=True):
        tolerance = 0.008 if name in ('dq', 'dk', 'dv', 'dh0') else 0.02
        assert_close(name, ref_grad, tri_grad, tolerance)


@pytest.mark.parametrize('with_initial_A_state', [True, False], ids=['initial_A_state', 'no_initial_A_state'])
def test_chunk_varlen_all_empty_A_state(with_initial_A_state: bool):
    """A packing of only empty sequences has no chunk; each sequence keeps the state it came in with."""
    torch.manual_seed(42)
    H, D = 1, 16
    cu_seqlens = [0, 0, 0]
    N = len(cu_seqlens) - 1

    q = torch.rand(1, 0, H, D, dtype=torch.float16, device=device)
    k = torch.rand(1, 0, H, D, dtype=torch.float16, device=device)
    v = torch.rand(1, 0, H, D, dtype=torch.float16, device=device)
    g_atk = torch.rand(1, 0, H, dtype=torch.float32, device=device)
    g = torch.rand(1, 0, H, dtype=torch.float32, device=device)
    beta_atk = torch.rand(1, 0, H, dtype=torch.float32, device=device)
    beta = torch.rand(1, 0, H, dtype=torch.float32, device=device)
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=device)
    A0 = torch.rand(N, H, D, dtype=torch.float32, device=device) if with_initial_A_state else None

    tri, tri_ht, tri_at = chunk_precond_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g_atk=g_atk,
        g=g,
        beta_atk=beta_atk,
        beta=beta,
        initial_state=h0,
        initial_A_state=A0,
        output_final_state=True,
        cu_seqlens=torch.tensor(cu_seqlens, device=device),
        x=1.5,
        log_atk_scale=torch.rand(H, dtype=torch.float32, device=device) - 1.0,
    )

    assert tri.shape == v.shape
    assert torch.equal(tri_ht, h0)
    assert tri_at.dtype == torch.float32
    assert torch.equal(tri_at, A0 if with_initial_A_state else torch.zeros(N, H, D, device=device))


def test_fused_recurrent_default_beta_gva():
    """`beta=None` must default to ones over the HV value heads; sizing it from
    q ([B, T, H]) makes the kernel read out of bounds under GVA (HV > H)."""
    torch.manual_seed(42)
    B, T, H, HV, D = 2, 64, 2, 4, 64
    q = torch.randn(B, T, H, D, dtype=torch.float32, device=device)
    k = torch.randn(B, T, H, D, dtype=torch.float32, device=device)
    v = torch.randn(B, T, HV, D, dtype=torch.float32, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device))
    g_atk = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float32, device=device))
    beta_atk = torch.rand(B, T, H, dtype=torch.float32, device=device).sigmoid()
    log_atk_scale = torch.rand(H, dtype=torch.float32, device=device) - 1.0
    kwargs = dict(q=q, k=k, v=v, g=g, g_atk=g_atk, beta_atk=beta_atk, log_atk_scale=log_atk_scale, output_final_state=True)

    o_default, ht_default, _ = fused_recurrent_precond_gated_delta_rule(beta=None, **kwargs)
    o_ones, ht_ones, _ = fused_recurrent_precond_gated_delta_rule(
        beta=torch.ones(B, T, HV, dtype=torch.float32, device=device), **kwargs,
    )
    assert torch.equal(o_default, o_ones)
    assert torch.equal(ht_default, ht_ones)


@pytest.mark.parametrize(
    ('T', 'resets'),
    [
        pytest.param(130, (20,), id='mid-chunk-inf'),
        pytest.param(130, (64,), id='chunk-boundary-inf'),
        pytest.param(256, (3, 10, 11, 63, 64, 200), id='multiple-inf'),
    ],
)
def test_chunk_gate_reset(T: int, resets: tuple[int, ...]):
    torch.manual_seed(42)
    B, H, D = 2, 2, 64
    dtype = torch.float16
    q = torch.rand(B, T, H, D, dtype=dtype, device=device).requires_grad_(True)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device).requires_grad_(True)
    v = torch.rand(B, T, H, D, dtype=dtype, device=device).requires_grad_(True)
    beta_atk = torch.rand(B, T, H, dtype=torch.float, device=device).sigmoid().requires_grad_(True)
    beta = torch.rand(B, T, H, dtype=torch.float, device=device).sigmoid().requires_grad_(True)
    g_atk = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32, device=device))
    g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32, device=device))
    # a log gate of -inf resets the state; the naive recurrence handles it exactly
    g[:, list(resets)] = float('-inf')
    g.requires_grad_(True)
    h0 = torch.randn(B, H, D, D, dtype=torch.float32, device=device).requires_grad_(True)
    do, dht = torch.randn_like(v), torch.randn_like(h0)

    non_gate_inputs = (q, k, v, beta_atk, beta, h0)
    tri, tri_ht, _ = chunk_precond_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g_atk=g_atk,
        g=g,
        beta_atk=beta_atk,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
    )
    tri_grads = torch.autograd.grad((tri * do).sum() + (tri_ht * dht).sum(), non_gate_inputs + (g,))

    ref, ref_ht, _ = naive_recurrent_precond_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g_atk=g_atk,
        g=g,
        beta_atk=beta_atk,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
    )
    ref_grads = torch.autograd.grad((ref * do).sum() + (ref_ht * dht).sum(), non_gate_inputs)

    assert torch.isfinite(tri).all()
    assert_close('o', ref, tri, 0.005)
    assert torch.isfinite(tri_ht).all()
    assert_close('ht', ref_ht, tri_ht, 0.005)
    for name, ref_grad, tri_grad, tol in zip(
        ('dq', 'dk', 'dv', 'dbeta_atk', 'dbeta', 'dh0'),
        ref_grads,
        tri_grads[:-1],
        (0.008, 0.008, 0.008, 0.02, 0.02, 0.008),
        strict=True,
    ):
        assert torch.isfinite(tri_grad).all(), name
        assert_close(name, ref_grad, tri_grad, tol)
    assert torch.isfinite(tri_grads[-1]).all()
