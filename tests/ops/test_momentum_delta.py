# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from fla.ops.delta_rule import chunk_delta_rule, fused_recurrent_delta_rule
from fla.ops.momentum_delta_rule import (
    chunk_momentum_delta_rule,
    chunk_momentum_delta_rule_ref,
    fused_recurrent_momentum_delta_rule,
    recurrent_momentum_delta_rule_ref,
)
from fla.utils import assert_close, device, device_platform, get_err_ratio


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'use_qk_l2norm_in_kernel', 'dtype'),
    [
        (1, 63, 1, 64, False, torch.bfloat16),
        (2, 100, 4, 60, False, torch.bfloat16),
        (2, 1000, 3, 128, False, torch.bfloat16),
        (2, 1024, 4, 128, True, torch.bfloat16),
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
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    q, k, v, beta, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, h0))
    do = torch.rand_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        beta=beta.clone(),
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
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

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
        cu_seqlens=cu_seqlens_t,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = h0.grad = None

    tri, tri_ht = chunk_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        output_final_state=True,
        initial_state=h0.clone(),
        cu_seqlens=cu_seqlens_t,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.008)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk_initial_state_grad_count():
    """Backward must return dh0 in the initial_state slot, not in output_final_state."""
    torch.manual_seed(0)
    B, T, H, D = 2, 64, 2, 32
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype, device=device, requires_grad=True)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device, requires_grad=True)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device, requires_grad=True)
    beta = torch.rand(B, T, H, dtype=dtype, device=device).sigmoid().requires_grad_(True)
    h0 = torch.randn(B, H, D, D, dtype=torch.float32, device=device, requires_grad=True)

    o, ht = chunk_delta_rule(q, k, v, beta, initial_state=h0, output_final_state=True)
    assert ht is not None
    assert ht.shape == h0.shape
    (o.sum() + ht.sum()).backward()
    assert h0.grad is not None
    assert torch.isfinite(h0.grad).all()
    assert q.grad is not None and torch.isfinite(q.grad).all()

    # Without initial_state, dh0 should be None and not crash
    q2 = torch.randn(B, T, H, D, dtype=dtype, device=device, requires_grad=True)
    k2 = torch.randn(B, T, H, D, dtype=dtype, device=device, requires_grad=True)
    v2 = torch.randn(B, T, H, D, dtype=dtype, device=device, requires_grad=True)
    beta2 = torch.rand(B, T, H, dtype=dtype, device=device).sigmoid().requires_grad_(True)
    o2, ht2 = chunk_delta_rule(q2, k2, v2, beta2, initial_state=None, output_final_state=False)
    assert ht2 is None
    o2.sum().backward()
    assert q2.grad is not None


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'chunk_size', 'use_qk_l2norm_in_kernel', 'use_p_times_alpha'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-CS{}-l2{}-pa{}".format(*test))
        for test in [
            (2, 33, 2, 8, 6, 16, False, False),
            (2, 33, 2, 128, 128, 16, False, False),
            (2, 33, 2, 320, 128, 16, False, False),
            (2, 200, 2, 128, 128, 64, False, False),
            (2, 200, 2, 256, 128, 64, True, True),
        ]
    ],
)
@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
def test_full_momentum_chunk_recurrent_backward_parity(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    chunk_size: int,
    use_qk_l2norm_in_kernel: bool,
    use_p_times_alpha: bool,
):
    torch.manual_seed(3)
    dtype = torch.bfloat16
    values = [
        torch.randn(B, T, H, K, dtype=dtype, device=device),
        F.normalize(torch.randn(B, T, H, K, dtype=dtype, device=device), dim=-1),
        torch.randn(B, T, H, V, dtype=dtype, device=device),
        F.normalize(torch.randn(B, T, H, K, dtype=dtype, device=device), dim=-1),
        -0.1 * F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=device)),
        -0.1 * F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=device)),
        torch.rand(B, T, H, dtype=dtype, device=device),
        torch.rand(B, T, H, dtype=dtype, device=device) + 0.5,
        torch.randn(B, H, K, V, dtype=torch.float32, device=device),
        torch.randn(B, H, K, V, dtype=torch.float32, device=device),
    ]
    do = torch.randn(B, T, H, V, dtype=dtype, device=device)
    dst = torch.randn(B, H, K, V, dtype=torch.float32, device=device)
    dmt = torch.randn(B, H, K, V, dtype=torch.float32, device=device)

    def run(op, reference=False):
        xs = [x.detach().clone().requires_grad_(True) for x in values]
        if reference:
            q, k, p = xs[0], xs[1], xs[3]
            if use_qk_l2norm_in_kernel:
                q, k, p = (F.normalize(x.float(), dim=-1).to(dtype) for x in (q, k, p))
            if use_p_times_alpha:
                p = p * xs[4].exp().unsqueeze(-1)
            o, state = op(q=q, k=k, v=xs[2], p=p, log_alpha=xs[4], log_mu=xs[5], beta=xs[6], eta=xs[7],
                          initial_S=xs[8], initial_M=xs[9], output_final_state=True, scale=K ** -0.5)
        else:
            op_kwargs = dict(q=xs[0], k=xs[1], v=xs[2], p=xs[3], log_alpha=xs[4], log_mu=xs[5], beta=xs[6], eta=xs[7],
                             initial_state=torch.stack(xs[8:10]), output_final_state=True,
                             use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                             use_p_times_alpha=use_p_times_alpha)
            if op is chunk_momentum_delta_rule:
                op_kwargs['chunk_size'] = chunk_size
            o, state = op(**op_kwargs)
        loss = (o * do).sum() + (state[0] * dst).sum() + (state[1] * dmt).sum()
        loss.backward()
        return o, state, [x.grad for x in xs]

    chunk = run(chunk_momentum_delta_rule)
    recurrent = run(fused_recurrent_momentum_delta_rule)
    reference = run(recurrent_momentum_delta_rule_ref, reference=True)
    assert_close('recurrent reference output', recurrent[0], reference[0], 0.01)
    assert_close('recurrent reference state', recurrent[1], reference[1], 0.01)
    for name, grad_a, grad_b in zip(
        ('q', 'k', 'v', 'p', 'log_alpha', 'log_mu', 'beta', 'eta', 'S0', 'M0'), recurrent[2], reference[2],
    ):
        assert_close(f'recurrent reference {name}', grad_a, grad_b, 0.02)
    assert_close('o', recurrent[0], chunk[0], 0.01)
    assert_close('state', recurrent[1], chunk[1], 0.01)
    for name, grad_a, grad_b in zip(
        ('q', 'k', 'v', 'p', 'log_alpha', 'log_mu', 'beta', 'eta', 'S0', 'M0'), recurrent[2], chunk[2],
    ):
        assert_close(name, grad_a, grad_b, 0.02)


@pytest.mark.skipif(device_platform == 'intel', reason='Intel Triton Failure')
def test_full_momentum_chunk_strong_decay_finiteness():
    """Sustained min_log_mu=-2 across a full 64-token chunk must stay finite.
    """
    torch.manual_seed(0)
    B, T, H, K, V = 2, 128, 2, 128, 128
    dtype = torch.bfloat16
    q = F.normalize(torch.randn(B, T, H, K, dtype=dtype, device=device), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, dtype=dtype, device=device), dim=-1)
    p = F.normalize(torch.randn(B, T, H, K, dtype=dtype, device=device), dim=-1)
    v = torch.randn(B, T, H, V, dtype=dtype, device=device)
    log_alpha = -0.1 * F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=device))
    log_mu = torch.full((B, T, H), -2.0, dtype=torch.float32, device=device)
    beta = torch.rand(B, T, H, dtype=dtype, device=device)
    S0 = torch.randn(B, H, K, V, dtype=torch.float32, device=device)
    M0 = torch.randn(B, H, K, V, dtype=torch.float32, device=device)
    named = dict(q=q, k=k, v=v, p=p, log_alpha=log_alpha, log_mu=log_mu, beta=beta, S0=S0, M0=M0)
    for x in named.values():
        x.requires_grad_(True)

    o, (S, M) = chunk_momentum_delta_rule(
        q=q, k=k, v=v, p=p, log_alpha=log_alpha, log_mu=log_mu, beta=beta,
        initial_state=(S0, M0), output_final_state=True, chunk_size=64,
    )
    for name, x in (('o', o), ('S', S), ('M', M)):
        assert torch.isfinite(x).all(), f'{name} is not finite'
    (o.sum() + S.sum() + M.sum()).backward()
    for name, x in named.items():
        assert x.grad is not None and torch.isfinite(x.grad).all(), f'd{name} is not finite'


@pytest.mark.parametrize('mu', [0.8, 0.135, None])
def test_full_momentum_chunk_ref_decaying_gates(mu):
    torch.manual_seed(0)
    B, T, H, D = 2, 128, 2, 16
    q, k, v, p = torch.randn(4, B, T, H, D, device=device)
    k, p = F.normalize(k, dim=-1), F.normalize(p, dim=-1)
    g = torch.randn(2, B, T, H, device=device)
    # mu=None: per-token gates from the issue; 0.135 is the layer's log_mu=-2 floor
    log_alpha = -0.1 * F.softplus(g[0]) if mu is None else torch.full_like(g[0], math.log(0.99))
    log_mu = (-F.softplus(g[1])).clamp_min(-2) if mu is None else torch.full_like(g[1], math.log(mu))
    beta = torch.rand(B, T, H, device=device)
    beta[:, ::7] = 0
    inputs = dict(q=q, k=k, v=v, p=p, log_alpha=log_alpha, log_mu=log_mu, beta=beta, eta=torch.ones_like(beta))
    S0, M0, dS, dM = torch.randn(4, B, H, D, D, device=device)
    do = torch.randn_like(v)

    def run(op, **kwargs):
        xs = {n: x.clone().requires_grad_() for n, x in inputs.items()}
        o, (S, M) = op(**xs, initial_S=S0, initial_M=M0, output_final_state=True, **kwargs)
        ((o * do).sum() + (S * dS).sum() + (M * dM).sum()).backward()
        return {'o': o, 'S': S, 'M': M, **{f'd{n}': x.grad for n, x in xs.items()}}

    ref, tri = run(recurrent_momentum_delta_rule_ref), run(chunk_momentum_delta_rule_ref, chunk_size=64)
    for name in ref:
        assert get_err_ratio(ref[name], tri[name]) < 1e-4, name


@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_qk_l2norm_wiring():
    """Default qk_norm='l2' must normalize; kernel l2 should match eager parity."""
    torch.manual_seed(2)
    B, T, H, D = 2, 64, 2, 32
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, H, dtype=dtype, device=device).sigmoid()

    # Eager normalized vs kernel l2 - compare outputs
    q_eager = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    k_eager = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    o_eager, _ = chunk_delta_rule(
        q_eager.clone().requires_grad_(True),
        k_eager.clone().requires_grad_(True),
        v.clone().requires_grad_(True),
        beta.clone().requires_grad_(True),
        use_qk_l2norm_in_kernel=False,
    )
    q_kern = q.clone().requires_grad_(True)
    k_kern = k.clone().requires_grad_(True)
    v_k = v.clone().requires_grad_(True)
    beta_k = beta.clone().requires_grad_(True)
    o_kern, _ = chunk_delta_rule(q_kern, k_kern, v_k, beta_k, use_qk_l2norm_in_kernel=True)
    assert_close('o_l2', o_eager, o_kern, 0.005)

    # Also check that the l2 path actually does work (grad finite) and
    # that enabling l2 changes the output vs no-l2 (catches silently no-op)
    o_no_l2, _ = chunk_delta_rule(
        q.clone().requires_grad_(True),
        k.clone().requires_grad_(True),
        v.clone().requires_grad_(True),
        beta.clone().requires_grad_(True),
        use_qk_l2norm_in_kernel=False,
    )
    assert not torch.allclose(o_kern.float(), o_no_l2.float(), atol=1e-3), "l2 kernel should change output vs no-l2"
    o_kern.sum().backward()
    assert torch.isfinite(q_kern.grad).all() and q_kern.grad.abs().max().item() > 0
    assert torch.isfinite(k_kern.grad).all() and k_kern.grad.abs().max().item() > 0


@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_momentum_deltanet_layer_default_l2():
    """Layer default qk_norm='l2' should wire through to the op and not NaN."""
    torch.manual_seed(0)
    from fla.layers import MomentumDeltaNet

    layer = MomentumDeltaNet(
        hidden_size=256, num_heads=4, head_dim=64, use_short_conv=False, qk_norm='l2',
    ).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    y, _, _ = layer(x)
    assert not torch.isnan(y).any()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # chunk vs fused inference parity via layer: short seq uses fused, long uses chunk
    layer.eval()
    with torch.no_grad():
        y_chunk, _, _ = layer(torch.randn(2, 128, 256, device=device, dtype=torch.bfloat16))
        assert not torch.isnan(y_chunk).any()


@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_momentum_deltanet_layer_sum_norm(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(42)
    from fla.layers import MomentumDeltaNet, momentum_deltanet

    layer = MomentumDeltaNet(
        mode='fused_recurrent', hidden_size=4, num_heads=1, head_dim=4, expand_v=1.0,
        use_short_conv=False, use_gate=False, use_output_correction=False, qk_activation='identity', qk_norm='sum',
    ).to(device)
    with torch.no_grad():
        layer.q_proj.weight.copy_(torch.eye(4, device=device))
        layer.k_proj.weight.copy_(torch.eye(4, device=device))
    x = torch.tensor(
        [[[1., 2., 3., 4.], [0., 0., 0., 0.], [1., -1., 2., -2.]]],
        device=device,
    )
    op = Mock(return_value=(torch.zeros(1, 3, 1, 4, device=device), None))
    monkeypatch.setattr(momentum_deltanet, 'fused_recurrent_momentum_delta_rule', op)

    layer(x)

    expected = F.normalize(x, p=1, dim=-1, eps=1e-6).unsqueeze(2)
    assert_close('q', expected, op.call_args.kwargs['q'], 1e-6)
    assert_close('k', expected, op.call_args.kwargs['k'], 1e-6)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(16, 1, 4, 128, torch.bfloat16, id='decode'),
        pytest.param(2, 300, 4, 64, torch.float, id='multi-token-fp32'),
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    log_alpha = -0.1 * F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=device))
    log_mu = -0.1 * F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=device))
    beta = torch.rand(B, T, H, dtype=dtype, device=device).sigmoid()
    h0 = torch.randn(2, B, H, D, D, dtype=torch.float32, device=device)

    kwargs = dict(q=q, k=k, v=v, log_alpha=log_alpha, log_mu=log_mu, beta=beta, scale=D ** -0.5)
    ref, ref_ht = fused_recurrent_momentum_delta_rule(initial_state=h0.clone(), output_final_state=True, **kwargs)
    state = h0.clone()
    out = torch.empty_like(v)
    tri, tri_ht = fused_recurrent_momentum_delta_rule(initial_state=state, inplace_final_state=True, out=out, **kwargs)

    assert tri.data_ptr() == out.data_ptr()
    assert tri_ht.data_ptr() == state.data_ptr()
    assert torch.equal(ref, tri)
    assert torch.equal(ref_ht, state)


@pytest.mark.parametrize(
    ('op_name', 'has_S', 'has_M'),
    [
        pytest.param('fused_recurrent', False, True, id='fused_recurrent-M-only'),
        pytest.param('fused_recurrent', True, False, id='fused_recurrent-S-only'),
        pytest.param('chunk', False, True, id='chunk-M-only'),
        pytest.param('chunk', True, False, id='chunk-S-only'),
    ],
)
def test_partial_initial_state_grad(op_name: str, has_S: bool, has_M: bool):
    torch.manual_seed(42)
    B, T, H, D = 1, 64, 2, 16
    dtype = torch.bfloat16
    q = F.normalize(torch.randn(B, T, H, D, dtype=dtype, device=device), dim=-1)
    k = F.normalize(torch.randn(B, T, H, D, dtype=dtype, device=device), dim=-1)
    p = F.normalize(torch.randn(B, T, H, D, dtype=dtype, device=device), dim=-1)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    log_alpha = -0.1 * F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=device))
    log_mu = -0.1 * F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=device))
    beta = torch.rand(B, T, H, dtype=dtype, device=device)
    eta = torch.rand(B, T, H, dtype=dtype, device=device) + 0.5
    do = torch.randn_like(v)

    init_S_base = torch.randn(B, H, D, D, dtype=torch.float32, device=device) if has_S else None
    init_M_base = torch.randn(B, H, D, D, dtype=torch.float32, device=device) if has_M else None
    dS = torch.randn_like(init_S_base) if has_S else None
    dM = torch.randn_like(init_M_base) if has_M else None

    ref_S = init_S_base.clone().requires_grad_(True) if has_S else None
    ref_M = init_M_base.clone().requires_grad_(True) if has_M else None
    if op_name == 'fused_recurrent':
        ref_o, ref_ht = recurrent_momentum_delta_rule_ref(
            q=q.float(), k=k.float(), v=v.float(), p=p.float(),
            log_alpha=log_alpha, log_mu=log_mu, beta=beta.float(), eta=eta.float(),
            scale=D ** -0.5, initial_S=ref_S, initial_M=ref_M, output_final_state=True,
        )
        loss = (ref_o * do.float()).sum()
        if has_S:
            loss = loss + (ref_ht[0] * dS).sum()
        if has_M:
            loss = loss + (ref_ht[1] * dM).sum()
        loss.backward()
        op = fused_recurrent_momentum_delta_rule
    else:
        ref_o, ref_ht = chunk_momentum_delta_rule_ref(
            q=q, k=k, v=v, p=p,
            log_alpha=log_alpha, log_mu=log_mu, beta=beta, eta=eta,
            scale=D ** -0.5, initial_S=ref_S, initial_M=ref_M, output_final_state=True, chunk_size=16,
        )
        loss = (ref_o * do).sum()
        if has_S:
            loss = loss + (ref_ht[0] * dS).sum()
        if has_M:
            loss = loss + (ref_ht[1] * dM).sum()
        loss.backward()
        op = chunk_momentum_delta_rule

    tri_S = init_S_base.clone().requires_grad_(True) if has_S else None
    tri_M = init_M_base.clone().requires_grad_(True) if has_M else None
    op_kwargs = dict(
        q=q, k=k, v=v, p=p, log_alpha=log_alpha, log_mu=log_mu, beta=beta, eta=eta,
        scale=D ** -0.5, initial_state=(tri_S, tri_M), output_final_state=True,
        use_qk_l2norm_in_kernel=False, use_p_times_alpha=False,
    )
    if op_name == 'chunk':
        op_kwargs['chunk_size'] = 16
    tri_o, tri_ht = op(**op_kwargs)
    tri_loss = (tri_o * do).sum()
    if has_S:
        tri_loss = tri_loss + (tri_ht[0] * dS).sum()
    if has_M:
        tri_loss = tri_loss + (tri_ht[1] * dM).sum()
    tri_loss.backward()

    assert_close('o', ref_o.to(dtype), tri_o, 0.008)
    if has_S:
        assert tri_S.grad is not None
        assert_close('dS', ref_S.grad, tri_S.grad, 0.01)
    else:
        assert tri_S is None
    if has_M:
        assert tri_M.grad is not None
        assert torch.isfinite(tri_M.grad).all()
        assert tri_M.grad.abs().max().item() > 0
        assert_close('dM', ref_M.grad, tri_M.grad, 0.01)
    else:
        assert tri_M is None


def test_fused_recurrent_inplace_partial_initial_state():
    torch.manual_seed(42)
    B, T, H, D = 2, 8, 2, 16
    q = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    log_alpha = -0.1 * F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=device))
    log_mu = -0.1 * F.softplus(torch.randn(B, T, H, dtype=torch.float32, device=device))
    beta = torch.rand(B, T, H, dtype=torch.bfloat16, device=device).sigmoid()
    init_M = torch.randn(B, H, D, D, dtype=torch.float32, device=device)

    with torch.no_grad():
        ref_o, ref_ht = fused_recurrent_momentum_delta_rule(
            q=q, k=k, v=v, log_alpha=log_alpha, log_mu=log_mu, beta=beta,
            initial_state=(None, init_M.clone()), output_final_state=True,
        )
        state = [None, init_M.clone()]
        tri_o, tri_ht = fused_recurrent_momentum_delta_rule(
            q=q, k=k, v=v, log_alpha=log_alpha, log_mu=log_mu, beta=beta,
            initial_state=state, inplace_final_state=True,
        )
    assert torch.equal(ref_o, tri_o)
    assert state[0] is None
    assert tri_ht is state
    assert torch.equal(ref_ht[1], state[1])


@pytest.mark.parametrize(
    ('initial_state', 'expected_ok', 'expected_reason'),
    [
        pytest.param(None, True, None, id='none'),
        pytest.param(('S0', 'M0'), True, None, id='both-tuple'),
        pytest.param(['S0', 'M0'], True, None, id='both-list'),
        pytest.param((None, None), True, None, id='both-none'),
        pytest.param((None, 'M0'), False, 'partial initial_state is not supported in NPU chunk kernel', id='M-only-tuple'),
        pytest.param([None, 'M0'], False, 'partial initial_state is not supported in NPU chunk kernel', id='M-only-list'),
        pytest.param(('S0', None), False, 'partial initial_state is not supported in NPU chunk kernel', id='S-only-tuple'),
        pytest.param(['S0', None], False, 'partial initial_state is not supported in NPU chunk kernel', id='S-only-list'),
    ],
)
def test_chunk_npu_verifier_partial_initial_state(
    initial_state,
    expected_ok: bool,
    expected_reason: str | None,
):
    from fla.ops.momentum_delta_rule.backends.triton_ascend import TritonAscendMomentumDeltaRuleBackend

    backend = TritonAscendMomentumDeltaRuleBackend()
    q = SimpleNamespace(device=SimpleNamespace(type='npu'))
    k = SimpleNamespace(device=SimpleNamespace(type='npu'), shape=(1, 16, 2, 16))
    v = SimpleNamespace(device=SimpleNamespace(type='npu'))
    log_alpha = SimpleNamespace(device=SimpleNamespace(type='npu'))
    log_mu = SimpleNamespace(device=SimpleNamespace(type='npu'))

    assert backend.chunk_momentum_delta_rule_verifier(
        q, k, v, log_alpha, log_mu, initial_state=initial_state,
    ) == (expected_ok, expected_reason)
