# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import pytest
import torch
import torch.nn.functional as F

from fla.ops.swila import fused_recurrent_swila, naive_recurrent_swila
from fla.ops.swila.naive import naive_router_mi_loss
from fla.utils import assert_close, device


@pytest.mark.skipif(device == 'cpu', reason='Fused SwiLA requires an accelerator.')
@pytest.mark.parametrize(
    (
        'B', 'T', 'K', 'V', 'E', 'cu_seqlens', 'has_initial_state',
        'use_qk_l2norm_in_kernel', 'use_beta_sigmoid_in_kernel', 'dtype',
    ),
    [
        pytest.param(2, 17, 16, 13, 1, None, True, False, True, torch.float32, id='single-expert'),
        pytest.param(1, 17, 16, 13, 2, [0, 1, 6, 17], True, False, True, torch.float16, id='packed-singleton'),
        pytest.param(2, 63, 64, 64, 4, None, True, False, False, torch.bfloat16, marks=pytest.mark.smoke, id='dense-bf16'),
        pytest.param(2, 17, 16, 13, 8, None, True, True, True, torch.float32, id='eight-expert-normalized'),
        pytest.param(1, 257, 29, 67, 4, None, False, False, True, torch.float32, id='masked-tails-no-h0'),
        # exercise N * H above the 65,535-block limit on CUDA grid axes 1 and 2
        pytest.param(32768, 1, 16, 13, 1, None, True, False, True, torch.float32, id='large-grid'),
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    K: int,
    V: int,
    E: int,
    cu_seqlens: list[int] | None,
    has_initial_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    H = 2
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    if cu_seqlens is not None:
        cu_seqlens = torch.tensor(cu_seqlens, device=device, dtype=torch.int32)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    if not use_qk_l2norm_in_kernel:
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    beta = torch.randn_like(v)
    pi_q = torch.randn(B, T, H, V, E, device=device, dtype=dtype)
    pi_k = torch.randn(B, T, H, V, E, device=device, dtype=dtype)
    if not use_beta_sigmoid_in_kernel:
        beta = beta.sigmoid()
    h0 = 0.05 * torch.randn(N, H, V, E, K, device=device) if has_initial_state else None
    inputs = tuple(x.requires_grad_() for x in (q, k, v, beta, pi_q, pi_k, h0) if x is not None)
    kwargs = dict(initial_state=h0, output_final_state=True, cu_seqlens=cu_seqlens)
    tri, tri_ht, tri_mi = fused_recurrent_swila(
        q=q,
        k=k,
        v=v,
        beta=beta,
        pi_q=pi_q,
        pi_k=pi_k,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        **kwargs,
    )
    assert tri_mi is None

    if use_qk_l2norm_in_kernel:
        # the fused normalization adds epsilon inside the square root
        q, k = q.float(), k.float()
        q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)).to(dtype)
        k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)).to(dtype)
    if use_beta_sigmoid_in_kernel:
        beta = beta.float().sigmoid()
    ref, ref_ht, _, _ = naive_recurrent_swila(q=q, k=k, v=v, beta=beta, pi_q=pi_q, pi_k=pi_k, **kwargs)
    do, dht = torch.randn_like(ref), torch.randn_like(ref_ht)
    ref_grads = torch.autograd.grad((ref, ref_ht), inputs, (do, dht), retain_graph=cu_seqlens is not None)
    tri_grads = torch.autograd.grad((tri, tri_ht), inputs, (do, dht), retain_graph=cu_seqlens is not None)
    names = ('o', 'ht', 'dq', 'dk', 'dv', 'db', 'dpi_q', 'dpi_k', 'dh0')
    if not has_initial_state:
        names = names[:-1]
    half_tol = 2e-3 if dtype == torch.float16 else 5e-3
    for name, expected, actual in zip(names, (ref, ref_ht, *ref_grads), (tri, tri_ht, *tri_grads), strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
        assert torch.isfinite(actual).all(), name
        tol = 1e-5 if expected.dtype == torch.float32 else half_tol
        assert_close(name, expected.float(), actual.float(), tol)

    if cu_seqlens is not None:
        # the singleton sequence must not contribute gradients to any other sequence
        ref_grads = torch.autograd.grad(ref[:, :1].sum(), inputs)
        tri_grads = torch.autograd.grad(tri[:, :1].sum(), inputs)
        for name, ref_grad, tri_grad in zip(names[2:], ref_grads, tri_grads, strict=True):
            tol = 1e-5 if ref_grad.dtype == torch.float32 else half_tol
            assert_close(name, ref_grad.float(), tri_grad.float(), tol, err_atol=0)
            suffix = tri_grad[1:] if name == 'dh0' else tri_grad[:, 1:]
            assert suffix.count_nonzero() == 0, name


@pytest.mark.skipif(device == 'cpu', reason='Fused SwiLA requires an accelerator.')
def test_fused_recurrent_final_state_grad():
    torch.manual_seed(42)
    B, T, H, K, V, E = 1, 17, 2, 29, 67, 4
    start = 6
    cu_seqlens = torch.tensor([0, 1, start, T], dtype=torch.int32, device=device)
    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1)
    v = torch.randn(B, T, H, V, device=device, dtype=torch.float32)
    beta = torch.randn_like(v)
    pi_q = torch.randn(B, T, H, V, E, device=device, dtype=torch.float32)
    pi_k = torch.randn(B, T, H, V, E, device=device, dtype=torch.float32)
    h0 = 0.05 * torch.randn(len(cu_seqlens) - 1, H, V, E, K, device=device)
    inputs = tuple(x.requires_grad_() for x in (q, k, v, beta, pi_q, pi_k, h0))
    kwargs = dict(initial_state=h0, output_final_state=True, cu_seqlens=cu_seqlens)
    _, tri_ht, _ = fused_recurrent_swila(
        q=q,
        k=k,
        v=v,
        beta=beta,
        pi_q=pi_q,
        pi_k=pi_k,
        use_beta_sigmoid_in_kernel=True,
        **kwargs,
    )
    _, ref_ht, _, _ = naive_recurrent_swila(q=q, k=k, v=v, beta=beta.sigmoid(), pi_q=pi_q, pi_k=pi_k, **kwargs)
    assert tri_ht.shape == ref_ht.shape and tri_ht.dtype == ref_ht.dtype
    assert torch.isfinite(tri_ht).all()
    assert_close('ht', ref_ht, tri_ht, 1e-5)

    # only the last sequence writes to the selected state, independently of query reads
    dht = torch.randn_like(tri_ht[-1])
    ref_grads = torch.autograd.grad(ref_ht[-1], inputs, dht, allow_unused=True)
    tri_grads = torch.autograd.grad(tri_ht[-1], inputs, dht)
    names = ('dq', 'dk', 'dv', 'db', 'dpi_q', 'dpi_k', 'dh0')
    for name, ref_grad, tri_grad in zip(names, ref_grads, tri_grads, strict=True):
        if name in ('dq', 'dpi_q'):
            assert ref_grad is None and tri_grad.count_nonzero() == 0, name
            continue
        assert tri_grad.shape == ref_grad.shape and tri_grad.dtype == ref_grad.dtype, name
        assert torch.isfinite(tri_grad).all(), name
        assert_close(name, ref_grad, tri_grad, 1e-5)
        prefix = tri_grad[:-1] if name == 'dh0' else tri_grad[:, :start]
        assert prefix.count_nonzero() == 0, name


@pytest.mark.skipif(device == 'cpu', reason='Fused SwiLA requires an accelerator.')
def test_fused_recurrent_routing():
    torch.manual_seed(42)
    B, H, K, V, E = 2, 2, 16, 13, 8
    # orthogonal keys and queries isolate the write in coordinate 0 and the read in coordinate 1
    q, k = torch.zeros(2, B, 1, H, K, device=device)
    k[..., 0] = q[..., 1] = 1
    v = torch.ones(B, 1, H, V, device=device)
    pi_q, pi_k = torch.randn(2, *v.shape, E, device=device)
    h0 = torch.randn(B, H, V, E, K, device=device, requires_grad=True)
    tri, tri_ht, _ = fused_recurrent_swila(
        q=q,
        k=k,
        v=v,
        beta=torch.zeros_like(v),
        pi_q=pi_q,
        pi_k=pi_k,
        scale=1.0,
        initial_state=h0,
        output_final_state=True,
        use_beta_sigmoid_in_kernel=True,
    )
    u = 1 - h0[..., 0]
    r = (pi_k[:, 0] - 0.5 * u.square()).softmax(-1)
    rho = pi_q[:, 0].softmax(-1)
    tri_dh0, = torch.autograd.grad(tri.sum() + tri_ht[..., 0].sum(), h0)
    torch.testing.assert_close(tri_ht[..., 0], h0[..., 0] + 0.5 * r * u, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(tri[:, 0], (rho * h0[..., 1]).sum(-1), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(tri_dh0[..., 1], rho, rtol=1e-5, atol=1e-6)


def test_naive_router_mi_loss():
    # one constant sequence and one balanced, deterministic sequence have normalized MI of 0 and 1
    cu_seqlens = torch.tensor([0, 1, 5])
    p = torch.tensor([[0., 1.], [1., 0.], [0., 1.], [0., 1.], [1., 0.]], dtype=torch.float64)
    p = p.view(1, 5, 1, 1, 2).requires_grad_()
    loss = naive_router_mi_loss(p, p, cu_seqlens)
    torch.testing.assert_close(loss, p.new_tensor(-0.5), rtol=0, atol=1e-8)
    grad, = torch.autograd.grad(loss, p)
    assert grad[:, :1].count_nonzero() == 0
    x = p[:, 1:]
    g_mean = math.log(0.5 + 1e-8) + 0.5 / (0.5 + 1e-8)
    expected = (g_mean - (x + 1e-8).log() - x / (x + 1e-8)) / (8 * math.log(2))
    torch.testing.assert_close(grad[:, 1:], expected, rtol=1e-12, atol=1e-12)

    # zero probabilities must remain safe when the input dtype cannot represent 1e-8
    p_half = p.detach().half().requires_grad_()
    loss_half = naive_router_mi_loss(p_half, p_half, cu_seqlens)
    grad_half, = torch.autograd.grad(loss_half, p_half)
    torch.testing.assert_close(loss_half, loss.float(), rtol=1e-5, atol=2e-7)
    torch.testing.assert_close(grad_half, grad.half(), rtol=2e-3, atol=0)

    # constant routing has zero MI regardless of sequence length
    uniform = torch.full((1, 4097, 1, 1, 4), 0.25)
    packed = naive_router_mi_loss(uniform, uniform, torch.tensor([0, 1, 4097]))
    torch.testing.assert_close(packed, uniform.new_zeros(()), rtol=0, atol=2e-7)


@pytest.mark.skipif(device == 'cpu', reason='Fused SwiLA requires an accelerator.')
@pytest.mark.parametrize(
    ('B', 'E', 'cu_seqlens', 'output_final_state', 'use_qk_l2norm_in_kernel', 'dtype'),
    [
        pytest.param(2, 1, None, False, False, torch.float32, id='single-expert'),
        pytest.param(1, 2, [0, 1, 6, 17], False, False, torch.float16, id='packed-zero-probability'),
        pytest.param(2, 4, None, True, True, torch.bfloat16, id='dense-bf16-normalized'),
        pytest.param(1, 4, [0, 0, 1, 6, 6, 17, 17], True, False, torch.float32, id='packed-fp32-empty-sequences'),
        pytest.param(2, 8, None, False, False, torch.float32, id='eight-expert'),
    ],
)
def test_fused_recurrent_mi(
    B: int,
    E: int,
    cu_seqlens: list[int] | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T, H, K, V = 17, 2, 16, 13
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    if cu_seqlens is not None:
        cu_seqlens = torch.tensor(cu_seqlens, device=device, dtype=torch.int32)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    if not use_qk_l2norm_in_kernel:
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    beta = torch.randn_like(v)
    pi_q = torch.randn(B, T, H, V, E, device=device, dtype=dtype)
    pi_k = torch.randn(B, T, H, V, E, device=device, dtype=dtype)
    if dtype == torch.float16:
        for logits in (pi_q, pi_k):
            logits[:, 1:3, ..., 0] = -200
            logits[:, 3, ..., 0] = -18
    h0 = 0.05 * torch.randn(N, H, V, E, K, device=device)
    inputs = tuple(x.requires_grad_() for x in (q, k, v, beta, pi_q, pi_k, h0))
    kwargs = dict(initial_state=h0, output_final_state=output_final_state, cu_seqlens=cu_seqlens)
    tri, tri_ht, tri_mi = fused_recurrent_swila(
        q=q,
        k=k,
        v=v,
        beta=beta,
        pi_q=pi_q,
        pi_k=pi_k,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=True,
        output_mi_loss=True,
        **kwargs,
    )

    if use_qk_l2norm_in_kernel:
        q, k = q.float(), k.float()
        q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)).to(dtype)
        k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)).to(dtype)
    ref, ref_ht, r, rho = naive_recurrent_swila(q=q, k=k, v=v, beta=beta.float().sigmoid(), pi_q=pi_q, pi_k=pi_k, **kwargs)
    assert r.dtype == rho.dtype == torch.float32
    torch.testing.assert_close(rho, pi_q.float().softmax(-1), rtol=0, atol=0)
    ref_mi = naive_router_mi_loss(r, rho, cu_seqlens)
    assert tri.shape == ref.shape and tri.dtype == ref.dtype
    assert torch.isfinite(tri).all()
    half_tol = 2e-3 if dtype == torch.float16 else 5e-3
    assert_close('o', ref.float(), tri.float(), 1e-5 if ref.dtype == torch.float32 else half_tol)
    if output_final_state:
        assert tri_ht.shape == ref_ht.shape and tri_ht.dtype == ref_ht.dtype
        assert torch.isfinite(tri_ht).all()
        assert_close('ht', ref_ht, tri_ht, 1e-5)
    else:
        assert tri_ht is None
    assert tri_mi.ndim == 0 and tri_mi.dtype == torch.float32 and torch.isfinite(tri_mi)
    torch.testing.assert_close(tri_mi, ref_mi, rtol=1e-5, atol=2e-7)
    if E == 1:
        assert tri_mi.item() == 0
    else:
        assert tri_mi < 0

    # exercise both MI alone and MI combined with output and state gradients
    tri_loss, ref_loss = -7.5 * tri_mi, -7.5 * ref_mi
    if output_final_state:
        do, dht = torch.randn_like(tri), torch.randn_like(tri_ht)
        tri_loss = tri_loss + (tri * do).sum() + (tri_ht * dht).sum()
        ref_loss = ref_loss + (ref * do).sum() + (ref_ht * dht).sum()
    tri_grads = torch.autograd.grad(tri_loss, inputs)
    ref_grads = torch.autograd.grad(ref_loss, inputs, allow_unused=True)
    names = ('dq', 'dk', 'dv', 'db', 'dpi_q', 'dpi_k', 'dh0')
    for name, ref_grad, tri_grad in zip(names, ref_grads, tri_grads, strict=True):
        if name == 'dq' and not output_final_state:
            assert ref_grad is None and tri_grad.count_nonzero() == 0
        elif E == 1:
            assert tri_grad.count_nonzero() == 0, name
        else:
            assert tri_grad.shape == ref_grad.shape and tri_grad.dtype == ref_grad.dtype, name
            assert torch.isfinite(tri_grad).all(), name
            tol = 5e-5 if ref_grad.dtype == torch.float32 else half_tol
            assert_close(name, ref_grad.float(), tri_grad.float(), tol, err_atol=0)


@pytest.mark.skipif(device == 'cpu', reason='Fused SwiLA requires an accelerator.')
def test_fused_recurrent_mi_long_sequence():
    torch.manual_seed(42)
    B, T, H, K, V, E = 1, 4096, 2, 16, 13, 4
    q = torch.zeros(B, T, H, K, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros(B, T, H, V, device=device)
    beta = torch.zeros_like(v)
    # a small change in routing makes the two entropies nearly cancel
    pi_q = torch.arange(E, device=device, dtype=torch.float32).expand(B, T, H, V, E).clone()
    pi_q[:, 1::2, ..., -1] += 0.1
    pi_k = pi_q.flip(-1)
    inputs = (pi_q.requires_grad_(), pi_k.requires_grad_())
    _, _, tri = fused_recurrent_swila(q=q, k=k, v=v, beta=beta, pi_q=pi_q, pi_k=pi_k, output_mi_loss=True)
    # zero prediction errors let us evaluate both routers without unrolling the recurrence
    ref = naive_router_mi_loss(pi_k.double().softmax(-1), pi_q.double().softmax(-1), cu_seqlens=None)
    torch.testing.assert_close(tri, ref.float(), rtol=1e-5, atol=2e-7)
    ref_grads = torch.autograd.grad(ref, inputs)
    tri_grads = torch.autograd.grad(tri, inputs)
    for name, expected, actual in zip(('dpi_q', 'dpi_k'), ref_grads, tri_grads, strict=True):
        assert torch.isfinite(actual).all()
        assert_close(name, expected, actual, 5e-5, err_atol=0)


def test_fused_recurrent_invalid_args():
    q = torch.zeros(2, 5, 1, 2, device=device)
    v = torch.zeros(2, 5, 1, 3, device=device)
    pi = torch.zeros(*v.shape, 4, device=device)
    h0 = torch.zeros(1, 1, 3, 4, 2, device=device)
    cu_seqlens = torch.tensor([0, 2, 5], device=device)

    with pytest.raises(ValueError, match='batch size is expected to be 1'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v, pi_q=pi, pi_k=pi, cu_seqlens=cu_seqlens)

    q, v, pi = q[:1], v[:1], pi[:1]
    with pytest.raises(ValueError, match='q and k must have shape'):
        fused_recurrent_swila(q=q, k=q[..., :1], v=v, beta=v, pi_q=pi, pi_k=pi)
    with pytest.raises(ValueError, match='beta must have shape'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v[..., :1], pi_q=pi, pi_k=pi)
    with pytest.raises(ValueError, match='pi_k must have shape'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v, pi_q=pi, pi_k=pi[..., :1])
    with pytest.raises(ValueError, match='initial_state must have shape'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v, pi_q=pi, pi_k=pi, initial_state=h0[..., :1])
    with pytest.raises(ValueError, match='number of experts'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v, pi_q=pi[..., :3], pi_k=pi[..., :3])
    with pytest.raises(ValueError, match='q, k and v must have the same dtype'):
        fused_recurrent_swila(q=q, k=q, v=v.half(), beta=v, pi_q=pi, pi_k=pi)
    with pytest.raises(ValueError, match='beta must be FP16, BF16 or FP32'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v.int(), pi_q=pi, pi_k=pi)
    with pytest.raises(ValueError, match='pi_k=meta'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v, pi_q=pi, pi_k=pi.to('meta'))
    with pytest.raises(AssertionError, match='scale must be positive'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v, pi_q=pi, pi_k=pi, scale=0)

    with pytest.raises(ValueError, match='initial_state must have shape'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v, pi_q=pi, pi_k=pi, initial_state=h0, cu_seqlens=cu_seqlens)
    with pytest.raises(ValueError, match='`cu_seqlens` must be 1D'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v, pi_q=pi, pi_k=pi, cu_seqlens=cu_seqlens[:1])
    with pytest.raises(ValueError, match='`cu_seqlens` must be int32 or int64'):
        fused_recurrent_swila(q=q, k=q, v=v, beta=v, pi_q=pi, pi_k=pi, cu_seqlens=cu_seqlens.float())
