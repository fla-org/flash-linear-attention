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

from fla.ops.generalized_delta_rule.dplr import chunk_dplr_delta_rule
from fla.ops.generalized_delta_rule.dplr.fused_recurrent import fused_recurrent_dplr_delta_rule
from fla.ops.rwkv7 import chunk_rwkv7
from fla.ops.rwkv7.channel_mixing import (
    channel_mixing_rwkv7,
    channel_mixing_rwkv7_torch,
    relu_square_bwd_kernel,
    rwkv_channel_mixing_bwd,
    rwkv_mix_fwd,
    rwkv_relu_and_square_fwd,
    rwkv_relu_and_square_torch,
)
from fla.ops.rwkv7.fused_addcmul import fused_addcmul_rwkv7, naive_addcmul_rwkv7
from fla.ops.rwkv7.fused_k_update import fused_k_rwkv7, k_update_ref
from fla.ops.rwkv7.fused_recurrent import fused_mul_recurrent_rwkv7, fused_recurrent_rwkv7_fwd
from fla.ops.rwkv7.gate_output_correction import gate_output_correction
from fla.ops.rwkv7.naive import naive_gate_output_correction
from fla.utils import IS_NVIDIA_HOPPER, assert_close, device


@pytest.mark.parametrize("B", [2])
@pytest.mark.parametrize("T", [1024])
@pytest.mark.parametrize("n_embd", [1024])
@pytest.mark.parametrize("dim_ffn", [4096])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("xprevdim", [2, 3])
@pytest.mark.skipif(
    os.getenv("SKIP_TEST_CHUNK_VARLEN") == "1",
    reason="Skipping test because SKIP_TEST_CHUNK_VARLEN is set",
)
def test_channel_mixing_gradients(B, T, n_embd, dim_ffn, dtype, inplace, xprevdim):
    torch.manual_seed(42)
    torch._dynamo.config.cache_size_limit = 512

    x = torch.randn(
        B, T, n_embd, device=device, dtype=dtype, requires_grad=True,
    )
    if xprevdim == 3:
        x_prev = torch.randn(
            B, 1, n_embd, device=device, dtype=dtype, requires_grad=True,
        )
    else:
        x_prev = torch.randn(
            B, n_embd, device=device, dtype=dtype, requires_grad=True,
        )
    x_k = torch.randn(1, 1, n_embd, device=device, dtype=dtype, requires_grad=True)
    K_ = torch.randn(n_embd, dim_ffn, device=device, dtype=dtype, requires_grad=True)
    V_ = torch.randn(dim_ffn, n_embd, device=device, dtype=dtype, requires_grad=True)

    x2 = x.clone().detach().requires_grad_(True)
    x_prev2 = x_prev.clone().detach().requires_grad_(True)
    x_k2 = x_k.clone().detach().requires_grad_(True)
    K_2 = K_.clone().detach().requires_grad_(True)
    V_2 = V_.clone().detach().requires_grad_(True)

    x_ref = x.to(torch.float32)
    o1, last1 = channel_mixing_rwkv7_torch(
        x_ref,
        x_prev.to(torch.float32),
        x_k.to(torch.float32),
        K_.to(torch.float32),
        V_.to(torch.float32),
    )
    o2, last2 = channel_mixing_rwkv7(x2, x_prev2, x_k2, K_2, V_2, inplace)

    expected_last1 = x_ref[:, -1, :].detach().clone()
    expected_last2 = x2[:, -1, :].detach().clone()
    assert torch.equal(last1, expected_last1)
    assert torch.equal(last2, expected_last2)
    assert last1.untyped_storage().data_ptr() != x_ref.untyped_storage().data_ptr()
    assert last2.untyped_storage().data_ptr() != x2.untyped_storage().data_ptr()

    expected_state_grad = torch.zeros_like(x)
    expected_state_grad[:, -1, :] = 1
    assert torch.equal(torch.autograd.grad(last1.sum(), x, retain_graph=True)[0], expected_state_grad)
    assert torch.equal(torch.autograd.grad(last2.sum(), x2, retain_graph=True)[0], expected_state_grad)

    loss1 = o1.mean() + last1.mean()
    loss2 = o2.mean() + last2.mean()
    loss1.backward()
    loss2.backward()
    assert torch.equal(last2, expected_last2)

    assert_close(" dx", x.grad, x2.grad, ratio=5e-3)
    assert_close(" dxprev", x_prev.grad, x_prev2.grad, ratio=5e-3)
    assert_close(" dx_k", x_k.grad, x_k2.grad, ratio=5e-3)
    assert_close(" dK_", K_.grad, K_2.grad, ratio=5e-3)
    assert_close(" dV_", V_.grad, V_2.grad, ratio=5e-3)


def test_channel_mixing_no_out_of_bounds_writes():
    torch.manual_seed(42)
    # element counts that no block size in [128, 8192] divides, so every launch has a partial tail block
    B, T, n_embd, dim_ffn = 1, 7, 200, 700
    sentinel = 777.0
    n_ffn = B * T * dim_ffn
    # the store window the fixed 4096 grid covers
    window = (n_ffn + 4095) // 4096 * 4096

    # rwkv_relu_and_square_fwd writes into its input's storage when inplace, so hand it a
    # view of a guard-banded buffer and check the band past the tensor end stays intact
    buf = torch.full((2 * window,), sentinel, device=device)
    rwkv_relu_and_square_fwd(buf[:n_ffn].view(B, T, dim_ffn), inplace=True)
    assert (buf[n_ffn:] == sentinel).all(), 'rwkv_channel_mixing_pow_and_relu stored past the tensor end'

    # relu_square_bwd_kernel operates on tensors rwkv_channel_mixing_bwd allocates internally;
    # launch it exactly as that wrapper does, on guard-banded views
    buf = torch.full((2 * window,), sentinel, device=device)
    dk, k1_K = buf[:n_ffn], buf[window:window + n_ffn]
    relu_square_bwd_kernel[((n_ffn + 4095) // 4096,)](dk, k1_K, dk.numel(), BLOCK_SIZE=4096)
    assert (buf[n_ffn:window] == sentinel).all(), 'relu_square_bwd_kernel stored past the end of dk'

    # rwkv_mix_bwd_kenel with inplace=True uses the caller's x_prev as dx_prev; dead tail
    # lanes whose seq_idx wraps to 0 must not store past its (B, n_embd) extent
    big = torch.full((1 << 20,), sentinel, device=device)
    x = torch.randn(B, T, n_embd, device=device)
    x_prev = big[:B * n_embd].view(B, n_embd)
    x_k = torch.randn(1, 1, n_embd, device=device)
    key_weight = torch.randn(n_embd, dim_ffn, device=device)
    value_weight = torch.randn(dim_ffn, n_embd, device=device)
    k1 = rwkv_mix_fwd(x, x_prev, x_k)
    k1_K = k1 @ key_weight
    k = rwkv_relu_and_square_fwd(k1_K, inplace=False)
    grad_output = torch.randn(B, T, n_embd, device=device)
    rwkv_channel_mixing_bwd(grad_output, x, x_prev, x_k, key_weight, value_weight, k1, k1_K, k, inplace=True)
    assert (big[B * n_embd:] == sentinel).all(), 'rwkv_mix_bwd_kenel stored past the end of dx_prev'


def test_channel_mixing_relu_square_nan():
    x = torch.tensor([float('nan'), -1.0, 0.0, 2.0], device=device)
    grad = torch.ones_like(x)

    x_ref = x.clone().requires_grad_(True)
    o_ref = rwkv_relu_and_square_torch(x_ref)
    o_ref.backward(grad)

    o = rwkv_relu_and_square_fwd(x, inplace=False)
    dx = grad.clone()
    relu_square_bwd_kernel[(1,)](dx, x, x.numel(), BLOCK_SIZE=128)

    torch.testing.assert_close(o, o_ref.detach(), equal_nan=True)
    torch.testing.assert_close(dx, x_ref.grad, equal_nan=True)


@pytest.mark.parametrize('B', [2])
@pytest.mark.parametrize('T', [1, 1024])
@pytest.mark.parametrize('H', [1])
@pytest.mark.parametrize('D', [64])
@pytest.mark.parametrize('scale', [None, 1])
@pytest.mark.parametrize('dtype', [torch.float32])
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test because SKIP_TEST_CHUNK_VARLEN is set',
)
def test_fused_mul_recurrent_fwd(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    r = torch.empty(B, T, H, D, device=device).uniform_(-8, -6).to(dtype=dtype)
    k = torch.empty(B, T, H, D, device=device).uniform_(-8, -6).to(dtype=dtype)
    v = torch.empty(B, T, H, D, device=device).uniform_(-8, -6).to(dtype=dtype)
    w = torch.empty(B, T, H, D, device=device).uniform_(-8, -6).to(dtype=dtype)

    kk = torch.empty(B, T, H, D, device=device).uniform_(-1, 1)
    kk = F.normalize(kk, dim=-1).to(dtype=dtype)

    a = -kk.clone()
    a_scale = torch.empty(B, T, H, D, device=device).uniform_(0, 0.1).to(dtype=dtype)
    b = (kk * a_scale).requires_grad_(False)  # kk*a
    h0 = torch.randn(B, H, D, D, dtype=torch.float)
    r, k, v, a, a_scale, b, w, h0 = map(lambda x: x.to(device).requires_grad_(False),
                                        (r, k, v, a, a_scale, b, w, h0))
    ref, ref_ht = fused_recurrent_dplr_delta_rule(
        q=r.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        gk=w.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )

    tri, tri_ht = fused_mul_recurrent_rwkv7(
        r=r.clone(),
        w=w.clone(),
        k=k.clone(),
        v=v.clone(),
        kk=kk.clone(),
        a=a_scale.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)


@pytest.mark.parametrize('chunk_size', [16, 32, 64])
@pytest.mark.smoke
def test_chunk_wrapper_chunk_size(chunk_size: int):
    B, T, H, D = 1, 64, 2, 64
    r = torch.empty(B, T, H, D).uniform_(-8, -6).to(device)
    k = torch.empty(B, T, H, D).uniform_(-8, -6).to(device)
    v = torch.empty(B, T, H, D).uniform_(-8, -6).to(device)
    w = torch.empty(B, T, H, D).uniform_(-8, -6).to(device)
    kk = F.normalize(torch.empty(B, T, H, D).uniform_(-1, 1), dim=-1).to(device)
    a = -kk
    b = kk * torch.empty(B, T, H, D).uniform_(0, 0.1).to(device)

    ref, ref_ht = chunk_dplr_delta_rule(
        q=r.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        gk=w.clone(),
        scale=1.0,
        output_final_state=True,
        chunk_size=chunk_size,
    )
    tri, tri_ht = chunk_rwkv7(
        r=r.clone(),
        w=w.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        output_final_state=True,
        chunk_size=chunk_size,
    )

    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)


@pytest.mark.parametrize("B", [1])
@pytest.mark.parametrize("T", [20, 1024, 4100, 131072])
@pytest.mark.parametrize("H", [2])
@pytest.mark.parametrize("D", [64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_g", [True, False])
@pytest.mark.skipif(
    os.getenv("SKIP_TEST_CHUNK_VARLEN") == "1",
    reason="Skipping test because SKIP_TEST_CHUNK_VARLEN is set",
)
def test_fused_rwkv7_addcmul(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
    use_g: bool,
):
    if T == 128 * 1024 and not IS_NVIDIA_HOPPER:
        pytest.skip("Skipping test for T=131072 on non-Hopper GPUs")
    hidden_size = H*D
    hidden_states = torch.randn(B, T, hidden_size).to(device).to(dtype).requires_grad_()
    hidden_states_ref = hidden_states.detach().clone()
    xx = torch.randn(B, T, hidden_size).to(device).to(dtype).requires_grad_()
    x_r = torch.randn(1, 1, hidden_size).to(device).to(dtype).requires_grad_()
    x_w = torch.randn(1, 1, hidden_size).to(device).to(dtype).requires_grad_()
    x_k = torch.randn(1, 1, hidden_size).to(device).to(dtype).requires_grad_()
    x_v = torch.randn(1, 1, hidden_size).to(device).to(dtype).requires_grad_()
    x_a = torch.randn(1, 1, hidden_size).to(device).to(dtype).requires_grad_()
    if use_g:
        x_g = torch.randn(1, 1, hidden_size).to(device).to(dtype).requires_grad_()
    else:
        x_g = None
    xr0, xw0, xk0, xv0, xa0, xg0 = fused_addcmul_rwkv7(hidden_states, xx, x_r, x_w, x_k, x_v, x_a, x_g)
    xr1, xw1, xk1, xv1, xa1, xg1 = naive_addcmul_rwkv7(hidden_states.float(),
                                                       xx.float(), x_r.float(),
                                                       x_w.float(), x_k.float(),
                                                       x_v.float(), x_a.float(),
                                                       x_g.float() if use_g else None)
    ratio = 1e-5 if dtype == torch.float32 else 0.002
    assert_close("xr0", xr0, xr1, ratio=ratio)
    assert_close("xw0", xw0, xw1, ratio=ratio)
    assert_close("xk0", xk0, xk1, ratio=ratio)
    assert_close("xv0", xv0, xv1, ratio=ratio)
    assert_close("xa0", xa0, xa1, ratio=ratio)
    if use_g:
        assert_close("xg0", xg0, xg1, ratio=ratio)
        (xr0 + xw0 + xk0 + xv0 + xa0 + xg0).sum().backward()
    else:
        (xr0 + xw0 + xk0 + xv0 + xa0).sum().backward()
    assert torch.equal(hidden_states.detach(), hidden_states_ref)
    d_ixr = x_r.grad.clone()
    d_ixw = x_w.grad.clone()
    d_ixk = x_k.grad.clone()
    d_ixv = x_v.grad.clone()
    d_ixa = x_a.grad.clone()
    d_hidden = hidden_states.grad.clone()
    d_xx = xx.grad.clone()

    x_r.grad.zero_()
    x_w.grad.zero_()
    x_k.grad.zero_()
    x_v.grad.zero_()
    x_a.grad.zero_()
    if use_g:
        d_ixg = x_g.grad.clone()
        x_g.grad.zero_()
    hidden_states.grad.zero_()
    xx.grad.zero_()

    if use_g:
        (xr1 + xw1 + xk1 + xv1 + xa1 + xg1).sum().backward()
    else:
        (xr1 + xw1 + xk1 + xv1 + xa1).sum().backward()
    d_ixr1 = x_r.grad.clone()
    d_ixw1 = x_w.grad.clone()
    d_ixk1 = x_k.grad.clone()
    d_ixv1 = x_v.grad.clone()
    d_ixa1 = x_a.grad.clone()
    if use_g:
        d_ixg1 = x_g.grad.clone()
    d_hidden1 = hidden_states.grad.clone()
    d_xx1 = xx.grad.clone()

    assert_close("d_ixr", d_ixr, d_ixr1, ratio=ratio)
    assert_close("d_ixw", d_ixw, d_ixw1, ratio=ratio)
    assert_close("d_ixk", d_ixk, d_ixk1, ratio=ratio)
    assert_close("d_ixv", d_ixv, d_ixv1, ratio=ratio)
    assert_close("d_ixa", d_ixa, d_ixa1, ratio=ratio)
    if use_g:
        assert_close("d_ixg", d_ixg, d_ixg1, ratio=ratio)
    assert_close("d_hidden", d_hidden, d_hidden1, ratio=ratio)
    assert_close("d_xx", d_xx, d_xx1, ratio=ratio)


@pytest.mark.parametrize("B", [4])
@pytest.mark.parametrize("T", [13, 4096, 8000])
@pytest.mark.parametrize("H", [64])
@pytest.mark.parametrize("D", [64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ka_shape", [1, 3])
def test_fused_k_update(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
    ka_shape: int,
):
    k = torch.randn(B, T, H*D).uniform_(-8, 8).to(device).to(dtype).requires_grad_()
    a = torch.randn(B, T, H*D).uniform_(-8, 8).to(device).to(dtype).requires_grad_()
    if ka_shape == 1:
        ka = torch.randn(H*D).uniform_(-8, 8).to(device).to(dtype).requires_grad_()
    else:
        ka = torch.randn(1, 1, H*D).uniform_(-8, 8).to(device).to(dtype).requires_grad_()

    ref = k_update_ref(k.float(), a.float(), ka.float())
    ref.sum().backward()
    ref_dk, k.grad = k.grad.clone(), None
    ref_da, a.grad = a.grad.clone(), None
    ref_dka, ka.grad = ka.grad.clone(), None
    tri = fused_k_rwkv7(k, a, ka)
    tri.sum().backward()
    ratio = 5e-5 if dtype == torch.float32 else 0.002
    assert_close("  o", tri, ref, ratio=ratio)
    assert_close(" dk", ref_dk, k.grad, ratio=ratio)
    assert_close(" da", ref_da, a.grad, ratio=ratio)
    assert_close("dka", ref_dka, ka.grad, ratio=ratio)


def test_fused_k_update_varlen_long_grid(monkeypatch):
    """Long varlen fused_k_rwkv7 must launch grid_y=1 (not N) to avoid N-way duplicate stores."""
    from fla.ops.rwkv7.fused_k_update import k_update_bwd_kernel_long, k_update_fwd_kernel_long

    torch.manual_seed(42)
    T, D = 1024, 64
    cu_seqlens = torch.tensor([0, 200, 500, 750, 1024], dtype=torch.int32, device=device)
    k = torch.randn(1, T, D, device=device, dtype=torch.float32, requires_grad=True)
    a = torch.randn(1, T, D, device=device, dtype=torch.float32, requires_grad=True)
    ka = torch.randn(D, device=device, dtype=torch.float32, requires_grad=True)

    ref = k_update_ref(k.float(), a.float(), ka.float())
    ref.sum().backward()
    ref_dk, k.grad = k.grad.clone(), None
    ref_da, a.grad = a.grad.clone(), None
    ref_dka, ka.grad = ka.grad.clone(), None

    launched_grid_y = []
    orig_getitem = type(k_update_fwd_kernel_long).__getitem__

    def _spy_getitem(self, grid):
        if self is k_update_fwd_kernel_long or self is k_update_bwd_kernel_long:
            g = grid({'BD': D}) if callable(grid) else grid
            launched_grid_y.append(g[1])
        return orig_getitem(self, grid)

    monkeypatch.setattr(type(k_update_fwd_kernel_long), '__getitem__', _spy_getitem)
    tri = fused_k_rwkv7(k, a, ka, cu_seqlens=cu_seqlens)
    tri.sum().backward()

    assert launched_grid_y == [1, 1], f"Expected grid_y=1 for long varlen fwd/bwd, got {launched_grid_y}"
    assert_close("  o", tri, ref, ratio=5e-5)
    assert_close(" dk", ref_dk, k.grad, ratio=5e-5)
    assert_close(" da", ref_da, a.grad, ratio=5e-5)
    assert_close("dka", ref_dka, ka.grad, ratio=5e-5)


@pytest.mark.parametrize(
    ("B", "T", "H", "K", "V", "dtype"),
    [
        pytest.param(4, 4096, 64, 64, 64, torch.bfloat16, id="default"),
        pytest.param(1, 65537, 8, 64, 64, torch.bfloat16, id="long_ctx"),
        pytest.param(2, 1024, 16, 64, 128, torch.bfloat16, id="expanded_value_bf16"),
        pytest.param(1, 128, 4, 64, 128, torch.float32, id="expanded_value_fp32"),
        pytest.param(2, 65, 3, 48, 80, torch.bfloat16, id="partial_tiles"),
    ],
)
def test_gate_output_correction(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    o = torch.randn(B, T, H * V, device=device, dtype=dtype, requires_grad=True)
    r = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype, requires_grad=True)
    r_k = torch.randn(H, K, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(B, T, H * V, device=device, dtype=dtype, requires_grad=True)

    tri = gate_output_correction(o=o.clone(), r=r.clone(), k=k.clone(), r_k=r_k.clone(), v=v.clone(), g=g.clone())
    tri.sum().backward()
    tri_do, tri_dr, tri_dk, tri_dr_k, tri_dv, tri_dg = o.grad, r.grad, k.grad, r_k.grad, v.grad, g.grad
    o.grad = r.grad = k.grad = r_k.grad = v.grad = g.grad = None

    ref = naive_gate_output_correction(o=o.float(), r=r.float(), k=k.float(), r_k=r_k.float(), v=v.float(), g=g.float())
    ref.sum().backward()

    assert_close("o", ref, tri, 0.002)
    assert_close("do", o.grad, tri_do, 0.002)
    assert_close("dr", r.grad, tri_dr, 0.002)
    assert_close("dk", k.grad, tri_dk, 0.002)
    assert_close("drk", r_k.grad, tri_dr_k, 0.002)
    assert_close("dv", v.grad, tri_dv, 0.002)
    assert_close("dg", g.grad, tri_dg, 0.002)


def test_channel_mixing_default_preserves_inputs_and_repeated_backward():
    """Default channel_mixing_rwkv7 must not mutate x/x_prev in-place or corrupt repeated backward."""
    torch.manual_seed(42)
    B, T, D = 2, 16, 64
    x = torch.randn(B, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_prev = torch.randn(B, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_orig, xp_orig = x.detach().clone(), x_prev.detach().clone()
    x_k = torch.randn(1, 1, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    K = torch.randn(D, D * 2, device=device, dtype=torch.bfloat16, requires_grad=True)
    V = torch.randn(D * 2, D, device=device, dtype=torch.bfloat16, requires_grad=True)

    o, _ = channel_mixing_rwkv7(x, x_prev, x_k, K, V)
    do = torch.randn_like(o)
    g1 = torch.autograd.grad(o, (x, x_prev, x_k, K, V), do, retain_graph=True)
    assert torch.equal(x.detach(), x_orig)
    assert torch.equal(x_prev.detach(), xp_orig)
    g2 = torch.autograd.grad(o, (x, x_prev, x_k, K, V), do)
    for a, b in zip(g1, g2):
        assert torch.isfinite(b).all()
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'cu_seqlens', 'dtype'),
    [
        pytest.param(16, 1, 4, 64, None, torch.bfloat16, id='decode'),
        pytest.param(1, 400, 4, 64, [0, 15, 250, 400], torch.bfloat16, id='varlen'),
    ],
)
def test_fused_recurrent_fwd(
    B: int,
    T: int,
    H: int,
    D: int,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    r = torch.randn(B, T, H, D, dtype=dtype, device=device)
    w = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=device)).to(dtype)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    kk = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    a = torch.rand(B, T, H, D, dtype=dtype, device=device).sigmoid()
    if cu_seqlens is not None:
        cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=device)

    kwargs = dict(r=r, w=w, k=k, v=v, kk=kk, a=a, scale=D ** -0.5, cu_seqlens=cu_seqlens)
    ref, ref_ht = fused_recurrent_rwkv7_fwd(initial_state=h0.clone(), output_final_state=True, **kwargs)
    out = torch.empty_like(v)
    tri, tri_ht = fused_recurrent_rwkv7_fwd(initial_state=h0.clone(), output_final_state=True, out=out, **kwargs)

    assert tri.data_ptr() == out.data_ptr()
    assert torch.equal(ref, tri)
    assert torch.equal(ref_ht, tri_ht)


@pytest.mark.parametrize(('cu_seqlens', 'replay_offsets'), [
    pytest.param([0, 1], ([0, 1], [0, 0]), id='single_to_empty'),
    pytest.param([0, 0, 1], ([0, 0, 1], [0, 1, 1]), id='empty_slot_swap'),
    pytest.param([0, 0], ([0, 0], [0, 1]), id='all_empty_to_live'),
])
@pytest.mark.skipif(device != 'cuda', reason='CUDA graph capture requires CUDA')
def test_fused_recurrent_varlen_decode_cudagraph(cu_seqlens: list[int], replay_offsets: tuple[list[int], ...]):
    torch.manual_seed(42)
    T, H, D, dtype = max(1, max(o[-1] for o in replay_offsets)), 2, 64, torch.bfloat16
    r, k, v = (torch.randn(1, T, H, D, dtype=dtype, device=device) for _ in range(3))
    w = F.logsigmoid(torch.randn(1, T, H, D, dtype=torch.float32, device=device)).to(dtype)
    kk = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    a = torch.rand(1, T, H, D, dtype=dtype, device=device).sigmoid()
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
    h0 = torch.randn(len(cu_seqlens) - 1, H, D, D, dtype=torch.float32, device=device)

    def step():
        return fused_mul_recurrent_rwkv7(
            r=r, w=w, k=k, v=v, kk=kk, a=a, scale=D ** -0.5,
            initial_state=h0, output_final_state=True, cu_seqlens=cu,
        )

    def check(actual):
        ref_o, ref_ht = fused_recurrent_dplr_delta_rule(
            q=r, k=k, v=v, a=-kk, b=kk * a, gk=w, scale=D ** -0.5,
            initial_state=h0, output_final_state=True, cu_seqlens=cu,
        )
        assert_close('ht', ref_ht, actual[1], 0.002)
        n = int(cu[-1].item())
        if n:
            assert_close('o', ref_o[:, :n], actual[0][:, :n], 0.002)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = step()
    for offsets in replay_offsets:
        cu.copy_(torch.tensor(offsets, dtype=torch.int32, device=device))
        for x in (r, v):
            x.normal_()
        graph.replay()
        check(captured)
