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

from fla.ops.ttt import chunk_ttt_linear, fused_chunk_ttt_linear
from fla.ops.ttt.naive import chunk_ttt_linear_ref
from fla.utils import assert_close, check_shared_mem, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'chunk_size', 'dtype'),
    [
        (1, 63, 1, 64, 1, 16, torch.bfloat16),
        (2, 96, 4, 60, 0.1, 32, torch.bfloat16),
        (2, 1024, 3, 128, 0.1, 16, torch.bfloat16),
        (4, 2048, 8, 64, 0.1, 16, torch.bfloat16),
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    chunk_size: int,
    dtype: torch.dtype,
):
    if D > 64 and check_shared_mem('hopper') is False:
        pytest.skip(reason="Current CI do not support this config")
    if T > 1000:
        pytest.skip(reason="Current CI do not support this config")
    torch.manual_seed(42)
    eta_base = 5e-3
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    w = torch.randn(H, D, dtype=dtype)
    b = torch.randn(H, D, dtype=dtype)
    eta = torch.randn(B, T, H, 1, dtype=dtype) * eta_base
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    hb0 = torch.randn(B, H, 1, D, dtype=torch.float32)

    q, k, v, w, b, eta, h0, hb0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, w, b, eta, h0, hb0))
    do = torch.rand_like(v)
    dht = torch.rand_like(h0)
    dhbt = torch.rand_like(hb0)

    tri, tri_ht, tri_hbt = chunk_ttt_linear(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        b.clone(),
        eta.clone(),
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
        initial_state_bias=hb0.clone(),
        chunk_size=chunk_size,
    )
    ((tri * do).sum() + (tri_ht * dht).sum() + (tri_hbt * dhbt).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dw, tri_db, tri_deta, \
        tri_dh0, tri_dhb0 = q.grad, k.grad, v.grad, w.grad, b.grad, eta.grad, h0.grad, hb0.grad
    q.grad = k.grad = v.grad = w.grad = b.grad = eta.grad = h0.grad = hb0.grad = None

    ref, ref_ht, ref_hbt = chunk_ttt_linear_ref(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        b.clone(),
        eta.clone(),
        scale=scale,
        mini_batch_size=chunk_size,
        output_final_state=True,
        initial_state=h0.clone(),
        initial_state_bias=hb0.clone(),
    )
    ((ref * do).sum() + (ref_ht * dht).sum() + (ref_hbt * dhbt).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dw, ref_db, ref_deta, \
        ref_dh0, ref_dhb0 = q.grad, k.grad, v.grad, w.grad, b.grad, eta.grad, h0.grad, hb0.grad

    assert_close("   o", ref, tri, 0.005)
    assert_close("  ht", ref_ht, tri_ht, 0.005)
    assert_close(" hbt", ref_hbt, tri_hbt, 0.005)
    assert_close("  dq", ref_dq, tri_dq, 0.005)
    assert_close("  dk", ref_dk, tri_dk, 0.010)
    assert_close("  dv", ref_dv, tri_dv, 0.007)
    assert_close("  dw", ref_dw, tri_dw, 0.006)
    assert_close("  db", ref_db, tri_db, 0.006)
    assert_close("  de", ref_deta, tri_deta, 0.030)  # because the last element of the chunk
    assert_close(" de0", ref_deta[:, :14, :, :], tri_deta[:, :14, :, :], 0.010)
    assert_close(" dh0", ref_dh0, tri_dh0, 0.007)
    assert_close("dhb0", ref_dhb0, tri_dhb0, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'chunk_size', 'dtype'),
    [
        (1, 63, 1, 64, 1, 16, torch.bfloat16),
        (2, 96, 4, 60, 0.1, 32, torch.bfloat16),
        (2, 1024, 3, 128, 0.1, 16, torch.bfloat16),
        (4, 2048, 8, 64, 0.1, 16, torch.bfloat16),
    ],
)
def test_fused_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    chunk_size: int,
    dtype: torch.dtype,
):
    if D > 64 and check_shared_mem('hopper') is False:
        pytest.skip(reason="Current CI do not support this config")
    if T > 1000:
        pytest.skip(reason="Current CI do not support this config")
    torch.manual_seed(42)
    eta_base = 5e-3
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    w = torch.randn(H, D, dtype=dtype)
    b = torch.randn(H, D, dtype=dtype)
    eta = torch.randn(B, T, H, 1, dtype=dtype) * eta_base
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    hb0 = torch.randn(B, H, 1, D, dtype=torch.float32)

    q, k, v, w, b, eta, h0, hb0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, w, b, eta, h0, hb0))
    do = torch.rand_like(v)
    dht = torch.rand_like(h0)
    dhbt = torch.rand_like(hb0)

    tri, tri_ht, tri_hbt = fused_chunk_ttt_linear(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        b.clone(),
        eta.clone(),
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
        initial_state_bias=hb0.clone(),
        chunk_size=chunk_size,
    )
    ((tri * do).sum() + (tri_ht * dht).sum() + (tri_hbt * dhbt).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dw, tri_db, tri_deta, \
        tri_dh0, tri_dhb0 = q.grad, k.grad, v.grad, w.grad, b.grad, eta.grad, h0.grad, hb0.grad
    q.grad = k.grad = v.grad = w.grad = b.grad = eta.grad = h0.grad = hb0.grad = None

    ref, ref_ht, ref_hbt = chunk_ttt_linear_ref(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        b.clone(),
        eta.clone(),
        scale=scale,
        mini_batch_size=chunk_size,
        output_final_state=True,
        initial_state=h0.clone(),
        initial_state_bias=hb0.clone(),
    )
    ((ref * do).sum() + (ref_ht * dht).sum() + (ref_hbt * dhbt).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dw, ref_db, ref_deta, \
        ref_dh0, ref_dhb0 = q.grad, k.grad, v.grad, w.grad, b.grad, eta.grad, h0.grad, hb0.grad

    assert_close("   o", ref, tri, 0.005)
    assert_close("  ht", ref_ht, tri_ht, 0.005)
    assert_close(" hbt", ref_hbt, tri_hbt, 0.005)
    assert_close("  dq", ref_dq, tri_dq, 0.005)
    assert_close("  dk", ref_dk, tri_dk, 0.010)
    assert_close("  dv", ref_dv, tri_dv, 0.007)
    assert_close("  dw", ref_dw, tri_dw, 0.005)
    assert_close("  db", ref_db, tri_db, 0.005)
    assert_close("  de", ref_deta, tri_deta, 0.03)  # because the last element of the chunk
    assert_close(" de0", ref_deta[:, :14, :, :], tri_deta[:, :14, :, :], 0.008)
    assert_close(" dh0", ref_dh0, tri_dh0, 0.006)
    assert_close("dhb0", ref_dhb0, tri_dhb0, 0.005)


@pytest.mark.parametrize(
    'op',
    [
        pytest.param(chunk_ttt_linear, id="chunk"),
        pytest.param(fused_chunk_ttt_linear, id="fused_chunk"),
    ],
)
def test_tail_final_state_bias_gradient(op):
    torch.manual_seed(42)
    B, T, H, D = 1, 8, 1, 64
    q = torch.randn(B, T, H, D, device=device)
    k = F.normalize(torch.randn(B, T, H, D, device=device), p=2, dim=-1)
    v = torch.randn(B, T, H, D, device=device)
    w = torch.randn(H, D, device=device)
    b = torch.randn(H, D, device=device)
    eta = (5e-3 * torch.sigmoid(torch.randn(B, T, H, 1, device=device))).requires_grad_()
    h0 = torch.randn(B, H, D, D, device=device)
    hb0 = torch.randn(B, H, 1, D, device=device)
    dhbt = torch.randn_like(hb0)

    def loss(eta_):
        _, _, hbt = op(
            q,
            k,
            v,
            w,
            b,
            eta_,
            chunk_size=16,
            initial_state=h0,
            initial_state_bias=hb0,
            output_final_state=True,
        )
        return (hbt * dhbt).sum()

    loss(eta).backward()
    grad = eta.grad[0, -1, 0, 0]

    step = 1e-2
    eta_p = eta.detach().clone()
    eta_m = eta.detach().clone()
    eta_p[0, -1, 0, 0] += step
    eta_m[0, -1, 0, 0] -= step
    with torch.no_grad():
        grad_ref = (loss(eta_p) - loss(eta_m)) / (2 * step)
    torch.testing.assert_close(grad, grad_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    ('H', 'D', 'chunk_size', 'cu_seqlens', 'dtype'),
    [
        (2, 64, 16, [0, 15], torch.bfloat16),
        (3, 60, 32, [0, 32, 96, 160], torch.bfloat16),
        (3, 64, 64, [0, 64, 128, 192], torch.bfloat16),
    ],
)
@pytest.mark.skipif(
    os.getenv("SKIP_TEST_CHUNK_VARLEN") == "1",
    reason="Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set",
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    D: int,
    chunk_size: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    if D > 64 and check_shared_mem('hopper') is False:
        pytest.skip(reason="Current CI do not support this config")
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    eta_base = 5e-3
    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn((1, T, H, D), dtype=dtype)
    eta = torch.randn(1, T, H, 1, dtype=dtype) * eta_base
    w = torch.randn(H, D, dtype=dtype)
    b = torch.randn(H, D, dtype=dtype)
    h0 = torch.randn((N, H, D, D), dtype=torch.float32)
    hb0 = torch.randn((N, H, 1, D), dtype=torch.float32)
    q, k, v, w, b, eta, h0, hb0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, w, b, eta, h0, hb0))

    tri, tri_ht, tri_hbt = chunk_ttt_linear(
        q.clone(),
        k.clone(),
        v.clone(),
        w.clone(),
        b.clone(),
        eta.clone(),
        output_final_state=True,
        initial_state=h0.clone(),
        initial_state_bias=hb0.clone(),
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )

    ref = []
    ref_ht = []
    ref_hbt = []
    for i in range(N):
        ref_i, ref_ht_i, ref_hbt_i = chunk_ttt_linear_ref(
            q=q[:, cu_seqlens[i]:cu_seqlens[i+1]],
            k=k[:, cu_seqlens[i]:cu_seqlens[i+1]],
            v=v[:, cu_seqlens[i]:cu_seqlens[i+1]],
            w=w,
            b=b,
            eta=eta[:, cu_seqlens[i]:cu_seqlens[i+1]],
            initial_state=h0[i],
            initial_state_bias=hb0[i],
            mini_batch_size=chunk_size,
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
        ref_hbt.append(ref_hbt_i)
    ref = torch.cat(ref, 1)
    ref_ht = torch.cat(ref_ht, 0)
    ref_hbt = torch.cat(ref_hbt, 0)

    assert_close("  o", ref, tri, 0.005)
    assert_close(" ht", ref_ht, tri_ht, 0.005)
    assert_close("hbt", ref_hbt, tri_hbt, 0.005)


def test_chunk_large_bh_grid():
    torch.manual_seed(42)
    B, T, H, D, scale, chunk_size, dtype = 2048, 32, 32, 32, 0.1, 16, torch.bfloat16
    eta_base = 5e-3
    q = torch.randn(B, T, H, D, dtype=dtype, device=device).requires_grad_(True)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype).requires_grad_(True)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device).requires_grad_(True)
    w = torch.randn(H, D, dtype=dtype, device=device).requires_grad_(True)
    b = torch.randn(H, D, dtype=dtype, device=device).requires_grad_(True)
    eta = (torch.randn(B, T, H, 1, dtype=dtype, device=device) * eta_base).detach().requires_grad_(True)
    h0 = torch.randn(B, H, D, D, dtype=torch.float32, device=device).requires_grad_(True)
    hb0 = torch.randn(B, H, 1, D, dtype=torch.float32, device=device).requires_grad_(True)
    do = torch.rand_like(v)
    dht = torch.rand_like(h0)
    dhbt = torch.rand_like(hb0)

    tri, tri_ht, tri_hbt = chunk_ttt_linear(
        q,
        k,
        v,
        w,
        b,
        eta,
        scale=scale,
        output_final_state=True,
        initial_state=h0,
        initial_state_bias=hb0,
        chunk_size=chunk_size,
    )
    ((tri * do).sum() + (tri_ht * dht).sum() + (tri_hbt * dhbt).sum()).backward()
    tri_dq, tri_dk, tri_dv = q.grad.detach(), k.grad.detach(), v.grad.detach()
    tri_dw, tri_db, tri_deta = w.grad.detach(), b.grad.detach(), eta.grad.detach()
    tri_dh0, tri_dhb0 = h0.grad.detach(), hb0.grad.detach()
    tri, tri_ht, tri_hbt = tri.detach(), tri_ht.detach(), tri_hbt.detach()

    assert torch.isfinite(tri_dw).all()
    assert torch.isfinite(tri_db).all()

    for sl in (slice(None, 2), slice(-2, None)):
        q_s = q.detach()[sl].clone().requires_grad_(True)
        k_s = k.detach()[sl].clone().requires_grad_(True)
        v_s = v.detach()[sl].clone().requires_grad_(True)
        w_s = w.detach().clone().requires_grad_(True)
        b_s = b.detach().clone().requires_grad_(True)
        eta_s = eta.detach()[sl].clone().requires_grad_(True)
        h0_s = h0.detach()[sl].clone().requires_grad_(True)
        hb0_s = hb0.detach()[sl].clone().requires_grad_(True)
        ref, ref_ht, ref_hbt = chunk_ttt_linear_ref(
            q_s,
            k_s,
            v_s,
            w_s,
            b_s,
            eta_s,
            scale=scale,
            mini_batch_size=chunk_size,
            output_final_state=True,
            initial_state=h0_s,
            initial_state_bias=hb0_s,
        )
        ((ref * do[sl]).sum() + (ref_ht * dht[sl]).sum() + (ref_hbt * dhbt[sl]).sum()).backward()

        assert_close("   o", ref, tri[sl], 0.005)
        assert_close("  ht", ref_ht, tri_ht[sl], 0.005)
        assert_close(" hbt", ref_hbt, tri_hbt[sl], 0.005)
        assert_close("  dq", q_s.grad, tri_dq[sl], 0.005)
        assert_close("  dk", k_s.grad, tri_dk[sl], 0.010)
        assert_close("  dv", v_s.grad, tri_dv[sl], 0.007)
        assert_close("  de", eta_s.grad, tri_deta[sl], 0.030)
        assert_close(" de0", eta_s.grad[:, :14, :, :], tri_deta[sl][:, :14, :, :], 0.010)
        assert_close(" dh0", h0_s.grad, tri_dh0[sl], 0.007)
        assert_close("dhb0", hb0_s.grad, tri_dhb0[sl], 0.005)
