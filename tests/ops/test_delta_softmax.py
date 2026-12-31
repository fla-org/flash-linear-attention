# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.layers.delta_softmax import DeltaSoftmaxAttention, _stiefel_polar_project
from fla.ops.delta_softmax import naive_delta_softmax_attn, naive_delta_softmax_page_log_mass, parallel_delta_softmax_attn

try:
    from fla.utils import assert_close, device

    DEV = torch.device(device)
except ImportError:
    DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def assert_close(prefix: str, ref: torch.Tensor, tri: torch.Tensor, ratio: float) -> None:
        assert torch.allclose(ref, tri, atol=ratio, rtol=ratio), f"{prefix} mismatch"


def test_zero_erasure_reduces_to_standard_gqa() -> None:
    torch.manual_seed(42)
    B, T, HQ, H, D, DE = 2, 32, 4, 2, 16, 16
    q = torch.randn(B, T, HQ, D, device=DEV)
    k = torch.randn(B, T, H, D, device=DEV)
    v = torch.randn(B, T, H, D, device=DEV)
    u = torch.randn(B, T, H, DE, device=DEV)
    w = torch.randn(B, T, H, DE, device=DEV)
    beta = torch.zeros(B, T, H, device=DEV)
    gamma = torch.ones(B, T, H, device=DEV)
    kappa = torch.full((H,), 0.25, device=DEV)

    out = parallel_delta_softmax_attn(q, k, v, u, w, beta, gamma, kappa, block_size=8)
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=True,
        enable_gqa=True,
    ).transpose(1, 2)
    assert out.device.type == DEV.type
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)


def test_spherical_cap_exact_zero_drift_outside_margin() -> None:
    B, T, H, DE = 1, 32, 2, 8
    # construct orthogonal page keys and query directions (cos == 0.0 <= kappa = 0.24)
    w = torch.zeros(B, T, H, DE, device=DEV)
    u = torch.zeros(B, T, H, DE, device=DEV)
    w[..., 0] = 1.0
    u[..., 1] = 1.0
    beta = torch.full((B, T, H), 10.0, device=DEV)
    gamma = torch.ones(B, T, H, device=DEV)
    kappa = torch.full((H,), 0.24, device=DEV)

    page_lm = naive_delta_softmax_page_log_mass(u, w, beta, gamma, kappa, block_size=8)
    assert float(page_lm.abs().max().item()) == 0.0


@pytest.mark.parametrize("T", [63, 256, 311], ids=["T63-tail", "T256-boundary", "T311-multitile"])
def test_parallel(T: int) -> None:
    torch.manual_seed(42)
    B, HQ, H, D, DE = 2, 4, 2, 16, 16
    q = torch.randn(B, T, HQ, D, device=DEV, requires_grad=True)
    k = torch.randn(B, T, H, D, device=DEV, requires_grad=True)
    v = torch.randn(B, T, H, D, device=DEV, requires_grad=True)
    u = torch.randn(B, T, H, DE, device=DEV, requires_grad=True)
    w = torch.randn(B, T, H, DE, device=DEV, requires_grad=True)
    beta = F.softplus(torch.randn(B, T, H, device=DEV)).detach().requires_grad_(True)
    gamma = torch.sigmoid(torch.randn(B, T, H, device=DEV)).detach().requires_grad_(True)
    kappa = torch.tensor([0.25, 0.35], device=DEV, requires_grad=True)
    do = torch.randn(B, T, HQ, D, device=DEV)

    inputs = (q, k, v, u, w, beta, gamma, kappa)
    names = ("dq", "dk", "dv", "du", "dw", "dbeta", "dgamma", "dkappa")

    out_p = parallel_delta_softmax_attn(q, k, v, u, w, beta, gamma, kappa, block_size=16)
    grads_p = torch.autograd.grad((out_p * do).sum(), inputs)

    out_n = naive_delta_softmax_attn(q, k, v, u, w, beta, gamma, kappa, block_size=16)
    grads_n = torch.autograd.grad((out_n * do).sum(), inputs)

    assert out_p.device.type == DEV.type
    assert_close("o", out_n, out_p, 1e-4)
    for name, gp, gn in zip(names, grads_p, grads_n):
        assert float(gn.abs().max().item()) > 1e-3, f"trivial reference gradient for {name}"
        assert_close(name, gn, gp, 1e-4)


def test_delta_softmax_layer_end_to_end() -> None:
    torch.manual_seed(42)
    layer = DeltaSoftmaxAttention(
        hidden_size=64,
        num_heads=4,
        num_kv_heads=2,
        erase_dim=16,
        block_size=8,
        evict_eps=0.01,
    ).to(DEV)
    x = torch.randn(2, 33, 64, device=DEV, requires_grad=True)
    y, _, _ = layer(x)
    assert y.shape == (2, 33, 64) and y.device.type == DEV.type
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_delta_softmax_3d_stiefel_bf16_fp16_and_arg_guards() -> None:
    torch.manual_seed(42)
    layer = DeltaSoftmaxAttention(
        hidden_size=64,
        num_heads=4,
        num_kv_heads=2,
        erase_dim=16,
        block_size=8,
        evict_eps=0.1,
    ).to(DEV)
    wq, _ = layer._effective_erase_weights()
    raw_3d = layer.w_q_erase.weight.view(2, 16, 64)
    for h in range(2):
        assert torch.allclose(wq.view(2, 16, 64)[h], _stiefel_polar_project(raw_3d[h], iters=5), atol=1e-5)

    with pytest.raises(NotImplementedError):
        layer(torch.randn(1, 16, 64, device=DEV), use_cache=True)
    with pytest.raises(NotImplementedError):
        cu_seqlens = torch.tensor([0, 16, 32], dtype=torch.int32, device=DEV)
        layer(torch.randn(1, 32, 64, device=DEV), cu_seqlens=cu_seqlens)
    with pytest.raises(ValueError):
        mask = torch.ones((2, 16), dtype=torch.long, device=DEV)
        mask[0, :3] = 0
        layer(torch.randn(2, 16, 64, device=DEV), attention_mask=mask)

    q_g = torch.randn(1, 32, 4, 16, device=DEV)
    k_g = torch.randn(1, 32, 2, 16, device=DEV)
    v_g = torch.randn(1, 32, 2, 16, device=DEV)
    u_g = torch.randn(1, 32, 2, 8, device=DEV)
    w_g = torch.randn(1, 32, 2, 8, device=DEV)
    b_g = torch.ones(1, 32, 2, device=DEV)
    g_g = torch.ones(1, 32, 2, device=DEV)
    kap_g = torch.full((2,), 0.25, device=DEV)
    with pytest.raises(NotImplementedError):
        parallel_delta_softmax_attn(
            q_g,
            k_g,
            v_g,
            u_g,
            w_g,
            b_g,
            g_g,
            kap_g,
            cu_seqlens=torch.tensor([0, 16, 32], dtype=torch.int32, device=DEV),
        )
    with pytest.raises(ValueError):
        parallel_delta_softmax_attn(q_g, k_g, v_g, u_g, w_g, b_g, g_g, torch.tensor([0.25], device=DEV))
    with pytest.raises(ValueError):
        parallel_delta_softmax_attn(q_g, k_g, v_g, u_g, w_g, b_g, g_g, kap_g, block_size=0)
    with pytest.raises(ValueError):
        parallel_delta_softmax_attn(q_g, k_g, v_g, u_g, w_g, b_g, g_g, kap_g, evict_eps=1.5)

    # mixed-dtype FP32 erase weights + BF16 hidden_states preserves FP32 precision even under autocast
    mixed_layer = DeltaSoftmaxAttention(
        hidden_size=64,
        num_heads=4,
        num_kv_heads=2,
        erase_dim=16,
        block_size=8,
    ).to(DEV).eval()
    x_mix_bf16 = torch.randn(1, 16, 64, dtype=torch.bfloat16, device=DEV)
    with torch.amp.autocast(device_type=DEV.type, dtype=torch.bfloat16):
        sigs_bf16 = mixed_layer._project_erasure(x_mix_bf16)
    sigs_fp32 = mixed_layer._project_erasure(x_mix_bf16.float())
    for s_b, s_f in zip(sigs_bf16, sigs_fp32):
        assert torch.equal(s_b, s_f)
    new_sd = (
        DeltaSoftmaxAttention(hidden_size=64, num_heads=4, num_kv_heads=2, erase_dim=16, block_size=8)
        .to(DEV)
        .state_dict()
    )
    mixed_layer.load_state_dict(new_sd, assign=True)
    wq_after, _ = mixed_layer._effective_erase_weights()
    wq_expected = _stiefel_polar_project(new_sd["w_q_erase.weight"].view(2, 16, 64), iters=5).reshape(32, 64)
    assert torch.allclose(wq_after, wq_expected, atol=1e-5)

    # bf16 layer forward + backward preserving FP32 scalar/bias parameters
    layer_bf16 = layer.to(dtype=torch.bfloat16)
    layer_bf16.w_q_erase.bias.data = layer_bf16.w_q_erase.bias.data.float()
    layer_bf16.w_k_erase.bias.data = layer_bf16.w_k_erase.bias.data.float()
    layer_bf16.raw_margin.data = layer_bf16.raw_margin.data.float()
    x_bf16 = torch.randn(2, 24, 64, dtype=torch.bfloat16, device=DEV, requires_grad=True)
    y_bf16, _, _ = layer_bf16(x_bf16)
    assert y_bf16.dtype == torch.bfloat16 and torch.isfinite(y_bf16).all()
    y_bf16.sum().backward()
    assert x_bf16.grad is not None and torch.isfinite(x_bf16.grad).all()

    # cross-head hard eviction + extreme FP16 soft read stability:
    # head 0 is strongly erased while head 1 is orthogonal, so the page survives cross-head max
    B, T, HQ, H, D, DE = 1, 16, 4, 2, 16, 8
    q = torch.randn(B, T, HQ, D, dtype=torch.float16, device=DEV)
    k = torch.randn(B, T, H, D, dtype=torch.float16, device=DEV)
    v = torch.randn(B, T, H, D, dtype=torch.float16, device=DEV)
    u = torch.zeros(B, T, H, DE, dtype=torch.float32, device=DEV)
    w = torch.zeros(B, T, H, DE, dtype=torch.float32, device=DEV)
    u[..., 0] = 1.0
    w[:, :, 0, 0] = 1.0
    w[:, :, 1, 1] = 1.0
    beta = torch.full((B, T, H), 1e4, dtype=torch.float32, device=DEV)
    gamma = torch.ones((B, T, H), dtype=torch.float32, device=DEV)
    kappa = torch.zeros((H,), dtype=torch.float32, device=DEV)

    out_fp16_soft = parallel_delta_softmax_attn(q, k, v, u, w, beta, gamma, kappa, block_size=8, evict_eps=None)
    assert torch.isfinite(out_fp16_soft).all()
    out_p_hard = parallel_delta_softmax_attn(
        q.float(),
        k.float(),
        v.float(),
        u,
        w,
        beta,
        gamma,
        kappa,
        block_size=8,
        evict_eps=0.1,
    )
    out_n_hard = naive_delta_softmax_attn(
        q.float(),
        k.float(),
        v.float(),
        u,
        w,
        beta,
        gamma,
        kappa,
        block_size=8,
        evict_eps=0.1,
    )
    assert torch.allclose(out_p_hard, out_n_hard, atol=1e-4, rtol=1e-4)
