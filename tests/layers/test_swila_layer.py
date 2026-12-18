# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.layers.swila import SwitchingLinearAttention
from fla.ops.swila.naive import naive_recurrent_swila, naive_router_mi_loss
from fla.utils import assert_close, device


@pytest.mark.parametrize('num_experts', [3, 16], ids=['not-power-of-two', 'above-limit'])
def test_swila_invalid_num_experts(num_experts: int):
    with pytest.raises(ValueError, match='num_experts'):
        SwitchingLinearAttention(num_experts=num_experts)


def test_swila_projection_dims():
    torch.manual_seed(42)
    layer = SwitchingLinearAttention(hidden_size=32, expand_k=0.6, expand_v=0.85, num_heads=4)
    assert (layer.head_k_dim, layer.head_v_dim) == (4, 6)
    assert (layer.key_dim, layer.value_dim) == (16, 24)
    assert layer.pi_q_proj.out.in_features == 12
    assert layer.b_proj.up.in_features == 3
    assert layer.g_proj[0].weight.shape == (8, 32)
    assert layer.g_proj[1].weight.shape == (24, 8)


@pytest.mark.skipif(device == 'cpu', reason='SwiLA kernels require an accelerator.')
@pytest.mark.parametrize('use_gate', [False, True], ids=['no-gate', 'gate'])
def test_swila_padded_router_loss(use_gate: bool):
    torch.manual_seed(42)
    layer = SwitchingLinearAttention(
        hidden_size=32,
        expand_k=1.0,
        num_heads=2,
        use_short_conv=False,
        pi_proj_rank=16,
        b_proj_rank=8,
        mi_loss_weight=0.25,
        use_gate=use_gate,
    ).to(device).train()
    x = torch.randn(2, 7, 32, device=device, requires_grad=True)
    attention_mask = torch.arange(7, device=device) >= torch.tensor([[2], [0]], device=device)
    tri, attentions, _, tri_loss = layer(x, attention_mask=attention_mask, output_attentions=True)
    assert attentions is None
    assert torch.isfinite(tri).all() and torch.isfinite(tri_loss)
    assert torch.count_nonzero(tri[~attention_mask]) == 0

    # evaluate each sequence independently so padding cannot enter the router means
    losses = []
    for i, start in enumerate((2, 0)):
        hidden = x[i:i+1, start:]
        q, k, v = (
            F.silu(proj(hidden)).unflatten(-1, (layer.num_heads, -1))
            for proj in (layer.q_proj, layer.k_proj, layer.v_proj)
        )
        q, k = (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k))
        pi_q = layer.pi_q_proj(layer.pi_q_input_proj(hidden)).reshape(*v.shape, layer.num_experts)
        pi_k = layer.pi_k_proj(layer.pi_k_input_proj(hidden)).reshape(*v.shape, layer.num_experts)
        beta = layer.b_proj(hidden).float().sigmoid().view_as(v)
        o, _, r, rho = naive_recurrent_swila(q=q, k=k, v=v, beta=beta, pi_q=pi_q, pi_k=pi_k, initial_state=layer.init_state)
        o = F.rms_norm(o, (layer.head_v_dim,), layer.o_norm.weight, layer.o_norm.eps)
        if use_gate:
            o = o * layer.g_proj(hidden).view_as(o).sigmoid()
        ref = layer.o_proj(o.flatten(-2))
        assert_close('o', ref, tri[i:i+1, start:], 1e-5)
        losses.append(naive_router_mi_loss(r, rho, cu_seqlens=None))
    ref_loss = layer.mi_loss_weight * torch.stack(losses).mean()
    assert_close('mi', ref_loss, tri_loss, 1e-5, err_atol=2e-7)

    inputs = (x, layer.init_state, layer.b_proj.up.weight, layer.pi_q_proj.out.weight, layer.pi_k_proj.out.weight)
    ref_grads = torch.autograd.grad(ref_loss, inputs)
    tri_grads = torch.autograd.grad(tri_loss, inputs)
    assert torch.count_nonzero(tri_grads[0][~attention_mask]) == 0
    names = ('dx', 'dh0', 'db_proj.up.weight', 'dpi_q_proj.out.weight', 'dpi_k_proj.out.weight')
    for name, ref_grad, tri_grad in zip(names, ref_grads, tri_grads, strict=True):
        assert torch.isfinite(tri_grad).all(), name
        assert ref_grad.count_nonzero() > 0, name
        assert_close(name, ref_grad, tri_grad, 5e-5, err_atol=0)


@pytest.mark.skipif(device == 'cpu', reason='SwiLA kernels require an accelerator.')
@pytest.mark.parametrize('use_short_conv', [False, True], ids=['no-conv', 'short-conv'])
def test_swila_fully_padded_rows(use_short_conv: bool):
    torch.manual_seed(42)
    layer = SwitchingLinearAttention(
        hidden_size=32,
        num_heads=2,
        use_short_conv=use_short_conv,
        mi_loss_weight=0.25,
    ).to(device).train()
    x = torch.randn(3, 7, 32, device=device, requires_grad=True)
    attention_mask = torch.arange(7, device=device) >= torch.tensor([[2], [7], [0]], device=device)
    ref, _, _, ref_loss = layer(x[::2], attention_mask=attention_mask[::2])
    tri, _, _, tri_loss = layer(x, attention_mask=attention_mask)
    assert torch.count_nonzero(tri[~attention_mask]) == 0
    assert_close('o', ref, tri[::2], 1e-5)
    assert_close('mi', ref_loss, tri_loss, 1e-5, err_atol=2e-7)
    ref_dx, = torch.autograd.grad(ref_loss, x)
    tri_dx, = torch.autograd.grad(tri_loss, x)
    assert torch.count_nonzero(tri_dx[~attention_mask]) == 0
    assert_close('dx', ref_dx, tri_dx, 5e-5, err_atol=0)


@pytest.mark.skipif(device == 'cpu', reason='SwiLA kernels require an accelerator.')
def test_swila_packed_short_conv():
    torch.manual_seed(42)
    layer = SwitchingLinearAttention(hidden_size=32, num_heads=2, use_short_conv=True, mi_loss_weight=0.25).to(device).train()
    x = torch.randn(1, 12, 32, device=device, requires_grad=True)
    cu_seqlens = torch.tensor([0, 5, 12], device=device, dtype=torch.int32)
    # explicit sequence boundaries take precedence over the padding mask
    attention_mask = torch.arange(12, device=device)[None, :] >= 2
    tri, _, _, tri_loss = layer(x, attention_mask=attention_mask, cu_seqlens=cu_seqlens)
    separate = [layer(seq) for seq in x.split([5, 7], dim=1)]
    ref = torch.cat([o for o, _, _, _ in separate], dim=1)
    ref_loss = torch.stack([loss for _, _, _, loss in separate]).mean()
    assert torch.isfinite(tri).all() and torch.isfinite(tri_loss)
    assert ref_loss < 0
    assert_close('o', ref, tri, 1e-5)
    assert_close('mi', ref_loss, tri_loss, 1e-5, err_atol=2e-7)

    inputs = dict(layer.named_parameters(), x=x)
    do = torch.randn_like(tri)
    ref_grads = torch.autograd.grad((ref * do).sum() + ref_loss, inputs.values())
    tri_grads = torch.autograd.grad((tri * do).sum() + tri_loss, inputs.values())
    for name, ref_grad, tri_grad in zip(inputs, ref_grads, tri_grads, strict=True):
        assert torch.isfinite(tri_grad).all(), name
        assert_close(f'd{name}', ref_grad, tri_grad, 5e-5, err_atol=0)

    with torch.no_grad():
        eval_out, _, _, eval_loss = layer.eval()(x, cu_seqlens=cu_seqlens)
    assert eval_loss is None
    assert_close('eval output', tri, eval_out, 1e-5)


@pytest.mark.skipif(device == 'cpu', reason='SwiLA kernels require an accelerator.')
@pytest.mark.parametrize('use_short_conv', [False, True], ids=['no-conv', 'short-conv'])
def test_swila_single_expert(use_short_conv: bool):
    torch.manual_seed(42)
    layer = SwitchingLinearAttention(
        hidden_size=32,
        num_heads=2,
        num_experts=1,
        use_short_conv=use_short_conv,
        pi_proj_rank=16,
        mi_loss_weight=0.5,
    ).to(device)
    x = torch.randn(2, 7, 32, device=device)
    out, attentions, _, loss = layer(x)
    assert torch.isfinite(out).all()
    assert loss.requires_grad and loss.item() == 0
    assert attentions is None
    (out.square().mean() + loss).backward()
    assert layer.b_proj.up.weight.grad.count_nonzero() > 0
    assert all(p.grad.count_nonzero() > 0 for p in layer.g_proj.parameters())
    for name, param in layer.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        if name.startswith('pi_'):
            assert param.grad.count_nonzero() == 0, name
