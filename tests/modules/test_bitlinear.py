# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.modules.fused_bitlinear import BitLinear, FusedBitLinear
from fla.modules.norm.layernorm_quant import LayerNormLinearQuantFunction, weight_quant
from fla.utils import assert_close, device


def test_bitlinear_bias():
    torch.manual_seed(42)
    x = torch.randn(2, 8, 64, device=device, dtype=torch.float32)
    m_ref = BitLinear(64, 64, bias=True).to(device)
    m_fused = FusedBitLinear(64, 64, bias=True).to(device)
    with torch.no_grad():
        m_ref.bias.fill_(5.0)
        m_fused.load_state_dict(m_ref.state_dict())

    y_ref = m_ref(x)
    y_fused = m_fused(x)
    assert_close('y', y_ref, y_fused, ratio=1e-2)

    y_ref.sum().backward()
    assert m_ref.bias.grad is not None
    assert_close('bias.grad', m_ref.bias.grad, torch.full_like(m_ref.bias, 16.0), ratio=1e-5)


def _ref_activation_quant(x: torch.Tensor) -> torch.Tensor:
    scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scaled = x * scale
    y = torch.where(scaled >= 0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))
    return y.clamp(-128, 127) / scale


def _run_layernorm_linear_quant_bwd(
    x_dtype: torch.dtype,
    res_dtype: torch.dtype,
    is_rms_norm: bool,
    prenorm: bool,
    eps: float = 1e-5,
):
    torch.manual_seed(0)
    B, T, D, O = 2, 16, 128, 64
    x0 = (0.05 * torch.randn(B, T, D, device=device)).to(x_dtype)
    r0 = (64.0 + 0.05 * torch.randn(B, T, D, device=device)).to(res_dtype)
    nw0 = torch.randn(D, device=device, dtype=torch.float32) * 0.2 + 1.0
    nb0 = torch.randn(D, device=device, dtype=torch.float32) * 0.1
    lw0 = torch.randn(O, D, device=device, dtype=torch.float32) * 0.2
    lb0 = torch.randn(O, device=device, dtype=torch.float32) * 0.1
    dout = torch.randn(B, T, O, device=device, dtype=x_dtype)
    dres_out = torch.randn(B, T, D, device=device, dtype=res_dtype) if prenorm else None

    x = x0.clone().detach().requires_grad_(True)
    r = r0.clone().detach().requires_grad_(True)
    nw = nw0.clone().detach().requires_grad_(True)
    nb = nb0.clone().detach().requires_grad_(True)
    lw = lw0.clone().detach().requires_grad_(True)
    lb = lb0.clone().detach().requires_grad_(True)
    out = LayerNormLinearQuantFunction.apply(x, nw, nb, lw, lb, r, eps, prenorm, False, is_rms_norm)
    if prenorm:
        y_out, res_out = out
        loss = (y_out * dout).sum() + (res_out * dres_out).sum()
    else:
        y_out = out
        res_out = None
        loss = (y_out * dout).sum()
    loss.backward()

    xr = x0.float().clone().detach().requires_grad_(True)
    rr = r0.float().clone().detach().requires_grad_(True)
    nwr = nw0.float().clone().detach().requires_grad_(True)
    nbr = nb0.float().clone().detach().requires_grad_(True)
    lwr = lw0.float().clone().detach().requires_grad_(True)
    lbr = lb0.float().clone().detach().requires_grad_(True)

    s = xr + rr
    if is_rms_norm:
        rstd = torch.rsqrt((s * s).mean(dim=-1, keepdim=True) + eps)
        xhat = s * rstd
    else:
        mean = s.mean(dim=-1, keepdim=True)
        var = ((s - mean) ** 2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        xhat = (s - mean) * rstd
    yn = xhat * nwr + nbr
    yq = yn + (_ref_activation_quant(yn) - yn).detach()
    lwq = weight_quant(lwr.detach()).to(x_dtype).float()
    lwq_ste = lwr + (lwq - lwr).detach()
    lb_ste = lbr + (lbr.to(x_dtype).float() - lbr).detach()
    out_ref = F.linear(yq, lwq_ste, lb_ste)
    loss_ref = (out_ref * dout.float()).sum()
    if prenorm:
        loss_ref = loss_ref + (s * dres_out.float()).sum()
    loss_ref.backward()

    assert x.grad is not None and x.grad.dtype == x_dtype
    assert r.grad is not None and r.grad.dtype == res_dtype
    assert_close('out', y_out.float(), out_ref, ratio=2e-2)
    if prenorm:
        assert_close('res_out', res_out.float(), s.to(res_dtype).float(), ratio=1e-5)
    assert_close('dx', x.grad.float(), xr.grad, ratio=2e-2)
    assert_close('dres', r.grad.float(), rr.grad, ratio=2e-2)
    assert_close('dnorm_weight', nw.grad.float(), nwr.grad, ratio=2e-2)
    assert_close('dnorm_bias', nb.grad.float(), nbr.grad, ratio=2e-2)
    assert_close('dlinear_weight', lw.grad.float(), lwr.grad, ratio=2e-2)
    assert_close('dlinear_bias', lb.grad.float(), lbr.grad, ratio=2e-2)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('is_rms_norm', [False, True])
@pytest.mark.parametrize('prenorm', [False, True])
def test_layernorm_linear_quant_large_mean_residual_bwd(
    dtype: torch.dtype,
    is_rms_norm: bool,
    prenorm: bool,
):
    _run_layernorm_linear_quant_bwd(dtype, dtype, is_rms_norm=is_rms_norm, prenorm=prenorm)


@pytest.mark.parametrize(
    ('x_dtype', 'res_dtype'),
    [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_layernorm_linear_quant_mixed_residual_dtypes(
    x_dtype: torch.dtype,
    res_dtype: torch.dtype,
):
    _run_layernorm_linear_quant_bwd(x_dtype, res_dtype, is_rms_norm=False, prenorm=True)
