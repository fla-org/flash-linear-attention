# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import pytest
import torch

from fla.layers.complex_kda import (
    ComplexKimiDeltaAttention,
    _beta_spread_init_params,
    complex_kda_gate,
    init_complex_kda_dt_bias,
)
from fla.models.complex_kda import ComplexKDAConfig


def test_complex_kda_gate_range_and_gradients():
    z = torch.randn(2, 16, 4, 32, requires_grad=True)
    A_log = torch.zeros(4, requires_grad=True)
    dt_bias = torch.randn(4 * 32, requires_grad=True)
    lower_bound = -5.0

    sign, g = complex_kda_gate(z, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound)
    assert sign.dtype == torch.int8
    assert sign.shape == z.shape
    assert ((sign == -1) | (sign == 1)).all()
    assert g.dtype == torch.float32
    assert g.shape == z.shape
    assert (g >= lower_bound - 1e-6).all()
    assert (g <= 1e-6).all()

    g.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert A_log.grad is not None and torch.isfinite(A_log.grad).all()
    assert dt_bias.grad is not None and torch.isfinite(dt_bias.grad).all()


def test_init_complex_kda_dt_bias_shipped_and_spread():
    torch.manual_seed(0)
    dt = torch.linspace(0.001, 0.1, 256)
    lower_bound = -5.0

    shipped = init_complex_kda_dt_bias(lower_bound=lower_bound, gate_init_style="shipped", dt=dt)
    sign_shipped, g_shipped = complex_kda_gate(
        torch.zeros(1, 1, 4, 64),
        A_log=torch.zeros(4),
        dt_bias=shipped,
        lower_bound=lower_bound,
    )
    assert (sign_shipped == 1).all()
    torch.testing.assert_close(g_shipped.reshape(-1).exp(), torch.exp(-dt), rtol=1e-5, atol=1e-6)

    spread = init_complex_kda_dt_bias(lower_bound=lower_bound, gate_init_style="spread", dt=dt)
    sign_spread, g_spread = complex_kda_gate(
        torch.zeros(1, 1, 4, 64),
        A_log=torch.zeros(4),
        dt_bias=spread,
        lower_bound=lower_bound,
    )
    assert (sign_spread == -1).any()
    assert (sign_spread == 1).any()
    torch.testing.assert_close(g_spread.reshape(-1).exp(), torch.exp(-dt), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("logit_std", [0.2, 0.45, 1.2])
def test_beta_spread_init_matches_standard_width_and_modes(logit_std: float):
    weight_scale, bias = _beta_spread_init_params(logit_std)
    spread_std = weight_scale * logit_std
    q = (torch.arange(1024, dtype=torch.float64) + 0.5) / 1024
    z = math.sqrt(2.0) * torch.erfinv(2.0 * q - 1.0)

    standard_width = torch.sigmoid(logit_std * z).std(correction=0)
    spread_width = (2.0 * torch.sigmoid(spread_std * z - bias)).std(correction=0)
    assert torch.isclose(spread_width, standard_width, atol=1e-10, rtol=0)

    log3 = math.log(3.0)
    mode_residual = log3 - bias * math.tanh(bias * log3 / spread_std**2) - 0.5 * spread_std**2
    assert abs(mode_residual) < 1e-12


def test_beta_spread_init_assigns_balanced_layer_biases():
    torch.manual_seed(0)
    layer = ComplexKimiDeltaAttention(
        hidden_size=128,
        head_dim=16,
        num_heads=8,
        use_short_conv=False,
        allow_neg_eigval=True,
        beta_init_style="spread",
    )
    bias = layer.b_proj.bias
    assert bias is not None
    assert (bias < 0).sum() == (bias > 0).sum() == 4
    assert torch.allclose(bias.abs(), bias[0].abs().expand_as(bias))


def test_layer_defaults_and_validation():
    layer = ComplexKimiDeltaAttention(hidden_size=128, head_dim=16, num_heads=8)
    assert layer.allow_neg_eigval is True
    assert layer.lower_bound == -5.0
    assert layer.gate_init_style == "shipped"
    assert layer.beta_init_style == "standard"
    assert layer.b_proj.bias is None
    assert layer.q_conv1d.activation is None
    assert layer.k_conv1d.activation is None
    assert layer.v_conv1d.activation is None

    with pytest.raises(ValueError, match="requires allow_neg_eigval=True"):
        ComplexKimiDeltaAttention(
            hidden_size=128,
            head_dim=16,
            num_heads=8,
            use_short_conv=False,
            allow_neg_eigval=False,
            beta_init_style="spread",
        )
    with pytest.raises(ValueError, match="requires `allow_neg_eigval=True`"):
        ComplexKDAConfig(allow_neg_eigval=False, beta_init_style="spread")
    with pytest.raises(ValueError, match="lower_bound"):
        ComplexKimiDeltaAttention(hidden_size=128, head_dim=16, num_heads=8, lower_bound=0.0)
    with pytest.raises(ValueError, match="gate_init_style"):
        ComplexKimiDeltaAttention(hidden_size=128, head_dim=16, num_heads=8, gate_init_style="unknown")
