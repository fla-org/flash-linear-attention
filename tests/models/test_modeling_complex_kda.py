# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import pytest
import torch
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor

from fla.layers.complex_kda import ComplexKimiDeltaAttention, complex_kda_gate
from fla.models import ComplexKDAConfig

from .utils import check_forward, check_generation


@pytest.mark.parametrize('varlen', [False, True], ids=['dense', 'varlen'])
@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'use_l2warp', 'attnres_block_size', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-l2{}-bs{}-{}".format(*test))
        for test in [
            (4, 4, 1024, 4, 64, True, None, torch.bfloat16),
            (4, 4, 1024, 4, 64, False, None, torch.bfloat16),
            (4, 4, 1024, 4, 64, False, 1, torch.bfloat16),
            (4, 4, 1024, 4, 64, False, 4, torch.bfloat16),
        ]
    ],
)
def test_modeling(
    L: int,
    B: int,
    T: int,
    H: int,
    D: int,
    use_l2warp: bool,
    attnres_block_size: int | None,
    dtype: torch.dtype,
    varlen: bool,
):
    check_forward(
        L,
        B,
        T,
        H,
        D,
        ComplexKDAConfig,
        use_l2warp=use_l2warp,
        attnres_block_size=attnres_block_size,
        dtype=dtype,
        varlen=varlen,
    )


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 4, 2000, 8, 64, torch.float16),
        ]
    ],
)
def test_generation(
    L: int,
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    check_generation(L, B, T, H, D, ComplexKDAConfig, dtype)


@pytest.mark.parametrize('gate_init_style', ['shipped', 'spread'])
def test_initialization(init_layout, make_model, gate_init_style: str):
    torch.manual_seed(42)
    model = make_model(ComplexKDAConfig)
    with torch.device('meta'):
        layer = ComplexKimiDeltaAttention(
            hidden_size=64,
            head_dim=16,
            num_heads=4,
            use_short_conv=False,
            gate_init_style=gate_init_style,
        )
    model._init_weights(layer)
    assert all(parameter.is_meta for parameter in layer.parameters())
    layer.to_empty(device='cpu')
    with torch.no_grad():
        layer.f_proj[-1].weight.fill_(1.0)
    for name in ('A_log', 'dt_bias'):
        value = torch.full_like(getattr(layer, name), float('nan'))
        if init_layout is not None:
            mesh, placements = init_layout
            value = distribute_tensor(value, mesh, placements)
        setattr(layer, name, nn.Parameter(value))
    parameters = (layer.A_log, layer.dt_bias)
    model._init_weights(layer)
    values = []
    for parameter, actual in zip(parameters, (layer.A_log, layer.dt_bias), strict=True):
        assert actual is parameter
        if init_layout is not None:
            assert isinstance(actual, DTensor)
            assert actual.device_mesh == mesh
            assert actual.placements == placements
            actual = actual.to_local()
        assert torch.isfinite(actual).all()
        values.append(actual)
    assert torch.count_nonzero(values[0]) == 0
    assert layer.dt_bias._is_hf_initialized
    sign, g = complex_kda_gate(
        torch.zeros(1, 1, 4, 16),
        A_log=values[0],
        dt_bias=values[1],
        lower_bound=layer.lower_bound,
    )
    dt = -g.reshape(-1)
    assert ((dt >= 0.001 - 1e-5) & (dt <= 0.1 + 1e-5)).all()
    if gate_init_style == 'shipped':
        assert (sign == 1).all()
        assert torch.allclose(layer.f_proj[-1].weight, torch.ones_like(layer.f_proj[-1].weight))
    else:
        assert (sign == -1).any()
        assert (sign == 1).any()
        assert torch.allclose(layer.f_proj[-1].weight, torch.full_like(layer.f_proj[-1].weight, 0.1))
    for parameter in parameters:
        parameter._is_hf_initialized = True
    expected = [parameter.detach().clone() for parameter in parameters]
    expected_f = layer.f_proj[-1].weight.detach().clone()
    model._init_weights(layer)
    for actual, reference in zip(parameters, expected, strict=True):
        if init_layout is not None:
            actual, reference = actual.to_local(), reference.to_local()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(layer.f_proj[-1].weight, expected_f, rtol=0, atol=0)


def test_beta_spread_model_initialization():
    torch.manual_seed(0)
    config = ComplexKDAConfig(
        hidden_size=64,
        head_dim=16,
        num_heads=4,
        intermediate_size=128,
        num_hidden_layers=1,
        use_short_conv=False,
        allow_neg_eigval=True,
        beta_init_style='spread',
        fuse_norm=False,
        fuse_swiglu=False,
        fuse_cross_entropy=False,
        vocab_size=128,
    )
    from fla.models import ComplexKDAForCausalLM

    model = ComplexKDAForCausalLM(config)
    bias = model.model.layers[0].attn.b_proj.bias
    assert bias is not None
    assert (bias < 0).sum() == (bias > 0).sum() == 2
    assert torch.allclose(bias.abs(), bias[0].abs().expand_as(bias))
    assert math.isfinite(bias[0].item())
