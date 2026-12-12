# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.layers.comba import Comba
from fla.layers.delta_net import DeltaNet
from fla.layers.gated_deltanet import GatedDeltaNet
from fla.layers.gated_deltaproduct import GatedDeltaProduct
from fla.layers.gla import GatedLinearAttention
from fla.layers.gsa import GatedSlotAttention
from fla.layers.hgrn2 import HGRN2Attention
from fla.layers.kda import KimiDeltaAttention
from fla.layers.lightnet import LightNetAttention
from fla.layers.linear_attn import LinearAttention
from fla.layers.mamba2 import Mamba2
from fla.layers.momentum_deltanet import MomentumDeltaNet
from fla.layers.multiscale_retention import MultiScaleRetention
from fla.layers.precond_gated_deltanet import PrecondGatedDeltaNet
from fla.layers.precond_kda import PrecondKDA
from fla.layers.rwkv6 import RWKV6Attention
from fla.layers.rwkv7 import RWKV7Attention
from fla.layers.simple_gla import SimpleGatedLinearAttention

# hidden_size * expand is an integer only in floating-point representation
_EXPAND_LAYERS = [
    GatedLinearAttention, GatedSlotAttention, LinearAttention,
    SimpleGatedLinearAttention, MultiScaleRetention, DeltaNet, RWKV6Attention,
]


@pytest.mark.parametrize("layer_cls", _EXPAND_LAYERS)
def test_expand_dim_rounding(layer_cls):
    """`hidden_size * expand` that is an integer up to fp error must round, not truncate."""
    # 100 * 0.58 == 57.999...: must round to 58 (truncating to 57 was the bug)
    layer = layer_cls(hidden_size=100, expand_k=0.58, expand_v=0.5, num_heads=1)
    assert layer.key_dim == 58


@pytest.mark.parametrize("layer_cls", _EXPAND_LAYERS)
def test_expand_dim_rejects_non_integer(layer_cls):
    """A truly non-integer `hidden_size * expand` must fail loudly instead of being used silently."""
    # 101 * 0.58 == 58.58: not an integer
    with pytest.raises(AssertionError):
        layer_cls(hidden_size=101, expand_k=0.58, expand_v=0.5, num_heads=1)


def test_rwkv7_head_dim_divisibility():
    RWKV7Attention(hidden_size=1000, head_dim=None, num_heads=5)
    with pytest.raises(AssertionError):
        RWKV7Attention(hidden_size=1000, head_dim=None, num_heads=6)
    RWKV7Attention(hidden_size=1000, head_dim=100)
    with pytest.raises(AssertionError):
        RWKV7Attention(hidden_size=1000, head_dim=64)


@pytest.mark.parametrize("value_dim", [64, 256])
def test_rwkv7_value_dim_init(value_dim: int):
    torch.manual_seed(42)
    layer = RWKV7Attention(hidden_size=128, head_dim=32, value_dim=value_dim, layer_idx=1, num_hidden_layers=2)
    bias = layer.v_lora(torch.zeros(1, 1, 128)).squeeze()
    assert bias.shape == (value_dim,)
    assert torch.isfinite(bias).all()
    assert bias[0].item() == pytest.approx(0.93, abs=1e-6)
    assert bias[-1].item() == pytest.approx(0.53, abs=1e-6)


def test_mamba2_n_groups_divisibility():
    Mamba2(hidden_size=512, n_groups=4)
    with pytest.raises(ValueError, match="n_groups"):
        Mamba2(hidden_size=512, n_groups=3)


def test_hgrn2_state_size():
    layer = HGRN2Attention(hidden_size=64, expand_ratio=2, use_short_conv=False)
    assert layer.state_size() == 128


@pytest.mark.parametrize("mode", ['chunk', 'fused_recurrent'])
def test_lightnet_supported_modes(mode: str):
    """Every mode accepted by `__init__` must be dispatchable by `forward`."""
    layer = LightNetAttention(mode=mode, hidden_size=64, num_heads=2, expand_ratio=8)
    assert layer.mode == mode


def test_lightnet_rejects_undispatchable_mode():
    # `LightNetAttention.forward` has no `fused_chunk` branch, so accepting it deferred the
    # failure to a forward that raises `Not supported mode` once the sequence passes 64 tokens
    with pytest.raises(AssertionError, match="Not supported mode"):
        LightNetAttention(mode='fused_chunk', hidden_size=64, num_heads=2, expand_ratio=8)


@pytest.mark.parametrize(
    ('layer_cls', 'num_heads', 'num_v_heads'),
    [
        (Comba, 4, 2),
        (GatedDeltaNet, 4, 0),
        (GatedDeltaProduct, 4, 2),
        (KimiDeltaAttention, 4, 0),
    ],
)
def test_gva_layers_reject_fewer_or_zero_v_heads(layer_cls, num_heads: int, num_v_heads: int):
    with pytest.raises(ValueError):
        layer_cls(hidden_size=64, head_dim=16, num_heads=num_heads, num_v_heads=num_v_heads, expand_v=1)


@pytest.mark.parametrize(
    ('layer_cls', 'num_heads', 'num_v_heads'),
    [
        (MomentumDeltaNet, 4, 6),
        (PrecondGatedDeltaNet, 4, 6),
        (PrecondKDA, 4, 6),
    ],
)
def test_gva_layers_reject_non_divisible_v_heads(layer_cls, num_heads: int, num_v_heads: int):
    with pytest.raises(ValueError):
        layer_cls(hidden_size=64, head_dim=16, num_heads=num_heads, num_v_heads=num_v_heads, expand_v=1)


@pytest.mark.parametrize(
    'layer_cls',
    [Comba, GatedDeltaNet, GatedDeltaProduct, KimiDeltaAttention, MomentumDeltaNet, PrecondGatedDeltaNet, PrecondKDA],
)
def test_gva_layers_accept_valid_gva_heads(layer_cls):
    layer = layer_cls(hidden_size=64, head_dim=16, num_heads=4, num_v_heads=8, expand_v=1)
    assert layer.num_heads == 4
    assert layer.num_v_heads == 8
