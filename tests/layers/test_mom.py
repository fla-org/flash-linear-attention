# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn as nn

from fla.layers.mom import MomAttention
from fla.models.cache_utils import Cache
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('T', 'shared_mem'),
    [
        pytest.param(15, False, id='T15-shared_memFalse'),
        pytest.param(64, True, id='T64-shared_memTrue'),
        pytest.param(65, False, id='T65-shared_memFalse'),
        pytest.param(65, True, id='T65-shared_memTrue'),
    ],
)
def test_train_no_grad(T: int, shared_mem: bool):
    torch.manual_seed(42)
    layer = MomAttention(
        hidden_size=64,
        head_dim=32,
        num_heads=2,
        expand_v=1,
        num_memories=2,
        topk=1,
        shared_mem=shared_mem,
    ).to(device=device, dtype=torch.float32).train()
    hidden_states = torch.randn(2, T, 64, device=device, requires_grad=True)
    reference = layer(hidden_states)[0]
    reference.sum().backward()
    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()
    with torch.no_grad():
        actual = layer(hidden_states.detach())[0]
    assert torch.isfinite(actual).all()
    assert_close('o', reference.detach(), actual, 0.006)


@pytest.mark.parametrize(
    ('T', 'topk'),
    [
        pytest.param(32, 1, id='T32-topk1'),
        pytest.param(64, 2, id='T64-topk2'),
        pytest.param(65, 1, id='T65-topk1'),
        pytest.param(100, 2, id='T100-topk2'),
    ],
)
@torch.no_grad()
def test_causal(T: int, topk: int):
    torch.manual_seed(42)
    layer = MomAttention(
        hidden_size=64,
        head_dim=32,
        num_heads=2,
        expand_v=1,
        num_memories=4,
        topk=topk,
    ).to(device=device, dtype=torch.float32).eval()
    hidden_states = torch.randn(2, T, 64, device=device)
    reference = layer(hidden_states)[0]

    # changing a future token must not affect earlier outputs
    perturbed = hidden_states.clone()
    perturbed[:, -1] = torch.randn(2, 64, device=device)
    actual = layer(perturbed)[0]
    torch.testing.assert_close(actual[:, :-1], reference[:, :-1], rtol=0, atol=1e-5)

    # the prefix can use fused_recurrent while the full sequence uses chunk
    prefix = layer(hidden_states[:, :T // 2])[0]
    assert_close('prefix', reference[:, :T // 2], prefix, 1e-3, err_atol=1e-3)


@pytest.mark.parametrize(
    'route',
    [
        pytest.param([-1, 1, -1, 1, -1, -1, -1, 1, 1, -1], id='short-memory0'),
        pytest.param([-1, 1, -1, 1, 1, 1, -1, -1, -1, 1], id='short-memory1'),
    ],
)
@torch.no_grad()
def test_cached_short_continuation_preserves_convolution_history(route):
    class FixedRouter(nn.Module):
        def forward(self, hidden_states):
            route_one = hidden_states[..., :1] > 0
            logits = torch.where(
                route_one,
                torch.tensor(8., device=hidden_states.device),
                torch.tensor(-8., device=hidden_states.device),
            )
            return torch.cat((logits, -logits), dim=-1)

    def make_layer():
        torch.manual_seed(123)
        layer = MomAttention(
            hidden_size=64,
            head_dim=32,
            num_heads=2,
            expand_v=1,
            num_memories=2,
            topk=1,
            conv_size=4,
            layer_idx=0,
        ).to(device=device, dtype=torch.float32).eval()
        layer.gate = FixedRouter().to(device=device)
        return layer

    torch.manual_seed(42)
    hidden_states = torch.randn(1, len(route), 64, device=device, dtype=torch.float32)
    hidden_states[..., 0] = torch.tensor(route, device=device, dtype=torch.float32)

    expected = make_layer()(hidden_states)[0]
    layer = make_layer()
    cache = Cache()
    actual_prefix = layer(hidden_states[:, :4], past_key_values=cache, use_cache=True)[0]
    actual_continuation = layer(hidden_states[:, 4:9], past_key_values=cache, use_cache=True)[0]
    actual_decode = layer(hidden_states[:, 9:], past_key_values=cache, use_cache=True)[0]

    assert_close('prefix', expected[:, :4], actual_prefix, 1e-5, err_atol=1e-5)
    assert_close('continuation', expected[:, 4:9], actual_continuation, 1e-5, err_atol=1e-5)
    assert_close('decode', expected[:, 9:], actual_decode, 1e-5, err_atol=1e-5)
