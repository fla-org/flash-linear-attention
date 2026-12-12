# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import warnings

import pytest
import torch
import torch.nn.functional as F

import fla.layers.attn as attn_mod
import fla.layers.bitattn as bitattn_mod
import fla.layers.memory_attn as memory_attn_mod
import fla.layers.nsa as nsa_mod
import fla.layers.parallax as parallax_mod
import fla.layers.rodimus as rodimus_mod
from fla.modules.fused_bitlinear import FusedBitLinear


def _stub_attention(q, *args, **kwargs):
    return torch.zeros_like(q)


def _stub_rotary(q, k, **kwargs):
    return q, k


def _stub_bitlinear(self, x):
    return F.linear(x, self.weight, self.bias)


@pytest.mark.parametrize(
    ('module', 'backend_attr', 'builder', 'needs_input_ids'),
    [
        pytest.param(
            attn_mod,
            'flash_attn_func',
            lambda: attn_mod.Attention(hidden_size=32, num_heads=2, layer_idx=0),
            False,
            id='attn',
        ),
        pytest.param(
            bitattn_mod,
            'flash_attn_func',
            lambda: bitattn_mod.BitAttention(hidden_size=32, num_heads=2, layer_idx=0),
            False,
            id='bitattn',
        ),
        pytest.param(
            memory_attn_mod,
            'flash_attn_func',
            lambda: memory_attn_mod.MemoryAttention(hidden_size=32, num_heads=2, vocab_size=32, layer_idx=0),
            True,
            id='memory_attn',
        ),
        pytest.param(
            nsa_mod,
            'parallel_nsa',
            lambda: nsa_mod.NativeSparseAttention(hidden_size=32, num_heads=2, num_kv_heads=2, head_dim=16, layer_idx=0),
            False,
            id='nsa',
        ),
        pytest.param(
            parallax_mod,
            'parallel_parallax',
            lambda: parallax_mod.Parallax(hidden_size=32, num_heads=2, layer_idx=0),
            False,
            id='parallax',
        ),
        pytest.param(
            rodimus_mod,
            'flash_attn_func',
            lambda: rodimus_mod.SlidingWindowSharedKeyAttention(hidden_size=32, num_heads=2, layer_idx=0),
            False,
            id='rodimus-swa',
        ),
    ],
)
def test_attention_layers_output_attentions_returns_none(
    monkeypatch,
    module,
    backend_attr,
    builder,
    needs_input_ids,
):
    monkeypatch.setattr(module, backend_attr, _stub_attention)
    monkeypatch.setattr(FusedBitLinear, 'forward', _stub_bitlinear)

    layer = builder().eval()
    monkeypatch.setattr(layer.rotary, 'forward', _stub_rotary)
    if hasattr(layer, 'm_norm'):
        monkeypatch.setattr(layer.m_norm, 'forward', lambda x: x)

    hidden_states = torch.randn(1, 4, 32)
    extra_kwargs = {'input_ids': torch.randint(0, 32, (1, 4))} if needs_input_ids else {}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        output, attentions, past_key_values = layer(
            hidden_states,
            output_attentions=True,
            **extra_kwargs,
        )

    assert caught == []
    assert output.shape == hidden_states.shape
    assert attentions is None
    assert past_key_values is None
