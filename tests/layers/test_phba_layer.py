# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.layers import PHBA
from fla.ops import SequenceLengthPlan
from fla.utils import IS_NVIDIA, assert_close, device, find_spec_cached


@pytest.mark.skipif(not IS_NVIDIA or find_spec_cached('flash_attn') is None, reason='PHBA CUDA integration')
@pytest.mark.parametrize('gated', [False, True], ids=['ungated', 'gated'])
def test_phba_layer_packed(gated):
    torch.manual_seed(42)
    layer = PHBA(
        hidden_size=128, num_heads=4, gsa_num_slots=16, qkv_bias=True,
        qk_norm=True, use_output_gate=gated, moba_chunk_size=32, moba_topk=2,
    ).to(device)
    x = torch.randn(2, 65, 128, device=device, requires_grad=True)
    packed = x.detach().reshape(1, 130, 128).requires_grad_()
    plan = SequenceLengthPlan.from_host((65, 65), x.device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        dense, weights, cache = layer(x)
        actual, packed_weights, packed_cache = layer(packed, phba_length_plan=plan)
    assert weights is cache is packed_weights is packed_cache is None
    assert actual.shape == packed.shape
    torch.testing.assert_close(actual.view_as(dense), dense, rtol=0, atol=0)
    dout = torch.randn_like(dense)
    params = tuple(layer.parameters())
    expected = torch.autograd.grad(dense, (x, *params), dout)
    grads = torch.autograd.grad(actual, (packed, *params), dout.view_as(actual))
    for name, ref, grad in zip(['input', *dict(layer.named_parameters())], expected, grads, strict=True):
        assert torch.isfinite(grad).all()
        assert_close(name, ref, grad.view_as(ref), .006)
