# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.layers.abc import ABCAttention
from fla.models.cache_utils import Cache
from fla.utils import assert_close, device


@torch.no_grad()
def test_abc_cache_with_empty_segments():
    torch.manual_seed(42)
    layer = ABCAttention(hidden_size=64, num_heads=2, num_slots=16, layer_idx=0).to(device).eval()
    x = torch.randn(2, 5, 64, device=device)
    mask = torch.tensor([[1, 1, 0, 0, 1], [0, 0, 1, 1, 1]], device=device)
    ref, _, _ = layer(x, attention_mask=mask)
    cache = Cache()
    for start, end in [(0, 2), (2, 4), (4, 5)]:
        out, _, _ = layer(x[:, start:end], attention_mask=mask[:, :end], past_key_values=cache, use_cache=True)
        assert_close('o', ref[:, start:end], out, 0.005)
