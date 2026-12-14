# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.layers.hgrn import HGRNAttention
from fla.models.cache_utils import Cache
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('mode', 'use_short_conv'),
    [
        pytest.param('chunk', False, id='chunk'),
        pytest.param('chunk', True, id='chunk-short-conv'),
        pytest.param('fused_recurrent', False, id='fused-recurrent'),
        pytest.param('fused_recurrent', True, id='fused-recurrent-short-conv'),
    ],
)
def test_hgrn_padding_invariance(mode: str, use_short_conv: bool):
    torch.manual_seed(42)
    B, T, D = 2, 130, 64
    pad_start, pad_end = 120, 128
    layer = HGRNAttention(
        mode=mode,
        hidden_size=D,
        use_short_conv=use_short_conv,
        layer_idx=1,
    ).to(device=device, dtype=torch.float32).eval()
    lower_bound = torch.full((D,), 0.1, device=device)

    hidden_states = torch.randn(B, T, D, device=device)
    varied = hidden_states.clone()
    varied[:, pad_start:pad_end] = torch.randn(B, pad_end - pad_start, D, device=device)
    attention_mask = torch.ones(B, T, dtype=torch.long, device=device)
    attention_mask[:, pad_start:pad_end] = 0
    unpadded = torch.cat([hidden_states[:, :pad_start], hidden_states[:, pad_end:]], dim=1)
    continuation = torch.randn(B, 5, D, device=device)

    with torch.no_grad():
        cache_a, cache_b, cache_ref = Cache(), Cache(), Cache()
        out_a, _, _ = layer(
            hidden_states,
            attention_mask=attention_mask,
            past_key_values=cache_a,
            use_cache=True,
            lower_bound=lower_bound,
        )
        out_b, _, _ = layer(
            varied,
            attention_mask=attention_mask,
            past_key_values=cache_b,
            use_cache=True,
            lower_bound=lower_bound,
        )
        out_ref, _, _ = layer(unpadded, past_key_values=cache_ref, use_cache=True, lower_bound=lower_bound)

        state_a = cache_a[layer.layer_idx]['recurrent_state']
        state_b = cache_b[layer.layer_idx]['recurrent_state']
        state_ref = cache_ref[layer.layer_idx]['recurrent_state']

        cont_a, _, _ = layer(continuation, past_key_values=cache_a, use_cache=True, lower_bound=lower_bound)
        cont_b, _, _ = layer(continuation, past_key_values=cache_b, use_cache=True, lower_bound=lower_bound)
        cont_ref, _, _ = layer(continuation, past_key_values=cache_ref, use_cache=True, lower_bound=lower_bound)

    # changing only the masked fillings must not leak into later outputs or cached states
    assert_close('post-pad', out_a[:, pad_end:], out_b[:, pad_end:], 0.005)
    assert_close('recurrent-state', state_a, state_b, 0.005)
    assert_close('continuation', cont_a, cont_b, 0.005)

    # padding must also be a no-op against removing the masked span entirely, so the
    # forget gate cannot decay the warm state and short convs cannot shift in zeros
    assert_close('post-pad-ref', out_a[:, pad_end:], out_ref[:, pad_start:], 0.005)
    assert_close('recurrent-state-ref', state_a, state_ref, 0.005)
    assert_close('continuation-ref', cont_a, cont_ref, 0.005)
