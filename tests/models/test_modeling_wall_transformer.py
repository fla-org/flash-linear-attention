# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.models import WallTransformerConfig, WallTransformerForCausalLM
from fla.utils import assert_close, device

from .utils import check_forward, check_generation


@pytest.mark.parametrize('varlen', [False, True], ids=['dense', 'varlen'])
@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'use_l2warp', 'use_scalar_gate', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-l2{}-sg{}-{}".format(*test))
        for test in [
            (4, 4, 1024, 4, 64,  True,  False, torch.bfloat16),
            (4, 4, 1024, 4, 64,  False, False, torch.bfloat16),
            (4, 4, 1024, 4, 128, False, False, torch.bfloat16),
            (4, 4, 1024, 4, 64,  False, True,  torch.bfloat16),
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
    use_scalar_gate: bool,
    dtype: torch.dtype,
    varlen: bool,
):
    check_forward(
        L,
        B,
        T,
        H,
        D,
        WallTransformerConfig,
        use_l2warp=use_l2warp,
        use_scalar_gate=use_scalar_gate,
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
    check_generation(L, B, T, H, D, WallTransformerConfig, dtype)


@torch.no_grad()
def test_greedy_decode_across_chunk_boundary():
    torch.manual_seed(42)
    config = WallTransformerConfig(hidden_size=128, num_hidden_layers=2, num_heads=2, num_kv_heads=1, vocab_size=256)
    model = WallTransformerForCausalLM(config).to(device=device, dtype=torch.float16).eval()
    prompt = torch.randint(3, config.vocab_size, (1, 63), device=device)
    out = model(input_ids=prompt, use_cache=True)
    logits = [out.logits[:, -1:]]
    tokens = [prompt]
    for _ in range(3):
        token = logits[-1].argmax(dim=-1)
        tokens.append(token)
        out = model(input_ids=token, past_key_values=out.past_key_values, use_cache=True)
        logits.append(out.logits)
    expected = model(input_ids=torch.cat(tokens, dim=1), use_cache=False).logits[:, -len(logits):]
    assert_close('logits', expected.float(), torch.cat(logits, dim=1).float(), 2e-3)
