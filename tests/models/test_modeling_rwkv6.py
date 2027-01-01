# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.models import RWKV6Config, RWKV6Model
from fla.utils import assert_close, device

from .utils import check_forward, check_generation


@pytest.mark.parametrize('varlen', [False, True], ids=['dense', 'varlen'])
@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'use_l2warp', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-use_l2warp{}-{}".format(*test))
        for test in [
            (4, 4, 1024, 4, 64, True, torch.bfloat16),
            (4, 4, 1024, 4, 64, False, torch.bfloat16),
            (4, 4, 1024, 4, 128, False, torch.bfloat16),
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
    dtype: torch.dtype,
    varlen: bool,
):
    check_forward(L, B, T, H, D, RWKV6Config, use_l2warp=use_l2warp, dtype=dtype, varlen=varlen)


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
    check_generation(L, B, T, H, D, RWKV6Config, dtype)


@pytest.mark.parametrize('batch_size', [1, 2], ids=['single', 'batched'])
@torch.inference_mode()
def test_rwkv6_prefill_cache_storage(batch_size: int):
    torch.manual_seed(42)
    config = RWKV6Config(hidden_size=256, num_heads=4, num_hidden_layers=1, vocab_size=1024)
    model = RWKV6Model(config).to(device=device, dtype=torch.float16).eval()
    # Make both branches sensitive to the cached token even at initialization.
    model.layers[0].attn.x_bias.fill_(0.5)
    model.layers[0].ffn.key.mu.fill_(0.5)
    input_ids = torch.randint(config.vocab_size, (batch_size, 129), device=device)
    cache = model(input_ids=input_ids[:, :-1], use_cache=True, return_dict=True).past_key_values
    assert cache.get_seq_length() == 128
    for name in ('conv_state', 'ffn_state'):
        state = cache[0][name]
        assert state.shape == (batch_size, config.hidden_size)
        assert state.untyped_storage().nbytes() == state.numel() * state.element_size()

    out = model(input_ids=input_ids[:, -1:], past_key_values=cache, use_cache=True, return_dict=True)
    assert out.past_key_values.get_seq_length() == 129
    assert torch.isfinite(out.last_hidden_state).all()
    ref = model(input_ids=input_ids, use_cache=False, return_dict=True).last_hidden_state[:, -1:]
    assert_close('decode', ref.float(), out.last_hidden_state.float(), 2e-3)


@torch.inference_mode()
def test_rwkv6_packed_cache_continuation():
    torch.manual_seed(42)
    config = RWKV6Config(hidden_size=256, num_heads=4, num_hidden_layers=1, vocab_size=1024)
    model = RWKV6Model(config).to(device=device, dtype=torch.float16).eval()
    model.layers[0].attn.x_bias.fill_(0.5)
    model.layers[0].ffn.key.mu.fill_(0.5)
    ids = torch.randint(config.vocab_size, (2, 8), device=device)
    reference = model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state

    # Each sequence pauses once, then resumes from its own last token.
    cache = None
    starts = [0, 0]
    for lengths in ((3, 5), (2, 0), (0, 1), (3, 2)):
        pieces = [slice(start, start + length) for start, length in zip(starts, lengths, strict=True)]
        tokens = torch.cat([ids[i, s] for i, s in enumerate(pieces)])[None]
        expected = torch.cat([reference[i, s] for i, s in enumerate(pieces)])[None]
        cu_seqlens = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device=device)
        out = model(input_ids=tokens, cu_seqlens=cu_seqlens, past_key_values=cache, use_cache=True, return_dict=True)
        cache = out.past_key_values
        for name in ('conv_state', 'ffn_state'):
            state = cache[0][name]
            assert state.shape == (2, config.hidden_size)
            assert state.untyped_storage().nbytes() == state.nbytes
        assert_close('packed continuation', expected.float(), out.last_hidden_state.float(), 2e-3)
        starts = [s.stop for s in pieces]

    with pytest.raises(ValueError, match="one RWKV6 shift state"):
        model(
            input_ids=ids[:1, :1],
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=device),
            past_key_values=cache,
            use_cache=True,
        )


@torch.inference_mode()
def test_rwkv6_empty_packed_prefill():
    config = RWKV6Config(hidden_size=256, num_heads=4, num_hidden_layers=1, vocab_size=1024, fuse_norm=False)
    model = RWKV6Model(config).to(device=device, dtype=torch.float16).eval()
    out = model(
        input_ids=torch.empty((1, 0), device=device, dtype=torch.long),
        cu_seqlens=torch.zeros(3, device=device, dtype=torch.int32),
        use_cache=True,
        return_dict=True,
    )
    assert out.last_hidden_state.shape == (1, 0, config.hidden_size)
    assert len(out.past_key_values) == 0
