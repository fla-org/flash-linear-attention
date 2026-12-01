# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.models import MemoryAttnConfig, MemoryAttnForCausalLM, MemoryAttnModel
from fla.utils import device, find_spec_cached

from .utils import check_forward, check_generation

# Mark (not importorskip): a fully skipped module reports "no tests collected" and exits
# with code 5, which CI per-file loops treat as a failure.
pytestmark = pytest.mark.skipif(
    find_spec_cached('flash_attn') is None,
    reason="MemoryAttention requires flash-attn (`pip install flash-attn --no-build-isolation`).",
)


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'use_l2warp', 'attnres_block_size', 'dtype', 'varlen'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-l2{}-bs{}-{}-varlen{}".format(*test))
        for test in [
            (4, 4, 1024, 4, 64,  True,  None, torch.bfloat16, False),
            (4, 4, 1024, 4, 64,  False, None, torch.bfloat16, False),
            (4, 4, 1024, 4, 64,  False, None, torch.bfloat16, True),
            (4, 4, 1024, 4, 128, False, None, torch.bfloat16, True),
            (4, 4, 1024, 4, 64,  False, 1,    torch.bfloat16, True),
            (4, 4, 1024, 4, 64,  False, 4,    torch.bfloat16, True),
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
        L=L,
        B=B,
        T=T,
        H=H,
        D=D,
        config_class=MemoryAttnConfig,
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
    check_generation(
        L=L,
        B=B,
        T=T,
        H=H,
        D=D,
        config_class=MemoryAttnConfig,
        dtype=dtype,
    )


def test_inputs_embeds_unsupported(make_model):
    model = make_model(MemoryAttnConfig)
    ids = torch.randint(0, 64, (2, 8))
    with pytest.raises(ValueError, match='requires `input_ids`'):
        model(inputs_embeds=model.get_input_embeddings()(ids))


@pytest.mark.parametrize('model_cls', [MemoryAttnForCausalLM, MemoryAttnModel], ids=['causal_lm', 'base_model'])
def test_resize_token_embeddings(model_cls):
    torch.manual_seed(42)
    config = MemoryAttnConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_heads=2,
        num_kv_heads=1,
        vocab_size=128,
        intermediate_size=256,
        fuse_cross_entropy=False,
    )
    model = model_cls(config).to(device=device, dtype=torch.bfloat16)
    layers = model.base_model.layers
    layers[1].attn.m_proj.weight.requires_grad_(False)
    original = [layer.attn.m_proj.weight.detach().clone() for layer in layers]

    model.resize_token_embeddings(new_num_tokens=155, pad_to_multiple_of=8, mean_resizing=False)
    assert model.config.vocab_size == model.vocab_size == model.base_model.vocab_size == 160
    for layer, weight, expected_grad in zip(layers, original, (True, False), strict=True):
        assert layer.attn.m_proj.num_embeddings == 160
        assert layer.attn.m_proj.weight.shape == (160, layer.attn.kv_dim)
        assert layer.attn.m_proj.weight.requires_grad is expected_grad
        torch.testing.assert_close(layer.attn.m_proj.weight[:128], weight, rtol=0, atol=0)

    ids = torch.arange(144, 160, device=device, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        assert torch.isfinite(model(input_ids=ids, use_cache=False)[0]).all()

    model.resize_token_embeddings(new_num_tokens=100, mean_resizing=False)
    assert model.config.vocab_size == model.vocab_size == model.base_model.vocab_size == 100
    for layer, weight, expected_grad in zip(layers, original, (True, False), strict=True):
        assert layer.attn.m_proj.num_embeddings == 100
        assert layer.attn.m_proj.weight.shape == (100, layer.attn.kv_dim)
        assert layer.attn.m_proj.weight.requires_grad is expected_grad
        torch.testing.assert_close(layer.attn.m_proj.weight, weight[:100], rtol=0, atol=0)
