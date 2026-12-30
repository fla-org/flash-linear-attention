# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.models import (
    ABCConfig,
    BitNetConfig,
    CombaConfig,
    DeltaFormerConfig,
    DeltaNetConfig,
    GSAConfig,
    HGRN2Config,
    HGRNConfig,
    LinearAttentionConfig,
    MesaNetConfig,
    MLAConfig,
    NSAConfig,
    RetNetConfig,
)
from fla.utils import device_name, find_spec_cached

from .utils import check_forward, check_generation, create_model_and_config

pytestmark = pytest.mark.skipif(device_name == 'cpu', reason='Model kernels require an accelerator.')

REQUIRES_FLASH_ATTN = pytest.mark.skipif(find_spec_cached('flash_attn') is None, reason='Attention requires flash-attn.')

MODEL_CONFIGS = [
    ABCConfig,
    pytest.param(BitNetConfig, marks=REQUIRES_FLASH_ATTN),
    CombaConfig,
    pytest.param(DeltaFormerConfig, marks=REQUIRES_FLASH_ATTN),
    DeltaNetConfig,
    GSAConfig,
    HGRNConfig,
    HGRN2Config,
    LinearAttentionConfig,
    MesaNetConfig,
    pytest.param(MLAConfig, marks=REQUIRES_FLASH_ATTN),
    pytest.param(NSAConfig, marks=REQUIRES_FLASH_ATTN),
    RetNetConfig,
]


@REQUIRES_FLASH_ATTN
def test_deltaformer_cache_default():
    torch.manual_seed(42)
    model, config = create_model_and_config(DeltaFormerConfig, L=1, H=2, D=64, dtype=torch.bfloat16, vocab_size=128)
    model.eval()
    input_ids = torch.randint(0, config.vocab_size, (1, 64), device=device_name)

    assert config.use_cache is False
    assert model.config.use_cache is False
    with torch.no_grad():
        default_outputs = model(input_ids)
        explicit_outputs = model(input_ids, use_cache=False)

    assert default_outputs.past_key_values is None
    assert explicit_outputs.past_key_values is None
    torch.testing.assert_close(default_outputs.logits, explicit_outputs.logits)


@pytest.mark.parametrize('config_class', MODEL_CONFIGS, ids=lambda cls: cls.model_type)
@pytest.mark.parametrize('varlen', [False, True], ids=['dense', 'varlen'])
@pytest.mark.parametrize(
    ('L', 'B', 'T', 'H', 'D', 'use_l2warp', 'attnres_block_size', 'dtype'),
    [
        pytest.param(*case, id='L{}-B{}-T{}-H{}-D{}-l2{}-bs{}-{}'.format(*case))
        for case in [
            (4, 4, 1024, 4, 64, True, None, torch.bfloat16),
            (4, 4, 1024, 4, 64, False, None, torch.bfloat16),
            (4, 4, 1024, 4, 128, False, None, torch.bfloat16),
            (4, 4, 1024, 4, 64, False, 1, torch.bfloat16),
            (4, 4, 1024, 4, 64, False, 4, torch.bfloat16),
        ]
    ],
)
def test_forward(config_class, varlen, L, B, T, H, D, use_l2warp, attnres_block_size, dtype):
    check_forward(
        L=L,
        B=B,
        T=T,
        H=H,
        D=D,
        config_class=config_class,
        use_l2warp=use_l2warp,
        attnres_block_size=attnres_block_size,
        dtype=dtype,
        varlen=varlen,
    )


@pytest.mark.parametrize('config_class', MODEL_CONFIGS, ids=lambda cls: cls.model_type)
def test_generation(config_class):
    check_generation(L=2, B=4, T=2000, H=8, D=64, config_class=config_class, dtype=torch.float16)


def test_retnet_short_conv_from_config():
    torch.manual_seed(42)
    L, B, T, H, D, dtype = 2, 4, 512, 4, 64, torch.float16
    model, config = create_model_and_config(RetNetConfig, L, H, D, dtype, use_short_conv=True, conv_size=3)
    for layer in model.model.layers:
        assert layer.attn.use_short_conv
        assert layer.attn.q_conv1d.kernel_size == (3,)
    check_generation(L, B, T, H, D, RetNetConfig, dtype, model=model, config=config)
