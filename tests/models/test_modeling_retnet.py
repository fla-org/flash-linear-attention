# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.models import RetNetConfig

from .utils import check_generation, create_model_and_config


def test_short_conv_from_config():
    L, B, T, H, D, dtype = 2, 4, 512, 4, 64, torch.float16
    model, config = create_model_and_config(RetNetConfig, L, H, D, dtype, use_short_conv=True, conv_size=3)
    for layer in model.model.layers:
        assert layer.attn.use_short_conv
        assert layer.attn.q_conv1d.kernel_size == (3,)
    check_generation(L, B, T, H, D, RetNetConfig, dtype, model=model, config=config)
