# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.models import CombaConfig

from .utils import check_forward, create_model_and_config


@pytest.mark.parametrize(
    ('use_output_correction', 'use_inner_decay'),
    [
        pytest.param(False, False, id='no_correction-no_decay'),
        pytest.param(False, True, id='no_correction-decay'),
        pytest.param(True, False, id='correction-no_decay'),
        pytest.param(True, True, id='correction-decay'),
    ],
)
def test_comba_options_from_config(use_output_correction: bool, use_inner_decay: bool):
    torch.manual_seed(42)
    L, B, T, H, D, dtype = 2, 2, 256, 4, 64, torch.bfloat16
    kwargs = dict(
        head_dim=D,
        use_output_correction=use_output_correction,
        use_inner_decay=use_inner_decay,
        correction_factor=0.02,
    )
    model, _ = create_model_and_config(CombaConfig, L, H, D, dtype, **kwargs)
    for layer in model.model.layers:
        assert layer.attn.use_output_correction == use_output_correction
        assert layer.attn.use_inner_decay == use_inner_decay
        assert hasattr(layer.attn, 'D') == use_output_correction
        assert hasattr(layer.attn, 'decay') == use_inner_decay
        if use_output_correction:
            torch.testing.assert_close(layer.attn.D, torch.full_like(layer.attn.D, 0.02))
    check_forward(L, B, T, H, D, CombaConfig, use_l2warp=False, dtype=dtype, varlen=True, **kwargs)
