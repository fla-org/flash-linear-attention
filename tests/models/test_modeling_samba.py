# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.models import SambaConfig
from fla.utils import find_spec_cached

from .utils import check_forward, check_generation, create_model_and_config

# Mark (not importorskip): a fully skipped module reports "no tests collected" and exits
# with code 5, which CI per-file loops treat as a failure.
pytestmark = pytest.mark.skipif(find_spec_cached(
    "flash_attn") is None, reason="Samba attention layers require flash-attn (`pip install flash-attn --no-build-isolation`).")


@pytest.mark.parametrize('varlen', [False, True], ids=['dense', 'varlen'])
@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'use_l2warp', 'attnres_block_size', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-l2{}-bs{}-{}".format(*test))
        for test in [
            (4, 4, 1024, 18, 64,  True,  None, torch.bfloat16),
            (4, 4, 1024, 18, 64,  False, None, torch.bfloat16),
            (4, 4, 1024, 9,  128, False, None, torch.bfloat16),
            (4, 4, 1024, 18, 64,  False, 1,    torch.bfloat16),
            (4, 4, 1024, 18, 64,  False, 4,    torch.bfloat16),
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
        L,
        B,
        T,
        H,
        D,
        SambaConfig,
        use_l2warp=use_l2warp,
        attnres_block_size=attnres_block_size,
        dtype=dtype,
        varlen=varlen,
    )


@pytest.mark.parametrize('use_conv_bias', [False, True])
def test_samba_conv_bias_from_config(use_conv_bias: bool):
    L, B, T, H, D, dtype = 2, 2, 256, 4, 64, torch.bfloat16
    # attn=None keeps every layer a Mamba mixer
    kwargs = dict(attn=None, use_conv_bias=use_conv_bias)
    model, _ = create_model_and_config(SambaConfig, L, H, D, dtype, **kwargs)
    for layer in model.backbone.layers:
        mixer = layer.mixer
        assert mixer.use_conv_bias == use_conv_bias
        assert (mixer.conv1d.bias is not None) == use_conv_bias
    check_forward(L, B, T, H, D, SambaConfig, use_l2warp=False, dtype=dtype, varlen=False, **kwargs)


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 4, 2000, 18, 64, torch.float16),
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
    check_generation(L, B, T, H, D, SambaConfig, dtype)
