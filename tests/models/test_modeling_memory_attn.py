# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.models import MemoryAttnConfig
from fla.utils import find_spec_cached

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
