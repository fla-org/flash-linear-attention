# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.utils.grouped_heads import sum_grouped_heads
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-K{}-{}".format(*test))
        for test in [
            # below MIN_TRITON_BYTES: falls back to `.sum(3)`
            (2, 63, 4, 8, 64, torch.bfloat16),
            # the cases below are at least 128 MiB, so they run the Triton kernel
            # odd row count, so every row tile size leaves a partial tile
            (1, 524289, 1, 2, 64, torch.bfloat16),
            # odd group size, K not a power of two
            (1, 131072, 2, 6, 96, torch.float16),
            (4, 4096, 8, 32, 128, torch.bfloat16),
            (1, 8192, 1, 16, 256, torch.float),
            # K split across two column tiles, the last one partial
            (1, 40000, 3, 6, 320, torch.bfloat16),
        ]
    ],
)
def test_sum_grouped_heads(B: int, T: int, H: int, HV: int, K: int, dtype: torch.dtype):
    torch.manual_seed(42)
    x = torch.randn(B, T, HV, K, dtype=dtype, device=device)

    ref = x.float().view(B, T, H, HV // H, K).sum(3).to(dtype)
    tri = sum_grouped_heads(x=x, H=H)

    assert tri.shape == ref.shape and tri.dtype == ref.dtype
    assert_close('y', ref, tri, 1e-3)
