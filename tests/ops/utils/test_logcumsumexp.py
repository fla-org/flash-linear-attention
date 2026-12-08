# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.utils.logcumsumexp import logcumsumexp_fwd_kernel
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('B', 'H', 'T', 'S', 'dtype'),
    [
        pytest.param(*test, id=f'B{B}-H{H}-T{T}-S{S}-{dtype}')
        for B in [2]
        for H in [4]
        for T in [1, 15, 16, 20, 33, 64, 100]
        for S in [16, 64]
        for dtype in [torch.float32, torch.float16, torch.bfloat16]
        for test in [(B, H, T, S, dtype)]
    ],
)
def test_logcumsumexp_fwd(B: int, H: int, T: int, S: int, dtype: torch.dtype):
    torch.manual_seed(42)
    s = torch.randn(B, H, T, S, dtype=dtype, device=device)
    z = torch.empty_like(s, dtype=torch.float32)
    logcumsumexp_fwd_kernel[(B * H,)](s, z, T=T, S=S)
    ref = s.float().logcumsumexp(dim=2)
    assert_close('z', ref, z, ratio=1e-4)


@pytest.mark.parametrize('T', [1, 15, 20, 33, 65])
@pytest.mark.parametrize('S', [16, 64])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_logcumsumexp_fwd_negative_partial_chunk(T: int, S: int, dtype: torch.dtype):
    """Negative log-space inputs on partial chunks must not underflow due to OOB padding."""
    B, H = 2, 4
    s = torch.full((B, H, T, S), -120.0, dtype=dtype, device=device)
    z = torch.empty_like(s, dtype=torch.float32)
    logcumsumexp_fwd_kernel[(B * H,)](s, z, T=T, S=S)
    ref = s.float().logcumsumexp(dim=2)
    assert_close('z', ref, z, ratio=1e-4)
