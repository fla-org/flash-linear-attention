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
    ('B', 'H', 'T', 'S', 'dtype', 'fill_value'),
    [
        (2, 4, 64, 64, torch.float32, None),
        (2, 4, 15, 16, torch.float16, None),
        (2, 4, 33, 64, torch.bfloat16, None),
        (2, 4, 1, 16, torch.float32, -120.0),
        (2, 4, 20, 16, torch.float16, -120.0),
        (2, 4, 65, 64, torch.bfloat16, -120.0),
    ],
    ids=[
        'full-T64-S64-fp32-rand',
        'partial-T15-S16-fp16-rand',
        'partial-T33-S64-bf16-rand',
        'single-T1-S16-fp32-neg120',
        'partial-T20-S16-fp16-neg120',
        'partial-T65-S64-bf16-neg120',
    ],
)
def test_logcumsumexp_fwd(B: int, H: int, T: int, S: int, dtype: torch.dtype, fill_value: float | None):
    torch.manual_seed(42)
    if fill_value is None:
        s = torch.randn(B, H, T, S, dtype=dtype, device=device)
    else:
        s = torch.full((B, H, T, S), fill_value, dtype=dtype, device=device)
    z = torch.empty_like(s, dtype=torch.float32)
    logcumsumexp_fwd_kernel[(B * H,)](s, z, T=T, S=S)
    ref = s.float().logcumsumexp(dim=2)
    assert_close('z', ref, z, ratio=1e-4)


@pytest.mark.parametrize(
    ('T', 'prefix', 'S', 'dtype'),
    [
        pytest.param(16, 16, 16, torch.float32, id='all-neginf-T16-S16-fp32'),
        pytest.param(70, 70, 24, torch.float32, id='all-neginf-T70-S24-fp32'),
        pytest.param(80, 64, 16, torch.float32, id='prefix64-T80-S16-fp32'),
        pytest.param(80, 64, 24, torch.float32, id='prefix64-T80-S24-fp32'),
        pytest.param(70, 64, 16, torch.bfloat16, id='prefix64-T70-S16-bf16'),
    ],
)
def test_logcumsumexp_fwd_neginf_chunks(T: int, prefix: int, S: int, dtype: torch.dtype):
    torch.manual_seed(42)
    B, H = 2, 4
    s = torch.randn((B, H, T, S), dtype=dtype, device=device)
    # Mask every even slot over the leading chunk(s) to -inf while keeping odd slots finite,
    # exercising both all-(-inf) chunks and mixed finite/-inf columns in the same tile.
    s[:, :, :prefix, 0::2] = float('-inf')
    if prefix == T:
        s.fill_(float('-inf'))
    z = torch.empty_like(s, dtype=torch.float32)
    logcumsumexp_fwd_kernel[(B * H,)](s, z, T=T, S=S)
    ref = s.float().logcumsumexp(dim=2)

    assert not torch.isnan(z).any(), 'z contains NaN values'
    if prefix == T:
        assert torch.isneginf(z).all()
    else:
        assert torch.isneginf(z[:, :, :prefix, 0::2]).all()
        assert torch.isfinite(z[:, :, prefix:, :]).all()
        assert_close('z_tail', ref[:, :, prefix:, :], z[:, :, prefix:, :], ratio=1e-4)
        assert_close('z_odd', ref[:, :, :, 1::2], z[:, :, :, 1::2], ratio=1e-4)
