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
    ('B', 'H', 'T', 'S', 'neginf_prefix', 'dtype'),
    [
        pytest.param(1, 2, 64, 16, 32, torch.float32, id='chunk-prefix-T64-P32-fp32'),
        pytest.param(1, 2, 96, 32, 64, torch.bfloat16, id='chunk-prefix-T96-P64-bf16'),
        pytest.param(1, 2, 70, 16, 1, torch.float32, id='row-prefix-T70-P1-fp32'),
        pytest.param(1, 2, 65, 16, 64, torch.float16, id='all-neginf-T65-P64-fp16'),
    ],
)
def test_logcumsumexp_neginf(
    B: int,
    H: int,
    T: int,
    S: int,
    neginf_prefix: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    s = torch.randn(B, H, T, S, dtype=dtype, device=device)
    s[:, :, :neginf_prefix, :] = float('-inf')
    if neginf_prefix == 1:
        # Finite prefix in an earlier chunk followed by an all-(-inf) chunk must keep the finite running logsumexp.
        s[:, :, 32:64, :] = float('-inf')

    z = torch.empty_like(s, dtype=torch.float32)
    logcumsumexp_fwd_kernel[(B * H,)](s, z, T=T, S=S)
    ref = s.float().logcumsumexp(dim=2)

    assert not torch.isnan(z).any()
    assert torch.equal(torch.isneginf(z), torch.isneginf(ref))
    finite = torch.isfinite(ref)
    assert_close('z', ref[finite], z[finite], ratio=1e-4)
