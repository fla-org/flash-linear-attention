# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.utils import softmax_bwd, softmax_fwd
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('layout', 'dtype'),
    [
        pytest.param('contiguous', torch.float32, id='contiguous-fp32'),
        pytest.param('contiguous', torch.bfloat16, id='contiguous-bf16'),
        pytest.param('transpose_2d', torch.float32, id='transpose_2d-fp32'),
        pytest.param('transpose_2d', torch.float16, id='transpose_2d-fp16'),
        pytest.param('transpose_batch', torch.bfloat16, id='transpose_batch-bf16'),
        pytest.param('transpose_last', torch.float16, id='transpose_last-fp16'),
        pytest.param('strided_slice', torch.float32, id='strided_slice-fp32'),
        pytest.param('expanded_dp', torch.bfloat16, id='expanded_dp-bf16'),
    ],
)
def test_softmax_fwd_bwd_layouts(layout: str, dtype: torch.dtype):
    torch.manual_seed(42)
    if layout == 'contiguous':
        x = torch.randn(2, 7, 129, device=device, dtype=dtype)
        dp = torch.randn_like(x)
    elif layout == 'transpose_2d':
        x = torch.randn(65, 33, device=device, dtype=dtype).t()
        dp = torch.randn(65, 33, device=device, dtype=dtype).t()
    elif layout == 'transpose_batch':
        x = torch.randn(5, 3, 97, device=device, dtype=dtype).transpose(0, 1)
        dp = torch.randn(5, 3, 97, device=device, dtype=dtype).transpose(0, 1)
    elif layout == 'transpose_last':
        x = torch.randn(2, 65, 19, device=device, dtype=dtype).transpose(-1, -2)
        dp = torch.randn(2, 65, 19, device=device, dtype=dtype).transpose(-1, -2)
    elif layout == 'strided_slice':
        base_x = torch.randn(6, 10, 260, device=device, dtype=dtype)
        base_dp = torch.randn(6, 10, 260, device=device, dtype=dtype)
        x = base_x[::2, 1::2, ::2]
        dp = base_dp[1::2, ::2, 1::2]
    elif layout == 'expanded_dp':
        x = torch.randn(3, 4, 71, device=device, dtype=dtype).transpose(0, 1)
        dp = torch.randn(1, 3, 71, device=device, dtype=dtype).expand_as(x)
    else:
        raise ValueError(f'Unknown layout: {layout}')

    ref_p = x.float().softmax(-1)
    tri_p = softmax_fwd(x, dtype=torch.float32)
    assert tri_p.shape == x.shape
    assert tri_p.dtype == torch.float32
    assert tri_p.is_contiguous()
    assert_close('p_fp32', ref_p, tri_p, 1e-3)

    tri_p_same = softmax_fwd(x, dtype=None)
    assert tri_p_same.dtype == dtype
    assert tri_p_same.is_contiguous()
    assert_close('p_same', ref_p.to(dtype), tri_p_same, 1e-2)

    p_in = ref_p.to(dtype)
    if layout in ('transpose_2d', 'transpose_last'):
        p_in = p_in.t().contiguous().t() if p_in.ndim == 2 else p_in.transpose(-1, -2).contiguous().transpose(-1, -2)
    ref_ds = (p_in.float() * (dp.float() - (p_in.float() * dp.float()).sum(-1, keepdim=True))).to(dtype)
    tri_ds = softmax_bwd(p_in, dp, dtype=None)
    assert tri_ds.shape == p_in.shape
    assert tri_ds.dtype == dtype
    assert tri_ds.is_contiguous()
    assert_close('ds', ref_ds, tri_ds, 1e-2)


@pytest.mark.parametrize(
    ('in_dtype', 'out_dtype', 'offset', 'max_rel_l2'),
    [
        pytest.param(torch.bfloat16, torch.float32, 1000.0, 2e-3, id='bf16-offset-fp32'),
        pytest.param(torch.float16, torch.float32, 1000.0, 2e-3, id='fp16-offset-fp32'),
        pytest.param(torch.float64, torch.float64, 1e6, 1e-8, id='fp64-offset-fp64'),
    ],
)
def test_softmax_bwd_constant_offset_precision(
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    offset: float,
    max_rel_l2: float,
):
    torch.manual_seed(42)
    N, D = 32, 4096
    logits = torch.randn((N, D), device=device, dtype=torch.float32) * 0.1
    p = torch.softmax(logits.double(), dim=-1).to(in_dtype)
    dp = (offset + torch.randn((N, D), device=device, dtype=torch.float64) * 0.5).to(in_dtype)

    p64, dp64 = p.double(), dp.double()
    ref64 = p64 * (dp64 - (p64 * dp64).sum(dim=-1, keepdim=True))
    out = softmax_bwd(p, dp, dtype=out_dtype)

    assert out.dtype == out_dtype
    assert torch.isfinite(out).all()
    rel_l2 = ((out.double() - ref64).norm() / ref64.norm()).item()
    sign_flips = int(((out.double() * ref64) < 0).sum().item())
    assert rel_l2 < max_rel_l2, f'rel_l2={rel_l2:.6e} >= {max_rel_l2:.6e}'
    assert sign_flips == 0, f'sign_flips={sign_flips}/{ref64.numel()}'

    out_zero = softmax_bwd(p, torch.zeros_like(dp), dtype=out_dtype)
    assert torch.count_nonzero(out_zero) == 0
