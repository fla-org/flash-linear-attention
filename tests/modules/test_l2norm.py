# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.modules.norm.l2norm import l2_norm, l2norm_bwd, l2norm_fwd
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (1, 63, 1, 60, torch.float),
            (1, 65, 2, 512, torch.float16),
            (1, 65, 2, 513, torch.bfloat16),
            (2, 500, 4, 64, torch.float),
            (2, 1000, 2, 100, torch.float),
            (3, 1024, 4, 128, torch.float),
            (4, 1024, 5, 1024, torch.float16),
            (4, 1024, 5, 1024, torch.bfloat16),
            (5, 1024, 6, 2048, torch.float16),
            (5, 1024, 6, 2048, torch.bfloat16),
            (1, 65537, 1, 128, torch.bfloat16),
            (5, 65537, 1, 64, torch.bfloat16),
        ]
    ],
)
def test_l2norm(B: int, T: int, H: int, D: int, dtype: torch.dtype):
    torch.manual_seed(42)
    x = torch.randn(B, T, H, D, dtype=dtype).to(device).requires_grad_(True)
    x = x * 0.5 + 0.3

    ref = F.normalize(x, dim=-1, p=2)
    tri = l2_norm(x)
    ref_dx = torch.autograd.grad(ref.sum(), x)[0]
    tri_dx = torch.autograd.grad(tri.sum(), x)[0]

    assert_close('y', ref, tri, 0.005)
    assert_close('dx', ref_dx, tri_dx, 0.005)


@pytest.mark.parametrize('D', [16, 128, 1024], ids=['D16', 'D128', 'D1024'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16], ids=['fp32', 'bf16'])
@pytest.mark.parametrize(
    'layout',
    ['slice_2d', 'expand_2d', 'transpose_2d', 'slice_3d'],
)
def test_l2norm_fwd_bwd_noncontiguous(D: int, dtype: torch.dtype, layout: str):
    """l2norm_fwd and l2norm_bwd must handle 2D/3D non-contiguous and expanded tensors."""
    torch.manual_seed(0)
    T = 8
    eps = 1e-6
    if layout == 'slice_2d':
        buf = torch.randn(T, 2 * D, dtype=dtype, device=device)
        x = buf[:, :D]
        dy_buf = torch.randn(T, 2 * D, dtype=dtype, device=device)
        dy = dy_buf[:, :D]
    elif layout == 'expand_2d':
        row = torch.randn(1, D, dtype=dtype, device=device)
        x = row.expand(T, D)
        dy_row = torch.randn(1, D, dtype=dtype, device=device)
        dy = dy_row.expand(T, D)
    elif layout == 'transpose_2d':
        buf = torch.randn(D, T, dtype=dtype, device=device)
        x = buf.t()
        dy_buf = torch.randn(D, T, dtype=dtype, device=device)
        dy = dy_buf.t()
    else:
        buf = torch.randn(2, 4, 2 * D, dtype=dtype, device=device)
        x = buf[:, :, :D]
        dy_buf = torch.randn(2, 4, 2 * D, dtype=dtype, device=device)
        dy = dy_buf[:, :, :D]

    x_ref = x.contiguous().float()
    rstd_ref = torch.rsqrt((x_ref * x_ref).sum(-1, keepdim=True) + eps)
    y_ref = (x_ref * rstd_ref).to(dtype)
    rstd_ref_flat = rstd_ref.squeeze(-1)

    y_out, rstd_out = l2norm_fwd(x, eps=eps)
    assert y_out.shape == x.shape
    assert rstd_out.shape == x.shape[:-1]
    assert_close('y', y_ref, y_out, 0.005)
    assert_close('rstd', rstd_ref_flat, rstd_out, 0.005)

    # Also test l2norm_bwd with non-contiguous y, dy, and strided rstd.
    y_nc = torch.cat([y_out, torch.zeros_like(y_out)], dim=-1)[..., :D]
    rstd_buf = torch.zeros((*rstd_out.shape[:-1], rstd_out.shape[-1] * 2), dtype=rstd_out.dtype, device=device)
    rstd_buf[..., ::2] = rstd_out
    rstd_nc = rstd_buf[..., ::2]

    dx_ref = l2norm_bwd(y_out.contiguous(), rstd_out.contiguous(), dy.contiguous(), eps=eps)
    dx_out = l2norm_bwd(y_nc, rstd_nc, dy, eps=eps)
    assert dx_out.shape == y_out.shape
    assert_close('dx', dx_ref, dx_out, 0.005)
