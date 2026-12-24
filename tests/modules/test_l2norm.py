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


@pytest.mark.parametrize(
    ('layout', 'D', 'dtype'),
    [
        ('slice_2d', 16, torch.float32),
        ('slice_2d', 1024, torch.bfloat16),
        ('expand_2d', 128, torch.float32),
        ('expand_2d', 1024, torch.bfloat16),
        ('transpose_2d', 128, torch.bfloat16),
        ('slice_3d', 1024, torch.float32),
    ],
    ids=[
        'slice_2d-D16-fp32',
        'slice_2d-D1024-bf16',
        'expand_2d-D128-fp32',
        'expand_2d-D1024-bf16',
        'transpose_2d-D128-bf16',
        'slice_3d-D1024-fp32',
    ],
)
def test_l2norm_fwd_bwd_noncontiguous(layout: str, D: int, dtype: torch.dtype):
    """l2norm_fwd and l2norm_bwd must handle 2D/3D non-contiguous and expanded tensors."""
    torch.manual_seed(42)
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

    x_ref = x.contiguous().float().requires_grad_(True)
    rstd_ref = torch.rsqrt((x_ref * x_ref).sum(-1, keepdim=True) + eps)
    y_ref_f = x_ref * rstd_ref
    dx_ref = torch.autograd.grad((y_ref_f * dy.contiguous().float()).sum(), x_ref)[0].to(dtype)
    y_ref = y_ref_f.detach().to(dtype)
    rstd_ref_flat = rstd_ref.detach().squeeze(-1)

    y_out, rstd_out = l2norm_fwd(x, eps=eps)
    assert y_out.shape == x.shape
    assert rstd_out.shape == x.shape[:-1]
    assert_close('y', y_ref, y_out, 0.005)
    assert_close('rstd', rstd_ref_flat, rstd_out, 0.005)

    y_nc = torch.cat([y_out, torch.zeros_like(y_out)], dim=-1)[..., :D]
    rstd_buf = torch.zeros((*rstd_out.shape[:-1], rstd_out.shape[-1] * 2), dtype=rstd_out.dtype, device=device)
    rstd_buf[..., ::2] = rstd_out
    rstd_nc = rstd_buf[..., ::2]

    dx_out = l2norm_bwd(y_nc, rstd_nc, dy, eps=eps)
    assert dx_out.shape == y_out.shape
    assert_close('dx', dx_ref, dx_out, 0.005)


@pytest.mark.parametrize(
    ('shape', 'grad_kind', 'max_rel_l2'),
    [
        ((65, 128), 'parallel', 0.01),
        ((65, 128), 'near_parallel', 0.01),
        ((65, 513), 'parallel', 0.01),
        ((65, 513), 'near_parallel', 0.01),
        ((1, 64), 'constant_small', 0.01),
        ((1, 160, 4, 128), 'radial_stress', 0.05),
    ],
    ids=[
        'tiled-D128-parallel',
        'tiled-D128-near-parallel',
        'row-D513-parallel',
        'row-D513-near-parallel',
        'tiled-D64-constant-small',
        'tiled-D128-radial-stress',
    ],
)
def test_l2norm_bf16_radial_gradients(shape: tuple[int, ...], grad_kind: str, max_rel_l2: float):
    """BF16 L2Norm backward must preserve radial gradients by reconstructing y in FP32 from saved x."""
    torch.manual_seed(42)
    eps = 1e-6
    if grad_kind == 'constant_small':
        x_cpu = torch.full(shape, 0.0056625, dtype=torch.bfloat16)
        g_cpu = torch.full(shape, 0.5, dtype=torch.bfloat16)
    elif grad_kind == 'radial_stress':
        x_cpu = (0.03 * torch.randn(shape)).bfloat16()
        g_cpu = x_cpu.clone()
    else:
        x_cpu = (0.003 * torch.randn(shape)).bfloat16()
        z_cpu = torch.randn(shape)
        if grad_kind == 'parallel':
            g_cpu = x_cpu.clone()
        else:
            g_cpu = (x_cpu.float() + 0.005 * 0.003 * z_cpu).bfloat16()

    x = x_cpu.to(device).requires_grad_(True)
    g = g_cpu.to(device)
    y = l2_norm(x, eps=eps)
    (dx,) = torch.autograd.grad(y, x, g)

    x_ref = x_cpu.double().requires_grad_(True)
    y_ref = x_ref * torch.rsqrt(x_ref.square().sum(-1, keepdim=True) + eps)
    (dx_ref,) = torch.autograd.grad(y_ref, x_ref, g_cpu.double())

    dx_fp64 = dx.detach().cpu().double()
    rel_l2 = (dx_fp64 - dx_ref).norm() / dx_ref.norm()
    assert dx.dtype == torch.bfloat16
    assert rel_l2.item() < max_rel_l2, f"rel_l2={rel_l2.item():.6f} >= {max_rel_l2}"
