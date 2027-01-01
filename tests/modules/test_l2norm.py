# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla import backends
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


requires_ascend = pytest.mark.skipif(device != 'npu' or backends._DISPATCH_DISABLED, reason='requires Ascend L2Norm dispatch')


def _check_parallel_dx(x, dy, eps, dx):
    # the radial eigenvalue is eps * rstd**3, even when the rounded output has unit length.
    expected = dy.double() * eps / (x.double().square().sum(-1, keepdim=True) + eps).pow(1.5)
    expected = expected.to(x.dtype)
    assert dx.dtype == x.dtype
    assert torch.isfinite(dx).all()
    assert not ((expected != 0) & (dx == 0)).any()
    assert_close('dx', expected.double(), dx.double(), 0.005)
    # the absolute shortcut and denominator smoothing in assert_close can hide the entire gradient.
    error = (dx.double() - expected.double()).norm(dim=-1)
    norm = expected.double().norm(dim=-1)
    assert torch.where(norm == 0, error == 0, error < 0.005 * norm).all()


@requires_ascend
def test_l2norm_bf16_parallel():
    x = torch.full((1, 64), 0.0056625, dtype=torch.bfloat16, device=device, requires_grad=True)
    y = l2_norm(x)
    dy = torch.full_like(y, 0.5)
    dx, = torch.autograd.grad(y, x, dy)
    _check_parallel_dx(x.detach().cpu(), dy.cpu(), 1e-6, dx.cpu())


@requires_ascend
def test_l2norm_fp32_overflow():
    """Finite gradients when either the first backward dot or the forward sum of squares overflows."""
    x = torch.tensor([[1.25], [1e37]], dtype=torch.float32).expand(2, 64).contiguous()
    dy = torch.tensor([[4e37], [1.]], dtype=torch.float32).expand_as(x).contiguous()
    inputs = x.to(device).requires_grad_()
    dx, = torch.autograd.grad(l2_norm(inputs), inputs, dy.to(device))
    _check_parallel_dx(x, dy, 1e-6, dx.cpu())


@requires_ascend
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32], ids=['bf16', 'fp32'])
def test_l2norm_grad_norm_overflow(dtype: torch.dtype):
    """The squared gradient norm overflows even though the squared projection is finite."""
    x = torch.full((1, 64), 0.125, dtype=dtype)
    dy = torch.full_like(x, 2.**61)
    inputs = x.to(device).requires_grad_()
    dx, = torch.autograd.grad(l2_norm(inputs), inputs, dy.to(device))
    _check_parallel_dx(x, dy, 1e-6, dx.cpu())


@requires_ascend
def test_l2norm_sparse_perturbation():
    """A large tangent component can hide the loss of all radial components in the row error."""
    x = torch.ones(1, 65, dtype=torch.bfloat16)
    x[:, 0] = 0.
    dy = torch.ones_like(x)
    inputs = x.to(device).requires_grad_()
    dx, = torch.autograd.grad(l2_norm(inputs), inputs, dy.to(device))
    actual = dx.cpu()
    assert actual[0, 0] == 0.125
    _check_parallel_dx(x[:, 1:], dy[:, 1:], 1e-6, actual[:, 1:])


@requires_ascend
@pytest.mark.parametrize(
    ('D', 'dtype', 'output_dtype'),
    [
        (127, torch.bfloat16, torch.float32),
        (127, torch.float32, torch.bfloat16),
        (4096, torch.float32, torch.float32),
        (4097, torch.float32, torch.bfloat16),
        (8192, torch.float32, torch.float32),
    ],
    ids=['bf16-to-fp32', 'fp32-to-bf16', 'fp32-D4096', 'fp32-to-bf16-D4097', 'fp32-D8192'],
)
def test_l2norm_parallel_input(D, dtype, output_dtype):
    """Both vectors are exactly representable in BF16, but their ratio -2/3 is not."""
    torch.manual_seed(42)
    z = torch.randint(-43, 44, (64, D))
    x = (3 * z / 64).to(dtype)
    dy = (-2 * z / 64).to(output_dtype)
    inputs = x.to(device).requires_grad_()
    y = l2_norm(inputs, output_dtype=output_dtype)
    assert y.dtype == output_dtype
    dx, = torch.autograd.grad(y, inputs, dy.to(device))
    _check_parallel_dx(x, dy, 1e-6, dx.cpu())


@requires_ascend
def test_l2norm_fp32_parallel_replay():
    """Replay with a new input and a non-binary ratio between the input and its gradient."""
    torch.manual_seed(42)
    eps = 1e-12
    x = torch.ones(128, 127, dtype=torch.float32, device=device, requires_grad=True)
    dy = torch.full_like(x, 32.)

    def step():
        return torch.autograd.grad(l2_norm(x, eps=eps), x, dy)[0]

    for _ in range(3):
        step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        dx = step()

    base = torch.randn(x.shape)
    # keep both integer multiples within 24 significant bits.
    limit = (2**24 - 1) // 3
    z = torch.randint(-limit, limit, x.shape).float() * 2**-23
    for direction, upstream in ((base, base * 32.), (z * 3, z * 2), (base, base * -16.)):
        with torch.no_grad():
            x.copy_(direction)
            dy.copy_(upstream)
        graph.replay()
        _check_parallel_dx(direction, upstream, eps, dx.cpu())

    # Replay with one parallel row so both mixed and ordinary tiles use the same capture.
    upstream = torch.randn_like(base)
    upstream[0] = base[0] * 32.
    with torch.no_grad():
        x.copy_(base)
        dy.copy_(upstream)
    graph.replay()
    actual = dx.cpu()
    _check_parallel_dx(base[:1], upstream[:1], eps, actual[:1])
    ref = base[1:].double().requires_grad_()
    out = ref * torch.rsqrt(ref.square().sum(-1, keepdim=True) + eps)
    expected, = torch.autograd.grad(out, ref, upstream[1:].double())
    assert ((actual[1:].double() - expected).norm(dim=-1) < 0.005 * expected.norm(dim=-1)).all()


@requires_ascend
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32], ids=['bf16', 'fp32'])
def test_l2norm_near_parallel(dtype: torch.dtype):
    torch.manual_seed(42)
    x = torch.randn(64, 65).to(dtype)
    dy = (x.float() + torch.randn_like(x.float()) * 0.005).to(dtype)
    inputs = x.to(device).requires_grad_()
    y = l2_norm(inputs)
    dx, = torch.autograd.grad(y, inputs, dy.to(device))
    ref = x.double().requires_grad_()
    y_ref = ref * torch.rsqrt(ref.square().sum(-1, keepdim=True) + 1e-6)
    dx_ref, = torch.autograd.grad(y_ref, ref, dy.double())
    torch.testing.assert_close(y.cpu().double(), y_ref, rtol=0.005, atol=0.)
    actual = dx.cpu().double()
    assert_close('dx', dx_ref, actual, 0.005)
    assert torch.isfinite(actual).all()
    assert not ((dx_ref.to(dtype) != 0) & (actual == 0)).any()
    assert ((actual - dx_ref).norm(dim=-1) < 0.005 * dx_ref.norm(dim=-1)).all()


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
