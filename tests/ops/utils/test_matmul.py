# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.utils import addmm, matmul
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('shape', 'n', 'dtype', 'noncontiguous'),
    [
        pytest.param((16, 1), 1, torch.float32, False, id='fp32-saturation'),
        pytest.param((65, 33), 17, torch.float16, False, id='fp16-partial-tiles'),
        pytest.param((2, 63, 65), 33, torch.bfloat16, False, id='bf16-batched'),
        pytest.param((129, 17), 65, torch.float32, True, id='fp32-transposed-input'),
    ],
)
def test_matmul_tanh(shape, n, dtype, noncontiguous):
    torch.manual_seed(42)
    values = torch.tensor(
        [-1000, -100, -90, -89, -20, -1, -1e-4, 0, 1e-4, 1, 20, 89, 90, 100, 1000, 0.5],
        dtype=dtype,
        device=device,
    )
    a = torch.zeros(shape, dtype=dtype, device=device)
    a[..., 0] = values[torch.arange(shape[-2], device=device) % len(values)]
    b = torch.ones((n, shape[-1]) if noncontiguous else (shape[-1], n), dtype=dtype, device=device)
    if noncontiguous:
        b = b.t()
    ref = torch.tanh(a.float() @ b.float()).to(dtype)
    tri = matmul(a=a, b=b, activation='tanh')
    assert torch.isfinite(tri).all()
    assert_close('tanh', ref, tri, 1e-5)


@pytest.mark.parametrize(
    ('shape', 'n', 'dtype', 'activation'),
    [
        pytest.param((17, 33), 65, torch.float32, '', id='identity'),
        pytest.param((2, 65, 17), 33, torch.bfloat16, 'relu', id='relu-batched'),
        pytest.param((63, 65), 17, torch.float16, 'sigmoid', id='sigmoid'),
        pytest.param((129, 17), 65, torch.float32, 'leaky_relu', id='leaky-relu'),
        pytest.param((257, 129), 1024, torch.bfloat16, '', id='multi-col-tile'),
    ],
)
def test_matmul_activation(shape, n, dtype, activation):
    torch.manual_seed(42)
    a = torch.randn(shape, dtype=dtype, device=device)
    b = torch.randn((shape[-1], n), dtype=dtype, device=device)
    ref = a.float() @ b.float()
    if activation:
        ref = {'relu': torch.relu, 'sigmoid': torch.sigmoid, 'leaky_relu': F.leaky_relu}[activation](ref)
    tri = matmul(a=a, b=b, activation=activation)
    assert_close('activation', ref.to(dtype), tri, 0.006)


@pytest.mark.parametrize(
    ('shape', 'n', 'dtype', 'bias_shape'),
    [
        pytest.param((65, 33), 17, torch.float32, (17,), id='vector-bias'),
        pytest.param((2, 63, 65), 33, torch.bfloat16, (63, 33), id='batched-matrix-bias'),
        pytest.param((2, 257, 129), 1024, torch.bfloat16, (257, 1024), id='multi-col-tile-bias'),
    ],
)
def test_addmm(shape, n, dtype, bias_shape):
    torch.manual_seed(42)
    a = torch.randn(shape, dtype=dtype, device=device)
    b = torch.randn((shape[-1], n), dtype=dtype, device=device)
    x = torch.randn(bias_shape, dtype=dtype, device=device)
    ref = (a.float() @ b.float() + x.float()).to(dtype)
    tri = addmm(x=x, a=a, b=b)
    assert_close('addmm', ref, tri, 0.006)


@pytest.mark.parametrize(
    ('alpha', 'beta', 'x_shape', 'dtype'),
    [
        pytest.param(None, None, (41,), torch.float32, id='default-1d-fp32'),
        pytest.param(2.0, None, (37, 41), torch.float32, id='alpha-2d-fp32'),
        pytest.param(None, 0.5, (41,), torch.float16, id='beta-1d-fp16'),
        pytest.param(1.5, -0.5, (37, 41), torch.bfloat16, id='signed-2d-bf16'),
        pytest.param(-2.0, 3.0, (1, 41), torch.float32, id='broadcast-1xN-fp32'),
        pytest.param(0.5, 1.25, (37, 1), torch.float16, id='broadcast-Mx1-fp16'),
        pytest.param(1.25, -0.75, (1,), torch.bfloat16, id='broadcast-1-bf16'),
        pytest.param(0.0, 0.5, (37, 41), torch.bfloat16, id='zero-alpha-bf16'),
        pytest.param(2.0, 0.0, (41,), torch.float16, id='zero-beta-fp16'),
        pytest.param(2, 3, (37, 41), torch.float32, id='int-scalars-fp32'),
    ],
)
def test_addmm_2d_scalars(alpha: float | int | None, beta: float | int | None, x_shape: tuple[int, ...], dtype: torch.dtype):
    torch.manual_seed(42)
    M, K, N = 37, 53, 41
    x = torch.randn(x_shape, device=device, dtype=dtype)
    a = torch.randn(M, K, device=device, dtype=dtype)
    b = torch.randn(K, N, device=device, dtype=dtype)

    kwargs = {}
    if alpha is not None:
        kwargs['alpha'] = alpha
    if beta is not None:
        kwargs['beta'] = beta

    ref = torch.addmm(x.float(), a.float(), b.float(), **kwargs).to(dtype)
    got = addmm(x=x, a=a, b=b, alpha=alpha, beta=beta)
    assert got.shape == (M, N)
    assert got.dtype == dtype
    assert_close('addmm_2d', ref, got, 1e-2 if dtype != torch.float32 else 1e-4)


@pytest.mark.parametrize(
    ('shape_a', 'n', 'x_shape', 'alpha', 'beta', 'dtype', 'host_noncontiguous'),
    [
        pytest.param((2, 2, 2), 2, (2, 1, 2), 1.0, 1.0, torch.float32, False, id='3d-broadcast-B1N-small-fp32'),
        pytest.param((3, 35, 49), 39, (3, 1, 39), 1.25, -0.75, torch.float32, False, id='3d-broadcast-B1N-fp32'),
        pytest.param((3, 35, 49), 39, (1, 35, 39), 0.5, 1.5, torch.bfloat16, False, id='3d-broadcast-1MN-bf16'),
        pytest.param((3, 35, 49), 39, (3, 35, 1), -1.0, 2.0, torch.float16, False, id='3d-broadcast-BM1-fp16'),
        pytest.param((3, 35, 49), 39, (3, 1, 1), 0.75, -1.25, torch.float16, False, id='3d-broadcast-B11-fp16'),
        pytest.param((3, 35, 49), 39, (1, 1, 39), -0.5, 1.25, torch.bfloat16, False, id='3d-broadcast-11N-bf16'),
        pytest.param((3, 35, 49), 39, (), 1.25, -0.75, torch.float32, False, id='3d-broadcast-scalar-fp32'),
        pytest.param((3, 35, 49), 39, (39,), 1.25, -0.75, torch.float16, True, id='3d-1d-host-contiguity-fp16'),
        pytest.param((3, 35, 49), 39, (35, 39), 1.25, -0.75, torch.bfloat16, True, id='3d-2d-host-contiguity-bf16'),
        pytest.param((3, 35, 49), 39, (3, 35, 39), 1.25, -0.75, torch.float32, True, id='3d-3d-host-contiguity-fp32'),
    ],
)
def test_addmm_3d_broadcast_and_host_contiguity(
    shape_a: tuple[int, int, int],
    n: int,
    x_shape: tuple[int, ...],
    alpha: float,
    beta: float,
    dtype: torch.dtype,
    host_noncontiguous: bool,
):
    """Verify 3D broadcastable x shapes and host-side @input_guard contiguity normalization."""
    torch.manual_seed(42)
    B, M, K = shape_a
    if host_noncontiguous:
        if len(x_shape) == 1:
            x = torch.randn(2 * n, device=device, dtype=dtype)[::2]
        elif len(x_shape) == 2:
            x = torch.randn(n, M, device=device, dtype=dtype).t()
        else:
            x = torch.randn(M, B, n, device=device, dtype=dtype).transpose(0, 1)
        a = torch.randn(M, B, K, device=device, dtype=dtype).transpose(0, 1)
        b = torch.randn(n, K, device=device, dtype=dtype).t()
    else:
        x = torch.randn(x_shape, device=device, dtype=dtype)
        a = torch.randn(B, M, K, device=device, dtype=dtype)
        b = torch.randn(K, n, device=device, dtype=dtype)

    ref = (alpha * torch.matmul(a.float(), b.float()) + beta * x.float()).to(dtype)
    got = addmm(x=x, a=a, b=b, alpha=alpha, beta=beta)
    assert got.shape == (B, M, n)
    assert got.dtype == dtype
    assert_close('addmm_3d', ref, got, 1e-2 if dtype != torch.float32 else 1e-4)


def test_addmm_invalid_x_shape_raises():
    a_2d = torch.ones(4, 3, device=device)
    a_3d = torch.ones(2, 4, 3, device=device)
    b = torch.ones(3, 5, device=device)

    with pytest.raises(RuntimeError):
        addmm(torch.ones(2, 4, 5, device=device), a_2d, b)
    with pytest.raises(RuntimeError):
        addmm(torch.ones(3, 4, 5, device=device), a_3d, b)


def test_addmm_zero_scale_and_tensor_scalars():
    o = torch.ones(4, 4, device=device)
    nan_buf = torch.full((4, 4), float('nan'), device=device)
    inf_buf = torch.full((4, 4), float('inf'), device=device)

    torch.testing.assert_close(addmm(nan_buf, o, o, alpha=2.0, beta=0.0), torch.addmm(nan_buf, o, o, alpha=2.0, beta=0.0))
    torch.testing.assert_close(addmm(inf_buf, o, o, alpha=2.0, beta=0.0), torch.addmm(inf_buf, o, o, alpha=2.0, beta=0.0))
    torch.testing.assert_close(addmm(o, nan_buf, o, alpha=0.0, beta=0.5), torch.addmm(o, nan_buf, o, alpha=0.0, beta=0.5))
    torch.testing.assert_close(addmm(o, inf_buf, o, alpha=0.0, beta=0.5), torch.addmm(o, inf_buf, o, alpha=0.0, beta=0.5))

    alpha_t = torch.tensor(2.0, device=device)
    beta_t = torch.tensor(0.5, device=device)
    zero_t = torch.tensor(0.0, device=device)
    torch.testing.assert_close(addmm(o, o, o, alpha=alpha_t, beta=beta_t), torch.addmm(o, o, o, alpha=2.0, beta=0.5))
    torch.testing.assert_close(
        addmm(nan_buf, o, o, alpha=alpha_t, beta=zero_t),
        torch.addmm(nan_buf, o, o, alpha=2.0, beta=0.0),
    )
    torch.testing.assert_close(
        addmm(o, nan_buf, o, alpha=zero_t, beta=beta_t),
        torch.addmm(o, nan_buf, o, alpha=0.0, beta=0.5),
    )
