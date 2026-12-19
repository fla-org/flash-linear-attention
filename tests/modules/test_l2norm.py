# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import json

import pytest
import torch
import torch.nn.functional as F

from fla.modules.norm.l2norm import l2_norm, l2norm_bwd, l2norm_fwd
from fla.utils import IS_NPU, assert_close, device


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
    ('D', 'dtype'),
    [
        pytest.param(3, torch.float32, id='narrow-tail-fp32'),
        pytest.param(64, torch.bfloat16, id='qk-bf16'),
        pytest.param(512, torch.float16, id='tile-boundary-fp16'),
        pytest.param(513, torch.float32, id='row-tail-fp32'),
    ],
)
def test_l2norm_deterministic(D: int, dtype: torch.dtype):
    torch.manual_seed(42)
    x = torch.randn(67, D, dtype=dtype).to(device).requires_grad_(True)
    dy = torch.randn_like(x)
    x_ref = x.detach().float().requires_grad_(True)
    y_ref = x_ref * torch.rsqrt(x_ref.square().sum(-1, keepdim=True) + 1e-6)
    dx_ref = torch.autograd.grad(y_ref, x_ref, dy.float())[0]

    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        y = l2_norm(x)
        dx = torch.autograd.grad(y, x, dy)[0]
        y_repeat = l2_norm(x)
        dx_repeat = torch.autograd.grad(y_repeat, x, dy)[0]
    finally:
        torch.set_deterministic_debug_mode(previous)

    assert_close('y', y_ref.to(dtype), y, 0.005)
    assert_close('dx', dx_ref.to(dtype), dx, 0.005)
    assert torch.equal(y.view(torch.uint8), y_repeat.view(torch.uint8))
    assert torch.equal(dx.view(torch.uint8), dx_repeat.view(torch.uint8))


@pytest.mark.skipif(IS_NPU, reason="Ascend has a separate L2Norm backend")
def test_l2norm_deterministic_replay(tmp_path, run_python):
    """Replay with different cached reductions in two fresh processes."""
    outputs = []
    # at D=64 these tiles give different FP32 reduction layouts on Hopper
    for bt in (8, 128):
        directory = tmp_path / str(bt)
        directory.mkdir()
        config = dict(kwargs={"BT": bt}, num_warps=8, num_stages=3, num_ctas=1)
        for name in ("l2norm_fwd_kernel", "l2norm_bwd_kernel"):
            (directory / f"{name}.json").write_text(json.dumps({"default_config": config}))
        run_python(
            """
            import os
            from pathlib import Path

            import torch

            from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
            from fla.utils import device

            torch.manual_seed(42)
            cases = [(64, torch.float32), (64, torch.bfloat16), (513, torch.float32)]
            inputs = [
                (torch.randn(1025, D, dtype=dtype).to(device), torch.randn(1025, D, dtype=dtype).to(device))
                for D, dtype in cases
            ]

            def compute(x, dy):
                y, rstd = l2norm_fwd(x)
                return y, rstd, l2norm_bwd(y, rstd, dy)

            torch.use_deterministic_algorithms(False)
            warm = compute(*inputs[0])
            torch.use_deterministic_algorithms(True)
            fixed = [t.cpu() for x, dy in inputs for t in compute(x, dy)]
            torch.use_deterministic_algorithms(False)
            for before, after in zip(warm, compute(*inputs[0]), strict=True):
                assert torch.equal(before, after)
            torch.save(fixed, Path(os.environ['FLA_CONFIG_DIR']) / 'result.pt')
            """,
            FLA_CONFIG_DIR=str(directory),
            FLA_CACHE_MODE="default",
            TRITON_CACHE_DIR=str(directory / 'triton'),
        )
        outputs.append(torch.load(directory / 'result.pt', weights_only=True))

    for a, b in zip(*outputs, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
