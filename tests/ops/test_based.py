# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.based import fused_chunk_based, parallel_based
from fla.ops.based.naive import naive_parallel_based
from fla.ops.based.normalize import BasedNormalizeFunction
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 65, 3, 16, torch.bfloat16),
            (1, 129, 2, 16, torch.float16),
            (1, 33, 2, 32, torch.float16),
            (1, 65, 2, 16, torch.float16),
            (1, 65, 2, 24, torch.float16),
            (1, 65, 2, 257, torch.float16),
            (1, 63, 1, 60, torch.float16),
            (3, 111, 2, 64, torch.float16),
            (3, 1024, 4, 100, torch.float16),
            (3, 1024, 8, 128, torch.float16),
            (4, 2048, 8, 256, torch.float16),
        ]
    ],
)
@pytest.mark.smoke
def test_based(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    # the ops take [B, T, H, D]; the naive reference attends over dim -2, so it gets [B, H, T, D]
    q = torch.randn((B, T, H, 16), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, 16), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    do = torch.randn_like(v)
    # the reference runs in fp32 so the tolerances below measure the kernels' error
    ref = naive_parallel_based(*(x.float().transpose(1, 2) for x in (q, k, v)), use_norm=True).transpose(1, 2)
    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None

    for fn in (parallel_based, fused_chunk_based):
        tri = fn(q, k, v, use_norm=True)
        tri.backward(do)
        tri_dq, q.grad = q.grad.clone(), None
        tri_dk, k.grad = k.grad.clone(), None
        tri_dv, v.grad = v.grad.clone(), None

        assert_close(f'{fn.__name__} o', ref, tri, 0.005)
        assert_close(f'{fn.__name__} dq', ref_dq, tri_dq, 0.005)
        assert_close(f'{fn.__name__} dk', ref_dk, tri_dk, 0.005)
        assert_close(f'{fn.__name__} dv', ref_dv, tri_dv, 0.005)


@pytest.mark.smoke
def test_based_fp16_normalization_overflow():
    # Issue #1763: In float16, Based attention numerators and denominators can exceed
    # 65504 for long sequences (e.g. 128 tokens with large activation magnitude),
    # causing inf / inf = nan if cast to fp16 before normalization division.
    shape = (1, 128, 1, 16)
    for fn in (parallel_based, fused_chunk_based):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            q = torch.full(shape, 3.0, dtype=dtype, device=device, requires_grad=True)
            k = torch.full_like(q, 3.0, requires_grad=True)
            v = torch.ones_like(q, requires_grad=True)
            out = fn(q, k, v, use_norm=True)
            assert out.dtype == dtype, f"{fn.__name__} {dtype} output dtype mismatch: got {out.dtype}"
            assert torch.isfinite(out).all(), f"{fn.__name__} {dtype} produced non-finite output"
            assert torch.allclose(out, torch.ones_like(out), atol=0.01, rtol=0.01), f"{fn.__name__} {dtype} output not ~1"
            loss = out.sum()
            loss.backward()
            assert torch.isfinite(q.grad).all(), f"{fn.__name__} {dtype} q.grad non-finite"
            assert torch.isfinite(k.grad).all(), f"{fn.__name__} {dtype} k.grad non-finite"
            assert torch.isfinite(v.grad).all(), f"{fn.__name__} {dtype} v.grad non-finite"


@pytest.mark.parametrize("fn", [parallel_based, fused_chunk_based])
@pytest.mark.parametrize(("T", "use_norm"), [(128, True), (128, False), (129, False)])
def test_based_backward_last_row(fn, T, use_norm):
    shape = (1, T, 2, 16)
    magnitude = 3.0 if use_norm else 0.125
    q = torch.full(shape, magnitude, dtype=torch.float16, device=device, requires_grad=True)
    pattern = torch.arange(T, device=device).remainder(4) * 0.5
    # Keep the logits equal while giving the last query a nonzero gradient.
    shift = ((pattern >= 1).to(q.dtype) - 0.5).view(1, T, 1) * magnitude
    k = torch.full_like(q, magnitude)
    k[..., 0] += shift
    k[..., 1] -= shift
    k.requires_grad_()
    v = pattern.to(q.dtype).view(1, T, 1, 1).expand(shape).contiguous().requires_grad_()
    inputs = (q, k, v)
    ref = naive_parallel_based(*(x.float().transpose(1, 2) for x in inputs), use_norm=use_norm).transpose(1, 2)
    out = fn(*inputs, use_norm=use_norm)
    if use_norm:
        torch.testing.assert_close(out[:, -1], torch.full_like(out[:, -1], 0.75))
    assert_close("o", ref, out, 0.005)
    ref_grads = torch.autograd.grad(ref[:, -1].sum(), inputs)
    grads = torch.autograd.grad(out[:, -1].sum(), inputs)
    for name, reference, actual in zip(("dq", "dk", "dv"), ref_grads, grads, strict=True):
        assert_close(name, reference, actual, 0.005)


@pytest.mark.smoke
def test_based_normalize_backward_fp32_accumulation():
    # Issue #2214: Accumulating dz in O.dtype (fp16/bf16) either fails Triton loop-type
    # checks or overflows / stagnates on low-precision inputs, and downcasting dy to
    # o.dtype loses fp32 upstream gradient precision.
    # 1. FP16 o + FP32 z: sum of 256 terms exceeds fp16 max (65504)
    o = torch.full((4, 256), 10.0, device=device, dtype=torch.float16, requires_grad=True)
    z = torch.full((4,), 0.5, device=device, dtype=torch.float32, requires_grad=True)
    y = BasedNormalizeFunction.apply(o, z, torch.float16)
    dy = torch.full_like(y, 10.0)
    y.backward(dy)

    o_ref = o.detach().float().requires_grad_(True)
    z_ref = z.detach().float().requires_grad_(True)
    (o_ref / (z_ref.unsqueeze(-1) + 1e-6)).backward(dy.float())
    assert torch.isfinite(z.grad).all()
    assert_close('fp16_overflow do', o_ref.grad, o.grad, 0.005)
    assert_close('fp16_overflow dz', z_ref.grad, z.grad, 0.005)

    # 2. Multi-block FP16 o + FP16 z: first block overflows fp16 max but final sum fits
    o = torch.full((4, 512), 10.0, device=device, dtype=torch.float16, requires_grad=True)
    z = torch.full((4,), 0.5, device=device, dtype=torch.float16, requires_grad=True)
    y = BasedNormalizeFunction.apply(o, z, torch.float16)
    dy = torch.cat([
        torch.full((4, 256), 10.0, device=device, dtype=torch.float16),
        torch.full((4, 256), -9.0, device=device, dtype=torch.float16),
    ], dim=-1)
    y.backward(dy)

    o_ref = o.detach().float().requires_grad_(True)
    z_ref = z.detach().float().requires_grad_(True)
    (o_ref / (z_ref.unsqueeze(-1) + 1e-6)).backward(dy.float())
    assert torch.isfinite(z.grad).all()
    assert_close('fp16_multiblock do', o_ref.grad, o.grad, 0.005)
    assert_close('fp16_multiblock dz', z_ref.grad, z.grad, 0.005)

    # 3. BF16 o + FP32 z: large first lane plus many unit lanes avoids bf16 stagnation
    o = torch.full((4, 512), 1.0, device=device, dtype=torch.bfloat16, requires_grad=True)
    z = torch.full((4,), 1.0, device=device, dtype=torch.float32, requires_grad=True)
    y = BasedNormalizeFunction.apply(o, z, torch.bfloat16)
    dy = torch.full_like(y, 1.0)
    dy[:, 0] = 512.0
    y.backward(dy)

    o_ref = o.detach().float().requires_grad_(True)
    z_ref = z.detach().float().requires_grad_(True)
    (o_ref / (z_ref.unsqueeze(-1) + 1e-6)).backward(dy.float())
    assert_close('bf16_stagnation do', o_ref.grad, o.grad, 0.005)
    assert_close('bf16_stagnation dz', z_ref.grad, z.grad, 0.005)

    # 4. FP32 dy with FP16 o: sub-fp16 dy must not be downcast to o.dtype
    o = torch.full((4, 64), 1.0, device=device, dtype=torch.float16, requires_grad=True)
    z = torch.full((4,), 1.0, device=device, dtype=torch.float32, requires_grad=True)
    y = BasedNormalizeFunction.apply(o, z, torch.float32)
    dy = torch.full_like(y, 1e-7)
    y.backward(dy)

    o_ref = o.detach().float().requires_grad_(True)
    z_ref = z.detach().float().requires_grad_(True)
    (o_ref / (z_ref.unsqueeze(-1) + 1e-6)).backward(dy.float())
    assert_close('fp32_dy_no_downcast dz', z_ref.grad, z.grad, 0.005)


@pytest.mark.parametrize(
    ('o_dtype', 'z_dtype', 'out_dtype', 'V'),
    [
        pytest.param(*test, id='o_{}-z_{}-out_{}-V{}'.format(
            str(test[0]).split('.')[-1],
            str(test[1]).split('.')[-1],
            str(test[2]).split('.')[-1],
            test[3],
        ))
        for test in [
            (torch.float16, torch.float32, torch.float16, 256),
            (torch.float16, torch.float16, torch.float16, 257),
            (torch.bfloat16, torch.float32, torch.bfloat16, 257),
            (torch.bfloat16, torch.bfloat16, torch.bfloat16, 512),
            (torch.float16, torch.float32, torch.float32, 64),
            (torch.float32, torch.float32, torch.float16, 257),
        ]
    ],
)
def test_based_normalize_backward_dtypes(
    o_dtype: torch.dtype,
    z_dtype: torch.dtype,
    out_dtype: torch.dtype,
    V: int,
):
    torch.manual_seed(42)
    o = torch.randn((8, V), device=device, dtype=o_dtype, requires_grad=True)
    z = (torch.rand((8,), device=device, dtype=z_dtype) + 0.5).requires_grad_(True)
    dy = torch.randn((8, V), device=device, dtype=out_dtype)

    y = BasedNormalizeFunction.apply(o, z, out_dtype)
    y.backward(dy)

    o_ref = o.detach().float().requires_grad_(True)
    z_ref = z.detach().float().requires_grad_(True)
    y_ref = o_ref / (z_ref.unsqueeze(-1) + 1e-6)
    y_ref.backward(dy.float())

    tol = 0.02 if torch.bfloat16 in (o_dtype, z_dtype, out_dtype) else 0.005
    assert_close('y', y_ref, y, tol)
    assert_close('do', o_ref.grad, o.grad, tol)
    assert_close('dz', z_ref.grad, z.grad, tol)
