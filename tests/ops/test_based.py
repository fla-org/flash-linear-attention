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
from fla.ops.rebased import parallel_rebased
from fla.ops.rebased.naive import naive_parallel_rebased
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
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
@pytest.mark.parametrize("use_norm", [True, False])
def test_based_backward_last_row(fn, use_norm):
    shape = (1, 128, 2, 16)
    magnitude = 3.0 if use_norm else 0.125
    q = torch.full(shape, magnitude, dtype=torch.float16, device=device, requires_grad=True)
    pattern = torch.arange(128, device=device).remainder(4) * 0.5
    # Keep the logits equal while giving the last query a nonzero gradient.
    shift = ((pattern >= 1).to(q.dtype) - 0.5).view(1, 128, 1) * magnitude
    k = torch.full_like(q, magnitude)
    k[..., 0] += shift
    k[..., 1] -= shift
    k.requires_grad_()
    v = pattern.to(q.dtype).view(1, 128, 1, 1).expand(shape).contiguous().requires_grad_()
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


@pytest.mark.parametrize(
    ('fn', 'length', 'magnitude', 'value'),
    [
        pytest.param(parallel_based, 1, 9.5, 0., id='based-zero'),
        pytest.param(parallel_based, 129, 9.5, 0., id='based-cross-tile'),
        pytest.param(parallel_rebased, 1, 8., 1., id='rebased-unit'),
        pytest.param(parallel_rebased, 129, 8., 0., id='rebased-cross-tile'),
    ],
)
def test_parallel_fp16_weight_range(fn, length, magnitude, value):
    shape = (1, length, 1, 16)
    q = torch.full(shape, magnitude, device=device, dtype=torch.float16, requires_grad=True)
    k = torch.full_like(q, magnitude, requires_grad=True)
    v = torch.full_like(q, value, requires_grad=True)
    out = fn(q, k, v)
    torch.testing.assert_close(out, v)
    # All last-row weights are equal, so each value receives 1 / length.
    dq, dk, dv = torch.autograd.grad(out[:, -1].sum(), (q, k, v))
    torch.testing.assert_close(dq, torch.zeros_like(q))
    torch.testing.assert_close(dk, torch.zeros_like(k))
    torch.testing.assert_close(dv, torch.full_like(v, 1 / length))


@pytest.mark.parametrize(('fn', 'reference'), [
    (parallel_based, naive_parallel_based),
    (parallel_rebased, naive_parallel_rebased),
])
@pytest.mark.parametrize('value_dim', [16, 65])
def test_parallel_fp16_normalized_gradients(fn, reference, value_dim):
    torch.manual_seed(42)
    # Positive inputs make the two terms of the normalized score gradient nearly cancel.
    inputs = [
        torch.rand(1, 1024, 4, dim, device=device, dtype=torch.float16, requires_grad=True)
        for dim in (16, 16, value_dim)
    ]
    grad = torch.randn_like(inputs[2])
    ref_inputs = [x.float() for x in inputs]
    ref = reference(*(x.transpose(1, 2) for x in ref_inputs)).transpose(1, 2)
    out = fn(*inputs)
    assert_close('o', ref, out.float(), 0.005)
    ref_grads = torch.autograd.grad(ref, ref_inputs, grad.float())
    grads = torch.autograd.grad(out, inputs, grad)
    for name, expected, actual in zip(('dq', 'dk', 'dv'), ref_grads, grads, strict=True):
        assert_close(name, expected, actual.float(), 0.005)
