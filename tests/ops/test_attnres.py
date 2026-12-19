# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import inspect

import pytest
import torch

from fla import backends
from fla.ops.attnres import fused_attnres, naive_attnres
from fla.utils import IS_NPU, IS_NVIDIA, assert_close, device, get_device_capability


@pytest.mark.parametrize(
    ('L', 'B', 'T', 'D', 'scale', 'fuse_output_norm', 'dtype', 'checkpoint_level', 'use_rms_weight'),
    [
        pytest.param(*test, True, id="L{}-B{}-T{}-D{}-scale{}-onorm{}-{}-ckpt{}".format(*test))
        for test in [
            # single-axis stress (no output norm); checkpoint_level spread across shapes
            (1,  1, 1000, 4096, 1.0,             False, torch.float16, 1),  # L=1
            (3,  1, 1000, 4096, 4096 ** -0.5,    False, torch.float16, 0),  # L=3
            (15, 1, 15,   4096, 1.0,             False, torch.float16, 1),  # T=15
            (7,  1, 1000, 1000, 1000 ** -0.5,    False, torch.float16, 0),  # D=1000
            (7,  1, 1000, 2000, 2000 ** -0.5,    False, torch.float16, 1),  # D=2000
            # multi-axis stress (extremes stacked, no output norm)
            (29, 5, 1000, 4096, 4096 ** -0.5,    False, torch.float16, 1),  # L=29 + B=5
            (29, 1, 8000, 4096, 4096 ** -0.5,    False, torch.float16, 0),  # L=29 + T=8000
            (15, 5, 1000, 7186, 7186 ** -0.5,    False, torch.float16, 1),  # B=5  + D=7186
            (15, 1, 8000, 7186, 1.0,             False, torch.float16, 0),  # T=8000 + D=7186
            (29, 3, 63,   7186, 7186 ** -0.5,    False, torch.float16, 1),  # L=29 + D=7186 + T=63
            # fp32 sanity at a larger size
            (10, 2, 8000, 4096, 4096 ** -0.5,    False, torch.float32, 1),
            # output_rms_weight on: fold-in path (fwd + bwd dow)
            (3,  1, 1000, 4096, 4096 ** -0.5,    True,  torch.float16, 1),  # L=3
            (29, 5, 1000, 4096, 4096 ** -0.5,    True,  torch.float16, 0),  # L=29 + B=5
            (15, 1, 8000, 7186, 1.0,             True,  torch.float16, 1),  # T=8000 + D=7186
            (10, 2, 8000, 4096, 4096 ** -0.5,    True,  torch.float32, 0),
        ]
    ] + [
        pytest.param(
            3, 1, 63, 1000, 1000 ** -0.5, True, torch.float16, 1, False,
            id="no-rms-weight",
        ),
        pytest.param(3, 1, 63, 1000, 1000 ** -0.5, False, torch.bfloat16, 0, False, id="no-rms-weight-bf16-ckpt0"),
        pytest.param(3, 1, 63, 128, 128 ** -0.5, True, torch.bfloat16, 0, False, id="no-rms-weight-bf16-onorm-ckpt0"),
        pytest.param(15, 1, 15, 8192, 1.0, True, torch.float16, 1, False, id="no-rms-weight-streaming"),
    ],
)
@pytest.mark.smoke
def test_attnres(
    L: int,
    B: int,
    T: int,
    D: int,
    scale: float,
    fuse_output_norm: bool,
    dtype: torch.dtype,
    checkpoint_level: int,
    use_rms_weight: bool,
):
    torch.manual_seed(42)
    # disable TF32 so the fp32 reference retains its full mantissa in einsum backward.
    torch.backends.cuda.matmul.allow_tf32 = False
    rms_eps = 1e-6

    # list of L independently allocated `[B, T, D]` tensors — true zero-cat input.
    residuals = [torch.randn(B, T, D, dtype=dtype, device=device).requires_grad_(True) for _ in range(L)]
    query = torch.randn(D, dtype=dtype, device=device).requires_grad_(True)
    rms_weight = torch.randn(D, dtype=dtype, device=device).requires_grad_(True) if use_rms_weight else None
    output_rms_weight = (torch.randn(D, dtype=dtype, device=device).requires_grad_(True) if fuse_output_norm else None)

    tri, tri_p = fused_attnres(
        query=query,
        residuals=residuals,
        rms_weight=rms_weight,
        output_rms_weight=output_rms_weight,
        rms_eps=rms_eps,
        scale=scale,
        return_weights=True,
        checkpoint_level=checkpoint_level,
    )
    do = torch.randn_like(tri)
    (tri * do).sum().backward()
    tri_dvs = [r.grad for r in residuals]
    tri_dq, tri_dw = query.grad, rms_weight.grad if use_rms_weight else None
    tri_dow = output_rms_weight.grad if fuse_output_norm else None

    residuals_ref = [r.detach().clone().requires_grad_(True) for r in residuals]
    query_ref = query.detach().clone().requires_grad_(True)
    rms_weight_ref = rms_weight.detach().clone().requires_grad_(True) if use_rms_weight else None
    output_rms_weight_ref = (output_rms_weight.detach().clone().requires_grad_(True) if fuse_output_norm else None)

    ref, ref_p = naive_attnres(
        query=query_ref,
        residuals=residuals_ref,
        rms_weight=rms_weight_ref,
        output_rms_weight=output_rms_weight_ref,
        rms_eps=rms_eps,
        scale=scale,
        return_weights=True,
    )
    (ref * do).sum().backward()

    assert_close(' o', ref, tri, 0.005)
    assert_close(' p', ref_p, tri_p, 0.005)
    assert_close('dq', query_ref.grad, tri_dq, 0.005)
    if use_rms_weight:
        assert_close('dw', rms_weight_ref.grad, tri_dw, 0.005)
    assert_close('dv', torch.stack([r.grad for r in residuals_ref]), torch.stack(tri_dvs), 0.005)
    if fuse_output_norm:
        assert_close('dow', output_rms_weight_ref.grad, tri_dow, 0.005)


@pytest.mark.skipif(not IS_NVIDIA, reason='Gluon AttnRes requires NVIDIA CUDA')
@pytest.mark.parametrize(
    ('weight_mode', 'enabled', 'D', 'dtype', 'fuse_output_norm', 'checkpoint_level', 'expect_gluon'),
    [
        pytest.param('tensor', True, 128, torch.float16, False, 0, True, id='weighted'),
        pytest.param('none', True, 1000, torch.float16, True, 1, True, id='none'),
        pytest.param('omitted', True, 128, torch.float32, True, 0, True, id='omitted'),
        pytest.param('omitted', False, 128, torch.float32, True, 0, False, id='omitted-default-triton'),
        pytest.param('none', False, 128, torch.float16, False, 1, False, id='disabled'),
        pytest.param('none', True, 32, torch.float16, False, 1, False, id='small-D-fallback'),
    ],
)
def test_gluon_backend_routing(
    monkeypatch,
    weight_mode: str,
    enabled: bool,
    D: int,
    dtype: torch.dtype,
    fuse_output_norm: bool,
    checkpoint_level: int,
    expect_gluon: bool,
):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip('Gluon AttnRes requires SM80+')
    if backends._DISPATCH_DISABLED:
        pytest.skip('backend dispatch is disabled in this process')
    candidate = backends._function_registries[inspect.unwrap(fused_attnres)]._backends.get('gluon')
    if candidate is None or not candidate.is_available():
        pytest.skip('Gluon is not available')
    monkeypatch.setenv('FLA_GLUON', '0')
    monkeypatch.setenv('FLA_ATTNRES_GLUON', '1' if enabled else '0')
    calls = []
    implementation = candidate.implementation

    def spy(*args, **kwargs):
        calls.append('fused_attnres')
        return implementation(*args, **kwargs)

    monkeypatch.setattr(candidate, 'implementation', spy)
    torch.manual_seed(42)
    query = torch.randn(D, 1, dtype=dtype, device=device).requires_grad_(True)
    residuals = [torch.randn(1, 63, D, dtype=dtype, device=device).requires_grad_(True) for _ in range(3)]
    weight = torch.randn(D, dtype=dtype, device=device).requires_grad_(True) if weight_mode == 'tensor' else None
    output_weight = torch.randn(D, dtype=dtype, device=device).requires_grad_(True) if fuse_output_norm else None
    kwargs = dict(query=query, residuals=residuals, output_rms_weight=output_weight, scale=D ** -0.5, return_weights=True)
    if weight_mode != 'omitted':
        kwargs['rms_weight'] = weight
    inputs = [query, *residuals]
    if weight is not None:
        inputs.append(weight)
    if output_weight is not None:
        inputs.append(output_weight)
    actual, actual_p = fused_attnres(**kwargs, checkpoint_level=checkpoint_level)
    do = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, inputs, do)
    reference, reference_p = naive_attnres(**kwargs)
    reference_grads = torch.autograd.grad(reference, inputs, do)
    assert calls == (['fused_attnres'] if expect_gluon else [])
    assert_close('o', reference, actual, 0.005)
    assert_close('p', reference_p, actual_p, 0.005)
    for expected, grad in zip(reference_grads, actual_grads):
        assert torch.isfinite(grad).all()
        assert_close('grad', expected, grad, 0.005)


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend AttnRes backend routing is only exercised on NPU')
@pytest.mark.parametrize(
    ('weight_mode', 'D', 'dtype', 'fuse_output_norm', 'checkpoint_level'),
    [
        pytest.param('tensor', 128, torch.float16, False, 1, id='weighted'),
        pytest.param('none', 128, torch.float16, False, 1, id='none'),
        pytest.param('none', 1000, torch.float16, True, 0, id='none-onorm'),
        pytest.param('omitted', 128, torch.float32, True, 1, id='omitted'),
        pytest.param('none', 8193, torch.float16, False, 0, id='none-D-loop'),
    ],
)
def test_triton_ascend_backend_routing(
    monkeypatch,
    weight_mode: str,
    D: int,
    dtype: torch.dtype,
    fuse_output_norm: bool,
    checkpoint_level: int,
):
    """Verify fused_attnres dispatches to Triton-Ascend on NPU.

    Numerical parity can pass through the fallback, so record which implementation actually runs.
    """
    candidate = backends._function_registries[inspect.unwrap(fused_attnres)]._backends['triton_ascend']
    implementation = candidate.implementation
    calls = []

    def spy(*args, **kwargs):
        calls.append('fused_attnres')
        return implementation(*args, **kwargs)

    monkeypatch.setattr(candidate, 'implementation', spy)
    torch.manual_seed(42)
    L, B, T = 3, 1, 64
    residuals = [torch.randn(B, T, D, dtype=dtype, device=device).requires_grad_(True) for _ in range(L)]
    query = torch.randn(D, dtype=dtype, device=device).requires_grad_(True)
    rms_weight = torch.randn(D, dtype=dtype, device=device).requires_grad_(True) if weight_mode == 'tensor' else None
    output_weight = torch.randn(D, dtype=dtype, device=device).requires_grad_(True) if fuse_output_norm else None
    kwargs = dict(query=query, residuals=residuals, output_rms_weight=output_weight, scale=D ** -0.5, return_weights=True)
    if weight_mode != 'omitted':
        kwargs['rms_weight'] = rms_weight
    inputs = [query, *residuals]
    if rms_weight is not None:
        inputs.append(rms_weight)
    if output_weight is not None:
        inputs.append(output_weight)

    calls.clear()
    o, p = fused_attnres(**kwargs, checkpoint_level=checkpoint_level)
    do = torch.randn_like(o)
    grads = torch.autograd.grad(o, inputs, do)
    assert calls == ['fused_attnres'], (f'fused_attnres not routed to the Triton-Ascend backend (dispatched: {calls})')
    ref, ref_p = naive_attnres(**kwargs)
    ref_grads = torch.autograd.grad(ref, inputs, do)
    assert_close('o', ref, o, 0.005)
    assert_close('p', ref_p, p, 0.005)
    for expected, grad in zip(ref_grads, grads):
        assert torch.isfinite(grad).all()
        assert_close('grad', expected, grad, 0.005)


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_attnres_gluon_backend():
    if not backends.GluonBackend.is_available():
        pytest.skip('Gluon is unavailable')
    from fla.ops.attnres.backends.gluon import fused_attnres_gluon

    candidate = backends._function_registries[inspect.unwrap(fused_attnres)]._backends['gluon']
    assert candidate.implementation is fused_attnres_gluon
    assert candidate.default_enable is False
    assert candidate.env_var == 'FLA_ATTNRES_GLUON'
    assert candidate.priority == 3


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
@pytest.mark.parametrize(
    ('L', 'B', 'T', 'D', 'fuse_output_norm', 'dtype', 'checkpoint_level'),
    [
        pytest.param(*test, id="L{}-B{}-T{}-D{}-onorm{}-{}-ckpt{}".format(*test))
        for test in [
            (3, 1, 63, 128, True, torch.float16, 1),
            (4, 2, 100, 1000, False, torch.float32, 0),
        ]
    ],
)
def test_attnres_gluon_misaligned_grad_output(
    L: int,
    B: int,
    T: int,
    D: int,
    fuse_output_norm: bool,
    dtype: torch.dtype,
    checkpoint_level: int,
    monkeypatch,
):
    if not backends.GluonBackend.is_available():
        pytest.skip('Gluon is unavailable')
    if get_device_capability(0)[0] < 8:
        pytest.skip('Gluon attnres requires NVIDIA SM80+')
    from fla.ops.attnres.backends.gluon import FusedAttnresGluonFunction

    monkeypatch.setenv('FLA_ATTNRES_GLUON', '1')
    monkeypatch.setattr(torch.backends.cuda.matmul, 'allow_tf32', False)
    candidate = backends._function_registries[inspect.unwrap(fused_attnres)]._backends['gluon']
    implementation = candidate.implementation
    forward_calls = []
    backward_alignments = []

    def forward_spy(*args, **kwargs):
        forward_calls.append('fused_attnres_gluon')
        return implementation(*args, **kwargs)

    backward_impl = FusedAttnresGluonFunction.backward

    def backward_spy(ctx, do, *args, **kwargs):
        backward_alignments.append(do.data_ptr() % 16)
        return backward_impl(ctx, do, *args, **kwargs)

    monkeypatch.setattr(candidate, 'implementation', forward_spy)
    monkeypatch.setattr(FusedAttnresGluonFunction, 'backward', staticmethod(backward_spy))

    torch.manual_seed(42)
    rms_eps = 1e-6
    scale = D ** -0.5
    residuals = [torch.randn(B, T, D, dtype=dtype, device=device).requires_grad_(True) for _ in range(L)]
    query = torch.randn(D, dtype=dtype, device=device).requires_grad_(True)
    rms_weight = torch.randn(D, dtype=dtype, device=device).requires_grad_(True)
    output_rms_weight = (torch.randn(D, dtype=dtype, device=device).requires_grad_(True) if fuse_output_norm else None)
    inputs = (query, rms_weight, output_rms_weight, *residuals) if fuse_output_norm else (query, rms_weight, *residuals)

    o, _ = fused_attnres(
        query=query,
        residuals=residuals,
        rms_weight=rms_weight,
        output_rms_weight=output_rms_weight,
        rms_eps=rms_eps,
        scale=scale,
        return_weights=True,
        checkpoint_level=checkpoint_level,
    )
    # pass grad_outputs directly: multiplying by do first would materialize a fresh aligned gradient
    buf = torch.randn(o.numel() + 8, dtype=dtype, device=device)
    do = buf[1:1 + o.numel()].view_as(o)
    do_aligned = do.clone()
    assert do_aligned.is_contiguous() and do_aligned.data_ptr() % 16 == 0
    assert do.is_contiguous() and do.data_ptr() % 16 != 0

    aligned_grads = torch.autograd.grad(o, inputs, do_aligned, retain_graph=True)
    misaligned_grads = torch.autograd.grad(o, inputs, do)

    residuals_ref = [r.detach().clone().requires_grad_(True) for r in residuals]
    query_ref = query.detach().clone().requires_grad_(True)
    rms_weight_ref = rms_weight.detach().clone().requires_grad_(True)
    output_rms_weight_ref = (output_rms_weight.detach().clone().requires_grad_(True) if fuse_output_norm else None)
    ref_inputs = (
        (query_ref, rms_weight_ref, output_rms_weight_ref, *residuals_ref)
        if fuse_output_norm else (query_ref, rms_weight_ref, *residuals_ref)
    )
    ref, _ = naive_attnres(
        query=query_ref,
        residuals=residuals_ref,
        rms_weight=rms_weight_ref,
        output_rms_weight=output_rms_weight_ref,
        rms_eps=rms_eps,
        scale=scale,
        return_weights=True,
    )
    ref_grads = torch.autograd.grad(ref, ref_inputs, do)

    assert forward_calls == ['fused_attnres_gluon']
    assert backward_alignments == [0, do.data_ptr() % 16]
    assert_close(' o', ref, o, 0.005)
    ow_offset = 2 + int(fuse_output_norm)
    for mode, grads in (('aligned', aligned_grads), ('misaligned', misaligned_grads)):
        assert_close(f'{mode} dq', ref_grads[0], grads[0], 0.005)
        assert_close(f'{mode} dw', ref_grads[1], grads[1], 0.005)
        assert_close(f'{mode} dv', torch.stack(ref_grads[ow_offset:]), torch.stack(grads[ow_offset:]), 0.005)
        if fuse_output_norm:
            assert_close(f'{mode} dow', ref_grads[2], grads[2], 0.005)


@pytest.mark.parametrize(
    ('L', 'D', 'dtype', 'checkpoint_level', 'fuse_output_norm', 'offset', 'transpose'),
    [
        pytest.param(3, 32, torch.float16, 1, False, 1, False, id='fp16-offset-recompute'),
        pytest.param(3, 128, torch.bfloat16, 0, True, 1, False, id='bf16-offset-output-norm'),
        pytest.param(3, 33, torch.float32, 0, True, 1, False, id='fp32-offset-partial-tile'),
        pytest.param(1, 64, torch.float16, 1, False, 8, False, id='aligned-offset-single-source'),
        pytest.param(3, 32, torch.float16, 0, False, 0, True, id='transposed-residual'),
    ],
)
def test_attnres_residual_views(L, D, dtype, checkpoint_level, fuse_output_norm, offset, transpose):
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    N = 3
    residuals = [torch.randn(N, D, dtype=dtype, device=device).requires_grad_(True) for _ in range(L - 1)]
    if transpose:
        residual = torch.empty(D, N, dtype=dtype, device=device).t()
    else:
        storage = torch.empty(N * D + offset, dtype=dtype, device=device)
        residual = storage[offset:].view(N, D)
        assert residual.is_contiguous()
        assert residual.data_ptr() % 16 == (offset * residual.element_size()) % 16
    residual.copy_(torch.randn_like(residual))
    residuals.append(residual.requires_grad_(True))
    original = residual.detach().clone()
    query = torch.randn(D, dtype=dtype, device=device).requires_grad_(True)
    rms_weight = torch.randn(D, dtype=dtype, device=device).requires_grad_(True)
    output_rms_weight = torch.randn(D, dtype=dtype, device=device).requires_grad_(True) if fuse_output_norm else None
    ref_residuals = [r.detach().clone().requires_grad_(True) for r in residuals]
    ref_query = query.detach().clone().requires_grad_(True)
    ref_weight = rms_weight.detach().clone().requires_grad_(True)
    ref_output_weight = output_rms_weight.detach().clone().requires_grad_(True) if fuse_output_norm else None

    tri, tri_p = fused_attnres(
        query=query,
        residuals=residuals,
        rms_weight=rms_weight,
        output_rms_weight=output_rms_weight,
        scale=D ** -0.5,
        return_weights=True,
        checkpoint_level=checkpoint_level,
    )
    ref, ref_p = naive_attnres(
        query=ref_query,
        residuals=ref_residuals,
        rms_weight=ref_weight,
        output_rms_weight=ref_output_weight,
        scale=D ** -0.5,
        return_weights=True,
    )
    do = torch.randn_like(tri)
    (tri * do).sum().backward()
    (ref * do).sum().backward()
    assert torch.equal(residual, original)
    for name, expected, actual in [
        ('o', ref, tri), ('p', ref_p, tri_p),
        ('dq', ref_query.grad, query.grad), ('dw', ref_weight.grad, rms_weight.grad),
        ('dv', torch.stack([r.grad for r in ref_residuals]), torch.stack([r.grad for r in residuals])),
    ]:
        assert torch.isfinite(actual).all()
        assert_close(name, expected, actual, 0.005)
    if fuse_output_norm:
        assert torch.isfinite(output_rms_weight.grad).all()
        assert_close('dow', ref_output_weight.grad, output_rms_weight.grad, 0.005)
