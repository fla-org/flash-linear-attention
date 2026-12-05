# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fla import backends
from fla.modules import (
    FusedLayerNormGated,
    FusedLayerNormSwishGateLinear,
    FusedRMSNormGated,
    FusedRMSNormSwishGateLinear,
)
from fla.modules.norm import fused_norm_gate
from fla.modules.norm.layernorm import layer_norm_ref
from fla.modules.norm.layernorm_gated import layernorm_fn
from fla.utils import IS_NPU, IS_NVIDIA_BLACKWELL, assert_close, device


@pytest.mark.parametrize(
    ('B', 'H', 'T', 'D', 'elementwise_affine', 'activation', 'bias', 'dtype', 'g_dtype'),
    [
        pytest.param(
            *test,
            id="B{}_H{}_T{}_D{}_affine{}_{}_bias{}_{}_g{}".format(*test),
        )
        for test in [
            (2, 2, 1, 64, False, "silu", False, torch.float32, torch.float32),
            (2, 2, 512, 128, True, "silu", True, torch.float32, torch.float32),
            (2, 2, 2048, 1200, True, "sigmoid", False, torch.float32, torch.float32),
            (2, 2, 50, 50, False, "sigmoid", False, torch.float32, torch.float32),
            (2, 2, 63, 128, True, "silu", False, torch.bfloat16, torch.float32),
        ]
    ] + [
        pytest.param(2, 2, 32, 2048, True, "silu", True, torch.float32, torch.float32,
                     marks=pytest.mark.skipif(
                         not IS_NPU or backends._DISPATCH_DISABLED, reason='requires Ascend NPU backend dispatch'),
                     id='B2_H2_T32_D2048_affineTrue_silu_biasTrue'),
        pytest.param(2, 2, 32, 4096, True, "silu", True, torch.float32, torch.float32,
                     marks=pytest.mark.skipif(
                         not IS_NPU or backends._DISPATCH_DISABLED, reason='requires Ascend NPU backend dispatch'),
                     id='B2_H2_T32_D4096_affineTrue_silu_biasTrue'),
        pytest.param(2, 2, 32, 4096, True, "silu", True, torch.bfloat16, torch.bfloat16,
                     marks=pytest.mark.skipif(
                         not IS_NPU or backends._DISPATCH_DISABLED, reason='requires Ascend NPU backend dispatch'),
                     id='B2_H2_T32_D4096_affineTrue_silu_biasTrue_bf16'),
    ],
)
def test_layernorm_gated(
    B: int,
    H: int,
    T: int,
    D: int,
    elementwise_affine: bool,
    activation: str,
    bias: bool,
    dtype: torch.dtype,
    g_dtype: torch.dtype,
):
    torch.manual_seed(42)
    x = torch.randn(B, H, T, D, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(B, H, T, D, device=device, dtype=g_dtype, requires_grad=True)
    do = torch.randn(B, H, T, D, device=device, dtype=dtype)

    ref = nn.LayerNorm(D, elementwise_affine=elementwise_affine, bias=bias).to(device)
    tri = FusedLayerNormGated(D, elementwise_affine=elementwise_affine, bias=bias, activation=activation).to(
        device=device, dtype=dtype,
    )
    if ref.weight is not None:
        nn.init.normal_(tri.weight)
        ref.weight.data.copy_(tri.weight.data.float())
    if ref.bias is not None:
        nn.init.normal_(tri.bias)
        ref.bias.data.copy_(tri.bias.data.float())

    act_fn = F.silu if activation == "silu" else F.sigmoid
    tri_inputs = [t for t in (x, g, tri.weight, tri.bias) if t is not None]
    tri_y = tri(x, g)
    tri_grads = torch.autograd.grad(tri_y, tri_inputs, do)

    ref_x = x.detach().float().requires_grad_(True)
    ref_g = g.detach().float().requires_grad_(True)
    ref_inputs = [t for t in (ref_x, ref_g, ref.weight, ref.bias) if t is not None]
    ref_y = ref(ref_x) * act_fn(ref_g)
    ref_grads = torch.autograd.grad(ref_y, ref_inputs, do.float())

    tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    assert tri_grads[1].dtype == g_dtype
    if dtype != g_dtype:
        assert not torch.equal(tri_grads[1], tri_grads[1].to(dtype).to(g_dtype))
    assert_close('y', ref_y.to(dtype), tri_y, tol)
    assert_close('dx', ref_grads[0].to(dtype), tri_grads[0], tol)
    assert_close('dg', ref_grads[1].to(g_dtype), tri_grads[1], 5e-4 if dtype != g_dtype else 1e-3)
    for name, ref_grad, tri_grad in zip(('dw', 'db'), ref_grads[2:], tri_grads[2:]):
        assert_close(name, ref_grad.to(dtype), tri_grad, tol)


@pytest.mark.parametrize(
    ('B', 'H', 'T', 'D', 'activation', 'residual_in_fp32', 'dtype', 'g_dtype'),
    [
        pytest.param(
            *test,
            id="B{}_H{}_T{}_D{}_{}_resfp32{}_{}_g{}".format(*test),
        )
        for test in [
            (2, 2, 1, 64, "silu", False, torch.float32, torch.float32),
            (2, 2, 512, 128, "sigmoid", False, torch.float32, torch.float32),
            (2, 2, 2048, 1200, "silu", False, torch.float32, torch.float32),
            (2, 2, 50, 50, "sigmoid", False, torch.float32, torch.float32),
            (2, 2, 63, 1024, "silu", True, torch.bfloat16, torch.float32),
        ]
    ] + [
        pytest.param(2, 2, 32, 4096, "silu", False, torch.float32, torch.float32,
                     marks=pytest.mark.skipif(
                         not IS_NPU or backends._DISPATCH_DISABLED, reason='requires Ascend NPU backend dispatch'),
                     id='B2_H2_T32_D4096_silu'),
        pytest.param(2, 2, 32, 4096, "silu", False, torch.bfloat16, torch.bfloat16,
                     marks=pytest.mark.skipif(
                         not IS_NPU or backends._DISPATCH_DISABLED, reason='requires Ascend NPU backend dispatch'),
                     id='B2_H2_T32_D4096_silu_bf16'),
    ],
)
def test_rmsnorm_gated(
    B: int,
    H: int,
    T: int,
    D: int,
    activation: str,
    residual_in_fp32: bool,
    dtype: torch.dtype,
    g_dtype: torch.dtype,
):
    torch.manual_seed(42)
    eps = 1e-5 if dtype != torch.float32 else 0.0
    x = torch.randn(B, H, T, D, device=device, dtype=dtype, requires_grad=True)
    g = torch.randn(B, H, T, D, device=device, dtype=g_dtype, requires_grad=True)
    do = torch.randn(B, H, T, D, device=device, dtype=dtype)

    ref = nn.RMSNorm(D, eps=eps).to(device)
    tri = FusedRMSNormGated(D, eps=eps, activation=activation).to(device=device, dtype=dtype)
    nn.init.normal_(tri.weight)
    ref.weight.data.copy_(tri.weight.data.float())

    act_fn = F.silu if activation == "silu" else F.sigmoid
    tri_y = tri(x, g, residual_in_fp32=residual_in_fp32)
    tri_dx, tri_dg, tri_dw = torch.autograd.grad(tri_y, (x, g, tri.weight), do)

    ref_x = x.detach().float().requires_grad_(True)
    ref_g = g.detach().float().requires_grad_(True)
    ref_y = ref(ref_x) * act_fn(ref_g)
    ref_dx, ref_dg, ref_dw = torch.autograd.grad(ref_y, (ref_x, ref_g, ref.weight), do.float())

    tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    assert tri_dg.dtype == g_dtype
    if dtype != g_dtype:
        assert not torch.equal(tri_dg, tri_dg.to(dtype).to(g_dtype))
    assert_close('y', ref_y.to(dtype), tri_y, tol)
    assert_close('dx', ref_dx.to(dtype), tri_dx, tol)
    assert_close('dg', ref_dg.to(g_dtype), tri_dg, 5e-4 if dtype != g_dtype else 1e-3)
    assert_close('dw', ref_dw.to(dtype), tri_dw, tol)


@pytest.mark.skipif(IS_NPU, reason="Ascend uses separate gated norm kernels")
@pytest.mark.parametrize(
    ('D', 'activation', 'is_rms_norm', 'dtype'),
    [
        pytest.param(50, "sigmoid", False, torch.float32, id="layer-D50-sigmoid-fp32"),
        pytest.param(128, "silu", True, torch.bfloat16, id="rms-D128-silu-bf16"),
    ],
)
def test_gated_norm_bucket_compilation(monkeypatch, D: int, activation: str, is_rms_norm: bool, dtype: torch.dtype):
    """Row buckets tune independently but share compiled kernels for the same launch configuration."""
    torch.manual_seed(42)
    launches = {}
    autotuners = {
        'fwd': fused_norm_gate.layer_norm_gated_fwd_kernel.fn,
        'bwd': fused_norm_gate.layer_norm_gated_bwd_kernel.fn,
    }

    def record_launch(name, kernel):
        run = kernel.run

        def recorded_run(*args, **kwargs):
            launches[name] = (args, kwargs)
            return run(*args, **kwargs)

        monkeypatch.setattr(kernel, 'run', recorded_run)

    for name, autotuner in autotuners.items():
        monkeypatch.setattr(autotuner, 'cache', {})
        monkeypatch.setattr(autotuner, 'cache_results', False, raising=False)
        record_launch(name, autotuner.fn)

    norm = FusedRMSNormGated(D, activation=activation) if is_rms_norm else FusedLayerNormGated(
        D, bias=True, activation=activation)
    norm = norm.to(device, dtype=dtype)
    nn.init.normal_(norm.weight)
    if norm.bias is not None:
        nn.init.normal_(norm.bias)
    act_fn = F.silu if activation == 'silu' else F.sigmoid

    for T in (65535, 65537, 131073):
        x = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
        g = torch.randn_like(x, requires_grad=True)
        do = torch.randn_like(x)
        inputs = [t for t in (x, g, norm.weight, norm.bias) if t is not None]
        tri_y = norm(x, g)
        tri_grads = torch.autograd.grad(tri_y, inputs, do)
        ref_inputs = [t.detach().float().requires_grad_() for t in inputs]
        ref_x, ref_g, ref_weight = ref_inputs[:3]

        if is_rms_norm:
            ref_y = ref_x * torch.rsqrt(ref_x.square().mean(-1, keepdim=True) + norm.eps) * ref_weight
        else:
            ref_y = F.layer_norm(ref_x, (D,), ref_weight, ref_inputs[3], norm.eps)
        ref_y = ref_y * act_fn(ref_g)
        ref_grads = torch.autograd.grad(ref_y, ref_inputs, do.float())
        assert_close('y', ref_y.to(dtype), tri_y, 1e-3)
        for name, ref_grad, tri_grad in zip(('dx', 'dg', 'dw', 'db'), ref_grads, tri_grads):
            assert_close(name, ref_grad.to(dtype), tri_grad, 1e-3)

    for name, autotuner in autotuners.items():
        bucket_index = autotuner.keys.index('NB')
        buckets = sorted(key[bucket_index] for key in autotuner.cache)
        assert len(set(buckets)) == 3
        args, kwargs = launches[name]
        kwargs = {key: value for key, value in kwargs.items() if key != 'warmup'}
        hashes = {autotuner.fn.warmup(*args, **{**kwargs, 'NB': bucket}).hash for bucket in buckets}
        assert len(hashes) == 1


@pytest.mark.parametrize(
    ('B', 'T', 'D', 'O', 'is_rms_norm', 'linear_bias'),
    [
        # D <= 512 and D > 512 select the two different backward kernels
        pytest.param(*test, id=f"B{test[0]}_T{test[1]}_D{test[2]}_O{test[3]}_rms{test[4]}_bias{test[5]}")
        for test in [
            (2, 64, 64, 32, False, False),
            (2, 64, 64, 32, True, True),
            (2, 500, 1024, 256, False, True),
            (2, 500, 1024, 256, True, False),
        ]
    ] + [
        pytest.param(2, 64, 4096, 32, False, True,
                     marks=pytest.mark.skipif(
                         not IS_NPU or backends._DISPATCH_DISABLED, reason='requires Ascend NPU backend dispatch'),
                     id='B2_T64_D4096_O32_rmsFalse_biasTrue'),
    ],
)
def test_norm_swish_gate_linear(B: int, T: int, D: int, O: int, is_rms_norm: bool, linear_bias: bool):
    torch.manual_seed(42)
    eps = 1e-5
    x = torch.randn(B, T, D).to(device)
    g = torch.randn(B, T, D).to(device)
    nw = torch.randn(D).to(device)
    lw = (torch.randn(O, D) / D ** 0.5).to(device)
    lb = torch.randn(O).to(device) if linear_bias else None
    do = torch.randn(B, T, O).to(device)

    def leaves():
        return [t.clone().requires_grad_(True) if t is not None else None for t in (x, g, lw, lb)]

    tri_x, tri_g, tri_lw, tri_lb = leaves()
    tri = (FusedRMSNormSwishGateLinear if is_rms_norm else FusedLayerNormSwishGateLinear)(D, eps=eps).to(device)
    tri.weight.data.copy_(nw)
    tri(tri_x, tri_g, tri_lw, tri_lb).backward(do)

    ref_x, ref_g, ref_lw, ref_lb = leaves()
    ref_nw = nw.clone().requires_grad_(True)
    if is_rms_norm:
        ref_norm = ref_x * torch.rsqrt(ref_x.pow(2).mean(-1, keepdim=True) + eps) * ref_nw
    else:
        ref_norm = F.layer_norm(ref_x, (D,), ref_nw, None, eps)
    F.linear(ref_norm * F.silu(ref_g), ref_lw, ref_lb).backward(do)

    assert_close('            dx', ref_x.grad, tri_x.grad, 1e-3)
    assert_close('            dg', ref_g.grad, tri_g.grad, 1e-3)
    assert_close('  dnorm_weight', ref_nw.grad, tri.weight.grad, 1e-3)
    assert_close('dlinear_weight', ref_lw.grad, tri_lw.grad, 1e-3)
    if linear_bias:
        assert_close('  dlinear_bias', ref_lb.grad, tri_lb.grad, 1e-3)


@pytest.mark.skipif(not IS_NVIDIA_BLACKWELL, reason="large-offset repro requires a Blackwell/B200-class CUDA GPU")
@pytest.mark.parametrize(
    ('H', 'T', 'D'),
    [
        pytest.param(12, 6144, 128, id='D128'),
        pytest.param(1, 8200, 1024, id='D1024'),
    ],
)
def test_rmsnorm_gated_large_batch_offsets(H: int, T: int, D: int):
    torch.manual_seed(42)
    B = 256
    x = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    tri = FusedRMSNormGated(D, eps=1e-6, activation="silu").to(device, dtype=torch.bfloat16)
    tri.weight.data.fill_(1)

    y = tri(x, g)
    with torch.no_grad():
        ref = torch.cat([tri(x[s:s + 128], g[s:s + 128]) for s in range(0, B, 128)], dim=0)
    assert_close(' y', ref, y, 6.3e-2)
    del ref

    y.float().sum().backward()
    assert x.grad is not None
    assert g.grad is not None
    assert tri.weight.grad is not None


@pytest.mark.parametrize(
    ('T', 'D', 'group_size', 'dtype', 'gate_mode', 'is_rms_norm'),
    [
        pytest.param(*test, id="T{}-D{}-group{}-{}-{}-rms{}".format(*test))
        for test in [
            (1, 64, None, torch.float32, "none", False),
            (63, 200, 50, torch.float32, "none", True),
            (65, 1024, 256, torch.float16, "before", False),
            (100, 1028, 257, torch.bfloat16, "after", True),
            (33, 513, None, torch.float32, "before", True),
            (33, 513, None, torch.bfloat16, "after", False),
        ]
    ],
)
def test_groupnorm_gated(T: int, D: int, group_size: int | None, dtype: torch.dtype, gate_mode: str, is_rms_norm: bool):
    torch.manual_seed(42)
    eps = 1e-5
    x = torch.randn(2, T, D * 2, device=device, dtype=dtype)[..., ::2].requires_grad_(True)
    weight = torch.randn(D, device=device, requires_grad=True)
    bias = torch.randn(D, device=device, requires_grad=True) if not is_rms_norm else None
    z = torch.randn_like(x, requires_grad=True) if gate_mode != 'none' else None
    inputs = [t for t in (x, weight, bias, z) if t is not None]
    do = torch.randn_like(x)

    tri_y = layernorm_fn(
        x=x,
        weight=weight,
        bias=bias,
        z=z,
        eps=eps,
        group_size=group_size,
        norm_before_gate=gate_mode != 'before',
        is_rms_norm=is_rms_norm,
    )
    tri_grads = torch.autograd.grad(tri_y, inputs, do)

    ref_x = x.float()
    if gate_mode == 'before':
        ref_x = ref_x * F.silu(z.float())
    grouped = ref_x.reshape(2, T, -1, group_size or D)
    if not is_rms_norm:
        grouped = grouped - grouped.mean(-1, keepdim=True)
    ref_y = (grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + eps)).reshape_as(x) * weight
    if bias is not None:
        ref_y = ref_y + bias
    if gate_mode == 'after':
        ref_y = ref_y * F.silu(z.float())
    ref_y = ref_y.to(dtype)
    ref_grads = torch.autograd.grad(ref_y, inputs, do)

    tolerance = 5e-3 if dtype == torch.bfloat16 else 1e-3
    assert_close(' y', ref_y, tri_y, tolerance)
    names = [name for name, t in zip(('dx', 'dw', 'db', 'dz'), (x, weight, bias, z)) if t is not None]
    for name, expected, actual in zip(names, ref_grads, tri_grads):
        assert_close(name, expected, actual, tolerance)


@pytest.mark.skipif(not IS_NPU, reason='requires Ascend NPU')
@pytest.mark.parametrize(
    ('arch', 'BD', 'fwd', 'bwd', 'recompute'),
    [
        pytest.param("Ascend950DT_9582", 128, 6.0, 8.0, 11.0, id="950-small"),
        pytest.param("Ascend950PR_9582", 2048, 6.0, 24.0, 16.5, id="950-large"),
        pytest.param("Ascend910B", 128, 3.0, 8.0, 11.0, id="910-small"),
        pytest.param("Ascend910_9391", 2048, 4.0, 12.0, 16.5, id="910-large"),
        pytest.param("", 2048, 4.0, 12.0, 16.5, id="unknown"),
    ],
)
def test_ascend_norm_gated_tile_budget(monkeypatch, arch, BD, fwd, bwd, recompute):
    from fla.modules.norm.triton_ascend import fused_norm_gate

    monkeypatch.setattr(fused_norm_gate, 'get_device_arch', lambda: arch)
    assert fused_norm_gate._fwd_memory_multiplier(BD=BD) == fwd
    for is_rms_norm in (False, True):
        assert fused_norm_gate._bwd_memory_multiplier(is_rms_norm=is_rms_norm, BD=BD) == bwd
        assert fused_norm_gate._bwd_memory_multiplier(
            is_rms_norm=is_rms_norm, BD=BD, recompute_output=True,
        ) == recompute


@pytest.mark.skipif(not IS_NPU, reason='requires Ascend NPU')
@pytest.mark.parametrize(
    ('arch', 'BD', 'recompute_output', 'ub_single_buffer'),
    [
        pytest.param('ASCEND910_9599', 4096, False, True, id='950-alias'),
        pytest.param('Ascend950PR_9582', 4096, False, True, id='950-pr'),
        pytest.param('Ascend950DT_9582', 8192, False, False, id='950-bd8192-default'),
        pytest.param('Ascend950DT_9582', 4096, True, False, id='950-recompute-default'),
        pytest.param('Ascend910_9382', 4096, False, False, id='910-original'),
    ],
)
def test_ascend_norm_gated_wide_backward_compile_kwargs(monkeypatch, arch, BD, recompute_output, ub_single_buffer):
    from fla.modules.norm.triton_ascend import fused_norm_gate

    monkeypatch.setattr(fused_norm_gate, 'get_device_arch', lambda: arch)
    kwargs = fused_norm_gate._wide_bwd_compile_kwargs(BD=BD, recompute_output=recompute_output)
    if ub_single_buffer:
        assert kwargs == {'multibuffer_mode': (('gm', 2), ('l0c', 2), ('l1', 2), ('ub', 1))}
    else:
        assert kwargs == {}


@pytest.mark.skipif(not IS_NPU or backends._DISPATCH_DISABLED, reason='requires Ascend NPU backend dispatch')
def test_layernorm_gated_residual_prenorm_wide():
    torch.manual_seed(42)
    shape = (2, 2, 32, 4096)
    x = torch.randn(shape, device=device, dtype=torch.float32, requires_grad=True)
    g = torch.randn_like(x, requires_grad=True)
    residual = torch.randn_like(x, requires_grad=True)
    norm = FusedLayerNormGated(shape[-1], bias=True, activation='silu').to(device)
    nn.init.normal_(norm.weight)
    nn.init.normal_(norm.bias)
    inputs = (x, g, residual, norm.weight, norm.bias)
    tri_y, tri_residual = norm(x, g, residual=residual, prenorm=True)
    do, dresidual = torch.randn_like(x), torch.randn_like(x)
    tri_grads = torch.autograd.grad((tri_y, tri_residual), inputs, (do, dresidual))

    ref_inputs = [t.detach().clone().requires_grad_() for t in inputs]
    ref_x, ref_g, ref_residual_in, ref_weight, ref_bias = ref_inputs
    ref_norm, ref_residual = layer_norm_ref(
        ref_x, ref_weight, ref_bias, residual=ref_residual_in, eps=norm.eps, prenorm=True,
    )
    ref_y = ref_norm * F.silu(ref_g)
    ref_grads = torch.autograd.grad((ref_y, ref_residual), ref_inputs, (do, dresidual))

    assert tri_grads[1].dtype == g.dtype
    for name, expected, actual in zip(
        ('y', 'residual_out', 'dx', 'dg', 'dresidual', 'dw', 'db'),
        (ref_y, ref_residual, *ref_grads),
        (tri_y, tri_residual, *tri_grads),
    ):
        assert torch.isfinite(expected).all()
        assert torch.isfinite(actual).all()
        assert_close(name, expected, actual, 1e-3)
