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
    FusedLayerNormGatedLinear,
    FusedLayerNormSwishGateLinear,
    FusedRMSNormGated,
    FusedRMSNormGatedLinear,
    FusedRMSNormSwishGateLinear,
)
from fla.modules.norm import fused_norm_gate
from fla.modules.norm.fused_norm_gate import layer_norm_gated, rms_norm_gated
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


@pytest.mark.parametrize(
    ('D', 'is_rms_norm'),
    [
        pytest.param(128, False, id='layer-D128'),
        pytest.param(1024, True, id='rms-D1024'),
    ],
)
def test_gated_norm_sigmoid_saturated(D: int, is_rms_norm: bool):
    torch.manual_seed(42)
    B, H, T = 2, 2, 63
    x = torch.randn(B, H, T, D, device=device, dtype=torch.float32, requires_grad=True)
    g = (torch.randn(B, H, T, D, device=device, dtype=torch.float32) + 18.0).requires_grad_()
    do = torch.randn(B, H, T, D, device=device, dtype=torch.float32)

    tri = (FusedRMSNormGated(D, activation="sigmoid") if is_rms_norm else FusedLayerNormGated(
        D, bias=True, activation="sigmoid")).to(device=device, dtype=torch.float32)
    nn.init.normal_(tri.weight)
    if tri.bias is not None:
        nn.init.normal_(tri.bias)
    tri_inputs = [t for t in (x, g, tri.weight, tri.bias) if t is not None]
    tri_grads = torch.autograd.grad(tri(x, g), tri_inputs, do)

    # NPU fp64 sigmoid evaluates in fp32 internally, so compute the reference on CPU.
    ref_x = x.detach().cpu().double().requires_grad_()
    ref_g = g.detach().cpu().double().requires_grad_()
    ref_w = tri.weight.detach().cpu().double().requires_grad_()
    ref_b = tri.bias.detach().cpu().double().requires_grad_() if tri.bias is not None else None
    if is_rms_norm:
        ref_norm = F.rms_norm(ref_x, (D,), ref_w, tri.eps)
    else:
        ref_norm = F.layer_norm(ref_x, (D,), ref_w, ref_b, tri.eps)
    ref_inputs = [t for t in (ref_x, ref_g, ref_w, ref_b) if t is not None]
    ref_grads = torch.autograd.grad(ref_norm * torch.sigmoid(ref_g), ref_inputs, do.cpu().double())

    assert (tri_grads[1] != 0).all()
    for name, ref_grad, tri_grad in zip(('dx', 'dg', 'dw', 'db'), ref_grads, tri_grads):
        assert_close(name, ref_grad.to(device), tri_grad, 1e-4, err_atol=0)


@pytest.mark.parametrize(
    ('norm_before_gate', 'x_scale', 'z_scale'),
    [
        pytest.param(False, 1e10, 1e10, id='gate-before-norm-1e10'),
        pytest.param(True, 1e20, 1.0, id='norm-before-gate-1e20'),
    ],
)
def test_layernorm_fn_rms_extreme_scale(norm_before_gate: bool, x_scale: float, z_scale: float):
    torch.manual_seed(42)
    eps = 1e-6
    x = (torch.randn(32, 256, device=device) * x_scale).requires_grad_(True)
    z = ((torch.rand(32, 256, device=device) + 0.5) * z_scale).requires_grad_(True)
    w = torch.ones(256, device=device, requires_grad=True)
    do = torch.randn(32, 256, device=device)

    # Compute the fp64 reference and errors on CPU: NPU fp64 math can run in fp32 internally,
    # and dx is ~1e-20 here, so its squares would leave the fp32 range.
    x64, z64, w64 = (t.detach().cpu().double().requires_grad_(True) for t in (x, z, w))
    h64 = x64 if norm_before_gate else x64 * F.silu(z64)
    ref = h64 * torch.rsqrt(h64.square().mean(-1, keepdim=True) + eps) * w64
    if norm_before_gate:
        ref = ref * F.silu(z64)
    ref_grads = torch.autograd.grad(ref, (x64, z64, w64), do.cpu().double())

    tri = layernorm_fn(x, w, None, z=z, eps=eps, norm_before_gate=norm_before_gate, is_rms_norm=True)
    tri_grads = torch.autograd.grad(tri, (x, z, w), do)

    assert tri.count_nonzero().item() == tri.numel()
    for name, r, t in zip(('y', 'dx', 'dz', 'dw'), (ref, *ref_grads), (tri, *tri_grads)):
        t = t.detach().cpu().double()
        assert torch.isfinite(t).all(), name
        rel = ((t - r).norm() / r.norm()).item()
        assert rel < 1e-5, f'{name} rel_l2={rel:.3e}'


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
    ('B', 'T', 'H', 'D', 'O', 'activation', 'is_rms_norm', 'linear_bias', 'dtype'),
    [
        # D <= 512 and D > 512 select the two backward kernels; H is None for 3D and an int for 4D head-wise flattening
        pytest.param(
            *test,
            id=f"B{test[0]}_T{test[1]}_H{test[2]}_D{test[3]}_O{test[4]}_{test[5]}_rms{test[6]}_bias{test[7]}_{test[8]}",
        )
        for test in [
            (2, 64, None, 64, 32, "swish", False, False, torch.float32),
            (2, 64, None, 64, 32, "swish", True, True, torch.float32),
            (2, 500, None, 1024, 256, "swish", False, True, torch.float32),
            (2, 500, None, 1024, 256, "sigmoid", True, False, torch.float32),
            (2, 63, 4, 128, 256, "sigmoid", True, False, torch.bfloat16),
            (2, 65, 3, 64, 192, "silu", False, True, torch.bfloat16),
        ]
    ],
)
def test_norm_swish_gate_linear(
    B: int,
    T: int,
    H: int | None,
    D: int,
    O: int,
    activation: str,
    is_rms_norm: bool,
    linear_bias: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    eps = 1e-5
    x_shape = (B, T, D) if H is None else (B, T, H, D)
    in_features = D if H is None else H * D
    x = torch.randn(x_shape, device=device, dtype=dtype)
    g = torch.randn(x_shape, device=device, dtype=dtype)
    nw = torch.randn(D, device=device, dtype=dtype)
    lw = (torch.randn(O, in_features, device=device, dtype=dtype) / in_features ** 0.5)
    lb = torch.randn(O, device=device, dtype=dtype) if linear_bias else None
    do = torch.randn(B, T, O, device=device, dtype=dtype)

    def leaves():
        return [t.clone().requires_grad_(True) if t is not None else None for t in (x, g, lw, lb)]

    tri_x, tri_g, tri_lw, tri_lb = leaves()
    if activation == "swish" and H is None:
        cls = FusedRMSNormSwishGateLinear if is_rms_norm else FusedLayerNormSwishGateLinear
        tri = cls(D, eps=eps).to(device=device, dtype=dtype)
    else:
        cls = FusedRMSNormGatedLinear if is_rms_norm else FusedLayerNormGatedLinear
        tri = cls(D, eps=eps, activation=activation).to(device=device, dtype=dtype)
    tri.weight.data.copy_(nw)
    tri_out = tri(tri_x, tri_g, tri_lw, tri_lb)
    tri_out.backward(do)

    ref_x, ref_g, ref_lw, ref_lb = [t.detach().float().requires_grad_(True) if t is not None else None for t in (x, g, lw, lb)]
    ref_nw = nw.detach().float().requires_grad_(True)
    if is_rms_norm:
        ref_norm = ref_x * torch.rsqrt(ref_x.pow(2).mean(-1, keepdim=True) + eps) * ref_nw
    else:
        ref_norm = F.layer_norm(ref_x, (D,), ref_nw, None, eps)
    act_fn = F.sigmoid if activation == "sigmoid" else F.silu
    ref_y = (ref_norm * act_fn(ref_g)).reshape(B, T, in_features)
    ref_out = F.linear(ref_y, ref_lw, ref_lb)
    ref_out.backward(do.float())

    tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    assert_close('           out', ref_out.to(dtype), tri_out, tol)
    assert_close('            dx', ref_x.grad.to(dtype), tri_x.grad, tol)
    assert_close('            dg', ref_g.grad.to(dtype), tri_g.grad, tol)
    assert_close('  dnorm_weight', ref_nw.grad.to(dtype), tri.weight.grad, tol)
    assert_close('dlinear_weight', ref_lw.grad.to(dtype), tri_lw.grad, tol)
    if linear_bias:
        assert_close('  dlinear_bias', ref_lb.grad.to(dtype), tri_lb.grad, tol)


def test_norm_gated_linear_grad_demand_and_saved_tensors():
    torch.manual_seed(42)
    B, T, H, D, O = 2, 128, 4, 64, 128
    in_features = H * D
    mod = FusedRMSNormGatedLinear(D, eps=1e-5, activation="sigmoid").to(device=device, dtype=torch.float32)
    linear = nn.Linear(in_features, O, bias=True, device=device, dtype=torch.float32)
    x = torch.randn(B, T, H, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(B, T, H, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn(B, T, O, device=device, dtype=torch.bfloat16)

    saved: list[torch.Tensor] = []
    with (
        torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t), t)[1], lambda t: t),
        torch.amp.autocast(device_type=device, dtype=torch.bfloat16),
    ):
        out = mod(x, g, linear.weight, linear.bias)
    # raw fp32 parameter references are saved directly without intermediate gated-norm output [B, T, H, D]
    assert any(t is linear.weight for t in saved)
    assert any(t is mod.weight for t in saved)
    assert sum(1 for t in saved if t.numel() == x.numel()) == 2
    out.backward(do)
    assert linear.weight.grad.dtype == torch.float32
    assert linear.bias.grad.dtype == torch.float32
    expected_x_grad = x.grad.detach().clone()
    expected_lw_grad = linear.weight.grad.detach().clone()

    # frozen inputs/norm skip norm backward while still computing the exact linear weight gradient
    x_frozen = x.detach().requires_grad_(False)
    g_frozen = g.detach().requires_grad_(False)
    mod.weight.requires_grad_(False)
    linear.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
        out_frozen = mod(x_frozen, g_frozen, linear.weight, linear.bias)
    out_frozen.backward(do)
    assert_close('dlinear_weight_frozen', expected_lw_grad, linear.weight.grad, 1e-3)

    # frozen linear skips output recomputation in norm backward while preserving input gradients
    mod.weight.requires_grad_(True)
    linear.weight.requires_grad_(False)
    x2 = x.detach().clone().requires_grad_(True)
    g2 = g.detach().clone().requires_grad_(True)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
        out_no_dw = mod(x2, g2, linear.weight, linear.bias)
    out_no_dw.backward(do)
    assert_close('dx_frozen_linear', expected_x_grad, x2.grad, 1e-3)

    with pytest.raises(ValueError, match="Incompatible shapes"):
        mod(x2, g2, torch.randn(O, D + 1, device=device, dtype=torch.bfloat16), None)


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


@pytest.mark.skipif(IS_NPU, reason='Ascend uses separate gated norm kernels')
@pytest.mark.parametrize(
    ('T', 'D', 'scale', 'activation', 'is_rms_norm'),
    [
        pytest.param(32, 256, 1e20, 'swish', True, id='rms-2d-swish-1e20'),
        pytest.param(16, 1024, 1e20, 'swish', True, id='rms-row-swish-1e20'),
        pytest.param(16, 300, 1e37, 'sigmoid', True, id='rms-nonpow2-sigmoid-1e37'),
        pytest.param(16, 256, 1e20, 'swish', False, id='ln-2d-swish-1e20'),
    ],
)
def test_gated_norm_extreme_scale(T: int, D: int, scale: float, activation: str, is_rms_norm: bool):
    torch.manual_seed(42)
    eps = 1e-5
    x = (torch.randn(T, D, device=device, dtype=torch.float32) * scale).requires_grad_(True)
    g = torch.randn(T, D, device=device, dtype=torch.float32).requires_grad_(True)
    w = torch.randn(D, device=device, dtype=torch.float32).requires_grad_(True)
    b = torch.randn(D, device=device, dtype=torch.float32).requires_grad_(True) if not is_rms_norm else None
    dy = torch.randn(T, D, device=device, dtype=torch.float32)

    inputs = [t for t in (x, g, w, b) if t is not None]
    if is_rms_norm:
        y = rms_norm_gated(x, g, w, None, activation=activation, eps=eps)
    else:
        y = layer_norm_gated(x, g, w, b, activation=activation, eps=eps)
    tri_grads = torch.autograd.grad(y, inputs, dy)

    ref_x = x.detach().cpu().double().requires_grad_(True)
    ref_g = g.detach().cpu().double().requires_grad_(True)
    ref_w = w.detach().cpu().double().requires_grad_(True)
    ref_b = b.detach().cpu().double().requires_grad_(True) if b is not None else None
    ref_inputs = [t for t in (ref_x, ref_g, ref_w, ref_b) if t is not None]
    if is_rms_norm:
        ref_norm = F.rms_norm(ref_x, (D,), ref_w, eps)
    else:
        ref_norm = F.layer_norm(ref_x, (D,), ref_w, ref_b, eps)
    act_fn = F.silu if activation == 'swish' else torch.sigmoid
    ref_y = ref_norm * act_fn(ref_g)
    ref_grads = torch.autograd.grad(ref_y, ref_inputs, dy.cpu().double())

    assert torch.isfinite(y).all()
    assert y.count_nonzero() > 0
    assert_close('y', ref_y.to(device=device, dtype=torch.float32), y, 1e-4, err_atol=0)
    names = ('dx', 'dg', 'dw') if is_rms_norm else ('dx', 'dg', 'dw', 'db')
    for name, ref_g_t, tri_g_t in zip(names, ref_grads, tri_grads, strict=True):
        assert torch.isfinite(tri_g_t).all()
        ref_cmp = ref_g_t.to(device=device, dtype=torch.float32)
        tri_cmp = tri_g_t
        if name == 'dx':
            # Scale O(1/scale) dx to O(1) so assert_close's 1e-8 denominator floor cannot mask zeros.
            ref_cmp = ref_cmp * scale
            tri_cmp = tri_cmp * scale
        assert_close(name, ref_cmp, tri_cmp, 1e-4, err_atol=0)
