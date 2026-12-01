# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib.util
import inspect
import os

import pytest
import torch
import torch.nn.functional as F
from einops import repeat

from fla import backends
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.fused_recurrent import FusedRecurrentFunction, fused_recurrent_gated_delta_rule_fwd
from fla.ops.gated_delta_rule.gate import fused_gdn_gate, naive_gdn_gate
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.utils import (
    IS_INTEL_ALCHEMIST,
    IS_NPU,
    IS_NVIDIA_BLACKWELL,
    IS_NVIDIA_HOPPER,
    IS_NVIDIA_SM100,
    IS_NVIDIA_SM120,
    TRITON_ABOVE_3_8_0,
    assert_close,
    device,
)


def _unwrap_autotuner(fn):
    while not hasattr(fn, 'configs'):
        fn = fn.fn
    return fn


def test_chunk_gated_delta_rule_fwd_h_blackwell_triton_guard():
    if not IS_NVIDIA_BLACKWELL:
        pytest.skip(reason='Blackwell guard is only active on Blackwell GPUs')

    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64

    tuner = _unwrap_autotuner(chunk_gated_delta_rule_fwd_kernel_h_blockdim64)
    assert {config.num_warps for config in tuner.configs} == {2}


def test_chunk_fwd_o_blackwell_triton_guard():
    if not IS_NVIDIA_BLACKWELL:
        pytest.skip(reason='Blackwell guard is only active on Blackwell GPUs')

    from fla.ops.common.chunk_o import chunk_fwd_kernel_o

    tuner = _unwrap_autotuner(chunk_fwd_kernel_o)
    assert {config.num_warps for config in tuner.configs} == ({2, 4, 8} if TRITON_ABOVE_3_8_0 else {2, 4})


def test_chunk_bwd_dv_local_blackwell_triton_guard():
    if not IS_NVIDIA_BLACKWELL:
        pytest.skip(reason='Blackwell guard is only active on Blackwell GPUs')

    from fla.ops.common.chunk_o import chunk_bwd_kernel_dv_local

    tuner = _unwrap_autotuner(chunk_bwd_kernel_dv_local)
    assert {config.num_warps for config in tuner.configs} == ({2, 4, 8} if TRITON_ABOVE_3_8_0 else {2, 4})


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 1, 64, 1, 1, torch.float),
            (2, 500, 4, 4, 60, 1, 1, torch.float),
            (2, 1000, 2, 8, 128, 1, 0.1, torch.float),
            (3, 1024, 2, 2, 128, 0.1, 1, torch.float),
            (4, 1024, 3, 3, 128, 1, 10, torch.float),
            (4, 2048, 4, 4, 64, 0.1, 1, torch.float),
            (2, 1024, 4, 4, 128, 1, 0.1, torch.float16),
            (2, 1024, 4, 8, 128, 1, 10, torch.float16),
            # single-token decode with grouped value heads
            (16, 1, 4, 12, 128, 1, 1, torch.float16),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=torch.float32)
    k = torch.randn(B, T, H, D, dtype=torch.float32)
    v = torch.randn(B, T, HV, D, dtype=dtype)
    beta = torch.rand(B, T, HV, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    g = g / gate_logit_normalizer
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0))
    ref, ref_ht = naive_recurrent_gated_delta_rule(
        q=F.normalize(repeat(q.clone(), 'b t h d -> b t (h g) d', g=HV // H), p=2, dim=-1).to(dtype),
        k=F.normalize(repeat(k.clone(), 'b t h d -> b t (h g) d', g=HV // H), p=2, dim=-1).to(dtype),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        use_qk_l2norm_in_kernel=True,
        output_final_state=True,
    )
    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)

    if D & (D - 1):
        numel = B * T * HV * D
        for name in ('gk', 'gv'):
            storage = torch.full((numel + 64,), float("nan"), device=device)
            gg = storage[:numel].view(B, T, HV, D)
            gg.copy_(g.detach()[..., None].expand(B, T, HV, D))
            tri2, tri2_ht = fused_recurrent_gated_delta_rule(
                q=q.clone(),
                k=k.clone(),
                v=v.clone(),
                beta=beta.clone(),
                **{name: gg},
                scale=scale,
                initial_state=h0.clone(),
                use_qk_l2norm_in_kernel=True,
                output_final_state=True,
            )
            assert_close(name, ref, tri2, 0.002)
            assert_close(f'{name}_ht', ref_ht, tri2_ht, 0.002)


@pytest.mark.parametrize('beta_shape', [(1, 20, 2, 128), (1, 20, 3)])
def test_chunk_rejects_non_headwise_beta(beta_shape):
    q = torch.zeros(1, 20, 1, 128, dtype=torch.bfloat16, device=device)
    v = torch.zeros(1, 20, 2, 128, dtype=q.dtype, device=device)
    g = torch.zeros(1, 20, 2, device=device)
    beta = torch.ones(beta_shape, device=device)
    with pytest.raises(ValueError, match='beta must have shape'):
        chunk_gated_delta_rule(q, q, v, g, beta)


@pytest.mark.parametrize('HV', [2, 6], ids=['fewer-value-heads', 'uneven-groups'])
def test_fused_recurrent_rejects_invalid_gva_heads(HV, monkeypatch):
    H = 4
    q = torch.empty(1, 2, H, 32, dtype=torch.bfloat16, device=device)
    v = q.new_empty(1, 2, HV, 32)
    monkeypatch.setattr(FusedRecurrentFunction, 'apply', lambda *args: pytest.fail('invalid GVA heads reached the kernel'))
    with pytest.raises(ValueError, match=rf'HV={HV}\).*divisible by num_heads \(H={H}\)'):
        fused_recurrent_gated_delta_rule(q=q, k=q, v=v)


def test_fused_recurrent_default_beta_gva():
    """`beta=None` must default to ones over the HV value heads; sizing it from
    q ([B, T, H]) makes the kernel read out of bounds under GVA (HV > H)."""
    torch.manual_seed(42)
    B, T, H, HV, D = 2, 64, 2, 4, 64
    q = torch.randn(B, T, H, D, dtype=torch.float32, device=device)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1)
    v = torch.randn(B, T, HV, D, dtype=torch.float32, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device))

    o_default, ht_default = fused_recurrent_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=None, output_final_state=True,
    )
    o_ones, ht_ones = fused_recurrent_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=torch.ones(B, T, HV, dtype=torch.float32, device=device), output_final_state=True,
    )
    assert torch.equal(o_default, o_ones)
    assert torch.equal(ht_default, ht_ones)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'gate_logit_normalizer', 'mask_p', 'use_qk_l2norm_in_kernel', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-mask_p{}-use_qk_l2norm_in_kernel{}-{}".format(*test),
        )
        for test in [
            (4, 1024, 4, 4, 128, 0.1, 1, 1.0, False, torch.float16),
            (2, 75, 4, 4, 64, 1, 0.01, 0, False, torch.float16),
            (2, 500, 3, 3, 60, 1, 1, 0, False, torch.float16),
            (2, 1000, 3, 3, 64, 0.1, 1, 0.5, False, torch.float16),
            (3, 1024, 4, 4, 100, 1, 0.1, 0, False, torch.float16),
            (4, 1024, 4, 4, 128, 0.1, 1, 0, True, torch.float16),
            (2, 1500, 4, 4, 128, 0.1, 10, 0, False, torch.float16),
            (4, 2048, 8, 8, 64, 0.1, 1, 0, False, torch.float16),
            (2, 256, 2, 4, 64, 1, 1, 0, False, torch.float16),
            (2, 512, 2, 8, 64, 1, 0.1, 0, True, torch.float16),
            (2, 1024, 4, 8, 128, 0.1, 1, 0, False, torch.float16),
            # fp32 keys wider than 128 must fit Ampere shared memory in bwd_dhu
            (1, 128, 2, 2, 256, 0.1, 1, 0, False, torch.float32),
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    mask_p: float,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1" and HV != H and not IS_NPU:
        pytest.skip(
            reason="GQA (HV != H) is not supported by the tilelang backend; "
            "covered by the Triton baseline run."
        )
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    assert HV % H == 0
    G = HV // H

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, HV, D, dtype=dtype)
    beta = torch.rand(B, T, HV, dtype=torch.float).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    g = g / gate_logit_normalizer
    g = g * (torch.rand_like(g) > mask_p)
    h0 = torch.zeros(B, HV, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g, h0))

    tri, tri_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    ref, ref_ht = naive_recurrent_gated_delta_rule(
        q=F.normalize(repeat(q.clone(), 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
        k=F.normalize(repeat(k.clone(), 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
    )

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'gate_logit_normalizer', 'dtype', 'chunk_size'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate{}-{}-chunk{}".format(*test))
        for chunk_size in [16, 32, 64]
        for test in [
            (1, 64, 2, 4, 32, 0.1, 1.0, torch.float32, chunk_size),
        ]
    ],
)
def test_chunk_with_chunk_size(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
    chunk_size: int,
):
    torch.manual_seed(42)
    assert HV % H == 0
    G = HV // H

    q = torch.rand(B, T, H, D, dtype=dtype, device=device)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device)
    v = torch.rand(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=torch.float32, device=device).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device)) / gate_logit_normalizer
    h0 = torch.zeros(B, HV, D, D, dtype=torch.float32, device=device)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run_ref():
        q_, k_, v_, beta_, g_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, beta, g, h0))
        o, ht = naive_recurrent_gated_delta_rule(
            q=F.normalize(repeat(q_, 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
            k=F.normalize(repeat(k_, 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
            v=v_,
            beta=beta_,
            g=g_,
            scale=scale,
            initial_state=h0_,
            output_final_state=True,
        )
        ((o * do).sum() + (ht * dht).sum()).backward()
        return o, ht, q_.grad, k_.grad, v_.grad, beta_.grad, g_.grad, h0_.grad

    def run_tri(chunk_size: int):
        q_, k_, v_, beta_, g_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, beta, g, h0))
        o, ht = chunk_gated_delta_rule(
            q=F.normalize(q_, p=2, dim=-1),
            k=F.normalize(k_, p=2, dim=-1),
            v=v_,
            beta=beta_,
            g=g_,
            scale=scale,
            initial_state=h0_,
            output_final_state=True,
            chunk_size=chunk_size,
        )
        ((o * do).sum() + (ht * dht).sum()).backward()
        return o, ht, q_.grad, k_.grad, v_.grad, beta_.grad, g_.grad, h0_.grad

    ref_o, ref_ht, ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = run_ref()
    tri_o, tri_ht, tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = run_tri(chunk_size)

    assert_close(f'o@{chunk_size}', ref_o, tri_o, 0.005)
    assert_close(f'ht@{chunk_size}', ref_ht, tri_ht, 0.005)
    assert_close(f'dq@{chunk_size}', ref_dq, tri_dq, 0.005)
    assert_close(f'dk@{chunk_size}', ref_dk, tri_dk, 0.005)
    assert_close(f'dv@{chunk_size}', ref_dv, tri_dv, 0.005)
    assert_close(f'db@{chunk_size}', ref_dbeta, tri_dbeta, 0.01)
    assert_close(f'dg@{chunk_size}', ref_dg, tri_dg, 0.01)
    assert_close(f'dh0@{chunk_size}', ref_dh0, tri_dh0, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'use_qk_l2norm_in_kernel', 'allow_neg_eigval', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-HV{}-D{}-scale{}-use_qk_l2norm_in_kernel{}-allow_neg_eigval{}-{}".format(*test),
        )
        for test in [
            (2, 500, 4, 4, 64, 1, False, False, torch.float16),
            (3, 1024, 4, 4, 128, 0.1, True, True, torch.float16),
            (2, 1024, 4, 8, 128, 0.1, False, True, torch.float16),
            (4, 2048, 8, 8, 64, 0.1, True, False, torch.float16),
        ]
    ],
)
def test_chunk_beta_sigmoid_in_kernel(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    allow_neg_eigval: bool,
    dtype: torch.dtype,
):
    """`use_beta_sigmoid_in_kernel=True` (raw beta logits) matches manual sigmoid + autograd."""
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1" and HV != H and not IS_NPU:
        pytest.skip(
            reason="GQA (HV != H) is not supported by the tilelang backend; "
            "covered by the Triton baseline run."
        )
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    assert HV % H == 0

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, HV, D, dtype=dtype)
    beta = torch.randn(B, T, HV, dtype=torch.float)
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    h0 = torch.zeros(B, HV, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g, h0))

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    # in-kernel sigmoid: `beta` is passed as raw logits
    tri, tri_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=allow_neg_eigval,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    # reference: apply sigmoid (and the allow_neg_eigval x2) in PyTorch, then default path
    ref, ref_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone().sigmoid() * (2 if allow_neg_eigval else 1),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=False,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.008)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'scale', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-K{}-V{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 1, 64, 64, 1, 1, torch.float16),
            (2, 500, 3, 3, 60, 60, 1, 1, torch.float16),
            (3, 1024, 4, 4, 128, 128, 0.1, 1, torch.float16),
            (4, 2048, 8, 8, 64, 64, 0.1, 1, torch.float16),
            # all four K-slabs
            (1, 128, 2, 2, 256, 256, 0.1, 1, torch.bfloat16),
            # asymmetric K != V with GVA
            (2, 128, 2, 4, 100, 60, 0.1, 1, torch.bfloat16),
        ]
    ],
)
def test_chunk_state_v_first(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and max(K, V) > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')

    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, HV, V, dtype=dtype)
    beta = torch.rand(B, T, HV, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    g = g / gate_logit_normalizer
    # Non-zero initial state so transpose load path is actually exercised
    h0_kv = torch.randn(B, HV, K, V, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    q, k, v, beta, g, h0_kv, h0_vk = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g, h0_kv, h0_vk))

    tri, tri_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        state_v_first=True,
    )
    do = torch.randn_like(v)
    dht_vk = torch.randn(B, HV, V, K, dtype=torch.float32, device=device)
    dht_kv = dht_vk.transpose(-1, -2).contiguous()
    ((tri * do).sum() + (tri_ht * dht_vk).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0_vk.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0_vk.grad = None

    ref, ref_ht = chunk_gated_delta_rule(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        state_v_first=False,
    )
    ((ref * do).sum() + (ref_ht * dht_kv).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0_kv.grad

    assert_close('o', ref, tri, 1e-4)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-4)
    assert_close('dq', ref_dq, tri_dq, 1e-4)
    assert_close('dk', ref_dk, tri_dk, 1e-4)
    assert_close('dv', ref_dv, tri_dv, 1e-4)
    assert_close('db', ref_dbeta, tri_dbeta, 1e-4)
    assert_close('dg', ref_dg, tri_dg, 1e-4)
    assert_close('dh0', ref_dh0, tri_dh0.transpose(-1, -2), 1e-4)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 1, 64, 1, 1, torch.float),
            (2, 500, 4, 4, 60, 1, 1, torch.float),
            (2, 1000, 2, 8, 128, 1, 0.1, torch.float),
            (3, 1024, 2, 2, 128, 0.1, 1, torch.float),
            (4, 2048, 4, 4, 64, 0.1, 1, torch.float),
        ]
    ],
)
def test_fused_recurrent_state_v_first(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=torch.float32)
    k = torch.randn(B, T, H, D, dtype=torch.float32)
    v = torch.randn(B, T, HV, D, dtype=dtype)
    beta = torch.rand(B, T, HV, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32))
    g = g / gate_logit_normalizer
    h0_kv = torch.randn(B, HV, D, D, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    q, k, v, beta, g, h0_kv, h0_vk = map(lambda x: x.to(device), (q, k, v, beta, g, h0_kv, h0_vk))

    ref, ref_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        use_qk_l2norm_in_kernel=True,
        output_final_state=True,
        state_v_first=False,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        use_qk_l2norm_in_kernel=True,
        output_final_state=True,
        state_v_first=True,
    )
    assert_close('o', ref, tri, 1e-4)
    assert_close('ht', ref_ht, tri_ht.transpose(-1, -2), 1e-4)

    # the legacy `transpose_state_layout` kwarg maps to `state_v_first` with a warning,
    # and passing both names at once is rejected
    with pytest.warns(DeprecationWarning):
        fused_recurrent_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, transpose_state_layout=True)
    with pytest.raises(ValueError):
        fused_recurrent_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, state_v_first=True, transpose_state_layout=True)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'cu_seqlens', 'state_v_first', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-cu_seqlens{}-state_v_first{}-{}".format(*test))
        for test in [
            (16, 1, 4, 4, 128, None, False, torch.bfloat16),
            (2, 300, 2, 8, 64, None, False, torch.float),
            (2, 300, 2, 4, 100, None, True, torch.float),
            (1, 400, 4, 4, 64, [0, 15, 250, 400], False, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_inplace_final_state(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    cu_seqlens: list[int] | None,
    state_v_first: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device))
    if cu_seqlens is not None:
        cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    h0 = torch.randn(N, HV, D, D, dtype=torch.float32, device=device)

    kwargs = dict(q=q, k=k, v=v, g=g, beta=beta, scale=D ** -0.5, state_v_first=state_v_first, cu_seqlens=cu_seqlens)
    ref, ref_ht = fused_recurrent_gated_delta_rule_fwd(initial_state=h0.clone(), output_final_state=True, **kwargs)
    state = h0.clone()
    tri, tri_ht = fused_recurrent_gated_delta_rule_fwd(initial_state=state, inplace_final_state=True, **kwargs)

    assert tri_ht.data_ptr() == state.data_ptr()
    assert torch.equal(ref, tri)
    assert torch.equal(ref_ht, state)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'has_dt_bias', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-HV{}-D{}-scale{}-has_dt_bias{}-{}".format(*test),
        )
        for test in [
            (1, 64, 1, 1, 64, 1, False, torch.float),
            (2, 256, 2, 2, 64, 1, True, torch.float),
            (2, 512, 2, 4, 64, 0.1, True, torch.float16),
            (3, 1000, 2, 8, 128, 1, False, torch.float16),
            (4, 1024, 4, 4, 128, 0.1, True, torch.float16),
        ]
    ],
)
def test_fused_recurrent_gate_in_kernel(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    has_dt_bias: bool,
    dtype: torch.dtype,
):
    """fused_recurrent_gated_delta_rule with use_gate_in_kernel=True matches manual gate."""
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g_raw = torch.randn(B, T, HV, dtype=torch.float32, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) if has_dt_bias else None
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'scale', 'allow_neg_eigval', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-scale{}-allow_neg_eigval{}-{}".format(*test))
        for test in [
            (1, 64, 1, 1, 64, 1, False, torch.float),
            (2, 512, 2, 4, 64, 0.1, True, torch.float16),
            (3, 1000, 2, 8, 128, 1, True, torch.float16),
            (4, 1024, 4, 4, 128, 0.1, False, torch.float16),
        ]
    ],
)
def test_fused_recurrent_beta_sigmoid_in_kernel(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    allow_neg_eigval: bool,
    dtype: torch.dtype,
):
    """fused_recurrent_gated_delta_rule with use_beta_sigmoid_in_kernel=True matches manual sigmoid."""
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.randn(B, T, HV, dtype=dtype, device=device)
    g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.float32, device=device))
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)

    # reference: apply sigmoid (and the allow_neg_eigval x2) in PyTorch, then default path
    ref, ref_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone().sigmoid() * (2 if allow_neg_eigval else 1),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    # in-kernel sigmoid: `beta` is passed as raw logits
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=allow_neg_eigval,
    )
    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ('H', 'HV', 'D', 'has_dt_bias', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-HV{}-D{}-has_dt_bias{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (2, 2, 64, True, [0, 15, 100, 300], torch.float16),
            (2, 4, 64, False, [0, 256, 500, 1000], torch.float16),
            (4, 4, 128, True, [0, 15, 100, 300, 1200, 2000], torch.float16),
        ]
    ],
)
def test_fused_recurrent_gate_in_kernel_varlen(
    H: int,
    HV: int,
    D: int,
    has_dt_bias: bool,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    """Varlen fused_recurrent_gated_delta_rule with use_gate_in_kernel=True."""
    torch.manual_seed(42)
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1].item()
    N = len(cu_seqlens) - 1

    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(1, T, HV, dtype=dtype, device=device).sigmoid()
    g_raw = torch.randn(1, T, HV, dtype=torch.float32, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1, 16))
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) if has_dt_bias else None
    h0 = torch.randn(N, HV, D, D, dtype=torch.float32, device=device)

    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    tri, tri_ht = fused_recurrent_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)


@pytest.mark.parametrize(
    ('H', 'HV', 'D', 'mask_p', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-HV{}-D{}-mask_p{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 4, 60, 0, [0, 15], torch.float16),
            (4, 4, 64, 0, [0, 256, 500, 1000], torch.float16),
            (4, 4, 64, 0.5, [0, 256, 500, 1000], torch.float16),
            (4, 4, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.float16),
            (2, 4, 64, 0, [0, 256, 500, 1000], torch.float16),
            (2, 8, 64, 0, [0, 256, 500, 1000], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    HV: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    assert HV % H == 0
    G = HV // H
    # randomly split the sequence into N segments
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn((1, T, HV, D), dtype=dtype)
    g = F.logsigmoid(torch.rand(1, T, HV, dtype=dtype))
    g = g * (torch.rand_like(g) > mask_p)
    beta = torch.rand(1, T, HV, dtype=torch.float).sigmoid()
    h0 = torch.randn((N, HV, D, D), dtype=dtype)

    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0))
    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i = naive_recurrent_gated_delta_rule(
            q=repeat(q[:, cu_seqlens[i]:cu_seqlens[i+1]], 'b t h d -> b t (h g) d', g=G),
            k=repeat(k[:, cu_seqlens[i]:cu_seqlens[i+1]], 'b t h d -> b t (h g) d', g=G),
            v=v[:, cu_seqlens[i]:cu_seqlens[i+1]],
            beta=beta[:, cu_seqlens[i]:cu_seqlens[i+1]],
            g=g[:, cu_seqlens[i]:cu_seqlens[i+1]],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, 1)
    ref_ht = torch.cat(ref_ht, 0)

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.007)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.007)
    assert_close('db', ref_dbeta, tri_dbeta, 0.015)
    assert_close('dg', ref_dg, tri_dg, 0.015)
    assert_close('dh0', ref_dh0, tri_dh0, 0.007)


@pytest.mark.parametrize(
    ('T', 'H', 'HV', 'K', 'V', 'cu_seqlens', 'state_v_first', 'use_gate_in_kernel', 'chunk_size', 'dtype'),
    [
        pytest.param(*test, id="T{}-H{}-HV{}-K{}-V{}-cu_seqlens{}-v_first{}-gate{}-chunk_size{}-{}".format(*test))
        for test in [
            (1000, 4, 4, 64, 64, None, False, False, 64, torch.bfloat16),
            (1024, 2, 4, 64, 32, None, True, False, 32, torch.float16),
            (500, 4, 4, 60, 64, None, False, True, 64, torch.float16),
            (1000, 2, 4, 64, 64, [0, 256, 500, 1000], False, False, 64, torch.bfloat16),
            (1000, 4, 4, 64, 64, [0, 15, 100, 1000], True, True, 64, torch.float16),
        ]
    ],
)
def test_chunk_disable_recompute(T, H, HV, K, V, cu_seqlens, state_v_first, use_gate_in_kernel, chunk_size, dtype, monkeypatch):
    """Saved forward intermediates must give the same outputs and gradients as recomputing them."""
    import fla.ops.gated_delta_rule.chunk as chunk_module

    torch.manual_seed(42)
    B = 1 if cu_seqlens is not None else 2
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    if cu_seqlens is not None:
        cu_seqlens = torch.tensor(cu_seqlens, device=device)
    q = torch.randn(B, T, H, K, dtype=dtype)
    k = torch.randn(B, T, H, K, dtype=dtype)
    v = torch.randn(B, T, HV, V, dtype=dtype)
    g = torch.randn(B, T, HV) if use_gate_in_kernel else F.logsigmoid(torch.randn(B, T, HV))
    beta = torch.rand(B, T, HV).sigmoid()
    h0 = torch.randn(N, HV, V, K) if state_v_first else torch.randn(N, HV, K, V)
    A_log = torch.randn(HV) if use_gate_in_kernel else None
    inputs = [x.to(device).requires_grad_() for x in (q, k, v, g, beta, h0, A_log) if x is not None]
    do, dht = torch.randn_like(inputs[2]), torch.randn_like(inputs[5])

    def run(disable_recompute):
        q, k, v, g, beta, h0, *A_log = inputs
        o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            disable_recompute=disable_recompute,
            **({'use_gate_in_kernel': True, 'A_log': A_log[0]} if A_log else {}),
        )
        return o, ht, *torch.autograd.grad((o * do).sum() + (ht * dht).sum(), inputs)

    expected = run(False)

    def fail(**kwargs):
        raise AssertionError('disable_recompute=True must not recompute w and u')
    monkeypatch.setattr(chunk_module, 'recompute_w_u_fwd', fail)
    for name, ref, tri in zip(('o', 'ht', 'dq', 'dk', 'dv', 'dg', 'db', 'dh0', 'dA_log'), expected, run(True)):
        assert torch.equal(ref, tri), name


def test_chunk_disable_recompute_rejects_intermediate_states():
    x = torch.randn(1, 64, 2, 32, device=device, dtype=torch.bfloat16)
    g = torch.zeros(1, 64, 2, device=device)
    with torch.no_grad(), pytest.raises(AssertionError, match='disable_recompute'):
        chunk_gated_delta_rule(x, x, x, g, g, return_intermediate_states=True, disable_recompute=True)


@pytest.mark.parametrize(
    ('H', 'D', 'mask_p', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-mask_p{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 60, 0, [0, 8192], torch.float16),
            (4, 60, 0, [0, 15], torch.float16),
            (4, 64, 0, [0, 256, 500, 1000], torch.float16),
            (4, 64, 0.5, [0, 256, 500, 1000], torch.float16),
            (4, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
@torch.inference_mode()
def test_chunk_varlen_prefill(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    # randomly split the sequence into N segments
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype).to(device)
    k = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype).to(device)
    v = torch.randn((1, T, H, D), dtype=dtype).to(device)
    g = F.logsigmoid(torch.rand(1, T, H, dtype=dtype)).to(device)
    g = g * (torch.rand_like(g) > mask_p)
    beta = torch.rand(1, T, H, dtype=dtype).sigmoid().to(device)
    h0 = torch.randn((N, H, D, D), dtype=dtype).to(device)

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        g=g.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i = naive_recurrent_gated_delta_rule(
            q=q[:, cu_seqlens[i]:cu_seqlens[i+1]],
            k=k[:, cu_seqlens[i]:cu_seqlens[i+1]],
            v=v[:, cu_seqlens[i]:cu_seqlens[i+1]],
            beta=beta[:, cu_seqlens[i]:cu_seqlens[i+1]],
            g=g[:, cu_seqlens[i]:cu_seqlens[i+1]],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, 1)
    ref_ht = torch.cat(ref_ht, 0)

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'has_dt_bias', 'use_qk_l2norm_in_kernel', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-D{}-scale{}-has_dt_bias{}-use_qk_l2norm{}-{}".format(*test),
        )
        for test in [
            (2, 75, 4, 64, 1, True, True, torch.float16),
            (2, 500, 3, 60, 1, False, False, torch.float16),
            (2, 1000, 3, 64, 0.1, True, False, torch.float16),
            (3, 1024, 4, 100, 1, True, True, torch.float16),
            (4, 1024, 4, 128, 0.1, False, True, torch.float16),
            (4, 2048, 8, 64, 0.1, True, False, torch.float16),
        ]
    ],
)
def test_chunk_gate_in_kernel(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    has_dt_bias: bool,
    use_qk_l2norm_in_kernel: bool,
    dtype: torch.dtype,
):
    """Test use_gate_in_kernel=True path: fused gate activation + chunk cumsum inside kernel."""
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    beta = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    # Raw gate input (before activation)
    g_raw = torch.randn(B, T, H, dtype=torch.float32)
    A_log = torch.randn(H, dtype=torch.float32)
    dt_bias = torch.randn(H, dtype=torch.float32) if has_dt_bias else None
    h0 = torch.zeros(B, H, D, D, dtype=torch.float32)

    q, k, v, beta, g_raw, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g_raw, h0))
    A_log = A_log.to(device).requires_grad_(True)
    dt_bias = dt_bias.to(device).requires_grad_(True) if dt_bias is not None else None

    # === Triton path: use_gate_in_kernel=True ===
    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g_raw.grad, h0.grad
    tri_dA_log = A_log.grad
    tri_ddt_bias = dt_bias.grad if dt_bias is not None else None
    q.grad = k.grad = v.grad = beta.grad = g_raw.grad = h0.grad = None
    A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    # === Reference path: manually compute gate, then use_gate_in_kernel=False ===
    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = chunk_gated_delta_rule(
        q=q.clone() if use_qk_l2norm_in_kernel else F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone() if use_qk_l2norm_in_kernel else F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    ref_dg = g_raw.grad
    ref_dA_log = A_log.grad
    ref_ddt_bias = dt_bias.grad if dt_bias is not None else None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    assert_close('dA_log', ref_dA_log, tri_dA_log, 0.02)
    if dt_bias is not None:
        assert_close('ddt_bias', ref_ddt_bias, tri_ddt_bias, 0.02)


@pytest.mark.parametrize(
    ('B', 'T', 'Hq', 'H', 'D', 'scale', 'has_dt_bias', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-Hq{}-H{}-D{}-scale{}-has_dt_bias{}-{}".format(*test),
        )
        for test in [
            (2, 256, 2, 4, 64, 1, True, torch.float16),
            (2, 512, 1, 4, 64, 0.1, False, torch.float16),
            (2, 512, 2, 8, 64, 1, True, torch.float16),
            (2, 1024, 4, 8, 128, 0.1, True, torch.float16),
        ]
    ],
)
def test_chunk_gate_in_kernel_gqa(
    B: int,
    T: int,
    Hq: int,
    H: int,
    D: int,
    scale: float,
    has_dt_bias: bool,
    dtype: torch.dtype,
):
    """Test use_gate_in_kernel=True with grouped value attention (HV > H)."""
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1" and Hq != H and not IS_NPU:
        pytest.skip(
            reason="GQA (Hq != H) is not supported by the tilelang backend; "
            "covered by the Triton baseline run."
        )
    torch.manual_seed(42)
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    assert H % Hq == 0

    q = torch.rand(B, T, Hq, D, dtype=dtype)
    k = torch.rand(B, T, Hq, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=dtype)
    beta = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    g_raw = torch.randn(B, T, H, dtype=torch.float32)
    A_log = torch.randn(H, dtype=torch.float32)
    dt_bias = torch.randn(H, dtype=torch.float32) if has_dt_bias else None
    h0 = torch.zeros(B, H, D, D, dtype=torch.float32)

    q, k, v, beta, g_raw, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g_raw, h0))
    A_log = A_log.to(device).requires_grad_(True)
    dt_bias = dt_bias.to(device).requires_grad_(True) if dt_bias is not None else None

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g_raw.grad, h0.grad
    tri_dA_log = A_log.grad
    tri_ddt_bias = dt_bias.grad if dt_bias is not None else None
    q.grad = k.grad = v.grad = beta.grad = g_raw.grad = h0.grad = None
    A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    ref_dg = g_raw.grad
    ref_dA_log = A_log.grad
    ref_ddt_bias = dt_bias.grad if dt_bias is not None else None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    assert_close('dA_log', ref_dA_log, tri_dA_log, 0.02)
    if dt_bias is not None:
        assert_close('ddt_bias', ref_ddt_bias, tri_ddt_bias, 0.02)


@pytest.mark.parametrize(
    ('H', 'D', 'has_dt_bias', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-has_dt_bias{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 60, True, [0, 15], torch.float16),
            (4, 64, False, [0, 256, 500, 1000], torch.float16),
            (4, 64, True, [0, 256, 500, 1000], torch.float16),
            (4, 100, True, [0, 15, 100, 300, 1200, 2000], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test because SKIP_TEST_CHUNK_VARLEN is set',
)
def test_chunk_gate_in_kernel_varlen(
    H: int,
    D: int,
    has_dt_bias: bool,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    """Test use_gate_in_kernel=True with variable-length sequences."""
    if IS_INTEL_ALCHEMIST and D > 128:
        pytest.skip(reason='chunk_gated_delta_rule is not supported on alchemist for D>128')
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'

    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.randn((1, T, H, D), dtype=dtype)
    k = torch.randn((1, T, H, D), dtype=dtype)
    v = torch.randn((1, T, H, D), dtype=dtype)
    beta = torch.rand(1, T, H, dtype=torch.float).sigmoid()
    g_raw = torch.randn(1, T, H, dtype=torch.float32)
    A_log = torch.randn(H, dtype=torch.float32)
    dt_bias = torch.randn(H, dtype=torch.float32) if has_dt_bias else None
    h0 = torch.randn((N, H, D, D), dtype=torch.float32)

    q, k, v, beta, g_raw, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g_raw, h0))
    A_log = A_log.to(device).requires_grad_(True)
    dt_bias = dt_bias.to(device).requires_grad_(True) if dt_bias is not None else None

    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_raw.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        A_log=A_log.clone(),
        dt_bias=dt_bias.clone() if dt_bias is not None else None,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g_raw.grad, h0.grad
    tri_dA_log = A_log.grad
    tri_ddt_bias = dt_bias.grad if dt_bias is not None else None
    q.grad = k.grad = v.grad = beta.grad = g_raw.grad = h0.grad = None
    A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    g_ref = naive_gdn_gate(g_raw, A_log, dt_bias)
    ref, ref_ht = chunk_gated_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g_ref,
        beta=beta.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, h0.grad
    ref_dg = g_raw.grad
    ref_dA_log = A_log.grad
    ref_ddt_bias = dt_bias.grad if dt_bias is not None else None

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.02)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    assert_close('dA_log', ref_dA_log, tri_dA_log, 0.02)
    if dt_bias is not None:
        assert_close('ddt_bias', ref_ddt_bias, tri_ddt_bias, 0.02)


@pytest.mark.parametrize(
    ('B', 'T', 'HV', 'HAS_BIAS'),
    [
        pytest.param(*test, id="B{}-T{}-HV{}-bias{}".format(*test))
        for test in [
            (1, 32, 2, False),
            (2, 64, 4, True),
            (4, 128, 8, True),
            (4, 128, 16, False),
        ]
    ],
)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('grad_scale', [1., 1e-8])
def test_gate(
    B: int,
    T: int,
    HV: int,
    HAS_BIAS: bool,
    dtype: torch.dtype,
    grad_scale: float,
):
    torch.manual_seed(42)
    g = torch.randn(B, T, HV, dtype=dtype)
    A_log = torch.log(torch.randn(HV, dtype=torch.float32).uniform_(1, 16))
    dt_bias = torch.randn(HV, dtype=torch.float32) if HAS_BIAS else None
    g, A_log = map(lambda x: x.to(device).requires_grad_(True), (g, A_log))
    if dt_bias is not None:
        dt_bias = dt_bias.to(device).requires_grad_(True)
    do = torch.randn_like(g, dtype=torch.float32) * grad_scale

    ref = naive_gdn_gate(
        g.clone(), A_log.clone(), dt_bias.clone() if dt_bias is not None else None,
    )
    tri = fused_gdn_gate(
        g.clone(), A_log.clone(), dt_bias.clone() if dt_bias is not None else None,
    )
    (ref * do).sum().backward(retain_graph=True)

    ref_dg, ref_dA = g.grad, A_log.grad
    ref_dbias = dt_bias.grad if dt_bias is not None else None
    g.grad = A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    (tri * do).sum().backward(retain_graph=True)
    tri_dg, tri_dA = g.grad, A_log.grad
    tri_dbias = dt_bias.grad if dt_bias is not None else None

    assert_close("o", ref, tri, 1e-4)
    assert_close("dg", ref_dg, tri_dg, 1e-4)
    assert_close("dA", ref_dA, tri_dA, 1e-4)
    if HAS_BIAS:
        assert_close("dbias", ref_dbias / grad_scale, tri_dbias / grad_scale, 1e-4)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}".format(*test))
        for test in [
            (1, 128, 1, 1, 64),
            (2, 256, 2, 4, 64),
        ]
    ],
)
@pytest.mark.skipif(IS_INTEL_ALCHEMIST, reason='Skipped on Intel Alchemist')
def test_prepare_wy_repr_bwd_no_g(B: int, T: int, H: int, HV: int, D: int):
    """
    Regression for #862: prepare_wy_repr_bwd previously left b_dk uninitialized
    and missed the dk-side contribution to db when g is None. With g=zeros, the
    USE_G=True path is exp(0)=1 throughout, so the no-g path must produce the
    same dk/dv/db. The public chunk_gated_delta_rule does not currently accept
    g=None (its bwd assumes g is a tensor), so the bug is only reachable
    through the helper and is exercised here directly.
    """
    torch.manual_seed(0)
    BT = 64
    dtype = torch.float32

    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g_zero = torch.zeros(B, T, HV, dtype=dtype, device=device)

    # Per-chunk unit-lower-triangular A — the bwd kernel just does linear algebra
    # against whatever A is supplied and does not require it to be the WY inverse.
    NT = T // BT
    A = torch.randn(B, NT, HV, BT, BT, dtype=dtype, device=device)
    A = torch.tril(A, diagonal=-1) + torch.eye(BT, dtype=dtype, device=device)
    A = A.permute(0, 1, 3, 2, 4).reshape(B, T, HV, BT).contiguous()
    # Forward smoke check that the no-g path also runs.
    _, _ = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g=None)

    dw = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    du = torch.randn(B, T, HV, D, dtype=dtype, device=device)

    dk_no_g, dv_no_g, db_no_g, dg_no_g = prepare_wy_repr_bwd(
        k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=None,
    )
    dk_zero_g, dv_zero_g, db_zero_g, dg_zero_g = prepare_wy_repr_bwd(
        k=k, v=v, beta=beta, A=A, dw=dw, du=du, g=g_zero,
    )

    assert dg_no_g is None
    assert_close('dk', dk_zero_g, dk_no_g, 1e-4)
    assert_close('dv', dv_zero_g, dv_no_g, 1e-4)
    assert_close('db', db_zero_g, db_no_g, 1e-4)


# ---------------------------------------------------------------------------
# FlashQLA backend tests
# ---------------------------------------------------------------------------

_FLASH_QLA_AVAILABLE = importlib.util.find_spec("flash_qla") is not None
# Backward is implemented on SM90/SM100/SM103 only, so the fwd+bwd parity tests stay gated on those.
_SKIP_FLASH_QLA = pytest.mark.skipif(
    device == "cpu" or not _FLASH_QLA_AVAILABLE or not (IS_NVIDIA_HOPPER or IS_NVIDIA_SM100),
    reason="FlashQLA backward requires an SM90/SM100 GPU and the flash_qla package",
)
# SM120 ships a forward kernel only; forward-parity tests additionally run there.
_SKIP_FLASH_QLA_FWD = pytest.mark.skipif(
    device == "cpu" or not _FLASH_QLA_AVAILABLE or not (IS_NVIDIA_HOPPER or IS_NVIDIA_SM100 or IS_NVIDIA_SM120),
    reason="FlashQLA backend requires an SM90/SM100/SM120 GPU and the flash_qla package",
)

_FLASH_QLA_RTOL = 0.008


def _flash_qla_run(monkeypatch, **kwargs):
    from fla.ops.gated_delta_rule.backends.flash_qla import FlashQLABackend
    monkeypatch.setenv("FLA_FLASH_QLA", "1")
    dispatched = []
    impl = FlashQLABackend.chunk_gated_delta_rule

    def spy(self, *args, **kw):
        dispatched.append(True)
        return impl(self, *args, **kw)

    monkeypatch.setattr(FlashQLABackend, "chunk_gated_delta_rule", spy)
    out = chunk_gated_delta_rule(**kwargs)
    assert dispatched, "FlashQLA backend was not dispatched; the test would only compare the Triton fallback"
    return out


def _flash_qla_gold(q, k, v, g, beta, scale, h0):
    HV = v.shape[2]
    H = q.shape[2]
    G = HV // H
    return naive_recurrent_gated_delta_rule(
        q=F.normalize(repeat(q.clone(), 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
        k=F.normalize(repeat(k.clone(), 'b t h d -> b t (h g) d', g=G), p=2, dim=-1),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )


@_SKIP_FLASH_QLA
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-{}".format(*test))
        for test in [
            (1, 1024, 4, 4, 128, torch.bfloat16),
            (2, 2048, 8, 8, 128, torch.bfloat16),
            (1, 4096, 16, 16, 128, torch.bfloat16),
            (1, 1024, 4, 4, 128, torch.float16),
            (2, 2048, 8, 8, 128, torch.float16),
            # GVA: HV > H
            (1, 1024, 2, 8, 128, torch.bfloat16),
            (2, 2048, 4, 16, 128, torch.bfloat16),
        ]
    ],
)
def test_flash_qla_chunk(B, T, H, HV, D, dtype, monkeypatch):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device))
    beta = torch.randn(B, T, HV, dtype=torch.float32, device=device).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5
    q, k, v, g, beta, h0 = (x.requires_grad_(True) for x in (q, k, v, g, beta, h0))

    ref_o, ref_ht = _flash_qla_gold(q, k, v, g, beta, scale, h0.clone())
    do = torch.randn_like(ref_o)
    dht = torch.randn_like(ref_ht)
    ((ref_o * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    tri_o, tri_ht = _flash_qla_run(
        monkeypatch,
        q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    ((tri_o * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dbeta, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad

    assert_close("  o", ref_o, tri_o, _FLASH_QLA_RTOL)
    assert_close(" ht", ref_ht, tri_ht.to(ref_ht.dtype), _FLASH_QLA_RTOL)
    assert_close(" dq", ref_dq, tri_dq, _FLASH_QLA_RTOL)
    assert_close(" dk", ref_dk, tri_dk, _FLASH_QLA_RTOL)
    assert_close(" dv", ref_dv, tri_dv, _FLASH_QLA_RTOL)
    assert_close(" dg", ref_dg, tri_dg, 0.035)
    assert_close(" db", ref_dbeta, tri_dbeta, 0.008)
    assert_close("dh0", ref_dh0, tri_dh0, _FLASH_QLA_RTOL)


@_SKIP_FLASH_QLA
@pytest.mark.parametrize(
    ("H", "D", "cu_seqlens"),
    [
        pytest.param(H, D, cu, id=f"H{H}-D{D}-cu{cu}")
        for (H, D, cu) in [
            (4, 128, [0, 256, 500, 1000]),
            (8, 128, [0, 100, 300, 1200, 2000]),
            (16, 128, [0, 101, 303, 1205, 3007, 4096]),
        ]
    ],
)
def test_flash_qla_chunk_varlen(H, D, cu_seqlens, monkeypatch):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    v = torch.randn(1, T, H, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(1, T, H, dtype=torch.float32, device=device))
    beta = torch.randn(1, T, H, dtype=torch.float32, device=device).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5
    q, k, v, g, beta, h0 = (x.requires_grad_(True) for x in (q, k, v, g, beta, h0))
    do = torch.randn(1, T, H, D, dtype=dtype, device=device)
    dht = torch.randn(N, H, D, D, dtype=torch.float32, device=device)

    tri_o, tri_ht = _flash_qla_run(
        monkeypatch,
        q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
    )
    ((tri_o * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dbeta, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    ref_parts = []
    ref_ht_parts = []
    for i in range(N):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        ref_i, ref_ht_i = naive_recurrent_gated_delta_rule(
            q=F.normalize(q[:, s:e].clone(), p=2, dim=-1),
            k=F.normalize(k[:, s:e].clone(), p=2, dim=-1),
            v=v[:, s:e].clone(),
            g=g[:, s:e].clone(),
            beta=beta[:, s:e].clone(),
            scale=scale,
            initial_state=h0[i].clone(),
            output_final_state=True,
        )
        ref_parts.append(ref_i)
        ref_ht_parts.append(ref_ht_i)
    ref_o = torch.cat(ref_parts, 1)
    ref_ht = torch.cat(ref_ht_parts, 0)

    ((ref_o * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad

    assert_close("  o", ref_o, tri_o, _FLASH_QLA_RTOL)
    assert_close(" ht", ref_ht, tri_ht.to(ref_ht.dtype), _FLASH_QLA_RTOL)
    assert_close(" dq", ref_dq, tri_dq, _FLASH_QLA_RTOL)
    assert_close(" dk", ref_dk, tri_dk, _FLASH_QLA_RTOL)
    assert_close(" dv", ref_dv, tri_dv, _FLASH_QLA_RTOL)
    assert_close(" dg", ref_dg, tri_dg, 0.035)
    assert_close(" db", ref_dbeta, tri_dbeta, 0.008)
    assert_close("dh0", ref_dh0, tri_dh0, _FLASH_QLA_RTOL)


@_SKIP_FLASH_QLA
@pytest.mark.parametrize(
    ("B", "T", "H", "D"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}".format(*test))
        for test in [
            (1, 1024, 4, 128),
            (2, 2048, 8, 128),
        ]
    ],
)
def test_flash_qla_chunk_state_v_first(B, T, H, D, monkeypatch):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, H, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float32, device=device))
    beta = torch.randn(B, T, H, dtype=torch.float32, device=device).sigmoid()
    h0_kv = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()
    scale = D ** -0.5
    q, k, v, g, beta, h0_kv, h0_vk = (x.requires_grad_(True) for x in (q, k, v, g, beta, h0_kv, h0_vk))

    tri_vk, tri_ht_vk = _flash_qla_run(
        monkeypatch,
        q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=True,
    )
    do = torch.randn_like(v)
    dht_vk = torch.randn(B, H, D, D, dtype=torch.float32, device=device)
    dht_kv = dht_vk.transpose(-1, -2).contiguous()
    ((tri_vk * do).sum() + (tri_ht_vk * dht_vk).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dg, tri_dbeta, tri_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0_vk.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0_vk.grad = None

    ref_kv, ref_ht_kv = _flash_qla_run(
        monkeypatch,
        q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=False,
    )
    ((ref_kv * do).sum() + (ref_ht_kv * dht_kv).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dg, ref_dbeta, ref_dh0 = q.grad, k.grad, v.grad, g.grad, beta.grad, h0_kv.grad

    assert_close("  o", ref_kv, tri_vk, 0.0)
    assert_close(" ht", ref_ht_kv, tri_ht_vk.transpose(-1, -2), 0.0)
    assert_close(" dq", ref_dq, tri_dq, 0.0)
    assert_close(" dk", ref_dk, tri_dk, 0.0)
    assert_close(" dv", ref_dv, tri_dv, 0.0)
    assert_close(" dg", ref_dg, tri_dg, 0.0)
    assert_close(" db", ref_dbeta, tri_dbeta, 0.0)
    assert_close("dh0", ref_dh0, tri_dh0.transpose(-1, -2), 0.0)


# ---------------------------------------------------------------------------
# FlashQLA verifier rejection tests
# ---------------------------------------------------------------------------

def test_flash_qla_verifier_rejects(monkeypatch):
    from fla.ops.gated_delta_rule.backends import flash_qla
    be = flash_qla.FlashQLABackend()

    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM100", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", False)
    passed, reason = be.chunk_gated_delta_rule_verifier(
        q=torch.empty(1, 64, 4, 128, dtype=torch.bfloat16),
        k=torch.empty(1, 64, 4, 128, dtype=torch.bfloat16),
        v=torch.empty(1, 64, 4, 128, dtype=torch.bfloat16),
        g=torch.empty(1, 64, 4),
        beta=torch.empty(1, 64, 4),
    )
    assert not passed and "SM90, SM100/SM103 or SM120" in reason

    # exercise the remaining branches independently of the actual hardware
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", True)

    dtype = torch.bfloat16
    q128 = torch.empty(1, 64, 4, 128, dtype=dtype)
    k128 = torch.empty(1, 64, 4, 128, dtype=dtype)
    v128 = torch.empty(1, 64, 4, 128, dtype=dtype)
    g = torch.empty(1, 64, 4)
    beta = torch.empty(1, 64, 4)

    q64 = torch.empty(1, 64, 4, 64, dtype=dtype)
    v64 = torch.empty(1, 64, 4, 64, dtype=dtype)

    ok_kwargs = dict(q=q128, k=k128, v=v128, g=g, beta=beta)

    passed, reason = be.chunk_gated_delta_rule_verifier(q=q64, k=q64, v=v128, g=g, beta=beta)
    assert not passed and "K=128" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(q=q128, k=k128, v=v64, g=g, beta=beta)
    assert not passed and "V=128" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, use_gate_in_kernel=True)
    assert not passed and "use_gate_in_kernel" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, use_beta_sigmoid_in_kernel=True)
    assert not passed and "use_beta_sigmoid_in_kernel" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, allow_neg_eigval=True)
    assert not passed and "allow_neg_eigval" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, transpose_state_layout=True)
    assert not passed and "transpose_state_layout" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, cp_context=object())
    assert not passed and "context parallel" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, return_intermediate_states=True)
    assert not passed and "return_intermediate_states" in reason

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs, disable_recompute=True)
    assert not passed and "disable_recompute" in reason

    expected_params = list(inspect.signature(chunk_gated_delta_rule).parameters)
    assert list(inspect.signature(be.chunk_gated_delta_rule_verifier).parameters) == expected_params
    assert list(inspect.signature(be.chunk_gated_delta_rule).parameters) == expected_params

    passed, reason = be.chunk_gated_delta_rule_verifier(**ok_kwargs)
    assert passed and reason is None


def _sm120_verifier_kwargs(requires_grad: bool):
    dtype = torch.bfloat16
    q, k, v = (torch.empty(1, 64, 4, 128, dtype=dtype).requires_grad_(requires_grad) for _ in range(3))
    g = torch.empty(1, 64, 4).requires_grad_(requires_grad)
    beta = torch.empty(1, 64, 4).requires_grad_(requires_grad)
    return dict(q=q, k=k, v=v, g=g, beta=beta)


def test_flash_qla_verifier_sm120_accepts_forward(monkeypatch):
    """SM120 has a forward kernel: grad-free calls must dispatch to FlashQLA."""
    from fla.ops.gated_delta_rule.backends import flash_qla
    be = flash_qla.FlashQLABackend()

    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM100", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", True)

    passed, reason = be.chunk_gated_delta_rule_verifier(**_sm120_verifier_kwargs(requires_grad=False))
    assert passed and reason is None

    # frozen model under no_grad: inputs may still carry requires_grad
    grad_kwargs = _sm120_verifier_kwargs(requires_grad=True)
    with torch.no_grad():
        passed, reason = be.chunk_gated_delta_rule_verifier(**grad_kwargs)
    assert passed and reason is None

    # an initial state that requires grad is enough to force the Triton path
    passed, reason = be.chunk_gated_delta_rule_verifier(
        **_sm120_verifier_kwargs(requires_grad=False),
        initial_state=torch.empty(1, 4, 128, 128).requires_grad_(True),
    )
    assert not passed and "forward pass only" in reason


def test_flash_qla_verifier_sm120_rejects_backward(monkeypatch):
    """SM120 has no backward kernel: trainable calls must fall back to Triton."""
    from fla.ops.gated_delta_rule.backends import flash_qla
    be = flash_qla.FlashQLABackend()

    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM100", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", True)

    passed, reason = be.chunk_gated_delta_rule_verifier(**_sm120_verifier_kwargs(requires_grad=True))
    assert not passed and "forward pass only" in reason

    # SM90/SM100 keep dispatching trainable calls
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", True)
    passed, reason = be.chunk_gated_delta_rule_verifier(**_sm120_verifier_kwargs(requires_grad=True))
    assert passed and reason is None


def test_flash_qla_verifier_sm120_rejects_float16(monkeypatch):
    """FlashQLA's blackwell_sm120 forward kernel fails to compile for float16."""
    from fla.ops.gated_delta_rule.backends import flash_qla
    be = flash_qla.FlashQLABackend()

    fp16 = {
        k: (v.half() if v.dtype == torch.bfloat16 else v)
        for k, v in _sm120_verifier_kwargs(requires_grad=False).items()
    }

    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM100", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", True)
    passed, reason = be.chunk_gated_delta_rule_verifier(**fp16)
    assert not passed and "float16" in reason

    # float16 still dispatches on SM90/SM100
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_SM120", False)
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", True)
    passed, reason = be.chunk_gated_delta_rule_verifier(**fp16)
    assert passed and reason is None


@pytest.mark.skipif(not IS_NVIDIA_SM120, reason="only meaningful where the SM120 flag is set")
def test_flash_qla_sm120_flag_is_exact_capability():
    """FlashQLA matches the '12.0' target string exactly and raises ValueError at import on 12.1
    (GB10), so widening this flag to major == 12 would turn a Triton fallback into a hard error."""
    assert torch.cuda.get_device_capability() == (12, 0)


@_SKIP_FLASH_QLA_FWD
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-D{}-{}".format(*test))
        for test in [
            (1, 1024, 4, 4, 128, torch.bfloat16),
            (2, 2048, 8, 8, 128, torch.bfloat16),
            (1, 1024, 4, 4, 128, torch.float16),
            # GVA: HV > H
            (1, 1024, 2, 8, 128, torch.bfloat16),
        ]
    ],
)
def test_flash_qla_chunk_forward_only(B, T, H, HV, D, dtype, monkeypatch):
    """Inference-shaped forward parity — the only path FlashQLA supports on SM120."""
    if IS_NVIDIA_SM120 and dtype == torch.float16:
        pytest.skip(reason="FlashQLA's SM120 forward kernel does not compile for float16")
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype, device=device)
    k = torch.randn(B, T, H, D, dtype=dtype, device=device)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device))
    beta = torch.randn(B, T, HV, dtype=torch.float32, device=device).sigmoid()
    h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=device)
    scale = D ** -0.5

    with torch.no_grad():
        ref_o, ref_ht = _flash_qla_gold(q, k, v, g, beta, scale, h0)
        tri_o, tri_ht = _flash_qla_run(
            monkeypatch,
            q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
            scale=scale,
            initial_state=h0.clone(),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    assert tri_o.shape == (B, T, HV, D)
    assert tri_ht.shape == h0.shape
    assert torch.isfinite(tri_o).all() and torch.isfinite(tri_ht).all()
    assert_close("  o", ref_o, tri_o, _FLASH_QLA_RTOL)
    assert_close(" ht", ref_ht, tri_ht.to(ref_ht.dtype), _FLASH_QLA_RTOL)


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason='Backend dispatch was disabled before import')
def test_chunk_bwd_tilelang_backend():
    from fla.utils import IS_NVIDIA_HOPPER, TRITON_ABOVE_3_4_0

    if not backends.TileLangBackend.is_available():
        pytest.skip('TileLang is unavailable')
    from fla.ops.common.backends.tilelang import chunk_bwd_dqkwg_tilelang

    candidate = backends._function_registries[inspect.unwrap(chunk_bwd_dqkwg)]._backends['tilelang']
    assert candidate.implementation is chunk_bwd_dqkwg_tilelang
    assert candidate.default_enable is (IS_NVIDIA_HOPPER and TRITON_ABOVE_3_4_0)
    expected = [(p.name, p.kind, p.default) for p in inspect.signature(chunk_bwd_dqkwg).parameters.values()]
    actual = [(p.name, p.kind, p.default) for p in inspect.signature(chunk_bwd_dqkwg_tilelang).parameters.values()]
    assert actual == expected


def test_chunk_varlen_large_grid():
    """Packed batches with N*HV > 65535 must launch and stay per-document exact in fwd_h and bwd_dhu."""
    torch.manual_seed(42)
    BT, H, HV, D, dtype = 64, 32, 32, 32, torch.bfloat16
    n_docs, doc_len = 2050, 16
    T, split = n_docs * doc_len, n_docs // 2
    scale = D ** -0.5

    def uniform_cu_seqlens(n: int) -> torch.Tensor:
        return torch.arange(n + 1, dtype=torch.long, device=device) * doc_len

    cu_seqlens = uniform_cu_seqlens(n_docs)
    q = torch.randn(1, T, H, D, dtype=dtype, device=device)
    k = torch.randn(1, T, H, D, dtype=dtype, device=device)
    w = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    u = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    do = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    dv = torch.randn(1, T, HV, D, dtype=dtype, device=device)
    g = torch.randn(1, T, HV, dtype=torch.float32, device=device) * 0.1
    h0 = torch.randn(n_docs, HV, D, D, dtype=torch.float32, device=device)
    dht = torch.randn(n_docs, HV, D, D, dtype=torch.float32, device=device)
    halves = [(0, split), (split, n_docs)]

    h_tri, vn_tri, fs_tri = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=h0,
        output_final_state=True,
        chunk_size=BT,
        cu_seqlens=cu_seqlens,
    )
    fwd_parts = [
        chunk_gated_delta_rule_fwd_h(
            k=k[:, lo * doc_len:hi * doc_len],
            w=w[:, lo * doc_len:hi * doc_len],
            u=u[:, lo * doc_len:hi * doc_len],
            g=g[:, lo * doc_len:hi * doc_len],
            initial_state=h0[lo:hi],
            output_final_state=True,
            chunk_size=BT,
            cu_seqlens=uniform_cu_seqlens(hi - lo),
        )
        for lo, hi in halves
    ]
    assert_close('h', torch.cat([p[0] for p in fwd_parts], dim=1), h_tri, 0.005)
    assert_close('v_new', torch.cat([p[1] for p in fwd_parts], dim=1), vn_tri, 0.005)
    assert_close('final_state', torch.cat([p[2] for p in fwd_parts], dim=0), fs_tri, 0.005)

    dh_tri, dh0_tri, dv2_tri = chunk_gated_delta_rule_bwd_dhu(
        q=q,
        k=k,
        w=w,
        do=do,
        dv=dv,
        g=g,
        h0=h0,
        dht=dht,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
    )
    bwd_parts = [
        chunk_gated_delta_rule_bwd_dhu(
            q=q[:, lo * doc_len:hi * doc_len],
            k=k[:, lo * doc_len:hi * doc_len],
            w=w[:, lo * doc_len:hi * doc_len],
            do=do[:, lo * doc_len:hi * doc_len],
            dv=dv[:, lo * doc_len:hi * doc_len],
            g=g[:, lo * doc_len:hi * doc_len],
            h0=h0[lo:hi],
            dht=dht[lo:hi],
            scale=scale,
            cu_seqlens=uniform_cu_seqlens(hi - lo),
            chunk_size=BT,
        )
        for lo, hi in halves
    ]
    assert_close('dh', torch.cat([p[0] for p in bwd_parts], dim=1), dh_tri, 0.006)
    assert_close('dh0', torch.cat([p[1] for p in bwd_parts], dim=0), dh0_tri, 0.006)
    assert_close('dv2', torch.cat([p[2] for p in bwd_parts], dim=1), dv2_tri, 0.006)


@pytest.mark.skipif(not IS_NVIDIA_BLACKWELL, reason='Blackwell determinism regression')
@pytest.mark.parametrize('kernel', ['fwd_o', 'bwd_dv_local'])
def test_chunk_o_deterministic(kernel: str, monkeypatch):
    from fla.ops.common import chunk_o
    from fla.ops.utils import cache, chunk_local_cumsum, prepare_chunk_indices

    monkeypatch.setattr(cache, 'FLA_CACHE_MODE', cache.FlaCacheMode.DISABLED)
    torch.manual_seed(42)
    T, H, D = 8192, 8, 128
    q, k, v = (torch.randn(1, T, H, D, device=device, dtype=torch.bfloat16) for _ in range(3))
    cu_seqlens = torch.tensor([0, 5000, T], dtype=torch.int32, device=device)
    g = chunk_local_cumsum(-torch.rand(1, T, H, device=device), chunk_size=64, cu_seqlens=cu_seqlens)
    if kernel == 'fwd_o':
        h = torch.randn(1, len(prepare_chunk_indices(cu_seqlens, 64)), H, D, D, device=device, dtype=torch.bfloat16) * 0.01
        tuner = _unwrap_autotuner(chunk_o.chunk_fwd_kernel_o)

        def run():
            return chunk_fwd_o(q=q, k=k, v=v, h=h, g=g, scale=D ** -0.5, cu_seqlens=cu_seqlens)
    else:
        tuner = _unwrap_autotuner(chunk_o.chunk_bwd_kernel_dv_local)

        def run():
            return chunk_bwd_dv_local(q=q, k=k, do=v, g=g, scale=D ** -0.5, cu_seqlens=cu_seqlens)
    try:
        for config in list(tuner.configs):
            monkeypatch.setattr(tuner, 'configs', [config])
            tuner.cache.clear()
            first = run()
            assert all(torch.equal(first, run()) for _ in range(19)), config
    finally:
        tuner.cache.clear()


@pytest.mark.parametrize(
    ('dtype', 'shift'),
    [
        pytest.param(torch.bfloat16, 0.05, id='bf16-accumulation'),
        pytest.param(torch.float16, 4.5, id='fp16-overflow'),
    ],
)
def test_chunk_bwd_dqkwg_dg(dtype: torch.dtype, shift: float):
    """b_dg_last reduction in chunk_bwd_dqkwg must accumulate in fp32 to avoid bf16 loss and fp16 overflow."""
    torch.manual_seed(42)
    B, T, H, HV, D, BT = 1, 128, 2, 2, 128, 64
    NT = T // BT
    scale = D ** -0.5
    q = torch.randn(B, T, H, D, dtype=dtype, device=device) * 0.2
    k = torch.randn(B, T, H, D, dtype=dtype, device=device) * 0.2
    v_new = torch.randn(B, T, HV, D, dtype=dtype, device=device) * 0.2
    do = torch.randn(B, T, HV, D, dtype=dtype, device=device) * 0.2
    h = (torch.randn(B, NT, HV, D, D, dtype=torch.float32, device=device) + shift).to(dtype)
    dh = (torch.randn(B, NT, HV, D, D, dtype=torch.float32, device=device) + shift).to(dtype)
    w = torch.randn(B, T, HV, D, dtype=dtype, device=device) * 0.2
    dv = torch.randn(B, T, HV, D, dtype=dtype, device=device) * 0.2
    g = -torch.rand(B, T, HV, dtype=torch.float32, device=device) * 0.1

    dq_ref, dk_ref, dw_ref, dg_ref = chunk_bwd_dqkwg(
        q=q.float(),
        k=k.float(),
        v=v_new.float(),
        do=do.float(),
        h=h.float(),
        dh=dh.float(),
        w=w.float(),
        dv=dv.float(),
        g=g,
        scale=scale,
        chunk_size=BT,
    )
    dq_tri, dk_tri, dw_tri, dg_tri = chunk_bwd_dqkwg(
        q=q,
        k=k,
        v=v_new,
        do=do,
        h=h,
        dh=dh,
        w=w,
        dv=dv,
        g=g,
        scale=scale,
        chunk_size=BT,
    )

    assert torch.isfinite(dg_tri).all(), 'dg contains non-finite values'
    assert_close('dq', dq_ref.to(dtype), dq_tri, 0.006)
    assert_close('dk', dk_ref.to(dtype), dk_tri, 0.006)
    assert_close('dw', dw_ref.to(dtype), dw_tri, 0.006)
    assert_close('dg', dg_ref, dg_tri, 0.006)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'use_g', 'state_v_first', 'cu_seqlens', 'dtype'),
    [
        pytest.param(2, 130, 2, 2, 64, True, False, None, torch.bfloat16, id='dense-g-D64-bf16'),
        pytest.param(2, 130, 2, 2, 64, False, False, None, torch.bfloat16, id='dense-nog-D64-bf16'),
        pytest.param(1, 150, 2, 4, 128, True, True, None, torch.float16, id='gva-vfirst-D128-fp16'),
        pytest.param(1, 140, 2, 2, 256, True, False, None, torch.bfloat16, id='largeV-D256-bf16'),
        pytest.param(1, 200, 2, 4, 100, True, False, [0, 17, 90, 200], torch.bfloat16, id='varlen-gva-D100-bf16'),
    ],
)
def test_chunk_bwd_wy_dqkwg_matches_unfused(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    use_g: bool,
    state_v_first: bool,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    from fla.ops.gated_delta_rule.chunk_bwd import chunk_gated_delta_rule_bwd_wy_dqkwg
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2

    torch.manual_seed(42)
    BT = 64
    scale = D ** -0.5
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=device) if cu_seqlens is not None else None
    q = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g = (
        chunk_local_cumsum(F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device)), BT, scale=RCP_LN2, cu_seqlens=cu)
        if use_g
        else None
    )
    w, u, A = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta, cu_seqlens=cu, chunk_size=BT)
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, initial_state=None, output_final_state=False, state_v_first=state_v_first, cu_seqlens=cu, chunk_size=BT,
    )
    do = torch.randn_like(v)
    dv = chunk_bwd_dv_local(q=q, k=k, do=do, g=g, scale=scale, cu_seqlens=cu, chunk_size=BT)
    dh, _, dv = chunk_gated_delta_rule_bwd_dhu(
        q=q, k=k, w=w, do=do, dv=dv, g=g, h0=None, dht=None, scale=scale, state_v_first=state_v_first, cu_seqlens=cu, chunk_size=BT,
    )

    dq_ref, dk_ref, dw_ref, dg_ref = chunk_bwd_dqkwg(
        q=q, k=k, v=v_new, do=do, h=h, dh=dh, w=w, g=g, dv=dv, scale=scale, state_v_first=state_v_first, cu_seqlens=cu, chunk_size=BT,
    )
    dk2_ref, dv_ref, db_ref, dg2_ref = prepare_wy_repr_bwd(
        k=k, v=v, beta=beta, g=g, A=A, dw=dw_ref, du=dv, cu_seqlens=cu,
    )
    dk_ref = dk_ref + dk2_ref
    if dg_ref is not None:
        dg_ref = dg_ref + dg2_ref

    dq_tri, dk_tri, dv_tri, db_tri, dg_tri = chunk_gated_delta_rule_bwd_wy_dqkwg(
        q=q, k=k, v=v, v_new=v_new, g=g, beta=beta, A=A, h=h, do=do, dh=dh, dv=dv.clone(),
        scale=scale, state_v_first=state_v_first, cu_seqlens=cu, chunk_size=BT,
    )

    assert_close('dq', dq_ref, dq_tri, 0.005)
    assert_close('dk', dk_ref, dk_tri, 0.005)
    assert_close('dv', dv_ref, dv_tri, 0.005)
    assert_close('db', db_ref, db_tri, 0.005)
    if use_g:
        assert_close('dg', dg_ref, dg_tri, 0.005)
    else:
        assert dg_tri is None


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'chunk_size', 'use_g', 'cu_seqlens', 'dtype'),
    [
        pytest.param(2, 130, 2, 2, 64, 64, True, None, torch.bfloat16, id='bt64-g-tail-bf16'),
        pytest.param(2, 110, 2, 4, 128, 64, False, None, torch.float16, id='bt64-nog-gva-fp16'),
        pytest.param(2, 75, 2, 2, 128, 32, True, None, torch.bfloat16, id='bt32-g-tail-bf16'),
        pytest.param(1, 200, 2, 4, 100, 64, True, [0, 17, 45, 90, 200], torch.bfloat16, id='bt64-varlen-gva-bf16'),
    ],
)
def test_chunk_fwd_intra_matches_unfused(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    chunk_size: int,
    use_g: bool,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from fla.ops.utils import chunk_local_cumsum, solve_tril
    from fla.ops.utils.constant import RCP_LN2

    torch.manual_seed(42)
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=device) if cu_seqlens is not None else None
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, HV, D, dtype=dtype, device=device)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid()
    g = (
        chunk_local_cumsum(F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device)), chunk_size, scale=RCP_LN2, cu_seqlens=cu)
        if use_g
        else None
    )

    A_ref = chunk_scaled_dot_kkt_fwd(k=k, g=g, beta=beta, cu_seqlens=cu, chunk_size=chunk_size, output_dtype=torch.float32)
    A_ref = solve_tril(A=A_ref, cu_seqlens=cu, output_dtype=dtype)
    w_ref, u_ref = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A_ref, g=g, cu_seqlens=cu)

    w_tri, u_tri, A_tri = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta, cu_seqlens=cu, chunk_size=chunk_size)

    assert_close('A', A_ref, A_tri, 0.005)
    assert_close('w', w_ref, w_tri, 0.005)
    assert_close('u', u_ref, u_tri, 0.005)
