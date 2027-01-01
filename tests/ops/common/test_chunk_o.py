# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from einops import repeat

from fla.ops.common.chunk_o import chunk_bwd_dv
from fla.ops.gated_delta_product import chunk_gated_delta_product, naive_recurrent_gated_delta_product
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, naive_recurrent_gated_delta_rule
from fla.utils import IS_NPU, assert_close, device


@pytest.mark.parametrize(
    ('is_950', 'BT', 'K', 'V', 'use_dw', 'allow_wide_key_tiles', 'expected'),
    [
        # 192 KiB cores (A2/A3): avoid single-trip K/V loop collapse at BT >= 64
        pytest.param(False, 64, 64, 32, True, False, (32, 32), id='192k-K64-V32-dw'),
        pytest.param(False, 64, 64, 32, False, False, (32, 32), id='192k-K64-V32-nodw'),
        pytest.param(False, 64, 64, 64, True, False, (32, 64), id='192k-K64-V64-dw'),
        pytest.param(False, 64, 64, 128, True, False, (32, 64), id='192k-K64-V128-dw'),
        pytest.param(False, 64, 32, 32, True, False, (16, 32), id='192k-K32-V32-dw'),
        pytest.param(False, 64, 32, 64, True, False, (16, 64), id='192k-K32-V64-dw'),
        pytest.param(False, 64, 48, 32, True, False, (32, 32), id='192k-K48-V32-dw'),
        pytest.param(False, 64, 24, 32, True, False, (16, 32), id='192k-K24-V32-dw'),
        pytest.param(False, 64, 16, 16, True, False, (16, 16), id='192k-K16-V16-dw'),
        pytest.param(False, 64, 128, 32, True, False, (32, 32), id='192k-K128-V32-dw'),
        pytest.param(False, 64, 128, 64, True, False, (32, 64), id='192k-K128-V64-dw'),
        pytest.param(False, 64, 128, 128, True, False, (64, 64), id='192k-K128-V128-preserved'),
        pytest.param(False, 64, 256, 128, True, False, (64, 64), id='192k-K256-V128-preserved'),
        # smaller BT stays unchanged on 192 KiB cores
        pytest.param(False, 32, 64, 32, True, False, (64, 32), id='192k-BT32-K64-V32'),
        pytest.param(False, 32, 64, 64, True, False, (64, 64), id='192k-BT32-K64-V64'),
        # Ascend 950 keeps wider key tiles
        pytest.param(True, 64, 64, 32, True, False, (64, 32), id='950-K64-V32'),
        pytest.param(True, 64, 64, 64, True, False, (64, 64), id='950-K64-V64'),
        pytest.param(True, 64, 128, 128, True, True, (128, 64), id='950-K128-V128-wide'),
    ],
)
def test_ascend_dqkwg_full_tile_policy(
    monkeypatch,
    is_950: bool,
    BT: int,
    K: int,
    V: int,
    use_dw: bool,
    allow_wide_key_tiles: bool,
    expected: tuple[int, int],
):
    from fla.ops.common.backends.triton_ascend import chunk_o as ascend_chunk_o

    monkeypatch.setattr(ascend_chunk_o, 'is_ascend_950', is_950)
    if is_950 and allow_wide_key_tiles:
        monkeypatch.setattr(
            ascend_chunk_o,
            'get_ub_manager',
            lambda: SimpleNamespace(ub_capacity_bytes=393216),
        )
    actual = ascend_chunk_o._get_dqkwg_full_tiles(
        BT=BT,
        K=K,
        V=V,
        use_dw=use_dw,
        allow_wide_key_tiles=allow_wide_key_tiles,
    )
    assert actual == expected


@pytest.mark.skipif(not IS_NPU, reason="Ascend CV workspace regression")
@pytest.mark.parametrize(
    ('B', 'T', 'HV'),
    [
        pytest.param(1, 33, 2, id="equal-heads"),
        pytest.param(2, 65, 4, id="grouped-heads"),
    ],
)
def test_chunk_bwd_dv_gateless(B: int, T: int, HV: int):
    torch.manual_seed(42)
    H, K, V, BT = 2, 33, 35, 16
    q = torch.randn(B, T, H, K) * 0.2
    k = torch.randn_like(q) * 0.2
    do = torch.randn(B, T, HV, V) * 0.2
    dh = torch.randn(B, (T + BT - 1) // BT, HV, K, V) * 0.2
    ref = torch.empty_like(do)
    for i, start in enumerate(range(0, T, BT)):
        rows = slice(start, start + BT)
        qi = q[:, rows].repeat_interleave(HV // H, dim=2).transpose(1, 2)
        ki = k[:, rows].repeat_interleave(HV // H, dim=2).transpose(1, 2)
        a = (ki @ qi.transpose(-1, -2)).triu() * K ** -0.5
        ref[:, rows] = (a @ do[:, rows].transpose(1, 2) + ki @ dh[:, i]).transpose(1, 2)

    dv = chunk_bwd_dv(q=q.to(device), k=k.to(device), do=do.to(device), dh=dh.to(device), chunk_size=BT)
    assert torch.isfinite(dv).all()
    assert_close('dv', ref.to(device), dv, 0.005)


@pytest.mark.skipif(not IS_NPU, reason="Ascend chunk_dqkwg_bwd_kernel_full UB regression")
@pytest.mark.parametrize(
    ('K', 'V', 'T', 'cu_seqlens', 'extreme_gate'),
    [
        pytest.param(64, 32, 128, None, False, id='K64-V32-dense'),
        pytest.param(64, 32, 130, None, False, id='K64-V32-unaligned'),
        pytest.param(64, 32, 130, [0, 1, 2, 65, 130], False, id='K64-V32-varlen'),
        pytest.param(64, 32, 130, [0, 1, 2, 65, 130], True, id='K64-V32-varlen-extreme-g'),
        pytest.param(32, 32, 128, None, False, id='K32-V32-dense'),
        pytest.param(64, 64, 128, None, False, id='K64-V64-dense'),
        pytest.param(64, 128, 128, None, False, id='K64-V128-dense'),
        pytest.param(128, 64, 128, None, False, id='K128-V64-dense'),
        pytest.param(128, 32, 128, None, False, id='K128-V32-dense'),
    ],
)
def test_chunk_gdn_bwd_dqkwg_ub_regression_npu(
    K: int,
    V: int,
    T: int,
    cu_seqlens: list[int] | None,
    extreme_gate: bool,
):
    torch.manual_seed(42)
    B, H, HV, dtype = 1, 2, 4, torch.bfloat16
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None
    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32), p=2, dim=-1).to(dtype).to(device).requires_grad_(True)
    k = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32), p=2, dim=-1).to(dtype).to(device).requires_grad_(True)
    v = torch.randn(B, T, HV, V, dtype=dtype, device=device).requires_grad_(True)
    if extreme_gate:
        g = torch.full((B, T, HV), -25.0, dtype=torch.float32, device=device).requires_grad_(True)
    else:
        g = F.logsigmoid(torch.randn(B, T, HV, dtype=torch.float32, device=device)).requires_grad_(True)
    beta = torch.rand(B, T, HV, dtype=dtype, device=device).sigmoid().requires_grad_(True)
    do = torch.randn_like(v)

    inputs = (q, k, v, g, beta)
    tri, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens_t)
    tri_grads = torch.autograd.grad(tri, inputs, do)

    q_exp = repeat(q, 'b t h d -> b t (h r) d', r=HV // H)
    k_exp = repeat(k, 'b t h d -> b t (h r) d', r=HV // H)
    if cu_seqlens is None:
        ref, _ = naive_recurrent_gated_delta_rule(q=q_exp, k=k_exp, v=v, g=g, beta=beta)
    else:
        ref = torch.cat(
            [
                naive_recurrent_gated_delta_rule(
                    q=q_exp[:, lo:hi],
                    k=k_exp[:, lo:hi],
                    v=v[:, lo:hi],
                    g=g[:, lo:hi],
                    beta=beta[:, lo:hi],
                )[0]
                for lo, hi in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=False)
            ],
            dim=1,
        )
    ref_grads = torch.autograd.grad(ref, inputs, do)

    assert torch.isfinite(tri).all()
    assert_close('o', ref, tri, 0.005)
    for name, expected, actual, tol in zip(
        ('dq', 'dk', 'dv', 'dg', 'db'),
        ref_grads,
        tri_grads,
        (0.008, 0.008, 0.008, 0.02, 0.02),
        strict=False,
    ):
        assert torch.isfinite(actual).all(), name
        assert_close(name, expected, actual, tol)


@pytest.mark.skipif(not IS_NPU, reason="Ascend chunk_dqkwg_bwd_kernel_full UB regression")
@pytest.mark.parametrize(
    ('T', 'cu_seqlens'),
    [
        pytest.param(128, None, id='K64-V32-dense'),
        pytest.param(130, [0, 1, 2, 65, 130], id='K64-V32-varlen'),
    ],
)
def test_chunk_gdp_bwd_k64_v32_ub_regression_npu(T: int, cu_seqlens: list[int] | None):
    torch.manual_seed(42)
    B, H, K, V, num_householder, dtype = 1, 2, 64, 32, 2, torch.bfloat16
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.long, device=device) if cu_seqlens is not None else None
    q = F.normalize(torch.randn(B, T, H, K, dtype=torch.float32), p=2, dim=-1).to(dtype).to(device).requires_grad_(True)
    k = F.normalize(
        torch.randn(B, T * num_householder, H, K, dtype=torch.float32),
        p=2,
        dim=-1,
    ).to(dtype).to(device).requires_grad_(True)
    v = torch.randn(B, T * num_householder, H, V, dtype=dtype, device=device).requires_grad_(True)
    g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.float32, device=device)).to(dtype).requires_grad_(True)
    beta = torch.rand(B, T * num_householder, H, dtype=dtype, device=device).sigmoid().requires_grad_(True)
    do = torch.randn(B, T, H, V, dtype=dtype, device=device)

    inputs = (q, k, v, g, beta)
    tri, _ = chunk_gated_delta_product(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        num_householder=num_householder,
        cu_seqlens=cu_seqlens_t,
    )
    tri_grads = torch.autograd.grad(tri, inputs, do)

    ref, _ = naive_recurrent_gated_delta_product(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=K ** -0.5,
        cu_seqlens=cu_seqlens_t,
        num_householder=num_householder,
    )
    ref_grads = torch.autograd.grad(ref, inputs, do)

    assert torch.isfinite(tri).all()
    assert_close('o', ref, tri, 0.005)
    for name, expected, actual, tol in zip(
        ('dq', 'dk', 'dv', 'dg', 'db'),
        ref_grads,
        tri_grads,
        (0.008, 0.008, 0.008, 0.02, 0.02),
        strict=False,
    ):
        assert torch.isfinite(actual).all(), name
        assert_close(name, expected, actual, tol)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'cu_seqlens', 'dtype'),
    [
        pytest.param(1, 66, 1, 128, 64, None, torch.bfloat16, id='B1-T66-H1-K128-V64-dense-bf16'),
        pytest.param(2, 66, 2, 96, 64, None, torch.bfloat16, id='B2-T66-H2-K96-V64-dense-bf16'),
        pytest.param(1, 130, 1, 128, 64, [0, 65, 130], torch.bfloat16, id='B1-T130-H1-K128-V64-varlen-bf16'),
        pytest.param(1, 66, 1, 128, 64, None, torch.float32, id='B1-T66-H1-K128-V64-dense-fp32'),
    ],
)
def test_chunk_fwd_o_state_overwrite_cancellation(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.zeros(B, T, H, K, device=device, dtype=dtype)
    k = torch.zeros(B, T, H, K, device=device, dtype=dtype)
    v = torch.zeros(B, T, H, V, device=device, dtype=dtype)
    q[:, :, :, 0] = 1.0
    k[:, 0, :, 0] = 1.0
    v[:, 0, :, 0] = 128.0
    g = torch.zeros(B, T, H, device=device, dtype=torch.float32)
    beta = torch.ones(B, T, H, device=device, dtype=dtype)
    cu = torch.tensor(cu_seqlens, device=device, dtype=torch.long) if cu_seqlens is not None else None
    overwrite_positions = [eos - 1 for eos in cu_seqlens[1:]] if cu_seqlens is not None else [T - 2]
    for pos in overwrite_positions:
        k[:, pos, :, 0] = 1.0
    scale = K ** -0.5

    q_ref = q.clone().requires_grad_(True)
    k_ref = k.clone().requires_grad_(True)
    v_ref = v.clone().requires_grad_(True)
    if cu_seqlens is None:
        ref, _ = naive_recurrent_gated_delta_rule(q=q_ref, k=k_ref, v=v_ref, g=g, beta=beta, scale=scale)
    else:
        ref = torch.cat(
            [
                naive_recurrent_gated_delta_rule(
                    q=q_ref[:, lo:hi],
                    k=k_ref[:, lo:hi],
                    v=v_ref[:, lo:hi],
                    g=g[:, lo:hi],
                    beta=beta[:, lo:hi],
                    scale=scale,
                )[0]
                for lo, hi in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=False)
            ],
            dim=1,
        )
    do = torch.randn_like(ref)
    ref.backward(do)

    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    tri, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, scale=scale, cu_seqlens=cu)
    tri.backward(do)

    assert_close('o', ref, tri, 0.005)
    assert_close('dq', q_ref.grad, q.grad, 0.008)
    assert_close('dk', k_ref.grad, k.grad, 0.008)
    assert_close('dv', v_ref.grad, v.grad, 0.008)
    for pos in overwrite_positions:
        end = min(pos + 2, T)
        assert torch.all(tri[:, pos:end, :, 0] == 0.0)
