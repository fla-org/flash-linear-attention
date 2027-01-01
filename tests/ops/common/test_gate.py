# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os

import pytest
import torch
import torch.nn.functional as F

from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd, fused_beta_sigmoid
from fla.ops.kda.gate import naive_kda_gate, naive_kda_lowerbound_gate
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'C', 'D', 'use_a', 'use_bias', 'lower_bound', 'reverse', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-C{}-D{}-A{}-bias{}-lb{}-rev{}-{}".format(*test))
        for test in [
            (2, 130, 8, 64, None, True, True, None, False, torch.bfloat16),
            (2, 130, 8, 64, None, True, False, -5.0, False, torch.float16),
            (2, 95, 6, 32, None, False, True, None, True, torch.float32),
            # single head, non-power-of-two heads, and multi-tile head counts on 192 KiB Ascend UB
            (2, 130, 1, 64, None, True, True, None, False, torch.bfloat16),
            (2, 130, 48, 64, None, True, True, None, False, torch.bfloat16),
            (2, 130, 96, 64, None, True, True, -5.0, False, torch.bfloat16),
            # exceed the 65535-block limit on B * H
            (2050, 64, 32, 64, None, True, True, None, False, torch.bfloat16),
            (2, 130, 4, 64, 128, True, True, None, False, torch.bfloat16),
            (2, 130, 4, 64, 100, True, True, -5.0, False, torch.bfloat16),
            (1, 75, 4, 64, 256, False, True, -5.0, True, torch.float32),
            (2, 130, 4, 64, 256, True, True, None, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_gate_cumsum(
    B: int,
    T: int,
    H: int,
    C: int,
    D: int | None,
    use_a: bool,
    use_bias: bool,
    lower_bound: float | None,
    reverse: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    shape = (B, T, H) if D is None else (B, T, H, D)
    g = torch.randn(shape, dtype=dtype, device=device).requires_grad_(True)
    A_log = torch.randn(H, dtype=torch.float32, device=device).requires_grad_(True) if use_a else None
    dt_bias = (
        torch.randn(H if D is None else H * D, dtype=torch.float32, device=device).requires_grad_(True)
        if use_bias
        else None
    )
    dy = torch.randn(shape, dtype=torch.float32, device=device)

    g_ref = g.unsqueeze(-1) if D is None else g
    if lower_bound is not None:
        gate = naive_kda_lowerbound_gate(g_ref, A_log, dt_bias, lower_bound=lower_bound)
    else:
        gate = naive_kda_gate(g_ref, A_log, dt_bias)
    if D is None:
        gate = gate.squeeze(-1)
    ref = torch.cat([
        gate[:, i:i+C].flip(1).cumsum(1).flip(1) if reverse else gate[:, i:i+C].cumsum(1)
        for i in range(0, T, C)
    ], 1) * RCP_LN2
    (ref * dy).sum().backward()

    tri = chunk_gate_cumsum_fwd(
        g=g.detach(),
        A_log=A_log.detach() if use_a else None,
        dt_bias=dt_bias.detach() if use_bias else None,
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        reverse=reverse,
    )
    tri_dg, tri_dA, tri_dbias = chunk_gate_cumsum_bwd(
        dg=dy,
        g=g.detach(),
        A_log=A_log.detach() if use_a else None,
        dt_bias=dt_bias.detach() if use_bias else None,
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        reverse=not reverse,
    )

    assert_close('o', ref, tri, 5e-3)
    assert_close('dg', g.grad, tri_dg, 5e-3)
    if use_a:
        assert_close('dA', A_log.grad, tri_dA, 5e-3)
    else:
        assert tri_dA is None
    if use_bias:
        assert_close('dbias', dt_bias.grad, tri_dbias, 5e-3)
    else:
        assert tri_dbias is None


@pytest.mark.parametrize(
    ('H', 'C', 'D', 'cu_seqlens', 'lower_bound', 'use_graph', 'dtype'),
    [
        pytest.param(*test, id="H{}-C{}-D{}-cu_seqlens{}-lb{}-graph{}-{}".format(*test))
        for test in [
            (4, 64, None, [0, 15, 100, 100, 260], None, False, torch.bfloat16),
            (4, 64, None, [0, 64, 193], -5.0, True, torch.float32),
            (4, 64, 128, [0, 15, 100, 100, 260], None, True, torch.bfloat16),
            (4, 64, 100, [0, 1, 65, 193, 300], -5.0, False, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
def test_chunk_gate_cumsum_varlen(
    H: int,
    C: int,
    D: int | None,
    cu_seqlens: list[int],
    lower_bound: float | None,
    use_graph: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    offsets = cu_seqlens
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    shape = (1, T, H) if D is None else (1, T, H, D)
    g = torch.randn(shape, dtype=dtype, device=device).requires_grad_(True)
    A_log = torch.randn(H, dtype=torch.float32, device=device).requires_grad_(True)
    dt_bias = torch.randn(H if D is None else H * D, dtype=torch.float32, device=device).requires_grad_(True)
    dy = torch.randn(shape, dtype=torch.float32, device=device)

    g_in, dy_in, chunk_indices = g.detach(), dy, None
    if use_graph:
        chunk_indices = prepare_chunk_indices(cu_seqlens, C)
        chunk_indices = torch.cat([chunk_indices, chunk_indices.new_full((2, 2), -1)], dim=0)
        g_pad = g_in.new_empty((1, C, *shape[2:]))
        g_pad[:, :C // 2] = float('inf')
        g_pad[:, C // 2:] = float('nan')
        g_in = torch.cat([g_in, g_pad], dim=1)
        dy_in = torch.cat([dy_in, dy_in.new_full((1, C, *shape[2:]), float('nan'))], dim=1)

    tri = chunk_gate_cumsum_fwd(
        g=g_in,
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )
    tri_dg, tri_dA, tri_dbias = chunk_gate_cumsum_bwd(
        dg=dy_in,
        g=g_in,
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )
    if use_graph:
        assert torch.equal(tri[:, T:], torch.zeros_like(tri[:, T:]))
        assert torch.equal(tri_dg[:, T:], torch.zeros_like(tri_dg[:, T:]))
        tri, tri_dg = tri[:, :T], tri_dg[:, :T]

    g_ref = g.unsqueeze(-1) if D is None else g
    if lower_bound is not None:
        gate = naive_kda_lowerbound_gate(g_ref, A_log, dt_bias, lower_bound=lower_bound)
    else:
        gate = naive_kda_gate(g_ref, A_log, dt_bias)
    if D is None:
        gate = gate.squeeze(-1)
    ref = torch.cat([
        gate[:, i:min(end, i+C)].cumsum(1)
        for start, end in zip(offsets[:-1], offsets[1:], strict=False)
        for i in range(start, end, C)
    ], 1) * RCP_LN2
    (ref * dy).sum().backward()

    assert_close('o', ref, tri, 5e-3)
    assert_close('dg', g.grad, tri_dg, 5e-3)
    assert_close('dA', A_log.grad, tri_dA, 5e-3)
    assert_close('dbias', dt_bias.grad, tri_dbias, 5e-3)


@pytest.mark.parametrize('scale', [1.0, 2.0], ids=['scale1', 'scale2'])
def test_fused_beta_sigmoid_saturated(scale: float):
    torch.manual_seed(42)
    x = (torch.randn(257, device=device, dtype=torch.float32) + 18.0).requires_grad_()
    dy = torch.randn_like(x)

    y = fused_beta_sigmoid(x, scale=scale)
    y.backward(dy)

    # NPU fp64 sigmoid evaluates in fp32 internally, so compute the reference on CPU.
    ref_x = x.detach().cpu().double().requires_grad_()
    ref_y = scale * torch.sigmoid(ref_x)
    ref_dx, = torch.autograd.grad(ref_y, (ref_x,), dy.cpu().double())

    assert (x.grad != 0).all()
    torch.testing.assert_close(y, ref_y.float().to(device), rtol=1e-6, atol=0)
    torch.testing.assert_close(x.grad, ref_dx.float().to(device), rtol=1e-5, atol=0)


@pytest.mark.parametrize('D', [None, 64], ids=['scalar', 'vector'])
def test_chunk_gate_cumsum_softplus_tail(D: int | None):
    torch.manual_seed(42)
    B, T, H, C = 2, 65, 4, 64
    shape = (B, T, H) if D is None else (B, T, H, D)
    g = (torch.randn(shape, device=device, dtype=torch.float32) - 18.0).requires_grad_()
    A_log = torch.randn(H, device=device, dtype=torch.float32, requires_grad=True)
    dy = torch.randn(shape, device=device, dtype=torch.float32)

    # Compute the fp64 softplus reference on CPU because NPU fp64 transcendental ops run in fp32.
    g_cpu = g.detach().cpu().double().requires_grad_()
    A_cpu = A_log.detach().cpu().double().requires_grad_()
    A = A_cpu.exp().view(1, 1, H, *([1] * (g.ndim - 3)))
    ref_gate = -A * F.softplus(g_cpu)
    ref = torch.cat([ref_gate[:, i:i + C].cumsum(1) for i in range(0, T, C)], dim=1) * RCP_LN2
    ref.backward(dy.cpu().double())

    tri = chunk_gate_cumsum_fwd(g=g.detach(), A_log=A_log.detach(), chunk_size=C, scale=RCP_LN2)
    tri_dg, tri_dA, _ = chunk_gate_cumsum_bwd(
        dg=dy, g=g.detach(), A_log=A_log.detach(), chunk_size=C, scale=RCP_LN2, reverse=True,
    )

    assert (tri < 0).all()
    assert (tri_dA != 0).all()
    torch.testing.assert_close(tri, ref.float().to(device), rtol=1e-5, atol=1e-12)
    torch.testing.assert_close(tri_dg, g_cpu.grad.float().to(device), rtol=1e-4, atol=1e-12)
    torch.testing.assert_close(tri_dA, A_cpu.grad.float().to(device), rtol=1e-4, atol=1e-12)


@pytest.mark.parametrize('D', [None, 128], ids=['scalar', 'vector'])
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
def test_chunk_gate_cumsum_varlen_unused_capacity_nan_safe(D: int | None):
    """Unused trailing capacity rows beyond cu_seqlens[-1] must not poison valid outputs or gradients."""
    torch.manual_seed(42)
    H, C = 6, 64
    offsets = [0, 15, 100]
    T_valid = offsets[-1]
    T_cap = T_valid + C
    cu_seqlens = torch.tensor(offsets, dtype=torch.long, device=device)
    valid_shape = (1, T_valid, H) if D is None else (1, T_valid, H, D)
    cap_shape = (1, T_cap, H) if D is None else (1, T_cap, H, D)

    g_valid = torch.randn(valid_shape, dtype=torch.bfloat16, device=device).requires_grad_(True)
    A_log = torch.randn(H, dtype=torch.float32, device=device).requires_grad_(True)
    dt_bias = torch.randn(H if D is None else H * D, dtype=torch.float32, device=device).requires_grad_(True)
    dy_valid = torch.randn(valid_shape, dtype=torch.float32, device=device)

    g_cap = torch.empty(cap_shape, dtype=torch.bfloat16, device=device)
    g_cap[:, :T_valid] = g_valid.detach()
    g_cap[:, T_valid:] = float('nan')
    dy_cap = torch.empty(cap_shape, dtype=torch.float32, device=device)
    dy_cap[:, :T_valid] = dy_valid
    dy_cap[:, T_valid:] = float('inf')

    tri = chunk_gate_cumsum_fwd(
        g=g_cap,
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=C,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens,
        use_graph=False,
    )
    tri_dg, tri_dA, tri_dbias = chunk_gate_cumsum_bwd(
        dg=dy_cap,
        g=g_cap,
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=C,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens,
        use_graph=False,
    )

    g_ref = g_valid.unsqueeze(-1) if D is None else g_valid
    gate = naive_kda_gate(g_ref, A_log, dt_bias)
    if D is None:
        gate = gate.squeeze(-1)
    ref = torch.cat([
        gate[:, i:min(end, i + C)].cumsum(1)
        for start, end in zip(offsets[:-1], offsets[1:], strict=False)
        for i in range(start, end, C)
    ], 1) * RCP_LN2
    (ref * dy_valid).sum().backward()

    assert torch.isfinite(tri[:, :T_valid]).all()
    assert_close('o', ref, tri[:, :T_valid], 5e-3)
    assert torch.isfinite(tri_dg[:, :T_valid]).all()
    assert_close('dg', g_valid.grad, tri_dg[:, :T_valid], 5e-3)
    assert_close('dA', A_log.grad, tri_dA, 5e-3)
    assert_close('dbias', dt_bias.grad, tri_dbias, 5e-3)


@pytest.mark.parametrize('D', [None, 3], ids=['scalar', 'vector'])
@pytest.mark.parametrize('lower_bound', [None, -5.0], ids=['unbounded', 'lower_bound'])
def test_chunk_gate_cumsum_bwd_padded_lane_overflow_nan_safe(D: int | None, lower_bound: float | None):
    """Padded lanes when T % BT != 0 must not poison dA/dbias when dt_bias overflows on masked-out elements."""
    shape = (1, 1, 1) if D is None else (1, 1, 1, D)
    g = torch.full(shape, -1e37, dtype=torch.float32, device=device)
    A_log = torch.tensor([5.0], dtype=torch.float32, device=device)
    dt_bias = torch.full((1 if D is None else D,), 1e37, dtype=torch.float32, device=device)
    dy = torch.ones(shape, dtype=torch.float32, device=device)

    g_ref = g.clone().requires_grad_()
    A_ref = A_log.clone().requires_grad_()
    b_ref = dt_bias.clone().requires_grad_()
    g_in = g_ref.unsqueeze(-1) if D is None else g_ref
    if lower_bound is not None:
        gate = naive_kda_lowerbound_gate(g_in, A_ref, b_ref, lower_bound=lower_bound)
    else:
        gate = naive_kda_gate(g_in, A_ref, b_ref)
    if D is None:
        gate = gate.squeeze(-1)
    (gate * dy).sum().backward()

    tri_dg, tri_dA, tri_dbias = chunk_gate_cumsum_bwd(
        dg=dy,
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
    )

    assert torch.isfinite(tri_dg).all()
    assert torch.isfinite(tri_dA).all()
    assert torch.isfinite(tri_dbias).all()
    assert_close('dg', g_ref.grad, tri_dg, 1e-4)
    assert_close('dA', A_ref.grad, tri_dA, 1e-4)
    assert_close('dbias', b_ref.grad, tri_dbias, 1e-4)
