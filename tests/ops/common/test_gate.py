# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os

import pytest
import torch

from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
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
            # exceed the 65535-block limit on B * H
            (2050, 64, 32, 64, None, True, True, None, False, torch.bfloat16),
            (2, 130, 4, 64, 128, True, True, None, False, torch.bfloat16),
            (2, 130, 4, 64, 100, True, True, -5.0, False, torch.bfloat16),
            (1, 75, 4, 64, 256, False, True, -5.0, True, torch.float32),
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
    ('H', 'C', 'D', 'cu_seqlens', 'lower_bound', 'dtype'),
    [
        pytest.param(*test, id="H{}-C{}-D{}-cu_seqlens{}-lb{}-{}".format(*test))
        for test in [
            (4, 64, None, [0, 15, 100, 100, 260], None, torch.bfloat16),
            (4, 64, None, [0, 64, 193], -5.0, torch.float32),
            (4, 64, 128, [0, 15, 100, 100, 260], None, torch.bfloat16),
            (4, 64, 100, [0, 1, 65, 193, 300], -5.0, torch.bfloat16),
            (4, 64, 64, [0, 0], None, torch.bfloat16),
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

    tri = chunk_gate_cumsum_fwd(
        g=g.detach(),
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
    )
    tri_dg, tri_dA, tri_dbias = chunk_gate_cumsum_bwd(
        dg=dy,
        g=g.detach(),
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
    )
    if T == 0:
        assert tri.shape == shape
        assert tri_dg.shape == shape
        assert torch.equal(tri_dA, torch.zeros_like(A_log))
        assert torch.equal(tri_dbias, torch.zeros_like(dt_bias))
        return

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


@pytest.mark.parametrize(
    ('D', 'lower_bound'),
    [
        pytest.param(None, None, id="scalar-unbounded"),
        pytest.param(None, -5.0, id="scalar-bounded"),
        pytest.param(64, None, id="vector-unbounded"),
        pytest.param(64, -5.0, id="vector-bounded"),
    ],
)
def test_chunk_gate_cumsum_graph_sentinel_padding(D: int | None, lower_bound: float | None):
    torch.manual_seed(42)
    H, C = 4, 64
    offsets = [0, 15, 70]
    real_T, padded_T = offsets[-1], 128
    cu_seqlens = torch.tensor(offsets, dtype=torch.long, device=device)
    chunk_indices = prepare_chunk_indices(cu_seqlens, C)
    sentinels = torch.full((2, 2), -1, dtype=chunk_indices.dtype, device=device)
    padded_chunk_indices = torch.cat([chunk_indices, sentinels], dim=0)

    real_shape = (1, real_T, H) if D is None else (1, real_T, H, D)
    padded_shape = (1, padded_T, H) if D is None else (1, padded_T, H, D)
    g_real = torch.randn(real_shape, dtype=torch.float32, device=device).requires_grad_(True)
    A_log = torch.randn(H, dtype=torch.float32, device=device).requires_grad_(True)
    dt_bias = torch.randn(H if D is None else H * D, dtype=torch.float32, device=device).requires_grad_(True)
    dy_real = torch.randn(real_shape, dtype=torch.float32, device=device)

    g_ref = g_real.unsqueeze(-1) if D is None else g_real
    if lower_bound is not None:
        gate = naive_kda_lowerbound_gate(g_ref, A_log, dt_bias, lower_bound=lower_bound)
    else:
        gate = naive_kda_gate(g_ref, A_log, dt_bias)
    if D is None:
        gate = gate.squeeze(-1)
    ref = torch.cat([
        gate[:, i:min(end, i + C)].cumsum(1)
        for start, end in zip(offsets[:-1], offsets[1:], strict=False)
        for i in range(start, end, C)
    ], 1) * RCP_LN2
    (ref * dy_real).sum().backward()

    g_padded = torch.empty(padded_shape, dtype=torch.float32, device=device)
    g_padded[:, :real_T] = g_real.detach()
    g_padded[:, real_T:100] = float('inf')
    g_padded[:, 100:] = float('nan')
    dy_padded = torch.empty(padded_shape, dtype=torch.float32, device=device)
    dy_padded[:, :real_T] = dy_real
    dy_padded[:, real_T:] = float('nan')

    tri = chunk_gate_cumsum_fwd(
        g=g_padded,
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=padded_chunk_indices,
        use_graph=True,
    )
    tri_dg, tri_dA, tri_dbias = chunk_gate_cumsum_bwd(
        dg=dy_padded,
        g=g_padded,
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        chunk_indices=padded_chunk_indices,
        use_graph=True,
    )

    assert torch.isfinite(tri).all()
    assert torch.isfinite(tri_dg).all()
    assert torch.isfinite(tri_dA).all()
    assert torch.isfinite(tri_dbias).all()
    assert torch.equal(tri[:, real_T:], torch.zeros_like(tri[:, real_T:]))
    assert torch.equal(tri_dg[:, real_T:], torch.zeros_like(tri_dg[:, real_T:]))
    assert_close('o', ref, tri[:, :real_T], 5e-3)
    assert_close('dg', g_real.grad, tri_dg[:, :real_T], 5e-3)
    assert_close('dA', A_log.grad, tri_dA, 5e-3)
    assert_close('dbias', dt_bias.grad, tri_dbias, 5e-3)
