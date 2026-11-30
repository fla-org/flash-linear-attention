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

from fla.ops.common.gate import chunk_gate_cumsum_bwd, chunk_gate_cumsum_fwd
from fla.ops.utils import chunk_global_cumsum, chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices_static
from fla.utils import IS_NPU, assert_close, device


@pytest.mark.skipif(not IS_NPU, reason="Ascend task-loop sentinel handling")
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_local_cumsum_graph_sentinels(monkeypatch, vector, reverse):
    """Sentinels between valid tasks must not read state or terminate the task loop."""
    from fla.ops.utils.triton_ascend import cumsum

    monkeypatch.setattr(cumsum, 'get_multiprocessor_count', lambda: 1)
    torch.manual_seed(42)
    shape = (1, 128, 2, 32) if vector else (1, 128, 2)
    s = torch.randn(shape, device=device)
    cu_seqlens = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
    indices = torch.tensor([[-1, 0], [0, 0], [-1, 0], [1, 0], [-1, 0]], dtype=torch.int32, device=device)
    ref = torch.cat([
        reversed_cumsum(part, dim=1) if reverse else part.cumsum(1)
        for part in s.split(64, dim=1)
    ], dim=1)
    actual = chunk_local_cumsum(
        s,
        chunk_size=64,
        reverse=reverse,
        cu_seqlens=cu_seqlens,
        chunk_indices=indices,
        use_graph=True,
    )
    assert_close("local_cumsum_sentinels", ref, actual, 1e-3)


def reversed_cumsum(x, dim=-1):
    dtype = x.dtype
    x = x.float()
    return x.flip(dim).cumsum(dim).flip(dim).to(dtype)


@pytest.mark.parametrize(('B', 'H'), [(1, 1), (2050, 32)], ids=['B1-H1', 'B2050-H32'])
def test_scalar_reversed_cumsum_preserves_small_suffix(B: int, H: int):
    prefix = torch.full((32,), 1e8, dtype=torch.float, device=device)
    suffix = torch.ones(32, dtype=torch.float, device=device)
    s = torch.cat((prefix, suffix)).reshape(1, 64, 1).expand(B, 64, H).contiguous()
    expected_suffix = torch.arange(32, 0, -1, dtype=torch.float, device=device).view(1, 32, 1).expand(B, 32, H)

    local = chunk_local_cumsum(s, chunk_size=64, reverse=True)
    global_ = chunk_global_cumsum(s, reverse=True)

    torch.testing.assert_close(local[:, 32:], expected_suffix, rtol=0, atol=0)
    torch.testing.assert_close(global_[:, 32:], expected_suffix, rtol=0, atol=0)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (1, 63, 1, 30, torch.float),
            (2, 500, 4, 60, torch.float),
            (2, 1000, 5, 128, torch.float),
            (3, 1024, 6, 500, torch.float),
            (4, 2048, 8, 1024, torch.float),
        ]
    ],
)
def test_global_cumsum(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    s = torch.randn(B, T, H, dtype=dtype).to(device)
    ref = s.float().cumsum(1).to(dtype)
    tri = chunk_global_cumsum(s)
    assert_close('global_cumsum', ref, tri, 1e-3)

    s = torch.randn(B, T, H, D, dtype=dtype).to(device)
    ref = s.float().cumsum(1).to(dtype)
    tri = chunk_global_cumsum(s)
    assert_close('global_cumsum', ref, tri, 1e-3)


@pytest.mark.parametrize(
    ('H', 'D', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (2, 60, [0, 15], torch.float),
            (3, 100, [0, 256, 500, 1000], torch.float),
            (4, 256, [0, 15, 100, 300, 1200, 2000], torch.float),
            (4, 500, [0, 1, 100, 300, 1200, 2048], torch.float16),
            (2, 1024, [0, 200, 512, 1200, 2048], torch.float16),
            # exceed the y-axis grid limit with multiple feature tiles
            (32, 33, range(0, 32801, 16), torch.float),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
def test_global_cumsum_varlen(
    H: int,
    D: int,
    cu_seqlens: list[int] | range,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    s = torch.randn(1, T, H, dtype=dtype).to(device)
    ref = torch.cat([
        s[:, start:end].float().cumsum(1)
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist())
    ], 1).to(dtype)
    tri = chunk_global_cumsum(s, cu_seqlens=cu_seqlens)
    assert_close('global_cumsum', ref, tri, 1e-3)

    s = torch.randn(1, T, H, D, dtype=dtype).to(device)
    ref = torch.cat([
        s[:, start:end].float().cumsum(1)
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist())
    ], 1).to(dtype)
    tri = chunk_global_cumsum(s, cu_seqlens=cu_seqlens)
    assert_close('global_cumsum', ref, tri, 1e-3)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (1, 63, 1, 30, torch.float),
            (2, 500, 4, 60, torch.float),
            (2, 1000, 5, 128, torch.float),
            (3, 1024, 6, 500, torch.float),
            (4, 2048, 8, 1024, torch.float),
        ]
    ],
)
def test_global_reversed_cumsum(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    s = torch.randn(B, T, H, dtype=dtype).to(device)
    ref = reversed_cumsum(s, dim=(1)).to(dtype)
    tri = chunk_global_cumsum(s, reverse=True)
    assert_close('global_cumsum', ref, tri, 1e-3)

    s = torch.randn(B, T, H, D, dtype=dtype).to(device)
    ref = reversed_cumsum(s, dim=(1)).to(dtype)
    tri = chunk_global_cumsum(s, reverse=True)
    assert_close('global_cumsum', ref, tri, 1e-3)


@pytest.mark.parametrize(
    ('H', 'D', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (2, 60, [0, 15], torch.float),
            (3, 100, [0, 256, 500, 1000], torch.float),
            (4, 256, [0, 15, 100, 300, 1200, 2000], torch.float),
            (4, 500, [0, 1, 100, 300, 1200, 2048], torch.float16),
            (2, 1024, [0, 200, 512, 1200, 2048], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
def test_global_reversed_cumsum_varlen(
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    s = torch.randn(1, T, H, dtype=dtype).to(device)
    ref = torch.cat([reversed_cumsum(s[:, start:end], 1)
                    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=False)], 1).to(dtype)
    tri = chunk_global_cumsum(s, reverse=True, cu_seqlens=cu_seqlens)
    assert_close('global_reversed_cumsum', ref, tri, 1e-3)

    s = torch.randn(1, T, H, D, dtype=dtype).to(device)
    ref = torch.cat([reversed_cumsum(s[:, start:end], 1)
                    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=False)], 1).to(dtype)
    tri = chunk_global_cumsum(s, reverse=True, cu_seqlens=cu_seqlens)
    assert_close('global_reversed_cumsum', ref, tri, 1e-3)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'C', 'D', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-C{}-D{}-{}".format(*test))
        for test in [
            (1, 63, 1, 16, 30, torch.float),
            (2, 500, 4, 32, 60, torch.float),
            (2, 1000, 5, 64, 128, torch.float),
            (3, 1024, 6, 64, 500, torch.float),
            (4, 2048, 8, 128, 1024, torch.float),
        ]
    ],
)
def test_local_cumsum(
    B: int,
    T: int,
    H: int,
    C: int,
    D: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    for shape in ((B, T, H), (B, T, H, D)):
        s = torch.randn(shape, dtype=dtype, device=device)
        ref = torch.cat([s[:, i:i+C].float().cumsum(1) for i in range(0, T, C)], 1)
        tri = chunk_local_cumsum(s, chunk_size=C)
        assert_close('local_cumsum', ref, tri, 1e-3)

        ref = torch.cat([reversed_cumsum(s[:, i:i+C].float(), 1) for i in range(0, T, C)], 1)
        tri = chunk_local_cumsum(s, chunk_size=C, reverse=True)
        assert_close('local_reversed_cumsum', ref, tri, 1e-3)


@pytest.mark.parametrize(
    ('H', 'C', 'D', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-C{}-D{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (2, 16, 60, [0, 15], torch.float),
            (2, 32, 60, [0, 15], torch.float),
            (3, 64, 100, [0, 256, 500, 1000], torch.float),
            (4, 64, 256, [0, 15, 100, 300, 1200, 2000], torch.float),
            (4, 128, 500, [0, 1, 100, 300, 1200, 2048], torch.float16),
            (2, 128, 1024, [0, 200, 512, 1200, 2048], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
def test_local_cumsum_varlen(
    H: int,
    C: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    offsets = cu_seqlens
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    for shape in ((1, T, H), (1, T, H, D)):
        s = torch.randn(shape, dtype=dtype, device=device)
        ref = torch.cat([
            torch.cat([s[:, i:min(end, i+C)].float().cumsum(1) for i in range(start, end, C)], 1)
            for start, end in zip(offsets[:-1], offsets[1:], strict=False)
        ], 1)
        tri = chunk_local_cumsum(s, chunk_size=C, cu_seqlens=cu_seqlens)
        assert_close('local_cumsum', ref, tri, 1e-3)

        ref = torch.cat([
            torch.cat([reversed_cumsum(s[:, i:min(end, i+C)].float(), 1) for i in range(start, end, C)], 1)
            for start, end in zip(offsets[:-1], offsets[1:], strict=False)
        ], 1)
        tri = chunk_local_cumsum(s, chunk_size=C, reverse=True, cu_seqlens=cu_seqlens)
        assert_close('local_reversed_cumsum', ref, tri, 1e-3)


def chunk_local_cumsum_ref(
    x: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    cu_seqlens: list[int] | None = None,
) -> torch.Tensor:
    segs = [x] if cu_seqlens is None else [
        x[:, s:e] for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=False) if e > s
    ]
    if not segs:
        return x.clone()
    return torch.cat([
        reversed_cumsum(seg[:, i:i+chunk_size], 1) if reverse else seg[:, i:i+chunk_size].cumsum(1)
        for seg in segs
        for i in range(0, seg.shape[1], chunk_size)
    ], 1)


def naive_gate(
    g: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
) -> torch.Tensor:
    x = g.float()
    if dt_bias is not None:
        x = x + dt_bias.float().view(g.shape[2:])
    a = A_log.float().view(g.shape[2], *([1] * (g.ndim - 3))).exp() if A_log is not None else 1.0
    return lower_bound * torch.sigmoid(a * x) if lower_bound is not None else -a * F.softplus(x)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'C', 'D', 'has_a', 'has_bias', 'lower_bound', 'reverse', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-C{}-D{}-A{}-bias{}-lb{}-rev{}-{}".format(*test))
        for test in [
            (2, 130, 8, 64, None, True, True, None, False, torch.bfloat16),
            (2, 130, 8, 64, None, True, False, -5.0, False, torch.float16),
            (2, 95, 6, 32, None, False, True, None, True, torch.float32),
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
    has_a: bool,
    has_bias: bool,
    lower_bound: float | None,
    reverse: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    shape = (B, T, H) if D is None else (B, T, H, D)
    g = torch.randn(shape, dtype=dtype, device=device).requires_grad_(True)
    A_log = torch.randn(H, dtype=torch.float32, device=device).requires_grad_(True) if has_a else None
    dt_bias = (
        torch.randn(H if D is None else H * D, dtype=torch.float32, device=device).requires_grad_(True)
        if has_bias
        else None
    )
    dy = torch.randn(shape, dtype=torch.float32, device=device)

    ref = chunk_local_cumsum_ref(naive_gate(g, A_log, dt_bias, lower_bound), C, reverse=reverse) * RCP_LN2
    (ref * dy).sum().backward()

    tri = chunk_gate_cumsum_fwd(
        g=g.detach(),
        A_log=A_log.detach() if has_a else None,
        dt_bias=dt_bias.detach() if has_bias else None,
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        reverse=reverse,
    )
    tri_dg, tri_dA, tri_dbias = chunk_gate_cumsum_bwd(
        dg=dy,
        g=g.detach(),
        A_log=A_log.detach() if has_a else None,
        dt_bias=dt_bias.detach() if has_bias else None,
        chunk_size=C,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        reverse=not reverse,
    )

    assert_close('o', ref, tri, 5e-3)
    assert_close('dg', g.grad, tri_dg, 5e-3)
    if has_a:
        assert_close('dA', A_log.grad, tri_dA, 5e-3)
    if has_bias:
        assert_close('dbias', dt_bias.grad, tri_dbias, 5e-3)


@pytest.mark.parametrize(
    ('H', 'D', 'cu_seqlens', 'lower_bound', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-cu_seqlens{}-lb{}-{}".format(*test))
        for test in [
            (4, None, [0, 15, 100, 100, 260], None, torch.bfloat16),
            (4, None, [0, 64, 193], -5.0, torch.float32),
            (4, 128, [0, 15, 100, 100, 260], None, torch.bfloat16),
            (4, 100, [0, 1, 65, 193, 300], -5.0, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
def test_chunk_gate_cumsum_varlen(
    H: int,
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
    A_log = torch.randn((1, 1, H, 1) if D is not None else (H,), dtype=torch.float32, device=device).requires_grad_(True)
    dt_bias = torch.randn((H, D) if D is not None else (H,), dtype=torch.float32, device=device).requires_grad_(True)
    dy = torch.randn(shape, dtype=torch.float32, device=device)

    ref = chunk_local_cumsum_ref(naive_gate(g, A_log, dt_bias, lower_bound), 64, cu_seqlens=offsets) * RCP_LN2
    (ref * dy).sum().backward()

    tri = chunk_gate_cumsum_fwd(
        g=g.detach(),
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=64,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
    )
    tri_dg, tri_dA, tri_dbias = chunk_gate_cumsum_bwd(
        dg=dy,
        g=g.detach(),
        A_log=A_log.detach(),
        dt_bias=dt_bias.detach(),
        chunk_size=64,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
    )

    assert_close('o', ref, tri, 5e-3)
    assert_close('dg', g.grad, tri_dg, 5e-3)
    assert_close('dA', A_log.grad, tri_dA, 5e-3)
    assert_close('dbias', dt_bias.grad, tri_dbias, 5e-3)


@pytest.mark.parametrize('D', [pytest.param(None, id='DNone'), pytest.param(128, id='D128')])
def test_chunk_gate_cumsum_graph_partial_tokens(D: int | None):
    """Inactive graph chunks and tail padding rows must not pollute outputs or parameter grads."""
    torch.manual_seed(42)
    T, H, C = 256, 4, 64
    cu_seqlens = torch.tensor([0, 64, 150, 150, 150], dtype=torch.long, device=device)
    chunk_indices, _ = prepare_chunk_indices_static(cu_seqlens, C, T // C + 3)
    n_active = 150

    shape = (1, T, H) if D is None else (1, T, H, D)
    g = torch.randn(shape, dtype=torch.bfloat16, device=device)
    dy = torch.randn(shape, dtype=torch.float32, device=device)
    g[:, n_active:] = 50.0
    dy[:, n_active:] = 1e4
    A_log = torch.randn(H, dtype=torch.float32, device=device)
    dt_bias = torch.randn(H if D is None else H * D, dtype=torch.float32, device=device)

    dg_graph, dA_graph, dbias_graph = chunk_gate_cumsum_bwd(
        dg=dy,
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=C,
        lower_bound=-5.0,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_graph=True,
    )
    dg_eager, dA_eager, dbias_eager = chunk_gate_cumsum_bwd(
        dg=dy[:, :n_active].contiguous(),
        g=g[:, :n_active].contiguous(),
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=C,
        lower_bound=-5.0,
        cu_seqlens=cu_seqlens,
    )

    assert_close('dg', dg_eager, dg_graph[:, :n_active], 1e-4)
    assert torch.equal(dg_graph[:, n_active:], torch.zeros_like(dg_graph[:, n_active:]))
    assert_close('dA', dA_eager, dA_graph, 1e-4)
    assert_close('dbias', dbias_eager, dbias_graph, 1e-4)


def test_chunk_gate_cumsum_large_bh_and_empty():
    """Verify B * H > 65535 grid handling and empty varlen inputs."""
    torch.manual_seed(42)
    g = torch.randn(2050, 64, 32, dtype=torch.bfloat16, device=device)
    dy = torch.randn_like(g, dtype=torch.float32)
    A_log = torch.randn(32, dtype=torch.float32, device=device)

    out = chunk_gate_cumsum_fwd(g=g, A_log=A_log, chunk_size=64)
    dg, dA, dbias = chunk_gate_cumsum_bwd(dg=dy, g=g, A_log=A_log, chunk_size=64)
    assert torch.isfinite(out).all()
    assert torch.isfinite(dg).all()
    assert torch.isfinite(dA).all()
    assert dbias is None

    cu_seqlens = torch.tensor([0, 0], dtype=torch.long, device=device)
    g_empty = torch.empty(1, 0, 4, 64, dtype=torch.bfloat16, device=device)
    dy_empty = torch.empty(1, 0, 4, 64, dtype=torch.float32, device=device)
    A_log = torch.randn(4, dtype=torch.float32, device=device)
    dt_bias = torch.randn(4 * 64, dtype=torch.float32, device=device)

    out_empty = chunk_gate_cumsum_fwd(g=g_empty, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu_seqlens)
    dg_empty, dA_empty, dbias_empty = chunk_gate_cumsum_bwd(
        dg=dy_empty,
        g=g_empty,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
    )
    assert out_empty.shape == g_empty.shape
    assert dg_empty.shape == g_empty.shape
    assert torch.equal(dA_empty, torch.zeros_like(A_log))
    assert torch.equal(dbias_empty, torch.zeros_like(dt_bias))
