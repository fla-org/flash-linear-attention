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
from fla.ops.gated_delta_rule.gate import naive_gdn_gate
from fla.ops.kda.gate import naive_kda_gate, naive_kda_lowerbound_gate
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
    s = torch.randn(B, T, H, dtype=dtype).to(device)
    ref = torch.cat([s[:, i:i+C, :].float().cumsum(1) for i in range(0, T, C)], 1)
    tri = chunk_local_cumsum(s, chunk_size=C)
    assert_close('local_cumsum', ref, tri, 1e-3)

    s = torch.randn(B, T, H, D, dtype=dtype).to(device)
    ref = torch.cat([s[:, i:i+C, :].float().cumsum(1) for i in range(0, T, C)], 1)
    tri = chunk_local_cumsum(s, chunk_size=C)
    assert_close('local_cumsum', ref, tri, 1e-3)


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
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    s = torch.randn(1, T, H, dtype=dtype).to(device)
    ref = torch.cat([
        torch.cat([s[:, i:min(end, i+C), :].float().cumsum(1) for i in range(start, end, C)], 1)
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=False)
    ], 1)
    tri = chunk_local_cumsum(s, chunk_size=C, cu_seqlens=cu_seqlens)
    assert_close('local_cumsum', ref, tri, 1e-3)

    s = torch.randn(1, T, H, D, dtype=dtype).to(device)
    ref = torch.cat([
        torch.cat([s[:, i:min(end, i+C), :].float().cumsum(1) for i in range(start, end, C)], 1)
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=False)
    ], 1)
    tri = chunk_local_cumsum(s, chunk_size=C, cu_seqlens=cu_seqlens)
    assert_close('local_cumsum', ref, tri, 1e-3)


def _naive_gate_local_cumsum(
    g: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
    scale: float | None = None,
    lower_bound: float | None = None,
    reverse: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    use_gate: bool = True,
) -> torch.Tensor:
    if not use_gate:
        x = g.float()
    elif g.ndim == 3:
        if lower_bound is not None:
            x = g.float() + (dt_bias.float().view(g.shape[2]) if dt_bias is not None else 0.0)
            a = A_log.float().view(g.shape[2]).exp() if A_log is not None else 1.0
            x = lower_bound * torch.sigmoid(a * x)
        elif A_log is not None:
            x = naive_gdn_gate(g, A_log, dt_bias)
        else:
            x = -torch.nn.functional.softplus(g.float() + (dt_bias.float().view(g.shape[2]) if dt_bias is not None else 0.0))
    elif lower_bound is None:
        x = naive_kda_gate(g, A_log, dt_bias)
    else:
        x = naive_kda_lowerbound_gate(g, A_log, dt_bias, lower_bound=lower_bound)

    def _chunks(seg: torch.Tensor) -> torch.Tensor:
        if seg.shape[1] == 0:
            return seg
        return torch.cat([
            reversed_cumsum(seg[:, i:i + chunk_size], 1) if reverse else seg[:, i:i + chunk_size].cumsum(1)
            for i in range(0, seg.shape[1], chunk_size)
        ], dim=1)

    if cu_seqlens is None:
        out = _chunks(x)
    else:
        segs = [
            _chunks(x[:, start:end])
            for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=False)
            if end > start
        ]
        out = torch.cat(segs, dim=1) if segs else x.clone()
    return out * scale if scale is not None else out


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'C', 'D', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-C{}-D{}-cu{}-{}'.format(*test))
        for test in [
            (2, 130, 4, 64, 100, None, torch.float32),
            (2, 95, 4, 32, 128, None, torch.bfloat16),
            (1, 260, 4, 64, 100, [0, 15, 100, 100, 260], torch.float32),
            (1, 300, 4, 64, 128, [0, 1, 65, 193, 300], torch.bfloat16),
        ]
    ],
)
def test_local_reversed_cumsum(
    B: int,
    T: int,
    H: int,
    C: int,
    D: int,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    cu = torch.tensor(cu_seqlens, dtype=torch.int32, device=device) if cu_seqlens is not None else None
    for shape in ((B, T, H), (B, T, H, D)):
        s = torch.randn(shape, dtype=dtype, device=device)
        ref = _naive_gate_local_cumsum(s, None, None, chunk_size=C, reverse=True, cu_seqlens=cu, use_gate=False)
        tri = chunk_local_cumsum(s, chunk_size=C, reverse=True, cu_seqlens=cu)
        assert_close('local_reversed_cumsum', ref, tri, 1e-3)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'S', 'C', 'use_gate', 'has_a', 'has_bias', 'lower_bound', 'scale', 'reverse', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-S{}-C{}-gate{}-A{}-bias{}-lb{}-scale{}-rev{}-{}'.format(*test))
        for test in [
            (2, 130, 8, None, 64, True, True, True, None, RCP_LN2, False, torch.bfloat16),
            (2, 130, 8, None, 64, True, True, False, -5.0, RCP_LN2, False, torch.float16),
            (2, 95, 6, None, 32, True, False, True, None, None, True, torch.float32),
            (2, 100, 4, None, 64, False, False, False, None, RCP_LN2, False, torch.bfloat16),
            (2, 130, 4, 128, 64, True, True, True, None, RCP_LN2, False, torch.bfloat16),
            (2, 130, 4, 100, 64, True, True, True, -5.0, RCP_LN2, False, torch.bfloat16),
            (1, 75, 4, 256, 64, True, False, True, -5.0, None, True, torch.float32),
            (2, 100, 4, 64, 64, False, False, False, None, RCP_LN2, False, torch.bfloat16),
        ]
    ],
)
def test_chunk_gate_cumsum(
    B: int,
    T: int,
    H: int,
    S: int | None,
    C: int,
    use_gate: bool,
    has_a: bool,
    has_bias: bool,
    lower_bound: float | None,
    scale: float | None,
    reverse: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    shape = (B, T, H) if S is None else (B, T, H, S)
    g = torch.randn(shape, dtype=dtype, device=device)
    A_log = torch.randn(H, dtype=torch.float32, device=device) if (use_gate and has_a) else None
    if use_gate and has_bias:
        dt_bias = torch.randn(H if S is None else H * S, dtype=torch.float32, device=device)
    else:
        dt_bias = None
    dy = torch.randn(shape, dtype=torch.float32, device=device)

    g_ref = g.detach().clone().requires_grad_(True)
    A_ref = A_log.detach().clone().requires_grad_(True) if A_log is not None else None
    b_ref = dt_bias.detach().clone().requires_grad_(True) if dt_bias is not None else None
    out_ref = _naive_gate_local_cumsum(
        g=g_ref,
        A_log=A_ref,
        dt_bias=b_ref,
        chunk_size=C,
        scale=scale,
        lower_bound=lower_bound,
        reverse=reverse,
        use_gate=use_gate,
    )
    (out_ref * dy).sum().backward()

    out_tri = chunk_gate_cumsum_fwd(
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=C,
        scale=scale,
        lower_bound=lower_bound,
        reverse=reverse,
        use_gate=use_gate,
    )
    dg_tri, dA_tri, db_tri = chunk_gate_cumsum_bwd(
        dg=dy,
        g=g if use_gate else None,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=C,
        scale=scale,
        lower_bound=lower_bound,
        reverse=not reverse,
        output_dtype=g.dtype,
        use_gate=use_gate,
    )

    assert_close('o', out_ref, out_tri, 5e-3)
    assert_close('dg', g_ref.grad, dg_tri, 5e-3)
    if A_log is not None:
        assert_close('dA', A_ref.grad, dA_tri, 5e-3)
    if dt_bias is not None:
        assert_close('dbias', b_ref.grad, db_tri, 5e-3)


@pytest.mark.parametrize(
    ('H', 'S', 'cu_seqlens', 'lower_bound', 'dtype'),
    [
        pytest.param(*test, id='H{}-S{}-cu{}-lb{}-{}'.format(*test))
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
    S: int | None,
    cu_seqlens: list[int],
    lower_bound: float | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    cu = torch.tensor(cu_seqlens, dtype=torch.long, device=device)
    shape = (1, T, H) if S is None else (1, T, H, S)
    g = torch.randn(shape, dtype=dtype, device=device)
    A_log = torch.randn(1, 1, H, 1, dtype=torch.float32, device=device) if S is not None else torch.randn(
        H, dtype=torch.float32, device=device,
    )
    dt_bias = torch.randn(H, S, dtype=torch.float32, device=device) if S is not None else torch.randn(
        H, dtype=torch.float32, device=device,
    )
    dy = torch.randn(shape, dtype=torch.float32, device=device)

    g_ref = g.detach().clone().requires_grad_(True)
    A_ref = A_log.detach().clone().requires_grad_(True)
    b_ref = dt_bias.detach().clone().requires_grad_(True)
    out_ref = _naive_gate_local_cumsum(
        g=g_ref,
        A_log=A_ref,
        dt_bias=b_ref,
        chunk_size=64,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu,
        use_gate=True,
    )
    (out_ref * dy).sum().backward()

    out_tri = chunk_gate_cumsum_fwd(
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=64,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu,
        use_gate=True,
    )
    dg_tri, dA_tri, db_tri = chunk_gate_cumsum_bwd(
        dg=dy,
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=64,
        scale=RCP_LN2,
        lower_bound=lower_bound,
        cu_seqlens=cu,
        use_gate=True,
    )

    assert_close('o', out_ref, out_tri, 5e-3)
    assert_close('dg', g_ref.grad, dg_tri, 5e-3)
    assert_close('dA', A_ref.grad, dA_tri, 5e-3)
    assert_close('dbias', b_ref.grad, db_tri, 5e-3)


@pytest.mark.parametrize('S', [pytest.param(None, id='3d'), pytest.param(128, id='4d')])
def test_chunk_gate_cumsum_graph_partial_tokens(S: int | None):
    """Inactive graph chunks and tail padding rows must not pollute dA/dbias."""
    torch.manual_seed(42)
    T_static, H, BT, max_num_seqs = 256, 4, 64, 4
    cu = torch.tensor([0, 64, 150, 150, 150], dtype=torch.long, device=device)
    nt_max = (T_static + BT - 1) // BT + max_num_seqs - 1
    chunk_indices, _ = prepare_chunk_indices_static(cu, BT, nt_max)
    n_active = int(cu[-1].item())

    shape = (1, T_static, H) if S is None else (1, T_static, H, S)
    g = torch.randn(shape, dtype=torch.bfloat16, device=device)
    dy = torch.randn(shape, dtype=torch.float32, device=device)
    g[:, n_active:] = 50.0
    dy[:, n_active:] = 1e4
    A_log = torch.randn(H, dtype=torch.float32, device=device)
    dt_bias = torch.randn(H if S is None else H * S, dtype=torch.float32, device=device)

    dg_graph, dA_graph, db_graph = chunk_gate_cumsum_bwd(
        dg=dy,
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=BT,
        lower_bound=-5.0,
        cu_seqlens=cu,
        chunk_indices=chunk_indices,
        use_gate=True,
        use_graph=True,
    )
    dg_eager, dA_eager, db_eager = chunk_gate_cumsum_bwd(
        dg=dy[:, :n_active].contiguous(),
        g=g[:, :n_active].contiguous(),
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=BT,
        lower_bound=-5.0,
        cu_seqlens=cu,
        use_gate=True,
        use_graph=False,
    )

    assert_close('dg', dg_eager, dg_graph[:, :n_active], 1e-4)
    assert_close('dA', dA_eager, dA_graph, 1e-4)
    assert_close('dbias', db_eager, db_graph, 1e-4)


def test_chunk_gate_cumsum_large_bh_and_empty_varlen():
    """Verify B * H > 65535 grid handling and empty varlen inputs."""
    torch.manual_seed(42)
    B, T, H = 2050, 64, 32
    g = torch.randn(B, T, H, dtype=torch.bfloat16, device=device)
    dy = torch.randn(B, T, H, dtype=torch.float32, device=device)
    A_log = torch.randn(H, dtype=torch.float32, device=device)

    out = chunk_gate_cumsum_fwd(g=g, A_log=A_log, chunk_size=64, use_gate=True)
    dg, dA, dbias = chunk_gate_cumsum_bwd(dg=dy, g=g, A_log=A_log, chunk_size=64, use_gate=True)
    assert out.shape == g.shape and torch.isfinite(out).all()
    assert dg.shape == g.shape and torch.isfinite(dg).all()
    assert dA.shape == A_log.shape and torch.isfinite(dA).all()
    assert dbias is None

    cu_empty = torch.tensor([0, 0], dtype=torch.long, device=device)
    g_empty = torch.empty(1, 0, 4, 64, dtype=torch.bfloat16, device=device)
    dy_empty = torch.empty(1, 0, 4, 64, dtype=torch.float32, device=device)
    A_e = torch.randn(4, dtype=torch.float32, device=device)
    b_e = torch.randn(4 * 64, dtype=torch.float32, device=device)
    out_e = chunk_gate_cumsum_fwd(g=g_empty, A_log=A_e, dt_bias=b_e, chunk_size=64, cu_seqlens=cu_empty)
    dg_e, dA_e, db_e = chunk_gate_cumsum_bwd(
        dg=dy_empty,
        g=g_empty,
        A_log=A_e,
        dt_bias=b_e,
        chunk_size=64,
        cu_seqlens=cu_empty,
    )
    assert out_e.shape == g_empty.shape
    assert dg_e.shape == g_empty.shape
    assert torch.equal(dA_e, torch.zeros_like(A_e))
    assert torch.equal(db_e, torch.zeros_like(b_e))
