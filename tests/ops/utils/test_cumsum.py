# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os

import pytest
import torch

from fla.ops.utils import (
    chunk_global_cumsum,
    chunk_local_cumsum,
    chunk_local_cumsum_scalar,
    chunk_local_cumsum_vector,
)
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

    ref = torch.cat([reversed_cumsum(s[:, i:i+C, :].float(), 1) for i in range(0, T, C)], 1)
    tri = chunk_local_cumsum(s, chunk_size=C, reverse=True)
    assert_close('local_reversed_cumsum', ref, tri, 1e-3)

    s = torch.randn(B, T, H, D, dtype=dtype).to(device)
    ref = torch.cat([s[:, i:i+C, :].float().cumsum(1) for i in range(0, T, C)], 1)
    tri = chunk_local_cumsum(s, chunk_size=C)
    assert_close('local_cumsum', ref, tri, 1e-3)

    ref = torch.cat([reversed_cumsum(s[:, i:i+C, :].float(), 1) for i in range(0, T, C)], 1)
    tri = chunk_local_cumsum(s, chunk_size=C, reverse=True)
    assert_close('local_reversed_cumsum', ref, tri, 1e-3)


@pytest.mark.parametrize('vector', [False, True], ids=['scalar', 'vector'])
def test_local_cumsum_min_value(vector: bool):
    torch.manual_seed(42)
    B, T, H, C, D = 2, 200, 3, 64, 32
    shape = (B, T, H, D) if vector else (B, T, H)
    s = torch.nn.functional.logsigmoid(torch.randn(shape)).to(device)
    s[:, [5, 64, 70, 71, 199]] = float('-inf')
    s[:, 100] = -1e7
    clamped = s.clamp_min(-30.0)
    ref = torch.cat([clamped[:, i:i+C].float().cumsum(1) * 2.0 for i in range(0, T, C)], 1)
    tri = chunk_local_cumsum(s, chunk_size=C, scale=2.0, min_value=-30.0)
    assert torch.isfinite(tri).all()
    assert_close('local_cumsum_min_value', ref, tri, 1e-5)
    # values at or above the floor are unchanged, up to compiler rounding (~1 ULP on Ascend A5)
    s = torch.randn(shape).to(device)
    ref = chunk_local_cumsum(s, chunk_size=C)
    tri = chunk_local_cumsum(s, chunk_size=C, min_value=-1e4)
    assert_close('local_cumsum_no_op_floor', ref, tri, 1e-6)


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

    ref = torch.cat([
        torch.cat([reversed_cumsum(s[:, i:min(end, i+C), :].float(), 1) for i in range(start, end, C)], 1)
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=False)
    ], 1)
    tri = chunk_local_cumsum(s, chunk_size=C, reverse=True, cu_seqlens=cu_seqlens)
    assert_close('local_reversed_cumsum', ref, tri, 1e-3)

    s = torch.randn(1, T, H, D, dtype=dtype).to(device)
    ref = torch.cat([
        torch.cat([s[:, i:min(end, i+C), :].float().cumsum(1) for i in range(start, end, C)], 1)
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=False)
    ], 1)
    tri = chunk_local_cumsum(s, chunk_size=C, cu_seqlens=cu_seqlens)
    assert_close('local_cumsum', ref, tri, 1e-3)

    ref = torch.cat([
        torch.cat([reversed_cumsum(s[:, i:min(end, i+C), :].float(), 1) for i in range(start, end, C)], 1)
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=False)
    ], 1)
    tri = chunk_local_cumsum(s, chunk_size=C, reverse=True, cu_seqlens=cu_seqlens)
    assert_close('local_reversed_cumsum', ref, tri, 1e-3)


@pytest.mark.parametrize('vector', [False, True], ids=['scalar', 'vector'])
def test_local_cumsum_public_helpers_noncontiguous(vector: bool):
    """The exported local-cumsum helpers must accept non-contiguous views."""
    torch.manual_seed(42)
    B, T, H, T_pad, H_pad = 2, 32, 8, 48, 16
    if vector:
        clean = torch.randn(B, T, H, 8, device=device, dtype=torch.float32)
        buf = torch.full((B, T_pad, H_pad, 8), -9999.0, device=device, dtype=torch.float32)
        buf[:, :T, :H] = clean
        view = buf[:, :T, :H]
        helper = chunk_local_cumsum_vector
    else:
        clean = torch.randn(B, T, H, device=device, dtype=torch.float32)
        buf = torch.full((B, T_pad, H_pad), -9999.0, device=device, dtype=torch.float32)
        buf[:, :T, :H] = clean
        view = buf[:, :T, :H]
        helper = chunk_local_cumsum_scalar
    assert not view.is_contiguous()
    ref = chunk_local_cumsum(clean, chunk_size=16)
    out = helper(view, chunk_size=16)
    assert out.is_contiguous()
    assert_close('local_cumsum_noncontiguous', ref, out, 1e-3)


@pytest.mark.parametrize('reverse', [False, True])
def test_local_cumsum_large_bh(reverse: bool):
    torch.manual_seed(42)
    B, T, H, C, D = 2048, 32, 32, 16, 33
    s = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    tri = chunk_local_cumsum(s, chunk_size=C, reverse=reverse, output_dtype=torch.float32)

    idx = [0, B - 1]
    s_edge = s[idx].float()
    if reverse:
        ref = torch.cat([reversed_cumsum(s_edge[:, i:i+C], 1) for i in range(0, T, C)], 1)
    else:
        ref = torch.cat([s_edge[:, i:i+C].cumsum(1) for i in range(0, T, C)], 1)
    assert_close('local_vector_cumsum_large_bh', ref, tri[idx], 1e-3)
