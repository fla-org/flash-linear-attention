# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import importlib
import os

import pytest
import torch
import torch.nn.functional as F

from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.utils.solve_tril import solve_tril
from fla.utils import IS_NVIDIA_BLACKWELL, assert_close, device, device_platform


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'chunk_size'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-chunk_size{}".format(*test))
        for test in [
            (1, 63, 1, 16),
            (2, 500, 4, 32),
            (2, 1000, 5, 64),
            (3, 1024, 6, 64),
            (4, 2048, 8, 64),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Pytorch Failure',
)
def test_solve_tril(B, T, H, chunk_size):
    # do not randomly initialize A otherwise the inverse is not stable
    k = F.normalize(torch.randn((B, H, T, 64), dtype=torch.float32, device=device), dim=-1)
    # Pad the second-to-last dimension (T) to be a multiple of chunk_size
    padding_size = (chunk_size - T % chunk_size) % chunk_size
    k_padded = F.pad(k, (0, 0, 0, padding_size, 0, 0, 0, 0))
    k_padded = k_padded.reshape(B, H, -1, chunk_size, 64)
    A = (k_padded @ k_padded.transpose(-1, -2)).tril(-1)

    ref = torch.inverse(A + torch.eye(A.shape[-1], device=A.device)[None, None, None, ...])
    ref = ref.reshape(B, H, -1, chunk_size)[:, :, :T, :]

    tri = solve_tril(A.reshape(B, H, -1, chunk_size)[:, :, :T, :].transpose(1, 2)).transpose(1, 2)

    assert_close('solve_tril', ref, tri, 0.0001)


@pytest.mark.parametrize(
    ('H', 'D', 'chunk_size', 'cu_seqlens'),
    [
        pytest.param(*test, id="H{}-D{}-chunk_size{}-cu_seqlens{}".format(*test))
        for test in [
            (4, 64, 16, [0, 15]),
            (4, 64, 32, [0, 256, 500, 1000]),
            (4, 100, 64, [0, 15, 100, 300, 1200, 2000]),
            (4, 64, 16, [0, 1, 100, 300, 1200, 2048]),
            (4, 128, 32, [0, 200, 512, 1200, 2048]),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Pytorch Failure',
)
@pytest.mark.smoke
def test_solve_tril_varlen(
    H: int,
    D: int,
    chunk_size: int,
    cu_seqlens: list[int],
):
    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
    # Construct the input. otherwise inverse's condition number might be too large to measure the error
    k = F.normalize(torch.randn((1, T, H, D), dtype=torch.bfloat16, device=device), dim=-1)
    beta = torch.randn((1, T, H), dtype=torch.bfloat16, device=device).sigmoid()
    A = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, cu_seqlens=cu_seqlens, chunk_size=chunk_size)

    ref = torch.zeros_like(A)
    for i in range(len(cu_seqlens) - 1):
        for j in range(cu_seqlens[i], cu_seqlens[i+1], chunk_size):
            actual_size = min(chunk_size, cu_seqlens[i+1] - j)
            ref[:, j:j+actual_size, :, :actual_size] = torch.inverse(
                A[:, j:j+actual_size, :, :actual_size].transpose(1, 2) +
                torch.eye(actual_size, device=A.device, dtype=A.dtype)[None, None, ...],
            ).transpose(1, 2)

    tri = solve_tril(A, cu_seqlens=cu_seqlens)
    assert_close('solve_tril_varlen', ref, tri, 0.0001)


@pytest.mark.skipif(not IS_NVIDIA_BLACKWELL, reason="large-offset repro requires a Blackwell/B200-class CUDA GPU")
def test_solve_tril_large_batch_offsets():
    torch.manual_seed(42)
    B, T, H, BT = 256, 16384, 12, 64
    A = torch.randn(B, T, H, BT, device=device, dtype=torch.bfloat16) * 0.01
    offsets = torch.arange(T, device=device) % BT
    cols = torch.arange(BT, device=device)
    A.masked_fill_(offsets[None, :, None, None] <= cols[None, None, None, :], 0)

    tri = solve_tril(A, output_dtype=torch.bfloat16)
    ref = torch.cat(
        [solve_tril(A[start:start + 128], output_dtype=torch.bfloat16) for start in range(0, B, 128)],
        dim=0,
    )
    assert_close('solve_tril', ref, tri, 0.0)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'chunk_size', 'dot_precision', 'use_rdouble'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-chunk_size{}-{}-rdb{}".format(*test))
        for test in [
            (1, 63, 2, 16, 'ieee', True),
            (2, 500, 4, 32, 'tf32x3', None),
            (2, 1000, 4, 64, 'tf32x3', None),
            (2, 1000, 4, 64, 'bf16x3', None),
            (2, 500, 4, 64, 'tf32', None),
            (2, 500, 4, 64, 'tf32x3', False),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Pytorch Failure',
)
def test_solve_tril_options(
    B: int,
    T: int,
    H: int,
    chunk_size: int,
    dot_precision: str,
    use_rdouble: bool | None,
):
    torch.manual_seed(42)
    k = F.normalize(torch.randn((B, H, T, 64), dtype=torch.float32, device=device), dim=-1)
    padding_size = (chunk_size - T % chunk_size) % chunk_size
    k_padded = F.pad(k, (0, 0, 0, padding_size, 0, 0, 0, 0)).reshape(B, H, -1, chunk_size, 64)
    A = (k_padded @ k_padded.transpose(-1, -2)).tril(-1)

    ref = torch.inverse(A + torch.eye(A.shape[-1], device=A.device)[None, None, None, ...])
    ref = ref.reshape(B, H, -1, chunk_size)[:, :, :T, :]

    tri = solve_tril(
        A.reshape(B, H, -1, chunk_size)[:, :, :T, :].transpose(1, 2),
        dot_precision=dot_precision,
        use_rdouble=use_rdouble,
    ).transpose(1, 2)

    tol = 0.002 if dot_precision == 'tf32' else 0.0001
    assert_close(f'solve_tril_{dot_precision}', ref, tri, tol)


@pytest.mark.parametrize(
    ('H', 'D', 'chunk_size', 'cu_seqlens', 'dot_precision', 'use_rdouble'),
    [
        pytest.param(*test, id="H{}-D{}-chunk_size{}-cu_seqlens{}-{}-rdb{}".format(*test))
        for test in [
            (4, 64, 16, [0, 15], 'ieee', True),
            (4, 64, 32, [0, 256, 500], 'bf16x3', None),
            (4, 100, 64, [0, 15, 100, 300, 1200], 'tf32x3', None),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set',
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Pytorch Failure',
)
def test_solve_tril_varlen_options(
    H: int,
    D: int,
    chunk_size: int,
    cu_seqlens: list[int],
    dot_precision: str,
    use_rdouble: bool | None,
):
    torch.manual_seed(42)
    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
    k = F.normalize(torch.randn((1, T, H, D), dtype=torch.bfloat16, device=device), dim=-1)
    beta = torch.randn((1, T, H), dtype=torch.bfloat16, device=device).sigmoid()
    A = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, cu_seqlens=cu_seqlens, chunk_size=chunk_size)

    ref = torch.zeros_like(A)
    for i in range(len(cu_seqlens) - 1):
        for j in range(cu_seqlens[i], cu_seqlens[i + 1], chunk_size):
            actual_size = min(chunk_size, cu_seqlens[i + 1] - j)
            ref[:, j:j + actual_size, :, :actual_size] = torch.inverse(
                A[:, j:j + actual_size, :, :actual_size].transpose(1, 2) +
                torch.eye(actual_size, device=A.device, dtype=A.dtype)[None, None, ...],
            ).transpose(1, 2)

    tri = solve_tril(A, cu_seqlens=cu_seqlens, dot_precision=dot_precision, use_rdouble=use_rdouble)
    assert_close(f'solve_tril_varlen_{dot_precision}', ref, tri, 0.0001)


@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Pytorch Failure',
)
def test_solve_tril_rdouble_correlated_beta2():
    """Correlated keys with beta=2 remain accurate under recursive block doubling."""
    torch.manual_seed(42)
    B, T, H, chunk_size = 2, 150, 4, 64
    base = F.normalize(torch.randn((B, H, 1, 64), dtype=torch.float32, device=device), dim=-1)
    k = F.normalize(base + 0.15 * torch.randn((B, H, T, 64), dtype=torch.float32, device=device), dim=-1)
    padding_size = (chunk_size - T % chunk_size) % chunk_size
    k_padded = F.pad(k, (0, 0, 0, padding_size, 0, 0, 0, 0)).reshape(B, H, -1, chunk_size, 64)
    A = (2.0 * (k_padded @ k_padded.transpose(-1, -2))).tril(-1)

    ref = torch.inverse(A + torch.eye(chunk_size, device=A.device)[None, None, None, ...])
    ref = ref.reshape(B, H, -1, chunk_size)[:, :, :T, :]
    A_in = A.reshape(B, H, -1, chunk_size)[:, :, :T, :].transpose(1, 2)

    for dot_precision in ('ieee', 'tf32x3'):
        tri = solve_tril(A_in, dot_precision=dot_precision, use_rdouble=True).transpose(1, 2)
        assert_close(f'solve_tril_correlated_{dot_precision}', ref, tri, 0.0001)


def test_solve_tril_precision_validation(monkeypatch):
    solve_tril_mod = importlib.import_module('fla.ops.utils.solve_tril')

    with pytest.raises(ValueError, match='dot_precision'):
        solve_tril_mod._resolve_dot_precision('invalid')
    with pytest.raises(ValueError, match='dot_precision'):
        solve_tril(torch.zeros((1, 16, 1, 16), device=device), dot_precision='invalid')

    monkeypatch.setattr(solve_tril_mod, 'IS_TF32_SUPPORTED', False)
    assert solve_tril_mod._resolve_dot_precision('tf32') == 'ieee'
    assert solve_tril_mod._resolve_dot_precision('tf32x3') == 'ieee'

    monkeypatch.setattr(solve_tril_mod, 'TRITON_ABOVE_3_6_0', False)
    assert solve_tril_mod._resolve_dot_precision('bf16x3') == 'ieee'

    monkeypatch.setattr(solve_tril_mod, 'TRITON_ABOVE_3_6_0', True)
    monkeypatch.setattr(solve_tril_mod, 'IS_NPU', True)
    assert solve_tril_mod._resolve_dot_precision('bf16x3') == 'ieee'

    monkeypatch.setattr(solve_tril_mod, 'FLA_TRIL_PRECISION', 'ieee')
    assert solve_tril_mod._resolve_dot_precision(None) == 'ieee'

    configs = solve_tril_mod.merge_16x16_to_64x64_inverse_kernel.fn.configs
    pruned_rdb = solve_tril_mod._prune_solve_tril_configs(configs, {}, USE_RDOUBLE=True)
    assert len(pruned_rdb) == 3
    assert all(c.num_stages == 2 and c.num_warps <= 4 for c in pruned_rdb)
    assert solve_tril_mod._prune_solve_tril_configs(configs, {}, USE_RDOUBLE=False) == configs
