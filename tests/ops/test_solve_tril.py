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

from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.utils.solve_tril import solve_tril
from fla.utils import IS_NPU, IS_NVIDIA_BLACKWELL, assert_close, device, device_platform


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'chunk_size', 'dot_precision', 'method', 'output_dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-chunk_size{}-dot_precision{}-method{}-{}".format(*test))
        for test in [
            (1, 63, 1, 16, None, None, torch.float32),
            (2, 500, 4, 32, None, None, torch.float32),
            (2, 1000, 5, 64, None, None, torch.float32),
            (4, 2048, 8, 64, None, None, torch.float32),
            (1, 63, 2, 16, 'ieee', 'recursive_doubling', torch.float32),
            (2, 500, 4, 32, 'tf32x3', None, torch.float32),
            (2, 1000, 4, 64, 'tf32x3', None, torch.float32),
            (2, 1000, 4, 64, 'bf16x3', None, torch.float32),
            (2, 500, 4, 64, 'tf32', None, torch.float32),
            (1, 384, 24, 64, None, None, torch.bfloat16),
            (1, 49152, 64, 64, None, None, torch.bfloat16),
            (1, 1025, 4, 16, None, None, torch.float32),
            (1, 1025, 8, 64, None, None, torch.bfloat16),
            (2, 65, 3, 64, None, None, torch.float32),
            (2, 4097, 5, 64, None, None, torch.float32),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Pytorch Failure',
)
def test_solve_tril(
    B: int,
    T: int,
    H: int,
    chunk_size: int,
    dot_precision: str | None,
    method: str | None,
    output_dtype: torch.dtype,
):
    torch.manual_seed(42)
    # do not randomly initialize A otherwise the inverse is not stable
    k = F.normalize(torch.randn((B, H, T, 64), dtype=torch.float32, device=device), dim=-1)
    padding_size = (chunk_size - T % chunk_size) % chunk_size
    k_padded = F.pad(k, (0, 0, 0, padding_size, 0, 0, 0, 0))
    k_padded = k_padded.reshape(B, H, -1, chunk_size, 64)
    A = (k_padded @ k_padded.transpose(-1, -2)).tril(-1)

    ref = torch.inverse(A + torch.eye(A.shape[-1], device=A.device)[None, None, None, ...])
    ref = ref.reshape(B, H, -1, chunk_size)[:, :, :T, :]

    tri = solve_tril(
        A.reshape(B, H, -1, chunk_size)[:, :, :T, :].transpose(1, 2),
        output_dtype=output_dtype,
        dot_precision=dot_precision,
        method=method,
    ).transpose(1, 2)

    assert tri.dtype == output_dtype
    tol = 0.002 if dot_precision == 'tf32' else 0.0001
    assert_close('solve_tril', ref.to(output_dtype), tri, tol)


@pytest.mark.parametrize(
    ('H', 'D', 'chunk_size', 'cu_seqlens', 'dot_precision', 'method'),
    [
        pytest.param(*test, id="H{}-D{}-chunk_size{}-cu_seqlens{}-dot_precision{}-method{}".format(*test))
        for test in [
            (4, 64, 16, [0, 15], None, None),
            (4, 64, 32, [0, 256, 500, 1000], None, None),
            (4, 100, 64, [0, 15, 100, 300, 1200, 2000], None, None),
            (4, 64, 16, [0, 1, 100, 300, 1200, 2048], 'ieee', 'recursive_doubling'),
            (4, 128, 32, [0, 200, 512, 1200, 2048], 'bf16x3', None),
            (4, 100, 64, [0, 15, 100, 300, 1200, 2000], 'tf32x3', None),
            (1, 64, 64, [0, 63, 129], None, None),
            (4, 64, 64, [i * 129 for i in range(17)], None, None),
            (17, 64, 64, [0, 2049, 4098], None, None),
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
    dot_precision: str | None,
    method: str | None,
):
    torch.manual_seed(42)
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

    tri = solve_tril(A, cu_seqlens=cu_seqlens, dot_precision=dot_precision, method=method)
    assert_close('solve_tril_varlen', ref, tri, 0.0001)


@pytest.mark.parametrize(
    ('case', 'dot_precision', 'method'),
    [
        pytest.param(*test)
        for test in [
            ('rank1_beta2', 'tf32x3', 'recursive_doubling'),
            ('lowrank_beta2', 'ieee', 'recursive_doubling'),
            ('bidiag', 'bf16x3', 'recursive_doubling'),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Pytorch Failure',
)
def test_solve_tril_ill_conditioned(
    case: str,
    dot_precision: str,
    method: str,
):
    torch.manual_seed(42)
    B, T, H, chunk_size = 2, 150, 4, 64
    padding_size = (chunk_size - T % chunk_size) % chunk_size
    NT = (T + padding_size) // chunk_size

    if case == 'rank1_beta2':
        A = torch.full((B, H, NT, chunk_size, chunk_size), 2.0, dtype=torch.float32, device=device).tril(-1)
    elif case == 'lowrank_beta2':
        k = F.normalize(torch.randn((B, H, T, 4), dtype=torch.float32, device=device), dim=-1)
        k_padded = F.pad(k, (0, 0, 0, padding_size)).reshape(B, H, NT, chunk_size, 4)
        A = (2.0 * (k_padded @ k_padded.transpose(-1, -2))).tril(-1)
    elif case == 'bidiag':
        idx = torch.arange(chunk_size, device=device)
        A = torch.zeros((B, H, NT, chunk_size, chunk_size), dtype=torch.float32, device=device)
        A[..., idx[1:], idx[:-1]] = 1.15

    # aclnnEye rejects FP64 output on Ascend.
    A_ref = A.cpu() if IS_NPU else A
    eye = torch.eye(chunk_size, dtype=torch.float64, device=A_ref.device)
    ref = torch.inverse(A_ref.double() + eye).float().reshape(B, H, -1, chunk_size)
    ref = ref[:, :, :T, :].to(A.device)
    tri = solve_tril(
        A.reshape(B, H, -1, chunk_size)[:, :, :T, :].transpose(1, 2),
        dot_precision=dot_precision,
        method=method,
    ).transpose(1, 2)
    assert_close(f'solve_tril_{case}', ref, tri, 0.0001)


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
