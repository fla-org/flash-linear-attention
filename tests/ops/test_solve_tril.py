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
from fla.utils import IS_NPU, IS_NVIDIA_BLACKWELL, assert_close, device, device_platform


def _make_dense_tril(
    B: int,
    T: int,
    H: int,
    chunk_size: int,
    *,
    correlated: bool = False,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # normalized keys keep (I + A) well-conditioned so inversion error is measurable
    if correlated:
        base = F.normalize(torch.randn((B, H, 1, 64), dtype=torch.float32, device=device), dim=-1)
        k = F.normalize(base + 0.15 * torch.randn((B, H, T, 64), dtype=torch.float32, device=device), dim=-1)
    else:
        k = F.normalize(torch.randn((B, H, T, 64), dtype=torch.float32, device=device), dim=-1)
    padding_size = (chunk_size - T % chunk_size) % chunk_size
    k_padded = F.pad(k, (0, 0, 0, padding_size, 0, 0, 0, 0)).reshape(B, H, -1, chunk_size, 64)
    A = (beta * (k_padded @ k_padded.transpose(-1, -2))).tril(-1)
    ref = torch.inverse(A + torch.eye(chunk_size, device=A.device)[None, None, None, ...])
    A_in = A.reshape(B, H, -1, chunk_size)[:, :, :T, :].transpose(1, 2).contiguous()
    ref = ref.reshape(B, H, -1, chunk_size)[:, :, :T, :].transpose(1, 2).contiguous()
    return A_in, ref


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'chunk_size', 'dot_precision', 'method'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-chunk_size{}-{}-{}".format(*test))
        for test in [
            (1, 63, 1, 16, None, None),
            (2, 500, 4, 32, None, None),
            (2, 1000, 5, 64, None, None),
            (3, 1024, 6, 64, None, None),
            (4, 2048, 8, 64, None, None),
            (1, 63, 2, 16, 'ieee', 'recursive_doubling'),
            (2, 500, 4, 32, 'tf32x3', None),
            (2, 1000, 4, 64, 'tf32x3', None),
            (2, 1000, 4, 64, 'bf16x3', None),
            (2, 500, 4, 64, 'tf32', None),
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
):
    torch.manual_seed(42)
    A, ref = _make_dense_tril(B, T, H, chunk_size)
    tri = solve_tril(A, dot_precision=dot_precision, method=method)
    tol = 0.002 if dot_precision == 'tf32' else 0.0001
    assert_close('solve_tril', ref, tri, tol)


@pytest.mark.parametrize(
    ('H', 'D', 'chunk_size', 'cu_seqlens', 'dot_precision', 'method'),
    [
        pytest.param(*test, id="H{}-D{}-chunk_size{}-cu_seqlens{}-{}-{}".format(*test))
        for test in [
            (4, 64, 16, [0, 15], None, None),
            (4, 64, 32, [0, 256, 500, 1000], None, None),
            (4, 100, 64, [0, 15, 100, 300, 1200, 2000], None, None),
            (4, 64, 16, [0, 1, 100, 300, 1200, 2048], None, None),
            (4, 128, 32, [0, 200, 512, 1200, 2048], None, None),
            (4, 64, 16, [0, 15], 'ieee', 'recursive_doubling'),
            (4, 64, 32, [0, 256, 500], 'bf16x3', None),
            (4, 100, 64, [0, 15, 100, 300, 1200], 'tf32x3', None),
            (4, 64, 64, [0, 15, 100, 300], 'tf32x3', 'forward_substitution'),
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

    tri = solve_tril(A, cu_seqlens=cu_seqlens, dot_precision=dot_precision, method=method)
    assert_close('solve_tril_varlen', ref, tri, 0.0001)


@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Pytorch Failure',
)
def test_solve_tril_correlated_beta2():
    """Correlated keys with beta=2 remain accurate under recursive block doubling."""
    torch.manual_seed(42)
    A, ref = _make_dense_tril(2, 150, 4, 64, correlated=True, beta=2.0)
    for dot_precision in ('ieee', 'tf32x3'):
        tri = solve_tril(A, dot_precision=dot_precision, method='recursive_doubling')
        assert_close(f'solve_tril_correlated_{dot_precision}', ref, tri, 0.0001)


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


def test_solve_tril_option_validation(monkeypatch):
    solve_tril_mod = importlib.import_module('fla.ops.utils.solve_tril')
    A = torch.zeros((1, 16, 1, 16), device=device)

    with pytest.raises(ValueError, match='dot_precision'):
        solve_tril(A, dot_precision='invalid')
    with pytest.raises(ValueError, match='method'):
        solve_tril(A, method='invalid')

    configs = solve_tril_mod.merge_16x16_to_64x64_inverse_kernel.fn.configs
    pruned = solve_tril_mod._prune_solve_tril_configs(configs, {}, METHOD='recursive_doubling')
    assert len(pruned) == 3
    assert all(c.num_stages == 2 and c.num_warps <= 4 for c in pruned)
    assert solve_tril_mod._prune_solve_tril_configs(configs, {}, METHOD='forward_substitution') == configs

    if IS_NPU:
        return

    launched: list[tuple[str, str]] = []

    class _SpyKernel:
        def __getitem__(self, grid):
            def _run(**kwargs):
                launched.append((kwargs['DOT_PRECISION'], kwargs['METHOD']))
            return _run

    monkeypatch.setattr(solve_tril_mod, 'solve_tril_16x16_kernel', _SpyKernel())
    monkeypatch.setattr(solve_tril_mod, 'FLA_TRIL_PRECISION', 'ieee')

    solve_tril(A)
    assert launched.pop() == ('ieee', 'forward_substitution')

    monkeypatch.setattr(solve_tril_mod, 'IS_TF32_SUPPORTED', False)
    solve_tril(A, dot_precision='tf32x3')
    assert launched.pop() == ('ieee', 'forward_substitution')
    solve_tril(A, dot_precision='tf32')
    assert launched.pop() == ('ieee', 'forward_substitution')

    monkeypatch.setattr(solve_tril_mod, 'TRITON_ABOVE_3_6_0', False)
    solve_tril(A, dot_precision='bf16x3')
    assert launched.pop() == ('ieee', 'forward_substitution')

    monkeypatch.setattr(solve_tril_mod, 'TRITON_ABOVE_3_6_0', True)
    monkeypatch.setattr(solve_tril_mod, 'IS_NPU', True)
    solve_tril(A, dot_precision='bf16x3')
    assert launched.pop() == ('ieee', 'forward_substitution')

    monkeypatch.setattr(solve_tril_mod, 'IS_TF32_SUPPORTED', True)
    solve_tril(A, dot_precision='tf32x3')
    assert launched.pop() == ('tf32x3', 'recursive_doubling')
    solve_tril(A, dot_precision='tf32x3', method='forward_substitution')
    assert launched.pop() == ('tf32x3', 'forward_substitution')
