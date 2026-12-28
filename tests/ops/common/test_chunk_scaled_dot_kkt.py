# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.utils import assert_close, device


def ref_chunk_scaled_dot_kkt_fwd(
    k: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    B, T, H, K = k.shape
    HV = beta.shape[2]
    k_rep = k.float().repeat_interleave(HV // H, dim=2)
    beta_f = beta.float()
    g_f = g.float() if g is not None else None
    out = torch.zeros((B, T, HV, chunk_size), device=k.device, dtype=torch.float32)

    if cu_seqlens is None:
        ranges = [(b, 0, T) for b in range(B)]
    else:
        cu_list = cu_seqlens.tolist()
        ranges = [(0, cu_list[i], cu_list[i + 1]) for i in range(len(cu_list) - 1)]

    for b, bos, eos in ranges:
        for start in range(bos, eos, chunk_size):
            end = min(start + chunk_size, eos)
            n = end - start
            # [HV, n, K]
            k_c = k_rep[b, start:end].transpose(0, 1)
            # [HV, n, n]
            a_c = torch.matmul(k_c, k_c.transpose(-1, -2))
            if g_f is not None:
                g_c = g_f[b, start:end].transpose(0, 1)
                a_c = a_c * torch.exp2(g_c[:, :, None] - g_c[:, None, :])
            beta_c = beta_f[b, start:end].transpose(0, 1)
            a_c = a_c * beta_c[:, :, None]
            mask = torch.tril(torch.ones((n, n), device=k.device, dtype=torch.bool), diagonal=-1)
            a_c = a_c.masked_fill(~mask[None, :, :], 0.0)
            out[b, start:end, :, :n] = a_c.transpose(0, 1)
    return out


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'chunk_size', 'use_g', 'seqlens'),
    [
        pytest.param(1, 64, 2, 2, 64, 64, False, None, id='dense-strided-k-beta'),
        pytest.param(2, 80, 2, 4, 64, 64, True, None, id='dense-gva-strided-k-beta-g'),
        pytest.param(1, 96, 2, 2, 64, 64, True, [0, 35, 96], id='varlen-strided-k-beta-g-cu'),
    ],
)
def test_chunk_scaled_dot_kkt_fwd_non_contiguous(B, T, H, HV, K, chunk_size, use_g, seqlens):
    torch.manual_seed(42)
    k_buf = torch.randn((B, T, H, K * 2), device=device, dtype=torch.float32)
    beta_buf = torch.rand((B, T, HV * 2), device=device, dtype=torch.float32)
    k = k_buf[..., ::2]
    beta = beta_buf[..., ::2]
    assert not k.is_contiguous()
    assert not beta.is_contiguous()

    g = None
    if use_g:
        g_buf = -torch.rand((B, T, HV * 2), device=device, dtype=torch.float32) * 0.25
        g = g_buf[..., ::2]
        assert not g.is_contiguous()

    cu_seqlens = None
    if seqlens is not None:
        cu_buf = torch.full((len(seqlens) * 2,), 999, device=device, dtype=torch.int32)
        cu_buf[::2] = torch.tensor(seqlens, device=device, dtype=torch.int32)
        cu_seqlens = cu_buf[::2]
        assert not cu_seqlens.is_contiguous()

    out_noncontig = chunk_scaled_dot_kkt_fwd(
        k=k,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        output_dtype=torch.float32,
    )
    out_contig = chunk_scaled_dot_kkt_fwd(
        k=k.contiguous(),
        g=g.contiguous() if g is not None else None,
        beta=beta.contiguous(),
        cu_seqlens=cu_seqlens.contiguous() if cu_seqlens is not None else None,
        chunk_size=chunk_size,
        output_dtype=torch.float32,
    )
    ref = ref_chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    assert_close('A', ref, out_noncontig, 0.005)
    torch.testing.assert_close(out_noncontig, out_contig, rtol=0, atol=0)
