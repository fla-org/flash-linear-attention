# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.csr import prepare_block_csr
from fla.utils import device


def ref_block_csr(block_indices, block_counts, cu_seqlens, num_blocks, block_size):
    # reference: same validity, but CSR built with unique() (sorted within each block)
    B, T, H, S = block_indices.shape
    BS = block_size
    dev = block_indices.device
    bi = block_indices
    b = torch.arange(B, device=dev).view(B, 1, 1, 1)
    t = torch.arange(T, device=dev).view(1, T, 1, 1)
    h = torch.arange(H, device=dev).view(1, 1, H, 1)
    slot = torch.arange(S, device=dev).view(1, 1, 1, S)
    quota = block_counts.unsqueeze(-1) if torch.is_tensor(block_counts) else block_counts
    if cu_seqlens is None:
        valid = (bi >= 0) & (bi < num_blocks) & (bi * BS <= t) & (slot < quota)
        b, t, h, bi = (x.expand_as(block_indices)[valid] for x in (b, t, h, bi))
        block_id = (b * H + h) * num_blocks + bi
        q_pos = b * T + t
        n_blocks = B * H * num_blocks
    else:
        lens = cu_seqlens[1:] - cu_seqlens[:-1]
        chunk_offsets = torch.cat([cu_seqlens.new_zeros(1), ((lens + BS - 1) // BS).cumsum(0)])
        seq_1d = torch.searchsorted(cu_seqlens[1:].contiguous(), t.view(-1), right=True)
        t_local = (t.view(-1) - cu_seqlens[seq_1d]).view(1, T, 1, 1)
        seq_blocks = (chunk_offsets[seq_1d + 1] - chunk_offsets[seq_1d]).view(1, T, 1, 1)
        valid = (bi >= 0) & (bi < num_blocks) & (bi < seq_blocks) & (bi * BS <= t_local) & (slot < quota)
        b, t, h, bi = (x.expand_as(block_indices)[valid] for x in (b, t, h, bi))
        seq = torch.searchsorted(cu_seqlens[1:].contiguous(), t, right=True)
        block_id = (chunk_offsets[seq] + bi) * H + h
        q_pos = t
        n_blocks = int(chunk_offsets[-1]) * H
    key = torch.unique(block_id * (B * T) + q_pos)
    csr_indices = (key % (B * T)).to(torch.int32)
    csr_offsets = torch.zeros(n_blocks + 1, dtype=torch.int32, device=dev)
    csr_offsets[1:] = torch.bincount(key // (B * T), minlength=n_blocks).cumsum(0)
    return csr_indices, csr_offsets


def gen_block_indices(B, T, H, S, num_blocks, block_size):
    # distinct, causal block ids per query (mirrors top-k selection); -1 pads short tails
    g = torch.Generator().manual_seed(42)
    bi = torch.full((B, T, H, S), -1, dtype=torch.long)
    for b in range(B):
        for t in range(T):
            hi = min(num_blocks, t // block_size + 1)
            for h in range(H):
                k = min(S, hi)
                if k > 0:
                    bi[b, t, h, :k] = torch.randperm(hi, generator=g)[:k]
    return bi.to(device)


def assert_csr_match(out, ref):
    (qi, qo), (rqi, rqo) = out, ref
    # offsets (per-block counts) must match exactly
    torch.testing.assert_close(qo.long(), rqo.long())
    qi, qo, rqi, rqo = qi.cpu(), qo.cpu(), rqi.cpu(), rqo.cpu()
    # within a block the scatter order is arbitrary, so compare the query sets
    for i in range(qo.numel() - 1):
        got = set(qi[qo[i]:qo[i + 1]].tolist())
        exp = set(rqi[rqo[i]:rqo[i + 1]].tolist())
        assert got == exp, f"block {i}: {got} != {exp}"


def make_block_counts(B, T, H, S, kind):
    if kind == "int":
        return S
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, S + 1, (B, T, H), generator=g).to(device)


@pytest.mark.parametrize("counts_kind", ["int", "tensor"])
@pytest.mark.parametrize(
    ("B", "T", "H", "S", "block_size"),
    [
        (1, 64, 1, 8, 16),
        (2, 100, 2, 4, 16),
        (1, 60, 4, 8, 32),
        (1, 64, 2, 3, 16),
        (2, 100, 2, 6, 16),
        (1, 96, 4, 12, 16),
    ],
)
def test_block_csr(B, T, H, S, block_size, counts_kind):
    num_blocks = (T + block_size - 1) // block_size
    block_indices = gen_block_indices(B, T, H, S, num_blocks, block_size)
    block_counts = make_block_counts(B, T, H, S, counts_kind)
    out = prepare_block_csr(block_indices, block_counts, None, None, num_blocks, block_size)
    ref = ref_block_csr(block_indices, block_counts, None, num_blocks, block_size)
    assert_csr_match(out, ref)


@pytest.mark.parametrize("counts_kind", ["int", "tensor"])
@pytest.mark.parametrize("seqlens", [[15, 49], [30, 1, 33, 64], [100]])
@pytest.mark.parametrize(("H", "S", "block_size"), [(1, 8, 16), (4, 8, 16), (2, 6, 16), (4, 12, 16)])
def test_block_csr_varlen(seqlens, H, S, block_size, counts_kind):
    cu_seqlens = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()], dtype=torch.int32, device=device)
    T = int(cu_seqlens[-1])
    num_blocks = (max(seqlens) + block_size - 1) // block_size
    block_indices = gen_block_indices(1, T, H, S, num_blocks, block_size)
    block_counts = make_block_counts(1, T, H, S, counts_kind)
    chunk_indices = prepare_chunk_indices(cu_seqlens, block_size)
    out = prepare_block_csr(block_indices, block_counts, cu_seqlens, chunk_indices, num_blocks, block_size)
    ref = ref_block_csr(block_indices, block_counts, cu_seqlens, num_blocks, block_size)
    assert_csr_match(out, ref)


@pytest.mark.parametrize(("T", "S"), [(64, 0), (0, 6)])
def test_block_csr_empty(T, S):
    B, H, block_size = 1, 2, 16
    num_blocks = max(1, (T + block_size - 1) // block_size)
    block_indices = torch.empty((B, T, H, S), dtype=torch.long, device=device)
    csr_indices, csr_offsets = prepare_block_csr(block_indices, S, None, None, num_blocks, block_size)
    assert csr_indices.numel() == 0
    assert csr_offsets.shape == (B * H * num_blocks + 1,)
    assert torch.all(csr_offsets == 0)


@pytest.mark.parametrize('seqlens', [[64, 16, 16], [64, 16]])
def test_block_csr_varlen_filters_by_sequence_local_bounds(seqlens):
    """Out-of-sequence block_indices in shorter varlen sequences must not leak or write OOB."""
    BS, H, S = 16, 1, 2
    cu_seqlens = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()], dtype=torch.int32, device=device)
    T = int(cu_seqlens[-1])
    num_blocks = (max(seqlens) + BS - 1) // BS
    block_indices = torch.full((1, T, H, S), -1, dtype=torch.int32, device=device)
    block_indices[0, :, 0, 0] = 0
    # seq 1 starts at global token 64 (local t=0) and has only 1 block (0);
    # b_i=1 (b_i * BS = 16 <= 64) and b_i=2 (b_i * BS = 32 <= 64) pass the global
    # b_i * BS <= o_t and b_i < num_blocks=4 checks, but are invalid locally.
    block_indices[0, 64, 0, 1] = 1 if len(seqlens) == 3 else 2
    chunk_indices = prepare_chunk_indices(cu_seqlens, BS)
    out = prepare_block_csr(block_indices, S, cu_seqlens, chunk_indices, num_blocks, BS)
    ref = ref_block_csr(block_indices, S, cu_seqlens, num_blocks, BS)
    assert_csr_match(out, ref)
    # In particular, query 64 (seq 1) must never leak into seq 2's block 0 (block 5).
    qi, qo = out
    if len(seqlens) == 3:
        assert 64 not in qi[qo[5]:qo[6]].tolist()


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'S', 'block_size', 'seqlens', 'counts_kind'),
    [
        pytest.param(1, 32, 1, 2, 16, None, 'int', id='dense-int-counts'),
        pytest.param(2, 48, 2, 3, 16, None, 'tensor', id='dense-strided-tensor-counts'),
        pytest.param(1, 64, 2, 2, 16, [32, 16, 16], 'tensor', id='varlen-strided-all'),
    ],
)
def test_block_csr_non_contiguous(B, T, H, S, block_size, seqlens, counts_kind):
    if seqlens is None:
        cu_seqlens = None
        chunk_indices = None
        num_blocks = (T + block_size - 1) // block_size
        base_bi = gen_block_indices(B, T, H, S, num_blocks, block_size).to(torch.int32)
    else:
        cu_vals = [0, *torch.tensor(seqlens).cumsum(0).tolist()]
        cu_buf = torch.full((len(cu_vals) * 2,), 999, dtype=torch.int32, device=device)
        cu_buf[::2] = torch.tensor(cu_vals, dtype=torch.int32, device=device)
        cu_seqlens = cu_buf[::2]
        assert not cu_seqlens.is_contiguous()
        chunk_indices = prepare_chunk_indices(cu_seqlens.contiguous(), block_size)
        num_blocks = (max(seqlens) + block_size - 1) // block_size
        base_bi = gen_block_indices(B, T, H, S, num_blocks, block_size).to(torch.int32)

    bi_buf = torch.zeros((B, T, H, S * 2), dtype=torch.int32, device=device)
    bi_buf[..., :S] = base_bi
    block_indices = bi_buf[..., :S]
    assert not block_indices.is_contiguous()

    if counts_kind == 'int':
        block_counts = S
    else:
        counts_buf = torch.zeros((B, T, H * 2), dtype=torch.int32, device=device)
        counts_buf[..., ::2] = make_block_counts(B, T, H, S, 'tensor').to(torch.int32)
        block_counts = counts_buf[..., ::2]
        assert not block_counts.is_contiguous()

    out = prepare_block_csr(block_indices, block_counts, cu_seqlens, chunk_indices, num_blocks, block_size)
    ref = ref_block_csr(block_indices, block_counts, cu_seqlens, num_blocks, block_size)
    assert_csr_match(out, ref)
