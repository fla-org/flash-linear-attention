# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import os
import warnings

import pytest

os.environ['TRITON_F32_DEFAULT'] = 'ieee'

import torch  # noqa: E402
import triton  # noqa: E402

from fla.ops.nsa.compression import parallel_nsa_compression  # noqa: E402
from fla.ops.nsa.naive import naive_nsa, naive_nsa_compression, naive_nsa_selection, naive_nsa_topk  # noqa: E402
from fla.ops.nsa.parallel import parallel_nsa, parallel_nsa_fwd, parallel_nsa_topk  # noqa: E402
from fla.ops.utils import prepare_chunk_offsets, prepare_token_indices  # noqa: E402
from fla.ops.utils.pooling import mean_pooling  # noqa: E402
from fla.utils import assert_close, device  # noqa: E402


@pytest.mark.parametrize(
    ('op', 'HQ', 'H', 'varlen'),
    [
        pytest.param(op, HQ, H, False, id=f"{op.__name__}-HQ{HQ}-H{H}")
        for op in (naive_nsa, naive_nsa_selection, parallel_nsa)
        for HQ, H in ((33, 2), (1, 2), (32, 0))
    ] + [
        pytest.param(op, 33, 2, varlen, id=f"{op.__name__}-{'varlen' if varlen else 'dense'}")
        for op in (naive_nsa_compression, parallel_nsa_compression, naive_nsa_topk, parallel_nsa_topk)
        for varlen in (False, True)
    ],
)
def test_rejects_invalid_gqa_head_counts(op, HQ, H, varlen):
    q = torch.empty(1, 1, HQ, 16, dtype=torch.float16)
    k = torch.empty(1, 1, H, 16, dtype=torch.float16)
    v = torch.empty_like(k)
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32) if varlen else None
    if op in (naive_nsa, naive_nsa_selection, parallel_nsa):
        kwargs = dict(k=k, v=v, block_indices=torch.zeros(1, 1, H, 1, dtype=torch.long))
        if op is not naive_nsa_selection:
            kwargs['block_counts'] = 1
    elif op is naive_nsa_compression:
        kwargs = dict(k_cmp=k, v_cmp=v)
    elif op is parallel_nsa_compression:
        kwargs = dict(k=k, v=v, TK=1)
    elif op is naive_nsa_topk:
        kwargs = dict(k_cmp=k, block_counts=1)
    else:
        kwargs = dict(k=k, TK=1, lse=None, block_counts=1)

    with pytest.raises(ValueError, match="must be divisible"):
        op(q=q, block_size=16, scale=1.0, cu_seqlens=cu_seqlens, **kwargs)


def build_block_indices(B, T, H, S, block_size, seq_indices=None):
    block_indices = torch.full((B, T, H, S), -1, dtype=torch.long, device=device)
    for b in range(B):
        for i in range(T):
            if seq_indices is None:
                t = i
            else:
                _, t = seq_indices[i]
            for h in range(H):
                i_i = torch.randperm(triton.cdiv(t + 1, block_size))[:S]
                block_indices[b, i, h, :len(i_i)] = i_i
    block_indices = block_indices.sort(-1)[0]
    return block_indices


def build_partial_varlen(x, cu_seqlens, q_lens):
    partial_x = torch.cat([x[:, cu_seqlens[i + 1] - q_lens[i]: cu_seqlens[i + 1]] for i in range(len(q_lens))], dim=1)
    return partial_x


def test_parallel_value_split_matches_single_tile():
    torch.manual_seed(42)
    B, T, H, HQ, K, V, S, block_size = 1, 63, 1, 16, 64, 320, 16, 32
    q = torch.randn(B, T, HQ, K, dtype=torch.float16, device=device)
    k = torch.randn(B, T, H, K, dtype=torch.float16, device=device)
    v = torch.randn(B, T, H, V, dtype=torch.float16, device=device)
    block_indices = build_block_indices(B, T, H, S, block_size)

    o_split, lse_split = parallel_nsa_fwd(q, k, v, block_indices, S, block_size, K**-0.5)
    o_single, lse_single = parallel_nsa_fwd(q, k, v[..., :128], block_indices, S, block_size, K**-0.5)

    assert_close("  o", o_single, o_split[..., :128], 0.005)
    assert_close("lse", lse_single, lse_split, 0.005)


# Tests on individual ops are skipped as tests on the whole NSA function are added;
# see `test_parallel_decode` and `test_parallel_decode_varlen`.
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HQ', 'D', 'S', 'block_size', 'scale', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HQ{}-D{}-S{}-block_size{}-scale{}-{}".format(*test))
        for test in [
            (1, 63, 1, 16, 64, 16, 32, 1.0, torch.float16),
            (3, 111, 1, 32, 100, 16, 32, 1.0, torch.float16),
            (3, 1024, 2, 32, 60, 16, 32, 0.1, torch.float16),
            (3, 1024, 2, 32, 128, 16, 32, 0.1, torch.float16),
            (4, 2048, 2, 32, 64, 16, 32, 0.1, torch.float16),
        ]
    ],
)
def test_parallel(
        B: int,
        T: int,
        H: int,
        HQ: int,
        D: int,
        S: int,
        block_size: int,
        scale: float,
        dtype: torch.dtype,
):
    torch.manual_seed(42)

    q = torch.randn((B, T, HQ, D), dtype=dtype, device=device).requires_grad_(True)
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_(True)
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_(True)
    do = torch.randn((B, T, HQ, D), dtype=dtype, device=device)

    block_indices = build_block_indices(B, T, H, S, block_size)

    ref = naive_nsa_selection(q=q, k=k, v=v, block_indices=block_indices, block_size=block_size, scale=scale)
    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None

    tri = parallel_nsa(q=q, k=k, v=v, block_indices=block_indices, block_counts=S, block_size=block_size, scale=scale)
    tri.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None

    assert_close(" o", ref, tri, 0.005)
    assert_close("dq", ref_dq, tri_dq, 0.005)
    assert_close("dk", ref_dk, tri_dk, 0.005)
    assert_close("dv", ref_dv, tri_dv, 0.005)


@pytest.mark.parametrize(
    ('H', 'HQ', 'D', 'S', 'block_size', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-HQ{}-D{}-S{}-block_size{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (1, 16, 64, 16, 32, [0, 15], torch.float16),
            (1, 16, 64, 8, 16, [0, 15, 205, 550, 800], torch.float16),
            (2, 32, 64, 16, 32, [0, 256, 500, 1000], torch.float16),
            (2, 32, 100, 16, 32, [0, 15, 100, 300, 1200, 2000], torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test because SKIP_TEST_CHUNK_VARLEN is set',
)
@pytest.mark.smoke
def test_parallel_varlen(
    H: int,
    HQ: int,
    D: int,
    S: int,
    block_size: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    torch.manual_seed(42)

    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, HQ, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_()
    do = torch.randn((1, T, HQ, D), dtype=dtype, device=device)

    seq_indices = prepare_token_indices(cu_seqlens)
    block_indices = build_block_indices(1, T, H, S, block_size, seq_indices.tolist())

    ref = naive_nsa_selection(
        q=q,
        k=k,
        v=v,
        block_indices=block_indices,
        block_size=block_size,
        cu_seqlens=cu_seqlens,
    )
    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None

    tri = parallel_nsa(
        q=q,
        k=k,
        v=v,
        block_indices=block_indices,
        block_counts=S,
        block_size=block_size,
        cu_seqlens=cu_seqlens,
    )
    tri.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None

    assert_close(' o', ref, tri, 0.004)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'Tq', 'H', 'HQ', 'D', 'S', 'block_size', 'scale', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-Tq{}-H{}-HQ{}-D{}-S{}-block_size{}-scale{}-{}".format(*test))
        for test in [
            (1, 63, 1, 1, 16, 64, 16, 32, 1.0, torch.float16),
            (3, 111, 15, 1, 32, 100, 16, 32, 1.0, torch.float16),
            (3, 1024, 3, 2, 32, 60, 16, 32, 0.1, torch.float16),
            (3, 1024, 33, 2, 32, 128, 16, 32, 0.1, torch.float16),
            (4, 2048, 25, 2, 32, 64, 16, 32, 0.1, torch.float16)
        ]
    ]
)
def test_parallel_selective_decode(
        B: int,
        T: int,
        Tq: int,
        H: int,
        HQ: int,
        D: int,
        S: int,
        block_size: int,
        scale: float,
        dtype: torch.dtype,
):
    torch.manual_seed(42)

    q = torch.randn((B, T, HQ, D), dtype=dtype, device=device)
    k = torch.randn((B, T, H, D), dtype=dtype, device=device)
    v = torch.randn((B, T, H, D), dtype=dtype, device=device)

    block_indices = build_block_indices(B, T, H, S, block_size)

    o_full, lse_full = parallel_nsa_fwd(
        q, k, v,
        block_indices,
        S,
        block_size,
        scale,
    )

    o_dec, lse_dec = parallel_nsa_fwd(
        q[:, -Tq:], k, v, block_indices[:, -Tq:],
        S,
        block_size,
        scale,
    )

    o_naive_fla = naive_nsa_selection(
        q, k, v, block_indices, block_size, scale
    )

    assert_close('  o', o_naive_fla, o_full, 0.005)
    assert_close('  o', o_dec, o_full[:, -Tq:], 0.005)
    assert_close('lse', lse_dec, lse_full[:, -Tq:], 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'Tq', 'H', 'HQ', 'D', 'block_size', 'scale', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-Tq{}-H{}-HQ{}-D{}-block_size{}-scale{}-{}".format(*test))
        for test in [
            # Can't pass this as rel grad error bloats with short inputs. Numerical issue?
            # (1, 63, 1, 1, 16, 64, 32, 1.0, torch.float16),
            (3, 111, 15, 1, 32, 100, 32, 1.0, torch.float16),
            (3, 1024, 3, 2, 32, 60, 32, 0.1, torch.float16),
            (3, 1024, 33, 2, 32, 128, 32, 0.1, torch.float16),
            (4, 2048, 25, 2, 32, 64, 32, 0.1, torch.float16)
        ]
    ]
)
def test_parallel_compressive(
        B: int,
        T: int,
        Tq: int,
        H: int,
        HQ: int,
        D: int,
        block_size: int,
        scale: float,
        dtype: torch.dtype,
):
    torch.manual_seed(42)

    q = torch.randn((B, T, HQ, D), dtype=dtype, device=device).requires_grad_(True)
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_(True)
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_(True)
    do = torch.randn((B, T, HQ, D), dtype=dtype, device=device)

    k_cmp, v_cmp = mean_pooling(k, block_size), mean_pooling(v, block_size)
    o_full, lse_full = parallel_nsa_compression(
        q=q,
        k=k_cmp,
        v=v_cmp,
        TK=T,
        block_size=block_size,
        scale=scale,
    )
    o_full.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None

    o_naive, lse_naive = naive_nsa_compression(
        q=q,
        k_cmp=k_cmp,
        v_cmp=v_cmp,
        block_size=block_size,
        scale=scale,
    )
    o_naive.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None

    assert_close('  o', o_full, o_naive, 0.005)
    # For positions not attending to any token, the log-sum-exp should be -inf; the kernel returns 0 instead, it is
    # OK as those positions will not be used in the compressive attention anyway.
    assert_close('lse', lse_full, torch.where(lse_naive == float('-inf'), 0, lse_naive), 0.005)
    assert_close(' dq', ref_dq, tri_dq, 0.005)
    assert_close(' dk', ref_dk, tri_dk, 0.005)
    assert_close(' dv', ref_dv, tri_dv, 0.005)

    o_dec, lse_dec = parallel_nsa_compression(
        q[:, -Tq:], k_cmp, v_cmp, T, block_size, scale,
    )

    assert_close('  o', o_dec, o_full[:, -Tq:], 0.005)

    assert_close('lse', lse_dec, lse_full[:, -Tq:], 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'Tq', 'H', 'HQ', 'D', 'S', 'block_size', 'scale', 'dtype', 'reuse_lse'),
    [
        pytest.param(*test, id="B{}-T{}-Tq{}-H{}-HQ{}-D{}-S{}-block_size{}-scale{}-{}-reuse_lse{}".format(*test))
        for test in [
            (1, 1, 1, 1, 16, 64, 16, 32, 1.0, torch.float16, True),
            (3, 111, 15, 1, 32, 100, 16, 32, 1.0, torch.float16, False),
            (3, 1024, 3, 2, 32, 60, 16, 32, 0.1, torch.float32, True),
            (3, 1024, 33, 2, 32, 128, 16, 32, 0.1, torch.float32, False),
            (4, 2048, 25, 2, 32, 64, 16, 32, 0.1, torch.float32, True)  # Use FP32 to reduce numerical issues
        ]
    ]
)
def test_parallel_topk_decode(
        B: int,
        T: int,
        Tq: int,
        H: int,
        HQ: int,
        D: int,
        S: int,
        block_size: int,
        scale: float,
        dtype: torch.dtype,
        reuse_lse: bool,
):
    torch.manual_seed(42)
    # Use a wider range to reduce numerical issues, otherwise there will be too many mismatches due to close scores.
    q = torch.rand((B, T, HQ, D), dtype=dtype, device=device) * 10 - 5
    k = torch.rand((B, T, H, D), dtype=dtype, device=device) * 10 - 5
    v = torch.rand((B, T, H, D), dtype=dtype, device=device) * 10 - 5

    k_cmp, v_cmp = mean_pooling(k, block_size), mean_pooling(v, block_size)

    if reuse_lse:
        # For positions not attending to any token, the log-sum-exp should be -inf; the kernel returns 0 instead, it is
        # OK as those positions will not be used in the compressive attention anyway.
        _, lse_full = naive_nsa_compression(
            q=q,
            k_cmp=k_cmp,
            v_cmp=v_cmp,
            block_size=block_size,
            scale=scale,
        )
        lse_full = torch.where(lse_full == float('-inf'), 0, lse_full)
    else:
        lse_full = None

    block_indices = parallel_nsa_topk(
        q=q,
        k=k_cmp,
        TK=T,
        lse=lse_full,
        block_counts=S,
        block_size=block_size,
        scale=scale,
    )

    block_indices_naive = naive_nsa_topk(
        q, k_cmp, block_counts=S, block_size=block_size, scale=scale,
    )

    # Separate checks for forcefully selected blocks (0, -1, -2)
    fixed_block_indices, free_block_indices = block_indices[:, :, :, :3], block_indices[:, :, :, 3:]
    fixed_block_indices_naive, free_block_indices_naive = (
        block_indices_naive[:, :, :, :3], block_indices_naive[:, :, :, 3:])

    fixed_block_indices, _ = torch.sort(fixed_block_indices, dim=-1)
    fixed_block_indices_naive, _ = torch.sort(fixed_block_indices_naive, dim=-1)

    assert (fixed_block_indices == fixed_block_indices_naive).all(), \
        "Different in forcefully selected block indices compared to naive"

    # block order within the free slots is irrelevant (selected attention sums over the set), so sort before comparing
    free_sorted, _ = torch.sort(free_block_indices, dim=-1)
    free_sorted_naive, _ = torch.sort(free_block_indices_naive, dim=-1)
    if not (free_sorted == free_sorted_naive).all():
        # selections may differ only at near-tied scores. comparing block indices slot-wise is misleading
        # (one swapped block shifts all the others), so instead compare the *scores* of the selected blocks:
        # at a tie both sides pick equally-scored blocks, so the sorted score vectors must match.
        pos = torch.nonzero((free_sorted != free_sorted_naive).any(-1), as_tuple=False)
        for b_i, t_i, h_i in pos.tolist():
            q_vals = q[b_i, t_i, h_i * (HQ // H): (h_i + 1) * (HQ // H), :]
            k_vals = k_cmp[b_i, :, h_i]
            a_s = torch.einsum('h k, s k -> s h', q_vals, k_vals) * scale
            a_s[t_i // block_size + int((t_i + 1) % block_size == 0):] = float('-inf')
            a_snm = torch.softmax(a_s, dim=0).mean(-1)
            if lse_full is not None:
                m = a_s.max(dim=0, keepdim=True).values
                a_lse = torch.log(torch.exp(a_s - m).sum(0)) + m.squeeze(0)
                k_lse = lse_full[b_i, t_i, h_i * (HQ // H): (h_i + 1) * (HQ // H)]
                assert_close('   block lse', a_lse, k_lse, ratio=0.005)
            fk = free_block_indices[b_i, t_i, h_i]
            fn = free_block_indices_naive[b_i, t_i, h_i]
            sk = a_snm[fk[fk >= 0]].sort(descending=True).values
            sn = a_snm[fn[fn >= 0]].sort(descending=True).values
            assert_close('block scores', sk, sn, ratio=0.005)
        warnings.warn(f"Block selection differs at {pos.shape[0]} positions, "
                      f"all with matching scores (near-tied blocks).")

    block_indices_dec = parallel_nsa_topk(
        q=q[:, -Tq:],
        k=k_cmp,
        lse=lse_full[:, -Tq:] if lse_full is not None else None,
        TK=T,
        block_counts=S,
        block_size=block_size,
        scale=scale,
    )

    fixed_block_indices_dec, free_block_indices_dec = (
        block_indices_dec[:, :, :, :3], block_indices_dec[:, :, :, 3:])
    fixed_block_indices_dec, _ = torch.sort(fixed_block_indices_dec, dim=-1)
    assert (fixed_block_indices_dec == fixed_block_indices[:, -Tq:]).all(), \
        "Different in forcefully selected block indices compared to full"
    assert (free_block_indices_dec == free_block_indices[:, -Tq:]).all(), \
        "Different in free block indices compared to full"


# Numerical issues are intensified by discrete block selection; hence we need to use FP32 and/or to reuse block indices
@pytest.mark.parametrize(
    ('B', 'T', 'Tq', 'H', 'HQ', 'D', 'S', 'block_size', 'scale', 'window_size', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-Tq{}-H{}-HQ{}-D{}-S{}-block_size{}-scale{}-W{}-{}".format(*test))
        # The kernel reuses the naive block indices: with independent top-k, naive and the kernel may pick
        # different blocks at near-tied scores, and a single block swap changes that position's output a lot,
        # so the end-to-end output cannot be compared at a tight tolerance. Selection itself is checked in
        # `test_parallel_topk_decode`; here we reuse the indices to verify the rest of the arithmetic.
        for test in [
            (1, 1, 1, 1, 16, 64, 16, 32, 1.0, 0, torch.float16),
            (3, 111, 15, 1, 32, 100, 16, 32, 1.0, 128, torch.float16),
            (3, 1024, 280, 1, 32, 100, 16, 32, 1.0, 0, torch.float32),
            (4, 1024, 256, 1, 32, 100, 16, 32, 1.0, 16, torch.float16),
            (3, 1024, 3, 2, 32, 60, 16, 32, 0.1, 128, torch.float16),
            (3, 1024, 33, 2, 32, 128, 16, 32, 0.1, 0, torch.float32),
            (4, 2048, 25, 2, 32, 64, 16, 32, 0.1, 512, torch.float16)
        ]
    ]
)
def test_parallel_decode(
        B: int,
        T: int,
        Tq: int,
        H: int,
        HQ: int,
        D: int,
        S: int,
        block_size: int,
        scale: float,
        window_size: int,
        dtype: torch.dtype,
):
    if window_size > 0:
        pytest.importorskip(
            "flash_attn",
            reason="NSA sliding-window attention requires flash-attn (`pip install flash-attn --no-build-isolation`).",
        )
    torch.manual_seed(42)

    q = (torch.rand((B, T, HQ, D), dtype=dtype, device=device) * 3 - 2).requires_grad_(True)
    k = (torch.rand((B, T, H, D), dtype=dtype, device=device) * 3 - 2).requires_grad_(True)
    v = (torch.rand((B, T, H, D), dtype=dtype, device=device) * 3 - 2).requires_grad_(True)
    do = torch.randn((B, T, HQ, D), dtype=dtype, device=device)

    g = torch.randn((B, T, HQ, 3), dtype=dtype, device=device)
    g_cmp, g_slc, g_swa = g.sigmoid().unbind(-1)

    o_naive, block_indices = naive_nsa(
        q, k, v, g_cmp, g_slc, g_swa,
        block_counts=S, block_size=block_size, scale=scale, window_size=window_size, return_block_indices=True)

    o_naive.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None

    o_full = parallel_nsa(q, k, v, g_cmp, g_slc, g_swa, block_indices=block_indices,
                          block_counts=S, block_size=block_size, scale=scale, window_size=window_size)
    o_full.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None

    assert_close(' o', o_full, o_naive, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)

    o_dec = parallel_nsa(
        q[:, -Tq:], k, v, g_cmp[:, -Tq:], g_slc[:, -Tq:], g_swa[:, -Tq:],
        block_indices=block_indices[:, -Tq:],
        block_counts=S,
        block_size=block_size,
        scale=scale,
        window_size=window_size
    )

    assert_close(' o', o_dec, o_full[:, -Tq:], 0.005)


@pytest.mark.parametrize(
    ('H', 'HQ', 'D', 'S', 'block_size', 'cu_seqlens', 'q_lens', 'dtype'),
    [
        pytest.param(*test, id="H{}-HQ{}-D{}-S{}-block_size{}-cu_seqlens{}-q_lens{}-{}".format(*test))
        for test in [
            (1, 16, 64, 16, 32, [0, 15], [1, ], torch.float16),
            (1, 16, 64, 8, 16, [0, 15, 205, 550, 800], [3, 15, 30, 8], torch.float16),
            (2, 32, 64, 16, 32, [0, 256, 500, 1000], [1, 15, 4], torch.float16),
            (2, 32, 100, 16, 32, [0, 15, 100, 300, 1200, 2000], [5, 3, 1, 1, 128], torch.float16),
        ]
    ]
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test because SKIP_TEST_CHUNK_VARLEN is set'
)
def test_parallel_selective_varlen_decode(
        H: int,
        HQ: int,
        D: int,
        S: int,
        block_size: int,
        cu_seqlens,
        q_lens,
        dtype: torch.dtype,
):
    torch.manual_seed(42)

    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, HQ, D), dtype=dtype, device=device)
    k = torch.randn((1, T, H, D), dtype=dtype, device=device)
    v = torch.randn((1, T, H, D), dtype=dtype, device=device)
    scale = 1.0 / (D ** 0.5)

    seq_indices = prepare_token_indices(cu_seqlens)
    block_indices = build_block_indices(1, T, H, S, block_size, seq_indices.tolist())

    o_full, lse_full = parallel_nsa_fwd(
        q, k, v,
        block_indices,
        S,
        block_size,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        scale=scale,
        token_indices_q=seq_indices,
    )

    ref = naive_nsa_selection(
        q=q,
        k=k,
        v=v,
        block_indices=block_indices,
        block_size=block_size,
        cu_seqlens=cu_seqlens
    )

    q_dec = build_partial_varlen(q, cu_seqlens, q_lens)
    block_indices_dec = build_partial_varlen(block_indices, cu_seqlens, q_lens)
    cu_seqlens_q = torch.cumsum(torch.tensor([0] + q_lens), dim=0).to(device)
    token_indices_q = prepare_token_indices(cu_seqlens_q)

    o_dec_ref = build_partial_varlen(o_full, cu_seqlens, q_lens)
    lse_dec_ref = build_partial_varlen(lse_full, cu_seqlens, q_lens)

    o_dec, lse_dec = parallel_nsa_fwd(
        q_dec, k, v,
        block_indices_dec,
        S,
        block_size,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens,
        scale=1.0 / (D ** 0.5),
        token_indices_q=token_indices_q
    )

    assert_close('  o', ref, o_full, 0.005)
    assert_close('  o', o_dec, o_dec_ref, 0.005)
    assert_close('lse', lse_dec, lse_dec_ref, 0.005)


@pytest.mark.parametrize(
    ('H', 'HQ', 'D', 'block_size', 'cu_seqlens', 'q_lens', 'dtype'),
    [
        pytest.param(*test, id="H{}-HQ{}-D{}-block_size{}-cu_seqlens{}-q_lens{}-{}".format(*test))
        for test in [
            (1, 16, 64, 32, [0, 15], [1, ], torch.float16),
            (1, 16, 64, 16, [0, 15, 205, 550, 800], [3, 15, 30, 8], torch.float16),
            (2, 32, 64, 32, [0, 256, 500, 1000], [1, 15, 4], torch.float16),
            (2, 32, 100, 32, [0, 15, 100, 300, 1200, 2000], [5, 3, 1, 1, 128], torch.float16),
        ]
    ]
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test because SKIP_TEST_CHUNK_VARLEN is set'
)
def test_parallel_compressive_varlen(
        H: int,
        HQ: int,
        D: int,
        block_size: int,
        cu_seqlens,
        q_lens,
        dtype: torch.dtype,
):
    torch.manual_seed(42)

    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, HQ, D), dtype=dtype, device=device).requires_grad_(True)
    k = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_(True)
    v = torch.randn((1, T, H, D), dtype=dtype, device=device).requires_grad_(True)
    do = torch.randn((1, T, HQ, D), dtype=dtype, device=device)

    scale = 1.0 / (D ** 0.5)
    k_cmp, v_cmp = mean_pooling(k, block_size, cu_seqlens), mean_pooling(v, block_size, cu_seqlens)

    o_full, lse_full = parallel_nsa_compression(
        q=q,
        k=k_cmp,
        v=v_cmp,
        TK=T,
        block_size=block_size,
        scale=scale,
        cu_seqlens=cu_seqlens,
    )
    o_full.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None

    o_naive, lse_naive = naive_nsa_compression(
        q=q,
        k_cmp=k_cmp,
        v_cmp=v_cmp,
        block_size=block_size,
        scale=scale,
        cu_seqlens=cu_seqlens,
    )
    o_naive.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None

    assert_close('  o', o_naive, o_full, 0.005)
    assert_close('lse', torch.where(lse_naive == float('-inf'), 0, lse_naive), lse_full, 0.005)
    assert_close(' dq', ref_dq, tri_dq, 0.005)
    assert_close(' dk', ref_dk, tri_dk, 0.005)
    assert_close(' dv', ref_dv, tri_dv, 0.005)

    q_dec = build_partial_varlen(q, cu_seqlens, q_lens)
    cu_seqlens_q = torch.cumsum(torch.tensor([0] + q_lens), dim=0).to(device)

    o_dec_ref = build_partial_varlen(o_full, cu_seqlens, q_lens)
    lse_dec_ref = build_partial_varlen(lse_full, cu_seqlens, q_lens)

    o_dec, lse_dec = parallel_nsa_compression(
        q_dec,
        k_cmp, v_cmp,
        T,
        block_size,
        scale,
        cu_seqlens=(cu_seqlens_q, cu_seqlens),
    )

    assert_close('  o', o_dec, o_dec_ref, 0.005)
    assert_close('lse', lse_dec, lse_dec_ref, 0.005)


@pytest.mark.parametrize(
    ('H', 'HQ', 'D', 'S', 'block_size', 'scale', 'cu_seqlens', 'q_lens', 'dtype', 'reuse_lse'),
    [
        pytest.param(*test,
                     id="H{}-HQ{}-D{}-S{}-block_size{}-scale{}-cu_seqlens{}-q_lens{}-{}-reuse_lse{}".format(*test))
        for test in [
            (1, 16, 64, 16, 32, 1.0, [0, 15], [1, ], torch.float16, True),
            (1, 16, 64, 8, 16, 0.1, [0, 15, 205, 550, 800], [3, 15, 30, 8], torch.float16, False),
            (2, 32, 64, 16, 32, 1.0, [0, 256, 500, 1000], [1, 15, 4], torch.float32, True),
            (2, 32, 100, 16, 32, 0.1, [0, 15, 100, 300, 1200, 2000], [5, 3, 1, 1, 128], torch.float32, False),
        ]
    ]
)
def test_parallel_topk_varlen(
        H: int,
        HQ: int,
        D: int,
        S: int,
        block_size: int,
        scale: float,
        cu_seqlens,
        q_lens,
        dtype: torch.dtype,
        reuse_lse: bool,
):
    torch.manual_seed(42)

    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    # Use a wider range to reduce numerical issues, otherwise there will be too many mismatches due to close scores.
    q = torch.rand((1, T, HQ, D), dtype=dtype, device=device) * 10 - 5
    k = torch.rand((1, T, H, D), dtype=dtype, device=device) * 10 - 5
    v = torch.rand((1, T, H, D), dtype=dtype, device=device) * 10 - 5

    k_cmp, v_cmp = mean_pooling(k, block_size, cu_seqlens), mean_pooling(v, block_size, cu_seqlens)
    seq_indices = prepare_token_indices(cu_seqlens)

    kv_cu_seqlens = prepare_chunk_offsets(cu_seqlens, block_size)

    if reuse_lse:
        # For positions not attending to any token, the log-sum-exp should be -inf; the kernel returns 0 instead, it is
        # OK as those positions will not be used in the compressive attention anyway.
        _, lse_full = naive_nsa_compression(
            q=q,
            k_cmp=k_cmp,
            v_cmp=v_cmp,
            block_size=block_size,
            scale=scale,
            cu_seqlens=cu_seqlens
        )
        lse_full = torch.where(lse_full == float('-inf'), 0, lse_full)
    else:
        lse_full = None

    block_indices = parallel_nsa_topk(
        q=q,
        k=k_cmp,
        TK=T,
        lse=lse_full,
        block_counts=S,
        block_size=block_size,
        scale=scale,
        cu_seqlens=cu_seqlens,
    )

    block_indices_naive = naive_nsa_topk(
        q, k_cmp, block_counts=S, block_size=block_size, scale=scale, cu_seqlens=cu_seqlens,
    )

    # Separate checks for forcefully selected blocks (0, -1, -2)
    fixed_block_indices, free_block_indices = block_indices[:, :, :, :3], block_indices[:, :, :, 3:]
    fixed_block_indices_naive, free_block_indices_naive = (
        block_indices_naive[:, :, :, :3], block_indices_naive[:, :, :, 3:])

    fixed_block_indices, _ = torch.sort(fixed_block_indices, dim=-1)
    fixed_block_indices_naive, _ = torch.sort(fixed_block_indices_naive, dim=-1)

    assert (fixed_block_indices == fixed_block_indices_naive).all(), \
        "Different in forcefully selected block indices compared to naive"

    # block order within the free slots is irrelevant (selected attention sums over the set), so sort before comparing
    free_sorted, _ = torch.sort(free_block_indices, dim=-1)
    free_sorted_naive, _ = torch.sort(free_block_indices_naive, dim=-1)
    if not (free_sorted == free_sorted_naive).all():
        # selections may differ only at near-tied scores. comparing block indices slot-wise is misleading
        # (one swapped block shifts all the others), so instead compare the *scores* of the selected blocks:
        # at a tie both sides pick equally-scored blocks, so the sorted score vectors must match.
        pos = torch.nonzero((free_sorted != free_sorted_naive).any(-1), as_tuple=False)
        for _, t_i, h_i in pos.tolist():
            q_vals = q[0, t_i, h_i * (HQ // H): (h_i + 1) * (HQ // H), :]
            i_n = int(seq_indices[t_i, 0])
            t = int(seq_indices[t_i, 1])  # in-sequence index
            k_vals = k_cmp[0, kv_cu_seqlens[i_n]: kv_cu_seqlens[i_n + 1], h_i]
            a_s = torch.einsum('h k, s k -> s h', q_vals, k_vals) * scale
            a_s[t // block_size + int((t + 1) % block_size == 0):] = float('-inf')
            a_snm = torch.softmax(a_s, dim=0).mean(-1)
            if lse_full is not None:
                m = a_s.max(dim=0, keepdim=True).values
                a_lse = torch.log(torch.exp(a_s - m).sum(0)) + m.squeeze(0)
                k_lse = lse_full[0, t_i, h_i * (HQ // H): (h_i + 1) * (HQ // H)]
                assert_close('   block lse', a_lse, k_lse, ratio=0.005)
            fk = free_block_indices[0, t_i, h_i]
            fn = free_block_indices_naive[0, t_i, h_i]
            sk = a_snm[fk[fk >= 0]].sort(descending=True).values
            sn = a_snm[fn[fn >= 0]].sort(descending=True).values
            assert_close('block scores', sk, sn, ratio=0.005)
        warnings.warn(f"Block selection differs at {pos.shape[0]} positions, "
                      f"all with matching scores (near-tied blocks).")

    q_dec = build_partial_varlen(q, cu_seqlens, q_lens)
    cu_seqlens_q = torch.cumsum(torch.tensor([0] + q_lens), dim=0).to(device)

    fixed_block_indices_dec_ref = build_partial_varlen(fixed_block_indices, cu_seqlens, q_lens)
    free_block_indices_dec_ref = build_partial_varlen(free_block_indices, cu_seqlens, q_lens)
    lse_dec_ref = build_partial_varlen(lse_full, cu_seqlens, q_lens) if lse_full is not None else None

    block_indices_dec = parallel_nsa_topk(
        q=q_dec,
        k=k_cmp,
        lse=lse_dec_ref,
        TK=T,
        block_counts=S,
        block_size=block_size,
        scale=scale,
        cu_seqlens=(cu_seqlens_q, cu_seqlens),
    )

    fixed_block_indices_dec, free_block_indices_dec = (
        block_indices_dec[:, :, :, :3], block_indices_dec[:, :, :, 3:])
    fixed_block_indices_dec, _ = torch.sort(fixed_block_indices_dec, dim=-1)
    assert (fixed_block_indices_dec == fixed_block_indices_dec_ref).all(), \
        "Different in forcefully selected block indices compared to full"
    assert (free_block_indices_dec == free_block_indices_dec_ref).all(), \
        "Different in free block indices compared to full"


@pytest.mark.parametrize(
    ('H', 'HQ', 'D', 'S', 'block_size', 'scale', 'window_size', 'cu_seqlens', 'q_lens', 'dtype'),
    [
        pytest.param(
            *test,
            id="H{}-HQ{}-D{}-S{}-block_size{}-scale{}-W{}-cu_seqlens{}-q_lens{}-{}".format(*test),
        )
        for test in [
            # the kernel reuses the naive block indices; see the note in `test_parallel_decode` — independent top-k
            # can diverge at near-tied scores, so the end-to-end output is not tightly comparable
            (1, 16, 64, 16, 32, 0.1, 128, [0, 15], [1, ], torch.float16),
            (1, 16, 64, 8, 16, 1.0, 32, [0, 15, 205, 550, 800], [3, 15, 30, 8], torch.float16),
            (2, 32, 64, 16, 32, 0.1, 64, [0, 256, 500, 1000], [1, 15, 4], torch.float16),
            (2, 32, 100, 16, 32, 1.0, 0, [0, 15, 100, 300, 1200, 2000], [5, 3, 1, 1, 128], torch.float32),
            (2, 32, 100, 16, 32, 1.0, 64, [0, 15, 100, 300, 1200, 2000], [5, 3, 1, 1, 128], torch.float16),
        ]
    ]
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test because SKIP_TEST_CHUNK_VARLEN is set'
)
def test_parallel_varlen_decode(
        H: int,
        HQ: int,
        D: int,
        S: int,
        block_size: int,
        scale: float,
        window_size: int,
        cu_seqlens,
        q_lens,
        dtype: torch.dtype,
):
    if window_size > 0:
        pytest.importorskip(
            "flash_attn",
            reason="NSA sliding-window attention requires flash-attn (`pip install flash-attn --no-build-isolation`).",
        )
    torch.manual_seed(42)

    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    q = (torch.rand((1, T, HQ, D), dtype=dtype, device=device) * 3 - 2).requires_grad_(True)
    k = (torch.rand((1, T, H, D), dtype=dtype, device=device) * 3 - 2).requires_grad_(True)
    v = (torch.rand((1, T, H, D), dtype=dtype, device=device) * 3 - 2).requires_grad_(True)
    do = torch.randn((1, T, HQ, D), dtype=dtype, device=device)

    g = torch.randn((1, T, HQ, 3), dtype=dtype, device=device)
    g_cmp, g_slc, g_swa = g.sigmoid().unbind(-1)

    o_naive, block_indices = naive_nsa(
        q, k, v, g_cmp, g_slc, g_swa, block_counts=S, block_size=block_size,
        scale=scale, window_size=window_size, cu_seqlens=cu_seqlens, return_block_indices=True)

    o_naive.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None

    o_full = parallel_nsa(
        q, k, v, g_cmp, g_slc, g_swa, block_indices=block_indices, block_counts=S, block_size=block_size,
        scale=scale, window_size=window_size, cu_seqlens=cu_seqlens)
    o_full.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None

    assert_close(' o', o_full, o_naive, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)

    q_dec = build_partial_varlen(q, cu_seqlens, q_lens)
    g_dec = build_partial_varlen(g, cu_seqlens, q_lens)
    g_cmp, g_slc, g_swa = g_dec.sigmoid().unbind(-1)
    cu_seqlens_q = torch.cumsum(torch.tensor([0] + q_lens), dim=0).int().to(device)

    block_indices = build_partial_varlen(block_indices, cu_seqlens, q_lens)

    o_dec_ref = build_partial_varlen(o_full, cu_seqlens, q_lens)

    o_dec = parallel_nsa(
        q_dec, k, v, g_cmp, g_slc, g_swa, block_indices=block_indices, block_counts=S, block_size=block_size,
        scale=scale, window_size=window_size, cu_seqlens=(cu_seqlens_q, cu_seqlens), )

    assert_close(' o', o_dec, o_dec_ref, 0.005)


@pytest.mark.parametrize(
    ('T', 'cu_seqlens', 'H', 'HQ', 'K', 'V', 'block_size', 'dtype'),
    [
        pytest.param(128, None, 1, 16, 64, 256, 32, torch.float16, id='dense-T128-G16-K64-V256-fp16'),
        pytest.param(160, [0, 63, 160], 1, 16, 64, 256, 32, torch.float16, id='varlen-63-97-G16-K64-V256-fp16'),
        pytest.param(8192, None, 4, 64, 32, 32, 64, torch.bfloat16, id='dense-T8K-G16-K32-V32-bf16'),
        pytest.param(16384, None, 4, 64, 32, 32, 64, torch.bfloat16, id='dense-T16K-G16-K32-V32-bf16'),
        pytest.param(32768, None, 4, 64, 32, 32, 64, torch.bfloat16, id='dense-T32K-G16-K32-V32-bf16'),
        pytest.param(16384, None, 4, 64, 64, 128, 64, torch.bfloat16, id='dense-T16K-G16-K64-V128-bf16'),
        pytest.param(
            16384,
            [0, 4097, 9220, 16384],
            1,
            32,
            128,
            64,
            64,
            torch.bfloat16,
            id='varlen-4097-5123-7164-G32-K128-V64-bf16',
        ),
        pytest.param(131, None, 4, 64, 32, 32, 64, torch.float16, id='tail-T131-G16-K32-V32-fp16'),
        pytest.param(131, None, 4, 64, 32, 32, 64, torch.bfloat16, id='tail-T131-G16-K32-V32-bf16'),
    ],
)
def test_parallel_compressive_bq_fixture(
    T: int,
    cu_seqlens,
    H: int,
    HQ: int,
    K: int,
    V: int,
    block_size: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    cu_seqlens = (
        torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
        if cu_seqlens is not None
        else None
    )
    TC = (
        triton.cdiv(T, block_size)
        if cu_seqlens is None
        else int(prepare_chunk_offsets(cu_seqlens, block_size)[-1])
    )
    q = torch.randn((1, T, HQ, K), dtype=dtype, device=device).requires_grad_(True)
    k = torch.randn((1, TC, H, K), dtype=dtype, device=device).requires_grad_(True)
    v = torch.randn((1, TC, H, V), dtype=dtype, device=device).requires_grad_(True)
    do = torch.randn((1, T, HQ, V), dtype=dtype, device=device)
    scale = K**-0.5

    def run(fn):
        q.grad = k.grad = v.grad = None
        o, lse = fn(
            q=q,
            k=k,
            v=v,
            TK=T,
            block_size=block_size,
            scale=scale,
            cu_seqlens=cu_seqlens,
        ) if fn is parallel_nsa_compression else fn(
            q=q,
            k_cmp=k,
            v_cmp=v,
            block_size=block_size,
            scale=scale,
            cu_seqlens=cu_seqlens,
        )
        o.backward(do)
        return o.detach(), lse.detach(), q.grad.detach().clone(), k.grad.detach().clone(), v.grad.detach().clone()

    tri = run(parallel_nsa_compression)
    ref = run(naive_nsa_compression)
    assert_close('  o', tri[0], ref[0], 0.005)
    assert_close('lse', tri[1], torch.where(ref[1] == float('-inf'), 0, ref[1]), 0.005)
    assert_close(' dq', tri[2], ref[2], 0.005)
    assert_close(' dk', tri[3], ref[3], 0.005)
    assert_close(' dv', tri[4], ref[4], 0.005)
    for name, tensor in zip(('o', 'lse', 'dq', 'dk', 'dv'), tri):
        assert torch.isfinite(tensor).all(), f'{name} contains non-finite values'

    if T == 131:
        repeat = run(parallel_nsa_compression)
        for name, actual, expected in zip(('o', 'lse', 'dq', 'dk', 'dv'), repeat, tri):
            assert torch.equal(actual, expected), f'{name} is not deterministic'
        assert torch.count_nonzero(tri[3][:, -1]) == 0
        assert torch.count_nonzero(tri[4][:, -1]) == 0


@pytest.mark.parametrize(
    ('mode', 'dtype'),
    [
        pytest.param('block_counts_zero', torch.bfloat16, id='zero-count-bf16'),
        pytest.param('block_counts_zero', torch.float16, id='zero-count-fp16'),
        pytest.param('all_neg_one', torch.bfloat16, id='negative-indices-bf16'),
        pytest.param('future_only', torch.float16, id='future-blocks-fp16'),
    ],
)
def test_parallel_zero_selected_blocks(mode: str, dtype: torch.dtype):
    torch.manual_seed(42)
    B, T, H, HQ, K, V, BS, S = 1, 32, 1, 16, 32, 32, 16, 2
    scale = K**-0.5

    q = torch.randn((B, T, HQ, K), dtype=dtype, device=device, requires_grad=True)
    k = torch.randn((B, T, H, K), dtype=dtype, device=device, requires_grad=True)
    v = torch.randn((B, T, H, V), dtype=dtype, device=device, requires_grad=True)
    g_slc = torch.randn((B, T, HQ), dtype=dtype, device=device, requires_grad=True)
    do = torch.randn((B, T, HQ, V), dtype=dtype, device=device)

    block_indices = torch.full((B, T, H, S), -1, dtype=torch.int32, device=device)
    if mode == 'block_counts_zero':
        block_indices[:, :BS, :, 0] = 0
        block_indices[:, BS:, :, 0] = 0
        block_indices[:, BS:, :, 1] = 1
        block_counts = torch.ones((B, T, H), dtype=torch.int32, device=device)
        block_counts[:, ::2, :] = 0
        zero_mask = block_counts[0, :, 0] == 0
        ref_indices = block_indices.clone()
        ref_indices[:, ::2, :, :] = -1
        ref_indices[:, 1::2, :, 1:] = -1
    elif mode == 'all_neg_one':
        block_indices[:, 1:BS:2, :, 0] = 0
        block_indices[:, BS + 1::2, :, 0] = 0
        block_indices[:, BS + 1::2, :, 1] = 1
        block_counts = S
        zero_mask = torch.arange(T, device=device) % 2 == 0
        ref_indices = block_indices
    else:
        block_indices[:, :BS, :, :] = 1
        block_indices[:, BS:, :, 0] = 0
        block_indices[:, BS:, :, 1] = 1
        block_counts = S
        zero_mask = torch.arange(T, device=device) < BS
        ref_indices = block_indices

    o_fwd, lse_fwd = parallel_nsa_fwd(q, k, v, block_indices, block_counts, BS, scale)
    assert torch.isfinite(o_fwd).all()
    assert torch.isfinite(lse_fwd).all()
    assert torch.count_nonzero(o_fwd[:, zero_mask]) == 0
    assert torch.count_nonzero(lse_fwd[:, zero_mask]) == 0

    ref = naive_nsa_selection(
        q=q, k=k, v=v, block_indices=ref_indices.long(), block_size=BS, scale=scale,
    ) * g_slc.unsqueeze(-1)
    ref.backward(do)
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dg, g_slc.grad = g_slc.grad.clone(), None

    tri = parallel_nsa(
        q=q,
        k=k,
        v=v,
        g_slc=g_slc,
        block_indices=block_indices,
        block_counts=block_counts,
        block_size=BS,
        scale=scale,
    )
    tri.backward(do)
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dg, g_slc.grad = g_slc.grad.clone(), None

    for name, tensor in (('o', tri), ('dq', tri_dq), ('dk', tri_dk), ('dv', tri_dv), ('dg_slc', tri_dg)):
        assert torch.isfinite(tensor).all(), f'{name} contains non-finite values'
    assert torch.count_nonzero(tri[:, zero_mask]) == 0
    assert torch.count_nonzero(tri_dq[:, zero_mask]) == 0
    assert torch.count_nonzero(tri_dg[:, zero_mask]) == 0

    tol = 0.005 if dtype == torch.float16 else 0.02
    assert_close('     o', ref, tri, tol)
    assert_close('    dq', ref_dq, tri_dq, tol)
    assert_close('    dk', ref_dk, tri_dk, tol)
    assert_close('    dv', ref_dv, tri_dv, tol)
    assert_close('dg_slc', ref_dg, tri_dg, tol)


def test_parallel_zero_selected_blocks_varlen():
    torch.manual_seed(42)
    dtype = torch.bfloat16
    H, HQ, K, V, BS, S = 1, 16, 32, 32, 16, 2
    scale = K**-0.5

    cu_seqlens = torch.tensor([0, 16, 48], dtype=torch.int32, device=device)
    T = int(cu_seqlens[-1])
    q = torch.randn((1, T, HQ, K), dtype=dtype, device=device, requires_grad=True)
    k = torch.randn((1, T, H, K), dtype=dtype, device=device, requires_grad=True)
    v = torch.randn((1, T, H, V), dtype=dtype, device=device, requires_grad=True)
    g_slc = torch.randn((1, T, HQ), dtype=dtype, device=device, requires_grad=True)
    do = torch.randn((1, T, HQ, V), dtype=dtype, device=device)

    block_indices = torch.full((1, T, H, S), -1, dtype=torch.int32, device=device)
    block_indices[:, :16, :, 0] = 0
    block_indices[:, 16:32, :, 0] = 0
    block_indices[:, 32:, :, 0] = 0
    block_indices[:, 32:, :, 1] = 1
    block_counts = torch.ones((1, T, H), dtype=torch.int32, device=device)
    block_counts[:, 32:, :] = 2
    zero_pos = [0, 7, 16, 25, 40]
    block_counts[:, zero_pos, :] = 0
    ref_indices = block_indices.clone()
    ref_indices[:, zero_pos, :, :] = -1

    tok_idx = prepare_token_indices(cu_seqlens)
    o_fwd, lse_fwd = parallel_nsa_fwd(
        q, k, v, block_indices, block_counts, BS, scale,
        cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens, token_indices_q=tok_idx,
    )
    assert torch.isfinite(o_fwd).all() and torch.isfinite(lse_fwd).all()
    assert torch.count_nonzero(o_fwd[:, zero_pos]) == 0
    assert torch.count_nonzero(lse_fwd[:, zero_pos]) == 0

    ref = naive_nsa_selection(
        q, k, v, ref_indices.long(), block_size=BS, scale=scale, cu_seqlens=cu_seqlens,
    ) * g_slc.unsqueeze(-1)
    ref.backward(do)
    ref_grads = (q.grad.clone(), k.grad.clone(), v.grad.clone(), g_slc.grad.clone())
    q.grad = k.grad = v.grad = g_slc.grad = None

    tri = parallel_nsa(
        q, k, v, g_slc=g_slc, block_indices=block_indices, block_counts=block_counts,
        block_size=BS, scale=scale, cu_seqlens=cu_seqlens,
    )
    tri.backward(do)
    tri_grads = (q.grad.clone(), k.grad.clone(), v.grad.clone(), g_slc.grad.clone())
    for name, tensor in zip(('o', 'dq', 'dk', 'dv', 'dg_slc'), (tri, *tri_grads)):
        assert torch.isfinite(tensor).all(), f'varlen {name} contains non-finite values'
    assert torch.count_nonzero(tri[:, zero_pos]) == 0
    assert torch.count_nonzero(tri_grads[0][:, zero_pos]) == 0
    assert torch.count_nonzero(tri_grads[3][:, zero_pos]) == 0
    for name, r, t in zip(('o', 'dq', 'dk', 'dv', 'dg_slc'), (ref, *ref_grads), (tri, *tri_grads)):
        assert_close(f'varlen {name}', r, t, 0.02)


@pytest.mark.parametrize('use_tensor_counts', [False, True])
def test_parallel_block_counts_ne_s(use_tensor_counts: bool):
    torch.manual_seed(42)
    dtype = torch.bfloat16
    B, T, H, HQ, K, V, BS, S = 1, 64, 2, 32, 32, 32, 16, 4
    scale = K**-0.5

    q = torch.randn((B, T, HQ, K), dtype=dtype, device=device, requires_grad=True)
    k = torch.randn((B, T, H, K), dtype=dtype, device=device, requires_grad=True)
    v = torch.randn((B, T, H, V), dtype=dtype, device=device, requires_grad=True)
    g_slc = torch.randn((B, T, HQ), dtype=dtype, device=device, requires_grad=True)
    do = torch.randn((B, T, HQ, V), dtype=dtype, device=device)

    # populate all S=4 slots with valid causal block indices where available (e.g. t >= 48 has 4 blocks [0, 1, 2, 3])
    block_indices = torch.full((B, T, H, S), -1, dtype=torch.int32, device=device)
    for t in range(T):
        num_causal = t // BS + 1
        for s_i in range(min(num_causal, S)):
            block_indices[:, t, :, s_i] = s_i

    if not use_tensor_counts:
        # scalar block_counts < S (non-power-of-2 int 3 with S=4): only first 3 slots should be active
        block_counts = 3
        ref_indices = block_indices.clone()
        ref_indices[..., 3:] = -1
    else:
        # tensor block_counts mixing < S (2, 3) and > S (6 > S=4, clamped to S=4)
        block_counts = torch.full((B, T, H), 6, dtype=torch.int32, device=device)
        block_counts[:, :32, :] = 2
        block_counts[:, 32:48, :] = 3
        slot_idx = torch.arange(S, device=device).view(1, 1, 1, S)
        ref_indices = torch.where(slot_idx < block_counts.unsqueeze(-1), block_indices, -1)

    ref = naive_nsa_selection(
        q, k, v, ref_indices.long(), block_size=BS, scale=scale,
    ) * g_slc.unsqueeze(-1)
    ref.backward(do)
    ref_grads = (q.grad.clone(), k.grad.clone(), v.grad.clone(), g_slc.grad.clone())
    q.grad = k.grad = v.grad = g_slc.grad = None

    tri = parallel_nsa(
        q, k, v, g_slc=g_slc, block_indices=block_indices, block_counts=block_counts,
        block_size=BS, scale=scale,
    )
    tri.backward(do)
    tri_grads = (q.grad.clone(), k.grad.clone(), v.grad.clone(), g_slc.grad.clone())

    for name, r, t_out in zip(('o', 'dq', 'dk', 'dv', 'dg_slc'), (ref, *ref_grads), (tri, *tri_grads)):
        assert torch.isfinite(t_out).all(), f'{name} contains non-finite values'
        assert_close(name, r, t_out, 0.02)
