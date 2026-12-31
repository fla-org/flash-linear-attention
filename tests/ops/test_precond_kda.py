# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import pytest
import torch
import torch.nn.functional as F

from fla.ops.kda.gate import fused_kda_gate, naive_kda_gate
from fla.ops.precond_kda import chunk_precond_kda, fused_recurrent_precond_kda
from fla.ops.precond_kda.chunk_bwd import chunk_precond_kda_bwd_wy_dqkg
from fla.ops.precond_kda.chunk_intra import chunk_precond_kda_bwd_intra
from fla.ops.precond_kda.fused_recurrent import fused_recurrent_precond_kda_fwd
from fla.ops.precond_kda.naive import naive_recurrent_precond_kda
from fla.utils import IS_NPU, assert_close, device, testing


@pytest.mark.parametrize(
    ("B", "T", "H", "K", "V", "scale", "gate_logit_normalizer", "dtype"),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-K{}-V{}-scale{}-gate_logit_normalizer{}-{}".format(*test),
        )
        for test in [
            (1, 64, 1, 64, 64, 1, 1, torch.float),
            (2, 512, 3, 60, 60, 1, 1, torch.float),
            (4, 1024, 4, 128, 128, 0.1, 1, torch.float),
            (4, 1024, 4, 128, 128, 1, 10, torch.float),
        ]
    ],
)
def test_naive_chunk(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    """Test chunk forward pass against naive recurrent reference."""
    torch.manual_seed(42)

    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, H, V, dtype=dtype)
    gk = F.logsigmoid(torch.randn(B, T, H, K, dtype=torch.float)) / gate_logit_normalizer
    g_atk = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float))
    beta_atk = torch.randn(B, T, H, dtype=dtype).sigmoid()
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32)
    h0 = torch.randn(B, H, K, V, dtype=torch.float32)

    q, k, v, gk, g_atk, beta_atk, beta, h0, log_atk_scale = map(
        lambda x: x.to(device).requires_grad_(True) if x.requires_grad else x.to(device),
        (q, k, v, gk, g_atk, beta_atk, beta, h0, log_atk_scale)
    )
    q, k, v, gk, g_atk, beta_atk, beta, h0 = map(
        lambda x: x.requires_grad_(True),
        (q, k, v, gk, g_atk, beta_atk, beta, h0)
    )

    ref, ref_ht, ref_at = naive_recurrent_precond_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )

    tri, tri_ht, tri_at = chunk_precond_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )

    assert_close("o", ref, tri, 0.005)
    if tri_ht is not None:
        assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("B", "T", "H", "K", "V", "scale", "gate_logit_normalizer", "dtype"),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-K{}-V{}-scale{}-gate_logit_normalizer{}-{}".format(*test),
        )
        for test in [
            (1, 64, 1, 64, 64, 1, 1, torch.float),
            (2, 512, 3, 60, 60, 1, 1, torch.float),
            (3, 1000, 4, 100, 100, 0.1, 1, torch.float),
            (4, 1024, 4, 128, 128, 0.1, 1, torch.float),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    """Test fused_recurrent forward against naive recurrent reference."""
    torch.manual_seed(42)

    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, H, V, dtype=dtype)
    gk = F.logsigmoid(torch.randn(B, T, H, K, dtype=torch.float)) / gate_logit_normalizer
    g_atk = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float))
    beta_atk = torch.randn(B, T, H, dtype=dtype).sigmoid()
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32)
    h0 = torch.randn(B, H, K, V, dtype=torch.float32)

    q, k, v, gk, g_atk, beta_atk, beta, log_atk_scale, h0 = map(
        lambda x: x.to(device).requires_grad_(False),
        (q, k, v, gk, g_atk, beta_atk, beta, log_atk_scale, h0)
    )

    ref, ref_ht, ref_at = naive_recurrent_precond_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )

    tri, tri_ht, tri_at = fused_recurrent_precond_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )

    assert_close("o", ref, tri, 0.005)
    if tri_ht is not None:
        assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize('transpose_state_layout', [False, True], ids=['kv', 'vk'])
def test_fused_recurrent_empty_varlen_state(transpose_state_layout):
    torch.manual_seed(42)
    N, T, H, K, V = 3, 3, 1, 16, 16
    q = torch.rand(1, T, H, K, device=device)
    k = torch.rand(1, T, H, K, device=device)
    v = torch.rand(1, T, H, V, device=device)
    g = F.logsigmoid(torch.randn(1, T, H, K, device=device))
    g_atk = F.logsigmoid(torch.randn(1, T, H, device=device))
    beta_atk = torch.rand(1, T, H, device=device)
    beta = torch.rand(1, T, H, device=device)
    h0 = torch.randn(N, H, K, V, device=device)
    a0 = torch.randn(N, H, K, device=device)
    if transpose_state_layout:
        h0 = h0.transpose(-1, -2).contiguous()
    h0_ref = h0.clone()
    a0_ref = a0.clone()
    cu_seqlens = torch.tensor([0, 1, 1, T], dtype=torch.long, device=device)

    for initial_state, initial_A_state in ((None, None), (h0, a0)):
        _, ht, at = fused_recurrent_precond_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            g_atk=g_atk,
            beta_atk=beta_atk,
            beta=beta,
            initial_state=initial_state,
            initial_A_state=initial_A_state,
            output_final_state=True,
            transpose_state_layout=transpose_state_layout,
            cu_seqlens=cu_seqlens,
        )
        expected_h = torch.zeros_like(h0_ref[1]) if initial_state is None else h0_ref[1]
        expected_a = torch.zeros_like(a0_ref[1]) if initial_A_state is None else a0_ref[1]
        torch.testing.assert_close(ht[1], expected_h, rtol=0, atol=0)
        torch.testing.assert_close(at[1], expected_a, rtol=0, atol=0)
    assert torch.equal(h0, h0_ref)
    assert torch.equal(a0, a0_ref)


def test_fused_recurrent_empty_spec_decoding():
    torch.manual_seed(42)
    H, K, V = 1, 16, 16
    q = torch.zeros(1, 1, H, K, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros(1, 1, H, V, device=device)
    g = torch.zeros_like(q)
    g_atk = torch.zeros(1, 1, H, device=device)
    beta_atk = torch.zeros_like(g_atk)
    beta = torch.zeros_like(g_atk)
    state = torch.randn(1, H, K, V, device=device)
    a_state = torch.randn(1, H, K, device=device)
    state_ref = state.clone()
    a_state_ref = a_state.clone()
    invalid_state_guard = 1 << 30
    state_indices = torch.tensor([invalid_state_guard, 0], dtype=torch.int32, device=device)[1:]

    o, ht, at = fused_recurrent_precond_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        g_atk=g_atk,
        beta_atk=beta_atk,
        beta=beta,
        initial_state=state,
        initial_A_state=a_state,
        output_final_state=False,
        inplace_final_state=True,
        cu_seqlens=torch.tensor([0, 0], dtype=torch.int32, device=device),
        ssm_state_indices=state_indices,
        num_accepted_tokens=torch.zeros(1, dtype=torch.int32, device=device),
    )

    assert ht is state
    assert at is a_state
    assert torch.equal(o, torch.zeros_like(o))
    assert torch.equal(state, state_ref)
    assert torch.equal(a_state, a_state_ref)


@pytest.mark.parametrize('transpose_state_layout', [False, True], ids=['kv', 'vk'])
def test_fused_recurrent_strided_ssm_state_indices(transpose_state_layout):
    torch.manual_seed(42)
    N, T, H, K, V, num_slots = 2, 3, 2, 16, 16, 16
    q = torch.randn(1, N * T, H, K, device=device, dtype=torch.float32)
    k = torch.randn(1, N * T, H, K, device=device, dtype=torch.float32)
    v = torch.randn(1, N * T, H, V, device=device, dtype=torch.float32)
    g = F.logsigmoid(torch.randn(1, N * T, H, K, device=device, dtype=torch.float32))
    g_atk = F.logsigmoid(torch.randn(1, N * T, H, device=device, dtype=torch.float32))
    beta_atk = torch.rand(1, N * T, H, device=device, dtype=torch.float32)
    beta = torch.rand(1, N * T, H, device=device, dtype=torch.float32)
    cu_seqlens = torch.tensor([0, T, N * T], dtype=torch.int32, device=device)
    num_accepted_tokens = torch.tensor([2, 3], dtype=torch.int32, device=device)

    raw_indices = torch.tensor(
        [[1, 13, 3, 14, 5, 15], [7, 11, 9, 12, 2, 10]],
        dtype=torch.int32,
        device=device,
    )
    strided_indices = raw_indices[:, ::2]
    contig_indices = strided_indices.contiguous()
    assert strided_indices.stride(1) == 2
    assert contig_indices.stride(1) == 1

    canary_slots = [0, 4, 6, 8, 10, 11, 12, 13, 14, 15]
    h_init = torch.randn(num_slots, H, K, V, device=device, dtype=torch.float32)
    if transpose_state_layout:
        h_init = h_init.transpose(-1, -2).contiguous()
    a_init = torch.rand(num_slots, H, K, device=device, dtype=torch.float32) + 0.1

    h_strided, a_strided = h_init.clone(), a_init.clone()
    h_contig, a_contig = h_init.clone(), a_init.clone()
    o_strided, ht_strided, at_strided = fused_recurrent_precond_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        g_atk=g_atk,
        beta_atk=beta_atk,
        beta=beta,
        initial_state=h_strided,
        initial_A_state=a_strided,
        output_final_state=False,
        inplace_final_state=True,
        transpose_state_layout=transpose_state_layout,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=strided_indices,
        num_accepted_tokens=num_accepted_tokens,
    )
    o_contig, ht_contig, at_contig = fused_recurrent_precond_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        g_atk=g_atk,
        beta_atk=beta_atk,
        beta=beta,
        initial_state=h_contig,
        initial_A_state=a_contig,
        output_final_state=False,
        inplace_final_state=True,
        transpose_state_layout=transpose_state_layout,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=contig_indices,
        num_accepted_tokens=num_accepted_tokens,
    )

    assert ht_strided is h_strided and ht_contig is h_contig
    assert at_strided is a_strided and at_contig is a_contig
    torch.testing.assert_close(o_strided, o_contig, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_strided, h_contig, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a_strided, a_contig, rtol=1e-5, atol=1e-5)
    assert torch.equal(h_strided[canary_slots], h_init[canary_slots])
    assert torch.equal(a_strided[canary_slots], a_init[canary_slots])

    # Ensure inplace_final_state=True with initial_A_state=None skips ATK writes
    h_no_a_strided, h_no_a_contig = h_init.clone(), h_init.clone()
    o_no_a_strided, _, at_no_a_strided = fused_recurrent_precond_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        g_atk=g_atk,
        beta_atk=beta_atk,
        beta=beta,
        initial_state=h_no_a_strided,
        initial_A_state=None,
        output_final_state=False,
        inplace_final_state=True,
        transpose_state_layout=transpose_state_layout,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=strided_indices,
        num_accepted_tokens=num_accepted_tokens,
    )
    o_no_a_contig, _, at_no_a_contig = fused_recurrent_precond_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        g_atk=g_atk,
        beta_atk=beta_atk,
        beta=beta,
        initial_state=h_no_a_contig,
        initial_A_state=None,
        output_final_state=False,
        inplace_final_state=True,
        transpose_state_layout=transpose_state_layout,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=contig_indices,
        num_accepted_tokens=num_accepted_tokens,
    )
    assert at_no_a_strided is None and at_no_a_contig is None
    torch.testing.assert_close(o_no_a_strided, o_no_a_contig, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_no_a_strided, h_no_a_contig, rtol=1e-5, atol=1e-5)
    assert torch.equal(h_no_a_strided[canary_slots], h_init[canary_slots])


@pytest.mark.parametrize(
    ('state_output', 'with_atk'),
    [('inplace', True), ('inplace', False), ('separate', True), ('none', False)],
    ids=['inplace', 'inplace-no-atk', 'separate', 'none'],
)
def test_fused_recurrent_indexed_state(state_output, with_atk):
    torch.manual_seed(42)
    B, T, H, K, V, P = 2, 3, 2, 32, 48, 16
    q = F.normalize(torch.randn(B, T, H, K, device=device), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, device=device), dim=-1)
    v = torch.randn(B, T, H, V, device=device)
    g = F.logsigmoid(torch.randn(B, T, H, K, device=device))
    g_atk = F.logsigmoid(torch.randn(B, T, H, device=device))
    beta_atk = torch.rand(B, T, H, device=device)
    beta = torch.rand(B, T, H, device=device)
    h0 = torch.randn(P, H, K, V, device=device)
    a0 = torch.rand(P, H, K, device=device)
    h0_ref, a0_ref = h0.clone(), a0.clone()
    indices = torch.tensor([[5, 9, 1], [12, 3, 8]], dtype=torch.int32, device=device)
    init_h = h0[indices[:, 0].long()].clone()
    init_a = a0[indices[:, 0].long()].clone() if with_atk else None
    refs = [
        naive_recurrent_precond_kda(
            q[:, :t + 1], k[:, :t + 1], v[:, :t + 1], g[:, :t + 1], g_atk[:, :t + 1], beta_atk[:, :t + 1], beta[:, :t + 1],
            initial_state=init_h, initial_A_state=init_a, output_final_state=True,
        )
        for t in range(T)
    ]
    ref_o = torch.cat([r[0][:, -1:] for r in refs], dim=1)
    ref_h = torch.stack([r[1] for r in refs]).transpose(0, 1).reshape(B * T, H, K, V)
    ref_a = torch.stack([r[2] for r in refs]).transpose(0, 1).reshape(B * T, H, K)

    expected_pool, expected_a_pool = h0_ref.clone(), a0_ref.clone()
    if state_output == 'inplace':
        for t in range(T):
            expected_pool[indices[:, t].long()] = refs[t][1]
            if with_atk:
                expected_a_pool[indices[:, t].long()] = refs[t][2]

    output, ht, at = fused_recurrent_precond_kda_fwd(
        q=q, k=k, v=v, g=g, g_atk=g_atk, beta_atk=beta_atk, beta=beta,
        initial_state=h0, initial_A_state=a0 if with_atk else None,
        output_final_state=state_output == 'separate', inplace_final_state=state_output == 'inplace',
        ssm_state_indices=indices,
    )
    assert_close('o', ref_o, output, 0.005)
    if state_output == 'inplace':
        assert ht is h0 and (at is a0 if with_atk else at is None)
        assert_close('pool', expected_pool, h0, 0.005)
        assert_close('a_pool', expected_a_pool, a0, 0.005)
    else:
        assert torch.equal(h0, h0_ref) and torch.equal(a0, a0_ref)
        if state_output == 'none':
            assert ht is None and at is None
        else:
            assert ht.shape[0] == at.shape[0] == B * T
            assert_close('ht', ref_h, ht, 0.005)
            assert_close('at', ref_a, at, 0.005)


@pytest.mark.parametrize(
    ("B", "T", "H", "K", "V", "scale", "gate_logit_normalizer", "dtype"),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-K{}-V{}-scale{}-gate_logit_normalizer{}-{}".format(*test),
        )
        for test in [
            (1, 64, 1, 64, 64, 1, 1, torch.float),
            (2, 512, 3, 60, 60, 1, 1, torch.float),
            (3, 1000, 4, 100, 100, 0.1, 1, torch.float),
            (4, 1024, 4, 128, 128, 0.1, 1, torch.float),
        ]
    ],
)
def test_fused_recurrent_transpose_state(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    """Test fused_recurrent with transpose_state_layout=True vs False."""
    torch.manual_seed(42)
    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, H, V, dtype=dtype)
    gk = F.logsigmoid(torch.randn(B, T, H, K, dtype=torch.float)) / gate_logit_normalizer
    g_atk = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float))
    beta_atk = torch.randn(B, T, H, dtype=dtype).sigmoid()
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32)
    h0_kv = torch.randn(B, H, K, V, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()

    q, k, v, gk, g_atk, beta_atk, beta, h0_kv, h0_vk, log_atk_scale = map(
        lambda x: x.to(device),
        (q, k, v, gk, g_atk, beta_atk, beta, h0_kv, h0_vk, log_atk_scale)
    )

    ref, ref_ht, _ = fused_recurrent_precond_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        transpose_state_layout=False,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )
    tri, tri_ht, _ = fused_recurrent_precond_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        transpose_state_layout=True,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )
    assert_close("o", ref, tri, 1e-4)
    assert_close("ht", ref_ht, tri_ht.transpose(-1, -2), 1e-4)


@pytest.mark.parametrize(
    (
        "B",
        "T",
        "H",
        "K",
        "V",
        "scale",
        "mask_p",
        "use_qk_l2norm_in_kernel",
        "use_gate_in_kernel",
        "solve_tril_precision",
        "dtype",
    ),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-K{}-V{}-scale{}-mask_p{}-qk_l2norm{}-gate{}-solve_tril{}-{}".format(*test),
        )
        for test in [
            (1, 63, 1, 64, 64, 1, 0, False, False, 'tf32x3', torch.float),
            (4, 1024, 4, 128, 128, 0.1, 0, True, False, 'tf32', torch.bfloat16),
            # High masking + gate: mirrors the failing varlen config in non-varlen form
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    scale: float,
    mask_p: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    solve_tril_precision: str,
    dtype: torch.dtype,
):
    """Test chunk forward + backward against naive reference."""
    torch.manual_seed(42)

    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, H, V, dtype=dtype)
    gk = torch.randn(B, T, H, K, dtype=torch.float if not use_gate_in_kernel else dtype)
    if use_gate_in_kernel:
        A_log = torch.randn(H, dtype=torch.float)
        dt_bias = torch.randn(H * K, dtype=torch.float)
        if mask_p > 0:
            # Mask gk to -1000 for strong decay (matches varlen test behavior for gate_in_kernel=True)
            mask = torch.rand_like(gk) > mask_p
            gk = gk * mask + (~mask).float() * (-1000)
    else:
        gk = F.logsigmoid(gk)
        gk = gk * (torch.rand_like(gk) > mask_p)
    g_atk = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float))
    beta_atk = torch.randn(B, T, H, dtype=dtype).sigmoid()
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32)
    h0 = torch.randn(B, H, K, V, dtype=torch.float32)

    if use_gate_in_kernel:
        A_log, dt_bias = map(lambda x: x.to(device).requires_grad_(True), (A_log, dt_bias))
    q, k, v, gk, g_atk, beta_atk, beta, h0, log_atk_scale = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, gk, g_atk, beta_atk, beta, h0, log_atk_scale)
    )

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    # Naive reference: manually L2 normalize q, k
    ref, ref_ht, ref_at = naive_recurrent_precond_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=(naive_kda_gate(gk, A_log, dt_bias) if use_gate_in_kernel else gk.clone()),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    if use_gate_in_kernel:
        ref_dA, A_log.grad = A_log.grad, None
        ref_dbias, dt_bias.grad = dt_bias.grad, None
    ref_dq, ref_dk, ref_dv = q.grad, k.grad, v.grad
    ref_dg, ref_dg_atk = gk.grad, g_atk.grad
    ref_dbeta_atk, ref_dbeta = beta_atk.grad, beta.grad
    ref_dlog_atk_scale = log_atk_scale.grad
    ref_dh0 = h0.grad
    q.grad = k.grad = v.grad = gk.grad = g_atk.grad = None
    beta_atk.grad = beta.grad = h0.grad = log_atk_scale.grad = None

    tri, tri_ht, tri_at = chunk_precond_kda(
        q=F.normalize(q.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else q.clone(),
        k=F.normalize(k.clone(), p=2, dim=-1) if not use_qk_l2norm_in_kernel else k.clone(),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        A_log=(A_log.clone() if use_gate_in_kernel else None),
        dt_bias=(dt_bias.clone() if use_gate_in_kernel else None),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        solve_tril_precision=solve_tril_precision,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    if use_gate_in_kernel:
        tri_dA, A_log.grad = A_log.grad, None
        tri_dbias, dt_bias.grad = dt_bias.grad, None
    tri_dq, tri_dk, tri_dv = q.grad, k.grad, v.grad
    tri_dg, tri_dg_atk = gk.grad, g_atk.grad
    tri_dbeta_atk, tri_dbeta = beta_atk.grad, beta.grad
    tri_dlog_atk_scale = log_atk_scale.grad
    tri_dh0 = h0.grad

    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)
    assert_close("dq", ref_dq, tri_dq, 0.008)
    assert_close("dk", ref_dk, tri_dk, 0.008)
    assert_close("dv", ref_dv, tri_dv, 0.008)
    assert_close("dg", ref_dg, tri_dg, 0.02)
    assert_close("dg_atk", ref_dg_atk, tri_dg_atk, 0.02)
    assert_close("dbeta_atk", ref_dbeta_atk, tri_dbeta_atk, 0.02)
    assert_close("dbeta", ref_dbeta, tri_dbeta, 0.02)
    if use_gate_in_kernel:
        assert_close("dA", ref_dA, tri_dA, 0.003, warning=True)
        assert_close("dbias", ref_dbias, tri_dbias, 0.008)
    if tri_dlog_atk_scale is not None and ref_dlog_atk_scale is not None:
        assert_close("dlog_atk_scale", ref_dlog_atk_scale, tri_dlog_atk_scale, 0.02)
    assert_close("dh0", ref_dh0, tri_dh0, 0.008)


@pytest.mark.parametrize(
    ('K', 'V', 'transpose_state_layout', 'dtype'),
    [
        pytest.param(128, 128, False, torch.bfloat16, id='K128-V128-kv-bfloat16'),
        pytest.param(128, 256, True, torch.bfloat16, id='K128-V256-vk-bfloat16'),
        pytest.param(256, 128, False, torch.bfloat16, id='K256-V128-kv-bfloat16'),
        pytest.param(128, 128, True, torch.bfloat16, id='K128-V128-vk-bfloat16'),
    ],
)
def test_chunk_bwd_wy_dqkg_gate_reduction(
    K: int,
    V: int,
    transpose_state_layout: bool,
    dtype: torch.dtype,
    monkeypatch,
):
    """WY backward must reduce h * dh in FP32 to avoid FP16 overflow and BF16 drift in dg."""
    monkeypatch.setattr(testing, 'FLA_CI_ENV', False)
    torch.manual_seed(42)
    B, T, H, BT = 2, 128, 2, 64
    NT = T // BT

    q = torch.zeros(B, T, H, K, dtype=dtype, device=device)
    k = torch.zeros_like(q)
    k_precond = torch.zeros_like(q)
    v = torch.zeros(B, T, H, V, dtype=dtype, device=device)
    v_new = torch.zeros_like(v)
    g = torch.zeros(B, T, H, K, dtype=torch.float32, device=device)
    beta = torch.zeros(B, T, H, dtype=dtype, device=device)
    A = torch.zeros(B, T, H, BT, dtype=dtype, device=device)
    do = torch.zeros_like(v)
    dv = torch.zeros_like(v)
    # large states saturate FP16 h * dh products and expose BF16 reduction drift
    h_kv = (torch.randn(B, NT, H, K, V, device=device) * 128).to(dtype)
    dh_kv = (torch.randn(B, NT, H, K, V, device=device) * 128).to(dtype)
    h = h_kv.transpose(-1, -2).contiguous() if transpose_state_layout else h_kv
    dh = dh_kv.transpose(-1, -2).contiguous() if transpose_state_layout else dh_kv

    _, _, _, _, _, dg, _ = chunk_precond_kda_bwd_wy_dqkg(
        q=q,
        k=k,
        k_precond=k_precond,
        v=v,
        v_new=v_new,
        g=g,
        beta=beta,
        A=A,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        scale=K ** -0.5,
        transpose_state_layout=transpose_state_layout,
    )

    # compute the fp64 reference on CPU to avoid NPU fp64 limitations
    ref_dg = (h_kv.cpu().double() * dh_kv.cpu().double()).sum(dim=-1).to(device)
    tri_dg = dg[:, BT - 1::BT]
    assert torch.isfinite(dg).all()
    assert_close('dg', ref_dg, tri_dg, 1e-4)


@pytest.mark.skipif(not IS_NPU, reason='Triton-Ascend Precond KDA backend is only dispatched on NPU')
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'safe_gate', 'chunk_size'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-K{}-safe_gate{}-chunk_size{}'.format(*test))
        for test in [
            (1, 64, 1, 64, False, 64),
            (2, 40, 2, 48, False, 32),
            (1, 64, 1, 64, True, 64),
            (2, 40, 2, 48, True, 32),
        ]
    ],
)
def test_chunk_bwd_intra_strong_decay_dg(B: int, T: int, H: int, K: int, safe_gate: bool, chunk_size: int):
    torch.manual_seed(42)
    BT = chunk_size
    q, k, k_precond = (F.normalize(torch.randn(B, T, H, K, device=device), dim=-1) for _ in range(3))
    beta = torch.rand(B, T, H, device=device)
    row = torch.arange(T, device=device) % BT
    col = torch.arange(BT, device=device)
    g = (row + 1).float().mul(-5.0 / math.log(2))[None, :, None, None].expand(B, T, H, K).contiguous()
    dAqk = torch.randn(B, T, H, BT, device=device) * (col <= row[:, None])[None, :, None]
    dAkk = torch.randn(B, T, H, BT, device=device) * (col < row[:, None])[None, :, None]

    def run(dAqk):
        return chunk_precond_kda_bwd_intra(
            q=q,
            k=k,
            k_precond=k_precond,
            g=g,
            beta=beta,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=torch.zeros_like(q),
            dk=torch.zeros_like(k),
            dk_precond=torch.zeros_like(k_precond),
            db=torch.zeros_like(beta),
            dg=torch.zeros_like(g),
            chunk_size=BT,
            safe_gate=safe_gate,
        )

    if safe_gate:
        diagonal = (col == row[:, None])[None, :, None]
        full_dg = run(dAqk)[4]
        strict_dg = run(dAqk.masked_fill(diagonal, 0))[4]
        assert torch.equal(full_dg, strict_dg)
        dAqk = dAqk * diagonal
        dAkk.zero_()
    tri_dq, tri_dk, tri_dk_precond, tri_db, tri_dg = run(dAqk)

    q64, k64, k_precond64, beta64 = (x.cpu().double().requires_grad_(True) for x in (q, k, k_precond, beta))
    g64 = (g.cpu().double() * math.log(2)).requires_grad_(True)
    loss = 0
    for start in range(0, T, BT):
        end = min(start + BT, T)
        decay = (g64[:, start:end, None] - g64[:, None, start:end]).exp()
        A_qk = torch.einsum('bihk,bjhk,bijhk->bihj', q64[:, start:end], k_precond64[:, start:end], decay)
        A_kk = torch.einsum('bihk,bjhk,bijhk->bihj', k64[:, start:end], k_precond64[:, start:end], decay)
        loss = loss + (A_qk * dAqk[:, start:end, :, :end - start].cpu().double()).sum()
        loss = loss + (A_kk * beta64[:, start:end, :, None] * dAkk[:, start:end, :, :end - start].cpu().double()).sum()
    refs = torch.autograd.grad(loss, (q64, k64, k_precond64, beta64, g64))
    for name, ref, tri in zip(('dq', 'dk', 'dk_precond', 'db'), refs, (tri_dq, tri_dk, tri_dk_precond, tri_db)):
        assert_close(name, ref, tri.cpu().double(), 1e-5)
    assert testing.get_err_ratio(refs[4], tri_dg.cpu().double()) < 1e-6


@pytest.mark.parametrize(
    ("T", "P", "H", "D", "use_gate_in_kernel"),
    [
        pytest.param(
            *test,
            use_gate_in_kernel,
            id="T{}-P{}-H{}-D{}-use_gate{}".format(*test, use_gate_in_kernel),
        )
        for use_gate_in_kernel in [False, True]
        for test in [
            (16, 6, 2, 64),
            (22, 21, 4, 128),
            (40, 33, 2, 64),
            (70, 65, 2, 64),
        ]
    ],
)
def test_chunk_causality(T: int, P: int, H: int, D: int, use_gate_in_kernel: bool):
    """Future gates must leave prefix outputs and prefix-loss gradients unchanged."""
    torch.manual_seed(42)
    shape = (1, T, H, D)
    q = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    k = F.normalize(torch.randn(shape), dim=-1).bfloat16()
    v = (0.5 * torch.randn(shape)).bfloat16()
    g_atk = F.logsigmoid(torch.randn(shape[:-1])).bfloat16()
    beta_atk = torch.randn(shape[:-1]).sigmoid().bfloat16()
    beta = torch.ones(shape[:-1], dtype=torch.bfloat16)
    log_atk_scale = torch.full((H,), -0.2)
    g = (-0.7 * (0.75 + 0.25 * torch.rand(shape))).bfloat16().to(device)
    A_log = torch.log(torch.empty(H).uniform_(1.0, 16.0))
    dt_bias = 0.1 * torch.rand(H * D) - 0.05
    q, k, v, g_atk, beta_atk, beta, log_atk_scale, A_log, dt_bias = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, g_atk, beta_atk, beta, log_atk_scale, A_log, dt_bias),
    )
    do = torch.randn_like(v[:, :P])

    g_edited = g.clone()
    if use_gate_in_kernel:
        logit = math.log(0.99 / 0.01)
        g_edited[:, P:] = (logit / A_log.detach().exp().view(1, 1, H, 1) - dt_bias.detach().view(1, 1, H, D)).to(g.dtype)
    else:
        g_edited[:, P:] = -4.95
    assert not torch.equal(g[:, P:], g_edited[:, P:])

    outputs, grads = [], []
    names = ("dq", "dk", "dv", "dg", "dg_atk", "dbeta_atk", "db", "dlog_atk_scale")
    if use_gate_in_kernel:
        names += ("dA", "dbias")
    for g_i in (g, g_edited):
        g_i = g_i.requires_grad_(True)
        o, _, _ = chunk_precond_kda(
            q=q,
            k=k,
            v=v,
            g=g_i,
            g_atk=g_atk,
            beta_atk=beta_atk,
            beta=beta,
            log_atk_scale=log_atk_scale,
            use_gate_in_kernel=use_gate_in_kernel,
            safe_gate=True,
            lower_bound=-5.0 if use_gate_in_kernel else None,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        loss = (o[:, :P].float() * do.float()).sum()
        outputs.append(o[:, :P].detach())
        inputs = (q, k, v, g_i, g_atk, beta_atk, beta, log_atk_scale)
        if use_gate_in_kernel:
            inputs += (A_log, dt_bias)
        grads.append(torch.autograd.grad(outputs=loss, inputs=inputs))

    ref, tri = outputs
    assert torch.isfinite(ref).all() and torch.isfinite(tri).all()
    assert torch.equal(ref, tri), "future gates changed prefix outputs"
    for name, ref, tri in zip(names, *grads):
        assert torch.isfinite(ref).all() and torch.isfinite(tri).all(), name
        assert torch.equal(ref, tri), f"future gates changed {name} from a prefix-only loss"


@pytest.mark.parametrize(
    ("B", "T", "H", "K", "V", "scale", "gate_logit_normalizer", "dtype"),
    [
        (1, 63, 1, 64, 64, 1, 1, torch.bfloat16),
        (2, 500, 3, 60, 60, 1, 1, torch.bfloat16),
        (3, 1024, 4, 128, 128, 0.1, 1, torch.bfloat16),
        (4, 2048, 8, 64, 64, 0.1, 1, torch.bfloat16),
    ],
)
def test_chunk_transpose_state(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    """Test chunk with transpose_state_layout=True vs False."""
    torch.manual_seed(42)
    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, H, V, dtype=dtype)
    gk = F.logsigmoid(torch.randn(B, T, H, K, dtype=torch.float)) / gate_logit_normalizer
    g_atk = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float))
    beta_atk = torch.randn(B, T, H, dtype=dtype).sigmoid()
    beta = torch.randn(B, T, H, dtype=dtype).sigmoid()
    log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32)
    h0_kv = torch.randn(B, H, K, V, dtype=torch.float32)
    h0_vk = h0_kv.transpose(-1, -2).contiguous()

    q, k, v, gk, g_atk, beta_atk, beta, h0_kv, h0_vk, log_atk_scale = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, gk, g_atk, beta_atk, beta, h0_kv, h0_vk, log_atk_scale)
    )

    do = torch.randn_like(v)
    dht_vk = torch.randn(B, H, K, V, dtype=torch.float32, device=device)
    dht_kv = dht_vk.transpose(-1, -2).contiguous()

    tri, tri_ht, _ = chunk_precond_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_vk.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        transpose_state_layout=True,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )
    ((tri * do).sum() + (tri_ht * dht_vk).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv = q.grad, k.grad, v.grad
    tri_dg, tri_dg_atk = gk.grad, g_atk.grad
    tri_dbeta_atk, tri_dbeta = beta_atk.grad, beta.grad
    tri_dh0 = h0_vk.grad
    q.grad = k.grad = v.grad = gk.grad = g_atk.grad = None
    beta_atk.grad = beta.grad = h0_vk.grad = log_atk_scale.grad = None

    ref, ref_ht, _ = chunk_precond_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0_kv.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        transpose_state_layout=False,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )
    ((ref * do).sum() + (ref_ht * dht_kv).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv = q.grad, k.grad, v.grad
    ref_dg, ref_dg_atk = gk.grad, g_atk.grad
    ref_dbeta_atk, ref_dbeta = beta_atk.grad, beta.grad
    ref_dh0 = h0_kv.grad

    assert_close("o", ref, tri, 1e-4)
    assert_close("ht", ref_ht, tri_ht.transpose(-1, -2), 1e-4)
    assert_close("dq", ref_dq, tri_dq, 1e-4)
    assert_close("dk", ref_dk, tri_dk, 1e-4)
    assert_close("dv", ref_dv, tri_dv, 1e-4)
    assert_close("dg", ref_dg, tri_dg, 1e-4)
    assert_close("dg_atk", ref_dg_atk, tri_dg_atk, 1e-4)
    assert_close("dbeta_atk", ref_dbeta_atk, tri_dbeta_atk, 1e-4)
    assert_close("dbeta", ref_dbeta, tri_dbeta, 1e-4)
    assert_close("dh0", ref_dh0, tri_dh0.transpose(-1, -2), 1e-4)


@pytest.mark.parametrize(
    ("H", "K", "V", "mask_p", "cu_seqlens", "dtype", "use_gate_in_kernel", "solve_tril_precision", "safe_gate", "disable_recompute"),
    [
        (4, 60, 60, 0.1, [0, 15], torch.bfloat16, True, 'tf32x3', False, False),
        (4, 64, 64, 0.9, [0, 256, 500, 1000], torch.bfloat16, True, 'tf32', False, False),
        (4, 100, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.bfloat16, True, 'tf32', False, False),
        (4, 64, 64, 0, [0, 100, 300, 1200, 3000, 4096], torch.bfloat16, False, 'tf32x3', True, True),
    ],
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    K: int,
    V: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    use_gate_in_kernel: bool,
    solve_tril_precision: str,
    safe_gate: bool,
    disable_recompute: bool,
):
    """Test chunk with variable length sequences."""
    torch.manual_seed(42)
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.rand((1, T, H, K), dtype=dtype)
    k = F.normalize(torch.randn(1, T, H, K, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.rand((1, T, H, V), dtype=dtype)
    gk = torch.randn(1, T, H, K, dtype=torch.float if not use_gate_in_kernel else dtype)
    if use_gate_in_kernel:
        A_log = torch.log(torch.randn(1, 1, H, 1, dtype=torch.float32, device=device).uniform_(1, 16))
        dt_bias = torch.randn(H * K, dtype=torch.float32, device=device)
    else:
        gk = F.logsigmoid(gk)
        gk = gk * (torch.rand_like(gk) > mask_p)
    mask = torch.rand_like(gk) > mask_p
    gk = gk * mask + (~mask) * (-1000)
    if safe_gate:
        assert not use_gate_in_kernel
        gk = gk.clamp(-5, 0)

    g_atk = F.logsigmoid(torch.randn(1, T, H, dtype=torch.float))
    beta_atk = torch.rand(1, T, H, dtype=dtype).sigmoid()
    beta = torch.rand(1, T, H, dtype=dtype).sigmoid()
    log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32)
    h0 = torch.randn((N, H, K, V), dtype=torch.float32)

    q, k, v, gk, g_atk, beta_atk, beta, h0, log_atk_scale = map(
        lambda x: x.to(device).requires_grad_(True),
        (q, k, v, gk, g_atk, beta_atk, beta, h0, log_atk_scale)
    )
    if use_gate_in_kernel:
        A_log, dt_bias = map(lambda x: x.to(device).requires_grad_(), (A_log, dt_bias))
    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht, tri_at = chunk_precond_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        A_log=(A_log.clone() if use_gate_in_kernel else None),
        dt_bias=(dt_bias.clone() if use_gate_in_kernel else None),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        disable_recompute=disable_recompute,
        solve_tril_precision=solve_tril_precision,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv = q.grad, k.grad, v.grad
    tri_dg, tri_dg_atk = gk.grad, g_atk.grad
    tri_dbeta_atk, tri_dbeta = beta_atk.grad, beta.grad
    tri_dh0 = h0.grad
    tri_dlog_atk_scale = log_atk_scale.grad
    q.grad = k.grad = v.grad = gk.grad = g_atk.grad = None
    beta_atk.grad = beta.grad = h0.grad = log_atk_scale.grad = None
    if use_gate_in_kernel:
        tri_dA, A_log.grad = A_log.grad, None
        tri_dbias, dt_bias.grad = dt_bias.grad, None

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i, ref_at_i = naive_recurrent_precond_kda(
            q=F.normalize(q[:, cu_seqlens[i]: cu_seqlens[i + 1]], p=2, dim=-1),
            k=F.normalize(k[:, cu_seqlens[i]: cu_seqlens[i + 1]], p=2, dim=-1),
            v=v[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            g=(naive_kda_gate(
                gk[:, cu_seqlens[i]: cu_seqlens[i + 1]].to(torch.float),
                A_log.to(torch.float),
                dt_bias.to(torch.float)
            ) if use_gate_in_kernel else gk[:, cu_seqlens[i]: cu_seqlens[i + 1]]),
            g_atk=g_atk[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            beta_atk=beta_atk[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            beta=beta[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            initial_state=h0[i],
            output_final_state=True,
            x=1.5,
            log_atk_scale=log_atk_scale.clone(),
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i.squeeze(0))
    ref = torch.cat(ref, 1)
    ref_ht = torch.stack(ref_ht, 0)

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv = q.grad, k.grad, v.grad
    ref_dg, ref_dg_atk = gk.grad, g_atk.grad
    ref_dbeta_atk, ref_dbeta = beta_atk.grad, beta.grad
    ref_dh0 = h0.grad
    ref_dlog_atk_scale = log_atk_scale.grad
    if use_gate_in_kernel:
        ref_dA, A_log.grad = A_log.grad, None
        ref_dbias, dt_bias.grad = dt_bias.grad, None

    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)
    assert_close("dq", ref_dq, tri_dq, 0.007)
    assert_close("dk", ref_dk, tri_dk, 0.008)
    assert_close("dv", ref_dv, tri_dv, 0.007)
    assert_close("dg", ref_dg, tri_dg, 0.015)
    assert_close("dg_atk", ref_dg_atk, tri_dg_atk, 0.015)
    assert_close("dbeta_atk", ref_dbeta_atk, tri_dbeta_atk, 0.015)
    assert_close("dbeta", ref_dbeta, tri_dbeta, 0.015)
    assert_close("dh0", ref_dh0, tri_dh0, 0.007)
    if tri_dlog_atk_scale is not None and ref_dlog_atk_scale is not None:
        assert_close("d_log_atk_scale", ref_dlog_atk_scale, tri_dlog_atk_scale, 0.02)
    if use_gate_in_kernel:
        # dA/dbias tolerance is looser than KDA (0.005) because the asymmetric k_precond
        # backward (b_dk2 * k - b_dkt * k_precond vs KDA's (b_dk2 - b_dkt) * k) accumulates
        # more fp16 rounding error under extreme masking with sparse gradient signal.
        assert_close("dA", ref_dA, tri_dA, 0.025, warning=True)
        assert_close("dbias", ref_dbias, tri_dbias, 0.02)


@pytest.mark.parametrize(
    ("H", "K", "V", "mask_p", "cu_seqlens", "dtype", "use_gate_in_kernel", "safe_gate", "disable_recompute"),
    [
        (4, 60, 60, 0.1, [0, 8192], torch.bfloat16, True, False, False),
        (4, 64, 64, 0.9, [0, 256, 500, 1000], torch.bfloat16, True, False, False),
        (4, 100, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.bfloat16, True, False, False),
        (4, 64, 64, 0, [0, 100, 300, 1200, 3000, 4096], torch.bfloat16, False, True, True),
    ],
)
@torch.inference_mode()
def test_chunk_varlen_prefill(
    H: int,
    K: int,
    V: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    disable_recompute: bool,
):
    """Test chunk varlen inference (forward only, no backward)."""
    torch.manual_seed(42)
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = torch.randn((1, T, H, K), dtype=dtype).to(device)
    k = F.normalize(torch.randn(1, T, H, K, dtype=torch.float32), p=2, dim=-1).to(dtype).to(device)
    v = torch.randn((1, T, H, V), dtype=dtype).to(device)
    gk = torch.randn(1, T, H, K, dtype=torch.float if not use_gate_in_kernel else dtype).to(device)
    if use_gate_in_kernel:
        A_log = torch.log(torch.randn(1, 1, H, 1, dtype=torch.float32, device=device).uniform_(1, 16)).to(device)
        dt_bias = torch.randn(H * K, dtype=torch.float32, device=device).to(device)
    else:
        gk = F.logsigmoid(gk)
        gk = gk * (torch.rand_like(gk) > mask_p)
    mask = torch.rand_like(gk) > mask_p
    gk = gk * mask + (~mask) * (-1000)
    if safe_gate:
        assert not use_gate_in_kernel
        gk = gk.clamp(-5, 0)

    g_atk = F.logsigmoid(torch.randn(1, T, H, dtype=torch.float)).to(device)
    beta_atk = torch.rand(1, T, H, dtype=dtype).sigmoid().to(device)
    beta = torch.rand(1, T, H, dtype=dtype).sigmoid().to(device)
    log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32).to(device)
    h0 = torch.randn((N, H, K, V), dtype=torch.float32).to(device)

    tri, tri_ht, _ = chunk_precond_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=k.clone(),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        A_log=(A_log.clone() if use_gate_in_kernel else None),
        dt_bias=(dt_bias.clone() if use_gate_in_kernel else None),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_gate_in_kernel=use_gate_in_kernel,
        safe_gate=safe_gate,
        disable_recompute=disable_recompute,
        x=1.5,
        log_atk_scale=log_atk_scale.clone(),
    )

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i, _ = naive_recurrent_precond_kda(
            q=F.normalize(q[:, cu_seqlens[i]: cu_seqlens[i + 1]], p=2, dim=-1),
            k=k[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            v=v[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            g=(naive_kda_gate(
                gk[:, cu_seqlens[i]: cu_seqlens[i + 1]].to(torch.float),
                A_log.to(torch.float),
                dt_bias.to(torch.float)
            ) if use_gate_in_kernel else gk[:, cu_seqlens[i]: cu_seqlens[i + 1]]),
            g_atk=g_atk[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            beta_atk=beta_atk[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            beta=beta[:, cu_seqlens[i]: cu_seqlens[i + 1]],
            initial_state=h0[i],
            output_final_state=True,
            x=1.5,
            log_atk_scale=log_atk_scale.clone(),
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i.squeeze(0))
    ref = torch.cat(ref, 1)
    ref_ht = torch.stack(ref_ht, 0)

    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("B", "T", "H", "K", "HAS_BIAS"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-bias{}".format(*test))
        for test in [
            (1, 2, 2, 12, False),
            (1, 32, 2, 16, False),
            (2, 64, 4, 32, False),
            (4, 128, 8, 64, False),
            (4, 128, 8, 128, False),
            (1, 2, 2, 12, True),
            (1, 32, 2, 16, True),
            (2, 64, 4, 32, True),
            (4, 128, 8, 64, True),
            (4, 128, 8, 128, True),
        ]
    ],
)
def test_gate(
    B: int,
    T: int,
    H: int,
    K: int,
    HAS_BIAS: bool,
):
    """Test gate forward + backward."""
    torch.manual_seed(42)
    g = torch.randn(B, T, H, K, dtype=torch.float32) * 10
    A_log = torch.log(torch.randn(1, 1, H, 1, dtype=torch.float32).uniform_(1, 16))
    dt_bias = torch.randn(H * K, dtype=torch.float32) if HAS_BIAS else None
    g, A_log = map(lambda x: x.to(device).requires_grad_(True), (g, A_log))
    if dt_bias is not None:
        dt_bias = dt_bias.to(device).requires_grad_(True)
    do = torch.randn_like(g).view(B, T, H, K)

    ref = naive_kda_gate(
        g.clone(), A_log.clone(), dt_bias.clone() if dt_bias is not None else None,
    )
    tri = fused_kda_gate(
        g.clone(), A_log.clone(), dt_bias.clone() if dt_bias is not None else None,
    )
    (ref * do).sum().backward(retain_graph=True)

    ref_dg, ref_dA = g.grad, A_log.grad
    ref_dbias = dt_bias.grad if dt_bias is not None else None
    g.grad = A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    ((tri * do).sum()).backward(retain_graph=True)
    tri_dg, tri_dA = g.grad, A_log.grad
    tri_dbias = dt_bias.grad if dt_bias is not None else None
    g.grad = A_log.grad = None
    if dt_bias is not None:
        dt_bias.grad = None

    assert_close("o", ref, tri, 1e-4)
    assert_close("dg", ref_dg, tri_dg, 1e-4)
    assert_close("dA", ref_dA, tri_dA, 1e-4)
    if HAS_BIAS:
        assert_close("dbias", ref_dbias, tri_dbias, 1e-4)


@pytest.mark.parametrize(
    ("B", "T", "H", "K", "V", "dtype"),
    [
        (2, 500, 3, 64, 64, torch.bfloat16),
        (2, 1024, 4, 128, 128, torch.bfloat16),
    ],
)
def test_chunk_A_state(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    dtype: torch.dtype,
):
    """End-to-end A-state: nonzero initial_A_state, the returned `at` is asserted,
    and the gradient flowing in through `at` (dat) is checked against the naive
    reference together with `dh0_atk`."""
    torch.manual_seed(42)
    scale = K ** -0.5
    x = 1.5

    q = torch.rand(B, T, H, K, dtype=dtype)
    k = torch.rand(B, T, H, K, dtype=dtype)
    v = torch.rand(B, T, H, V, dtype=dtype)
    gk = F.logsigmoid(torch.randn(B, T, H, K, dtype=torch.float))
    g_atk = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float))
    beta_atk = torch.randn(B, T, H, dtype=torch.float).sigmoid()
    beta = torch.randn(B, T, H, dtype=torch.float).sigmoid()
    log_atk_scale = torch.full((H,), -0.2, dtype=torch.float32)
    h0 = torch.randn(B, H, K, V, dtype=torch.float32)
    A0 = torch.rand(B, H, K, dtype=torch.float32)

    q, k, v, gk, g_atk, beta_atk, beta, h0, A0, log_atk_scale = map(
        lambda t: t.to(device).requires_grad_(True),
        (q, k, v, gk, g_atk, beta_atk, beta, h0, A0, log_atk_scale)
    )

    tri, tri_ht, tri_at = chunk_precond_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        initial_A_state=A0.clone(),
        output_final_state=True,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
    )

    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    dat = torch.randn(B, H, K, dtype=torch.float32, device=device)
    ((tri * do).sum() + (tri_ht * dht).sum() + (tri_at.float() * dat).sum()).backward(retain_graph=True)

    tri_dq, tri_dk, tri_dv = q.grad, k.grad, v.grad
    tri_dg, tri_dg_atk = gk.grad, g_atk.grad
    tri_dbeta_atk = beta_atk.grad
    tri_dh0, tri_dA0 = h0.grad, A0.grad
    tri_dlog_atk_scale = log_atk_scale.grad

    q.grad = k.grad = v.grad = gk.grad = None
    g_atk.grad = beta_atk.grad = beta.grad = None
    h0.grad = A0.grad = log_atk_scale.grad = None

    ref, ref_ht, ref_at = naive_recurrent_precond_kda(
        q=F.normalize(q.clone(), p=2, dim=-1),
        k=F.normalize(k.clone(), p=2, dim=-1),
        v=v.clone(),
        g=gk.clone(),
        g_atk=g_atk.clone(),
        beta_atk=beta_atk.clone(),
        beta=beta.clone(),
        scale=scale,
        initial_state=h0.clone(),
        initial_A_state=A0.clone(),
        output_final_state=True,
        x=x,
        log_atk_scale=log_atk_scale.clone(),
    )

    ((ref * do).sum() + (ref_ht * dht).sum() + (ref_at.float() * dat).sum()).backward(retain_graph=True)

    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)
    assert tri_at.dtype == torch.float32
    assert_close("at", ref_at, tri_at, 0.005)
    assert_close("dq", q.grad, tri_dq, 0.008)
    assert_close("dk", k.grad, tri_dk, 0.008)
    assert_close("dv", v.grad, tri_dv, 0.008)
    assert_close("dg", gk.grad, tri_dg, 0.02)
    assert_close("dg_atk", g_atk.grad, tri_dg_atk, 0.02)
    assert_close("dbeta_atk", beta_atk.grad, tri_dbeta_atk, 0.02)
    assert_close("dh0", h0.grad, tri_dh0, 0.008)
    assert_close("dh0_atk", A0.grad, tri_dA0, 0.02)
    assert_close("d_log_atk_scale", log_atk_scale.grad, tri_dlog_atk_scale, 0.02)
