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
from einops import rearrange

from fla.ops.gated_oja_rule import chunk_gated_oja_rule, fused_recurrent_gated_oja_rule
from fla.ops.gated_oja_rule.chunk_h import chunk_oja_bwd_dvwg_h
from fla.utils import assert_close, device, is_intel_alchemist


def recurrent_oja_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
):
    q, k, v, beta, g = map(lambda x: x.transpose(1, 2).contiguous().to(torch.float32), [q, k, v, beta, g])
    B, H, T, K, V = *k.shape, v.shape[-1]
    o = torch.zeros(B, H, T, V).to(v)
    h = torch.zeros(B, H, K, V).to(v)
    if initial_state is not None:
        h = initial_state
    if scale is None:
        scale = 1 / (q.shape[-1] ** 0.5)
    q = q * scale
    for i in range(T):
        b_q = q[:, :, i]
        b_k = k[:, :, i]
        b_v = v[:, :, i]  # B H D
        g_i = g[:, :, i]
        # breakpoint()
        h = h * g_i.exp()[:, :, None, :]
        b_beta = beta[:, :, i]
        b_k = b_k - (h * b_v[:, :, None, :]).sum(-1)
        b_v = b_v * b_beta[..., None]
        h = h + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
        o[:, :, i] = torch.einsum('bhd,bhdm->bhm', b_q, h)
    if not output_final_state:
        h = None
    o = o.transpose(1, 2).contiguous()
    return o, h


def chunk_oja_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
):
    BT = chunk_size
    if scale is None:
        scale = 1 / (q.shape[-1] ** 0.5)
    # Calculate padding needed to make T a multiple of BT
    q, k, v, beta, g = map(lambda x: x.transpose(1, 2).contiguous().to(torch.float32), [q, k, v, beta, g])

    T = q.shape[-2]
    pad_len = (BT - (T % BT)) % BT
    if pad_len > 0:
        # Pad all tensors
        q = F.pad(q, (0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        beta = F.pad(beta, (0, pad_len))
        g = F.pad(g, (0, 0, 0, pad_len))
    q, k, v, beta, g = map(lambda x: x.to(torch.float32), [q, k, v, beta, g])
    chunk_size = BT
    b, h, l, d_k = q.shape
    d_v = v.shape[-1]
    q = q * scale  # B H T D
    assert l % chunk_size == 0
    # note that diagonal is masked.
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    q, k, v, beta, g = map(
        lambda x: rearrange(x, 'b h (n c) ... -> b h n c ...', c=chunk_size),
        [q, k, v, beta, g]
    )
    g = g.cumsum(-2)  # b h n c d

    """
    vector decay for attention
    qkvg (B H N C D)
    """
    attn = torch.zeros(*q.shape[:-1], chunk_size, dtype=torch.float, device=q.device)  # B H N C C
    # attn = -((v_beta @ v.transpose(-1, -2))* L_mask).masked_fill(mask, 0) # B H N C C
    for i in range(BT):
        v_i = v[..., i, :]  # B H N D
        g_i = g[..., i:i+1, :]  # B H N 1 Dv
        attn[..., i] = torch.einsum('... c d, ... d -> ... c', v * (g - g_i).exp(), v_i)  # B H N C
    attn = attn * beta[..., None]  # B H N C C

    attn = -attn.masked_fill(mask, 0)

    for i in range(1, chunk_size):
        attn[..., i, :i] = attn[..., i, :i].clone() + (attn[..., i, :i, None].clone() * attn[..., :i, :i].clone()).sum(-2)
    attn = (attn + torch.eye(chunk_size, dtype=torch.float, device=q.device)) * beta[..., None, :]

    W = attn @ (v * g.exp())  # B H N C Dv
    U = attn @ k  # B H N C Dk

    S = k.new_zeros(b, h, d_k, d_v)

    if initial_state is not None:
        S = initial_state
    o = torch.zeros_like(v)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(0, l // chunk_size):
        q_i, u_i, v_i, g_i = q[:, :, i], U[:, :, i], v[:, :, i], g[:, :, i]  # B H C Dv
        k_new = u_i - W[:, :, i] @ S.transpose(-1, -2)  # b h c dk - b h c dv @ b h dv dk
        attn = q_i @ k_new.transpose(-1, -2)  # b h c d @ b h d c -> b h c c
        attn = attn.masked_fill(mask, 0)  # b h c c
        g_last = g_i[:, :, -1, :]  # b h dv
        o_inter = (q_i @ S)  # b h c dv
        vg_i = v_i / g_i.exp()
        o[:, :, i] = (o_inter + (attn @ vg_i)) * g_i.exp()    # b h c dv + b h c c @ b h c dv
        S = S * g_last[:, :, None, :].exp()  # B H Dk Dv @ B H 1 D
        S += k_new.transpose(-1, -2) @ (v_i * (g_last[:, :, None, :] - g_i).exp())
    if not output_final_state:
        S = None
    # unpad
    o = rearrange(o, 'b h n c d -> b h (n c) d')
    o = o[:, :, :T]
    o = o.transpose(1, 2)
    return o, S


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (4, 2048, 8, 128, 1, 10, torch.float),
            (4, 1024, 4, 64, 0.1, 10, torch.float),
            (2, 1536, 4, 128, 1, 100, torch.float16),
            (4, 2048, 4, 256, 1, 100, torch.float16),
        ]
    ]
)
def test_naive_chunk_oja(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=torch.float32)
    k = torch.randn(B, T, H, D, dtype=torch.float32)
    v = torch.randn(B, T, H, D, dtype=dtype)
    beta = torch.rand(B, T, H, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, H, D, dtype=torch.float32)) / gate_logit_normalizer
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0))
    ref, ref_ht = recurrent_oja_ref(
        q=q.clone(),
        k=k.clone(),
        v=F.normalize(v.clone(), p=2, dim=-1),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    tri, tri_ht = chunk_oja_ref(
        q=q.clone(),
        k=k.clone(),
        v=F.normalize(v.clone(), p=2, dim=-1),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    assert_close('ht', ref_ht, tri_ht, 0.002)
    assert_close('o', ref, tri, 0.002)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'gate_logit_normalizer', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-gate_logit_normalizer{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 1, 1, torch.float),
            (2, 500, 4, 60, 1, 1, torch.float),
            (2, 1000, 8, 128, 1, 0.1, torch.float),
            (3, 1024, 4, 128, 0.1, 1, torch.float),
            (4, 1024, 8, 128, 1, 10, torch.float),
            (4, 2048, 8, 64, 0.1, 1, torch.float)
        ]
    ]
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=torch.float32)
    beta = torch.rand(B, T, H, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, H, D, dtype=torch.float32)) / gate_logit_normalizer
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0))
    ref, ref_ht = recurrent_oja_ref(
        q=q.clone(),
        k=k.clone(),
        v=F.normalize(v.clone(), p=2, dim=-1).to(dtype),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    tri, tri_ht = fused_recurrent_gated_oja_rule(
        q=q.clone(),
        k=k.clone(),
        v=F.normalize(v.clone(), p=2, dim=-1).to(dtype),
        beta=beta.clone(),
        gv=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'gate_logit_normalizer', 'mask_p', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-gate_logit_normalizer{}-mask_p{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 1, 0.01, 0, torch.float16),
            (2, 500, 3, 60, 1, 1, 0, torch.float16),
            (2, 1000, 3, 64, 0.1, 1, 0.5, torch.float16),
            (3, 1024, 4, 100, 1, 0.1, 0, torch.float16),
            (4, 1024, 4, 128, 0.1, 1, 0, torch.float16),
        ]
    ]
)
def test_chunk_forward(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    mask_p: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=torch.float32)
    beta = torch.rand(B, T, H, dtype=dtype).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, H, D, dtype=torch.float32)) / gate_logit_normalizer
    g = g * (torch.rand_like(g) > mask_p)
    h0 = torch.randn(B, H, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0))
    ref, ref_ht = recurrent_oja_ref(
        q=q.clone(),
        k=k.clone(),
        v=F.normalize(v.clone(), p=2, dim=-1).to(dtype),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    tri, tri_ht = chunk_gated_oja_rule(
        q=q.clone(),
        k=k.clone(),
        v=F.normalize(v.clone(), p=2, dim=-1).to(dtype),
        beta=beta.clone(),
        gv=g.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'gate_logit_normalizer', 'mask_p', 'dtype'),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-D{}-scale{}-gate_logit_normalizer{}-mask_p{}-{}".format(*test)
        )
        for test in [
            (4, 4096, 4, 128, 1, 1, 0, torch.float16),
            (1, 4096, 1, 64, 1, 1, 0, torch.float16),
            (2, 4096, 3, 60, 1, 1, 0, torch.float16),
            (1, 65, 2, 64, 0.1, 1, 0, torch.float16),
        ]
    ]
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    mask_p: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)

    q = torch.rand(B, T, H, D, dtype=dtype)
    k = torch.rand(B, T, H, D, dtype=dtype)
    v = torch.rand(B, T, H, D, dtype=torch.float)
    beta = torch.rand(B, T, H, dtype=torch.float).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, H, D, dtype=torch.float)) / gate_logit_normalizer
    g = g * (torch.rand_like(g) > mask_p)
    h0 = torch.zeros(B, H, D, D, dtype=torch.float32)
    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, beta, g, h0))
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    print('================== Running forward and backward ==================')

    ref, ref_ht = recurrent_oja_ref(
        q=q.clone(),
        k=k.clone(),
        v=F.normalize(v.clone(), p=2, dim=-1),
        beta=beta.clone(),
        g=g.clone(),
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
    )

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    tri, tri_ht = chunk_gated_oja_rule(
        q=q.clone(),
        k=k.clone(),
        v=F.normalize(v.clone(), p=2, dim=-1).to(dtype),
        beta=beta.clone(),
        gv=g.clone(),
        scale=scale,
        output_final_state=True,
        initial_state=h0.clone(),
    )

    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = g.grad = beta.grad = h0.grad = None

    # breakpoint()

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('db', ref_dbeta, tri_dbeta, 0.02)
    assert_close('dg', ref_dg, tri_dg, 0.005)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'gate_logit_normalizer', 'dtype', 'chunk_size'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-gate{}-{}-chunk{}".format(*test))
        for chunk_size in [16, 32, 64]
        for test in [
            (1, 64, 2, 32, 0.1, 1.0, torch.float32, chunk_size),
        ]
    ],
)
def test_chunk_with_chunk_size(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
    chunk_size: int,
):
    torch.manual_seed(42)
    q = torch.rand(B, T, H, D, dtype=dtype, device=device)
    k = torch.rand(B, T, H, D, dtype=dtype, device=device)
    v = torch.rand(B, T, H, D, dtype=torch.float32, device=device)
    beta = torch.rand(B, T, H, dtype=torch.float32, device=device).sigmoid()
    g = F.logsigmoid(torch.rand(B, T, H, D, dtype=torch.float32, device=device)) / gate_logit_normalizer
    h0 = torch.zeros(B, H, D, D, dtype=torch.float32, device=device)
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    def run_ref():
        q_, k_, v_, beta_, g_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, beta, g, h0))
        o, ht = recurrent_oja_ref(
            q=q_,
            k=k_,
            v=F.normalize(v_, p=2, dim=-1),
            beta=beta_,
            g=g_,
            scale=scale,
            initial_state=h0_,
            output_final_state=True,
        )
        ((o * do).sum() + (ht * dht).sum()).backward()
        return o, ht, q_.grad, k_.grad, v_.grad, beta_.grad, g_.grad, h0_.grad

    def run_tri(chunk_size: int):
        q_, k_, v_, beta_, g_, h0_ = (x.detach().clone().requires_grad_(True) for x in (q, k, v, beta, g, h0))
        o, ht = chunk_gated_oja_rule(
            q=q_,
            k=k_,
            v=F.normalize(v_, p=2, dim=-1).to(dtype),
            beta=beta_,
            gv=g_,
            scale=scale,
            initial_state=h0_,
            output_final_state=True,
            chunk_size=chunk_size,
        )
        ((o * do).sum() + (ht * dht).sum()).backward()
        return o, ht, q_.grad, k_.grad, v_.grad, beta_.grad, g_.grad, h0_.grad

    ref_o, ref_ht, ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = run_ref()
    tri_o, tri_ht, tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = run_tri(chunk_size)

    assert_close(f'o@{chunk_size}', ref_o, tri_o, 0.005)
    assert_close(f'ht@{chunk_size}', ref_ht, tri_ht, 0.005)
    assert_close(f'dh0@{chunk_size}', ref_dh0, tri_dh0, 0.008)
    assert_close(f'dq@{chunk_size}', ref_dq, tri_dq, 0.008)
    assert_close(f'dk@{chunk_size}', ref_dk, tri_dk, 0.008)
    assert_close(f'dv@{chunk_size}', ref_dv, tri_dv, 0.008)
    assert_close(f'db@{chunk_size}', ref_dbeta, tri_dbeta, 0.01)
    assert_close(f'dg@{chunk_size}', ref_dg, tri_dg, 0.005)


@pytest.mark.parametrize(
    ('H', 'D', 'mask_p', 'cu_seqlens', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-mask_p{}-cu_seqlens{}-{}".format(*test))
        for test in [
            (4, 60, 0, [0, 96, 177], torch.float16),
            (16, 128, 0, [0, 256, 500, 1000], torch.float16),
            (4, 64, 0.5, [0, 256, 500, 1000], torch.float16),
            (4, 100, 0, [0, 15, 100, 300, 1200, 2000], torch.float16),
        ]
    ]
)
@pytest.mark.skipif(
    os.getenv('SKIP_TEST_CHUNK_VARLEN') == '1',
    reason='Skipping test_chunk_varlen because SKIP_TEST_CHUNK_VARLEN is set'
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    if is_intel_alchemist and D > 128:
        pytest.skip(reason='chunk_gated_oja_rule is not supported on alchemist for D>128')
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    # randomly split the sequence into N segments
    cu_seqlens = torch.LongTensor(cu_seqlens).to(device)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    # seq-first required for inputs with variable lengths
    q = torch.randn((1, T, H, D), dtype=dtype)
    k = torch.randn((1, T, H, D), dtype=dtype)
    v = F.normalize(torch.randn(1, T, H, D, dtype=torch.float32), p=2, dim=-1).to(dtype)
    g = F.logsigmoid(torch.rand(1, T, H, D, dtype=torch.float))
    g = g * (torch.rand_like(g) > mask_p)
    beta = torch.rand(1, T, H, dtype=torch.float32).sigmoid()
    h0 = torch.randn((N, H, D, D), dtype=torch.float32)

    q, k, v, beta, g, h0 = map(lambda x: x.to(device).requires_grad_(), (q, k, v, beta, g, h0))
    do = torch.randn_like(v)
    dht = torch.rand_like(h0)

    tri, tri_ht = chunk_gated_oja_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        beta=beta.clone(),
        gv=g.clone(),
        initial_state=h0.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_dbeta, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad
    q.grad = k.grad = v.grad = beta.grad = g.grad = h0.grad = None

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i = recurrent_oja_ref(
            q=q[:, cu_seqlens[i]:cu_seqlens[i+1]],
            k=k[:, cu_seqlens[i]:cu_seqlens[i+1]],
            v=v[:, cu_seqlens[i]:cu_seqlens[i+1]],
            beta=beta[:, cu_seqlens[i]:cu_seqlens[i+1]],
            g=g[:, cu_seqlens[i]:cu_seqlens[i+1]],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)
    ref = torch.cat(ref, 1)
    ref_ht = torch.cat(ref_ht, 0)

    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_dbeta, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, beta.grad, g.grad, h0.grad

    assert_close('o', ref, tri, 0.005)
    assert_close('ht', ref_ht, tri_ht, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.007)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.007)
    assert_close('db', ref_dbeta, tri_dbeta, 0.015)
    assert_close('dg', ref_dg, tri_dg, 0.015)
    assert_close('dh0', ref_dh0, tri_dh0, 0.007)


def test_fused_recurrent_default_beta_gva():
    """`beta=None` must default to ones over the HV value heads; sizing it from
    q ([B, T, H]) makes the kernel read out of bounds under GVA (HV > H)."""
    torch.manual_seed(42)
    B, T, H, HV, D = 2, 64, 2, 4, 64
    q = torch.randn(B, T, H, D, dtype=torch.float32, device=device)
    k = torch.randn(B, T, H, D, dtype=torch.float32, device=device)
    v = F.normalize(torch.randn(B, T, HV, D, dtype=torch.float32, device=device), p=2, dim=-1)
    gv = F.logsigmoid(torch.randn(B, T, HV, D, dtype=torch.float32, device=device))

    o_default, ht_default = fused_recurrent_gated_oja_rule(
        q=q, k=k, v=v, gv=gv, beta=None, output_final_state=True,
    )
    o_ones, ht_ones = fused_recurrent_gated_oja_rule(
        q=q, k=k, v=v, gv=gv, beta=torch.ones(B, T, HV, dtype=torch.float32, device=device), output_final_state=True,
    )
    assert torch.equal(o_default, o_ones)
    assert torch.equal(ht_default, ht_ones)


def test_chunk_rejects_gva():
    """The chunk kernels index all inputs by the q/k head count, so HV > H must raise rather than
    return a tensor with H heads built from mis-strided values."""
    B, T, H, HV, D = 1, 64, 1, 2, 32
    q = torch.randn(B, T, H, D, device=device)
    k = F.normalize(torch.randn(B, T, H, D, device=device), p=2, dim=-1)
    v = torch.randn(B, T, HV, D, device=device)
    gv = F.logsigmoid(torch.randn(B, T, HV, D, device=device))
    beta = torch.rand(B, T, HV, device=device)
    with pytest.raises(ValueError, match="does not support GVA"):
        chunk_gated_oja_rule(q=q, k=k, v=v, gv=gv, beta=beta)


@pytest.mark.parametrize(
    'dtype',
    [
        pytest.param(torch.float16, id='fp16'),
        pytest.param(torch.bfloat16, id='bf16'),
    ],
)
def test_chunk_bwd_dvwg_h_large_state(dtype: torch.dtype):
    """Large-magnitude states must be promoted to FP32 before the gate-adjoint product in chunk_oja_bwd_dvwg_h."""
    torch.manual_seed(42)
    B, T, H, K, V = 1, 128, 2, 64, 64
    chunk_size = 64
    NT = T // chunk_size

    k = torch.randn(B, T, H, K, dtype=dtype, device=device)
    v = torch.randn(B, T, H, V, dtype=dtype, device=device)
    dk = torch.randn(B, T, H, K, dtype=dtype, device=device)
    gv = F.logsigmoid(torch.randn(B, T, H, V, dtype=torch.float32, device=device))
    # |h * dh| exceeds fp16's max (65504); signed states also expose bf16 product rounding
    h = (torch.randn(B, NT, H, K, V, dtype=torch.float32, device=device) * 256).to(dtype)
    dh = (torch.randn(B, NT, H, K, V, dtype=torch.float32, device=device) * 256).to(dtype)

    dv, dw, dgv_last = chunk_oja_bwd_dvwg_h(
        k=k,
        v=v,
        h=h,
        dh=dh,
        dk=dk,
        gv=gv,
        chunk_size=chunk_size,
    )

    # compute the float64 reference oracle on CPU for portability across hardware backends (e.g. Ascend)
    k64 = k.cpu().double().view(B, NT, chunk_size, H, K)
    v64 = v.cpu().double().view(B, NT, chunk_size, H, V)
    dk64 = dk.cpu().double().view(B, NT, chunk_size, H, K)
    gv64 = gv.cpu().double().view(B, NT, chunk_size, H, V)
    h64 = h.cpu().double()
    dh64 = dh.cpu().double()

    gv_last64 = gv64[:, :, -1]
    dv64 = torch.einsum('bnthk,bnhkv->bnthv', k64, dh64)
    dv64 = dv64 * (gv_last64[:, :, None] - gv64).exp()
    dw64 = -torch.einsum('bnthk,bnhkv->bnthv', dk64, h64)
    dgv_last64 = (h64 * dh64).sum(-2) * gv_last64.exp() + (dv64 * v64).sum(2)
    dgv_last64 = dgv_last64[:, :, None].expand(B, NT, chunk_size, H, V).reshape(B, T, H, V)

    assert torch.isfinite(dgv_last).all(), 'dgv_last contains non-finite values'
    torch.testing.assert_close(dgv_last.cpu(), dgv_last64.float(), rtol=1e-3, atol=0.5)
    assert_close('dv', dv64.reshape(B, T, H, V), dv.cpu(), 0.005)
    assert_close('dw', dw64.reshape(B, T, H, V), dw.cpu(), 0.005)


@pytest.mark.parametrize('op', [chunk_gated_oja_rule, fused_recurrent_gated_oja_rule])
@pytest.mark.parametrize('normalize', [False, True])
def test_normalization_alias(op, normalize: bool):
    torch.manual_seed(42)
    B, T, H, D = 1, 16, 2, 32
    q = torch.randn(B, T, H, D, dtype=torch.float32, device=device) * 2.0
    k = torch.randn(B, T, H, D, dtype=torch.float32, device=device) * 2.0
    v = F.normalize(torch.randn(B, T, H, D, dtype=torch.float32, device=device), p=2, dim=-1)
    gv = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=device))
    beta = torch.rand(B, T, H, dtype=torch.float32, device=device).sigmoid()

    o_explicit, ht_explicit = op(
        q=q,
        k=k,
        v=v,
        gv=gv,
        beta=beta,
        use_q_l2norm=normalize,
        use_k_l2norm=normalize,
        output_final_state=True,
    )
    o_alias, ht_alias = op(
        q=q,
        k=k,
        v=v,
        gv=gv,
        beta=beta,
        use_qk_l2norm_in_kernel=normalize,
        output_final_state=True,
    )
    torch.testing.assert_close(o_alias, o_explicit, rtol=0, atol=0)
    torch.testing.assert_close(ht_alias, ht_explicit, rtol=0, atol=0)
