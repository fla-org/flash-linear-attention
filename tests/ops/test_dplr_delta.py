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

from fla.ops.generalized_delta_rule.dplr import chunk_dplr_delta_rule, fused_recurrent_dplr_delta_rule
from fla.ops.generalized_delta_rule.dplr.chunk_A_bwd import chunk_dplr_bwd_dqk_intra
from fla.ops.generalized_delta_rule.dplr.chunk_A_fwd import chunk_dplr_fwd_intra
from fla.ops.generalized_delta_rule.dplr.chunk_o_bwd import chunk_dplr_bwd_o
from fla.ops.rwkv6.chunk import chunk_rwkv6_fwd_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.utils import assert_close, device, device_platform


def recurrent_dplr_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
):
    q, k, v, a, b, gk = map(lambda x: x.transpose(1, 2).to(torch.float), (q, k, v, a, b, gk))

    B, H, T, K, V = *q.shape, v.shape[-1]
    o = torch.zeros_like(v)
    S = torch.zeros(B, H, K, V).to(v)
    if initial_state is not None:
        S = initial_state
    if scale is None:
        scale = K ** -0.5
    q = q * scale

    for i in range(T):
        _q = q[:, :, i]
        _k = k[:, :, i]
        _v = v[:, :, i].clone()
        a_i = a[:, :, i]
        b_i = b[:, :, i]
        # first matmul then decay in DPLR.
        _v2 = (S.clone() * a_i[..., None]).sum(-2)
        S = S.clone() * gk[:, :, i].exp()[..., None]
        S = S.clone() + _k.unsqueeze(-1) * _v.unsqueeze(-2) + b_i.unsqueeze(-1) * _v2.unsqueeze(-2)
        o[:, :, i] = torch.einsum('bhd,bhdm->bhm', _q, S)
    if not output_final_state:
        S = None
    o = o.transpose(1, 2)
    return o, S


def chunk_dplr_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor = None,
    output_final_state: bool = True,
    scale: float = None,
    chunk_size: int = 64,
):
    q, k, v, a, b, gk = map(lambda x: x.transpose(1, 2).to(torch.float), (q, k, v, a, b, gk))
    BT = chunk_size
    T = q.shape[-2]
    pad_len = (BT - (T % BT)) % BT

    q, k, v, a, b, gk = map(lambda x: F.pad(x, (0, 0, 0, pad_len)).to(torch.float), [q, k, v, a, b, gk])
    B, H, _, K, V = *q.shape, v.shape[-1]
    NT = q.shape[-2] // BT
    if scale is None:
        scale = K ** -0.5
    q = q * scale

    S = k.new_zeros(B, H, K, V)
    if initial_state is not None:
        S += initial_state

    # note that diagonal is masked.
    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=0)
    q, k, v, a, b, gk = map(lambda x: rearrange(x, 'b h (n c) d -> b h n c d', c=BT), [q, k, v, a, b, gk])
    gk_cumsum = gk.cumsum(-2)
    A_ab = torch.zeros(B, H, NT, BT, BT).to(q.device)
    A_qk = torch.zeros(B, H, NT, BT, BT).to(q.device)
    A_ak = torch.zeros(B, H, NT, BT, BT).to(q.device)
    A_qb = torch.zeros(B, H, NT, BT, BT).to(q.device)

    for i in range(BT):
        a_i = a[:, :, :, i, None]
        q_i = q[:, :, :, i, None]
        gk_i = gk_cumsum[:, :, :, i, None]
        mask = (torch.arange(BT) <= i).to(q.device)
        attn_i = (gk_i - gk_cumsum).masked_fill(~mask.unsqueeze(-1), float('-inf')).exp()
        A_qk[:, :, :, i, :] = (q_i * k * attn_i).sum(-1).clone()
        A_qb[:, :, :, i, :] = (q_i * b * attn_i).sum(-1).clone()
        mask = (torch.arange(BT) < i).to(q.device)
        # shift by one.
        attn_i = (gk_i - gk[:, :, :, i, None] - gk_cumsum).masked_fill(~mask.unsqueeze(-1), float('-inf')).exp()
        A_ab[:, :, :, i, :] = (a_i * b * attn_i).sum(-1).clone()
        A_ak[:, :, :, i, :] = (a_i * k * attn_i).sum(-1).clone()

    A_ab = A_ab
    for i in range(1, BT):
        A_ab[..., i, :i] = A_ab[..., i, :i].clone() + (A_ab[..., i, :, None].clone() * A_ab[..., :, :i].clone()).sum(-2)

    A_ab = A_ab + torch.eye(BT, dtype=torch.float, device=q.device)
    u = A_ab @ (A_ak @ v)
    w = A_ab @ ((gk_cumsum-gk).exp() * a)

    o = torch.zeros_like(v)
    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(0, NT):
        q_i, k_i, v_i, u_i, w_i, b_i = q[:, :, i], k[:, :, i], v[:, :, i], u[:, :, i], w[:, :, i], b[:, :, i]
        v2_i = u_i + w_i @ S
        o_1 = A_qk[:, :, i] @ v_i
        o_2 = A_qb[:, :, i] @ v2_i
        o_3 = (q_i * gk_cumsum[:, :, i].exp()) @ S
        o[:, :, i] = o_1 + o_2 + o_3
        decay = (gk_cumsum[:, :, i, -1, None] - gk_cumsum[:, :, i]).exp()
        S = S*gk_cumsum[:, :, i, -1, :, None].exp() + (k_i * decay).transpose(-1, -2) @ v_i + \
            (b_i * decay).transpose(-1, -2) @ v2_i

    S = None if output_final_state is False else S
    o = rearrange(o, 'b h n c d -> b h (n c) d')
    o = o[:, :, :T].transpose(1, 2)
    return o, S


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 1, torch.float),
            (2, 1024, 4, 60, 1, torch.float),
            (2, 1024, 8, 128, 1, torch.float),
            (2, 1024, 8, 128, 0.1, torch.float),
            (4, 2048, 8, 64, 0.1, torch.float),
            (2, 1024, 8, 128, 1, torch.float16),
        ]
    ],
)
def test_recurrent_fwd(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'
    os.environ['TORCH_CUDA_MATMUL_PRECISION'] = 'highest'
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = torch.rand(B, T, H, D, dtype=dtype)
    gk = torch.randn(B, T, H, D, dtype=torch.float)

    a = F.normalize(a, p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(gk) / 16

    h0 = torch.randn(B, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = map(lambda x: x.to(device).requires_grad_(False), (q, k, v, a, b, gk, h0))
    ref, ref_ht = chunk_dplr_delta_rule_ref(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        gk=gk.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    tri, tri_ht = recurrent_dplr_delta_rule_ref(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        gk=gk.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    assert_close('o', ref, tri, 0.001)
    assert_close('ht', ref_ht, tri_ht, 0.001)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-{}".format(*test))
        for test in [
            (1, 63, 1, 64, 1, torch.float),
            (2, 1024, 4, 60, 1, torch.float),
            (2, 1024, 8, 100, 1, torch.float),
            (2, 1024, 8, 128, 0.1, torch.float),
            (4, 2048, 8, 64, 0.1, torch.float),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    a = torch.rand(B, T, H, D, dtype=dtype)
    gk = torch.randn(B, T, H, D, dtype=torch.float)

    a = F.normalize(a, p=2, dim=-1)
    b = -a
    gk = F.logsigmoid(gk) / 4

    h0 = torch.randn(B, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = map(lambda x: x.to(device).requires_grad_(False), (q, k, v, a, b, gk, h0))
    ref, ref_ht = recurrent_dplr_delta_rule_ref(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        gk=gk.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )

    tri, tri_ht = fused_recurrent_dplr_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        gk=gk.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
    )
    assert_close('o', ref, tri, 0.002)
    assert_close('ht', ref_ht, tri_ht, 0.002)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'mask_p', 'gate_logit_normalizer', 'safe_gate',
     'lowerbound', 'scale', 'dtype', 'chunk_size', 'disable_recompute',),
    [
        pytest.param(
            *test,
            id="B{}-T{}-H{}-D{}-mask_p{}-gate_logit_normalizer{}-safe_gate{}-lowerbound{}-scale{}-dtype{}-chunk_size{}-disable_recompute{}".format(
                *test
            ),
        )
        for test in (
            [
                (1, 63, 1, 64, 0, 1, True, -5, 1, torch.float16, 16, False),
                (2, 1000, 3, 60, 0, 1, True, -5, 1, torch.float16, 16, False),
                (2, 1024, 3, 64, 0.5, 1, True, -5, 1, torch.float16, 16, False),
                (2, 1024, 4, 100, 0, 0.1, True, -5, 1, torch.float16, 16, False),
                (2, 1024, 3, 64, 0, 1, True, -5, 1, torch.float16, 32, False),
                (2, 1024, 4, 100, 0, 0.1, True, -0.61, 1, torch.float16, 64, False),
                (2, 1024, 4, 128, 0.5, 1, False, -5, 0.1, torch.float16, 16, False),
                (2, 1024, 4, 128, 0, 10, False, -5, 0.1, torch.float16, 16, False),
                (2, 100, 3, 60, 0, 1, False, -5, 1, torch.float16, 32, False),
                (2, 200, 3, 64, 0, 1, False, -5, 1, torch.float16, 64, False),
                (1, 63, 1, 64, 0, 1, True, -5, 1, torch.float16, 16, True),
                (2, 1024, 3, 64, 0.5, 1, True, -5, 1, torch.float16, 16, True),
            ]
        )
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    mask_p: float,
    gate_logit_normalizer: float,
    safe_gate: bool,
    lowerbound: float,
    scale: float,
    dtype: torch.dtype,
    chunk_size: int,
    disable_recompute: bool,
):
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    if safe_gate:
        u = F.normalize(torch.randn(B, T, H, D, dtype=dtype), dim=-1)
        a = -u
        b = u * torch.sigmoid(0.5 * torch.randn(B, T, H, D, dtype=dtype) - 0.19)
        gk = (-0.6065306597126334 if chunk_size == 64 else -5.0) \
            * torch.sigmoid(2 * torch.randn(B, T, H, D, dtype=torch.float) - 1.5)
        gk = gk * (torch.rand_like(gk) > mask_p)
    else:
        a = torch.rand(B, T, H, D, dtype=dtype)
        gk = torch.randn(B, T, H, D, dtype=torch.float)
        a = F.normalize(a, p=2, dim=-1)
        b = -a
        gk = F.logsigmoid(gk)
        gk = gk / gate_logit_normalizer
        gk = gk * (torch.rand_like(gk) > mask_p)

    h0 = torch.randn(B, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, a, b, gk, h0))
    ref, ref_ht = chunk_dplr_delta_rule_ref(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        gk=gk.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        chunk_size=chunk_size,
    )
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_da, ref_db, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, a.grad, b.grad, gk.grad, h0.grad
    q.grad = k.grad = v.grad = a.grad = b.grad = gk.grad = h0.grad = None

    tri, tri_ht = chunk_dplr_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        gk=gk.clone(),
        scale=scale,
        initial_state=h0.clone(),
        output_final_state=True,
        safe_gate=safe_gate,
        chunk_size=chunk_size,
        disable_recompute=disable_recompute,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_da, tri_db, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, a.grad, b.grad, gk.grad, h0.grad
    q.grad = k.grad = v.grad = a.grad = b.grad = gk.grad = h0.grad = None

    assert_close('o', ref, tri, 0.007)
    assert_close('ht', ref_ht, tri_ht, 0.008)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('da', ref_da, tri_da, 0.008)
    assert_close('db', ref_db, tri_db, 0.008)
    if gate_logit_normalizer >= 1 and ref_dg.norm() > 0.01:  # otherwise it is meaningless
        assert_close('dg', ref_dg, tri_dg, 0.008)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk_safe_gate_multihead_gradients():
    B, T, H, D = 1, 16, 3, 16
    dtype = torch.float16
    h = torch.arange(H, dtype=torch.float32).view(1, 1, H, 1)

    q = (1 + 0.1 * h).expand(B, T, H, D).to(dtype)
    k = (1 + 0.2 * h).expand(B, T, H, D).to(dtype)
    v = (1 + 0.3 * h).expand(B, T, H, D).to(dtype)
    a = F.normalize((0.5 + 0.1 * h).expand(B, T, H, D).to(dtype), p=2, dim=-1)
    b = -a
    gk = torch.full((B, T, H, D), -0.1, dtype=torch.float32)
    gk[:, :, 1, :] = -0.2
    gk[:, :, 2, :] = -0.3
    gk[:, :8, 0, :] = -5
    q, k, v, a, b, gk = (x.to(device) for x in (q, k, v, a, b, gk))

    gi, ge = chunk_rwkv6_fwd_cumsum(gk, 16, scale=RCP_LN2)
    Aab, Aqk, Aak, Aqb, qg, kg, ag, bg = chunk_dplr_fwd_intra(
        q=q,
        k=k,
        a=a,
        b=b,
        gi=gi,
        ge=ge,
        scale=1.0,
        chunk_size=16,
        safe_gate=True,
    )
    decay = torch.exp(gk[0, 8, :, 0])
    expected_Aqk = D * q[0, 8, :, 0].float() * k[0, 7, :, 0].float() * decay
    torch.testing.assert_close(Aqk[0, 8, :, 7].float(), expected_Aqk, rtol=2e-3, atol=2e-3)

    dAqk = torch.zeros_like(Aqk)
    dAqk[0, 8, :, 7] = 1
    dAqb = torch.zeros_like(Aqb)
    dAak = torch.zeros_like(Aak)
    dAab = torch.zeros_like(Aab)
    dqg = torch.zeros_like(qg)
    dkg = torch.zeros_like(kg)
    dag = torch.zeros_like(ag)
    dbg = torch.zeros_like(bg)
    dq, dk, da, db, dgk = chunk_dplr_bwd_dqk_intra(
        q=q,
        k=k,
        a=a,
        b=b,
        gi=gi,
        ge=ge,
        dAqk=dAqk,
        dAqb=dAqb,
        dAak=dAak,
        dAab=dAab,
        dqg=dqg,
        dkg=dkg,
        dag=dag,
        dbg=dbg,
        dgk_last=torch.zeros_like(gi),
        scale=1.0,
        chunk_size=16,
        safe_gate=True,
    )
    expected_dq = k[0, 7, :, 0].float() * decay
    torch.testing.assert_close(dq[0, 8, :, 0].float(), expected_dq, rtol=1e-2, atol=1e-2)

    tensors = [x.detach().clone().requires_grad_(True) for x in (q, k, v, a, b, gk)]
    q2, k2, v2, a2, b2, gk2 = tensors
    h0 = torch.zeros(B, H, D, D, dtype=torch.float32, device=device, requires_grad=True)
    o, ht = chunk_dplr_delta_rule(
        q2,
        k2,
        v2,
        a2,
        b2,
        gk2,
        scale=1.0,
        initial_state=h0,
        output_final_state=True,
        safe_gate=True,
        chunk_size=16,
    )
    (o.square().mean() + ht.square().mean()).backward()
    assert torch.isfinite(o).all() and torch.isfinite(ht).all()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (*tensors, h0))
    assert h0.grad.abs().max() > 0


@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
@pytest.mark.parametrize(
    ('lower_bound', 'chunk_size'),
    [(-0.6065306597126334, 64), (-5.0, 16)],
)
def test_chunk_default_chunk_size(lower_bound, chunk_size):
    B, T, H, D = 1, 500, 2, 64
    dtype = torch.float16
    torch.manual_seed(42)
    q = torch.randn(B, T, H, D, dtype=dtype)
    k = torch.randn(B, T, H, D, dtype=dtype)
    v = torch.randn(B, T, H, D, dtype=dtype)
    u = F.normalize(torch.randn(B, T, H, D, dtype=dtype), dim=-1)
    a = -u
    b = u * torch.sigmoid(0.5 * torch.randn(B, T, H, D, dtype=dtype) - 0.19)
    gk = lower_bound * torch.sigmoid(2 * torch.randn(B, T, H, D, dtype=torch.float) - 1.5)
    q, k, v, a, b, gk = map(lambda x: x.to(device).requires_grad_(False), (q, k, v, a, b, gk))

    out_default, ht_default = chunk_dplr_delta_rule(
        q=q, k=k, v=v, a=a, b=b, gk=gk, scale=1.0,
        output_final_state=True, lower_bound=lower_bound,
    )
    out_explicit, ht_explicit = chunk_dplr_delta_rule(
        q=q, k=k, v=v, a=a, b=b, gk=gk, scale=1.0,
        output_final_state=True, lower_bound=lower_bound, chunk_size=chunk_size,
    )
    assert_close('o', out_explicit, out_default, 0.002)
    assert_close('ht', ht_explicit, ht_default, 0.002)


@pytest.mark.parametrize(
    ('H', 'D', 'mask_p', 'gate_logit_normalizer', 'safe_gate', 'cu_seqlens', 'chunk_size', 'dtype'),
    [
        pytest.param(*test, id="H{}-D{}-mask_p{}-gate_logit_normalizer{}-safe_gate{}-cu_seqlens{}-chunk_size{}-{}".format(*test))
        for test in [
            (4, 64, 0, 1, True, [0, 15], 16, torch.float16),
            (4, 64, 0, 1, True, [0, 256, 500, 1000], 16, torch.float16),
            (4, 64, 0.5, 1, True, [0, 256, 500, 1000], 16, torch.float16),
            (4, 64, 0, 1, True, [0, 256, 500, 1000], 32, torch.float16),
            (4, 64, 0.5, 1, True, [0, 256, 500, 1000], 64, torch.float16),
            (4, 64, 0, 1, False, [0, 15], 32, torch.float16),
            (4, 64, 0, 1, False, [0, 64, 128, 192], 64, torch.float16),
            (4, 100, 0, 0.1, False, [0, 15, 100, 300, 1111, 1599, 2000], 64, torch.float16),
            (4, 100, 0, 10, False, [0, 15, 100, 300, 1111, 1599, 2000], 64, torch.float16),
        ]
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
@pytest.mark.smoke
def test_chunk_varlen(
    H: int,
    D: int,
    mask_p: float,
    gate_logit_normalizer: float,
    safe_gate: bool,
    cu_seqlens: list[int],
    chunk_size: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    os.environ['TRITON_F32_DEFAULT'] = 'ieee'

    N = len(cu_seqlens) - 1
    T = cu_seqlens[-1]
    cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)

    # seq-first required for inputs with variable lengths
    q = torch.randn(1, T, H, D, dtype=dtype)
    k = torch.randn(1, T, H, D, dtype=dtype)
    v = torch.randn(1, T, H, D, dtype=dtype)
    if safe_gate:
        u = F.normalize(torch.randn(1, T, H, D, dtype=dtype), dim=-1)
        a = -u
        b = u * torch.sigmoid(0.5 * torch.randn(1, T, H, D, dtype=dtype) - 0.19)
        gk = (-0.6065306597126334 if chunk_size == 64 else -5.0) \
            * torch.sigmoid(2 * torch.randn(1, T, H, D, dtype=torch.float) - 1.5)
        gk = gk * (torch.rand_like(gk) > mask_p)
    else:
        a = torch.rand(1, T, H, D, dtype=dtype)
        gk = torch.randn(1, T, H, D, dtype=torch.float)
        a = F.normalize(a, p=2, dim=-1)
        b = -a
        gk = F.logsigmoid(gk)
        gk = gk / gate_logit_normalizer
        gk = gk * (torch.rand_like(gk) > mask_p)
    h0 = torch.randn(N, H, D, D, dtype=torch.float)
    q, k, v, a, b, gk, h0 = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, a, b, gk, h0))

    tri, tri_ht = chunk_dplr_delta_rule(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        a=a.clone(),
        b=b.clone(),
        gk=gk.clone(),
        output_final_state=True,
        initial_state=h0.clone(),
        cu_seqlens=cu_seqlens,
        safe_gate=safe_gate,
        chunk_size=chunk_size,
    )
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward(retain_graph=True)
    tri_dq, tri_dk, tri_dv, tri_da, tri_db, tri_dg, tri_dh0 = q.grad, k.grad, v.grad, a.grad, b.grad, gk.grad, h0.grad
    q.grad = k.grad = v.grad = a.grad = b.grad = gk.grad = h0.grad = None

    ref = []
    ref_ht = []
    for i in range(N):
        ref_i, ref_ht_i = chunk_dplr_delta_rule_ref(
            q=q[:, cu_seqlens[i]:cu_seqlens[i+1]],
            k=k[:, cu_seqlens[i]:cu_seqlens[i+1]],
            v=v[:, cu_seqlens[i]:cu_seqlens[i+1]],
            a=a[:, cu_seqlens[i]:cu_seqlens[i+1]],
            b=b[:, cu_seqlens[i]:cu_seqlens[i+1]],
            gk=gk[:, cu_seqlens[i]:cu_seqlens[i+1]],
            initial_state=h0[i, None],
            output_final_state=True,
            chunk_size=chunk_size,
        )
        ref.append(ref_i)
        ref_ht.append(ref_ht_i)

    ref = torch.cat(ref, 1)
    ref_ht = torch.cat(ref_ht, 0)
    ((ref * do).sum() + (ref_ht * dht).sum()).backward(retain_graph=True)
    ref_dq, ref_dk, ref_dv, ref_da, ref_db, ref_dg, ref_dh0 = q.grad, k.grad, v.grad, a.grad, b.grad, gk.grad, h0.grad

    assert_close('o', ref, tri, 0.007)
    assert_close('ht', ref_ht, tri_ht, 0.008)
    assert_close('dq', ref_dq, tri_dq, 0.008)
    assert_close('dk', ref_dk, tri_dk, 0.008)
    assert_close('dv', ref_dv, tri_dv, 0.008)
    assert_close('da', ref_da, tri_da, 0.008)
    assert_close('db', ref_db, tri_db, 0.008)
    assert_close('dg', ref_dg, tri_dg, 0.008)
    assert_close('dh0', ref_dh0, tri_dh0, 0.008)


@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
@pytest.mark.parametrize(
    'dtype',
    [
        pytest.param(torch.float16, id='fp16-overflow'),
        pytest.param(torch.bfloat16, id='bf16-reduction'),
    ],
)
def test_chunk_bwd_o_gate_reduction_fp32(dtype: torch.dtype):
    """Gate reduction in chunk_dplr_bwd_o must multiply h * dh in FP32 to avoid FP16 overflow and BF16 rounding."""
    torch.manual_seed(42)
    B, T, H, K, V, BT = 1, 128, 2, 64, 128, 16
    NT = T // BT
    k = torch.randn(B, T, H, K, dtype=dtype, device=device) * 0.2
    b = torch.randn(B, T, H, K, dtype=dtype, device=device) * 0.2
    v = torch.randn(B, T, H, V, dtype=dtype, device=device) * 0.2
    v_new = torch.randn(B, T, H, V, dtype=dtype, device=device) * 0.2
    do = torch.randn(B, T, H, V, dtype=dtype, device=device) * 0.2
    dv = torch.randn(B, T, H, V, dtype=dtype, device=device) * 0.2
    w = torch.randn(B, T, H, K, dtype=dtype, device=device) * 0.2
    gk = -torch.rand(B, T, H, K, dtype=torch.float32, device=device) * 0.05
    # large chunk states overflow FP16 products and expose BF16 product rounding before the FP32 reduction
    h = (torch.randn(B, NT, H, K, V, dtype=torch.float32, device=device) * 128).to(dtype)
    dh = (torch.randn(B, NT, H, K, V, dtype=torch.float32, device=device) * 128).to(dtype)

    dq, dk, dw, db, dgk_last = chunk_dplr_bwd_o(
        k=k,
        b=b,
        v=v,
        v_new=v_new,
        gk=gk,
        do=do,
        h=h,
        dh=dh,
        dv=dv,
        w=w,
        chunk_size=BT,
    )

    # compute the FP64 reference on CPU to avoid accelerator FP64 limitations
    h64, dh64 = h.cpu().double(), dh.cpu().double()
    v64, v_new64 = v.cpu().double(), v_new.cpu().double()
    do64, dv64 = do.cpu().double(), dv.cpu().double()
    k64 = k.cpu().double().view(B, NT, BT, H, K)
    b64 = b.cpu().double().view(B, NT, BT, H, K)
    gk_last = gk.cpu().double().view(B, NT, BT, H, K)[:, :, -1]

    dq_ref = torch.einsum('bnthv,bnhkv->bnthk', do64.view(B, NT, BT, H, V), h64).reshape(B, T, H, K).float().to(device)
    dk_ref = torch.einsum('bnthv,bnhkv->bnthk', v64.view(B, NT, BT, H, V), dh64)
    dw_ref = torch.einsum('bnthv,bnhkv->bnthk', dv64.view(B, NT, BT, H, V), h64).reshape(B, T, H, K).float().to(device)
    db_ref = torch.einsum('bnthv,bnhkv->bnthk', v_new64.view(B, NT, BT, H, V), dh64)
    dgk_last_ref = (
        (h64 * dh64).sum(-1) * torch.exp2(gk_last)
        + (k64 * dk_ref).sum(2)
        + (b64 * db_ref).sum(2)
    ).float().to(device)

    assert torch.isfinite(dgk_last).all(), 'dgk_last contains non-finite values'
    torch.testing.assert_close(dgk_last, dgk_last_ref, rtol=1e-3, atol=0.1)
    assert_close('dq', dq_ref, dq, 0.006)
    assert_close('dk', dk_ref.reshape(B, T, H, K).float().to(device), dk, 0.006)
    assert_close('dw', dw_ref, dw, 0.006)
    assert_close('db', db_ref.reshape(B, T, H, K).float().to(device), db, 0.006)


@pytest.mark.parametrize(
    ('T', 'P', 'H', 'K', 'chunk_size', 'lower_bound', 'cu_seqlens', 'dtype'),
    [
        pytest.param(256, 200, 2, 64, 64, -0.6065306597126334, None, torch.bfloat16, id='T256-P200-BT64-bound-dense-bf16'),
        pytest.param(256, 200, 2, 64, 64, -0.6065306597126334, None, torch.float32, id='T256-P200-BT64-bound-dense-fp32'),
        pytest.param(300, 250, 2, 64, 64, -0.6065306597126334, [0, 100, 300], torch.bfloat16,
                     id='T300-P250-BT64-bound-varlen-bf16'),
        pytest.param(100, 70, 2, 64, 16, None, None, torch.bfloat16, id='T100-P70-BT16-nobound-dense-bf16'),
    ],
)
@pytest.mark.skipif(
    device_platform == 'intel',
    reason='Intel Triton Failure',
)
def test_chunk_safe_gate_causality(
    T: int,
    P: int,
    H: int,
    K: int,
    chunk_size: int,
    lower_bound: float | None,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    """Future gates must leave prefix outputs and prefix-loss gradients unchanged."""
    torch.manual_seed(42)
    bound = -0.6065306597126334 if lower_bound is None else lower_bound
    shape = (1, T, H, K)
    q = torch.randn(shape, dtype=dtype)
    k = torch.randn(shape, dtype=dtype)
    v = torch.randn(shape, dtype=dtype)
    u = F.normalize(torch.randn(shape, dtype=torch.float), dim=-1)
    a = (-u).to(dtype)
    b = (u * torch.sigmoid(torch.randn(shape))).to(dtype)
    gk = bound * torch.sigmoid(torch.randn(shape))
    q, k, v, a, b, gk = map(lambda x: x.to(device).requires_grad_(True), (q, k, v, a, b, gk))
    cu_seqlens_t = torch.tensor(cu_seqlens, dtype=torch.int64, device=device) if cu_seqlens is not None else None
    do = torch.randn(1, P, H, K, device=device)

    # strongest allowed decay after the prefix: the old midpoint anchor moved the most
    gk_edited = gk.detach().clone()
    gk_edited[:, P:] = bound
    assert not torch.equal(gk[:, P:], gk_edited[:, P:])

    outputs, grads = [], []
    for gk_i in (gk, gk_edited.requires_grad_(True)):
        o, _ = chunk_dplr_delta_rule(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            gk=gk_i,
            scale=1.0,
            cu_seqlens=cu_seqlens_t,
            safe_gate=True,
            lower_bound=lower_bound,
            chunk_size=chunk_size,
        )
        prefix = o[:, :P]
        outputs.append(prefix.detach())
        dq, dk, dv, da, db, dgk = torch.autograd.grad((prefix.float() * do).sum(), (q, k, v, a, b, gk_i))
        grads.append({'dq': dq, 'dk': dk, 'dv': dv, 'da': da, 'db': db, 'dgk': dgk})

    ref, tri = outputs
    assert torch.isfinite(ref).all() and torch.isfinite(tri).all()
    assert torch.equal(ref, tri), 'future gates changed prefix outputs'
    for name in grads[0]:
        ref_grad, tri_grad = grads[0][name][:, :P], grads[1][name][:, :P]
        assert torch.isfinite(ref_grad).all() and torch.isfinite(tri_grad).all(), name
        assert torch.equal(ref_grad, tri_grad), f'future gates changed {name} from a prefix-only loss'
