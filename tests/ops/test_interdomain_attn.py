# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from fla.ops.interdomain_attn import (
    chunk_interdomain_attn,
    fused_recurrent_interdomain_attn,
    naive_chunk_interdomain_attn,
    naive_recurrent_interdomain_attn,
)
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets
from fla.utils import IS_NVIDIA, assert_close, device, device_torch_lib

_GPU_ONLY = pytest.mark.skipif(not IS_NVIDIA, reason='Interdomain Attention Triton kernels require an NVIDIA GPU')


def _complex128_literal_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Independent complex128 literal recurrence materializing `2 * Re(C_tilde @ [h_k^T | h_v])`."""
    B, T, H, K = q.shape
    Hkv, M = log_decay.shape[0], log_decay.shape[1]
    V = v.shape[3]
    G = H // Hkv
    lam = torch.exp(torch.view_as_complex(log_decay.to(torch.float64).contiguous()))
    c_tilde = torch.view_as_complex(readout.to(torch.float64).contiguous())
    bounds = [(0, T)] if cu_seqlens is None else list(zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True))
    outs, f_hk, f_hv = [], [], []
    for s, (bos, eos) in enumerate(bounds):
        bs = B if cu_seqlens is None else 1
        if initial_state is None:
            hk = torch.zeros((bs, Hkv, K, M), device=q.device, dtype=torch.complex128)
            hv = torch.zeros((bs, Hkv, M, V), device=q.device, dtype=torch.complex128)
        else:
            hk0 = initial_state[0][s:s + 1] if cu_seqlens is not None else initial_state[0]
            hv0 = initial_state[1][s:s + 1] if cu_seqlens is not None else initial_state[1]
            hk = torch.view_as_complex(hk0.to(torch.float64).contiguous())
            hv = torch.view_as_complex(hv0.to(torch.float64).contiguous())
        seg_o = []
        for t in range(bos, eos):
            hk = hk * lam[None, :, None, :] + k[:, t, :, :, None].to(torch.float64)
            hv = lam[None, :, :, None] * hv + v[:, t, :, None, :].to(torch.float64)
            hk_h = hk.repeat_interleave(G, dim=1) if G > 1 else hk
            hv_h = hv.repeat_interleave(G, dim=1) if G > 1 else hv
            kv_cat = torch.cat((hk_h.transpose(-1, -2), hv_h), dim=-1)
            eff = 2.0 * torch.einsum('hnm,bhmc->bhnc', c_tilde, kv_cat).real
            score = torch.einsum('bhnk,bhk->bhn', eff[..., :K], q[:, t].to(torch.float64))
            seg_o.append(torch.einsum('bhn,bhnv->bhv', score, eff[..., K:]))
        outs.append(torch.stack(seg_o, dim=1))
        f_hk.append(torch.view_as_real(hk))
        f_hv.append(torch.view_as_real(hv))
    return torch.cat(outs, dim=1), (torch.cat(f_hk, dim=0), torch.cat(f_hv, dim=0))


def _make_inputs(
    B: int,
    T: int,
    H: int,
    Hkv: int,
    K: int,
    V: int,
    M: int,
    dtype: torch.dtype,
    *,
    dev: torch.device | str = device,
    decay_real: float = -0.05,
    phase_near_pi: bool = False,
    initial_state_mode: str = 'none',
    cu_seqlens: list[int] | None = None,
    requires_grad: bool = True,
    param_dtype: torch.dtype = torch.float32,
):
    q = F.normalize(torch.randn(B, T, H, K, device=dev, dtype=torch.float32), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, Hkv, K, device=dev, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = (torch.randn(B, T, Hkv, V, device=dev, dtype=torch.float32) * 0.5).to(dtype)

    log_decay = torch.empty((Hkv, M, 2), device=dev, dtype=param_dtype)
    log_decay[..., 0] = decay_real * (0.5 + torch.rand(Hkv, M, device=dev, dtype=param_dtype))
    if phase_near_pi:
        signs = torch.where(torch.arange(M, device=dev) % 2 == 0, 1.0, -1.0).to(param_dtype)
        log_decay[..., 1] = signs[None, :] * (math.pi - 0.02 * torch.rand(Hkv, M, device=dev, dtype=param_dtype))
    else:
        log_decay[..., 1] = (2.0 * torch.rand(Hkv, M, device=dev, dtype=param_dtype) - 1.0) * math.pi

    readout = (0.15 / math.sqrt(M)) * torch.randn(H, M, M, 2, device=dev, dtype=param_dtype)

    cu_t = torch.tensor(cu_seqlens, device=dev, dtype=torch.long) if cu_seqlens is not None else None
    N = B if cu_t is None else len(cu_seqlens) - 1

    if initial_state_mode == 'none':
        initial_state = None
    elif initial_state_mode == 'zero':
        initial_state = (
            torch.zeros(N, Hkv, K, M, 2, device=dev, dtype=param_dtype),
            torch.zeros(N, Hkv, M, V, 2, device=dev, dtype=param_dtype),
        )
    elif initial_state_mode == 'random':
        initial_state = (
            0.2 * torch.randn(N, Hkv, K, M, 2, device=dev, dtype=param_dtype),
            0.2 * torch.randn(N, Hkv, M, V, 2, device=dev, dtype=param_dtype),
        )
    else:
        raise ValueError(f"Unknown initial_state_mode: {initial_state_mode}")

    if requires_grad:
        q = q.requires_grad_(True)
        k = k.requires_grad_(True)
        v = v.requires_grad_(True)
        log_decay = log_decay.requires_grad_(True)
        readout = readout.requires_grad_(True)
        if initial_state is not None:
            initial_state = (initial_state[0].requires_grad_(True), initial_state[1].requires_grad_(True))

    return {
        'q': q,
        'k': k,
        'v': v,
        'log_decay': log_decay,
        'readout': readout,
        'initial_state': initial_state,
        'cu_seqlens': cu_t,
    }


def _compare_chunk_against_ref(
    inputs: dict,
    *,
    output_final_state: bool = True,
    loss_mode: str = 'joint',
    ref_fn=naive_chunk_interdomain_attn,
    out_tol: float = 0.002,
    grad_tol: float = 0.005,
):
    q, k, v = inputs['q'], inputs['k'], inputs['v']
    log_decay, readout = inputs['log_decay'], inputs['readout']
    initial_state, cu_seqlens = inputs['initial_state'], inputs['cu_seqlens']

    def _clone_pair(state):
        if state is None:
            return None
        return (
            state[0].detach().clone().requires_grad_(loss_mode != 'value_only'),
            state[1].detach().clone().requires_grad_(loss_mode != 'key_only'),
        )

    ref_args = (
        q.detach().clone().requires_grad_(True),
        k.detach().clone().requires_grad_(True),
        v.detach().clone().requires_grad_(True),
        log_decay.detach().clone().requires_grad_(True),
        readout.detach().clone().requires_grad_(True),
    )
    ref_h0 = _clone_pair(initial_state)

    tri_args = (
        q.detach().clone().requires_grad_(True),
        k.detach().clone().requires_grad_(True),
        v.detach().clone().requires_grad_(True),
        log_decay.detach().clone().requires_grad_(True),
        readout.detach().clone().requires_grad_(True),
    )
    tri_h0 = _clone_pair(initial_state)

    ref_o, ref_ht = ref_fn(
        q=ref_args[0],
        k=ref_args[1],
        v=ref_args[2],
        log_decay=ref_args[3],
        readout=ref_args[4],
        initial_state=ref_h0,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    tri_o, tri_ht = chunk_interdomain_attn(
        q=tri_args[0],
        k=tri_args[1],
        v=tri_args[2],
        log_decay=tri_args[3],
        readout=tri_args[4],
        initial_state=tri_h0,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )

    assert tri_o.dtype == q.dtype
    assert torch.isfinite(tri_o).all()
    assert_close('o', ref_o.float(), tri_o.float(), out_tol)
    if output_final_state:
        assert tri_ht is not None and ref_ht is not None
        for name, r_s, t_s in (('ht_k', ref_ht[0], tri_ht[0]), ('ht_v', ref_ht[1], tri_ht[1])):
            assert t_s.dtype == torch.float32
            assert torch.isfinite(t_s).all()
            assert_close(name, r_s.float(), t_s.float(), out_tol)
    else:
        assert tri_ht is None

    do = torch.randn_like(ref_o)
    dht_k = torch.randn_like(ref_ht[0]) if output_final_state else None
    dht_v = torch.randn_like(ref_ht[1]) if output_final_state else None

    def _loss(o_t, ht_t):
        if loss_mode == 'do_only':
            return (o_t.float() * do.float()).sum()
        if loss_mode == 'dht_only':
            return (ht_t[0] * dht_k).sum() + (ht_t[1] * dht_v).sum()
        if loss_mode == 'key_only':
            return (ht_t[0] * dht_k).sum()
        if loss_mode == 'value_only':
            return (ht_t[1] * dht_v).sum()
        if loss_mode == 'joint':
            val = (o_t.float() * do.float()).sum()
            if output_final_state:
                val = val + (ht_t[0] * dht_k).sum() + (ht_t[1] * dht_v).sum()
            return val
        raise ValueError(f"Unknown loss_mode: {loss_mode}")

    names = ['q', 'k', 'v', 'log_decay', 'readout']
    ref_tensors = list(ref_args)
    tri_tensors = list(tri_args)
    if initial_state is not None:
        for name, ref, tri in zip(('h0_k', 'h0_v'), ref_h0, tri_h0, strict=True):
            if ref.requires_grad:
                names.append(name)
                ref_tensors.append(ref)
                tri_tensors.append(tri)

    ref_grads = torch.autograd.grad(_loss(ref_o, ref_ht), ref_tensors, allow_unused=True)
    tri_grads = torch.autograd.grad(_loss(tri_o, tri_ht), tri_tensors, allow_unused=True)

    for name, r_g, t_g in zip(names, ref_grads, tri_grads, strict=True):
        if r_g is None:
            assert t_g is None or torch.allclose(t_g, torch.zeros_like(t_g))
            continue
        assert t_g is not None, f"Missing gradient for {name}"
        assert t_g.dtype == r_g.dtype
        assert torch.isfinite(t_g).all(), f"Non-finite gradient for {name}"
        assert_close('d' + name, r_g.float(), t_g.float(), grad_tol)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'Hkv', 'K', 'V', 'M', 'decay_real', 'cu_seqlens'),
    [
        pytest.param(2, 9, 2, 2, 4, 4, 3, -0.05, None, id='dense-mha'),
        pytest.param(1, 10, 4, 2, 4, 6, 3, -3.0, [0, 3, 10], id='varlen-gqa-strong-decay'),
    ],
)
def test_naive_fp64_equivalence_and_gradcheck(B, T, H, Hkv, K, V, M, decay_real, cu_seqlens):
    torch.manual_seed(42)
    inputs = _make_inputs(
        B=B,
        T=T,
        H=H,
        Hkv=Hkv,
        K=K,
        V=V,
        M=M,
        dtype=torch.float64,
        dev='cpu',
        decay_real=decay_real,
        phase_near_pi=True,
        initial_state_mode='random',
        cu_seqlens=cu_seqlens,
        requires_grad=True,
        param_dtype=torch.float64,
    )
    q, k, v = inputs['q'], inputs['k'], inputs['v']
    log_decay, readout = inputs['log_decay'], inputs['readout']
    h0_k, h0_v = inputs['initial_state']
    cu = inputs['cu_seqlens']

    rec_o, rec_ht = naive_recurrent_interdomain_attn(
        q=q,
        k=k,
        v=v,
        log_decay=log_decay,
        readout=readout,
        initial_state=(h0_k, h0_v),
        output_final_state=True,
        cu_seqlens=cu,
    )
    chk_o, chk_ht = naive_chunk_interdomain_attn(
        q=q,
        k=k,
        v=v,
        log_decay=log_decay,
        readout=readout,
        initial_state=(h0_k, h0_v),
        output_final_state=True,
        cu_seqlens=cu,
        chunk_size=4,
    )
    ora_o, ora_ht = _complex128_literal_oracle(
        q=q,
        k=k,
        v=v,
        log_decay=log_decay,
        readout=readout,
        initial_state=(h0_k, h0_v),
        cu_seqlens=cu,
    )
    assert (rec_o - chk_o).abs().max().item() < 1e-12
    assert (rec_ht[0] - chk_ht[0]).abs().max().item() < 1e-12
    assert (rec_ht[1] - chk_ht[1]).abs().max().item() < 1e-12
    assert (ora_o - chk_o).abs().max().item() < 1e-12
    assert (ora_ht[0] - chk_ht[0]).abs().max().item() < 1e-12
    assert (ora_ht[1] - chk_ht[1]).abs().max().item() < 1e-12

    do = torch.randn_like(ora_o)
    dht_k = torch.randn_like(ora_ht[0])
    dht_v = torch.randn_like(ora_ht[1])
    params = (q, k, v, log_decay, readout, h0_k, h0_v)
    ora_grads = torch.autograd.grad(
        (ora_o * do).sum() + (ora_ht[0] * dht_k).sum() + (ora_ht[1] * dht_v).sum(),
        params,
    )
    chk_grads = torch.autograd.grad(
        (chk_o * do).sum() + (chk_ht[0] * dht_k).sum() + (chk_ht[1] * dht_v).sum(),
        params,
    )
    for og, cg in zip(ora_grads, chk_grads, strict=True):
        assert (og - cg).abs().max().item() < 1e-12

    def _fn_rec(q_, k_, v_, ld_, ro_, hk_, hv_):
        o_, ht_ = naive_recurrent_interdomain_attn(
            q=q_,
            k=k_,
            v=v_,
            log_decay=ld_,
            readout=ro_,
            initial_state=(hk_, hv_),
            output_final_state=True,
            cu_seqlens=cu,
        )
        return o_, ht_[0], ht_[1]

    def _fn_chk(q_, k_, v_, ld_, ro_, hk_, hv_):
        o_, ht_ = naive_chunk_interdomain_attn(
            q=q_,
            k=k_,
            v=v_,
            log_decay=ld_,
            readout=ro_,
            initial_state=(hk_, hv_),
            output_final_state=True,
            cu_seqlens=cu,
            chunk_size=4,
        )
        return o_, ht_[0], ht_[1]

    assert torch.autograd.gradcheck(_fn_rec, params, eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(_fn_chk, params, eps=1e-6, atol=1e-4)


@_GPU_ONLY
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'Hkv', 'K', 'V', 'M', 'cu_seqlens'),
    [
        pytest.param(1, 129, 2, 1, 32, 32, 64, None, id="s4d-inv-large-phase"),
        pytest.param(2, 67, 4, 2, 32, 48, 16, None, id='dense-gqa-asym'),
        pytest.param(1, 70, 6, 2, 48, 32, 16, [0, 3, 67, 70], id='varlen-gqa3-asym'),
        pytest.param(2, 67, 2, 1, 80, 48, 80, None, id='dense-multi-tile-k80-m80'),
    ],
)
def test_complex128_literal_oracle_gpu(B, T, H, Hkv, K, V, M, cu_seqlens):
    """Compare Triton chunk (fwd+bwd) and fused_recurrent against the independent complex128 oracle."""
    torch.manual_seed(42)
    inputs = _make_inputs(
        B=B,
        T=T,
        H=H,
        Hkv=Hkv,
        K=K,
        V=V,
        M=M,
        dtype=torch.float32,
        decay_real=-0.2,
        phase_near_pi=True,
        initial_state_mode='random',
        cu_seqlens=cu_seqlens,
        requires_grad=True,
    )
    q, k, v = inputs['q'], inputs['k'], inputs['v']
    ld, ro = inputs['log_decay'], inputs['readout']
    hk0, hv0 = inputs['initial_state']
    cu = inputs['cu_seqlens']

    if T == 129:
        with torch.no_grad():
            ld[..., 0] = -0.05
            ld[..., 1] = 0.1 * M / math.pi * (M / (2 * torch.arange(M, device=device) + 1) - 1)

    ora_args = [
        t.detach().cpu().to(torch.float64).requires_grad_(True)
        for t in (q, k, v, ld, ro, hk0, hv0)
    ]
    cu_cpu = None if cu is None else cu.cpu()
    ora_o, ora_ht = _complex128_literal_oracle(
        q=ora_args[0],
        k=ora_args[1],
        v=ora_args[2],
        log_decay=ora_args[3],
        readout=ora_args[4],
        initial_state=(ora_args[5], ora_args[6]),
        cu_seqlens=cu_cpu,
    )
    do_cpu = torch.randn_like(ora_o)
    dht_k_cpu = torch.randn_like(ora_ht[0])
    dht_v_cpu = torch.randn_like(ora_ht[1])
    ora_loss = (ora_o * do_cpu).sum() + (ora_ht[0] * dht_k_cpu).sum() + (ora_ht[1] * dht_v_cpu).sum()
    ora_grads = torch.autograd.grad(ora_loss, ora_args)

    tri_o, tri_ht = chunk_interdomain_attn(
        q=q,
        k=k,
        v=v,
        log_decay=ld,
        readout=ro,
        initial_state=(hk0, hv0),
        output_final_state=True,
        cu_seqlens=cu,
    )
    tri_loss = (
        (tri_o * do_cpu.to(device=device, dtype=torch.float32)).sum()
        + (tri_ht[0] * dht_k_cpu.to(device=device, dtype=torch.float32)).sum()
        + (tri_ht[1] * dht_v_cpu.to(device=device, dtype=torch.float32)).sum()
    )
    tri_grads = torch.autograd.grad(tri_loss, (q, k, v, ld, ro, hk0, hv0))

    assert_close('chunk_o', ora_o.float(), tri_o.cpu().float(), 1e-4)
    assert_close('chunk_ht_k', ora_ht[0].float(), tri_ht[0].cpu().float(), 1e-4)
    assert_close('chunk_ht_v', ora_ht[1].float(), tri_ht[1].cpu().float(), 1e-4)
    for name, og, tg in zip(('dq', 'dk', 'dv', 'dlog_decay', 'dreadout', 'dh0_k', 'dh0_v'), ora_grads, tri_grads, strict=True):
        assert_close(name, og.float(), tg.cpu().float(), 2e-4)

    with torch.no_grad():
        rec_o, rec_ht = fused_recurrent_interdomain_attn(
            q=q.detach(),
            k=k.detach(),
            v=v.detach(),
            log_decay=ld.detach(),
            readout=ro.detach(),
            initial_state=(hk0.detach(), hv0.detach()),
            output_final_state=True,
            cu_seqlens=cu,
        )
    assert_close('fused_o', ora_o.float(), rec_o.cpu().float(), 1e-4)
    assert_close('fused_ht_k', ora_ht[0].float(), rec_ht[0].cpu().float(), 1e-4)
    assert_close('fused_ht_v', ora_ht[1].float(), rec_ht[1].cpu().float(), 1e-4)


def test_prelaunch_validation_rejections():
    torch.manual_seed(42)
    base = _make_inputs(1, 8, 4, 2, 16, 16, 8, torch.float32, dev='cpu', requires_grad=False)

    # empty segments, non-zero start, wrong end, and B > 1 with cu_seqlens
    for bad_cu in ([0, 4, 4, 8], [0, 0, 8], [1, 8], [0, 6]):
        with pytest.raises(ValueError):
            naive_recurrent_interdomain_attn(
                q=base['q'],
                k=base['k'],
                v=base['v'],
                log_decay=base['log_decay'],
                readout=base['readout'],
                cu_seqlens=torch.tensor(bad_cu, dtype=torch.long),
            )

    # CPU offsets can be checked against their mirror directly
    with pytest.raises(ValueError, match='match'):
        naive_chunk_interdomain_attn(
            q=base['q'],
            k=base['k'],
            v=base['v'],
            log_decay=base['log_decay'],
            readout=base['readout'],
            cu_seqlens=torch.tensor([0, 0, 8], dtype=torch.long),
            cu_seqlens_cpu=torch.tensor([0, 4, 8], dtype=torch.long),
        )
    with pytest.raises(ValueError, match='match'):
        naive_recurrent_interdomain_attn(
            q=base['q'],
            k=base['k'],
            v=base['v'],
            log_decay=base['log_decay'],
            readout=base['readout'],
            cu_seqlens=torch.tensor([0, 4, 8], dtype=torch.long),
            cu_seqlens_cpu=torch.tensor([0, 2, 8], dtype=torch.long),
        )

    b2 = _make_inputs(2, 8, 4, 2, 16, 16, 8, torch.float32, dev='cpu', requires_grad=False)
    with pytest.raises(ValueError, match='batch size 1'):
        naive_chunk_interdomain_attn(
            q=b2['q'],
            k=b2['k'],
            v=b2['v'],
            log_decay=b2['log_decay'],
            readout=b2['readout'],
            cu_seqlens=torch.tensor([0, 4, 8], dtype=torch.long),
        )

    # non-floating-point Q/K/V and non-positive dimensions must be rejected
    with pytest.raises(ValueError, match='floating-point'):
        naive_chunk_interdomain_attn(
            q=torch.ones(1, 4, 4, 16, dtype=torch.int64),
            k=torch.ones(1, 4, 2, 16, dtype=torch.int64),
            v=torch.ones(1, 4, 2, 16, dtype=torch.int64),
            log_decay=base['log_decay'],
            readout=base['readout'],
        )
    for bad_shape in (
        (0, 4, 4, 2, 16, 16),
        (1, 0, 4, 2, 16, 16),
        (1, 4, 0, 2, 16, 16),
        (1, 4, 4, 0, 16, 16),
        (1, 4, 4, 2, 0, 16),
        (1, 4, 4, 2, 16, 0),
    ):
        B_, T_, H_, Hkv_, K_, V_ = bad_shape
        with pytest.raises(ValueError, match='positive'):
            naive_chunk_interdomain_attn(
                q=torch.empty(B_, T_, H_, K_),
                k=torch.empty(B_, T_, Hkv_, K_),
                v=torch.empty(B_, T_, Hkv_, V_),
                log_decay=torch.full((Hkv_, 8, 2), -0.1),
                readout=torch.zeros(H_, 8, 8, 2),
            )

    # non-divisible GQA head counts and mismatched dimensions
    with pytest.raises(ValueError, match='divisible'):
        naive_recurrent_interdomain_attn(
            q=torch.randn(1, 4, 3, 16),
            k=torch.randn(1, 4, 2, 16),
            v=torch.randn(1, 4, 2, 16),
            log_decay=base['log_decay'],
            readout=torch.randn(3, 8, 8, 2),
        )
    with pytest.raises(ValueError):
        naive_recurrent_interdomain_attn(
            q=base['q'],
            k=base['k'][..., :-1],
            v=base['v'],
            log_decay=base['log_decay'],
            readout=base['readout'],
        )
    with pytest.raises(ValueError):
        naive_recurrent_interdomain_attn(
            q=base['q'],
            k=base['k'],
            v=base['v'],
            log_decay=base['log_decay'].to(torch.bfloat16),
            readout=base['readout'],
        )

    # gradient rejection in fused_recurrent_interdomain_attn (checked before device launch)
    grad_q = base['q'].clone().requires_grad_(True)
    with pytest.raises(NotImplementedError, match='inference-only'):
        fused_recurrent_interdomain_attn(
            q=grad_q,
            k=base['k'],
            v=base['v'],
            log_decay=base['log_decay'],
            readout=base['readout'],
        )
    h0 = (
        torch.zeros(1, 2, 16, 8, 2, requires_grad=True),
        torch.zeros(1, 2, 8, 16, 2),
    )
    with pytest.raises(NotImplementedError, match='inference-only'):
        fused_recurrent_interdomain_attn(
            q=base['q'],
            k=base['k'],
            v=base['v'],
            log_decay=base['log_decay'],
            readout=base['readout'],
            initial_state=h0,
        )


@pytest.mark.parametrize('op', [naive_chunk_interdomain_attn, naive_recurrent_interdomain_attn])
def test_naive_autocast_and_validation(op):
    torch.manual_seed(42)
    args = _make_inputs(1, 67, 4, 2, 16, 16, 8, torch.float32, dev='cpu')
    expected, state = op(**args, output_final_state=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out, final = op(**args, output_final_state=True)
    torch.testing.assert_close((out, final), (expected, state), rtol=0, atol=0)
    with pytest.raises(ValueError, match='cu_seqlens_cpu'):
        op(**args, cu_seqlens_cpu=torch.tensor([0, 67]))
    with pytest.raises(ValueError, match='two tensors'):
        op(**dict(args, initial_state=(None, None)))
    with pytest.raises(ValueError, match='FP64'):
        op(**dict(args, k=args['k'].double()))

    packed = _make_inputs(1, 3, 1, 1, 2, 2, 2, torch.float32, dev='cpu', cu_seqlens=[0, 1, 3])
    packed['q'] = packed['q'].detach().bfloat16().requires_grad_()
    q = packed['q']
    expected, state = op(**packed, output_final_state=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out, final = op(**packed, output_final_state=True)
    torch.testing.assert_close((out, final), (expected, state), rtol=0, atol=0)
    dq, = torch.autograd.grad(out.sum(), q)
    ref_dq, = torch.autograd.grad(expected.sum(), q)
    assert torch.isfinite(dq).all()
    torch.testing.assert_close(dq, ref_dq, rtol=0, atol=0)


@_GPU_ONLY
def test_interdomain_attn_rejects_fp16():
    args = _make_inputs(1, 8, 4, 2, 16, 16, 8, torch.float32, requires_grad=False)
    for op in (chunk_interdomain_attn, fused_recurrent_interdomain_attn):
        for name in ('q', 'k', 'v'):
            with pytest.raises(ValueError, match='BF16 or FP32'):
                op(**dict(args, **{name: args[name].half()}))


@_GPU_ONLY
def test_chunk_varlen_private_schedule():
    torch.manual_seed(42)
    args = _make_inputs(1, 66, 2, 1, 16, 16, 8, torch.float32, cu_seqlens=[0, 1, 66])
    cu = args['cu_seqlens']
    host = torch.tensor([0, 33, 66])
    expected = naive_chunk_interdomain_attn(**dict(args, cu_seqlens=host), output_final_state=True)
    # a stale device copy would need three chunks instead of the two scheduled on the host
    # corrupt the shared cache to verify that the operator builds a private schedule
    prepare_chunk_indices(host, 64).zero_()
    prepare_chunk_offsets(host, 64).zero_()
    out, state = chunk_interdomain_attn(**args, cu_seqlens_cpu=host, output_final_state=True)
    torch.testing.assert_close((out, state), expected, atol=2e-5, rtol=1e-4)
    cu[1] = 2
    host[1] = 0
    inputs = [args[name] for name in ('q', 'k', 'v', 'log_decay', 'readout')]
    grads = torch.autograd.grad(out.sum(), inputs)
    ref_grads = torch.autograd.grad(expected[0].sum(), inputs)
    torch.testing.assert_close(grads, ref_grads, atol=2e-5, rtol=1e-4)
    with pytest.raises(ValueError, match='increasing'):
        chunk_interdomain_attn(**args, cu_seqlens_cpu=host)
    ref, _ = naive_chunk_interdomain_attn(**args)
    actual, _ = chunk_interdomain_attn(**args)
    assert_close('o', ref, actual, 0.001)


@_GPU_ONLY
@torch.no_grad()
def test_chunk_ieee_precision():
    torch.manual_seed(42)
    args = _make_inputs(1, 65, 2, 1, 32, 32, 64, torch.float32, requires_grad=False)
    expected, _ = _complex128_literal_oracle(**args)
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        actual, _ = chunk_interdomain_attn(**args)
        torch.testing.assert_close(actual, expected.float(), atol=2e-5, rtol=1e-4)
        mantissa, exponent = torch.frexp(args['q'])
        rounded = torch.ldexp((mantissa * 2048).round() / 2048, exponent)
        control, _ = chunk_interdomain_attn(**dict(args, q=rounded))
        with pytest.raises(AssertionError):
            torch.testing.assert_close(control, expected.float(), atol=2e-5, rtol=1e-4)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@_GPU_ONLY
def test_mixed_precision_autocast():
    torch.manual_seed(42)
    args = _make_inputs(1, 67, 4, 2, 32, 48, 32, torch.float32)
    args['q'] = args['q'].detach().bfloat16().requires_grad_()
    with torch.autocast(device_type=args['q'].device.type, dtype=torch.bfloat16):
        _compare_chunk_against_ref(args, out_tol=0.006, grad_tol=0.012)
        with torch.no_grad():
            out, _ = fused_recurrent_interdomain_attn(**args)
            ref, _ = naive_recurrent_interdomain_attn(**args)
            assert out.dtype == args['q'].dtype
            assert_close('o', ref, out, 0.006)


@pytest.mark.parametrize('stride', [1, 2], ids=['contiguous', 'strided'])
@torch.no_grad()
def test_fused_recurrent_inplace_cu_seqlens_overlap(stride):
    torch.manual_seed(42)
    args = _make_inputs(1, 3, 1, 1, 2, 2, 2, torch.float32, initial_state_mode='zero', cu_seqlens=[0, 1, 3])
    hk, hv = args['initial_state']
    offsets = hk.view(torch.long).flatten()[::stride][:3]
    offsets.copy_(args['cu_seqlens'])
    before = (hk.clone(), hv.clone(), offsets.clone())
    args['cu_seqlens'] = offsets
    with pytest.raises(ValueError, match='overlap'):
        fused_recurrent_interdomain_attn(**args, inplace_final_state=True)
    torch.testing.assert_close((hk, hv, offsets), before, rtol=0, atol=0)


@_GPU_ONLY
@torch.no_grad()
def test_fused_recurrent_inplace_state():
    torch.manual_seed(42)
    args = _make_inputs(1, 3, 1, 1, 16, 16, 16, torch.float32, initial_state_mode='random', cu_seqlens=[0, 1, 3])
    hk, hv = args.pop('initial_state')
    cu = args.pop('cu_seqlens')
    host = cu.cpu()
    ref, final = naive_recurrent_interdomain_attn(**args, initial_state=(hk, hv), output_final_state=True, cu_seqlens=cu)
    out, state = fused_recurrent_interdomain_attn(
        args['q'], args['k'], args['v'], args['log_decay'], args['readout'], (hk, hv), False, cu, host,
        inplace_final_state=True,
    )
    assert state is None
    torch.testing.assert_close((out, hk, hv), (ref, *final), atol=2e-5, rtol=1e-4)
    with pytest.raises(ValueError, match='overlap'):
        fused_recurrent_interdomain_attn(**args, initial_state=(hk, hk), cu_seqlens=cu, inplace_final_state=True)
    args['v'] = hv.flatten()[1:97:2].view_as(args['v'])
    assert not args['v'].is_contiguous()
    with pytest.raises(ValueError, match='overlap'):
        fused_recurrent_interdomain_attn(**args, initial_state=(hk, hv), cu_seqlens=cu, inplace_final_state=True)
    args['v'] = hv.flatten()[1:49].view_as(args['v'])
    with pytest.raises(ValueError, match='overlap'):
        fused_recurrent_interdomain_attn(**args, initial_state=(hk, hv), cu_seqlens=cu, inplace_final_state=True)


@_GPU_ONLY
@pytest.mark.parametrize('target', ['h_k', 'h_v'])
@pytest.mark.parametrize('output_final_state', [True, False], ids=['out_state', 'no_out_state'])
def test_fused_recurrent_inplace_bumps_state_version(target, output_final_state):
    """In-place recurrent updates must bump autograd versions even after autotune cache warmup."""
    torch.manual_seed(42)
    args = _make_inputs(1, 1, 2, 1, 16, 16, 16, torch.float32, initial_state_mode='random', requires_grad=False)
    # warm autotune cache so pre/post hooks do not mask missing version increments
    with torch.no_grad():
        warm_state = (args['initial_state'][0].clone(), args['initial_state'][1].clone())
        fused_recurrent_interdomain_attn(
            q=args['q'],
            k=args['k'],
            v=args['v'],
            log_decay=args['log_decay'],
            readout=args['readout'],
            initial_state=warm_state,
            output_final_state=True,
            inplace_final_state=True,
        )

    hk = args['initial_state'][0].clone()
    hv = args['initial_state'][1].clone()
    saved = hk if target == 'h_k' else hv
    x = torch.randn_like(saved, requires_grad=True)
    y = (x * saved).sum()
    expected_grad = saved.clone()

    # out-of-place update must leave both state versions untouched
    v_before = (hk._version, hv._version)
    with torch.no_grad():
        fused_recurrent_interdomain_attn(
            q=args['q'],
            k=args['k'],
            v=args['v'],
            log_decay=args['log_decay'],
            readout=args['readout'],
            initial_state=(hk, hv),
            output_final_state=output_final_state,
            inplace_final_state=False,
        )
    assert (hk._version, hv._version) == v_before
    grad_ok, = torch.autograd.grad(y, x, retain_graph=True)
    torch.testing.assert_close(grad_ok, expected_grad, rtol=0, atol=0)

    # in-place update must bump both state versions and trigger autograd's modified-inplace check
    with torch.no_grad():
        fused_recurrent_interdomain_attn(
            q=args['q'],
            k=args['k'],
            v=args['v'],
            log_decay=args['log_decay'],
            readout=args['readout'],
            initial_state=(hk, hv),
            output_final_state=output_final_state,
            inplace_final_state=True,
        )
    assert hk._version > v_before[0]
    assert hv._version > v_before[1]
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        torch.autograd.grad(y, x)


@_GPU_ONLY
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'Hkv', 'K', 'V', 'M', 'dtype', 'decay_real', 'phase_near_pi', 'h0_mode', 'output_final_state'),
    [
        pytest.param(
            1, 1, 2, 2, 64, 64, 32, torch.float32, -0.05, False, 'random', True,
            id='T1-fp32-state', marks=pytest.mark.smoke,
        ),
        pytest.param(
            2, 63, 2, 2, 64, 64, 32, torch.float32, -0.0005, False, 'none', True,
            id='T63-slow-decay', marks=pytest.mark.smoke,
        ),
        pytest.param(
            1, 64, 4, 2, 64, 64, 64, torch.float32, -3.0, True, 'zero', True,
            id='T64-gqa-strong-decay-pi', marks=pytest.mark.smoke,
        ),
        pytest.param(
            2, 65, 2, 2, 96, 96, 64, torch.float32, -0.1, False, 'random', True,
            id='T65-d96-m64-fp32', marks=pytest.mark.smoke,
        ),
        pytest.param(1, 100, 4, 2, 64, 64, 64, torch.bfloat16, -0.0005, True, 'random', True, id='T100-bf16-gqa-slow-pi'),
        pytest.param(1, 100, 2, 2, 96, 96, 64, torch.bfloat16, -3.0, False, 'none', False, id='T100-bf16-d96-strong-nofinal'),
        pytest.param(1, 65, 2, 2, 48, 80, 32, torch.float32, -0.2, False, 'random', True, id='T65-asym-k48-v80'),
        pytest.param(1, 65, 6, 2, 16, 16, 8, torch.float32, -0.5, True, 'random', True, id='T65-gqa3-small-d16-m8'),
        pytest.param(1, 65, 2, 2, 64, 64, 96, torch.float32, -0.1, False, 'random', True, id='T65-m96-tiled-readout'),
        pytest.param(1, 65, 2, 1, 80, 48, 80, torch.float32, -10.0, False, 'random', True, id='m80-strong-decay'),
        pytest.param(2, 65, 4, 2, 96, 80, 96, torch.float32, -0.05, False, 'random', True, id='T65-b2-k96-m96-mild'),
        pytest.param(2, 65, 4, 2, 80, 80, 80, torch.float32, -0.1, True, 'random', True, id='T65-b2-k80-m80-mild-pi'),
        pytest.param(1, 63, 4, 2, 32, 64, 64, torch.bfloat16, -0.1, False, 'random', True, id='bf16-gqa'),
        pytest.param(1, 2000, 2, 2, 64, 64, 32, torch.bfloat16, -0.05, False, 'random', True, id='T2000-bf16-long'),
    ],
)
def test_chunk(B, T, H, Hkv, K, V, M, dtype, decay_real, phase_near_pi, h0_mode, output_final_state):
    torch.manual_seed(42)
    inputs = _make_inputs(
        B=B,
        T=T,
        H=H,
        Hkv=Hkv,
        K=K,
        V=V,
        M=M,
        dtype=dtype,
        decay_real=decay_real,
        phase_near_pi=phase_near_pi,
        initial_state_mode=h0_mode,
    )
    if decay_real == -10.0:
        with torch.no_grad():
            inputs['log_decay'][..., 0] = decay_real
    ref_fn = naive_recurrent_interdomain_attn if T <= 100 else naive_chunk_interdomain_attn
    out_tol, grad_tol = (0.001, 0.002) if dtype == torch.float32 else (0.006, 0.012)
    _compare_chunk_against_ref(
        inputs,
        output_final_state=output_final_state,
        loss_mode='joint',
        ref_fn=ref_fn,
        out_tol=out_tol,
        grad_tol=grad_tol,
    )


@_GPU_ONLY
@pytest.mark.parametrize('loss_mode', ['do_only', 'dht_only', 'joint', 'key_only', 'value_only'])
def test_chunk_loss_modes(loss_mode):
    torch.manual_seed(42)
    inputs = _make_inputs(
        B=2,
        T=70,
        H=4,
        Hkv=2,
        K=64,
        V=64,
        M=32,
        dtype=torch.float32,
        decay_real=-0.2,
        phase_near_pi=True,
        initial_state_mode='random',
    )
    _compare_chunk_against_ref(
        inputs,
        output_final_state=True,
        loss_mode=loss_mode,
        ref_fn=naive_recurrent_interdomain_attn,
        out_tol=0.001,
        grad_tol=0.002,
    )


@_GPU_ONLY
@pytest.mark.parametrize(
    ('cu_seqlens', 'H', 'Hkv', 'K', 'V', 'M', 'dtype', 'decay_real', 'h0_mode'),
    [
        pytest.param(
            [0, 1, 64, 129, 131], 2, 2, 64, 64, 32, torch.float32, -0.05, 'random',
            id='seg-1-63-65-2-fp32', marks=pytest.mark.smoke,
        ),
        pytest.param(
            [0, 1, 64, 129, 131], 4, 2, 96, 96, 64, torch.bfloat16, -0.0005, 'random',
            id='seg-1-63-65-2-bf16-gqa-d96',
        ),
        pytest.param(
            [0, 1, 64, 129, 131], 4, 2, 64, 48, 32, torch.float32, -3.0, 'none',
            id='seg-1-63-65-2-strong-decay-asym',
        ),
        pytest.param(
            [0, 1, 64, 129, 131], 4, 2, 96, 80, 80, torch.float32, -0.05, 'random',
            id='seg-1-63-65-2-k96-m80-mild',
        ),
        pytest.param(
            [0, 17, 83, 150], 4, 2, 80, 96, 96, torch.float32, -0.1, 'random',
            id='seg-17-66-67-k80-m96-mild',
        ),
    ],
)
def test_chunk_varlen(cu_seqlens, H, Hkv, K, V, M, dtype, decay_real, h0_mode):
    torch.manual_seed(42)
    inputs = _make_inputs(
        B=1,
        T=cu_seqlens[-1],
        H=H,
        Hkv=Hkv,
        K=K,
        V=V,
        M=M,
        dtype=dtype,
        decay_real=decay_real,
        phase_near_pi=True,
        initial_state_mode=h0_mode,
        cu_seqlens=cu_seqlens,
    )
    out_tol, grad_tol = (0.001, 0.002) if dtype == torch.float32 else (0.006, 0.012)
    _compare_chunk_against_ref(
        inputs,
        output_final_state=True,
        loss_mode='joint',
        ref_fn=naive_recurrent_interdomain_attn,
        out_tol=out_tol,
        grad_tol=grad_tol,
    )


@_GPU_ONLY
def test_chunk_varlen_cross_segment_isolation():
    """Perturbing one packed segment must not alter outputs, final states, or gradients of other segments."""
    torch.manual_seed(42)
    cu = [0, 1, 64, 129, 131]
    inputs = _make_inputs(
        B=1,
        T=cu[-1],
        H=4,
        Hkv=2,
        K=64,
        V=64,
        M=32,
        dtype=torch.float32,
        decay_real=-0.1,
        initial_state_mode='random',
        cu_seqlens=cu,
    )
    q, k, v = inputs['q'], inputs['k'], inputs['v']
    ld, ro = inputs['log_decay'], inputs['readout']
    hk0, hv0 = inputs['initial_state']
    cu_t = inputs['cu_seqlens']

    def _run(q_in, k_in, v_in, hk_in, hv_in):
        o, (ht_k, ht_v) = chunk_interdomain_attn(
            q=q_in,
            k=k_in,
            v=v_in,
            log_decay=ld,
            readout=ro,
            initial_state=(hk_in, hv_in),
            output_final_state=True,
            cu_seqlens=cu_t,
        )
        # loss depends only on segment 2 ([64:129])
        loss = (o[:, 64:129] ** 2).sum() + (ht_k[2] ** 2).sum() + (ht_v[2] ** 2).sum()
        dq, dk, dv, dhk0, dhv0 = torch.autograd.grad(loss, (q_in, k_in, v_in, hk_in, hv_in))
        return o.detach(), ht_k.detach(), ht_v.detach(), dq.detach(), dk.detach(), dv.detach(), dhk0.detach(), dhv0.detach()

    base_out = _run(q, k, v, hk0, hv0)
    for g in (base_out[3], base_out[4], base_out[5]):
        assert torch.equal(g[:, :64], torch.zeros_like(g[:, :64]))
        assert torch.equal(g[:, 129:], torch.zeros_like(g[:, 129:]))
    for idx in (0, 1, 3):
        assert torch.equal(base_out[6][idx], torch.zeros_like(base_out[6][idx]))
        assert torch.equal(base_out[7][idx], torch.zeros_like(base_out[7][idx]))

    # perturb segments 1 and 3; segment 2 outputs, states, and gradients must stay identical
    q2 = q.detach().clone()
    k2 = k.detach().clone()
    v2 = v.detach().clone()
    hk2 = hk0.detach().clone()
    hv2 = hv0.detach().clone()
    q2[:, 1:64] += 5.0
    k2[:, 129:131] -= 3.0
    v2[:, 1:64] *= -2.0
    hk2[1] += 4.0
    hv2[3] -= 4.0
    q2.requires_grad_(True)
    k2.requires_grad_(True)
    v2.requires_grad_(True)
    hk2.requires_grad_(True)
    hv2.requires_grad_(True)

    pert_out = _run(q2, k2, v2, hk2, hv2)
    assert torch.equal(base_out[0][:, 64:129], pert_out[0][:, 64:129])
    assert torch.equal(base_out[1][2], pert_out[1][2])
    assert torch.equal(base_out[2][2], pert_out[2][2])
    assert torch.equal(base_out[3][:, 64:129], pert_out[3][:, 64:129])
    assert torch.equal(base_out[4][:, 64:129], pert_out[4][:, 64:129])
    assert torch.equal(base_out[5][:, 64:129], pert_out[5][:, 64:129])
    assert torch.equal(base_out[6][2], pert_out[6][2])
    assert torch.equal(base_out[7][2], pert_out[7][2])


@_GPU_ONLY
@pytest.mark.parametrize('cu_seqlens', [None, [0, 3, 68]], ids=['dense', 'varlen'])
def test_chunk_and_fused_strided_inputs(cu_seqlens):
    """Check both operators on non-contiguous views."""
    torch.manual_seed(42)
    B, T = (2, 65) if cu_seqlens is None else (1, cu_seqlens[-1])
    inputs = _make_inputs(
        B=B,
        T=T,
        H=4,
        Hkv=2,
        K=64,
        V=64,
        M=32,
        dtype=torch.float32,
        decay_real=-0.1,
        initial_state_mode='random',
        cu_seqlens=cu_seqlens,
        requires_grad=False,
    )

    def _strided_view(t: torch.Tensor, dim: int) -> torch.Tensor:
        return torch.stack((t, torch.zeros_like(t)), dim=dim).select(dim, 0)

    q_s = _strided_view(inputs['q'], -1).requires_grad_(True)
    k_s = _strided_view(inputs['k'], -1).requires_grad_(True)
    v_s = _strided_view(inputs['v'], -1).requires_grad_(True)
    ld_s = _strided_view(inputs['log_decay'], 1).requires_grad_(True)
    ro_s = _strided_view(inputs['readout'], 1).requires_grad_(True)
    hk0_s = _strided_view(inputs['initial_state'][0], 1).requires_grad_(True)
    hv0_s = _strided_view(inputs['initial_state'][1], 1).requires_grad_(True)
    cu = inputs['cu_seqlens']

    for t in (q_s, k_s, v_s, ld_s, ro_s, hk0_s, hv0_s):
        assert not t.is_contiguous()

    tri_o, tri_ht = chunk_interdomain_attn(
        q=q_s,
        k=k_s,
        v=v_s,
        log_decay=ld_s,
        readout=ro_s,
        initial_state=(hk0_s, hv0_s),
        output_final_state=True,
        cu_seqlens=cu,
    )

    ref_args = [
        t.detach().clone().requires_grad_(True)
        for t in (q_s, k_s, v_s, ld_s, ro_s, hk0_s, hv0_s)
    ]
    ref_o, ref_ht = naive_recurrent_interdomain_attn(
        q=ref_args[0],
        k=ref_args[1],
        v=ref_args[2],
        log_decay=ref_args[3],
        readout=ref_args[4],
        initial_state=(ref_args[5], ref_args[6]),
        output_final_state=True,
        cu_seqlens=cu,
    )
    do = torch.randn_like(ref_o)
    dht_k = torch.randn_like(ref_ht[0])
    dht_v = torch.randn_like(ref_ht[1])
    tri_grads = torch.autograd.grad(
        (tri_o * do).sum() + (tri_ht[0] * dht_k).sum() + (tri_ht[1] * dht_v).sum(),
        (q_s, k_s, v_s, ld_s, ro_s, hk0_s, hv0_s),
    )
    contiguous = [t.contiguous() for t in (q_s, k_s, v_s, ld_s, ro_s, hk0_s, hv0_s)]
    cont_o, cont_ht = chunk_interdomain_attn(
        *contiguous[:5],
        initial_state=tuple(contiguous[5:]),
        output_final_state=True,
        cu_seqlens=cu,
    )
    torch.testing.assert_close((tri_o, tri_ht), (cont_o, cont_ht), atol=0, rtol=0)
    for repeat in range(2):
        grads = torch.autograd.grad((cont_o, *cont_ht), contiguous, (do, dht_k, dht_v), retain_graph=repeat == 0)
        torch.testing.assert_close(grads, tri_grads, atol=0, rtol=0)
    ref_grads = torch.autograd.grad(
        (ref_o * do).sum() + (ref_ht[0] * dht_k).sum() + (ref_ht[1] * dht_v).sum(),
        ref_args,
    )
    assert_close('o', ref_o, tri_o, 0.001)
    assert_close('ht_k', ref_ht[0], tri_ht[0], 0.001)
    assert_close('ht_v', ref_ht[1], tri_ht[1], 0.001)
    for name, rg, tg in zip(('dq', 'dk', 'dv', 'dlog_decay', 'dreadout', 'dh0_k', 'dh0_v'), ref_grads, tri_grads, strict=True):
        assert_close(name, rg, tg, 0.002)

    with torch.no_grad():
        qd, kd, vd = q_s.detach(), k_s.detach(), v_s.detach()
        ldd, rod = ld_s.detach(), ro_s.detach()
        hkd, hvd = hk0_s.detach(), hv0_s.detach()
        for t in (qd, kd, vd, ldd, rod, hkd, hvd):
            assert not t.is_contiguous()
        rec_o, rec_ht = fused_recurrent_interdomain_attn(
            q=qd,
            k=kd,
            v=vd,
            log_decay=ldd,
            readout=rod,
            initial_state=(hkd, hvd),
            output_final_state=True,
            inplace_final_state=False,
            cu_seqlens=cu,
        )
        dense_o, dense_ht = fused_recurrent_interdomain_attn(
            *contiguous[:5],
            initial_state=tuple(contiguous[5:]),
            output_final_state=True,
            cu_seqlens=cu,
        )
        torch.testing.assert_close((rec_o, rec_ht), (dense_o, dense_ht), atol=0, rtol=0)
        assert_close('fused_o', ref_o.detach(), rec_o, 0.001)
        assert_close('fused_ht_k', ref_ht[0].detach(), rec_ht[0], 0.001)
        assert_close('fused_ht_v', ref_ht[1].detach(), rec_ht[1], 0.001)
        with pytest.raises(ValueError, match='contiguous'):
            fused_recurrent_interdomain_attn(
                q=qd,
                k=kd,
                v=vd,
                log_decay=ldd,
                readout=rod,
                initial_state=(hkd, hvd),
                output_final_state=True,
                inplace_final_state=True,
                cu_seqlens=cu,
            )


@_GPU_ONLY
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'Hkv', 'K', 'V', 'M', 'dtype', 'cu_seqlens', 'inplace_final_state'),
    [
        pytest.param(2, 1, 4, 2, 64, 64, 64, torch.float32, None, False, id='decode-T1-gqa-fp32', marks=pytest.mark.smoke),
        pytest.param(
            2, 1, 4, 2, 96, 96, 64, torch.bfloat16, None, True,
            id='decode-T1-inplace-d96-bf16', marks=pytest.mark.smoke,
        ),
        pytest.param(2, 65, 2, 2, 64, 64, 32, torch.float32, None, False, id='multistep-T65-fp32'),
        pytest.param(1, 131, 4, 2, 64, 48, 32, torch.bfloat16, [0, 1, 64, 129, 131], True, id='varlen-inplace-asym'),
        pytest.param(1, 12, 2, 2, 64, 64, 96, torch.float32, None, False, id='multistep-m96-tiled'),
    ],
)
@torch.no_grad()
def test_fused_recurrent(B, T, H, Hkv, K, V, M, dtype, cu_seqlens, inplace_final_state):
    torch.manual_seed(42)
    inputs = _make_inputs(
        B=B,
        T=T,
        H=H,
        Hkv=Hkv,
        K=K,
        V=V,
        M=M,
        dtype=dtype,
        decay_real=-0.2,
        phase_near_pi=True,
        initial_state_mode='random',
        cu_seqlens=cu_seqlens,
        requires_grad=False,
    )
    h0 = inputs['initial_state']
    ref_o, ref_ht = naive_recurrent_interdomain_attn(
        q=inputs['q'],
        k=inputs['k'],
        v=inputs['v'],
        log_decay=inputs['log_decay'],
        readout=inputs['readout'],
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=inputs['cu_seqlens'],
    )
    chk_o, chk_ht = chunk_interdomain_attn(
        q=inputs['q'],
        k=inputs['k'],
        v=inputs['v'],
        log_decay=inputs['log_decay'],
        readout=inputs['readout'],
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=inputs['cu_seqlens'],
    )

    state_in = (h0[0].clone(), h0[1].clone())
    orig_ptrs = (state_in[0].data_ptr(), state_in[1].data_ptr())
    rec_o, rec_ht = fused_recurrent_interdomain_attn(
        q=inputs['q'],
        k=inputs['k'],
        v=inputs['v'],
        log_decay=inputs['log_decay'],
        readout=inputs['readout'],
        initial_state=state_in,
        output_final_state=True,
        inplace_final_state=inplace_final_state,
        cu_seqlens=inputs['cu_seqlens'],
    )

    tol = 0.001 if dtype == torch.float32 else 0.006
    assert_close('o_vs_naive', ref_o.float(), rec_o.float(), tol)
    assert_close('o_vs_chunk', chk_o.float(), rec_o.float(), tol)
    assert_close('ht_k', ref_ht[0], rec_ht[0], tol)
    assert_close('ht_v', ref_ht[1], rec_ht[1], tol)
    assert_close('ht_k_vs_chunk', chk_ht[0], rec_ht[0], tol)
    assert_close('ht_v_vs_chunk', chk_ht[1], rec_ht[1], tol)
    if inplace_final_state:
        assert rec_ht[0].data_ptr() == orig_ptrs[0]
        assert rec_ht[1].data_ptr() == orig_ptrs[1]
    else:
        assert torch.equal(state_in[0], h0[0])
        assert torch.equal(state_in[1], h0[1])


@_GPU_ONLY
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'Hkv', 'M', 'cu_seqlens', 'inplace_final_state'),
    [
        # M <= 32 across total in {15, 16, 64, 65}
        pytest.param(1, 15, 4, 2, 17, None, False, id='m17-tot15-dense-gqa'),
        pytest.param(1, 16, 4, 2, 17, [0, 5, 16], True, id='m17-tot16-varlen-inplace'),
        pytest.param(4, 16, 4, 2, 32, None, False, id='m32-tot64-batched-gqa'),
        pytest.param(1, 65, 2, 2, 32, [0, 1, 33, 65], True, id='m32-tot65-varlen-inplace'),
        # 32 < M <= 64 across total in {15, 16, 64, 65}
        pytest.param(1, 15, 4, 2, 33, [0, 7, 15], True, id='m33-tot15-varlen-inplace'),
        pytest.param(1, 16, 4, 2, 33, None, False, id='m33-tot16-dense-gqa'),
        pytest.param(1, 64, 4, 2, 48, [0, 17, 64], True, id='m48-tot64-varlen-inplace'),
        pytest.param(1, 65, 4, 2, 48, None, False, id='m48-tot65-dense-gqa'),
        pytest.param(1, 15, 2, 2, 64, None, True, id='m64-tot15-dense-inplace'),
        pytest.param(16, 1, 4, 2, 64, None, False, id='m64-tot16-batched-gqa'),
        pytest.param(2, 16, 4, 2, 64, None, False, id='m64-tot32-batched-gqa'),
        pytest.param(1, 33, 4, 2, 64, [0, 11, 33], True, id='m64-tot33-varlen-inplace'),
        pytest.param(4, 16, 4, 2, 64, None, True, id='m64-tot64-batched-inplace'),
        pytest.param(1, 65, 4, 2, 64, [0, 2, 65], False, id='m64-tot65-varlen-gqa'),
        # 64 < M <= 128 across total in {15, 16, 64, 65}
        pytest.param(1, 15, 4, 2, 65, None, False, id='m65-tot15-dense-gqa'),
        pytest.param(1, 16, 4, 2, 65, [0, 3, 16], True, id='m65-tot16-varlen-inplace'),
        pytest.param(1, 15, 2, 2, 96, [0, 4, 15], True, id='m96-tot15-varlen-inplace'),
        pytest.param(1, 16, 4, 2, 96, None, False, id='m96-tot16-dense-gqa'),
        pytest.param(1, 64, 4, 2, 96, None, False, id='m96-tot64-dense-gqa'),
        pytest.param(1, 15, 4, 2, 97, [0, 5, 15], True, id='m97-tot15-varlen-inplace'),
        pytest.param(1, 15, 4, 2, 128, None, True, id='m128-tot15-dense-inplace'),
        pytest.param(1, 16, 4, 2, 128, None, False, id='m128-tot16-dense-gqa'),
        pytest.param(1, 65, 4, 2, 128, [0, 19, 65], True, id='m128-tot65-varlen-inplace'),
        # M > 128 across total in {15, 16, 64, 65}
        pytest.param(1, 15, 4, 2, 129, [0, 6, 15], False, id='m129-tot15-varlen-gqa'),
        pytest.param(1, 16, 2, 2, 129, None, True, id='m129-tot16-dense-inplace'),
        pytest.param(1, 64, 4, 2, 130, None, False, id='m130-tot64-dense-gqa'),
        pytest.param(1, 65, 4, 2, 130, [0, 1, 64, 65], True, id='m130-tot65-varlen-inplace'),
    ],
)
@torch.no_grad()
def test_fused_recurrent_readout_dispatch_boundaries(B, T, H, Hkv, M, cu_seqlens, inplace_final_state):
    """Verify fused_recurrent parity across all readout dispatch boundaries."""
    torch.manual_seed(42)
    inputs = _make_inputs(
        B=B,
        T=T,
        H=H,
        Hkv=Hkv,
        K=32,
        V=32,
        M=M,
        dtype=torch.float32,
        decay_real=-0.1,
        phase_near_pi=True,
        initial_state_mode='random',
        cu_seqlens=cu_seqlens,
        requires_grad=False,
    )
    h0 = inputs['initial_state']
    ref_o, ref_ht = naive_recurrent_interdomain_attn(
        q=inputs['q'],
        k=inputs['k'],
        v=inputs['v'],
        log_decay=inputs['log_decay'],
        readout=inputs['readout'],
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=inputs['cu_seqlens'],
    )
    state_in = (h0[0].clone(), h0[1].clone())
    orig_ptrs = (state_in[0].data_ptr(), state_in[1].data_ptr())
    rec_o, rec_ht = fused_recurrent_interdomain_attn(
        q=inputs['q'],
        k=inputs['k'],
        v=inputs['v'],
        log_decay=inputs['log_decay'],
        readout=inputs['readout'],
        initial_state=state_in,
        output_final_state=True,
        inplace_final_state=inplace_final_state,
        cu_seqlens=inputs['cu_seqlens'],
    )
    assert_close('o', ref_o, rec_o, 0.001)
    assert_close('ht_k', ref_ht[0], rec_ht[0], 0.001)
    assert_close('ht_v', ref_ht[1], rec_ht[1], 0.001)
    if inplace_final_state:
        assert rec_ht[0].data_ptr() == orig_ptrs[0]
        assert rec_ht[1].data_ptr() == orig_ptrs[1]
    else:
        assert torch.equal(state_in[0], h0[0])
        assert torch.equal(state_in[1], h0[1])


@_GPU_ONLY
@pytest.mark.parametrize(
    ('T', 'M'),
    [(64, 32), (32, 64), (33, 64), (65, 64)],
    ids=['T64-M32', 'T32-M64', 'T33-M64', 'T65-M64'],
)
def test_chunk_autograd_routing_no_grad(T, M):
    """Grad-enabled inputs under torch.no_grad() must match reference with no grad_fn."""
    torch.manual_seed(42)
    inputs = _make_inputs(
        B=1,
        T=T,
        H=4,
        Hkv=2,
        K=32,
        V=32,
        M=M,
        dtype=torch.float32,
        decay_real=-0.1,
        initial_state_mode='random',
        requires_grad=True,
    )
    with torch.no_grad():
        ref_o, ref_ht = naive_recurrent_interdomain_attn(
            q=inputs['q'],
            k=inputs['k'],
            v=inputs['v'],
            log_decay=inputs['log_decay'],
            readout=inputs['readout'],
            initial_state=inputs['initial_state'],
            output_final_state=True,
        )
        tri_o, tri_ht = chunk_interdomain_attn(
            q=inputs['q'],
            k=inputs['k'],
            v=inputs['v'],
            log_decay=inputs['log_decay'],
            readout=inputs['readout'],
            initial_state=inputs['initial_state'],
            output_final_state=True,
        )
    assert not tri_o.requires_grad and tri_o.grad_fn is None
    assert not tri_ht[0].requires_grad and tri_ht[0].grad_fn is None
    assert not tri_ht[1].requires_grad and tri_ht[1].grad_fn is None
    assert_close('o', ref_o, tri_o, 0.001)
    assert_close('ht_k', ref_ht[0], tri_ht[0], 0.001)
    assert_close('ht_v', ref_ht[1], tri_ht[1], 0.001)


@_GPU_ONLY
@pytest.mark.parametrize('only_grad', ['readout', 'h_k0', 'h_v0'])
@pytest.mark.parametrize('M', [32, 64], ids=['M32', 'M64'])
def test_chunk_autograd_routing_single_leaf(only_grad, M):
    """Training when only readout, h_k0, or h_v0 requires grad must produce exact gradients."""
    torch.manual_seed(42)
    base = _make_inputs(
        B=2,
        T=65,
        H=4,
        Hkv=2,
        K=32,
        V=32,
        M=M,
        dtype=torch.float32,
        decay_real=-0.1,
        initial_state_mode='random',
        requires_grad=False,
    )

    def _run(op_fn):
        q = base['q'].clone()
        k = base['k'].clone()
        v = base['v'].clone()
        ld = base['log_decay'].clone()
        ro = base['readout'].clone().requires_grad_(only_grad == 'readout')
        hk0 = base['initial_state'][0].clone().requires_grad_(only_grad == 'h_k0')
        hv0 = base['initial_state'][1].clone().requires_grad_(only_grad == 'h_v0')
        leaf = {'readout': ro, 'h_k0': hk0, 'h_v0': hv0}[only_grad]
        o, ht = op_fn(
            q=q,
            k=k,
            v=v,
            log_decay=ld,
            readout=ro,
            initial_state=(hk0, hv0),
            output_final_state=True,
        )
        return o, ht, leaf

    ref_o, ref_ht, ref_leaf = _run(naive_recurrent_interdomain_attn)
    tri_o, tri_ht, tri_leaf = _run(chunk_interdomain_attn)

    do = torch.randn_like(ref_o)
    dht_k = torch.randn_like(ref_ht[0])
    dht_v = torch.randn_like(ref_ht[1])
    ref_loss = (ref_o * do).sum() + (ref_ht[0] * dht_k).sum() + (ref_ht[1] * dht_v).sum()
    tri_loss = (tri_o * do).sum() + (tri_ht[0] * dht_k).sum() + (tri_ht[1] * dht_v).sum()
    ref_grad, = torch.autograd.grad(ref_loss, ref_leaf)
    tri_grad, = torch.autograd.grad(tri_loss, tri_leaf)

    assert_close('o', ref_o, tri_o, 0.001)
    assert_close(f'd{only_grad}', ref_grad, tri_grad, 0.002)


@_GPU_ONLY
@torch.no_grad()
def test_prefill_then_step_continuation():
    torch.manual_seed(42)
    inputs = _make_inputs(
        B=2,
        T=70,
        H=4,
        Hkv=2,
        K=96,
        V=96,
        M=64,
        dtype=torch.bfloat16,
        decay_real=-0.05,
        initial_state_mode='random',
        requires_grad=False,
    )
    full_o, full_ht = chunk_interdomain_attn(
        q=inputs['q'],
        k=inputs['k'],
        v=inputs['v'],
        log_decay=inputs['log_decay'],
        readout=inputs['readout'],
        initial_state=inputs['initial_state'],
        output_final_state=True,
    )
    pre_o, state = chunk_interdomain_attn(
        q=inputs['q'][:, :65],
        k=inputs['k'][:, :65],
        v=inputs['v'][:, :65],
        log_decay=inputs['log_decay'],
        readout=inputs['readout'],
        initial_state=inputs['initial_state'],
        output_final_state=True,
    )
    step_outs = [pre_o]
    for t in range(65, 70):
        out_t, state = fused_recurrent_interdomain_attn(
            q=inputs['q'][:, t:t + 1],
            k=inputs['k'][:, t:t + 1],
            v=inputs['v'][:, t:t + 1],
            log_decay=inputs['log_decay'],
            readout=inputs['readout'],
            initial_state=state,
            output_final_state=True,
            inplace_final_state=True,
        )
        step_outs.append(out_t)
    cat_o = torch.cat(step_outs, dim=1)
    assert_close('o', full_o.float(), cat_o.float(), 0.006)
    assert_close('ht_k', full_ht[0], state[0], 0.006)
    assert_close('ht_v', full_ht[1], state[1], 0.006)


@_GPU_ONLY
@torch.no_grad()
def test_chunk_int64_large_buffer_addressing():
    """Verify tl.int64 element addressing when `q` and `k` exceed `2^31` elements."""
    free_bytes, _ = device_torch_lib.mem_get_info()
    if free_bytes < 18 * (1024 ** 3):
        pytest.skip(f"Skipping >2^31-element addressing regression test with only {free_bytes / 1024**3:.1f} GiB free")

    torch.manual_seed(42)
    # 16,777,280 * 128 = 2,147,491,840 > 2^31 elements in q and k (~13.8 GiB total forward VRAM).
    B, T, H, Hkv, K, V, M = 1, 16_777_280, 1, 1, 128, 16, 8
    split = 16_777_216
    q = torch.empty((B, T, H, K), device=device, dtype=torch.bfloat16).uniform_(-0.1, 0.1)
    k = torch.empty((B, T, Hkv, K), device=device, dtype=torch.bfloat16).uniform_(-0.1, 0.1)
    v = torch.empty((B, T, Hkv, V), device=device, dtype=torch.bfloat16).uniform_(-0.1, 0.1)
    assert q.numel() > 2 ** 31 and k.numel() > 2 ** 31

    log_decay = torch.empty((Hkv, M, 2), device=device, dtype=torch.float32)
    log_decay[..., 0] = -0.05
    log_decay[..., 1] = 0.2
    readout = (0.1 / math.sqrt(M)) * torch.randn(H, M, M, 2, device=device, dtype=torch.float32)
    cu_seqlens = torch.tensor([0, split, T], device=device, dtype=torch.long)

    o, (ht_k, ht_v) = chunk_interdomain_attn(
        q=q,
        k=k,
        v=v,
        log_decay=log_decay,
        readout=readout,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    # the second segment starts at element offset 2^31 in q and k
    ref_o, (ref_hk, ref_hv) = naive_chunk_interdomain_attn(
        q=q[:, split:],
        k=k[:, split:],
        v=v[:, split:],
        log_decay=log_decay,
        readout=readout,
        output_final_state=True,
    )
    assert torch.isfinite(o[:, split:]).all()
    assert_close('o_past_2e31_elems', ref_o.float(), o[:, split:].float(), 0.006)
    assert_close('ht_k_past_2e31_elems', ref_hk, ht_k[1:2], 0.006)
    assert_close('ht_v_past_2e31_elems', ref_hv, ht_v[1:2], 0.006)
