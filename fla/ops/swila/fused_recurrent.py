# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Portions of this file are adapted from SwiLA:
#   Copyright (c) 2026 Hyun Dong Lee

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.swila.common import (
    BWD_BV_LIST,
    NUM_WARPS,
    compute_mean_and_negative_mi,
    compute_router_probs,
    fused_recurrent_swila_bwd_kernel_reduce,
    init_mi_stats,
    load_router_logits,
    mi_loss_bwd,
    prune_bwd_configs,
    update_mi_stats,
)
from fla.ops.utils import prepare_lens
from fla.ops.utils.op import unflatten_program_id
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, input_guard


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'STORE_U': lambda args: args['u'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BV in [2, 4, 8, 16, 32]
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
    ],
    key=['K', 'V', 'E', 'STORE_MI', 'APPLY_BETA_SIGMOID'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_swila_fwd_kernel(
    q,           # [B, T, H, K]
    k,           # [B, T, H, K]
    v,           # [B, T, H, V]
    beta,        # [B, T, H, V]
    pi_q,        # [B, T, H, V, E]
    pi_k,        # [B, T, H, V, E]
    o,           # [B, T, H, V]
    h0,          # [N, H, V, E, K]
    ht,          # [N, H, V, E, K]
    u,           # [B, T, H, V, E] prediction errors
    r_mean,      # [N, H, V, E]
    rho_mean,    # [N, H, V, E]
    mi_terms,    # [N, H, V]
    cu_seqlens,  # [N + 1]
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STORE_U: tl.constexpr,
    STORE_MI: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Each program owns a complete sequence for one head and a tile of value channels."""
    tl.static_assert((E == 1) | (E == 2) | (E == 4) | (E == 8))
    T = T.to(tl.int64)
    i_v, i_nh = unflatten_program_id(tl.cdiv(V, BV))
    i_n, i_h = i_nh // H, i_nh % H

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n * T

    o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
    o_k = tl.arange(0, BK).to(tl.int64)
    o_e = tl.arange(0, E).to(tl.int64)
    m_v = o_v < V
    m_k = o_k < K

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    o_v_start = (bos * H + i_h) * V + o_v
    p_v = v + o_v_start
    p_beta = beta + o_v_start
    p_o = o + o_v_start

    o_pi_start = o_v_start[:, None] * E + o_e[None, :]
    p_pi_q = pi_q + o_pi_start
    p_pi_k = pi_k + o_pi_start
    if STORE_U:
        p_u = u + o_pi_start

    m_ve = m_v[:, None]
    m_vek = m_v[:, None, None] & m_k[None, None, :]
    b_h = tl.zeros([BV, E, BK], dtype=tl.float32)
    o_h = ((i_nh * V + o_v[:, None, None]) * E + o_e[None, :, None]) * K + o_k[None, None, :]
    if USE_INITIAL_STATE:
        b_h += tl.load(h0 + o_h, mask=m_vek, other=0.0).to(tl.float32)

    if STORE_MI:
        b_r_stats = init_mi_stats(BV, E)
        b_rho_stats = init_mi_stats(BV, E)

    for _ in range(T):
        b_pi_k, b_pi_q = load_router_logits(p_pi_k, p_pi_q, m_ve)
        b_k = tl.load(p_k, mask=m_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=m_v, other=0).to(tl.float32)
        b_q = tl.load(p_q, mask=m_k, other=0).to(tl.float32) * scale
        b_beta = tl.load(p_beta, mask=m_v, other=0).to(tl.float32)
        if APPLY_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)

        b_u = b_v[:, None] - tl.sum(b_h * b_k[None, None, :], axis=2)
        b_r, b_rho = compute_router_probs(b_pi_k, b_pi_q, b_u, E)

        if STORE_MI:
            b_r_stats = update_mi_stats(b_r, b_r_stats)
            b_rho_stats = update_mi_stats(b_rho, b_rho_stats)
        if STORE_U:
            tl.store(p_u, b_u, mask=m_ve)
            p_u += H * V * E

        b_coef = b_beta[:, None] * b_r * b_u
        b_h += b_coef[:, :, None] * b_k[None, None, :]
        b_read = tl.sum(b_h * b_q[None, None, :], axis=2)
        b_o = tl.sum(b_rho * b_read, axis=1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_v)
        p_q += H * K
        p_k += H * K
        p_v += H * V
        p_o += H * V
        p_beta += H * V
        p_pi_q += H * V * E
        p_pi_k += H * V * E

    if STORE_MI:
        b_r_mean, b_r_neg_mi = compute_mean_and_negative_mi(b_r_stats, T.to(tl.float32))
        b_rho_mean, b_rho_neg_mi = compute_mean_and_negative_mi(b_rho_stats, T.to(tl.float32))
        o_term = i_nh * V + o_v
        o_mean = o_term[:, None] * E + o_e[None, :]
        tl.store(r_mean + o_mean, b_r_mean, mask=m_ve)
        tl.store(rho_mean + o_mean, b_rho_mean, mask=m_ve)
        tl.store(mi_terms + o_term, b_r_neg_mi + b_rho_neg_mi, mask=m_v)

    if STORE_FINAL_STATE:
        tl.store(ht + o_h, b_h, mask=m_vek)


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_DH0': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for BV in BWD_BV_LIST
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
    ],
    key=['K', 'V', 'E', 'USE_MI', 'APPLY_BETA_SIGMOID'],
    prune_configs_by={'early_config_prune': prune_bwd_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_swila_bwd_kernel(
    q,           # [B, T, H, K]
    k,           # [B, T, H, K]
    beta,        # [B, T, H, V]
    pi_q,        # [B, T, H, V, E]
    pi_k,        # [B, T, H, V, E]
    u,           # [B, T, H, V, E] prediction errors
    h0,          # [N, H, V, E, K]
    do,          # [B, T, H, V]
    dht,         # [N, H, V, E, K]
    r_mean,      # [N, H, V, E]
    rho_mean,    # [N, H, V, E]
    d_mi,        # scalar
    dq,          # [NV, B, T, H, K]
    dk,          # [NV, B, T, H, K]
    dv,          # [B, T, H, V]
    dbeta,       # [B, T, H, V]
    dpi_q,       # [B, T, H, V, E]
    dpi_k,       # [B, T, H, V, E]
    du,          # [B, T, H, V, E] prediction error gradients for replay
    dh0,         # [N, H, V, E, K]
    cu_seqlens,  # [N + 1]
    scale,
    mi_scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    E: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_MI: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_DH0: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """Propagate the memory adjoint in reverse, then replay to recover query and key gradients."""
    tl.static_assert((E == 1) | (E == 2) | (E == 4) | (E == 8))
    T = T.to(tl.int64)
    i_v, i_nh = unflatten_program_id(tl.cdiv(V, BV))
    i_n, i_h = i_nh // H, i_nh % H

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        all_bt = T
        T = eos - bos
    else:
        bos = i_n * T
        all_bt = B * T

    o_k = tl.arange(0, BK).to(tl.int64)
    o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
    o_e = tl.arange(0, E).to(tl.int64)
    m_k = o_k < K
    m_v = o_v < V
    m_ve = m_v[:, None]
    m_vek = m_v[:, None, None] & m_k[None, None, :]
    o_h = ((i_nh * V + o_v[:, None, None]) * E + o_e[None, :, None]) * K + o_k[None, None, :]

    if USE_MI:
        mi_factor = tl.load(d_mi).to(tl.float32) * mi_scale / tl.maximum(T.to(tl.float32), 1.0)
        o_mean = (i_nh * V + o_v[:, None]) * E + o_e[None, :]
        b_r_mean = tl.load(r_mean + o_mean, mask=m_ve, other=0.0)

    # reverse pass
    p_q = q + (bos * H + i_h) * K + o_k + (T - 1) * H * K
    p_k = k + (bos * H + i_h) * K + o_k + (T - 1) * H * K
    o_v_end = ((bos + T - 1) * H + i_h) * V + o_v
    p_do = do + o_v_end
    p_beta = beta + o_v_end
    o_pi_end = o_v_end[:, None] * E + o_e[None, :]
    p_pi_q = pi_q + o_pi_end
    p_pi_k = pi_k + o_pi_end
    p_u = u + o_pi_end

    p_dv = dv + o_v_end
    p_dbeta = dbeta + o_v_end
    p_dpi_k = dpi_k + o_pi_end
    p_dk = dk + ((i_v * all_bt + bos + T - 1) * H + i_h) * K + o_k
    p_du = du + o_pi_end

    b_dh = tl.zeros([BV, E, BK], dtype=tl.float32)
    if USE_FINAL_STATE_GRADIENT:
        b_dh += tl.load(dht + o_h, mask=m_vek, other=0.0).to(tl.float32)

    for _ in range(T):
        b_q = tl.load(p_q, mask=m_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=m_k, other=0).to(tl.float32)
        b_do = tl.load(p_do, mask=m_v, other=0).to(tl.float32)
        b_beta = tl.load(p_beta, mask=m_v, other=0).to(tl.float32)
        if APPLY_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)
        b_u = tl.load(p_u, mask=m_ve, other=0).to(tl.float32)
        b_pi_k, b_pi_q = load_router_logits(p_pi_k, p_pi_q, m_ve)
        b_r, b_rho = compute_router_probs(b_pi_k, b_pi_q, b_u, E)
        b_do_weighted = b_do[:, None] * b_rho
        b_dh += (b_q * scale)[None, None, :] * b_do_weighted[:, :, None]

        # the state update contributes the first term of dk
        b_coef = b_beta[:, None] * b_r * b_u
        b_dk = tl.sum(tl.sum(b_dh * b_coef[:, :, None], axis=0), axis=0)
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_k)

        b_dcoef = tl.sum(b_dh * b_k[None, None, :], axis=2)
        b_dbeta = tl.sum(b_dcoef * b_r * b_u, axis=1)
        if APPLY_BETA_SIGMOID:
            b_dbeta = b_dbeta * b_beta * (1.0 - b_beta)
        b_du = b_dcoef * b_beta[:, None] * b_r
        if E > 1:
            b_dr = b_dcoef * b_beta[:, None] * b_u
            if USE_MI:
                b_dr += mi_loss_bwd(b_r, b_r_mean, mi_factor)
            b_dpi_k = b_r * (b_dr - tl.sum(b_r * b_dr, axis=1, keep_dims=True))
            b_du -= b_dpi_k * b_u
            tl.store(p_dpi_k, b_dpi_k.to(p_dpi_k.dtype.element_ty), mask=m_ve)

        b_dv = tl.sum(b_du, axis=1)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_v)
        tl.store(p_dbeta, b_dbeta.to(p_dbeta.dtype.element_ty), mask=m_v)
        tl.store(p_du, b_du.to(p_du.dtype.element_ty), mask=m_ve)

        # u depends on the memory before the write
        b_dh -= b_k[None, None, :] * b_du[:, :, None]

        p_q -= H * K
        p_k -= H * K
        p_do -= H * V
        p_pi_q -= H * V * E
        p_beta -= H * V
        p_pi_k -= H * V * E
        p_u -= H * V * E
        p_dv -= H * V
        p_dbeta -= H * V
        p_dpi_k -= H * V * E
        p_dk -= H * K
        p_du -= H * V * E

    if STORE_DH0:
        tl.store(dh0 + o_h, b_dh.to(dh0.dtype.element_ty), mask=m_vek)

    # replay reads du and dk written by the reverse pass
    tl.debug_barrier()

    # replay the memory from h0 to recover the reads and the pre-update state
    if USE_MI:
        b_rho_mean = tl.load(rho_mean + o_mean, mask=m_ve, other=0.0)

    b_h = tl.zeros([BV, E, BK], dtype=tl.float32)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    o_v_start = (bos * H + i_h) * V + o_v
    p_do = do + o_v_start
    p_beta = beta + o_v_start
    o_pi_start = o_v_start[:, None] * E + o_e[None, :]
    p_pi_q = pi_q + o_pi_start
    p_pi_k = pi_k + o_pi_start
    p_u = u + o_pi_start

    p_dq = dq + ((i_v * all_bt + bos) * H + i_h) * K + o_k
    p_dk = dk + ((i_v * all_bt + bos) * H + i_h) * K + o_k
    p_dpi_q = dpi_q + o_pi_start
    p_du = du + o_pi_start

    if USE_INITIAL_STATE:
        b_h += tl.load(h0 + o_h, mask=m_vek, other=0.0).to(tl.float32)

    for _ in range(T):
        b_q = tl.load(p_q, mask=m_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=m_k, other=0).to(tl.float32)
        b_do = tl.load(p_do, mask=m_v, other=0).to(tl.float32)
        b_beta = tl.load(p_beta, mask=m_v, other=0).to(tl.float32)
        if APPLY_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)
        b_u = tl.load(p_u, mask=m_ve, other=0).to(tl.float32)
        b_pi_k, b_pi_q = load_router_logits(p_pi_k, p_pi_q, m_ve)
        b_r, b_rho = compute_router_probs(b_pi_k, b_pi_q, b_u, E)

        b_du = tl.load(p_du, mask=m_ve, other=0).to(tl.float32)

        # correct dk using the memory before the write
        b_dk = tl.load(p_dk, mask=m_k, other=0).to(tl.float32)
        b_dk -= tl.sum(tl.sum(b_du[:, :, None] * b_h, axis=0), axis=0)

        b_coef = b_beta[:, None] * b_r * b_u
        b_h += b_coef[:, :, None] * b_k[None, None, :]

        b_do_weighted = b_do[:, None] * b_rho
        b_dq = tl.sum(tl.sum(b_do_weighted[:, :, None] * b_h, axis=0), axis=0) * scale

        if E > 1:
            b_read = tl.sum(b_h * (b_q * scale)[None, None, :], axis=2)
            b_drho = b_do[:, None] * b_read
            if USE_MI:
                b_drho += mi_loss_bwd(b_rho, b_rho_mean, mi_factor)
            b_dpi_q = b_rho * (b_drho - tl.sum(b_rho * b_drho, axis=1, keep_dims=True))
            tl.store(p_dpi_q, b_dpi_q.to(p_dpi_q.dtype.element_ty), mask=m_ve)

        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m_k)
        tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m_k)

        p_q += H * K
        p_k += H * K
        p_do += H * V
        p_pi_q += H * V * E
        p_beta += H * V
        p_pi_k += H * V * E
        p_u += H * V * E
        p_dq += H * K
        p_dk += H * K
        p_dpi_q += H * V * E
        p_du += H * V * E


def fused_recurrent_swila_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    pi_q: torch.Tensor,
    pi_k: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_beta_sigmoid_in_kernel: bool,
    cu_seqlens: torch.LongTensor | None,
    store_u: bool,
    output_mi_loss: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    E = pi_q.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = max(triton.next_power_of_2(K), 16)

    o = torch.empty_like(v)
    final_state = q.new_empty(N, H, V, E, K, dtype=torch.float32) if output_final_state else None
    u = torch.empty_like(pi_q, dtype=torch.float32) if store_u else None

    use_mi = output_mi_loss and E > 1
    r_mean = rho_mean = mi_terms = None
    if use_mi:
        r_mean = q.new_empty(N, H, V, E, dtype=torch.float32)
        rho_mean = torch.empty_like(r_mean)
        mi_terms = q.new_empty(N, H, V, dtype=torch.float32)

    def grid(meta):
        return (triton.cdiv(V, meta['BV']) * N * H,)

    fused_recurrent_swila_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        beta=beta,
        pi_q=pi_q,
        pi_k=pi_k,
        o=o,
        h0=initial_state,
        ht=final_state,
        u=u,
        r_mean=r_mean,
        rho_mean=rho_mean,
        mi_terms=mi_terms,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        E=E,
        BK=BK,
        STORE_MI=use_mi,
        APPLY_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
    )

    mi_loss = None
    if use_mi:
        mi_loss = mi_terms.sum() * (0.5 / (B * H * V * math.log(E)))
    elif output_mi_loss:
        mi_loss = q.new_zeros((), dtype=torch.float32)
    return o, final_state, u, mi_loss, r_mean, rho_mean


def fused_recurrent_swila_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    beta: torch.Tensor,
    pi_q: torch.Tensor,
    pi_k: torch.Tensor,
    u: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    scale: float,
    output_dh0: bool,
    use_beta_sigmoid_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    r_mean: torch.Tensor | None = None,
    rho_mean: torch.Tensor | None = None,
    d_mi: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    B, T, H, K, V = *k.shape, do.shape[-1]
    E = pi_q.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = max(triton.next_power_of_2(K), 16)
    NV = triton.cdiv(V, min(BWD_BV_LIST))

    dq = q.new_empty(NV, *q.shape, dtype=torch.float32)
    dk = k.new_empty(NV, *k.shape, dtype=torch.float32)
    dv = q.new_empty(do.shape)
    dbeta = torch.empty_like(beta)
    dpi_q = torch.empty_like(pi_q) if E > 1 else torch.zeros_like(pi_q)
    dpi_k = torch.empty_like(pi_k) if E > 1 else torch.zeros_like(pi_k)
    du = torch.empty_like(u)
    dh0 = torch.empty_like(initial_state, dtype=torch.float32) if output_dh0 else None
    use_mi = d_mi is not None and E > 1

    def grid(meta):
        # only the first NV planes are valid for the tile size chosen by autotuning
        nonlocal NV
        NV = triton.cdiv(V, meta['BV'])
        return (NV * N * H,)

    fused_recurrent_swila_bwd_kernel[grid](
        q=q,
        k=k,
        beta=beta,
        pi_q=pi_q,
        pi_k=pi_k,
        u=u,
        h0=initial_state,
        do=do,
        dht=dht,
        r_mean=r_mean,
        rho_mean=rho_mean,
        d_mi=d_mi,
        dq=dq,
        dk=dk,
        dv=dv,
        dbeta=dbeta,
        dpi_q=dpi_q,
        dpi_k=dpi_k,
        du=du,
        dh0=dh0,
        cu_seqlens=cu_seqlens,
        scale=scale,
        mi_scale=0.5 / (B * H * V * math.log(E)) if use_mi else 0.0,
        T=T,
        B=B,
        H=H,
        K=K,
        V=V,
        E=E,
        BK=BK,
        USE_MI=use_mi,
        APPLY_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
    )

    dq_out, dk_out = torch.empty_like(q), torch.empty_like(k)
    BLOCK = 256
    grid_reduce = (triton.cdiv(q.numel(), BLOCK),)
    fused_recurrent_swila_bwd_kernel_reduce[grid_reduce](dq, dq_out, q.numel(), NV=NV, BLOCK=BLOCK)
    fused_recurrent_swila_bwd_kernel_reduce[grid_reduce](dk, dk_out, k.numel(), NV=NV, BLOCK=BLOCK)
    return dq_out, dk_out, dv, dbeta, dpi_q, dpi_k, dh0


class FusedRecurrentSwiLAFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        pi_q: torch.Tensor,
        pi_k: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        use_beta_sigmoid_in_kernel: bool,
        cu_seqlens: torch.LongTensor | None,
        output_mi_loss: bool,
        grad_enabled: bool,
    ):
        ctx.set_materialize_grads(False)

        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        else:
            q_rstd, k_rstd = None, None

        o, final_state, u, mi_loss, r_mean, rho_mean = fused_recurrent_swila_fwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            pi_q=pi_q,
            pi_k=pi_k,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            cu_seqlens=cu_seqlens,
            store_u=grad_enabled and any(ctx.needs_input_grad),
            output_mi_loss=output_mi_loss,
        )

        ctx.save_for_backward(q, q_rstd, k, k_rstd, beta, pi_q, pi_k, u, initial_state, cu_seqlens, r_mean, rho_mean)
        ctx.output_shape = o.shape
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel

        return o, final_state, mi_loss

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht, d_mi):
        q, q_rstd, k, k_rstd, beta, pi_q, pi_k, u, initial_state, cu_seqlens, r_mean, rho_mean = ctx.saved_tensors

        if do is None:
            do = q.new_zeros(ctx.output_shape)

        dq, dk, dv, dbeta, dpi_q, dpi_k, dh0 = fused_recurrent_swila_bwd(
            q=q,
            k=k,
            beta=beta,
            pi_q=pi_q,
            pi_k=pi_k,
            u=u,
            initial_state=initial_state,
            do=do,
            dht=dht,
            scale=ctx.scale,
            # input_guard may have copied an expanded initial state under no_grad
            output_dh0=ctx.needs_input_grad[7],
            use_beta_sigmoid_in_kernel=ctx.use_beta_sigmoid_in_kernel,
            cu_seqlens=cu_seqlens,
            r_mean=r_mean,
            rho_mean=rho_mean,
            d_mi=d_mi,
        )

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)

        return (
            dq.to(q), dk.to(k), dv, dbeta.to(beta), dpi_q.to(pi_q), dpi_k.to(pi_k),
            None, dh0, None, None, None, None, None, None,
        )


@torch.compiler.disable
def fused_recurrent_swila(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    pi_q: torch.Tensor,
    pi_k: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    output_mi_loss: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    r"""
    All tensors must be on the same device. Floating-point inputs support FP16, BF16 and FP32.

    Args:
        q (torch.Tensor):
            Queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            Keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            Values of shape `[B, T, H, V]` with the same dtype as `q` and `k`.
        beta (torch.Tensor):
            Update rates of shape `[B, T, H, V]`, shared across experts. Pass logits if `use_beta_sigmoid_in_kernel=True`.
        pi_q (torch.Tensor):
            Query routing logits of shape `[B, T, H, V, E]` for `E` in `{1, 2, 4, 8}`.
        pi_k (torch.Tensor):
            Key routing logits of shape `[B, T, H, V, E]`.
        scale (float, Optional):
            Positive query scale factor. Default: `None` (`1 / sqrt(K)`).
        initial_state (torch.Tensor, Optional):
            Initial state of shape `[N, H, V, E, K]` for `N` sequences. Default: `None` (zeros).
        output_final_state (bool, Optional):
            Whether to return the final state. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to L2-normalize queries and keys before the recurrence. Default: `False`.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether to apply sigmoid to beta logits in the kernel. Default: `False`.
        cu_seqlens (torch.Tensor, Optional):
            Cumulative sequence lengths of shape `[N + 1]` in int32 or int64 for packed inputs with `B = 1`.
            Nondecreasing offsets from 0 to `T`. Default: `None` (dense, `N = B`).
        output_mi_loss (bool, Optional):
            Whether to return the router mutual information loss. Default: `False`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]` with the same dtype as `q`.
        final_state (torch.Tensor, Optional):
            FP32 state of shape `[N, H, V, E, K]` if `output_final_state=True` else `None`.
        mi_loss (torch.Tensor, Optional):
            Unweighted negative normalized MI, averaged equally over nonempty sequences and both routers.
            An FP32 scalar if `output_mi_loss=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from fla.ops.swila import fused_recurrent_swila
        >>> B, T, H, K, V, E = 1, 128, 4, 32, 32, 4
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = F.normalize(torch.randn_like(q), dim=-1)
        >>> v = torch.randn(B, T, H, V, device='cuda')
        >>> beta = torch.rand_like(v)
        >>> pi_q = torch.randn(B, T, H, V, E, device='cuda')
        >>> pi_k = torch.randn_like(pi_q)
        >>> o, ht, _ = fused_recurrent_swila(q, k, v, beta, pi_q, pi_k, output_final_state=True)
        >>> cu_seqlens = q.new_tensor([0, 48, 128], dtype=torch.long)
        >>> o, _, mi_loss = fused_recurrent_swila(q, k, v, beta, pi_q, pi_k, cu_seqlens=cu_seqlens, output_mi_loss=True)
    """
    if q.ndim != 4 or q.shape != k.shape or q.numel() == 0:
        raise ValueError(f"q and k must have shape [B, T, H, K] with positive dimensions, got {q.shape} and {k.shape}.")
    B, T, H, K = q.shape
    if v.shape[:-1] != (B, T, H) or v.numel() == 0:
        raise ValueError(f"v must have shape [{B}, {T}, {H}, V] with V > 0, got {list(v.shape)}.")
    if beta.shape != v.shape:
        raise ValueError(f"beta must have shape {list(v.shape)}, got {list(beta.shape)}.")
    V = v.shape[-1]
    if pi_q.shape[:-1] != v.shape:
        raise ValueError(f"pi_q must have shape [{B}, {T}, {H}, {V}, E], got {list(pi_q.shape)}.")
    if pi_k.shape != pi_q.shape:
        raise ValueError(f"pi_k must have shape {list(pi_q.shape)}, got {list(pi_k.shape)}.")
    E = pi_q.shape[-1]
    if E not in [1, 2, 4, 8]:
        raise ValueError(f"The number of experts must be 1, 2, 4 or 8, got {E}.")

    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if not (q.dtype == k.dtype == v.dtype and q.dtype in supported_dtypes):
        raise ValueError(f"q, k and v must have the same dtype (FP16, BF16 or FP32), got {q.dtype}, {k.dtype} and {v.dtype}.")
    if beta.dtype not in supported_dtypes:
        raise ValueError(f"beta must be FP16, BF16 or FP32, got {beta.dtype}.")
    if pi_q.dtype not in supported_dtypes or pi_k.dtype not in supported_dtypes:
        raise ValueError(f"pi_q and pi_k must be FP16, BF16 or FP32, got {pi_q.dtype} and {pi_k.dtype}.")
    if not (q.device == k.device == v.device == beta.device == pi_q.device == pi_k.device):
        raise ValueError(
            f"Expected all inputs on {q.device}, got k={k.device}, v={v.device}, beta={beta.device}, "
            f"pi_q={pi_q.device} and pi_k={pi_k.device}.",
        )

    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {B} when using `cu_seqlens`. "
                "Please flatten variable-length inputs before processing.",
            )
        if cu_seqlens.ndim != 1 or len(cu_seqlens) < 2:
            raise ValueError(f"`cu_seqlens` must be 1D with at least two offsets, got shape {list(cu_seqlens.shape)}.")
        if cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"`cu_seqlens` must be int32 or int64, got {cu_seqlens.dtype}.")
        if cu_seqlens.device != q.device:
            raise ValueError(f"`cu_seqlens` must be on {q.device}, got {cu_seqlens.device}.")
    if initial_state is not None:
        N = B if cu_seqlens is None else len(cu_seqlens) - 1
        if initial_state.shape != (N, H, V, E, K):
            raise ValueError(f"initial_state must have shape {[N, H, V, E, K]}, got {list(initial_state.shape)}.")
        if initial_state.dtype not in supported_dtypes:
            raise ValueError(f"initial_state must be FP16, BF16 or FP32, got {initial_state.dtype}.")
        if initial_state.device != q.device:
            raise ValueError(f"initial_state must be on {q.device}, got {initial_state.device}.")

    if scale is None:
        scale = K ** -0.5
    else:
        assert scale > 0, "scale must be positive"
    o, final_state, mi_loss = FusedRecurrentSwiLAFunction.apply(
        q,
        k,
        v,
        beta,
        pi_q,
        pi_k,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
        cu_seqlens,
        output_mi_loss,
        torch.is_grad_enabled(),
    )
    if cu_seqlens is not None and output_mi_loss and E > 1:
        # packed inputs have B=1, so let autograd apply the nonempty sequence count to both loss and d_mi
        mi_loss = mi_loss / prepare_lens(cu_seqlens).count_nonzero()
    return o, final_state, mi_loss
