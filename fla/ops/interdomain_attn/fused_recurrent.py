# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.ops.interdomain_attn.chunk_fwd_readout import chunk_interdomain_attn_fwd_readout
from fla.ops.interdomain_attn.utils import (
    InterdomainState,
    check_state_overlap,
    validate_cu_seqlens,
    validate_initial_state,
    validate_interdomain_inputs,
)
from fla.ops.utils.op import exp, unflatten_program_id
from fla.utils import autotune_cache_kwargs, input_guard

NUM_WARPS = [4, 8]


# restore_value=['ht'] cannot handle None, and only ht aliasing h0 needs restoring between trials
def _make_restore_ht_hooks():
    saved: dict[str, torch.Tensor] = {}

    def pre_hook(kwargs, reset_only=False):
        ht = kwargs.get('ht')
        if ht is not None and ht is kwargs.get('h0') and not reset_only:
            saved['ht'] = ht.clone()

    def post_hook(kwargs, exception):
        ht = kwargs.get('ht')
        if ht is not None and ht is kwargs.get('h0') and 'ht' in saved:
            ht.copy_(saved.pop('ht'))

    return pre_hook, post_hook


_K_PRE_HOOK, _K_POST_HOOK = _make_restore_ht_hooks()
_V_PRE_HOOK, _V_POST_HOOK = _make_restore_ht_hooks()


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BK', 'BM'],
    pre_hook=_K_PRE_HOOK,
    post_hook=_K_POST_HOOK,
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'TOTAL', 'H', 'Hkv', 'K', 'M'])
def fused_recurrent_interdomain_attn_k_kernel(
    q,
    k,
    log_decay,
    h0,
    ht,
    a_part_r,
    a_part_i,
    cu_seqlens,
    T,
    TOTAL,
    H,
    Hkv,
    K,
    M,
    NK: tl.constexpr,
    NM: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_m, i_k, i_nh = unflatten_program_id(NM, NK)
    H_64 = tl.cast(H, tl.int64)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    K_64 = tl.cast(K, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    G = H // Hkv
    G_64 = H_64 // Hkv_64
    i_n = i_nh // Hkv_64
    i_kv = i_nh % Hkv_64

    total_64 = tl.cast(TOTAL, tl.int64)
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seg_len = eos - bos
    else:
        T_64 = tl.cast(T, tl.int64)
        bos = i_n * T_64
        seg_len = T_64

    o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
    o_m = i_m * BM + tl.arange(0, BM).to(tl.int64)
    m_k = o_k < K_64
    m_m = o_m < M_64
    m_km = m_k[:, None] & m_m[None, :]
    state_off = o_k[:, None] * M_64 + o_m[None, :]

    p_ell = log_decay + (i_kv * M_64 + o_m) * 2
    ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
    ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)
    mag = exp(ell_r)
    lam_r = tl.where(m_m, mag * tl.cos(ell_i), 0.0)
    lam_i = tl.where(m_m, mag * tl.sin(ell_i), 0.0)

    if USE_INITIAL_STATE:
        p_h0 = h0 + ((i_n * Hkv_64 + i_kv) * K_64 * M_64 + state_off) * 2
        b_hr = tl.load(p_h0, mask=m_km, other=0.0).to(tl.float32)
        b_hi = tl.load(p_h0 + 1, mask=m_km, other=0.0).to(tl.float32)
    else:
        b_hr = tl.zeros((BK, BM), dtype=tl.float32)
        b_hi = tl.zeros((BK, BM), dtype=tl.float32)

    for step in range(seg_len):
        t_abs = bos + tl.cast(step, tl.int64)
        p_k = k + (t_abs * Hkv_64 + i_kv) * K_64 + o_k
        b_k = tl.load(p_k, mask=m_k, other=0.0).to(tl.float32)

        new_hr = b_hr * lam_r[None, :] - b_hi * lam_i[None, :] + b_k[:, None]
        new_hi = b_hr * lam_i[None, :] + b_hi * lam_r[None, :]
        b_hr, b_hi = new_hr, new_hi

        for g_off in range(G):
            i_h = i_kv * G_64 + tl.cast(g_off, tl.int64)
            p_q = q + (t_abs * H_64 + i_h) * K_64 + o_k
            b_q = tl.load(p_q, mask=m_k, other=0.0).to(tl.float32)
            b_ar = tl.sum(b_q[:, None] * b_hr, axis=0)
            b_ai = tl.sum(b_q[:, None] * b_hi, axis=0)
            p_a = ((i_k * total_64 + t_abs) * H_64 + i_h) * M_64 + o_m
            tl.store(a_part_r + p_a, b_ar, mask=m_m)
            tl.store(a_part_i + p_a, b_ai, mask=m_m)

    if STORE_FINAL_STATE:
        p_ht = ht + ((i_n * Hkv_64 + i_kv) * K_64 * M_64 + state_off) * 2
        tl.store(p_ht, b_hr, mask=m_km)
        tl.store(p_ht + 1, b_hi, mask=m_km)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BM'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['TOTAL', 'M'])
def fused_recurrent_interdomain_attn_readout_kernel(
    a_r,
    a_i,
    readout,
    beta_r,
    beta_i,
    TOTAL,
    M,
    H: tl.constexpr,
    BM: tl.constexpr,
):
    i_h, i_t = unflatten_program_id(H)
    total_64 = tl.cast(TOTAL, tl.int64)
    H_64 = tl.cast(H, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    if i_t >= total_64:
        return

    o_m = tl.arange(0, BM).to(tl.int64)
    m_m = o_m < M_64
    p_a = (i_t * H_64 + i_h) * M_64 + o_m
    b_ar = tl.load(a_r + p_a, mask=m_m, other=0.0).to(tl.float32)
    b_ai = tl.load(a_i + p_a, mask=m_m, other=0.0).to(tl.float32)

    p_c = readout + ((i_h * M_64 + o_m[:, None]) * M_64 + o_m[None, :]) * 2
    m_mm = m_m[:, None] & m_m[None, :]
    b_cr = tl.load(p_c, mask=m_mm, other=0.0).to(tl.float32)
    b_ci = tl.load(p_c + 1, mask=m_mm, other=0.0).to(tl.float32)

    b_alpha = 2.0 * tl.sum(b_cr * b_ar[None, :] - b_ci * b_ai[None, :], axis=1)
    b_alpha = tl.where(m_m, b_alpha, 0.0)
    b_br = tl.sum(b_alpha[:, None] * b_cr, axis=0)
    b_bi = tl.sum(b_alpha[:, None] * b_ci, axis=0)

    tl.store(beta_r + p_a, b_br, mask=m_m)
    tl.store(beta_i + p_a, b_bi, mask=m_m)


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=w, num_stages=1)
        for w in NUM_WARPS
    ],
    key=['BV', 'BM'],
    pre_hook=_V_PRE_HOOK,
    post_hook=_V_POST_HOOK,
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'TOTAL', 'H', 'Hkv', 'V', 'M'])
def fused_recurrent_interdomain_attn_v_kernel(
    v,
    beta_r,
    beta_i,
    log_decay,
    h0,
    ht,
    o_part,
    cu_seqlens,
    T,
    TOTAL,
    H,
    Hkv,
    V,
    M,
    NV: tl.constexpr,
    NM: tl.constexpr,
    BV: tl.constexpr,
    BM: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_m, i_v, i_nh = unflatten_program_id(NM, NV)
    H_64 = tl.cast(H, tl.int64)
    Hkv_64 = tl.cast(Hkv, tl.int64)
    V_64 = tl.cast(V, tl.int64)
    M_64 = tl.cast(M, tl.int64)
    G = H // Hkv
    G_64 = H_64 // Hkv_64
    i_n = i_nh // Hkv_64
    i_kv = i_nh % Hkv_64

    total_64 = tl.cast(TOTAL, tl.int64)
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seg_len = eos - bos
    else:
        T_64 = tl.cast(T, tl.int64)
        bos = i_n * T_64
        seg_len = T_64

    o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
    o_m = i_m * BM + tl.arange(0, BM).to(tl.int64)
    m_v = o_v < V_64
    m_m = o_m < M_64
    m_mv = m_m[:, None] & m_v[None, :]
    state_off = o_m[:, None] * V_64 + o_v[None, :]

    p_ell = log_decay + (i_kv * M_64 + o_m) * 2
    ell_r = tl.load(p_ell, mask=m_m, other=0.0).to(tl.float32)
    ell_i = tl.load(p_ell + 1, mask=m_m, other=0.0).to(tl.float32)
    mag = exp(ell_r)
    lam_r = tl.where(m_m, mag * tl.cos(ell_i), 0.0)
    lam_i = tl.where(m_m, mag * tl.sin(ell_i), 0.0)

    if USE_INITIAL_STATE:
        p_h0 = h0 + ((i_n * Hkv_64 + i_kv) * M_64 * V_64 + state_off) * 2
        b_hr = tl.load(p_h0, mask=m_mv, other=0.0).to(tl.float32)
        b_hi = tl.load(p_h0 + 1, mask=m_mv, other=0.0).to(tl.float32)
    else:
        b_hr = tl.zeros((BM, BV), dtype=tl.float32)
        b_hi = tl.zeros((BM, BV), dtype=tl.float32)

    for step in range(seg_len):
        t_abs = bos + tl.cast(step, tl.int64)
        p_v = v + (t_abs * Hkv_64 + i_kv) * V_64 + o_v
        b_v = tl.load(p_v, mask=m_v, other=0.0).to(tl.float32)

        new_hr = b_hr * lam_r[:, None] - b_hi * lam_i[:, None] + b_v[None, :]
        new_hi = b_hr * lam_i[:, None] + b_hi * lam_r[:, None]
        b_hr, b_hi = new_hr, new_hi

        for g_off in range(G):
            i_h = i_kv * G_64 + tl.cast(g_off, tl.int64)
            p_b = (t_abs * H_64 + i_h) * M_64 + o_m
            b_br = tl.load(beta_r + p_b, mask=m_m, other=0.0).to(tl.float32)
            b_bi = tl.load(beta_i + p_b, mask=m_m, other=0.0).to(tl.float32)
            b_o = 2.0 * tl.sum(b_br[:, None] * b_hr - b_bi[:, None] * b_hi, axis=0)
            p_o = ((i_m * total_64 + t_abs) * H_64 + i_h) * V_64 + o_v
            tl.store(o_part + p_o, b_o.to(o_part.dtype.element_ty), mask=m_v)

    if STORE_FINAL_STATE:
        p_ht = ht + ((i_n * Hkv_64 + i_kv) * M_64 * V_64 + state_off) * 2
        tl.store(p_ht, b_hr, mask=m_mv)
        tl.store(p_ht + 1, b_hi, mask=m_mv)


@input_guard(no_guard_contiguous=('q', 'k', 'v', 'log_decay', 'readout', 'cu_seqlens'))
def fused_recurrent_interdomain_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    initial_state: InterdomainState | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    *,
    inplace_final_state: bool = False,
) -> tuple[torch.Tensor, InterdomainState | None]:
    """Inference-only fused recurrent Triton implementation of Interdomain Attention (§3.2).

    Each of `q`, `k` and `v` can independently use BF16 or FP32.

    Supports dense and packed inputs. Use `chunk_interdomain_attn` for training.

    Args:
        q (torch.Tensor):
            Query tensor of shape `[B, T, H, K]`.
        k (torch.Tensor):
            Normalized key-feature tensor of shape `[B, T, Hkv, K]`.
        v (torch.Tensor):
            Normalized value tensor of shape `[B, T, Hkv, V]`.
        log_decay (torch.Tensor):
            Complex log-decay parameters of shape `[Hkv, M, 2]` in FP32 (`Re < 0`).
        readout (torch.Tensor):
            Folded complex readout matrix `C_tilde = C diag(B_bar)` of shape `[H, M, M, 2]` in FP32.
        initial_state (tuple[torch.Tensor, torch.Tensor], Optional):
            Initial `(h_k, h_v)` state tuple of FP32 shapes `([N, Hkv, K, M, 2], [N, Hkv, M, V, 2])`.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final `(h_k, h_v)` state tuple. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Strictly increasing cumulative sequence lengths of shape `[N + 1]` for packed sequences (`B == 1`).
            Default: `None`.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            CPU copy that must equal `cu_seqlens`. Trusted for accelerator inputs to avoid a device sync. Default: `None`.
        inplace_final_state (bool, Optional):
            Update the contiguous, non-overlapping FP32 `initial_state` even when `output_final_state=False`.
            Default: `False`.

    Returns:
        `o` has shape `[B, T, H, V]` in `q.dtype`.
        The final state is `(h_k, h_v)` in FP32 or `None`.
    """
    state_tensors = tuple(initial_state) if isinstance(initial_state, tuple | list) else ()
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (q, k, v, log_decay, readout, *state_tensors)
    ):
        raise NotImplementedError(
            "fused_recurrent_interdomain_attn is inference-only; use chunk_interdomain_attn for training.",
        )
    B, T, H, Hkv, K, V, M = validate_interdomain_inputs(
        q=q,
        k=k,
        v=v,
        log_decay=log_decay,
        readout=readout,
        allow_fp64=False,
    )
    input_cu_seqlens = cu_seqlens
    cu_seqlens, _, N = validate_cu_seqlens(
        cu_seqlens=cu_seqlens,
        batch_size=B,
        seq_len=T,
        device=q.device,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    if inplace_final_state and initial_state is None:
        raise ValueError("`inplace_final_state=True` requires `initial_state` to be provided.")
    state = validate_initial_state(
        initial_state=initial_state,
        num_seqs=N,
        num_kv_heads=Hkv,
        K=K,
        V=V,
        M=M,
        device=q.device,
        state_dtype=torch.float32,
        require_contiguous=inplace_final_state,
    )
    if inplace_final_state:
        offsets = (input_cu_seqlens,) if input_cu_seqlens is not None and input_cu_seqlens.device == q.device else ()
        check_state_overlap(state, q, k, v, log_decay, readout, *offsets)
    if q.device.type == 'cpu':
        raise ValueError(
            "`fused_recurrent_interdomain_attn` requires an accelerator device; "
            "use `naive_recurrent_interdomain_attn` on CPU.",
        )

    h_k0, h_v0 = (None, None) if state is None else state
    if inplace_final_state:
        ht_k, ht_v = h_k0, h_v0
    elif output_final_state:
        ht_k = torch.empty((N, Hkv, K, M, 2), device=q.device, dtype=torch.float32)
        ht_v = torch.empty((N, Hkv, M, V, 2), device=q.device, dtype=torch.float32)
    else:
        ht_k, ht_v = None, None

    # check the caller's storage before materializing any strided views
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    log_decay, readout = log_decay.contiguous(), readout.contiguous()
    total = B * T
    BK = min(64, max(16, triton.next_power_of_2(K)))
    BV = min(64, max(16, triton.next_power_of_2(V)))
    BM = min(64, max(16, triton.next_power_of_2(M)))
    NK = triton.cdiv(K, BK)
    NV = triton.cdiv(V, BV)
    NM = triton.cdiv(M, BM)

    a_part_r = torch.empty((NK, B, T, H, M), device=q.device, dtype=torch.float32)
    a_part_i = torch.empty((NK, B, T, H, M), device=q.device, dtype=torch.float32)

    if inplace_final_state:
        torch.autograd.graph.increment_version(ht_k)
    fused_recurrent_interdomain_attn_k_kernel[(N * Hkv * NK * NM,)](
        q=q,
        k=k,
        log_decay=log_decay,
        h0=h_k0,
        ht=ht_k,
        a_part_r=a_part_r,
        a_part_i=a_part_i,
        cu_seqlens=cu_seqlens,
        T=T,
        TOTAL=total,
        H=H,
        Hkv=Hkv,
        K=K,
        M=M,
        NK=NK,
        NM=NM,
        BK=BK,
        BM=BM,
    )

    if NK == 1:
        a_r = a_part_r[0]
        a_i = a_part_i[0]
    else:
        a_r = a_part_r.sum(dim=0)
        a_i = a_part_i.sum(dim=0)

    if M <= 64 and total < 16:
        beta_r = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)
        beta_i = torch.empty((B, T, H, M), device=q.device, dtype=torch.float32)
        fused_recurrent_interdomain_attn_readout_kernel[(H * total,)](
            a_r=a_r,
            a_i=a_i,
            readout=readout,
            beta_r=beta_r,
            beta_i=beta_i,
            TOTAL=total,
            M=M,
            H=H,
            BM=BM,
        )
    else:
        _, beta_r, beta_i = chunk_interdomain_attn_fwd_readout(
            a_r=a_r,
            a_i=a_i,
            readout=readout,
            output_alpha=False,
        )

    if NM == 1:
        o = torch.empty((B, T, H, V), device=q.device, dtype=q.dtype)
        o_part = o.unsqueeze(0)
    else:
        o_part = torch.empty((NM, B, T, H, V), device=q.device, dtype=torch.float32)

    if inplace_final_state:
        torch.autograd.graph.increment_version(ht_v)
    fused_recurrent_interdomain_attn_v_kernel[(N * Hkv * NV * NM,)](
        v=v,
        beta_r=beta_r,
        beta_i=beta_i,
        log_decay=log_decay,
        h0=h_v0,
        ht=ht_v,
        o_part=o_part,
        cu_seqlens=cu_seqlens,
        T=T,
        TOTAL=total,
        H=H,
        Hkv=Hkv,
        V=V,
        M=M,
        NV=NV,
        NM=NM,
        BV=BV,
        BM=BM,
    )

    if NM > 1:
        o = o_part.sum(dim=0).to(q.dtype)

    final_state = (ht_k, ht_v) if output_final_state else None
    return o, final_state
