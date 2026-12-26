# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch

from fla.ops.interdomain_attn.utils import (
    InterdomainState,
    validate_cu_seqlens,
    validate_initial_state,
    validate_interdomain_inputs,
)


def _naive_recurrent_segment(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    h_k0: torch.Tensor | None,
    h_v0: torch.Tensor | None,
    output_final_state: bool,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, InterdomainState | None]:
    B, T, H, K = q.shape
    Hkv = k.shape[2]
    V = v.shape[3]
    M = log_decay.shape[1]
    group_size = H // Hkv

    q_c = q.to(compute_dtype)
    k_c = k.to(compute_dtype)
    v_c = v.to(compute_dtype)
    ell = log_decay.to(compute_dtype)
    c_tilde = readout.to(compute_dtype)

    mag = torch.exp(ell[..., 0])
    lam_r = mag * torch.cos(ell[..., 1])  # [Hkv, M]
    lam_i = mag * torch.sin(ell[..., 1])  # [Hkv, M]
    c_r = c_tilde[..., 0]  # [H, M, M]
    c_i = c_tilde[..., 1]  # [H, M, M]

    if h_k0 is None:
        hk_r = torch.zeros((B, Hkv, K, M), device=q.device, dtype=compute_dtype)
        hk_i = torch.zeros((B, Hkv, K, M), device=q.device, dtype=compute_dtype)
    else:
        hk_r = h_k0[..., 0].to(compute_dtype)
        hk_i = h_k0[..., 1].to(compute_dtype)

    if h_v0 is None:
        hv_r = torch.zeros((B, Hkv, M, V), device=q.device, dtype=compute_dtype)
        hv_i = torch.zeros((B, Hkv, M, V), device=q.device, dtype=compute_dtype)
    else:
        hv_r = h_v0[..., 0].to(compute_dtype)
        hv_i = h_v0[..., 1].to(compute_dtype)

    lam_r_k = lam_r[None, :, None, :]  # [1, Hkv, 1, M]
    lam_i_k = lam_i[None, :, None, :]
    lam_r_v = lam_r[None, :, :, None]  # [1, Hkv, M, 1]
    lam_i_v = lam_i[None, :, :, None]

    outs: list[torch.Tensor] = []
    for t in range(T):
        k_t = k_c[:, t, :, :, None]  # [B, Hkv, K, 1]
        new_hk_r = hk_r * lam_r_k - hk_i * lam_i_k + k_t
        new_hk_i = hk_r * lam_i_k + hk_i * lam_r_k
        hk_r, hk_i = new_hk_r, new_hk_i

        v_t = v_c[:, t, :, None, :]  # [B, Hkv, 1, V]
        new_hv_r = hv_r * lam_r_v - hv_i * lam_i_v + v_t
        new_hv_i = hv_r * lam_i_v + hv_i * lam_r_v
        hv_r, hv_i = new_hv_r, new_hv_i

        if group_size == 1:
            hk_r_h, hk_i_h = hk_r, hk_i
            hv_r_h, hv_i_h = hv_r, hv_i
        else:
            hk_r_h = hk_r.repeat_interleave(group_size, dim=1)
            hk_i_h = hk_i.repeat_interleave(group_size, dim=1)
            hv_r_h = hv_r.repeat_interleave(group_size, dim=1)
            hv_i_h = hv_i.repeat_interleave(group_size, dim=1)

        q_t = q_c[:, t]  # [B, H, K]
        a_r = torch.einsum('bhk,bhkm->bhm', q_t, hk_r_h)
        a_i = torch.einsum('bhk,bhkm->bhm', q_t, hk_i_h)

        alpha = 2.0 * (torch.einsum('hns,bhs->bhn', c_r, a_r) - torch.einsum('hns,bhs->bhn', c_i, a_i))
        beta_r = torch.einsum('bhn,hns->bhs', alpha, c_r)
        beta_i = torch.einsum('bhn,hns->bhs', alpha, c_i)

        o_t = 2.0 * (torch.einsum('bhm,bhmv->bhv', beta_r, hv_r_h) - torch.einsum('bhm,bhmv->bhv', beta_i, hv_i_h))
        outs.append(o_t)

    out = torch.stack(outs, dim=1).to(q.dtype)

    if output_final_state:
        final_state = (
            torch.stack((hk_r, hk_i), dim=-1),
            torch.stack((hv_r, hv_i), dim=-1),
        )
    else:
        final_state = None
    return out, final_state


def _naive_chunk_segment(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    h_k0: torch.Tensor | None,
    h_v0: torch.Tensor | None,
    output_final_state: bool,
    compute_dtype: torch.dtype,
    chunk_size: int,
) -> tuple[torch.Tensor, InterdomainState | None]:
    B, T, H, K = q.shape
    Hkv = k.shape[2]
    V = v.shape[3]
    M = log_decay.shape[1]
    group_size = H // Hkv

    q_c = q.to(compute_dtype)
    k_c = k.to(compute_dtype)
    v_c = v.to(compute_dtype)
    ell = log_decay.to(compute_dtype)  # [Hkv, M, 2]
    c_tilde = readout.to(compute_dtype)
    c_r = c_tilde[..., 0]  # [H, M, M]
    c_i = c_tilde[..., 1]

    if h_k0 is None:
        hk_r = torch.zeros((B, Hkv, K, M), device=q.device, dtype=compute_dtype)
        hk_i = torch.zeros((B, Hkv, K, M), device=q.device, dtype=compute_dtype)
    else:
        hk_r = h_k0[..., 0].to(compute_dtype)
        hk_i = h_k0[..., 1].to(compute_dtype)

    if h_v0 is None:
        hv_r = torch.zeros((B, Hkv, M, V), device=q.device, dtype=compute_dtype)
        hv_i = torch.zeros((B, Hkv, M, V), device=q.device, dtype=compute_dtype)
    else:
        hv_r = h_v0[..., 0].to(compute_dtype)
        hv_i = h_v0[..., 1].to(compute_dtype)

    # non-negative powers avoid division by small decay factors
    p_all = torch.arange(chunk_size + 1, device=q.device, dtype=compute_dtype)[:, None, None]  # [C+1, 1, 1]
    mag_all = torch.exp(p_all * ell[None, :, :, 0])  # [C+1, Hkv, M]
    ang_all = p_all * ell[None, :, :, 1]
    pow_r = mag_all * torch.cos(ang_all)
    pow_i = mag_all * torch.sin(ang_all)

    outs: list[torch.Tensor] = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        L = end - start

        q_blk = q_c[:, start:end]  # [B, L, H, K]
        k_blk = k_c[:, start:end]  # [B, L, Hkv, K]
        v_blk = v_c[:, start:end]  # [B, L, Hkv, V]

        j_idx = torch.arange(L, device=q.device)
        lag = j_idx[:, None] - j_idx[None, :]
        causal = lag >= 0
        lag_safe = lag.clamp(min=0)
        tri_r = torch.where(causal[:, :, None, None], pow_r[lag_safe], torch.zeros((), device=q.device, dtype=compute_dtype))
        tri_i = torch.where(causal[:, :, None, None], pow_i[lag_safe], torch.zeros((), device=q.device, dtype=compute_dtype))
        shift_r = pow_r[1:L + 1]
        shift_i = pow_i[1:L + 1]
        rev_idx = torch.arange(L - 1, -1, -1, device=q.device)
        rev_r = pow_r[rev_idx]
        rev_i = pow_i[rev_idx]

        if group_size == 1:
            k_h, v_h = k_blk, v_blk
            hk_r_h, hk_i_h = hk_r, hk_i
            hv_r_h, hv_i_h = hv_r, hv_i
            tri_r_h, tri_i_h = tri_r, tri_i
            shift_r_h, shift_i_h = shift_r, shift_i
        else:
            k_h = k_blk.repeat_interleave(group_size, dim=2)
            v_h = v_blk.repeat_interleave(group_size, dim=2)
            hk_r_h = hk_r.repeat_interleave(group_size, dim=1)
            hk_i_h = hk_i.repeat_interleave(group_size, dim=1)
            hv_r_h = hv_r.repeat_interleave(group_size, dim=1)
            hv_i_h = hv_i.repeat_interleave(group_size, dim=1)
            tri_r_h = tri_r.repeat_interleave(group_size, dim=2)
            tri_i_h = tri_i.repeat_interleave(group_size, dim=2)
            shift_r_h = shift_r.repeat_interleave(group_size, dim=1)
            shift_i_h = shift_i.repeat_interleave(group_size, dim=1)

        gram_qk = torch.einsum('bjhk,buhk->bhju', q_blk, k_h)
        a_intra_r = torch.einsum('bhju,juhm->bjhm', gram_qk, tri_r_h)
        a_intra_i = torch.einsum('bhju,juhm->bjhm', gram_qk, tri_i_h)

        qh_r = torch.einsum('bjhk,bhkm->bjhm', q_blk, hk_r_h)
        qh_i = torch.einsum('bjhk,bhkm->bjhm', q_blk, hk_i_h)
        a_r = a_intra_r + qh_r * shift_r_h[None] - qh_i * shift_i_h[None]
        a_i = a_intra_i + qh_r * shift_i_h[None] + qh_i * shift_r_h[None]

        alpha = 2.0 * (torch.einsum('hns,bjhs->bjhn', c_r, a_r) - torch.einsum('hns,bjhs->bjhn', c_i, a_i))
        beta_r = torch.einsum('bjhn,hns->bjhs', alpha, c_r)
        beta_i = torch.einsum('bjhn,hns->bjhs', alpha, c_i)

        w_beta = 2.0 * (
            torch.einsum('bjhm,juhm->bhju', beta_r, tri_r_h)
            - torch.einsum('bjhm,juhm->bhju', beta_i, tri_i_h)
        )
        o_intra = torch.einsum('bhju,buhv->bjhv', w_beta, v_h)

        bs_r = beta_r * shift_r_h[None] - beta_i * shift_i_h[None]
        bs_i = beta_r * shift_i_h[None] + beta_i * shift_r_h[None]
        o_inter = 2.0 * (torch.einsum('bjhm,bhmv->bjhv', bs_r, hv_r_h) - torch.einsum('bjhm,bhmv->bjhv', bs_i, hv_i_h))
        outs.append(o_intra + o_inter)

        lam_L_r = pow_r[L]  # [Hkv, M]
        lam_L_i = pow_i[L]
        contrib_k_r = torch.einsum('buhk,uhm->bhkm', k_blk, rev_r)
        contrib_k_i = torch.einsum('buhk,uhm->bhkm', k_blk, rev_i)
        new_hk_r = hk_r * lam_L_r[None, :, None, :] - hk_i * lam_L_i[None, :, None, :] + contrib_k_r
        new_hk_i = hk_r * lam_L_i[None, :, None, :] + hk_i * lam_L_r[None, :, None, :] + contrib_k_i
        hk_r, hk_i = new_hk_r, new_hk_i

        contrib_v_r = torch.einsum('uhm,buhv->bhmv', rev_r, v_blk)
        contrib_v_i = torch.einsum('uhm,buhv->bhmv', rev_i, v_blk)
        new_hv_r = hv_r * lam_L_r[None, :, :, None] - hv_i * lam_L_i[None, :, :, None] + contrib_v_r
        new_hv_i = hv_r * lam_L_i[None, :, :, None] + hv_i * lam_L_r[None, :, :, None] + contrib_v_i
        hv_r, hv_i = new_hv_r, new_hv_i

    out = torch.cat(outs, dim=1).to(q.dtype)
    if output_final_state:
        final_state = (torch.stack((hk_r, hk_i), dim=-1), torch.stack((hv_r, hv_i), dim=-1))
    else:
        final_state = None
    return out, final_state


def _naive_interdomain_attn(
    q, k, v, log_decay, readout, initial_state, output_final_state, cu_seqlens, cu_seqlens_cpu, chunk_size=None,
):
    allow_fp64 = q.dtype == torch.float64
    B, T, H, Hkv, K, V, M = validate_interdomain_inputs(
        q=q,
        k=k,
        v=v,
        log_decay=log_decay,
        readout=readout,
        allow_fp64=allow_fp64,
    )
    compute_dtype = torch.float64 if allow_fp64 else torch.float32
    cu_seqlens, cu_cpu, N = validate_cu_seqlens(
        cu_seqlens=cu_seqlens,
        batch_size=B,
        seq_len=T,
        device=q.device,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    state = validate_initial_state(
        initial_state=initial_state,
        num_seqs=N,
        num_kv_heads=Hkv,
        K=K,
        V=V,
        M=M,
        device=q.device,
        state_dtype=compute_dtype,
    )
    if not bool((log_decay[..., 0] < 0).all().item()):
        raise ValueError("`log_decay[..., 0]` (real part) must be strictly negative.")

    segment = _naive_recurrent_segment if chunk_size is None else _naive_chunk_segment
    kwargs = {} if chunk_size is None else {'chunk_size': chunk_size}
    bounds = [0, T] if cu_cpu is None else cu_cpu.tolist()
    outs, final_hk, final_hv = [], [], []
    with torch.autocast(device_type=q.device.type, enabled=False):
        for i, (bos, eos) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            rows = slice(None) if cu_cpu is None else slice(i, i + 1)
            out, final = segment(
                q=q[:, bos:eos],
                k=k[:, bos:eos],
                v=v[:, bos:eos],
                log_decay=log_decay,
                readout=readout,
                h_k0=None if state is None else state[0][rows],
                h_v0=None if state is None else state[1][rows],
                output_final_state=output_final_state,
                compute_dtype=compute_dtype,
                **kwargs,
            )
            if cu_cpu is None:
                return out, final
            outs.append(out)
            if output_final_state:
                final_hk.append(final[0])
                final_hv.append(final[1])
        final_state = (torch.cat(final_hk), torch.cat(final_hv)) if output_final_state else None
        return torch.cat(outs, dim=1), final_state


def naive_recurrent_interdomain_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    initial_state: InterdomainState | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, InterdomainState | None]:
    """Token-by-token pure-PyTorch reference for Interdomain Attention (§3.2).

    Computes in FP32 for BF16 or FP32 features, or in FP64 when all three features are FP64.

    Args:
        q (torch.Tensor):
            Query tensor of shape `[B, T, H, K]`.
        k (torch.Tensor):
            Normalized key-feature tensor of shape `[B, T, Hkv, K]`.
        v (torch.Tensor):
            Normalized value tensor of shape `[B, T, Hkv, V]`.
        log_decay (torch.Tensor):
            Complex log-decay parameters of shape `[Hkv, M, 2]` with strictly negative real part.
        readout (torch.Tensor):
            Folded complex readout matrix `C_tilde = C diag(B_bar)` of shape `[H, M, M, 2]`.
        initial_state (tuple[torch.Tensor, torch.Tensor], Optional):
            Initial `(h_k, h_v)` state tuple of shapes `([N, Hkv, K, M, 2], [N, Hkv, M, V, 2])`.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final `(h_k, h_v)` state tuple. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N + 1]` for packed variable-length sequences (`B == 1`).
            Default: `None`.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            Must equal `cu_seqlens`. Default: `None`.

    Returns:
        `o` has shape `[B, T, H, V]` in `q.dtype`.
        The final state is `(h_k, h_v)` in the state dtype or `None`.
    """
    return _naive_interdomain_attn(
        q=q,
        k=k,
        v=v,
        log_decay=log_decay,
        readout=readout,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )


def naive_chunk_interdomain_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    initial_state: InterdomainState | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, InterdomainState | None]:
    """Chunkwise pure-PyTorch reference for Interdomain Attention (§3.2).

    Computes in FP32 for BF16 or FP32 features, or in FP64 when all three features are FP64.
    Uses only non-negative decay powers `exp(p * log_decay)` (`p >= 0`) to avoid dividing by `lambda`.

    Args:
        q (torch.Tensor):
            Query tensor of shape `[B, T, H, K]`.
        k (torch.Tensor):
            Normalized key-feature tensor of shape `[B, T, Hkv, K]`.
        v (torch.Tensor):
            Normalized value tensor of shape `[B, T, Hkv, V]`.
        log_decay (torch.Tensor):
            Complex log-decay parameters of shape `[Hkv, M, 2]` with strictly negative real part.
        readout (torch.Tensor):
            Folded complex readout matrix `C_tilde = C diag(B_bar)` of shape `[H, M, M, 2]`.
        initial_state (tuple[torch.Tensor, torch.Tensor], Optional):
            Initial `(h_k, h_v)` state tuple of shapes `([N, Hkv, K, M, 2], [N, Hkv, M, V, 2])`.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final `(h_k, h_v)` state tuple. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N + 1]` for packed variable-length sequences (`B == 1`).
            Default: `None`.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            Must equal `cu_seqlens`. Default: `None`.
        chunk_size (int, Optional):
            Chunk length for the reference decomposition. Default: 64.

    Returns:
        `o` has shape `[B, T, H, V]` in `q.dtype`.
        The final state is `(h_k, h_v)` in the state dtype or `None`.
    """
    if chunk_size <= 0:
        raise ValueError(f"`chunk_size` must be positive, got {chunk_size}.")
    return _naive_interdomain_attn(
        q=q,
        k=k,
        v=v,
        log_decay=log_decay,
        readout=readout,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_size=chunk_size,
    )
