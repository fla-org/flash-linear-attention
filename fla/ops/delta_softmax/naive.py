# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import rearrange, repeat


def _validate_page_log_mass_inputs(
    u: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    kappa: torch.Tensor,
    block_size: int,
) -> None:
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}.")
    if u.ndim != 4:
        raise ValueError(f"u must be 4D [B, T, H, DE], got shape {tuple(u.shape)}.")
    B, T, H, DE = u.shape
    if H < 1 or DE < 1:
        raise ValueError(f"H ({H}) and DE ({DE}) must be >= 1.")
    if w.shape != (B, T, H, DE):
        raise ValueError(f"w shape {tuple(w.shape)} must match u shape {(B, T, H, DE)}.")
    if beta.shape != (B, T, H):
        raise ValueError(f"beta shape {tuple(beta.shape)} must be {(B, T, H)}.")
    if gamma.shape != (B, T, H):
        raise ValueError(f"gamma shape {tuple(gamma.shape)} must be {(B, T, H)}.")
    if kappa.shape != (H,):
        raise ValueError(f"kappa shape {tuple(kappa.shape)} must be {(H,)}.")
    dev = u.device
    for name, tensor in (('u', u), ('w', w), ('beta', beta), ('gamma', gamma), ('kappa', kappa)):
        if not tensor.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}.")
        if tensor.device != dev:
            raise ValueError(f"All tensors must reside on {dev}, but {name} is on {tensor.device}.")


def _validate_delta_softmax_attn_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    kappa: torch.Tensor,
    block_size: int,
    evict_eps: float | None,
    cu_seqlens: torch.LongTensor | None,
) -> None:
    if cu_seqlens is not None:
        raise NotImplementedError(
            "Delta-Softmax dense operator does not yet support packed cu_seqlens; pass cu_seqlens=None."
        )
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q, k, v must be 4D [B, T, H, D], got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}."
        )
    B, T, HQ, D = q.shape
    H = k.shape[2]
    if H < 1 or HQ % H != 0:
        raise ValueError(f"num_heads ({HQ}) must be divisible by num_kv_heads ({H}).")
    if D < 1 or k.shape != (B, T, H, D) or v.shape != (B, T, H, D):
        raise ValueError(f"k ({tuple(k.shape)}) and v ({tuple(v.shape)}) must have shape {(B, T, H, D)}.")
    if u.ndim != 4 or u.shape[:3] != (B, T, H):
        raise ValueError(f"u shape {tuple(u.shape)} must match (B={B}, T={T}, H={H}, DE).")
    _validate_page_log_mass_inputs(u, w, beta, gamma, kappa, block_size)
    for name, tensor in (('q', q), ('k', k), ('v', v)):
        if not tensor.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}.")
        if tensor.device != u.device:
            raise ValueError(f"All tensors must reside on {u.device}, but {name} is on {tensor.device}.")
    if evict_eps is not None and not (0.0 < float(evict_eps) < 1.0):
        raise ValueError(f"evict_eps must be None or in (0, 1), got {evict_eps}.")


def naive_delta_softmax_page_log_mass(
    u: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    kappa: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    """
    Reference PyTorch page-level survival log-mass `M_{h, p -> t} <= 0`.

    Args:
        u (torch.Tensor):
            Unit erase query directions of shape `[B, T, H, DE]`.
        w (torch.Tensor):
            Salience-weighted erase key vectors of shape `[B, T, H, DE]`.
        beta (torch.Tensor):
            Non-negative erase rates of shape `[B, T, H]`.
        gamma (torch.Tensor):
            Rectified write susceptibility in `[0, 1]` of shape `[B, T, H]`.
        kappa (torch.Tensor):
            Per-head cosine threshold in `[0, 1)` of shape `[H]`.
        block_size (int, Optional):
            Page granularity. Default: 16.

    Returns:
        page_log_mass (torch.Tensor):
            Page survival log-mass of shape `[B, H, P, T]` where `P = T // block_size`.
    """
    _validate_page_log_mass_inputs(u, w, beta, gamma, kappa, block_size)
    B, T, H, DE = u.shape
    P = T // block_size
    if P == 0:
        return u.new_zeros((B, H, 0, T), dtype=torch.float32)

    used = P * block_size
    with torch.amp.autocast(device_type=u.device.type, enabled=False):
        u_f = rearrange(u.float(), 'b t h d -> b h t d')
        w_f = rearrange(w[:, :used].float(), 'b (p l) h d -> b h p l d', p=P, l=block_size)
        g_f = rearrange(gamma[:, :used].float(), 'b (p l) h -> b h p l', p=P, l=block_size)
        b_f = rearrange(beta.float(), 'b t h -> b h t')

        u_norm = F.normalize(u_f, p=2.0, dim=-1, eps=1e-6)
        w_pages = F.normalize(w_f.sum(dim=3), p=2.0, dim=-1, eps=1e-6)
        g_pages = g_f.mean(dim=3)

        # [B, H, P, T]
        sim = torch.matmul(w_pages, u_norm.transpose(-1, -2))
        kap = kappa.float().view(1, H, 1, 1)
        hinge = (F.relu(sim - kap) / (1.0 - kap).clamp_min(1e-4)).square()

        p_idx = torch.arange(P, device=u.device).view(1, 1, P, 1)
        t_idx = torch.arange(T, device=u.device).view(1, 1, 1, T)
        after_close = t_idx > ((p_idx + 1) * block_size - 1)

        damage = torch.where(after_close, g_pages.unsqueeze(-1) * b_f.unsqueeze(2) * hinge, 0.0)
        return -torch.cumsum(damage, dim=-1)


def naive_delta_softmax_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    kappa: torch.Tensor,
    block_size: int = 16,
    scale: float | None = None,
    evict_eps: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> torch.Tensor:
    """
    Reference PyTorch implementation of Delta-Softmax Attention.

    Args:
        q (torch.Tensor):
            Queries of shape `[B, T, HQ, D]`.
        k (torch.Tensor):
            Keys of shape `[B, T, H, D]`. GQA is applied when `HQ` is divisible by `H`.
        v (torch.Tensor):
            Values of shape `[B, T, H, D]`.
        u (torch.Tensor):
            Unit erase query directions of shape `[B, T, H, DE]`.
        w (torch.Tensor):
            Salience-weighted erase key vectors of shape `[B, T, H, DE]`.
        beta (torch.Tensor):
            Non-negative erase rates of shape `[B, T, H]`.
        gamma (torch.Tensor):
            Rectified write susceptibility in `[0, 1]` of shape `[B, T, H]`.
        kappa (torch.Tensor):
            Per-head cosine threshold in `[0, 1)` of shape `[H]`.
        block_size (int, Optional):
            Page granularity. Default: 16.
        scale (float, Optional):
            Scale factor for attention scores. If `None`, uses `1 / sqrt(D)`. Default: `None`.
        evict_eps (float, Optional):
            Hard attention-masking threshold in `(0, 1)`. If `None`, keeps soft decay only. Default: `None`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths (not yet supported; non-`None` raises `NotImplementedError`). Default: `None`.

    Returns:
        output (torch.Tensor):
            Outputs of shape `[B, T, HQ, D]`.
    """
    _validate_delta_softmax_attn_inputs(q, k, v, u, w, beta, gamma, kappa, block_size, evict_eps, cu_seqlens)
    B, T, HQ, D = q.shape
    H = k.shape[2]
    G = HQ // H
    if scale is None:
        scale = D ** -0.5

    page_lm = naive_delta_softmax_page_log_mass(u, w, beta, gamma, kappa, block_size=block_size)
    P = page_lm.shape[2]

    tok_bias = q.new_zeros((B, H, T, T), dtype=torch.float32)
    if P > 0:
        eff_lm = page_lm
        if evict_eps is not None and evict_eps > 0.0:
            dead = page_lm.amax(dim=1, keepdim=True) < math.log(evict_eps)
            eff_lm = page_lm.masked_fill(dead, -float('inf'))
        exp_bias = eff_lm.unsqueeze(3).expand(B, H, P, block_size, T).reshape(B, H, P * block_size, T).transpose(-1, -2)
        tok_bias[:, :, :, : P * block_size] = exp_bias

    k_rep = repeat(k, 'b t h d -> b t (h g) d', g=G)
    v_rep = repeat(v, 'b t h d -> b t (h g) d', g=G)
    bias_rep = repeat(tok_bias, 'b h q k -> b (h g) q k', g=G)

    scores = torch.einsum('bqhd,bkhd->bhqk', q.float() * scale, k_rep.float()) + bias_rep
    causal = torch.triu(torch.ones((T, T), dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(causal.view(1, 1, T, T), -float('inf'))
    probs = F.softmax(scores, dim=-1)
    out = torch.einsum('bhqk,bkhd->bqhd', probs, v_rep.float())
    return out.to(q.dtype)
