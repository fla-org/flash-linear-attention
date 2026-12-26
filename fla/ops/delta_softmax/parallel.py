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
from einops import rearrange

from .naive import _validate_delta_softmax_attn_inputs, naive_delta_softmax_attn

try:
    import triton
    import triton.language as tl

    from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard
except ImportError:
    triton = None
    tl = None

    def input_guard(fn):
        return fn

    def autocast_custom_fwd(fn):
        return fn

    def autocast_custom_bwd(fn):
        return fn


if triton is not None:
    @triton.jit(do_not_specialize=['seq_len'])
    def _delta_softmax_page_mass_fwd_kernel(
        sim_ptr,
        beta_ptr,
        g_ptr,
        margin_ptr,
        pages_ptr,
        stride_sb,
        stride_sh,
        stride_sp,
        stride_st,
        stride_bb,
        stride_bh,
        stride_bt,
        stride_gb,
        stride_gh,
        stride_gp,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        seq_len,
        H_KV: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_p = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1)
        off_b = (pid_bh // H_KV).to(tl.int64)
        off_h = (pid_bh % H_KV).to(tl.int64)
        m = tl.load(margin_ptr + off_h).to(tl.float32)
        inv_d = 1.0 / tl.maximum(1.0 - m, 1e-4)
        gp = tl.load(g_ptr + off_b * stride_gb + off_h * stride_gh + pid_p * stride_gp).to(tl.float32)
        close_t = (pid_p + 1) * BLK - 1
        sim_base = sim_ptr + off_b * stride_sb + off_h * stride_sh + pid_p * stride_sp
        beta_base = beta_ptr + off_b * stride_bb + off_h * stride_bh
        pages_base = pages_ptr + off_b * stride_pb + off_h * stride_ph + pid_p * stride_pp

        for t0 in range(0, ((close_t + 1) // BLOCK_T) * BLOCK_T, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            tl.store(pages_base + offs_t * stride_pt, 0.0, mask=offs_t < seq_len)

        running = 0.0
        first_t0 = ((close_t + 1) // BLOCK_T) * BLOCK_T
        for t0 in range(first_t0, seq_len, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            mask_t = offs_t < seq_len
            active = mask_t & (offs_t > close_t)
            s = tl.load(sim_base + offs_t * stride_st, mask=active, other=0.0).to(tl.float32)
            bt = tl.load(beta_base + offs_t * stride_bt, mask=active, other=0.0).to(tl.float32)
            r = tl.maximum(s - m, 0.0) * inv_d
            step = tl.where(active, gp * bt * r * r, 0.0)
            csum = tl.cumsum(step, axis=0) + running
            running += tl.sum(step, axis=0)
            tl.store(pages_base + offs_t * stride_pt, (-csum).to(pages_ptr.dtype.element_ty), mask=mask_t)

    @triton.jit(do_not_specialize=['seq_len'])
    def _delta_softmax_page_mass_bwd_kernel(
        sim_ptr,
        beta_ptr,
        g_ptr,
        margin_ptr,
        dpages_ptr,
        dsim_ptr,
        dbeta_ptr,
        dg_ptr,
        dmargin_ptr,
        stride_sb,
        stride_sh,
        stride_sp,
        stride_st,
        stride_bb,
        stride_bh,
        stride_bt,
        stride_gb,
        stride_gh,
        stride_gp,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        seq_len,
        H_KV: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_p = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1)
        off_b = (pid_bh // H_KV).to(tl.int64)
        off_h = (pid_bh % H_KV).to(tl.int64)
        m = tl.load(margin_ptr + off_h).to(tl.float32)
        inv_d = 1.0 / tl.maximum(1.0 - m, 1e-4)
        gp = tl.load(g_ptr + off_b * stride_gb + off_h * stride_gh + pid_p * stride_gp).to(tl.float32)
        close_t = (pid_p + 1) * BLK - 1
        sim_base = sim_ptr + off_b * stride_sb + off_h * stride_sh + pid_p * stride_sp
        dsim_base = dsim_ptr + off_b * stride_sb + off_h * stride_sh + pid_p * stride_sp
        beta_base = beta_ptr + off_b * stride_bb + off_h * stride_bh
        dbeta_base = dbeta_ptr + off_b * stride_bb + off_h * stride_bh
        dpages_base = dpages_ptr + off_b * stride_pb + off_h * stride_ph + pid_p * stride_pp

        suffix = 0.0
        dgp_acc = 0.0
        dm_acc = 0.0
        num_tiles = tl.cdiv(seq_len, BLOCK_T)
        min_tile = tl.minimum((close_t + 1) // BLOCK_T, num_tiles)

        for t0 in range(0, min_tile * BLOCK_T, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            tl.store(dsim_base + offs_t * stride_st, 0.0, mask=offs_t < seq_len)

        for rev_i in range(0, num_tiles - min_tile):
            t0 = (num_tiles - 1 - rev_i) * BLOCK_T
            offs_t = t0 + (BLOCK_T - 1) - tl.arange(0, BLOCK_T)
            mask_t = offs_t < seq_len
            active = mask_t & (offs_t > close_t)
            dp = tl.load(dpages_base + offs_t * stride_pt, mask=active, other=0.0).to(tl.float32)
            inc_suffix = tl.cumsum(dp, axis=0) + suffix
            suffix += tl.sum(dp, axis=0)
            d_step = tl.where(active, -inc_suffix, 0.0)

            s = tl.load(sim_base + offs_t * stride_st, mask=active, other=0.0).to(tl.float32)
            bt = tl.load(beta_base + offs_t * stride_bt, mask=active, other=0.0).to(tl.float32)
            pos = active & (s > m)
            r = tl.where(pos, (s - m) * inv_d, 0.0)
            hinge = r * r
            dgp_acc += tl.sum(d_step * bt * hinge, axis=0)
            tl.atomic_add(dbeta_base + offs_t * stride_bt, d_step * gp * hinge, mask=pos)
            d_hinge = d_step * gp * bt
            ds_val = tl.where(pos, d_hinge * 2.0 * r * inv_d, 0.0)
            tl.store(dsim_base + offs_t * stride_st, ds_val, mask=mask_t)
            dm_factor = tl.where(m < 0.9999, r - 1.0, -1.0)
            dm_contrib = tl.where(pos, d_hinge * 2.0 * r * dm_factor * inv_d, 0.0)
            dm_acc += tl.sum(dm_contrib, axis=0)

        tl.store(dg_ptr + off_b * stride_gb + off_h * stride_gh + pid_p * stride_gp, dgp_acc)
        tl.atomic_add(dmargin_ptr + off_h, dm_acc)


class _TritonPageLogMassFn(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        sim: torch.Tensor,
        beta_h: torch.Tensor,
        g_pages: torch.Tensor,
        kappa: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        B, H, P, T = sim.shape
        sim_c = sim.contiguous()
        beta_c = beta_h.contiguous()
        g_c = g_pages.contiguous()
        kap_c = kappa.float().contiguous()
        pages = torch.empty((B, H, P, T), device=sim.device, dtype=torch.float32)
        block_t = 256
        _delta_softmax_page_mass_fwd_kernel[(P, B * H)](
            sim_c,
            beta_c,
            g_c,
            kap_c,
            pages,
            *sim_c.stride(),
            *beta_c.stride(),
            *g_c.stride(),
            *pages.stride(),
            T,
            H_KV=H,
            BLK=block_size,
            BLOCK_T=block_t,
        )
        ctx.save_for_backward(sim_c, beta_c, g_c, kap_c)
        ctx.block_size = block_size
        return pages

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dpages: torch.Tensor):
        sim_c, beta_c, g_c, kap_c = ctx.saved_tensors
        B, H, P, T = sim_c.shape
        dp_c = dpages.float().contiguous()
        dsim = torch.empty_like(sim_c, dtype=torch.float32)
        dbeta = torch.zeros_like(beta_c, dtype=torch.float32)
        dg = torch.empty_like(g_c, dtype=torch.float32)
        dkap = torch.zeros_like(kap_c, dtype=torch.float32)
        block_t = 256
        _delta_softmax_page_mass_bwd_kernel[(P, B * H)](
            sim_c,
            beta_c,
            g_c,
            kap_c,
            dp_c,
            dsim,
            dbeta,
            dg,
            dkap,
            *sim_c.stride(),
            *beta_c.stride(),
            *g_c.stride(),
            *dp_c.stride(),
            T,
            H_KV=H,
            BLK=ctx.block_size,
            BLOCK_T=block_t,
        )
        return dsim, dbeta, dg, dkap, None


@input_guard
def parallel_delta_softmax_attn(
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
    Parallel Delta-Softmax Attention with fused Triton spherical-cap scan on CUDA
    and exact PyTorch fallback on CPU / non-CUDA backends.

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
    if triton is None or not q.is_cuda:
        return naive_delta_softmax_attn(
            q=q,
            k=k,
            v=v,
            u=u,
            w=w,
            beta=beta,
            gamma=gamma,
            kappa=kappa,
            block_size=block_size,
            scale=scale,
            evict_eps=evict_eps,
            cu_seqlens=cu_seqlens,
        )

    B, T, HQ, D = q.shape
    H = k.shape[2]
    G = HQ // H
    if scale is None:
        scale = D ** -0.5

    P = T // block_size
    if P == 0:
        q_t = rearrange(q, 'b t h d -> b h t d')
        k_t = rearrange(k, 'b t h d -> b h t d')
        v_t = rearrange(v, 'b t h d -> b h t d')
        out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, scale=scale, enable_gqa=(G > 1))
        return rearrange(out, 'b h t d -> b t h d')

    used = P * block_size
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        u_f = F.normalize(rearrange(u.float(), 'b t h d -> b h t d'), p=2.0, dim=-1, eps=1e-6)
        w_f = rearrange(w[:, :used].float(), 'b (p l) h d -> b h p l d', p=P, l=block_size)
        w_pages = F.normalize(w_f.sum(dim=3), p=2.0, dim=-1, eps=1e-6)
        g_pages = rearrange(gamma[:, :used].float(), 'b (p l) h -> b h p l', p=P, l=block_size).mean(dim=3)
        b_h = rearrange(beta.float(), 'b t h -> b h t')

        sim = torch.matmul(w_pages, u_f.transpose(-1, -2))
    page_lm = _TritonPageLogMassFn.apply(sim, b_h, g_pages, kappa, block_size)

    tok_bias = q.new_zeros((B, H, T, T), dtype=torch.float32)
    eff_lm = page_lm
    if evict_eps is not None and evict_eps > 0.0:
        dead = page_lm.amax(dim=1, keepdim=True) < math.log(evict_eps)
        eff_lm = page_lm.masked_fill(dead, -float('inf'))
    exp_bias = eff_lm.unsqueeze(3).expand(B, H, P, block_size, T).reshape(B, H, P * block_size, T).transpose(-1, -2)
    tok_bias[:, :, :, :used] = exp_bias

    causal = torch.triu(torch.ones((T, T), dtype=torch.bool, device=q.device), diagonal=1)
    attn_bias = tok_bias.masked_fill(causal.view(1, 1, T, T), -float('inf'))
    if G > 1:
        attn_bias = attn_bias.repeat_interleave(G, dim=1)

    q_t = rearrange(q, 'b t h d -> b h t d')
    k_t = rearrange(k, 'b t h d -> b h t d')
    v_t = rearrange(v, 'b t h d -> b h t d')
    if q.dtype == torch.float16:
        mask_arg = torch.where(torch.isfinite(attn_bias), attn_bias.clamp(min=-65500.0), attn_bias).to(q.dtype)
    else:
        mask_arg = attn_bias.to(q.dtype)
    out = F.scaled_dot_product_attention(
        q_t,
        k_t,
        v_t,
        attn_mask=mask_arg,
        is_causal=False,
        scale=scale,
        enable_gqa=(G > 1),
    )
    return rearrange(out, 'b h t d -> b t h d')
