# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import torch

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.gated_delta_rule.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
from fla.ops.parattt.delta_rule import _kkt_solve_fwd
from fla.ops.parattt.epilogue import (
    hidden_features_bwd,
    hidden_features_fwd,
    hidden_update_bwd,
    hidden_update_fwd,
)
from fla.ops.parattt.kernels import (
    parattt_anchored_u_bwd,
    parattt_anchored_u_fwd,
    parattt_chunk_bwd_dhu,
    parattt_chunk_bwd_dqkwg,
    parattt_chunk_bwd_dv_local,
    parattt_chunk_fwd_o,
    parattt_chunk_kgrad_bwd_dv_local,
    parattt_chunk_kgrad_fwd_o,
    parattt_compute_w_fwd,
    parattt_head_grad_w,
    parattt_prepare_wy_repr_bwd_inplace,
    parattt_shared_key_wy_bwd,
)
from fla.ops.parattt.naive import READOUT_MODES
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.constant import RCP_LN2
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


def _head_mm_t(x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """y = einsum('bthk,hdk->bthd', x, W) via zero-copy strided out= bmm."""
    B, T, H, K = x.shape
    D = W.shape[-2]
    y = torch.empty(B, T, H, D, device=x.device, dtype=x.dtype)
    torch.bmm(
        x.view(B * T, H, K).transpose(0, 1),
        W.transpose(1, 2),
        out=y.view(B * T, H, D).transpose(0, 1),
    )
    return y


def _head_baddbmm(base: torch.Tensor, x: torch.Tensor, W: torch.Tensor, alpha: float) -> torch.Tensor:
    """y = base + alpha * einsum('bthd,hdv->bthv', x, W) via zero-copy strided out= baddbmm."""
    B, T, H, V = base.shape
    D = x.shape[-1]
    y = torch.empty(B, T, H, V, device=base.device, dtype=base.dtype)
    torch.baddbmm(
        base.view(B * T, H, V).transpose(0, 1),
        x.view(B * T, H, D).transpose(0, 1),
        W,
        beta=1.0,
        alpha=alpha,
        out=y.view(B * T, H, V).transpose(0, 1),
    )
    return y


def _head_baddbmm_t_(acc: torch.Tensor, dy: torch.Tensor, W: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """acc += alpha * einsum('bthv,hdv->bthd', dy, W) in-place via zero-copy strided baddbmm."""
    B, T, H, V = dy.shape
    D = W.shape[-2]
    torch.baddbmm(
        acc.view(B * T, H, D).transpose(0, 1),
        dy.view(B * T, H, V).transpose(0, 1),
        W.transpose(1, 2),
        beta=1.0,
        alpha=alpha,
        out=acc.view(B * T, H, D).transpose(0, 1),
    )
    return acc


def _head_baddbmm_w_(acc: torch.Tensor, dz: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """acc += einsum('bthd,hdk->bthk', dz, W) in-place via zero-copy strided baddbmm."""
    B, T, H, D = dz.shape
    K = W.shape[-1]
    torch.baddbmm(
        acc.view(B * T, H, K).transpose(0, 1),
        dz.view(B * T, H, D).transpose(0, 1),
        W,
        beta=1.0,
        alpha=1.0,
        out=acc.view(B * T, H, K).transpose(0, 1),
    )
    return acc


def _head_mm_w(dz: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """dx = einsum('bthd,hdk->bthk', dz, W) via zero-copy strided out= bmm."""
    B, T, H, D = dz.shape
    K = W.shape[-1]
    dx = torch.empty(B, T, H, K, device=dz.device, dtype=dz.dtype)
    torch.bmm(
        dz.view(B * T, H, D).transpose(0, 1),
        W,
        out=dx.view(B * T, H, K).transpose(0, 1),
    )
    return dx


def _chunk_parattt_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lr_readout: torch.Tensor,
    lr_hidden: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor | None,
    W2: torch.Tensor | None,
    gain: torch.Tensor | None,
    num_iters: int,
    damping: float,
    readout: str,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None,
    save_for_bwd: bool,
):
    H, K = k.shape[-2:]
    D = W1.shape[-2]
    sqrt_K = math.sqrt(K)
    inv_sqrt_K = 1.0 / sqrt_K
    scale = D ** -0.5

    W1_c = W1.to(k.dtype)
    W2_c = W2.to(v.dtype) if W2 is not None else None
    chunk_indices = prepare_chunk_indices(cu_seqlens, 64) if cu_seqlens is not None else None
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, 64) if cu_seqlens is not None else None

    z_k = _head_mm_t(k, W1_c)
    z_q = _head_mm_t(q, W1_c if q.dtype == W1_c.dtype else W1.to(q.dtype))

    g_cumsum = chunk_local_cumsum(
        g.float(),
        chunk_size=64,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    lr_readout_f = lr_readout.float()
    lr_hidden_f = lr_hidden.float()

    if num_iters > 0:
        k_hat = (k * inv_sqrt_K).contiguous()
        beta_h = lr_hidden_f.clamp(max=1.0)
        A_h = _kkt_solve_fwd(k_hat, g_cumsum, beta_h, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
        w_h = parattt_compute_w_fwd(k_hat, beta_h, g_cumsum, A_h, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    else:
        k_hat = beta_h = A_h = w_h = None

    r_prev = None
    p = None
    iter_records = []

    for i in range(num_iters):
        p_in = p
        r_prev_in = r_prev
        if p is not None:
            p_scan = p if p.dtype == k.dtype else p.to(k.dtype)
            u_h = parattt_anchored_u_fwd(
                p=p_scan,
                r=r_prev_in,
                beta=beta_h,
                A=A_h,
                sqrt_K=sqrt_K,
                inv_sqrt_K=inv_sqrt_K,
                out_dtype=k_hat.dtype,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            h_h, v_new_h, _ = chunk_gated_delta_rule_fwd_h(
                k=k_hat,
                w=w_h,
                u=u_h,
                g=g_cumsum,
                output_final_state=False,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
            )
            a = parattt_chunk_fwd_o(
                q=k,
                k=k_hat,
                v=v_new_h,
                h=h_h,
                g=g_cumsum,
                scale=1.0,
                shifted=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            r_prev = a
        else:
            a = h_h = v_new_h = None

        if p is None:
            phi_k, z, _, _ = hidden_features_fwd(None, z_k, b1, save='z_only', out_dtype=v.dtype)
            c_k = None
            v_t = _head_baddbmm(v, phi_k, W2_c, -1.0) if readout == 'uncentered' else v
        elif readout == 'centered':
            phi_k, z, _, c_k = hidden_features_fwd(
                a, z_k, b1, save='z_only', gain=gain, centered_diff=True, out_dtype=v.dtype,
            )
            v_t = _head_baddbmm(v, c_k, W2_c, -1.0)
        else:
            phi_k, z, _, _ = hidden_features_fwd(a, z_k, b1, save='z_only', gain=gain, out_dtype=v.dtype)
            c_k = None
            v_t = _head_baddbmm(v, phi_k, W2_c, -1.0) if readout == 'uncentered' else v

        w_kg, u_kg, A_kg = chunk_gated_delta_rule_fwd_intra(
            k=phi_k,
            v=v_t,
            g=g_cumsum,
            beta=lr_readout_f,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h_kg, v_new_kg, _ = chunk_gated_delta_rule_fwd_h(
            k=phi_k,
            w=w_kg,
            u=u_kg,
            g=g_cumsum,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        e = parattt_chunk_kgrad_fwd_o(
            k=phi_k,
            v_new=v_new_kg,
            h=h_kg,
            g=g_cumsum,
            readout_offset=W2_c,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        p = hidden_update_fwd(e, z, None, lr_hidden, lr_readout, p_prev=p_in, damping=damping)
        if save_for_bwd:
            iter_records.append((
                p_in, r_prev_in, h_h, v_new_h, a, z, phi_k, c_k, v_t, A_kg, w_kg, h_kg, v_new_kg, e,
            ))

    save_final = 'z_only' if save_for_bwd else False
    M_k = M_q = None
    a_fk = z_fk = h_fk = v_new_fk = r_prev_fk = None
    a_fq = z_fq = h_fq = v_new_fq = None
    p_final = p

    if num_iters == 0:
        phi_k, z_fk, _, _ = hidden_features_fwd(None, z_k, b1, save=save_final, out_dtype=v.dtype)
        phi_q, z_fq, _, _ = hidden_features_fwd(None, z_q, b1, save=save_final, out_dtype=v.dtype)
        c_k_f = phi_k if readout == 'uncentered' else None
        c_q_f = phi_q if readout == 'uncentered' else None
        v_t_f = _head_baddbmm(v, c_k_f, W2_c, -1.0) if c_k_f is not None else v
    else:
        r_prev_fk = r_prev
        p_scan_k = p_final if p_final.dtype == k.dtype else p_final.to(k.dtype)
        u_fk = parattt_anchored_u_fwd(
            p=p_scan_k,
            r=r_prev_fk,
            beta=beta_h,
            A=A_h,
            sqrt_K=sqrt_K,
            inv_sqrt_K=inv_sqrt_K,
            out_dtype=k_hat.dtype,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h_fk, v_new_fk, M_k = chunk_gated_delta_rule_fwd_h(
            k=k_hat,
            w=w_h,
            u=u_fk,
            g=g_cumsum,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        a_fk = parattt_chunk_fwd_o(
            q=k,
            k=k_hat,
            v=v_new_fk,
            h=h_fk,
            g=g_cumsum,
            scale=1.0,
            shifted=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        if readout == 'centered':
            phi_k, z_fk, _, c_k_f = hidden_features_fwd(
                a_fk, z_k, b1, save=save_final, gain=gain, centered_diff=True, out_dtype=v.dtype,
            )
            v_t_f = _head_baddbmm(v, c_k_f, W2_c, -1.0)
        else:
            phi_k, z_fk, _, _ = hidden_features_fwd(a_fk, z_k, b1, save=save_final, gain=gain, out_dtype=v.dtype)
            c_k_f = phi_k if readout == 'uncentered' else None
            v_t_f = _head_baddbmm(v, phi_k, W2_c, -1.0) if readout == 'uncentered' else v

        p_scan_q = p_final if p_final.dtype == q.dtype else p_final.to(q.dtype)
        u_fq = parattt_anchored_u_fwd(
            p=p_scan_q,
            r=a_fk,
            beta=beta_h,
            A=A_h,
            sqrt_K=sqrt_K,
            inv_sqrt_K=inv_sqrt_K,
            out_dtype=k_hat.dtype,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h_fq, v_new_fq, M_q = chunk_gated_delta_rule_fwd_h(
            k=k_hat,
            w=w_h,
            u=u_fq,
            g=g_cumsum,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        a_fq = parattt_chunk_fwd_o(
            q=q,
            k=k_hat,
            v=v_new_fq,
            h=h_fq,
            g=g_cumsum,
            scale=1.0,
            shifted=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        if readout == 'centered':
            phi_q, z_fq, _, c_q_f = hidden_features_fwd(
                a_fq, z_q, b1, save=save_final, gain=gain, centered_diff=True, out_dtype=v.dtype,
            )
        else:
            phi_q, z_fq, _, _ = hidden_features_fwd(a_fq, z_q, b1, save=save_final, gain=gain, out_dtype=v.dtype)
            c_q_f = phi_q if readout == 'uncentered' else None

    w_r, u_r, A_r = chunk_gated_delta_rule_fwd_intra(
        k=phi_k,
        v=v_t_f,
        g=g_cumsum,
        beta=lr_readout_f,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h_r, v_new_r, S = chunk_gated_delta_rule_fwd_h(
        k=phi_k,
        w=w_r,
        u=u_r,
        g=g_cumsum,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    o = parattt_chunk_fwd_o(
        q=phi_q,
        k=phi_k,
        v=v_new_r,
        h=h_r,
        g=g_cumsum,
        scale=scale,
        shifted=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    if c_q_f is not None:
        o = _head_baddbmm(o, c_q_f, W2_c, scale)

    if output_final_state and M_k is None:
        N = S.shape[0]
        M_k = S.new_zeros(N, H, K, D)
        M_q = S.new_zeros(N, H, K, D)

    if not save_for_bwd:
        return o, S, M_k, M_q, None

    saved = [
        q, k, lr_readout, lr_hidden, lr_readout_f,
        W1_c, b1, W2_c, gain,
        z_k, z_q, g_cumsum, k_hat, beta_h, A_h, w_h,
        cu_seqlens, chunk_indices, chunk_offsets,
        p_final, r_prev_fk, a_fk, z_fk, h_fk, v_new_fk,
        a_fq, z_fq, h_fq, v_new_fq,
        phi_k, phi_q, c_k_f, c_q_f, v_t_f,
        A_r, w_r, h_r, v_new_r,
    ]
    for rec in iter_records:
        saved.extend(rec)
    return o, S, M_k, M_q, saved


class ChunkParaTTTFunction(torch.autograd.Function):
    """
    Fused end-to-end autograd function for `chunk_parattt`.

    Runs all hidden refinement iterations, key-gradient scans, and final readout scan
    in one autograd node with in-place gradient accumulation across shared buffers
    (`dA_h`, `dw_h`, `dk_hat`, `db_h`, `dg_cumsum`, `dz_k`) and zero-copy `baddbmm` projections.
    """

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        lr_readout: torch.Tensor,
        lr_hidden: torch.Tensor,
        W1: torch.Tensor,
        b1: torch.Tensor | None,
        W2: torch.Tensor | None,
        gain: torch.Tensor | None,
        num_iters: int,
        damping: float,
        readout: str,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None,
        hidden_grad_damping: float | None,
        hidden_grad_damping_eps: float,
    ):
        o, S, M_k, M_q, saved = _chunk_parattt_fwd_impl(
            q=q,
            k=k,
            v=v,
            g=g,
            lr_readout=lr_readout,
            lr_hidden=lr_hidden,
            W1=W1,
            b1=b1,
            W2=W2,
            gain=gain,
            num_iters=num_iters,
            damping=damping,
            readout=readout,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            save_for_bwd=True,
        )
        ctx.save_for_backward(*saved)
        ctx.set_materialize_grads(False)
        ctx.num_iters = num_iters
        ctx.damping = damping
        ctx.readout = readout
        ctx.hidden_grad_damping = hidden_grad_damping
        ctx.hidden_grad_damping_eps = hidden_grad_damping_eps
        ctx.g_dtype = g.dtype
        ctx.v_dtype = v.dtype
        ctx.W1_dtype = W1.dtype
        ctx.b1_dtype = b1.dtype if b1 is not None else None
        ctx.W2_dtype = W2.dtype if W2 is not None else None
        ctx.gain_dtype = gain.dtype if gain is not None else None
        return o, S, M_k, M_q

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dS, dM_k, dM_q):
        saved = list(ctx.saved_tensors)
        (
            q, k, lr_readout, lr_hidden, lr_readout_f,
            W1_c, b1, W2_c, gain,
            z_k, z_q, g_cumsum, k_hat, beta_h, A_h, w_h,
            cu_seqlens, chunk_indices, chunk_offsets,
            p_final, r_prev_fk, a_fk, z_fk, h_fk, v_new_fk,
            a_fq, z_fq, h_fq, v_new_fq,
            phi_k, phi_q, c_k_f, c_q_f, v_t_f,
            A_r, w_r, h_r, v_new_r,
        ) = saved[:38]

        num_iters = ctx.num_iters
        readout = ctx.readout
        damping = ctx.damping
        B, T, H, K = k.shape
        D = W1_c.shape[-2]
        V = v_t_f.shape[-1]
        sqrt_K = math.sqrt(K)
        inv_sqrt_K = 1.0 / sqrt_K
        scale = D ** -0.5

        if do is None:
            do = torch.zeros(B, T, H, V, device=k.device, dtype=ctx.v_dtype)
        else:
            do = do.to(ctx.v_dtype)

        # 1. Slow readout + final readout delta-rule scan backward
        dW2 = None
        raw_dc_q = None
        if c_q_f is not None:
            dW2 = parattt_head_grad_w(c_q_f, do, scale=scale)
            if readout == 'centered':
                raw_dc_q = _head_mm_t(do, W2_c)

        dv_r = parattt_chunk_bwd_dv_local(
            q=phi_q,
            k=phi_k,
            g=g_cumsum,
            do=do,
            scale=scale,
            shifted=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        dh_r, dv_r = parattt_chunk_bwd_dhu(
            q=phi_q,
            k=phi_k,
            w=w_r,
            g=g_cumsum,
            dht=dS,
            do=do,
            dv=dv_r,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        dphi_q, dphi_k, dw_r, dg_cumsum = parattt_chunk_bwd_dqkwg(
            q=phi_q,
            k=phi_k,
            v=v_new_r,
            w=w_r,
            g=g_cumsum,
            h=h_r,
            dv=dv_r,
            do=do,
            dh=dh_r,
            scale=scale,
            shifted=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        dphi_k, dv_t, dlr_readout, dg_cumsum = parattt_prepare_wy_repr_bwd_inplace(
            k=phi_k,
            v=v_t_f,
            beta=lr_readout_f,
            g=g_cumsum,
            A=A_r,
            dw=dw_r,
            du=dv_r,
            dk=dphi_k,
            dg=dg_cumsum,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        del A_r, w_r, h_r, v_new_r, dw_r, dh_r, dv_r
        dv_total = dv_t

        if readout == 'uncentered':
            _head_baddbmm_t_(dphi_q, do, W2_c, alpha=scale)
            _head_baddbmm_t_(dphi_k, dv_t, W2_c, alpha=-1.0)
            dW2.add_(parattt_head_grad_w(phi_k, dv_t, scale=-1.0))
            pos_dc_k_f = None
        elif readout == 'centered' and num_iters > 0:
            pos_dc_k_f = _head_mm_t(dv_t, W2_c)
            dW2.add_(parattt_head_grad_w(c_k_f, dv_t, scale=-1.0))
        else:
            pos_dc_k_f = None

        use_bias = b1 is not None
        use_gain = gain is not None
        db1_acc = None
        dgain_acc = None

        if num_iters == 0:
            _, dz_q, db1_q, _ = hidden_features_bwd(
                z=z_fq,
                dphi=dphi_q,
                use_bias=use_bias,
                z0_dtype=z_q.dtype,
            )
            _, dz_k, db1_k, _ = hidden_features_bwd(
                z=z_fk,
                dphi=dphi_k,
                use_bias=use_bias,
                z0_dtype=z_k.dtype,
            )
            if use_bias:
                db1_acc = db1_q + db1_k
            dq_total = _head_mm_w(dz_q, W1_c.to(q.dtype))
            dk_total = _head_mm_w(dz_k, W1_c)
            dW1 = parattt_head_grad_w(dz_k, k, scale=1.0) + parattt_head_grad_w(dz_q, q, scale=1.0)
            dg = chunk_local_cumsum(
                dg_cumsum, chunk_size=64, reverse=True, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
            )
            return (
                dq_total.to(q.dtype),
                dk_total.to(k.dtype),
                dv_total.to(ctx.v_dtype),
                dg.to(ctx.g_dtype),
                dlr_readout.to(lr_readout.dtype),
                None,
                dW1.to(ctx.W1_dtype),
                db1_acc.to(ctx.b1_dtype) if db1_acc is not None else None,
                dW2.to(ctx.W2_dtype) if dW2 is not None else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        # 2. Final query features & final query hidden scan backward (starts shared dA_h, dw_h, dk_hat, db_h)
        da_fq, dz_q, db1_i, dgain_i = hidden_features_bwd(
            z=z_fq,
            dphi=dphi_q,
            a=a_fq if use_gain else None,
            z0=z_q if readout == 'centered' else None,
            b1=b1 if readout == 'centered' else None,
            gain=gain if use_gain else None,
            dc=raw_dc_q,
            use_a=True,
            use_gain=use_gain,
            use_bias=use_bias,
            centered_diff=(readout == 'centered'),
            diff_scale=scale if readout == 'centered' else 1.0,
            a_dtype=a_fq.dtype,
            z0_dtype=z_q.dtype,
        )
        if use_bias:
            db1_acc = db1_i
        if use_gain:
            dgain_acc = dgain_i

        dA_h = torch.empty_like(A_h)
        dw_h = torch.empty_like(w_h)
        dk_hat = torch.empty_like(k_hat)
        db_h = torch.empty_like(beta_h)

        dv_l = parattt_chunk_bwd_dv_local(
            q=q,
            k=k_hat,
            g=g_cumsum,
            do=da_fq,
            scale=1.0,
            shifted=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        dh_l, du_l = parattt_chunk_bwd_dhu(
            q=q,
            k=k_hat,
            w=w_h,
            g=g_cumsum,
            dht=dM_q,
            do=da_fq,
            dv=dv_l,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        dq_total, dk_hat, dw_h, dg_cumsum = parattt_chunk_bwd_dqkwg(
            q=q,
            k=k_hat,
            v=v_new_fq,
            w=w_h,
            g=g_cumsum,
            h=h_fq,
            dv=du_l,
            do=da_fq,
            dh=dh_l,
            scale=1.0,
            shifted=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            dk_out=dk_hat,
            dw_out=dw_h,
            dg_out=dg_cumsum,
            accum_dk=False,
            accum_dw=False,
            accum_dg=True,
        )
        p_scan_q = p_final if p_final.dtype == q.dtype else p_final.to(q.dtype)
        dp, dr_prev, db_h, dA_h = parattt_anchored_u_bwd(
            p=p_scan_q,
            r=a_fk,
            beta=beta_h,
            A=A_h,
            du=du_l,
            do=da_fq,
            sqrt_K=sqrt_K,
            inv_sqrt_K=inv_sqrt_K,
            dv_damping=None,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            dA_out=dA_h,
            db_out=db_h,
            accum_dA=False,
            accum_db=False,
        )
        del h_fq, v_new_fq, a_fq, z_fq, dv_l, dh_l, du_l, da_fq

        # 3. Final key features & final key hidden scan backward
        dz_k = torch.empty_like(z_k)
        da_fk, dz_k, db1_i, dgain_i = hidden_features_bwd(
            z=z_fk,
            dphi=dphi_k,
            a=a_fk if use_gain else None,
            gain=gain if use_gain else None,
            dc=pos_dc_k_f,
            use_a=True,
            use_gain=use_gain,
            use_bias=use_bias,
            diff_scale=-1.0 if pos_dc_k_f is not None else 1.0,
            a_dtype=a_fk.dtype,
            z0_dtype=z_k.dtype,
            dz0_out=dz_k,
            accum_dz0=False,
        )
        if use_bias:
            db1_acc.add_(db1_i)
        if use_gain:
            dgain_acc.add_(dgain_i)
        dphi0_k = pos_dc_k_f
        da_fk.add_(dr_prev)
        del dr_prev

        dv_l = parattt_chunk_bwd_dv_local(
            q=k,
            k=k_hat,
            g=g_cumsum,
            do=da_fk,
            scale=1.0,
            shifted=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        dh_l, du_l = parattt_chunk_bwd_dhu(
            q=k,
            k=k_hat,
            w=w_h,
            g=g_cumsum,
            dht=dM_k,
            do=da_fk,
            dv=dv_l,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        dk_total, dk_hat, dw_h, dg_cumsum = parattt_chunk_bwd_dqkwg(
            q=k,
            k=k_hat,
            v=v_new_fk,
            w=w_h,
            g=g_cumsum,
            h=h_fk,
            dv=du_l,
            do=da_fk,
            dh=dh_l,
            scale=1.0,
            shifted=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            dk_out=dk_hat,
            dw_out=dw_h,
            dg_out=dg_cumsum,
            accum_dk=True,
            accum_dw=True,
            accum_dg=True,
        )
        p_scan_k = p_final if p_final.dtype == k.dtype else p_final.to(k.dtype)
        dp_fk, dr_prev, db_h, dA_h = parattt_anchored_u_bwd(
            p=p_scan_k,
            r=r_prev_fk,
            beta=beta_h,
            A=A_h,
            du=du_l,
            do=da_fk,
            sqrt_K=sqrt_K,
            inv_sqrt_K=inv_sqrt_K,
            dv_damping=ctx.hidden_grad_damping,
            dv_damping_eps=ctx.hidden_grad_damping_eps,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            dA_out=dA_h,
            db_out=db_h,
            accum_dA=True,
            accum_db=True,
        )
        dp.add_(dp_fk)
        del h_fk, v_new_fk, a_fk, z_fk, dv_l, dh_l, du_l, da_fk, dp_fk

        # 4. Refinement iterations in reverse
        dlr_hidden = None
        for i in range(num_iters - 1, -1, -1):
            base = 38 + i * 14
            (
                p_in, r_prev_in, h_h, v_new_h, a_i, z_i, phi_k_i, c_k_i, v_t_i,
                A_kg, w_kg, h_kg, v_new_kg, e_i,
            ) = saved[base:base + 14]
            for j in range(base, base + 14):
                saved[j] = None

            de, dz_upd, _, dlr_h_i, dlr_r_i, dp_prev = hidden_update_bwd(
                e=e_i,
                z=z_i,
                h=None,
                lr_hidden=lr_hidden,
                lr_readout=lr_readout,
                dp=dp if dp.dtype == e_i.dtype else dp.to(e_i.dtype),
                damping=damping,
                use_prev=(i > 0),
            )
            if dlr_hidden is None:
                dlr_hidden = dlr_h_i.float()
            else:
                dlr_hidden.add_(dlr_h_i)
            dlr_readout.add_(dlr_r_i)
            dp = dp_prev

            # kgrad backward
            dv_kg = parattt_chunk_kgrad_bwd_dv_local(
                de=de,
                k=phi_k_i,
                v_new=v_new_kg,
                h=h_kg,
                g=g_cumsum,
                readout_offset=W2_c,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            if W2_c is not None:
                dW2.add_(parattt_head_grad_w(de, v_new_kg, scale=-1.0))
            dh_kg, dv_kg = parattt_chunk_bwd_dhu(
                q=de,
                k=phi_k_i,
                w=w_kg,
                g=g_cumsum,
                dht=None,
                do=v_new_kg,
                dv=dv_kg,
                scale=1.0,
                negate_qdo=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
            )
            _, dphi_k_i, dw_kg, dg_cumsum = parattt_chunk_bwd_dqkwg(
                q=de,
                k=phi_k_i,
                v=v_new_kg,
                w=w_kg,
                g=g_cumsum,
                h=h_kg,
                dv=dv_kg,
                do=None,
                dh=dh_kg,
                scale=1.0,
                shifted=True,
                is_kgrad=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                dg_out=dg_cumsum,
                accum_dg=True,
            )
            dphi_k_i, dv_t_i, db_kg, dg_cumsum = parattt_prepare_wy_repr_bwd_inplace(
                k=phi_k_i,
                v=v_t_i,
                beta=lr_readout_f,
                g=g_cumsum,
                A=A_kg,
                dw=dw_kg,
                du=dv_kg,
                dk=dphi_k_i,
                dg=dg_cumsum,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            dlr_readout.add_(db_kg)
            dv_total.add_(dv_t_i)
            del A_kg, w_kg, h_kg, v_new_kg, dw_kg, dh_kg, dv_kg, de, e_i

            pos_dc_k_i = None
            if readout == 'centered' and i > 0:
                pos_dc_k_i = _head_mm_t(dv_t_i, W2_c)
                dW2.add_(parattt_head_grad_w(c_k_i, dv_t_i, scale=-1.0))
            elif readout == 'uncentered':
                _head_baddbmm_t_(dphi_k_i, dv_t_i, W2_c, alpha=-1.0)
                dW2.add_(parattt_head_grad_w(phi_k_i, dv_t_i, scale=-1.0))

            if i == 0:
                if dphi0_k is not None:
                    dphi_k_i.add_(dphi0_k)
                _, dz_k, db1_i, _ = hidden_features_bwd(
                    z=z_i,
                    dphi=dphi_k_i,
                    dz_saved=dz_upd,
                    use_a=False,
                    use_gain=False,
                    use_bias=use_bias,
                    z0_dtype=z_k.dtype,
                    dz0_out=dz_k,
                    accum_dz0=True,
                )
                if use_bias:
                    db1_acc.add_(db1_i)
            else:
                da_i, dz_k, db1_i, dgain_i = hidden_features_bwd(
                    z=z_i,
                    dphi=dphi_k_i,
                    a=a_i if use_gain else None,
                    gain=gain if use_gain else None,
                    dz_saved=dz_upd,
                    dc=pos_dc_k_i,
                    use_a=True,
                    use_gain=use_gain,
                    use_bias=use_bias,
                    diff_scale=-1.0 if pos_dc_k_i is not None else 1.0,
                    a_dtype=a_i.dtype,
                    z0_dtype=z_k.dtype,
                    dz0_out=dz_k,
                    accum_dz0=True,
                )
                if use_bias:
                    db1_acc.add_(db1_i)
                if use_gain:
                    dgain_acc.add_(dgain_i)
                if pos_dc_k_i is not None:
                    dphi0_k.add_(pos_dc_k_i)
                if dr_prev is not None:
                    da_i.add_(dr_prev)
                    dr_prev = None

                dv_l = parattt_chunk_bwd_dv_local(
                    q=k,
                    k=k_hat,
                    g=g_cumsum,
                    do=da_i,
                    scale=1.0,
                    shifted=True,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                )
                dh_l, du_l = parattt_chunk_bwd_dhu(
                    q=k,
                    k=k_hat,
                    w=w_h,
                    g=g_cumsum,
                    dht=None,
                    do=da_i,
                    dv=dv_l,
                    scale=1.0,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                    chunk_offsets=chunk_offsets,
                )
                dk_scan, dk_hat, dw_h, dg_cumsum = parattt_chunk_bwd_dqkwg(
                    q=k,
                    k=k_hat,
                    v=v_new_h,
                    w=w_h,
                    g=g_cumsum,
                    h=h_h,
                    dv=du_l,
                    do=da_i,
                    dh=dh_l,
                    scale=1.0,
                    shifted=True,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                    dk_out=dk_hat,
                    dw_out=dw_h,
                    dg_out=dg_cumsum,
                    accum_dk=True,
                    accum_dw=True,
                    accum_dg=True,
                )
                dk_total.add_(dk_scan)
                p_scan_i = p_in if p_in.dtype == k.dtype else p_in.to(k.dtype)
                dp_i, dr_prev, db_h, dA_h = parattt_anchored_u_bwd(
                    p=p_scan_i,
                    r=r_prev_in,
                    beta=beta_h,
                    A=A_h,
                    du=du_l,
                    do=da_i,
                    sqrt_K=sqrt_K,
                    inv_sqrt_K=inv_sqrt_K,
                    dv_damping=ctx.hidden_grad_damping,
                    dv_damping_eps=ctx.hidden_grad_damping_eps,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                    chunk_offsets=chunk_offsets,
                    dA_out=dA_h,
                    db_out=db_h,
                    accum_dA=True,
                    accum_db=True,
                )
                dp.add_(dp_i)
                del h_h, v_new_h, dv_l, dh_l, du_l, da_i, dk_scan, dp_i

        # 5. Shared-key WY backward (run once across all num_iters+1 hidden scans)
        dk_hat, db_h, dg_cumsum = parattt_shared_key_wy_bwd(
            k=k_hat,
            beta=beta_h,
            g=g_cumsum,
            A=A_h,
            dA_u=dA_h,
            dw=dw_h,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            dk_out=dk_hat,
            db_out=db_h,
            dg_out=dg_cumsum,
            accum_dk=True,
            accum_db=True,
            accum_dg=True,
        )
        dlr_hidden.add_(db_h * (lr_hidden.float() <= 1.0))
        dk_total.add_(dk_hat, alpha=inv_sqrt_K)

        # 6. Slow W1 projections (fused baddbmm) and single reverse gate cumsum
        _head_baddbmm_w_(dk_total, dz_k, W1_c)
        _head_baddbmm_w_(dq_total, dz_q, W1_c.to(q.dtype))
        dW1 = parattt_head_grad_w(dz_k, k, scale=1.0) + parattt_head_grad_w(dz_q, q, scale=1.0)
        dg = chunk_local_cumsum(
            dg_cumsum, chunk_size=64, reverse=True, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
        )

        return (
            dq_total.to(q.dtype),
            dk_total.to(k.dtype),
            dv_total.to(ctx.v_dtype),
            dg.to(ctx.g_dtype),
            dlr_readout.to(lr_readout.dtype),
            dlr_hidden.to(lr_hidden.dtype),
            dW1.to(ctx.W1_dtype),
            db1_acc.to(ctx.b1_dtype) if db1_acc is not None else None,
            dW2.to(ctx.W2_dtype) if dW2 is not None else None,
            dgain_acc.to(ctx.gain_dtype) if dgain_acc is not None else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@input_guard
def _chunk_parattt_no_grad_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lr_readout: torch.Tensor,
    lr_hidden: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor | None,
    W2: torch.Tensor | None,
    gain: torch.Tensor | None,
    num_iters: int,
    damping: float,
    readout: str,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None,
):
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        o, S, M_k, M_q, _ = _chunk_parattt_fwd_impl(
            q=q,
            k=k,
            v=v,
            g=g,
            lr_readout=lr_readout,
            lr_hidden=lr_hidden,
            W1=W1,
            b1=b1,
            W2=W2,
            gain=gain,
            num_iters=num_iters,
            damping=damping,
            readout=readout,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            save_for_bwd=False,
        )
    return o, S, M_k, M_q


@torch.compiler.disable
def chunk_parattt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lr_readout: torch.Tensor,
    lr_hidden: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor | None = None,
    W2: torch.Tensor | None = None,
    gain: torch.Tensor | None = None,
    num_iters: int = 2,
    damping: float = 0.8,
    readout: str = 'centered',
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    hidden_grad_damping: float | None = None,
    hidden_grad_damping_eps: float = 1e-12,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    r"""
    Chunkwise-parallel ParaTTT: `num_iters` refinement iterations of the hidden-layer gradient trajectory,
    followed by the final hidden scans and one delta rule of the readout.
    See `naive_picard_parattt` in `fla.ops.parattt.naive` for the reference implementation,
    and `naive_recurrent_parattt` for the recurrence this converges to.

    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`, RMS-normalized (:math:`\|q_t\| = \sqrt K`).
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`, RMS-normalized (:math:`\|k_t\| = \sqrt K`; `chunk_parattt`
            normalizes by :math:`1 / \sqrt K` assuming unit RMS norm).
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        g (torch.Tensor):
            log decay of shape `[B, T, H]`, shared by the two layers of the memory.
        lr_readout (torch.Tensor):
            learning rate of the readout layer of shape `[B, T, H]`.
        lr_hidden (torch.Tensor):
            learning rate of the hidden layer of shape `[B, T, H]`;
            as the write rate of the hidden scan it is clamped to at most 1.
        W1 (torch.Tensor):
            slow hidden weight of shape `[H, D, K]`.
        b1 (torch.Tensor, Optional):
            hidden bias of shape `[H, D]`. Default: `None`.
        W2 (torch.Tensor, Optional):
            slow readout of shape `[H, D, V]` in fp32; required unless `readout='zero'`. Default: `None`.
        gain (torch.Tensor, Optional):
            per-head gain on the fast part of the hidden pre-activation of shape `[H]`. Default: `None`.
        num_iters (int):
            number of refinement iterations; `0` freezes the hidden layer. Default: `2`.
        damping (float):
            mixing factor of the damped Picard update. Default: `0.8`.
        readout (str):
            `'centered'`, `'uncentered'` or `'zero'`. Default: `'centered'`.
        output_final_state (bool):
            whether to return the final state `(S, M_k, M_q)`. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            cumulative sequence lengths of shape `[N + 1]` for variable-length inputs with `B = 1`. Default: `None`.
        hidden_grad_damping (float, Optional):
            if set to :math:`\lambda`, the gradient with respect to the values written by the key-side hidden scans
            is divided, per sequence, head and channel, by :math:`(1 + \lambda \|dv\|^2 / (\|do\|^2 + \epsilon))^{1/2}`,
            where `do` is the gradient with respect to the reads of the scan.
            Backward only; the forward is unaffected. Default: `None`.
        hidden_grad_damping_eps (float):
            the :math:`\epsilon` of `hidden_grad_damping`. Default: `1e-12`.

    Returns:
        o (torch.Tensor):
            outputs of shape `[B, T, H, V]`.
        final_state (tuple):
            `(S, M_k, M_q)` of shapes `[N, H, D, V]`, `[N, H, K, D]`, `[N, H, K, D]` if `output_final_state`.
    """
    assert readout in READOUT_MODES, f"readout must be one of {READOUT_MODES}, got {readout!r}"
    if (W2 is None) != (readout == 'zero'):
        raise ValueError("W2 must be given for the 'centered' and 'uncentered' readouts and omitted for 'zero'.")
    if cu_seqlens is not None and k.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {k.shape[0]} when using `cu_seqlens`."
            f"Please flatten variable-length inputs before processing.",
        )
    for name, x in (('g', g), ('lr_readout', lr_readout), ('lr_hidden', lr_hidden)):
        if x.shape != k.shape[:3]:
            raise ValueError(f"{name} must have shape [B, T, H]={list(k.shape[:3])}, got {list(x.shape)}.")
    if b1 is not None and b1.shape != W1.shape[:2]:
        raise ValueError(f"b1 must have shape [H, D]={list(W1.shape[:2])}, got {list(b1.shape)}.")
    if gain is not None and gain.shape != W1.shape[:1]:
        raise ValueError(f"gain must have shape [H]={list(W1.shape[:1])}, got {list(gain.shape)}.")

    need_grad = torch.is_grad_enabled() and any(
        x is not None and x.requires_grad
        for x in (q, k, v, g, lr_readout, lr_hidden, W1, b1, W2, gain)
    )
    if not need_grad:
        o, S, M_k, M_q = _chunk_parattt_no_grad_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            lr_readout=lr_readout,
            lr_hidden=lr_hidden,
            W1=W1,
            b1=b1,
            W2=W2,
            gain=gain,
            num_iters=num_iters,
            damping=float(damping),
            readout=readout,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
        )
    else:
        o, S, M_k, M_q = ChunkParaTTTFunction.apply(
            q,
            k,
            v,
            g,
            lr_readout,
            lr_hidden,
            W1,
            b1,
            W2,
            gain,
            num_iters,
            float(damping),
            readout,
            output_final_state,
            cu_seqlens,
            hidden_grad_damping,
            float(hidden_grad_damping_eps),
        )

    if not output_final_state:
        return o, None
    return o, (S, M_k, M_q)
