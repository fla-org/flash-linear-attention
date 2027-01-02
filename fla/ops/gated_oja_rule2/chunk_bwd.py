# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.gated_oja_rule.chunk_h import chunk_oja_bwd_dhu, chunk_oja_bwd_dvwg_h, chunk_oja_fwd_h
from fla.ops.gated_oja_rule.chunk_o import chunk_oja_bwd_dA, chunk_oja_bwd_dqk, chunk_oja_bwd_dv_o
from fla.ops.gated_oja_rule2.chunk_kkt import chunk_oja2_kkt_bwd_gk
from fla.ops.gated_oja_rule2.wy_fast import prepare_wy_repr_bwd_oja2, recompute_w_u_fwd_oja2
from fla.ops.utils import chunk_local_cumsum


@triton.jit(do_not_specialize=['T'])
def chunk_oja2_bwd_accum_kernel(
    dv,
    dv1,
    dv2,
    db,
    db2,
    dgv,
    dgv2,
    dgv3,
    T,
    H: tl.constexpr,
    M: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
):
    i_m, i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    o_m = i_m * BM + tl.arange(0, BM).to(tl.int64)
    mask = (o_t[:, None] < T) & (o_m[None, :] < M)
    off = ((i_b * T + o_t[:, None]) * H + i_h) * M + o_m[None, :]

    b_dv = tl.load(dv + off, mask=mask, other=0.0).to(tl.float32)
    b_dv += tl.load(dv1 + off, mask=mask, other=0.0).to(tl.float32)
    b_dv += tl.load(dv2 + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(dv + off, b_dv.to(dv.dtype.element_ty), mask=mask)

    b_db = tl.load(db + off, mask=mask, other=0.0).to(tl.float32)
    b_db += tl.load(db2 + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(db + off, b_db.to(db.dtype.element_ty), mask=mask)

    b_dg = tl.load(dgv + off, mask=mask, other=0.0).to(tl.float32)
    b_dg += tl.load(dgv2 + off, mask=mask, other=0.0).to(tl.float32)
    b_dg += tl.load(dgv3 + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(dgv + off, b_dg.to(dgv.dtype.element_ty), mask=mask)


def chunk_oja2_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gv: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    A: torch.Tensor,
    o: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    w, u, vg = recompute_w_u_fwd_oja2(
        k=k,
        v=v,
        b_gate=b,
        c_gate=c,
        A=A,
        gv=gv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    h, k_new, _ = chunk_oja_fwd_h(
        v=vg,
        w=w,
        u=u,
        gv=gv,
        initial_state=initial_state,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    del u

    dAqk = chunk_oja_bwd_dA(
        v=v,
        gv=gv,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    Aqk, dq, dk_new = chunk_oja_bwd_dqk(
        q=q,
        k=k_new,
        h=h,
        gv=gv,
        dA=dAqk,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    del dAqk

    dh, dh0, dk_new = chunk_oja_bwd_dhu(
        q=q,
        vg=vg,
        w=w,
        gv=gv,
        h0=initial_state,
        dht=dht,
        do=do,
        dk=dk_new,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        states_in_fp32=False,
        chunk_size=chunk_size,
    )
    del vg, w

    dv, dw, dgv_last = chunk_oja_bwd_dvwg_h(
        k=k_new,
        v=v,
        gv=gv,
        h=h,
        dh=dh,
        dk=dk_new,
        dgk=None,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    del k_new, h, dh

    dv, dgv1 = chunk_oja_bwd_dv_o(
        v=v,
        gv=gv,
        o=o,
        A=Aqk,
        dv=dv,
        do=do,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    del Aqk

    dk, dv1, db, dc, dgv2, dAvv = prepare_wy_repr_bwd_oja2(
        k=k,
        v=v,
        b_gate=b,
        c_gate=c,
        A=A,
        dw=dw,
        du=dk_new,
        gv=gv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    del dw, dk_new

    dv2, dgv3, db2 = chunk_oja2_kkt_bwd_gk(
        k=v,
        g=gv,
        b=b,
        dA=dAvv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    del dAvv

    B, T, H, M = v.shape
    BM = min(128, max(16, triton.next_power_of_2(M)))
    BT_acc = 16
    chunk_oja2_bwd_accum_kernel[(triton.cdiv(M, BM), triton.cdiv(T, BT_acc), B * H)](
        dv=dv,
        dv1=dv1,
        dv2=dv2,
        db=db,
        db2=db2,
        dgv=dgv1,
        dgv2=dgv2,
        dgv3=dgv3,
        T=T,
        H=H,
        M=M,
        BT=BT_acc,
        BM=BM,
        num_warps=4,
    )
    del dv1, dv2, db2, dgv2, dgv3

    dgv = dgv_last.add_(chunk_local_cumsum(
        g=dgv1,
        chunk_size=chunk_size,
        reverse=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    ))
    return dq, dk, dv, db, dc, dgv, dh0
