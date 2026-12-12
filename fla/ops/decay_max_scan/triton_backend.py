# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Triton backend of the decay-max scan.

Dense and packed batches share one code path, a scan over chunks of packed rows: a dense `[B, T, D, H]` batch is `B`
sequences of equal length, whose layout follows from `T` alone, while a packed batch reads its layout from
`cu_seqlens`. The lanes `(d, h)` of a row are flattened, so that every load is contiguous.

Each direction is a three-pass scan. The forward computes the carry of each chunk (a chunk-local reverse scan), composes
the carries into the state entering each chunk (one sequential sweep per sequence), and writes the outputs with one
program per chunk. The backward mirrors these passes for the reverse recurrence `r_t = ge_t + rho_{t+1} * r_{t+1}`,
recomputing the per-position coefficients from the saved tensors instead of materializing them.
"""

import torch
import triton
import triton.language as tl

from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.op import exp, unflatten_program_id
from fla.ops.utils.softplus import softplus
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

BLOCK_DH = 256
NUM_WARPS = 4


@triton.jit
def decay_max_scan_chunk_range(
    p_cu_seqlens,
    p_chunk_indices,
    i_c,
    T,
    CHUNK: tl.constexpr,
    DENSE: tl.constexpr,
):
    """Sequence `i_c` belongs to, the sequence's token range `[i_sb, i_se)` and the chunk's token range `[i_b, i_e)`."""
    if DENSE:
        i_nt = tl.cdiv(T, CHUNK).to(tl.int64)
        i_s = i_c // i_nt
        i_sb = i_s * T
        i_se = i_sb + T
        i_b = i_sb + (i_c % i_nt) * CHUNK
        i_e = tl.minimum(i_b + CHUNK, i_se)
    else:
        i_s = tl.load(p_chunk_indices + i_c * 2).to(tl.int64)
        i_n = tl.load(p_chunk_indices + i_c * 2 + 1).to(tl.int64)
        i_sb = tl.load(p_cu_seqlens + i_s).to(tl.int64)
        i_se = tl.load(p_cu_seqlens + i_s + 1).to(tl.int64)
        i_b = i_sb + i_n * CHUNK
        i_e = tl.minimum(i_b + CHUNK, i_se)
    return i_s, i_sb, i_se, i_b, i_e


@triton.jit(do_not_specialize=['T'])
def decay_max_scan_fwd_kernel_carry(
    p_x,
    p_v,
    p_b,
    p_cm,
    p_cg,
    p_cu_seqlens,
    p_chunk_indices,
    T,
    H: tl.constexpr,
    DH: tl.constexpr,
    CHUNK: tl.constexpr,
    DENSE: tl.constexpr,
    USE_DECAY: tl.constexpr,
    BLOCK_DH: tl.constexpr,
):
    i_l, i_c = unflatten_program_id(tl.cdiv(DH, BLOCK_DH))
    o_l = (i_l * BLOCK_DH + tl.arange(0, BLOCK_DH)).to(tl.int64)
    m_l = o_l < DH
    i_s, i_sb, i_se, i_b, i_e = decay_max_scan_chunk_range(p_cu_seqlens, p_chunk_indices, i_c, T, CHUNK, DENSE)
    if USE_DECAY:
        b_v = tl.load(p_v + o_l // H, mask=m_l, other=0.0).to(tl.float32)
        b_b = tl.load(p_b + o_l // H, mask=m_l, other=0.0).to(tl.float32)
    # [BLOCK_DH]
    b_m = tl.full([BLOCK_DH], float('-inf'), dtype=tl.float32)
    b_p = tl.full([BLOCK_DH], 1.0, dtype=tl.float32)
    for i in range(0, i_e - i_b):
        i_t = i_e - 1 - i
        b_x = tl.load(p_x + i_t * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
        if USE_DECAY:
            # a position's own gate is applied after its contribution, so the carry is relative to the chunk end
            b_m = tl.maximum(b_m, b_p * b_x)
            b_p *= exp(-softplus(b_x * b_v + b_b))
        else:
            b_m = tl.maximum(b_m, b_x)
    tl.store(p_cm + i_c * DH + o_l, b_m, mask=m_l)
    tl.store(p_cg + i_c * DH + o_l, b_p, mask=m_l)


@triton.jit(do_not_specialize=['T'])
def decay_max_scan_fwd_kernel_state(
    p_cm,
    p_cg,
    p_h,
    p_hi,
    p_cu_seqlens,
    p_chunk_offsets,
    T,
    DH: tl.constexpr,
    CHUNK: tl.constexpr,
    DENSE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    BLOCK_DH: tl.constexpr,
):
    i_l, i_s = unflatten_program_id(tl.cdiv(DH, BLOCK_DH))
    o_l = (i_l * BLOCK_DH + tl.arange(0, BLOCK_DH)).to(tl.int64)
    m_l = o_l < DH
    if DENSE:
        i_o = i_s * tl.cdiv(T, CHUNK).to(tl.int64)
        i_b = i_s * T
        i_e = i_b + T
    else:
        i_o = tl.load(p_chunk_offsets + i_s).to(tl.int64)
        i_b = tl.load(p_cu_seqlens + i_s).to(tl.int64)
        i_e = tl.load(p_cu_seqlens + i_s + 1).to(tl.int64)
    if USE_INITIAL_STATE:
        b_h = tl.load(p_h + i_s * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
    else:
        b_h = tl.full([BLOCK_DH], float('-inf'), dtype=tl.float32)
    for i in range(0, tl.cdiv(i_e - i_b, CHUNK)):
        tl.store(p_hi + (i_o + i) * DH + o_l, b_h, mask=m_l)
        b_m = tl.load(p_cm + (i_o + i) * DH + o_l, mask=m_l, other=float('-inf')).to(tl.float32)
        b_p = tl.load(p_cg + (i_o + i) * DH + o_l, mask=m_l, other=1.0).to(tl.float32)
        # a cold start has no state term, and a fully decayed carry must not turn it into 0 * -inf
        b_h = tl.maximum(tl.where(b_h > float('-inf'), b_p * b_h, float('-inf')), b_m)


@triton.jit(do_not_specialize=['T'])
def decay_max_scan_fwd_kernel_o(
    p_x,
    p_v,
    p_b,
    p_hi,
    p_o,
    p_out,
    p_hs,
    p_cu_seqlens,
    p_chunk_indices,
    T,
    H: tl.constexpr,
    DH: tl.constexpr,
    CHUNK: tl.constexpr,
    DENSE: tl.constexpr,
    USE_DECAY: tl.constexpr,
    CAST_OUTPUT: tl.constexpr,
    BLOCK_DH: tl.constexpr,
):
    i_l, i_c = unflatten_program_id(tl.cdiv(DH, BLOCK_DH))
    o_l = (i_l * BLOCK_DH + tl.arange(0, BLOCK_DH)).to(tl.int64)
    m_l = o_l < DH
    i_s, i_sb, i_se, i_b, i_e = decay_max_scan_chunk_range(p_cu_seqlens, p_chunk_indices, i_c, T, CHUNK, DENSE)
    if USE_DECAY:
        b_v = tl.load(p_v + o_l // H, mask=m_l, other=0.0).to(tl.float32)
        b_b = tl.load(p_b + o_l // H, mask=m_l, other=0.0).to(tl.float32)
    b_h = tl.load(p_hi + i_c * DH + o_l, mask=m_l, other=float('-inf')).to(tl.float32)
    for i in range(0, i_e - i_b):
        i_t = i_b + i
        b_x = tl.load(p_x + i_t * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
        if USE_DECAY:
            # a cold start has no state term, and a zero gate must not turn it into 0 * -inf
            b_c = tl.where(b_h > float('-inf'), exp(-softplus(b_x * b_v + b_b)) * b_h, float('-inf'))
            b_h = tl.maximum(b_c, b_x)
        else:
            b_h = tl.maximum(b_h, b_x)
        tl.store(p_o + i_t * DH + o_l, b_h, mask=m_l)
        if CAST_OUTPUT:
            tl.store(p_out + i_t * DH + o_l, b_h.to(p_out.dtype.element_ty), mask=m_l)
    # the state of a sequence is the output at its last position
    tl.store(p_hs + i_s * DH + o_l, b_h, mask=m_l & (i_e == i_se))


@triton.jit
def decay_max_scan_bwd_coeff(
    b_x,
    b_rp,
    m_first,
    b_v,
    b_b,
    USE_DECAY: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
):
    """Gate, gate sigmoid and input-branch indicator of one position, given the state `b_rp` entering it."""
    if USE_DECAY:
        b_pre = b_x * b_v + b_b
        b_g = exp(-softplus(b_pre))
        b_sig = tl.sigmoid(b_pre)
    else:
        b_g = 1.0
        b_sig = 0.0
    # the input branch wins ties, and a sequence without an initial state always takes it at its first position
    b_xwin = (b_x >= b_g * b_rp).to(tl.float32)
    if not USE_INITIAL_STATE:
        b_xwin = tl.where(m_first, 1.0, b_xwin)
    return b_g, b_sig, b_xwin


@triton.jit(do_not_specialize=['T'])
def decay_max_scan_bwd_kernel_carry(
    p_x,
    p_o,
    p_h,
    p_v,
    p_b,
    p_ge,
    p_gs,
    p_cs,
    p_cp,
    p_cf,
    p_cu_seqlens,
    p_chunk_indices,
    T,
    H: tl.constexpr,
    DH: tl.constexpr,
    CHUNK: tl.constexpr,
    DENSE: tl.constexpr,
    USE_DECAY: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRAD: tl.constexpr,
    BLOCK_DH: tl.constexpr,
):
    i_l, i_c = unflatten_program_id(tl.cdiv(DH, BLOCK_DH))
    o_l = (i_l * BLOCK_DH + tl.arange(0, BLOCK_DH)).to(tl.int64)
    m_l = o_l < DH
    i_s, i_sb, i_se, i_b, i_e = decay_max_scan_chunk_range(p_cu_seqlens, p_chunk_indices, i_c, T, CHUNK, DENSE)
    if USE_DECAY:
        b_v = tl.load(p_v + o_l // H, mask=m_l, other=0.0).to(tl.float32)
        b_b = tl.load(p_b + o_l // H, mask=m_l, other=0.0).to(tl.float32)
    else:
        b_v = 0.0
        b_b = 0.0
    if USE_INITIAL_STATE:
        b_h = tl.load(p_h + i_s * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
    if USE_FINAL_STATE_GRAD:
        b_gs = tl.load(p_gs + i_s * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
    # [BLOCK_DH]
    b_s = tl.zeros([BLOCK_DH], dtype=tl.float32)
    b_p = tl.full([BLOCK_DH], 1.0, dtype=tl.float32)
    # coefficient of the next (more recent) position, which scales everything after the current one
    b_rn = tl.full([BLOCK_DH], 1.0, dtype=tl.float32)
    for i in range(0, i_e - i_b):
        i_t = i_e - 1 - i
        b_x = tl.load(p_x + i_t * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
        m_first = m_l & (i_t == i_sb)
        b_rp = tl.load(p_o + (i_t - 1) * DH + o_l, mask=m_l & (i_t > i_sb), other=0.0).to(tl.float32)
        if USE_INITIAL_STATE:
            b_rp = tl.where(m_first, b_h, b_rp)
        b_g, b_sig, b_xwin = decay_max_scan_bwd_coeff(b_x, b_rp, m_first, b_v, b_b, USE_DECAY, USE_INITIAL_STATE)
        b_ge = tl.load(p_ge + i_t * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
        if USE_FINAL_STATE_GRAD:
            # the state of a sequence is the output at its last position
            b_ge += tl.where(i_t == i_se - 1, b_gs, 0.0)
        b_s = b_ge + b_rn * b_s
        b_p = b_rn * b_p
        b_rn = (1.0 - b_xwin) * b_g
    tl.store(p_cs + i_c * DH + o_l, b_s, mask=m_l)
    tl.store(p_cp + i_c * DH + o_l, b_p, mask=m_l)
    tl.store(p_cf + i_c * DH + o_l, b_rn, mask=m_l)


@triton.jit(do_not_specialize=['T'])
def decay_max_scan_bwd_kernel_state(
    p_cs,
    p_cp,
    p_cf,
    p_ci,
    p_cu_seqlens,
    p_chunk_offsets,
    T,
    DH: tl.constexpr,
    CHUNK: tl.constexpr,
    DENSE: tl.constexpr,
    BLOCK_DH: tl.constexpr,
):
    i_l, i_s = unflatten_program_id(tl.cdiv(DH, BLOCK_DH))
    o_l = (i_l * BLOCK_DH + tl.arange(0, BLOCK_DH)).to(tl.int64)
    m_l = o_l < DH
    if DENSE:
        i_o = i_s * tl.cdiv(T, CHUNK).to(tl.int64)
        i_nc = tl.cdiv(T, CHUNK).to(tl.int64)
    else:
        i_o = tl.load(p_chunk_offsets + i_s).to(tl.int64)
        i_nc = tl.cdiv(tl.load(p_cu_seqlens + i_s + 1).to(tl.int64) - tl.load(p_cu_seqlens + i_s).to(tl.int64), CHUNK)
    # [BLOCK_DH]
    # gradient at the start, and the coefficient at the first position, of the chunk following the current one
    b_r = tl.zeros([BLOCK_DH], dtype=tl.float32)
    b_rf = tl.full([BLOCK_DH], 1.0, dtype=tl.float32)
    for i in range(0, i_nc):
        i_c = i_nc - 1 - i
        # the gradient entering the current chunk is the one at the next chunk's start, scaled by its first coefficient
        tl.store(p_ci + (i_o + i_c) * DH + o_l, b_rf * b_r, mask=m_l)
        b_s = tl.load(p_cs + (i_o + i_c) * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
        b_p = tl.load(p_cp + (i_o + i_c) * DH + o_l, mask=m_l, other=1.0).to(tl.float32)
        b_rf = tl.load(p_cf + (i_o + i_c) * DH + o_l, mask=m_l, other=1.0).to(tl.float32)
        b_r = b_s + b_p * b_r


@triton.jit(do_not_specialize=['T'])
def decay_max_scan_bwd_kernel_grad(
    p_x,
    p_o,
    p_h,
    p_v,
    p_b,
    p_ge,
    p_gs,
    p_ci,
    p_gx,
    p_gvx,
    p_gb,
    p_r0,
    p_cu_seqlens,
    p_chunk_indices,
    T,
    H: tl.constexpr,
    DH: tl.constexpr,
    CHUNK: tl.constexpr,
    DENSE: tl.constexpr,
    USE_DECAY: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRAD: tl.constexpr,
    BLOCK_DH: tl.constexpr,
):
    i_l, i_c = unflatten_program_id(tl.cdiv(DH, BLOCK_DH))
    o_l = (i_l * BLOCK_DH + tl.arange(0, BLOCK_DH)).to(tl.int64)
    m_l = o_l < DH
    i_s, i_sb, i_se, i_b, i_e = decay_max_scan_chunk_range(p_cu_seqlens, p_chunk_indices, i_c, T, CHUNK, DENSE)
    if USE_DECAY:
        b_v = tl.load(p_v + o_l // H, mask=m_l, other=0.0).to(tl.float32)
        b_b = tl.load(p_b + o_l // H, mask=m_l, other=0.0).to(tl.float32)
    else:
        b_v = 0.0
        b_b = 0.0
    if USE_INITIAL_STATE:
        b_h = tl.load(p_h + i_s * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
    if USE_FINAL_STATE_GRAD:
        b_gs = tl.load(p_gs + i_s * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
    b_j = tl.load(p_ci + i_c * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
    # [BLOCK_DH]
    b_s = tl.zeros([BLOCK_DH], dtype=tl.float32)
    b_p = tl.full([BLOCK_DH], 1.0, dtype=tl.float32)
    b_rn = tl.full([BLOCK_DH], 1.0, dtype=tl.float32)
    for i in range(0, i_e - i_b):
        i_t = i_e - 1 - i
        b_ge = tl.load(p_ge + i_t * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
        if USE_FINAL_STATE_GRAD:
            # the state of a sequence is the output at its last position
            b_ge += tl.where(i_t == i_se - 1, b_gs, 0.0)
        b_r = b_ge + b_rn * (b_s + b_p * b_j)
        b_x = tl.load(p_x + i_t * DH + o_l, mask=m_l, other=0.0).to(tl.float32)
        m_first = m_l & (i_t == i_sb)
        b_rp = tl.load(p_o + (i_t - 1) * DH + o_l, mask=m_l & (i_t > i_sb), other=0.0).to(tl.float32)
        if USE_INITIAL_STATE:
            b_rp = tl.where(m_first, b_h, b_rp)
        b_g, b_sig, b_xwin = decay_max_scan_bwd_coeff(b_x, b_rp, m_first, b_v, b_b, USE_DECAY, USE_INITIAL_STATE)
        # gradient of the gate's pre-activation
        b_dpre = -b_r * b_rp * (1.0 - b_xwin) * b_g * b_sig
        tl.store(p_gx + i_t * DH + o_l, (b_xwin * b_r + b_dpre * b_v).to(p_gx.dtype.element_ty), mask=m_l)
        if USE_DECAY:
            tl.store(p_gvx + i_t * DH + o_l, b_dpre * b_x, mask=m_l)
            tl.store(p_gb + i_t * DH + o_l, b_dpre, mask=m_l)
        # the gradient of the initial state is the one reaching the first position of the sequence through its state
        tl.store(p_r0 + i_s * DH + o_l, (1.0 - b_xwin) * b_g * b_r, mask=m_first)
        b_s = b_ge + b_rn * b_s
        b_p = b_rn * b_p
        b_rn = (1.0 - b_xwin) * b_g


class DecayMaxScanFn(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, x, state, v, b, cu_seqlens, chunk_indices, chunk_offsets, chunk_size):
        B, T, D, H = x.shape
        DH = D * H
        # a dense batch is a packed batch of `B` sequences of length `T`, whose layout needs no index tensors
        dense = cu_seqlens is None
        N, NC = (B, B * triton.cdiv(T, chunk_size)) if dense else (cu_seqlens.numel() - 1, chunk_indices.shape[0])
        x = x.view(B * T, DH)
        use_decay, use_state = v is not None, state is not None
        cast_output = x.dtype != torch.float32
        # unused optional inputs are passed as unused pointers, which the kernels never read
        pv, pb = (v, b) if use_decay else (x, x)
        ph = state if use_state else x
        p_meta = x if dense else cu_seqlens
        pi_meta = x if dense else chunk_indices
        po_meta = x if dense else chunk_offsets
        n_grid, n_lb = NC * triton.cdiv(DH, BLOCK_DH), triton.cdiv(DH, BLOCK_DH)
        meta = dict(DH=DH, CHUNK=chunk_size, DENSE=dense, BLOCK_DH=BLOCK_DH, num_warps=NUM_WARPS)
        o = torch.empty(B * T, DH, dtype=torch.float32, device=x.device)
        # the float32 outputs are what the backward reads, so only low-precision inputs need a second copy
        out = torch.empty(B * T, DH, dtype=x.dtype, device=x.device) if cast_output else o
        hs = torch.empty(N, DH, dtype=torch.float32, device=x.device)
        cm = torch.empty(NC, DH, dtype=torch.float32, device=x.device)
        cg = torch.empty(NC, DH, dtype=torch.float32, device=x.device)
        hi = torch.empty(NC, DH, dtype=torch.float32, device=x.device)

        decay_max_scan_fwd_kernel_carry[(n_grid,)](
            x, pv, pb, cm, cg, p_meta, pi_meta, T,
            H=H, USE_DECAY=use_decay, **meta,
        )
        decay_max_scan_fwd_kernel_state[(N * n_lb,)](
            cm, cg, ph, hi, p_meta, po_meta, T,
            USE_INITIAL_STATE=use_state, **meta,
        )
        decay_max_scan_fwd_kernel_o[(n_grid,)](
            x, pv, pb, hi, o, out, hs, p_meta, pi_meta, T,
            H=H, USE_DECAY=use_decay, CAST_OUTPUT=cast_output, **meta,
        )
        ctx.save_for_backward(x, o, state, v, b, cu_seqlens, chunk_indices, chunk_offsets)
        ctx.meta = (B, T, D, H, chunk_size)
        return out.view(B, T, D, H), hs.view(N, D, H)

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, ge, gs):
        x, o, state, v, b, cu_seqlens, chunk_indices, chunk_offsets = ctx.saved_tensors
        B, T, D, H, chunk_size = ctx.meta
        TT, DH = x.shape
        dense = cu_seqlens is None
        N, NC = (B, B * triton.cdiv(T, chunk_size)) if dense else (cu_seqlens.numel() - 1, chunk_indices.shape[0])
        use_decay, use_state, use_state_grad = v is not None, state is not None, gs is not None
        # unused optional inputs are passed as unused pointers, which the kernels never read
        pv, pb = (v, b) if use_decay else (x, x)
        ph = state if use_state else x
        pg = gs.float() if use_state_grad else x
        p_meta = x if dense else cu_seqlens
        pi_meta = x if dense else chunk_indices
        po_meta = x if dense else chunk_offsets
        n_grid, n_lb = NC * triton.cdiv(DH, BLOCK_DH), triton.cdiv(DH, BLOCK_DH)
        meta = dict(DH=DH, CHUNK=chunk_size, DENSE=dense, BLOCK_DH=BLOCK_DH, num_warps=NUM_WARPS)
        flags = dict(
            USE_DECAY=use_decay,
            USE_INITIAL_STATE=use_state,
            USE_FINAL_STATE_GRAD=use_state_grad,
        )
        gx = torch.empty(TT, DH, dtype=x.dtype, device=x.device)
        r0 = torch.empty(N, DH, dtype=torch.float32, device=x.device)
        cs = torch.empty(NC, DH, dtype=torch.float32, device=x.device)
        cp = torch.empty(NC, DH, dtype=torch.float32, device=x.device)
        cf = torch.empty(NC, DH, dtype=torch.float32, device=x.device)
        ci = torch.empty(NC, DH, dtype=torch.float32, device=x.device)
        # per-position sums for the gradients of `decay_v` and `decay_b`, reduced over time and heads below
        gpar = torch.empty(2, TT, D, H, dtype=torch.float32, device=x.device) if use_decay else None
        pgvx, pgb = (gpar[0], gpar[1]) if use_decay else (x, x)

        decay_max_scan_bwd_kernel_carry[(n_grid,)](
            x, o, ph, pv, pb, ge, pg, cs, cp, cf, p_meta, pi_meta, T,
            H=H, **flags, **meta,
        )
        decay_max_scan_bwd_kernel_state[(N * n_lb,)](
            cs, cp, cf, ci, p_meta, po_meta, T,
            **meta,
        )
        decay_max_scan_bwd_kernel_grad[(n_grid,)](
            x, o, ph, pv, pb, ge, pg, ci, gx, pgvx, pgb, r0, p_meta, pi_meta, T,
            H=H, **flags, **meta,
        )

        gh = r0.view(state.shape).to(state.dtype) if use_state else None
        gv, gb = gpar.sum((1, 3)) if use_decay else (None, None)
        return (
            gx.view(B, T, D, H) if ctx.needs_input_grad[0] else None,
            gh if use_state and ctx.needs_input_grad[1] else None,
            gv if ctx.needs_input_grad[2] else None,
            gb if ctx.needs_input_grad[3] else None,
            None,
            None,
            None,
            None,
        )


def triton_decay_max_scan(
    x: torch.Tensor,
    decay_v: torch.Tensor | None,
    decay_b: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
):
    if cu_seqlens is None:
        chunk_indices = chunk_offsets = None
    else:
        cu_seqlens = cu_seqlens.contiguous()
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, chunk_size)
    return DecayMaxScanFn.apply(
        x,
        initial_state,
        None if decay_v is None else decay_v.float(),
        None if decay_b is None else decay_b.float(),
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        chunk_size,
    )
