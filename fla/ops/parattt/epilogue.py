# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""
Pointwise parts of a ParaTTT iteration, fused into 2D-tiled Triton kernels.

`anchored_target` forms the target of the hidden layer's delta rule.
`hidden_features` turns the hidden pre-activation into the features, the forward pass of the memory MLP,
with optional fused gain scaling and centered slow-feature subtraction.
`hidden_update` turns the readout's feature gradient into the next estimate of the hidden-layer writes:
the backward pass of the memory MLP, followed by the damped update.
All are differentiable: training back-propagates through the iterations, so `hidden_update` has a second-order backward.
"""

import torch
import triton
import triton.language as tl

from fla.utils import autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, get_multiprocessor_count, input_guard

_TILED_CONFIGS = [
    triton.Config({'BT': BT}, num_warps=num_warps, num_stages=1)
    for BT in [8, 16, 32]
    for num_warps in [2, 4, 8]
]


@triton.autotune(
    configs=_TILED_CONFIGS,
    key=['D', 'IS_FP32'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['NT_TOTAL'])
def hidden_features_fwd_kernel(
    a,
    z0,
    b1,
    gain,
    phi0_in,
    phi,
    z,
    h,
    c_out,
    diff_scale,
    NT_TOTAL,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    IS_FP32: tl.constexpr,
    USE_A: tl.constexpr,
    USE_GAIN: tl.constexpr,
    USE_BIAS: tl.constexpr,
    SAVE_Z: tl.constexpr,
    SAVE_H: tl.constexpr,
    CENTERED_DIFF: tl.constexpr,
    SUB_PHI0: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < NT_TOTAL
    m_d = o_d < D
    m = m_t[:, None] & m_d[None, :]
    off = (o_t * H + i_h)[:, None] * D + o_d[None, :]

    b_z0 = tl.load(z0 + off, mask=m, other=0.0).to(tl.float32)
    if USE_BIAS:
        b_b1 = tl.load(b1 + i_h * D + o_d, mask=m_d, other=0.0).to(tl.float32)
        b_z0 = b_z0 + b_b1[None, :]

    if USE_A:
        b_a = tl.load(a + off, mask=m, other=0.0).to(tl.float32)
        if USE_GAIN:
            b_gain = tl.load(gain + i_h).to(tl.float32)
            b_z = b_z0 + b_a * b_gain
        else:
            b_z = b_z0 + b_a
    else:
        b_z = b_z0

    b_h = b_z / (1.0 + tl.exp(-b_z))
    b_r = tl.sqrt(tl.sum(b_h * b_h, axis=1) + 1e-24)
    b_phi = b_h * tl.minimum(1.0 / b_r, 1.0)[:, None]

    tl.store(phi + off, b_phi.to(phi.dtype.element_ty), mask=m)
    if SAVE_Z:
        tl.store(z + off, b_z.to(z.dtype.element_ty), mask=m)
    if SAVE_H:
        tl.store(h + off, b_h.to(h.dtype.element_ty), mask=m)
    if CENTERED_DIFF:
        b_h0 = b_z0 / (1.0 + tl.exp(-b_z0))
        b_r0 = tl.sqrt(tl.sum(b_h0 * b_h0, axis=1) + 1e-24)
        b_phi0 = b_h0 * tl.minimum(1.0 / b_r0, 1.0)[:, None]
        b_c = (b_phi - b_phi0) * diff_scale
        tl.store(c_out + off, b_c.to(c_out.dtype.element_ty), mask=m)
    elif SUB_PHI0:
        b_phi0 = tl.load(phi0_in + off, mask=m, other=0.0).to(tl.float32)
        b_c = (b_phi - b_phi0) * diff_scale
        tl.store(c_out + off, b_c.to(c_out.dtype.element_ty), mask=m)


@triton.autotune(
    configs=_TILED_CONFIGS,
    key=['D', 'IS_FP32', 'USE_BIAS', 'USE_GAIN'],
    restore_value=['dz0'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['NT_TOTAL', 'NUM_GROUPS'])
def hidden_features_bwd_kernel(
    a,
    z0,
    b1,
    gain,
    z,
    h,
    dphi,
    dz_saved,
    dh_saved,
    dc,
    da,
    dz0,
    db1_part,
    dgain_part,
    diff_scale,
    NT_TOTAL,
    NUM_GROUPS,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    IS_FP32: tl.constexpr,
    USE_A: tl.constexpr,
    USE_GAIN: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_DZ: tl.constexpr,
    USE_DH: tl.constexpr,
    USE_DC: tl.constexpr,
    CENTERED_DIFF: tl.constexpr,
    HAS_H: tl.constexpr,
    ACCUM_DZ0: tl.constexpr,
):
    """Persistent strided loop over token tiles with non-atomic per-group reduction for db1 and dgain."""
    i_g = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    o_d = tl.arange(0, BD)
    m_d = o_d < D

    if USE_BIAS:
        b_db1_acc = tl.zeros([BD], dtype=tl.float32)
        if CENTERED_DIFF and USE_DC:
            b_b1 = tl.load(b1 + i_h * D + o_d, mask=m_d, other=0.0).to(tl.float32)
    if USE_A and USE_GAIN:
        b_gain = tl.load(gain + i_h).to(tl.float32)
        b_dg_acc = tl.zeros([1], dtype=tl.float32)

    nt_tiles = tl.cdiv(NT_TOTAL, BT)
    for i_t in tl.range(i_g, nt_tiles, NUM_GROUPS):
        o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
        m_t = o_t < NT_TOTAL
        m = m_t[:, None] & m_d[None, :]
        off = (o_t * H + i_h)[:, None] * D + o_d[None, :]

        b_z = tl.load(z + off, mask=m, other=0.0).to(tl.float32)
        b_sig = 1.0 / (1.0 + tl.exp(-b_z))
        if HAS_H:
            b_h = tl.load(h + off, mask=m, other=0.0).to(tl.float32)
        else:
            b_h = b_z * b_sig

        b_dphi = tl.load(dphi + off, mask=m, other=0.0).to(tl.float32)
        if USE_DC:
            b_dc = tl.load(dc + off, mask=m, other=0.0).to(tl.float32) * diff_scale
            b_dphi = b_dphi + b_dc

        b_r = tl.sqrt(tl.sum(b_h * b_h, axis=1) + 1e-24)
        b_hh = b_h / b_r[:, None]
        b_dot = tl.sum(b_dphi * b_hh, axis=1)
        b_dh = tl.where(b_r[:, None] >= 1.0, (b_dphi - b_hh * b_dot[:, None]) / b_r[:, None], b_dphi)
        if USE_DH:
            b_dh += tl.load(dh_saved + off, mask=m, other=0.0).to(tl.float32)
        b_dz = b_dh * (b_sig * (1.0 + b_z - b_z * b_sig))
        if USE_DZ:
            b_dz += tl.load(dz_saved + off, mask=m, other=0.0).to(tl.float32)

        if USE_A and (USE_GAIN or CENTERED_DIFF or ACCUM_DZ0):
            if USE_GAIN:
                tl.store(da + off, (b_dz * b_gain).to(da.dtype.element_ty), mask=m)
                b_a = tl.load(a + off, mask=m, other=0.0).to(tl.float32)
                b_dg_acc += tl.sum(tl.where(m, b_dz * b_a, 0.0))
            else:
                tl.store(da + off, b_dz.to(da.dtype.element_ty), mask=m)

        b_dz0 = b_dz
        if CENTERED_DIFF and USE_DC:
            b_z0 = tl.load(z0 + off, mask=m, other=0.0).to(tl.float32)
            if USE_BIAS:
                b_z0 = b_z0 + b_b1[None, :]
            b_sig0 = 1.0 / (1.0 + tl.exp(-b_z0))
            b_h0 = b_z0 * b_sig0
            b_r0 = tl.sqrt(tl.sum(b_h0 * b_h0, axis=1) + 1e-24)
            b_hh0 = b_h0 / b_r0[:, None]
            b_dphi0 = -b_dc
            b_dot0 = tl.sum(b_dphi0 * b_hh0, axis=1)
            b_dh0 = tl.where(b_r0[:, None] >= 1.0, (b_dphi0 - b_hh0 * b_dot0[:, None]) / b_r0[:, None], b_dphi0)
            b_dz0 = b_dz0 + b_dh0 * (b_sig0 * (1.0 + b_z0 - b_z0 * b_sig0))

        if USE_BIAS:
            b_db1_acc += tl.sum(tl.where(m, b_dz0, 0.0), axis=0)
        if ACCUM_DZ0:
            b_dz0 += tl.load(dz0 + off, mask=m, other=0.0).to(tl.float32)
        tl.store(dz0 + off, b_dz0.to(dz0.dtype.element_ty), mask=m)

    if USE_BIAS:
        tl.store(db1_part + (i_g * H + i_h) * D + o_d, b_db1_acc, mask=m_d)
    if USE_A and USE_GAIN:
        tl.store(dgain_part + i_g * H + i_h + tl.arange(0, 1), b_dg_acc)


@triton.autotune(configs=_TILED_CONFIGS, key=['D', 'IS_FP32', 'USE_PREV', 'HAS_H'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['NT_TOTAL'])
def hidden_update_fwd_kernel(
    e,
    z,
    h,
    lr_hidden,
    lr_readout,
    p_prev,
    p,
    damping,
    NT_TOTAL,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    IS_FP32: tl.constexpr,
    USE_PREV: tl.constexpr,
    HAS_H: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < NT_TOTAL
    m_d = o_d < D
    m = m_t[:, None] & m_d[None, :]
    off_s = o_t * H + i_h
    off = off_s[:, None] * D + o_d[None, :]

    b_lr_r = tl.maximum(tl.load(lr_readout + off_s, mask=m_t, other=1.0).to(tl.float32), 1e-4)
    b_g = tl.load(e + off, mask=m, other=0.0).to(tl.float32) / b_lr_r[:, None]
    b_z = tl.load(z + off, mask=m, other=0.0).to(tl.float32)
    b_sig = 1.0 / (1.0 + tl.exp(-b_z))
    if HAS_H:
        b_h = tl.load(h + off, mask=m, other=0.0).to(tl.float32)
    else:
        b_h = b_z * b_sig

    b_r = tl.sqrt(tl.sum(b_h * b_h, axis=1) + 1e-24)
    b_hh = b_h / b_r[:, None]
    b_dot = tl.sum(b_g * b_hh, axis=1)
    b_g = tl.where(b_r[:, None] >= 1.0, (b_g - b_hh * b_dot[:, None]) / b_r[:, None], b_g)
    b_dz = b_g * (b_sig * (1.0 + b_z - b_z * b_sig))
    b_lr_h = tl.load(lr_hidden + off_s, mask=m_t, other=0.0).to(tl.float32)
    b_p = -(b_lr_h[:, None] * b_dz)
    if USE_PREV:
        b_prev = tl.load(p_prev + off, mask=m, other=0.0).to(tl.float32)
        b_p = b_prev + damping * (b_p - b_prev)
    else:
        b_p = damping * b_p
    tl.store(p + off, b_p.to(p.dtype.element_ty), mask=m)


@triton.autotune(configs=_TILED_CONFIGS, key=['D', 'IS_FP32', 'USE_PREV', 'HAS_H'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['NT_TOTAL'])
def hidden_update_bwd_kernel(
    e,
    z,
    h,
    lr_hidden,
    lr_readout,
    dp,
    de,
    dz,
    dh,
    dlr_hidden,
    dlr_readout,
    dp_prev,
    damping,
    NT_TOTAL,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    IS_FP32: tl.constexpr,
    USE_PREV: tl.constexpr,
    HAS_H: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < NT_TOTAL
    m_d = o_d < D
    m = m_t[:, None] & m_d[None, :]
    off_s = o_t * H + i_h
    off = off_s[:, None] * D + o_d[None, :]

    b_dp = tl.load(dp + off, mask=m, other=0.0).to(tl.float32)
    if USE_PREV:
        tl.store(dp_prev + off, ((1.0 - damping) * b_dp).to(dp_prev.dtype.element_ty), mask=m)
    b_dp = damping * b_dp

    b_lr_r = tl.load(lr_readout + off_s, mask=m_t, other=1.0).to(tl.float32)
    b_c = tl.maximum(b_lr_r, 1e-4)
    b_g = tl.load(e + off, mask=m, other=0.0).to(tl.float32) / b_c[:, None]
    b_z = tl.load(z + off, mask=m, other=0.0).to(tl.float32)
    b_sig = 1.0 / (1.0 + tl.exp(-b_z))
    if HAS_H:
        b_h = tl.load(h + off, mask=m, other=0.0).to(tl.float32)
    else:
        b_h = b_z * b_sig
    b_lr_h = tl.load(lr_hidden + off_s, mask=m_t, other=0.0).to(tl.float32)

    b_r = tl.sqrt(tl.sum(b_h * b_h, axis=1) + 1e-24)
    b_large = b_r >= 1.0
    b_hg = tl.sum(b_h * b_g, axis=1)
    b_gh = tl.where(b_large[:, None], (b_g - b_h * (b_hg / (b_r * b_r))[:, None]) / b_r[:, None], b_g)
    b_sp = b_sig * (1.0 + b_z - b_z * b_sig)

    b_ddz = -b_dp
    tl.store(dlr_hidden + off_s, tl.sum(b_ddz * (b_gh * b_sp), axis=1).to(dlr_hidden.dtype.element_ty), mask=m_t)
    b_ddz = b_lr_h[:, None] * b_ddz
    b_dsp = b_sig * (1.0 - b_sig) * (2.0 + b_z - 2.0 * b_z * b_sig)
    b_dz_out = b_ddz * b_gh * b_dsp

    b_dgh = b_ddz * b_sp
    b_r3 = b_r * b_r * b_r
    b_hd = tl.sum(b_h * b_dgh, axis=1)
    b_dg = tl.where(b_large[:, None], b_dgh / b_r[:, None] - b_h * (b_hd / b_r3)[:, None], b_dgh)
    b_dgh_g = tl.sum(b_dgh * b_g, axis=1)
    b_dh = -(b_dgh_g[:, None] * b_h + b_hg[:, None] * b_dgh + b_hd[:, None] * b_g) / b_r3[:, None]
    b_dh += (3.0 * b_hd * b_hg / (b_r3 * b_r * b_r))[:, None] * b_h
    b_dh = tl.where(b_large[:, None], b_dh, 0.0)

    if HAS_H:
        tl.store(dz + off, b_dz_out.to(dz.dtype.element_ty), mask=m)
        tl.store(dh + off, b_dh.to(dh.dtype.element_ty), mask=m)
    else:
        tl.store(dz + off, (b_dz_out + b_dh * b_sp).to(dz.dtype.element_ty), mask=m)

    b_dlr_r = tl.where(b_lr_r >= 1e-4, tl.sum(b_dg * (-b_g / b_c[:, None]), axis=1), 0.0)
    tl.store(dlr_readout + off_s, b_dlr_r.to(dlr_readout.dtype.element_ty), mask=m_t)
    tl.store(de + off, (b_dg / b_c[:, None]).to(de.dtype.element_ty), mask=m)


def hidden_features_bwd(
    z: torch.Tensor,
    dphi: torch.Tensor | None,
    *,
    h: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    z0: torch.Tensor | None = None,
    b1: torch.Tensor | None = None,
    gain: torch.Tensor | None = None,
    dz_saved: torch.Tensor | None = None,
    dh_saved: torch.Tensor | None = None,
    dc: torch.Tensor | None = None,
    use_a: bool = False,
    use_gain: bool = False,
    use_bias: bool = False,
    centered_diff: bool = False,
    sub_phi0: bool = False,
    diff_scale: float = 1.0,
    a_dtype: torch.dtype | None = None,
    z0_dtype: torch.dtype | None = None,
    b1_dtype: torch.dtype | None = None,
    gain_dtype: torch.dtype | None = None,
    dz0_out: torch.Tensor | None = None,
    accum_dz0: bool = False,
):
    B, T, H, D = z.shape
    NT_TOTAL = B * T
    if dphi is None:
        dphi = torch.zeros_like(z)
    z0_dt = z0_dtype or z.dtype
    a_dt = a_dtype or z.dtype
    dz0 = dz0_out if dz0_out is not None else torch.empty(B, T, H, D, device=z.device, dtype=z0_dt)
    separate_da = use_a and (use_gain or centered_diff or accum_dz0)
    da = torch.empty(B, T, H, D, device=z.device, dtype=a_dt) if separate_da else None

    n_mp = max(get_multiprocessor_count(z.device.index), 32)
    target_groups = max(4, min(64, (2 * n_mp + H - 1) // H))
    num_groups = max(1, min(triton.cdiv(max(NT_TOTAL, 1), 32), target_groups))
    db1_part = torch.empty(num_groups, H, D, device=z.device, dtype=torch.float32) if use_bias else None
    dgain_part = torch.empty(num_groups, H, device=z.device, dtype=torch.float32) if use_gain else None

    hidden_features_bwd_kernel[(num_groups, H)](
        a=a if a is not None else z,
        z0=z0 if z0 is not None else z,
        b1=b1 if b1 is not None else z,
        gain=gain if gain is not None else z,
        z=z,
        h=h if h is not None else z,
        dphi=dphi,
        dz_saved=dz_saved if dz_saved is not None else z,
        dh_saved=dh_saved if dh_saved is not None else z,
        dc=dc if dc is not None else z,
        da=da if separate_da else dz0,
        dz0=dz0,
        db1_part=db1_part if use_bias else z,
        dgain_part=dgain_part if use_gain else z,
        diff_scale=diff_scale,
        NT_TOTAL=NT_TOTAL,
        NUM_GROUPS=num_groups,
        H=H,
        D=D,
        BD=triton.next_power_of_2(D),
        IS_FP32=(z.dtype == torch.float32),
        USE_A=use_a,
        USE_GAIN=use_gain,
        USE_BIAS=use_bias,
        USE_DZ=dz_saved is not None,
        USE_DH=dh_saved is not None,
        USE_DC=dc is not None,
        CENTERED_DIFF=centered_diff,
        HAS_H=h is not None,
        ACCUM_DZ0=accum_dz0,
    )
    if use_bias:
        db1_f = db1_part[0] if num_groups == 1 else db1_part.sum(0)
        db1 = db1_f.to(b1_dtype) if b1_dtype is not None else db1_f
    else:
        db1 = None
    if use_gain:
        dgain_f = dgain_part[0] if num_groups == 1 else dgain_part.sum(0)
        dgain = dgain_f.to(gain_dtype) if gain_dtype is not None else dgain_f
    else:
        dgain = None
    if use_a:
        da_out = da if separate_da else (dz0.clone() if a_dt == z0_dt else dz0.to(a_dt))
    else:
        da_out = None
    dphi0 = None
    if sub_phi0 and dc is not None:
        dphi0 = dc.neg() if diff_scale == 1.0 else dc * (-diff_scale)
    return da_out, dz0, db1, dgain, dphi0


class HiddenFeaturesFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, a, z0, b1, gain, phi0_in, save_z, save_h, centered_diff, diff_scale, out_dtype):
        B, T, H, D = z0.shape
        NT_TOTAL = B * T
        z_dtype = z0.dtype if a is None else a.dtype
        phi_dtype = z_dtype if out_dtype is None else out_dtype
        sub_phi0 = phi0_in is not None

        phi = torch.empty(B, T, H, D, device=z0.device, dtype=phi_dtype)
        z = torch.empty(B, T, H, D, device=z0.device, dtype=z_dtype)
        h = torch.empty(B, T, H, D, device=z0.device, dtype=z_dtype) if save_h else None
        c_out = torch.empty(B, T, H, D, device=z0.device, dtype=phi_dtype) if (centered_diff or sub_phi0) else None

        def grid(meta):
            return (triton.cdiv(NT_TOTAL, meta['BT']), H)

        hidden_features_fwd_kernel[grid](
            a=a if a is not None else z0,
            z0=z0,
            b1=b1 if b1 is not None else z0,
            gain=gain if gain is not None else z0,
            phi0_in=phi0_in if sub_phi0 else z0,
            phi=phi,
            z=z,
            h=h if save_h else phi,
            c_out=c_out if (centered_diff or sub_phi0) else phi,
            diff_scale=diff_scale,
            NT_TOTAL=NT_TOTAL,
            H=H,
            D=D,
            BD=triton.next_power_of_2(D),
            IS_FP32=(z_dtype == torch.float32),
            USE_A=a is not None,
            USE_GAIN=(a is not None and gain is not None),
            USE_BIAS=b1 is not None,
            SAVE_Z=True,
            SAVE_H=save_h,
            CENTERED_DIFF=centered_diff,
            SUB_PHI0=sub_phi0,
        )
        ctx.save_for_backward(
            z,
            h if save_h else None,
            a if (a is not None and gain is not None) else None,
            gain if (a is not None and gain is not None) else None,
            z0 if centered_diff else None,
            b1 if (centered_diff and b1 is not None) else None,
        )
        ctx.set_materialize_grads(False)
        ctx.use_a = a is not None
        ctx.use_gain = a is not None and gain is not None
        ctx.use_bias = b1 is not None
        ctx.save_h = save_h
        ctx.centered_diff = centered_diff
        ctx.sub_phi0 = sub_phi0
        ctx.diff_scale = diff_scale
        ctx.a_dtype = a.dtype if a is not None else None
        ctx.z0_dtype = z0.dtype
        ctx.b1_dtype = b1.dtype if b1 is not None else None
        ctx.gain_dtype = gain.dtype if gain is not None else None
        return phi, z, h, c_out

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dphi, dz_saved, dh_saved, dc):
        z, h, a, gain, z0, b1 = ctx.saved_tensors
        da_out, dz0, db1, dgain, dphi0 = hidden_features_bwd(
            z=z,
            dphi=dphi,
            h=h if ctx.save_h else None,
            a=a,
            z0=z0,
            b1=b1,
            gain=gain,
            dz_saved=dz_saved,
            dh_saved=dh_saved,
            dc=dc,
            use_a=ctx.use_a,
            use_gain=ctx.use_gain,
            use_bias=ctx.use_bias,
            centered_diff=ctx.centered_diff,
            sub_phi0=ctx.sub_phi0,
            diff_scale=ctx.diff_scale,
            a_dtype=ctx.a_dtype,
            z0_dtype=ctx.z0_dtype,
            b1_dtype=ctx.b1_dtype,
            gain_dtype=ctx.gain_dtype,
        )
        return da_out, dz0, db1, dgain, dphi0, None, None, None, None, None


@input_guard
def hidden_features_fwd(
    a,
    z0,
    b1,
    save,
    gain=None,
    phi0=None,
    centered_diff=False,
    diff_scale=1.0,
    out_dtype=None,
):
    B, T, H, D = z0.shape
    NT_TOTAL = B * T
    z_dtype = z0.dtype if a is None else a.dtype
    phi_dtype = z_dtype if out_dtype is None else out_dtype
    save_z = save is True or save == 'z_only'
    save_h = save is True
    sub_phi0 = phi0 is not None

    phi = torch.empty(B, T, H, D, device=z0.device, dtype=phi_dtype)
    z = torch.empty(B, T, H, D, device=z0.device, dtype=z_dtype) if save_z else None
    h = torch.empty(B, T, H, D, device=z0.device, dtype=z_dtype) if save_h else None
    c_out = torch.empty(B, T, H, D, device=z0.device, dtype=phi_dtype) if (centered_diff or sub_phi0) else None

    def grid(meta):
        return (triton.cdiv(NT_TOTAL, meta['BT']), H)

    hidden_features_fwd_kernel[grid](
        a=a if a is not None else z0,
        z0=z0,
        b1=b1 if b1 is not None else z0,
        gain=gain if gain is not None else z0,
        phi0_in=phi0 if sub_phi0 else z0,
        phi=phi,
        z=z if save_z else phi,
        h=h if save_h else phi,
        c_out=c_out if (centered_diff or sub_phi0) else phi,
        diff_scale=diff_scale,
        NT_TOTAL=NT_TOTAL,
        H=H,
        D=D,
        BD=triton.next_power_of_2(D),
        IS_FP32=(z_dtype == torch.float32),
        USE_A=a is not None,
        USE_GAIN=(a is not None and gain is not None),
        USE_BIAS=b1 is not None,
        SAVE_Z=save_z,
        SAVE_H=save_h,
        CENTERED_DIFF=centered_diff,
        SUB_PHI0=sub_phi0,
    )
    return phi, z, h, c_out


@torch.compiler.disable
def hidden_features(
    a: torch.Tensor | None,
    z0: torch.Tensor,
    b1: torch.Tensor | None = None,
    save: bool | str = False,
    gain: torch.Tensor | None = None,
    phi0: torch.Tensor | None = None,
    centered_diff: bool = False,
    diff_scale: float = 1.0,
    out_dtype: torch.dtype | None = None,
):
    r"""
    Features of the memory MLP from its hidden pre-activation,

    .. math::
        z = \kappa\, a + z_0 + b_1, \qquad h = \mathrm{silu}(z), \qquad \phi = h / \max(1, \|h\|).
    """
    save_h = save is True
    save_z = save is True or save == 'z_only'
    need_grad = torch.is_grad_enabled() and any(
        x is not None and x.requires_grad for x in (a, z0, b1, gain, phi0)
    )
    if need_grad:
        phi, z, h, c_out = HiddenFeaturesFunction.apply(
            a, z0, b1, gain, phi0, save_z, save_h, centered_diff, float(diff_scale), out_dtype,
        )
    else:
        phi, z, h, c_out = hidden_features_fwd(
            a, z0, b1, save=save, gain=gain, phi0=phi0, centered_diff=centered_diff,
            diff_scale=float(diff_scale), out_dtype=out_dtype,
        )
    if centered_diff or phi0 is not None:
        if save == 'z_only':
            return phi, z, c_out
        if save is True:
            return phi, z, h, c_out
        return phi, c_out
    if save == 'z_only':
        return phi, z
    return (phi, z, h) if save else phi


def hidden_update_fwd(e, z, h, lr_hidden, lr_readout, p_prev, damping):
    B, T, H, D = e.shape
    NT_TOTAL = B * T
    has_h = h is not None
    p = torch.empty_like(e)

    def grid(meta):
        return (triton.cdiv(NT_TOTAL, meta['BT']), H)

    hidden_update_fwd_kernel[grid](
        e=e,
        z=z,
        h=h if has_h else z,
        lr_hidden=lr_hidden,
        lr_readout=lr_readout,
        p_prev=p_prev if p_prev is not None else e,
        p=p,
        damping=damping,
        NT_TOTAL=NT_TOTAL,
        H=H,
        D=D,
        BD=triton.next_power_of_2(D),
        IS_FP32=(e.dtype == torch.float32),
        USE_PREV=p_prev is not None,
        HAS_H=has_h,
    )
    return p


def hidden_update_bwd(e, z, h, lr_hidden, lr_readout, dp, damping, use_prev: bool):
    B, T, H, D = e.shape
    NT_TOTAL = B * T
    has_h = h is not None
    de = torch.empty_like(e)
    dz = torch.empty_like(z)
    dh = torch.empty_like(h) if has_h else None
    dlr_hidden = torch.empty_like(lr_hidden)
    dlr_readout = torch.empty_like(lr_readout)
    dp_prev = torch.empty_like(e) if use_prev else None

    def grid(meta):
        return (triton.cdiv(NT_TOTAL, meta['BT']), H)

    hidden_update_bwd_kernel[grid](
        e=e,
        z=z,
        h=h if has_h else z,
        lr_hidden=lr_hidden,
        lr_readout=lr_readout,
        dp=dp,
        de=de,
        dz=dz,
        dh=dh if has_h else dz,
        dlr_hidden=dlr_hidden,
        dlr_readout=dlr_readout,
        dp_prev=dp_prev if use_prev else e,
        damping=damping,
        NT_TOTAL=NT_TOTAL,
        H=H,
        D=D,
        BD=triton.next_power_of_2(D),
        IS_FP32=(e.dtype == torch.float32),
        USE_PREV=use_prev,
        HAS_H=has_h,
    )
    return de, dz, dh, dlr_hidden, dlr_readout, dp_prev


class HiddenUpdateFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, e, z, h, lr_hidden, lr_readout, p_prev, damping):
        p = hidden_update_fwd(e, z, h, lr_hidden, lr_readout, p_prev, damping)
        ctx.save_for_backward(e, z, h if h is not None else None, lr_hidden, lr_readout)
        ctx.use_prev = p_prev is not None
        ctx.has_h = h is not None
        ctx.damping = damping
        return p

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dp):
        e, z, h, lr_hidden, lr_readout = ctx.saved_tensors
        de, dz, dh, dlr_hidden, dlr_readout, dp_prev = hidden_update_bwd(
            e, z, h if ctx.has_h else None, lr_hidden, lr_readout, dp, ctx.damping, ctx.use_prev,
        )
        return de, dz, dh, dlr_hidden, dlr_readout, dp_prev, None


@torch.compiler.disable
def hidden_update(
    e: torch.Tensor,
    z: torch.Tensor,
    h: torch.Tensor | None,
    lr_hidden: torch.Tensor,
    lr_readout: torch.Tensor,
    p_prev: torch.Tensor | None = None,
    damping: float = 0.8,
) -> torch.Tensor:
    r"""
    Back-propagate the readout's feature gradient through the hidden layer,
    and update the estimate of the hidden layer's writes.
    """
    return HiddenUpdateFunction.apply(e, z, h, lr_hidden, lr_readout, p_prev, float(damping))


@triton.autotune(configs=_TILED_CONFIGS, key=['D', 'IS_FP32'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['N'])
def anchored_target_fwd_kernel(
    p,
    s,
    r,
    y,
    r_scale,
    N,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    IS_FP32: tl.constexpr,
    USE_R: tl.constexpr,
):
    i_b = tl.program_id(0).to(tl.int64)
    o_n = i_b * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_n = o_n < N
    m_d = o_d < D
    m = m_n[:, None] & m_d[None, :]
    off = o_n[:, None] * D + o_d[None, :]

    b_s = tl.load(s + o_n, mask=m_n, other=0.0).to(tl.float32)
    b_y = tl.load(p + off, mask=m, other=0.0).to(tl.float32) * b_s[:, None]
    if USE_R:
        b_y += tl.load(r + off, mask=m, other=0.0).to(tl.float32) * r_scale
    tl.store(y + off, b_y.to(y.dtype.element_ty), mask=m)


@triton.autotune(configs=_TILED_CONFIGS, key=['D', 'IS_FP32'], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=['N'])
def anchored_target_bwd_kernel(
    dy,
    p,
    s,
    dp,
    ds,
    dr,
    r_scale,
    N,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    IS_FP32: tl.constexpr,
    USE_R: tl.constexpr,
):
    i_b = tl.program_id(0).to(tl.int64)
    o_n = i_b * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_n = o_n < N
    m_d = o_d < D
    m = m_n[:, None] & m_d[None, :]
    off = o_n[:, None] * D + o_d[None, :]

    b_dy = tl.load(dy + off, mask=m, other=0.0).to(tl.float32)
    b_p = tl.load(p + off, mask=m, other=0.0).to(tl.float32)
    b_s = tl.load(s + o_n, mask=m_n, other=0.0).to(tl.float32)
    tl.store(dp + off, (b_dy * b_s[:, None]).to(dp.dtype.element_ty), mask=m)
    tl.store(ds + o_n, tl.sum(b_dy * b_p, axis=1), mask=m_n)
    if USE_R:
        tl.store(dr + off, (b_dy * r_scale).to(dr.dtype.element_ty), mask=m)


class AnchoredTargetFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, p, s, r, r_scale, dtype):
        s = s.float()
        D = p.shape[-1]
        N = p.numel() // D
        y = torch.empty(p.shape, device=p.device, dtype=dtype)

        def grid(meta):
            return (triton.cdiv(N, meta['BT']),)

        anchored_target_fwd_kernel[grid](
            p=p,
            s=s,
            r=r if r is not None else p,
            y=y,
            r_scale=r_scale,
            N=N,
            D=D,
            BD=triton.next_power_of_2(D),
            IS_FP32=(p.dtype == torch.float32),
            USE_R=r is not None,
        )
        ctx.save_for_backward(p, s)
        ctx.r_scale = r_scale
        ctx.r_dtype = r.dtype if r is not None else None
        return y

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dy):
        p, s = ctx.saved_tensors
        D = p.shape[-1]
        N = p.numel() // D
        use_r = ctx.r_dtype is not None
        dp = torch.empty_like(p)
        ds = torch.empty(s.shape, device=p.device, dtype=torch.float32)
        dr = torch.empty(p.shape, device=p.device, dtype=ctx.r_dtype) if use_r else None

        def grid(meta):
            return (triton.cdiv(N, meta['BT']),)

        anchored_target_bwd_kernel[grid](
            dy=dy,
            p=p,
            s=s,
            dp=dp,
            ds=ds,
            dr=dr if use_r else dp,
            r_scale=ctx.r_scale,
            N=N,
            D=D,
            BD=triton.next_power_of_2(D),
            IS_FP32=(p.dtype == torch.float32),
            USE_R=use_r,
        )
        return dp, ds, dr, None, None


@torch.compiler.disable
def anchored_target(
    p: torch.Tensor,
    s: torch.Tensor,
    r: torch.Tensor | None = None,
    r_scale: float = 1.0,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    r"""
    Target of the hidden layer's delta rule, :math:`y_t = s_t\, p_t + c\, r_t`, computed in fp32 and stored in `dtype`.
    """
    return AnchoredTargetFunction.apply(p, s, r, float(r_scale), p.dtype if dtype is None else dtype)
