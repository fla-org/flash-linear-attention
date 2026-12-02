# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.cp.chunk_merge import CP_DOT_PRECISION, _prune_cp_configs
from fla.ops.cp.context import _check_cp_device
from fla.ops.utils.op import exp2
from fla.utils import IS_NVIDIA_BLACKWELL, autotune_cache_kwargs, check_shared_mem

# TODO: re-validate num_warps=4 on Blackwell with Triton >= 3.8 (#945).
NUM_WARPS = [2] if IS_NVIDIA_BLACKWELL else [2, 4]


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in NUM_WARPS
        for num_stages in ([4, 3, 2, 1] if check_shared_mem('ampere') else [1])
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'USE_BG', 'IS_VARLEN', 'MULTI_SEQS', 'COMPUTE_M'],
    prune_configs_by={'early_config_prune': _prune_cp_configs},
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_cp_bwd_kernel_dh(
    q,
    k,
    w,
    g,
    gk,
    do,
    dhm,
    dv,
    cu_seqlens,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_BG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    MULTI_SEQS: tl.constexpr = False,
    CU_SEQLENS_STRIDE: tl.constexpr = 1,
    COMPUTE_M: tl.constexpr = True,
    DHM_ROW_STRIDE: tl.constexpr = 0,
):
    """Summarize local backward propagation as dh_in = dM @ dh_out + dh_local.

    Each value head writes [dh_local | dM] with shape [K, V+K], or only dh_local when COMPUTE_M is false.
    Both the zero-terminal-gradient response and its boundary-gradient transform scan chunks in reverse order.
    """
    i_c, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    row_stride: tl.constexpr = V + K if DHM_ROW_STRIDE == 0 else DHM_ROW_STRIDE
    i_n = tl.program_id(2).to(tl.int64) if MULTI_SEQS else 0
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n * CU_SEQLENS_STRIDE).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n * CU_SEQLENS_STRIDE + 1).to(tl.int64)
        T = eos - bos
    else:
        T = T.to(tl.int64)
        bos, eos = i_n * T, i_n * T + T
    NT = tl.cdiv(T, BT)

    is_dh_part = i_c * BV < V

    # for DPLR, w uses H heads; GDN/KDA w uses HV heads
    q += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    k += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    if USE_BG:
        w += ((bos * H + i_h // (HV // H)) * K).to(tl.int64)
    else:
        w += ((bos * HV + i_h) * K).to(tl.int64)
    if USE_G:
        g += (bos * HV + i_h).to(tl.int64)
    if USE_GK:
        gk += ((bos * HV + i_h) * K).to(tl.int64)
    dhm += (i_n * HV + i_h) * K * row_stride
    stride_qk = H * K
    stride_w = H * K if USE_BG else HV * K

    if is_dh_part:
        do += ((bos * HV + i_h) * V).to(tl.int64)
        dv += ((bos * HV + i_h) * V).to(tl.int64)
        stride_v = HV * V
        i_v = i_c

        # zero terminal gradient isolates contributions from this rank's do and dv
        b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 128:
            b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 192:
            b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        o_k3 = 128 + o_k1
        m_k3 = o_k3 < K
        o_k4 = 192 + o_k1
        m_k4 = o_k4 < K

        for i_t in range(NT - 1, -1, -1):
            last_idx = min((i_t.to(tl.int64) + 1) * BT, T) - 1
            o_t = i_t.to(tl.int64) * BT + tl.arange(0, BT)
            m_t = o_t < T

            if USE_G:
                b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
                p_g = g + o_t * HV
                b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
                b_g_last_exp = exp2(b_g_last)
                b_g_exp = exp2(b_g)

            p_dv = dv + o_t[:, None] * stride_v + o_v[None, :]
            p_do = do + o_t[:, None] * stride_v + o_v[None, :]
            b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0)

            # the boundary-state gradient contributes k @ dh to this chunk's value gradient
            p_k = k + o_t[:, None] * stride_qk + o_k1[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            if USE_GK:
                p_gk_last = gk + last_idx * HV * K
                b_gk_last1 = tl.load(p_gk_last + o_k1, mask=(o_k1 < K), other=0.).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

            if K > 64:
                p_k = k + o_t[:, None] * stride_qk + o_k2[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k2[None, :], other=0.0)
                if USE_GK:
                    b_gk_last2 = tl.load(p_gk_last + o_k2, mask=(o_k2 < K), other=0.).to(tl.float32)
                b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)

            if K > 128:
                p_k = k + o_t[:, None] * stride_qk + o_k3[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k3[None, :], other=0.0)
                if USE_GK:
                    b_gk_last3 = tl.load(p_gk_last + o_k3, mask=(o_k3 < K), other=0.).to(tl.float32)
                b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)

            if K > 192:
                p_k = k + o_t[:, None] * stride_qk + o_k4[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k4[None, :], other=0.0)
                if USE_GK:
                    b_gk_last4 = tl.load(p_gk_last + o_k4, mask=(o_k4 < K), other=0.).to(tl.float32)
                b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

            if USE_G:
                b_dv *= tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
            b_dv += tl.load(p_dv, mask=m_t[:, None] & m_v[None, :], other=0.0)

            p_w = w + o_k1[:, None] + o_t[None, :] * stride_w
            p_q = q + o_k1[:, None] + o_t[None, :] * stride_qk
            b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            b_q = tl.load(p_q, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            if USE_G:
                b_dh1 *= b_g_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                b_dh1 *= exp2(b_gk_last1[:, None])
            if USE_BG:
                # the DPLR recurrence adds w.T @ dv; the delta-rule recurrence below subtracts it
                b_dh1 += tl.dot(b_q, b_do.to(b_q.dtype)) + tl.dot(b_w, b_dv.to(b_w.dtype))
            else:
                b_dh1 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

            if K > 64:
                p_q = q + o_k2[:, None] + o_t[None, :] * stride_qk
                p_w = w + o_k2[:, None] + o_t[None, :] * stride_w
                b_q = tl.load(p_q, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_w = tl.load(p_w, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                if USE_G:
                    b_dh2 *= b_g_last_exp
                    b_q = b_q * b_g_exp[None, :]
                if USE_GK:
                    b_dh2 *= exp2(b_gk_last2[:, None])
                if USE_BG:
                    b_dh2 += tl.dot(b_q, b_do.to(b_q.dtype)) + tl.dot(b_w, b_dv.to(b_w.dtype))
                else:
                    b_dh2 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

            if K > 128:
                p_q = q + o_k3[:, None] + o_t[None, :] * stride_qk
                p_w = w + o_k3[:, None] + o_t[None, :] * stride_w
                b_q = tl.load(p_q, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                b_w = tl.load(p_w, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                if USE_G:
                    b_dh3 *= b_g_last_exp
                    b_q = b_q * b_g_exp[None, :]
                if USE_GK:
                    b_dh3 *= exp2(b_gk_last3[:, None])
                if USE_BG:
                    b_dh3 += tl.dot(b_q, b_do.to(b_q.dtype)) + tl.dot(b_w, b_dv.to(b_w.dtype))
                else:
                    b_dh3 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

            if K > 192:
                p_q = q + o_k4[:, None] + o_t[None, :] * stride_qk
                p_w = w + o_k4[:, None] + o_t[None, :] * stride_w
                b_q = tl.load(p_q, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                b_w = tl.load(p_w, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                if USE_G:
                    b_dh4 *= b_g_last_exp
                    b_q = b_q * b_g_exp[None, :]
                if USE_GK:
                    b_dh4 *= exp2(b_gk_last4[:, None])
                if USE_BG:
                    b_dh4 += tl.dot(b_q, b_do.to(b_q.dtype)) + tl.dot(b_w, b_dv.to(b_w.dtype))
                else:
                    b_dh4 += tl.dot(b_q, b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

        p_dh1 = dhm + o_k1[:, None] * row_stride + o_v[None, :]
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            p_dh2 = dhm + o_k2[:, None] * row_stride + o_v[None, :]
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
        if K > 128:
            p_dh3 = dhm + o_k3[:, None] * row_stride + o_v[None, :]
            tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
        if K > 192:
            p_dh4 = dhm + o_k4[:, None] * row_stride + o_v[None, :]
            tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])
    elif COMPUTE_M and K <= 64:
        # a narrow chunk transform fits in registers, and forming it keeps w.T @ k off the dM dependency chain
        i_k = i_c - tl.cdiv(V, BV)

        o_k = tl.arange(0, BK)
        o_kc = tl.arange(0, BV) + i_k * BV

        b_m = tl.where(o_k[:, None] == o_kc[None, :], 1.0, 0.0)

        for _i_t in range(NT):
            i_t = (NT - 1 - _i_t).to(tl.int64)
            o_t = i_t * BT + tl.arange(0, BT)
            m_t = o_t < T

            p_k = k + o_t[:, None] * stride_qk + o_k[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & (o_k < K)[None, :], other=0.0)
            p_w = w + o_t[:, None] * stride_w + o_k[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & (o_k < K)[None, :], other=0.0)

            last_idx = min((i_t + 1) * BT, T) - 1

            if USE_G:
                b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
                p_g = g + o_t * HV
                b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
                b_k = b_k * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
                b_diag = tl.where(o_k[:, None] == o_k[None, :], b_g_last, 0.0)
            elif USE_GK:
                b_gk_last = tl.load(gk + last_idx * HV * K + o_k, mask=(o_k < K), other=0.).to(tl.float32)
                b_gk_last = exp2(b_gk_last)
                b_diag = tl.where(o_k[:, None] == o_k[None, :], b_gk_last[:, None], 0.0)
            else:
                b_diag = tl.where(o_k[:, None] == o_k[None, :], 1.0, 0.0)

            # backward transposes each chunk's state transform; DPLR passes its gated bg through k
            b_kw = tl.dot(tl.trans(b_w), b_k.to(b_w.dtype))
            if USE_BG:
                b_m_chunk = b_diag + b_kw
            else:
                b_m_chunk = b_diag - b_kw
            # keep the affine chain in fp32 to avoid repeated bf16 rounding
            b_m = tl.dot(b_m_chunk.to(tl.float32), b_m.to(tl.float32), input_precision=CP_DOT_PRECISION)

        p_m = dhm + V + o_k[:, None] * (V + K) + o_kc[None, :]
        tl.store(p_m, b_m.to(p_m.dtype.element_ty), mask=(o_k < K)[:, None] & (o_kc < K)[None, :])
    elif COMPUTE_M:
        i_k = i_c - tl.cdiv(V, BV)
        o_kc = tl.arange(0, BV) + i_k * BV
        m_kc = o_kc < K
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        o_k3 = 128 + o_k1
        m_k3 = o_k3 < K
        o_k4 = 192 + o_k1
        m_k4 = o_k4 < K

        # wide states keep dM in [64, BV] row strips like dh_local; a [K, K] chunk transform would spill registers
        b_m1 = tl.where(o_k1[:, None] == o_kc[None, :], 1.0, 0.0)
        if K > 64:
            b_m2 = tl.where(o_k2[:, None] == o_kc[None, :], 1.0, 0.0)
        if K > 128:
            b_m3 = tl.where(o_k3[:, None] == o_kc[None, :], 1.0, 0.0)
        if K > 192:
            b_m4 = tl.where(o_k4[:, None] == o_kc[None, :], 1.0, 0.0)

        for _i_t in range(NT):
            i_t = (NT - 1 - _i_t).to(tl.int64)
            o_t = i_t * BT + tl.arange(0, BT)
            m_t = o_t < T
            # (diag - w.T @ k) @ dM = diag * dM - w.T @ (k @ dM); both products keep dM in fp32 at CP_DOT_PRECISION
            p_k = k + o_t[:, None] * stride_qk + o_k1[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0).to(tl.float32)
            b_km = tl.dot(b_k, b_m1, input_precision=CP_DOT_PRECISION)
            if K > 64:
                p_k = k + o_t[:, None] * stride_qk + o_k2[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k2[None, :], other=0.0).to(tl.float32)
                b_km = tl.dot(b_k, b_m2, b_km, input_precision=CP_DOT_PRECISION)
            if K > 128:
                p_k = k + o_t[:, None] * stride_qk + o_k3[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k3[None, :], other=0.0).to(tl.float32)
                b_km = tl.dot(b_k, b_m3, b_km, input_precision=CP_DOT_PRECISION)
            if K > 192:
                p_k = k + o_t[:, None] * stride_qk + o_k4[None, :]
                b_k = tl.load(p_k, mask=m_t[:, None] & m_k4[None, :], other=0.0).to(tl.float32)
                b_km = tl.dot(b_k, b_m4, b_km, input_precision=CP_DOT_PRECISION)

            last_idx = min((i_t + 1) * BT, T) - 1

            if USE_G:
                b_g_last = tl.load(g + last_idx * HV).to(tl.float32)
                p_g = g + o_t * HV
                b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
                # the scalar gate scales token rows, so it applies to k @ dM as it would to k
                b_km *= tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
                b_m1 *= b_g_last
                if K > 64:
                    b_m2 *= b_g_last
                if K > 128:
                    b_m3 *= b_g_last
                if K > 192:
                    b_m4 *= b_g_last
            elif USE_GK:
                p_gk_last = gk + last_idx * HV * K
                b_m1 *= exp2(tl.load(p_gk_last + o_k1, mask=m_k1, other=0.).to(tl.float32))[:, None]
                if K > 64:
                    b_m2 *= exp2(tl.load(p_gk_last + o_k2, mask=m_k2, other=0.).to(tl.float32))[:, None]
                if K > 128:
                    b_m3 *= exp2(tl.load(p_gk_last + o_k3, mask=m_k3, other=0.).to(tl.float32))[:, None]
                if K > 192:
                    b_m4 *= exp2(tl.load(p_gk_last + o_k4, mask=m_k4, other=0.).to(tl.float32))[:, None]

            # DPLR passes its gated bg through k and adds w.T @ bg @ dM; GDN/KDA subtract w.T @ k @ dM
            if not USE_BG:
                b_km = -b_km
            p_w = w + o_k1[:, None] + o_t[None, :] * stride_w
            b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0).to(tl.float32)
            b_m1 = tl.dot(b_w, b_km, b_m1, input_precision=CP_DOT_PRECISION)
            if K > 64:
                p_w = w + o_k2[:, None] + o_t[None, :] * stride_w
                b_w = tl.load(p_w, mask=m_k2[:, None] & m_t[None, :], other=0.0).to(tl.float32)
                b_m2 = tl.dot(b_w, b_km, b_m2, input_precision=CP_DOT_PRECISION)
            if K > 128:
                p_w = w + o_k3[:, None] + o_t[None, :] * stride_w
                b_w = tl.load(p_w, mask=m_k3[:, None] & m_t[None, :], other=0.0).to(tl.float32)
                b_m3 = tl.dot(b_w, b_km, b_m3, input_precision=CP_DOT_PRECISION)
            if K > 192:
                p_w = w + o_k4[:, None] + o_t[None, :] * stride_w
                b_w = tl.load(p_w, mask=m_k4[:, None] & m_t[None, :], other=0.0).to(tl.float32)
                b_m4 = tl.dot(b_w, b_km, b_m4, input_precision=CP_DOT_PRECISION)

        p_m1 = dhm + V + o_k1[:, None] * (V + K) + o_kc[None, :]
        tl.store(p_m1, b_m1.to(p_m1.dtype.element_ty), mask=m_k1[:, None] & m_kc[None, :])
        if K > 64:
            p_m2 = dhm + V + o_k2[:, None] * (V + K) + o_kc[None, :]
            tl.store(p_m2, b_m2.to(p_m2.dtype.element_ty), mask=m_k2[:, None] & m_kc[None, :])
        if K > 128:
            p_m3 = dhm + V + o_k3[:, None] * (V + K) + o_kc[None, :]
            tl.store(p_m3, b_m3.to(p_m3.dtype.element_ty), mask=m_k3[:, None] & m_kc[None, :])
        if K > 192:
            p_m4 = dhm + V + o_k4[:, None] * (V + K) + o_kc[None, :]
            tl.store(p_m4, b_m4.to(p_m4.dtype.element_ty), mask=m_k4[:, None] & m_kc[None, :])


def chunk_cp_bwd_dh(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    dhm: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    bg: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 64,
    multi_seqs: bool = False,
    compute_m: bool = True,
) -> None:
    """Write backward affine summaries, optionally for independent sequence windows.

    By default, summarize the first dense sample or cu_seqlens window into
    [HV, K, V+K]. With multi_seqs=True, dense samples are independent; packed
    inputs have B=1 and use cumulative offsets [N+1] or independent [N, 2]
    start/end pairs. Output is contiguous [N, HV, K, V+K], with N=B for dense.
    Offsets must satisfy 0 <= start <= end <= T in absolute token positions;
    callers must align prepared chunk boundaries with each window. Empty
    windows produce zero state and identity dM.

    Set compute_m=False to write only dh_local. The output may keep the full
    shape or use V columns instead of V+K. Unwritten dM columns remain unchanged
    and must not be consumed. Both options can be combined.
    """
    _check_cp_device(k.device)
    B, T, H, K = q.shape
    HV, V = do.shape[2:]
    cu_seqlens_stride = 1
    if multi_seqs:
        if cu_seqlens is None:
            N = B
        else:
            if B != 1:
                raise ValueError("Packed multi-sequence summaries require a batch dimension of one.")
            if cu_seqlens.ndim == 1 and cu_seqlens.is_contiguous():
                N = len(cu_seqlens) - 1
            elif cu_seqlens.ndim == 2 and cu_seqlens.shape[1] == 2 and cu_seqlens.stride(1) == 1:
                N = len(cu_seqlens)
                cu_seqlens_stride = cu_seqlens.stride(0)
            else:
                raise ValueError("Expected contiguous cumulative offsets or [N, 2] start/end pairs.")
        if N < 1:
            raise ValueError("Multi-sequence summaries require at least one window.")
    if multi_seqs or not compute_m:
        prefix = (N, HV, K) if multi_seqs else (HV, K)
        output_shapes = (prefix + (V + K,),) if compute_m else (prefix + (V,), prefix + (V + K,))
        if dhm.shape not in output_shapes:
            raise ValueError(f"Summary output must have one of these shapes: {output_shapes}.")
        if not dhm.is_contiguous():
            raise ValueError("Summaries require a contiguous output buffer.")
    BK = triton.next_power_of_2(K)
    # each column block scans the sequence serially; 32-column blocks shorten the M chains and keep fp32 strips in registers
    BV = 32
    grid = (triton.cdiv(V, BV) + (triton.cdiv(K, BV) if compute_m else 0), HV)
    if multi_seqs:
        grid += (N,)
    chunk_cp_bwd_kernel_dh[grid](
        q=q,
        k=k if bg is None else bg,
        w=w,
        g=g,
        gk=gk,
        do=do,
        dhm=dhm,
        dv=dv,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=chunk_size,
        BV=BV,
        BK=BK,
        USE_BG=bg is not None,
        MULTI_SEQS=multi_seqs,
        CU_SEQLENS_STRIDE=cu_seqlens_stride,
        COMPUTE_M=compute_m,
        DHM_ROW_STRIDE=0 if compute_m else dhm.shape[-1],
    )
