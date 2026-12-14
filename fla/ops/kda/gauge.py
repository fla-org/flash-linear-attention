# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Sign gauge for Complex KDA with decay `alpha` in `[-1, 1]`.
#
# The recurrence kernels only ever see `|alpha|`. The sign is carried as a running parity
# `P_t = prod_{u<=t} s_u` pushed onto `q` and `k`, which is exact: every use of `q`/`k`
# in the recurrence is bilinear against the state, so a pair `(t, s)` picks up
# `P_t P_s = prod_{u=s+1..t} s_u`, the sign the pair should carry. The state is left in
# the gauged frame and un-gauged once at the boundary.
#
# `P` is applied in an L2-norm epilogue rather than in a pass of its own -- the norm
# already materializes the `q`/`k` the chunk kernels read -- and it commutes with the
# norm exactly (`l2norm(P q) = P l2norm(q)`, since the norm depends only on squares).
# The norm used for that is KDA-local so `fla/modules/norm/l2norm.py` stays untouched for
# all other callers.

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.utils.cache import fla_cache_autotune
from fla.utils import autotune_cache_kwargs, input_guard


@fla_cache_autotune(
    configs=[
        triton.Config({'BD': BD, 'BT': BT}, num_warps=num_warps)
        for BD in [32, 64, 128, 256]
        for BT in [16, 32, 64, 128]
        for num_warps in [1, 2, 4]
    ],
    key=['D'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def kda_sign_cumprod_kernel(
    s,
    p,
    cu_seqlens,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_d, i_n = tl.program_id(0), tl.program_id(1).to(tl.int64)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T

    o_d = i_d * BD + tl.arange(0, BD)
    m_d = o_d < D
    # Parity carried across tiles as a count; only its low bit matters.
    b_carry = tl.zeros([BD], dtype=tl.int32)
    for i_t in range(bos, eos, BT):
        o_t = i_t + tl.arange(0, BT)
        m_s = (o_t < eos)[:, None] & m_d[None, :]
        p_s = s + o_t[:, None] * D + o_d[None, :]
        b_neg = (tl.load(p_s, mask=m_s, other=1) < 0).to(tl.int32)
        b_cnt = b_carry[None, :] + tl.cumsum(b_neg, 0)
        b_carry += tl.sum(b_neg, 0)
        p_p = p + o_t[:, None] * D + o_d[None, :]
        tl.store(p_p, tl.where(b_cnt & 1 == 1, -1, 1).to(p.dtype.element_ty), mask=m_s)


@dispatch
@input_guard
def kda_sign_cumprod(
    sign: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
) -> torch.Tensor:
    r"""
    Running product of the gate signs along the time axis, `P_t = prod_{u<=t} s_u`.

    Integer parity prefix sum: exact at any length, and reset at sequence starts,
    so a call both begins and ends in the true frame.

    Args:
        sign (torch.Tensor):
            Gate signs in `{-1, +1}` of shape `[B, T, HV, K]`. Only the sign bit is read.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N+1]` for variable-length inputs.

    Returns:
        `int8` tensor in `{-1, +1}` of shape `[B, T, HV, K]`.
    """
    B, T, HV, K = sign.shape
    D = HV * K
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    p = torch.empty(B, T, HV, K, device=sign.device, dtype=torch.int8)

    def grid(meta):
        return (triton.cdiv(D, meta['BD']), N)

    kda_sign_cumprod_kernel[grid](
        s=sign,
        p=p,
        cu_seqlens=cu_seqlens,
        T=T,
        D=D,
        IS_VARLEN=cu_seqlens is not None,
    )
    return p


def gauge_last(
    p: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
) -> torch.Tensor:
    """Return `P_T` per sequence, of shape `[N, HV, K]`."""
    if cu_seqlens is None:
        return p[:, -1]
    empty = cu_seqlens[1:] == cu_seqlens[:-1]
    idx = (cu_seqlens[1:] - 1).clamp(min=0)
    return torch.where(empty[:, None, None], 1, p[0, idx])


def gauge_state(
    state: torch.Tensor,
    p_last: torch.Tensor,
    state_v_first: bool,
) -> torch.Tensor:
    """Apply `Diag(P_T) S` on whichever axis holds `K`.

    This transform is its own inverse, so it both un-gauges the final state in the
    forward pass and re-gauges the incoming `dht` in the backward pass.
    """
    p_last = p_last.to(state.dtype)
    return state * (p_last.unsqueeze(-2) if state_v_first else p_last.unsqueeze(-1))


# -- L2-norm with the sign gauge folded into its epilogue -------------------
#
# A KDA-local copy of `fla/modules/norm/l2norm.py`'s BT-tiled kernels, differing only
# in the `* P` on the store. Only the `D <= 512` path is mirrored (`chunk_kda` asserts
# `K <= 256`).

@fla_cache_autotune(
    configs=[
        triton.Config({'BT': BT}, num_warps=num_warps)
        for num_warps in [1, 2, 4, 8, 16]
        for BT in [8, 16, 32, 64, 128]
    ],
    key=['D'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def l2norm_gauge_fwd_kernel(
    x,
    y,
    rstd,
    p,
    eps,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T
    m_x = m_t[:, None] & (o_d[None, :] < D)
    o_x = o_t[:, None] * D + o_d[None, :]

    b_x = tl.load(x + o_x, mask=m_x, other=0.0).to(tl.float32)
    b_rstd = 1 / tl.sqrt(tl.sum(b_x * b_x, 1) + eps)
    # L2-norm is sign-blind, so the gauge commutes: l2norm(P x) == P l2norm(x).
    b_y = b_x * b_rstd[:, None] * tl.load(p + o_x, mask=m_x, other=1).to(tl.float32)

    tl.store(y + o_x, b_y.to(y.dtype.element_ty), mask=m_x)
    tl.store(rstd + o_t, b_rstd.to(rstd.dtype.element_ty), mask=m_t)


@fla_cache_autotune(
    configs=[
        triton.Config({'BT': BT}, num_warps=num_warps)
        for num_warps in [1, 2, 4, 8, 16]
        for BT in [8, 16, 32, 64, 128]
    ],
    key=['D'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def l2norm_gauge_bwd_kernel(
    y,
    rstd,
    dy,
    dx,
    p,
    eps,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T
    m_x = m_t[:, None] & (o_d[None, :] < D)
    o_x = o_t[:, None] * D + o_d[None, :]

    b_y = tl.load(y + o_x, mask=m_x, other=0.0).to(tl.float32)
    b_rstd = tl.load(rstd + o_t, mask=m_t, other=0.0).to(tl.float32)
    b_dy = tl.load(dy + o_x, mask=m_x, other=0.0).to(tl.float32)
    b_dx = b_dy * b_rstd[:, None] - tl.sum(b_dy * b_y, 1)[:, None] * b_y * b_rstd[:, None]
    # `y` is stored gauged, so `sum(dy * y)` is gauge-invariant and only the outer sign remains.
    b_dx *= tl.load(p + o_x, mask=m_x, other=1).to(tl.float32)
    tl.store(dx + o_x, b_dx.to(dx.dtype.element_ty), mask=m_x)


def _grid(T: int):
    def grid(meta):
        return (triton.cdiv(T, meta['BT']),)

    return grid


@input_guard
def l2norm_gauge_fwd(x: torch.Tensor, p: torch.Tensor, eps: float = 1e-6):
    """Compute `P * l2norm(x)` in one pass, matching `l2norm_fwd`'s return contract."""
    shape = x.shape
    x, p = x.reshape(-1, shape[-1]), p.reshape(-1, shape[-1])
    T, D = x.shape
    if D > 512:
        raise NotImplementedError(f"Gauged l2norm only supports feature dim <= 512, got {D}.")
    y = torch.empty_like(x)
    rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    l2norm_gauge_fwd_kernel[_grid(T)](
        x=x,
        y=y,
        rstd=rstd,
        p=p,
        eps=eps,
        T=T,
        D=D,
        BD=triton.next_power_of_2(D),
    )
    return y.view(shape), rstd.view(shape[:-1])


@input_guard
def l2norm_gauge_bwd(
    y: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    p: torch.Tensor,
    eps: float = 1e-6,
):
    """Backward for `l2norm_gauge_fwd`; `y` must be the gauged output and `p` the same gauge."""
    shape = y.shape
    y, dy, p = (t.reshape(-1, shape[-1]) for t in (y, dy, p))
    T, D = y.shape
    if D > 512:
        raise NotImplementedError(f"Gauged l2norm only supports feature dim <= 512, got {D}.")
    dx = torch.empty_like(y)
    l2norm_gauge_bwd_kernel[_grid(T)](
        y=y,
        rstd=rstd,
        dy=dy,
        dx=dx,
        p=p,
        eps=eps,
        T=T,
        D=D,
        BD=triton.next_power_of_2(D),
    )
    return dx.view(shape)
