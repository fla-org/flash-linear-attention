# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.parattt.naive import READOUT_MODES, recurrent_step_parattt
from fla.utils import IS_AMD, autotune_cache_kwargs, input_guard


def _prune_fused_recurrent_configs(configs, named_args, **kwargs):
    if IS_AMD:
        return configs
    K = kwargs.get('K', named_args.get('K', 0))
    D = kwargs.get('D', named_args.get('D', 0))
    V = kwargs.get('V', named_args.get('V', 0))
    if K * D + D * V > 8192:
        pruned = [c for c in configs if c.num_warps >= 8]
        return pruned or configs
    return configs


@triton.jit
def _unit_ball_proj(h):
    return h * tl.minimum(1.0 / tl.sqrt(tl.sum(h * h, axis=0) + 1e-24), 1.0)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps)
        for num_warps in [4, 8]
    ],
    key=['K', 'D', 'V', 'READOUT', 'UPDATE_HIDDEN'],
    prune_configs_by={'early_config_prune': _prune_fused_recurrent_configs},
    **autotune_cache_kwargs,
)
@triton.jit
def fused_recurrent_step_parattt_fwd_kernel(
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
    S,
    M_k,
    M_q,
    o,
    S_new,
    M_k_new,
    M_q_new,
    H: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    USE_BIAS: tl.constexpr,
    READOUT: tl.constexpr,
    UPDATE_HIDDEN: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    # one program per (sequence, head) holds the step in registers; M_k is stored before loading M_q to cut VGPR pressure
    i_b, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_bh = i_b * H + i_h
    o_k, o_d, o_v = tl.arange(0, K), tl.arange(0, D), tl.arange(0, V)

    b_decay = tl.exp(tl.load(g + i_bh).to(tl.float32))
    b_lr_r = tl.load(lr_readout + i_bh).to(tl.float32)
    b_lr_h = tl.load(lr_hidden + i_bh).to(tl.float32)
    b_gain = tl.load(gain + i_h).to(tl.float32)

    b_k = tl.load(k + i_bh * K + o_k).to(tl.float32)
    b_q = tl.load(q + i_bh * K + o_k).to(tl.float32)
    b_v = tl.load(v + i_bh * V + o_v).to(tl.float32)
    if NORMALIZE:
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=0) / K + 1e-8)
        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, axis=0) / K + 1e-8)
    b_n = tl.maximum(tl.sqrt(tl.sum(b_k * b_k, axis=0)), 1e-12)
    b_kh = b_k / b_n

    # slow pre-activations (W1 dies before any state matrix is loaded)
    b_W1 = tl.load(W1 + i_h * (D * K) + o_d[:, None] * K + o_k[None, :]).to(tl.float32)
    b_z0k = tl.sum(b_W1 * b_k[None, :], axis=1)
    b_z0q = tl.sum(b_W1 * b_q[None, :], axis=1)
    if USE_BIAS:
        b_b1 = tl.load(b1 + i_h * D + o_d).to(tl.float32)
        b_z0k += b_b1
        b_z0q += b_b1

    # features of the key under the decayed hidden weights
    p_M = i_bh * (K * D) + o_k[:, None] * D + o_d[None, :]
    b_Mk = tl.load(M_k + p_M) * b_decay
    b_rk = tl.sum(b_kh[:, None] * b_Mk, axis=0)
    b_zk = b_z0k + b_gain * b_n * b_rk
    b_sig = 1.0 / (1.0 + tl.exp(-b_zk))
    b_hk = b_zk * b_sig
    b_r = tl.sqrt(tl.sum(b_hk * b_hk, axis=0) + 1e-24)
    b_phik = b_hk * tl.minimum(1.0 / b_r, 1.0)

    # readout write u and feature gradient e = -(S + W2) u
    p_S = i_bh * (D * V) + o_d[:, None] * V + o_v[None, :]
    b_S = tl.load(S + p_S) * b_decay
    if READOUT == 0:
        b_u = b_lr_r * (b_v - tl.sum(b_phik[:, None] * b_S, axis=0))
        b_e = -tl.sum(b_S * b_u[None, :], axis=1)
    else:
        b_W2 = tl.load(W2 + i_h * (D * V) + o_d[:, None] * V + o_v[None, :]).to(tl.float32)
        if READOUT == 1:
            b_ck = b_phik - _unit_ball_proj(b_z0k / (1.0 + tl.exp(-b_z0k)))
        else:
            b_ck = b_phik
        b_vt = b_v - tl.sum(b_ck[:, None] * b_W2, axis=0)
        b_u = b_lr_r * (b_vt - tl.sum(b_phik[:, None] * b_S, axis=0))
        b_e = -tl.sum((b_S + b_W2) * b_u[None, :], axis=1)

    # update and store M_k before loading M_q so M_k and M_q are never live simultaneously
    if UPDATE_HIDDEN:
        b_gphi = b_e / tl.maximum(b_lr_r, 1e-4)
        b_hh = b_hk / b_r
        b_gh = tl.where(b_r >= 1.0, (b_gphi - b_hh * tl.sum(b_gphi * b_hh, axis=0)) / b_r, b_gphi)
        b_p = -b_lr_h * b_gh * b_sig * (1.0 + b_zk * (1.0 - b_sig))
        b_wk = b_n * b_p
        b_Mk += b_kh[:, None] * b_wk[None, :]
    tl.store(M_k_new + p_M, b_Mk)

    # load, update, and store M_q
    b_Mq = tl.load(M_q + p_M) * b_decay
    if UPDATE_HIDDEN:
        b_wq = b_wk + tl.minimum(b_lr_h, 1.0) * (b_rk - tl.sum(b_kh[:, None] * b_Mq, axis=0))
        b_Mq += b_kh[:, None] * b_wq[None, :]
    tl.store(M_q_new + p_M, b_Mq)

    # features of the query under the updated hidden weights
    b_zq = b_z0q + b_gain * tl.sum(b_q[:, None] * b_Mq, axis=0)
    b_phiq = _unit_ball_proj(b_zq / (1.0 + tl.exp(-b_zq)))

    b_S += b_phik[:, None] * b_u[None, :]
    tl.store(S_new + p_S, b_S)
    b_o = tl.sum(b_phiq[:, None] * b_S, axis=0)
    if READOUT == 1:
        b_o += tl.sum((b_phiq - _unit_ball_proj(b_z0q / (1.0 + tl.exp(-b_z0q))))[:, None] * b_W2, axis=0)
    elif READOUT == 2:
        b_o += tl.sum(b_phiq[:, None] * b_W2, axis=0)
    tl.store(o + i_bh * V + o_v, (b_o / tl.sqrt(float(D))).to(o.dtype.element_ty))


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _can_use_fused_kernel(k: torch.Tensor, W1: torch.Tensor, v: torch.Tensor) -> bool:
    K, D, V = k.shape[-1], W1.shape[-2], v.shape[-1]
    return k.is_cuda and _is_pow2(K) and _is_pow2(D) and _is_pow2(V) and max(K, D, V) <= 128


@input_guard
def _launch_fused_recurrent_step(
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
    S: torch.Tensor,
    M_k: torch.Tensor,
    M_q: torch.Tensor,
    readout: str,
    update_hidden: bool,
    normalize: bool,
):
    B, H, K = k.shape
    D, V = W1.shape[-2], v.shape[-1]
    assert S.dtype == M_k.dtype == M_q.dtype == W1.dtype == torch.float32
    if gain is None:
        gain = W1.new_ones(H)
    o = torch.empty(B, H, V, device=v.device, dtype=v.dtype)
    S_new, M_k_new, M_q_new = torch.empty_like(S), torch.empty_like(M_k), torch.empty_like(M_q)
    fused_recurrent_step_parattt_fwd_kernel[(B, H)](
        q=q,
        k=k,
        v=v,
        g=g,
        lr_readout=lr_readout,
        lr_hidden=lr_hidden,
        W1=W1,
        b1=b1 if b1 is not None else W1,
        W2=W2 if W2 is not None else W1,
        gain=gain,
        S=S,
        M_k=M_k,
        M_q=M_q,
        o=o,
        S_new=S_new,
        M_k_new=M_k_new,
        M_q_new=M_q_new,
        H=H,
        K=K,
        D=D,
        V=V,
        USE_BIAS=b1 is not None,
        READOUT={'zero': 0, 'centered': 1, 'uncentered': 2}[readout],
        UPDATE_HIDDEN=update_hidden,
        NORMALIZE=normalize,
    )
    return o, S_new, M_k_new, M_q_new


class FusedRecurrentStepParaTTTFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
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
        S: torch.Tensor,
        M_k: torch.Tensor,
        M_q: torch.Tensor,
        readout: str,
        update_hidden: bool,
        normalize: bool,
    ):
        if not _can_use_fused_kernel(k, W1, v):
            dtype = v.dtype
            # autocast would run the reference recurrence in the autocast dtype; the kernel computes in fp32
            with torch.amp.autocast(device_type=k.device.type, enabled=False):
                q, k = q.float(), k.float()
                if normalize:
                    q, k = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-8) for x in (q, k))
                o, (S_new, M_k_new, M_q_new) = recurrent_step_parattt(
                    q=q,
                    k=k,
                    v=v.float(),
                    g=g.float(),
                    lr_readout=lr_readout.float(),
                    lr_hidden=lr_hidden.float(),
                    W1=W1,
                    b1=b1,
                    W2=W2,
                    gain=gain,
                    state=(S, M_k, M_q),
                    readout=readout,
                    update_hidden=update_hidden,
                )
            return o.to(dtype), S_new, M_k_new, M_q_new

        return _launch_fused_recurrent_step(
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
            S=S,
            M_k=M_k,
            M_q=M_q,
            readout=readout,
            update_hidden=update_hidden,
            normalize=normalize,
        )

    @staticmethod
    def backward(ctx, do, dS, dM_k, dM_q):
        raise NotImplementedError("`fused_recurrent_step_parattt` is inference-only; use `chunk_parattt` for training.")


@torch.compiler.disable
def fused_recurrent_step_parattt(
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
    state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    readout: str = 'centered',
    update_hidden: bool = True,
    normalize: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    One token of the exact ParaTTT recurrence in a single kernel launch;
    arguments and returns are those of `fla.ops.parattt.naive.recurrent_step_parattt`.
    It has no backward pass.

    The states and the slow weights must be fp32; `q`, `k` and `v` may be of any floating dtype and are computed in fp32.
    With `normalize=True`, `q` and `k` are RMS-normalized inside the kernel.
    Head dimensions that are not powers of two or exceed 128 fall back to the PyTorch implementation.
    """
    assert readout in READOUT_MODES, f"readout must be one of {READOUT_MODES}, got {readout!r}"
    if (W2 is None) != (readout == 'zero'):
        raise ValueError("W2 must be given for the 'centered' and 'uncentered' readouts and omitted for 'zero'.")
    for name, x in (('g', g), ('lr_readout', lr_readout), ('lr_hidden', lr_hidden)):
        if x.shape != k.shape[:2]:
            raise ValueError(f"{name} must have shape [B, H]={list(k.shape[:2])}, got {list(x.shape)}.")
    if b1 is not None and b1.shape != W1.shape[:2]:
        raise ValueError(f"b1 must have shape [H, D]={list(W1.shape[:2])}, got {list(b1.shape)}.")
    if gain is not None and gain.shape != W1.shape[:1]:
        raise ValueError(f"gain must have shape [H]={list(W1.shape[:1])}, got {list(gain.shape)}.")
    S, M_k, M_q = state
    if not (len(k) == len(S) == len(M_k) == len(M_q)):
        raise ValueError(
            f"The state holds {len(S)} sequences but the inputs hold {len(k)}; "
            f"a state can only be continued with the batch that produced it.",
        )
    if not torch.is_grad_enabled() and _can_use_fused_kernel(k, W1, v):
        o, S, M_k, M_q = _launch_fused_recurrent_step(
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
            S=S,
            M_k=M_k,
            M_q=M_q,
            readout=readout,
            update_hidden=update_hidden,
            normalize=normalize,
        )
        return o, (S, M_k, M_q)

    o, S, M_k, M_q = FusedRecurrentStepParaTTTFunction.apply(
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
        S,
        M_k,
        M_q,
        readout,
        update_hidden,
        normalize,
    )
    return o, (S, M_k, M_q)
