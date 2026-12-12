# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Chunked decay-max scan: `e_t = max(x_t, g_t * e_{t-1})` with `g_t = exp(-softplus(x_t * v_d + b_d))`.

`e_t` is the decay-weighted running maximum `max_{s<=t} x_s * prod_{r=s+1..t} g_r`, a scan under the associative
semiring `(max, *)` with `combine((m_l, d_l), (m_r, d_r)) = (max(m_r, d_r * m_l), d_r * d_l)`.
A Hillis-Steele doubling scan evaluates each chunk in `log2(CHUNK)` vectorized steps with no division,
so a fully decayed history term underflows harmlessly to zero instead of being amplified by `x / prefix`.

NVIDIA CUDA tensors, dense or packed, run the Triton backend. Everything else runs the vectorized torch scan below.
"""

import torch
import torch.nn.functional as F

from fla.utils import IS_NVIDIA, input_guard

try:
    from fla.ops.decay_max_scan.triton_backend import triton_decay_max_scan
    # ImportError or triton compile issues on unsupported stacks
    TRITON_BACKEND = True
except ImportError:
    TRITON_BACKEND = False

CHUNK = 128


def validate_decay_max_scan_inputs(
    x: torch.Tensor,
    decay_v: torch.Tensor | None,
    decay_b: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None,
):
    """Validate the arguments shared by every entry point of the decay-max scan and return the number of input sequences."""
    B, T, D, H = x.shape
    if (decay_v is None) != (decay_b is None):
        raise ValueError("`decay_v` and `decay_b` must be either both provided or both `None`.")
    if decay_v is not None and (decay_v.shape != (D,) or decay_b.shape != (D,)):
        raise ValueError(
            f"`decay_v` and `decay_b` are expected to be of shape ({D},) rather than {tuple(decay_v.shape)} "
            f"and {tuple(decay_b.shape)}."
        )
    N = B
    if cu_seqlens is not None:
        if cu_seqlens.dim() != 1 or cu_seqlens.numel() < 2:
            raise ValueError("`cu_seqlens` is expected to be a 1D tensor with at least two elements.")
        if B != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {B} when using `cu_seqlens`. "
                f"Please flatten variable-length inputs before processing.",
            )
        # one host synchronization for all three offset checks
        valid = (cu_seqlens[0] == 0) & (cu_seqlens[-1] == T) & torch.all(cu_seqlens[1:] > cu_seqlens[:-1])
        if not bool(valid):
            raise ValueError(f"`cu_seqlens` is expected to start at zero, to be strictly increasing and to end at {T}.")
        N = cu_seqlens.numel() - 1
    if initial_state is not None and initial_state.shape != (N, D, H):
        raise ValueError(
            f"`initial_state` is expected to be of shape ({N}, {D}, {H}), i.e. one state per input sequence, "
            f"rather than {tuple(initial_state.shape)}.",
        )
    return N


def _scan_chunk(xc: torch.Tensor, gc: torch.Tensor):
    """Hillis-Steele doubling scan along the second-to-last axis, giving the chunk-local maxima `m` and decay products `d`."""
    m = xc
    d = gc
    off = 1
    while off < xc.shape[-2]:
        # the right-hand (more recent) element wins ties
        left = d[..., off:, :] * m[..., :-off, :]
        m = torch.cat([m[..., :off, :], torch.where(m[..., off:, :] >= left, m[..., off:, :], left)], dim=-2)
        d = torch.cat([d[..., :off, :], d[..., off:, :] * d[..., :-off, :]], dim=-2)
        off *= 2
    return m, d


def _merge_state(m: torch.Tensor, d: torch.Tensor, s: torch.Tensor | None):
    """Combine the chunk-local maxima `m` and decay products `d` with the state `s` entering the chunk."""
    # a cold start carries no state term, and the chunk-local maximum (more recent) wins ties
    return m if s is None else torch.where(m >= d * s, m, d * s)


def torch_decay_max_scan(
    x: torch.Tensor,
    decay_v: torch.Tensor | None = None,
    decay_b: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized torch evaluation of the decay-max scan, the fallback of `chunk_decay_max_scan`.

    Args:
        x (torch.Tensor):
            Scan inputs `[B, T, D, H]`.
        decay_v (torch.Tensor, Optional):
            Per-channel decay slope `[D]`, provided together with `decay_b`. Default: `None`.
        decay_b (torch.Tensor, Optional):
            Per-channel decay bias `[D]`. Default: `None`.
        initial_state (torch.Tensor, Optional):
            Running states, one `[D, H]` state per input sequence. Default: `None`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence offsets of a packed batch. Default: `None`.

    Returns:
        e (torch.Tensor):
            Scan outputs `[B, T, D, H]` in `x.dtype`.
        final_state (torch.Tensor):
            Final running states, one `[D, H]` state per input sequence, in float32.
    """
    B, T, D, H = x.shape
    N = validate_decay_max_scan_inputs(x, decay_v, decay_b, initial_state, cu_seqlens)
    xf = x.float().reshape(B * T, D * H)
    if decay_v is not None:
        pre = xf * decay_v.float().repeat_interleave(H) + decay_b.float().repeat_interleave(H)
        g = torch.exp(-F.softplus(pre))
    else:
        g = torch.ones_like(xf)
    outs = []
    if cu_seqlens is None:
        # every sequence has the same chunks, so they are all scanned at once and chained per chunk index
        xc, gc = xf.view(B, T, D * H), g.view(B, T, D * H)
        s = initial_state.float().reshape(B, D * H) if initial_state is not None else None
        for ck in range(0, T, CHUNK):
            m, d = _scan_chunk(xc[:, ck:ck + CHUNK], gc[:, ck:ck + CHUNK])
            out = _merge_state(m, d, None if s is None else s[:, None])
            outs.append(out)
            s = out[:, -1]
        e, states = torch.cat(outs, dim=1), s
    else:
        bounds = cu_seqlens.tolist()
        states = []
        for i in range(N):
            s = initial_state[i].float().reshape(-1) if initial_state is not None else None
            for ck in range(bounds[i], bounds[i + 1], CHUNK):
                # the last chunk of a sequence stops at its end instead of running into the next one
                end = min(ck + CHUNK, bounds[i + 1])
                m, d = _scan_chunk(xf[ck:end], g[ck:end])
                out = _merge_state(m, d, s)
                outs.append(out)
                s = out[-1]
            states.append(s)
        e, states = torch.cat(outs), torch.stack(states)
    return e.view(B, T, D, H).to(x.dtype), states.view(N, D, H)


@input_guard
def chunk_decay_max_scan(
    x: torch.Tensor,
    decay_v: torch.Tensor | None = None,
    decay_b: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked decay-max scan: `e_t = max(x_t, g_t * e_{t-1})` with `g_t = exp(-softplus(x_t * v_d + b_d))`.

    Args:
        x (torch.Tensor):
            Scan inputs `[B, T, D, H]`. A packed batch is expected to have a batch size of 1 together with `cu_seqlens`.
        decay_v (torch.Tensor, Optional):
            Per-channel decay slope `[D]`, provided together with `decay_b`. `None` disables the decay (pure running max).
            Default: `None`.
        decay_b (torch.Tensor, Optional):
            Per-channel decay bias `[D]`, provided together with `decay_v`. Default: `None`.
        initial_state (torch.Tensor, Optional):
            Running states, one `[D, H]` state per input sequence. Default: `None`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence offsets of a packed batch, e.g. `[0, 2048, 4096, 6144, 8192]` for four sequences.
            The state resets at each boundary. Default: `None`.

    Returns:
        e (torch.Tensor):
            Scan outputs `[B, T, D, H]` in `x.dtype`.
        final_state (torch.Tensor):
            Final running states, one `[D, H]` state per input sequence, in float32.
    """
    validate_decay_max_scan_inputs(x, decay_v, decay_b, initial_state, cu_seqlens)
    if TRITON_BACKEND and IS_NVIDIA and x.is_cuda:
        return triton_decay_max_scan(x, decay_v, decay_b, initial_state, cu_seqlens, CHUNK)
    return torch_decay_max_scan(x, decay_v, decay_b, initial_state, cu_seqlens)
