# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch
import torch.nn.functional as F


def _discretize_dt(
    dt: torch.Tensor,
    dt_bias: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
) -> torch.Tensor:
    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = F.softplus(dt)
    return dt.clamp(*dt_limit)


def naive_mamba_chunk_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float('inf')),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-by-token recurrence computing what `mamba_chunk_scan_combined` computes chunk by chunk.

    Args:
        x (torch.Tensor):
            Inputs of shape `[B, T, H, P]`.
        dt (torch.Tensor):
            Time steps of shape `[B, T, H]`, before `dt_bias`, softplus and `dt_limit` are applied.
        A (torch.Tensor):
            Per-head decay rates of shape `[H]`.
        B (torch.Tensor):
            Input projections of shape `[B, T, G, N]`; head `h` reads group `h // (H // G)`.
        C (torch.Tensor):
            Output projections of shape `[B, T, G, N]`.
        D (torch.Tensor, Optional):
            Skip connection of shape `[H]` or `[H, P]`. Default: `None`.
        z (torch.Tensor, Optional):
            Gate of shape `[B, T, H, P]`, applied as `o * silu(z)` after the skip connection. Default: `None`.
        dt_bias (torch.Tensor, Optional):
            Time step bias of shape `[H]`. Default: `None`.
        initial_states (torch.Tensor, Optional):
            Initial states of shape `[B, H, P, N]`. Default: `None`.
        dt_softplus (bool, Optional):
            Whether to apply softplus to `dt + dt_bias`. Default: `False`.
        dt_limit (tuple[float, float], Optional):
            Range `dt` is clamped to. Default: `(0.0, inf)`.

    Returns:
        The outputs of shape `[B, T, H, P]` in the dtype of `x`, and the final states of shape `[B, H, P, N]` in float32.
    """
    dtype, H, G = x.dtype, x.shape[2], B.shape[2]
    dt = _discretize_dt(dt, dt_bias, dt_softplus, dt_limit)
    x, A = x.float(), A.float()
    B = B.float().repeat_interleave(H // G, dim=2)
    C = C.float().repeat_interleave(H // G, dim=2)

    h = x.new_zeros(x.shape[0], H, x.shape[3], B.shape[3]) if initial_states is None else initial_states.float()
    o = []
    for t in range(x.shape[1]):
        dBx = torch.einsum('bhp,bhn->bhpn', dt[:, t, :, None] * x[:, t], B[:, t])
        h = h * torch.exp(dt[:, t, :, None, None] * A[:, None, None]) + dBx
        o.append(torch.einsum('bhpn,bhn->bhp', h, C[:, t]))
    o = torch.stack(o, dim=1)
    if D is not None:
        o = o + x * (D.float()[:, None] if D.dim() == 1 else D.float())
    if z is not None:
        o = o * F.silu(z.float())
    return o.to(dtype), h


def naive_selective_state_update(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One decoding step computing what `selective_state_update` computes in place.

    Args:
        state (torch.Tensor):
            States of shape `[B, H, P, N]`.
        x (torch.Tensor):
            Inputs of shape `[B, H, P]`.
        dt (torch.Tensor):
            Time steps of shape `[B, H, P]`, before `dt_bias` and softplus are applied.
        A (torch.Tensor):
            Decay rates of shape `[H, P, N]`.
        B (torch.Tensor):
            Input projections of shape `[B, G, N]`; head `h` reads group `h // (H // G)`.
        C (torch.Tensor):
            Output projections of shape `[B, G, N]`.
        D (torch.Tensor, Optional):
            Skip connection of shape `[H, P]`. Default: `None`.
        z (torch.Tensor, Optional):
            Gate of shape `[B, H, P]`. Default: `None`.
        dt_bias (torch.Tensor, Optional):
            Time step bias of shape `[H, P]`. Default: `None`.
        dt_softplus (bool, Optional):
            Whether to apply softplus to `dt + dt_bias`. Default: `False`.

    Returns:
        The outputs of shape `[B, H, P]` in the dtype of `x`, and the updated states in the dtype of `state`.
    """
    H, G = x.shape[1], B.shape[1]
    dt = _discretize_dt(dt, dt_bias, dt_softplus, (float('-inf'), float('inf')))
    B = B.float().repeat_interleave(H // G, dim=1)
    C = C.float().repeat_interleave(H // G, dim=1)

    h = state.float() * torch.exp(dt[..., None] * A.float()) + (dt * x.float())[..., None] * B[:, :, None]
    o = (h * C[:, :, None]).sum(-1)
    if D is not None:
        o = o + x.float() * D.float()
    if z is not None:
        o = o * F.silu(z.float())
    return o.to(x.dtype), h.to(state.dtype)
