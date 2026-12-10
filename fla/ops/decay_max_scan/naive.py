# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import torch.nn.functional as F

from fla.ops.decay_max_scan.chunk import validate_decay_max_scan_inputs


def naive_decay_max_scan(
    x: torch.Tensor,
    decay_v: torch.Tensor | None = None,
    decay_b: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequential reference for the decay-max scan.

    Per lane (b, d, h), the recurrence is `g_t = exp(-softplus(x_t * v_d + b_d))` and `e_t = max(x_t, g_t * e_{t-1})`,
    where `g_t = 1` when the decay is disabled, a sequence without an initial state starts from `x_0`,
    and the input branch wins ties so that a tie routes the gradient to `x_t` only.

    Args:
        x (torch.Tensor):
            Scan inputs `[B, T, D, H]`. A packed batch is expected to have a batch size of 1 together with `cu_seqlens`.
        decay_v (torch.Tensor, Optional):
            Per-channel decay slope `[D]`, provided together with `decay_b`. Default: `None`.
        decay_b (torch.Tensor, Optional):
            Per-channel decay bias `[D]`. Default: `None`.
        initial_state (torch.Tensor, Optional):
            Running states, one `[D, H]` state per input sequence. Default: `None`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence offsets of a packed batch; the state resets at each boundary. Default: `None`.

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
    bounds = cu_seqlens.tolist() if cu_seqlens is not None else [i * T for i in range(N + 1)]
    e = torch.empty(B * T, D * H, dtype=torch.float32, device=x.device)
    states = []
    for i in range(N):
        s = initial_state[i].float().reshape(-1) if initial_state is not None else None
        for t in range(bounds[i], bounds[i + 1]):
            # a cold start carries no state term, and the input branch wins ties
            c = None if s is None else g[t] * s
            s = xf[t] if c is None else torch.where(c > xf[t], c, xf[t])
            e[t] = s
        states.append(s)
    return e.view(B, T, D, H).to(x.dtype), torch.stack(states).view(N, D, H)
