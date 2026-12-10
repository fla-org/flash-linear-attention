# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import torch.nn.functional as F

from fla.ops.decay_max_scan.chunk import validate_decay_max_scan_inputs
from fla.utils import input_guard


@input_guard
def fused_recurrent_decay_max_scan(
    x: torch.Tensor,
    decay_v: torch.Tensor | None = None,
    decay_b: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-step (O(1) decoding) decay-max scan update.

    Args:
        x (torch.Tensor):
            Current-token inputs `[B, 1, D, H]`.
        decay_v (torch.Tensor, Optional):
            Per-channel decay slope `[D]`, provided together with `decay_b`. `None` disables the decay (pure running max).
            Default: `None`.
        decay_b (torch.Tensor, Optional):
            Per-channel decay bias `[D]`, provided together with `decay_v`. Default: `None`.
        initial_state (torch.Tensor, Optional):
            Running states `[B, D, H]`; each sequence starts from its input if `None`. Default: `None`.

    Returns:
        e (torch.Tensor):
            Updated outputs `[B, 1, D, H]` in `x.dtype`.
        final_state (torch.Tensor):
            Updated running states `[B, D, H]` in float32.
    """
    B, T, D, H = x.shape
    if T != 1:
        raise ValueError(f"The sequence length is expected to be 1 rather than {T} for the single-step update.")
    validate_decay_max_scan_inputs(x, decay_v, decay_b, initial_state, None)
    xf = x.float()[:, 0]
    if decay_v is not None:
        g = torch.exp(-F.softplus(xf * decay_v.float().view(D, 1) + decay_b.float().view(D, 1)))
    else:
        g = torch.ones_like(xf)
    h = None if initial_state is None else g * initial_state.float()
    # a cold start carries no state term, and the input branch wins ties
    s = xf if h is None else torch.where(xf >= h, xf, h)
    return s.unsqueeze(1).to(x.dtype), s
