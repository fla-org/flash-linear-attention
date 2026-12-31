# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch


def validate_gate_quant(gate_quant: str | None) -> None:
    if gate_quant not in (None, "shift"):
        raise ValueError(f"gate_quant must be None or 'shift', got {gate_quant!r}.")


def quantize_forget_gate(alpha: torch.Tensor) -> torch.Tensor:
    """Round linear decay to the nearest power of two or its complement with a clipped straight-through gradient."""
    # fp32 keeps the upper grid points distinct from one even for bf16 inputs.
    alpha = alpha.float()
    with torch.no_grad():
        clipped = alpha.clamp(2**-8, 1 - 2**-16)
        # the midpoint between adjacent powers of two has mantissa 0.75.
        distance = torch.minimum(clipped, 1 - clipped)
        mantissa, exponent = torch.frexp(distance)
        shift = torch.ldexp(torch.where(mantissa < 0.75, 0.5, 1.0).float(), exponent)
        rounded = torch.where(clipped <= 0.5, shift, 1 - shift)
    # include both grid endpoints in the straight-through interval.
    return rounded + torch.where(alpha == clipped, alpha - alpha.detach(), 0.0)


def quantize_write_gate(gate: torch.Tensor, allow_neg_eigval: bool = False) -> torch.Tensor:
    """Round a sigmoid gate to sixteenths after any eigenvalue scaling."""
    scale = 2 if allow_neg_eigval else 1
    rounded = (gate.detach().clamp(0, 1) * (16 * scale)).round() / 16
    return rounded + (gate - gate.detach()) * scale
