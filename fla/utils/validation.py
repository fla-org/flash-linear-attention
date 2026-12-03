# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch


def validate_gva_heads(
    num_heads: int,
    num_v_heads: int,
    *,
    require_ge_msg: bool = False,
) -> None:
    """Validate Grouped Value Attention (GVA) head counts: ``HV >= H > 0`` and ``HV % H == 0``."""
    if num_heads <= 0 or num_v_heads <= 0:
        raise ValueError(
            f"For GVA, num_heads (H={num_heads}) and num_v_heads (HV={num_v_heads}) must be positive."
        )
    if require_ge_msg and num_v_heads < num_heads:
        raise ValueError(
            f"num_v_heads={num_v_heads} must be >= num_heads={num_heads}."
        )
    if num_v_heads % num_heads != 0:
        raise ValueError(
            f"For GVA, num_v_heads (HV={num_v_heads}) must be evenly divisible by "
            f"num_heads (H={num_heads}), but got HV % H = {num_v_heads % num_heads}"
        )


def validate_gva_tensors(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor | None = None,
) -> tuple[int, int]:
    """Validate head counts across q/k/(p)/v tensors for GVA kernels."""
    if q.shape[2] != k.shape[2] or (p is not None and p.shape[2] != q.shape[2]):
        if p is not None:
            raise ValueError(
                f"q, k and p must have the same number of heads, "
                f"but got q.shape[2]={q.shape[2]}, k.shape[2]={k.shape[2]} and p.shape[2]={p.shape[2]}"
            )
        raise ValueError(
            f"q and k must have the same number of heads, "
            f"but got q.shape[2]={q.shape[2]} and k.shape[2]={k.shape[2]}"
        )
    H, HV = q.shape[2], v.shape[2]
    validate_gva_heads(H, HV)
    return H, HV
