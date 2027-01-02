# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.ops.linear_attn.utils import normalize_with_z_state
from fla.ops.simple_gla.fused_recurrent import fused_recurrent_simple_gla
from fla.utils import input_guard


@input_guard(no_guard_contiguous={'out'})
def fused_recurrent_linear_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | tuple | None = None,
    output_final_state: bool = False,
    reverse: bool = False,
    normalize: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        scale (Optional[float]):
            Scale factor for linear attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor | tuple]):
            Initial recurrent state. When `normalize=False`, a tensor of shape `[B, H, K, V]`.
            When `normalize=True`, a tuple `(kv_state, z_state)` where `z_state` has shape
            `[B, 1, H, K]` (running cumulative key for the denominator). Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state. Default: `False`.
        reverse (bool):
            Whether to scan in reverse order. Default: `False`.
        normalize (bool):
            Whether to normalize the output. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        out (torch.Tensor, Optional):
            Contiguous caller buffer of shape `[B, T, H, V]` overwritten in place. Not supported with `normalize=True`.
            Inference-only: raises if inputs require grad under grad mode. Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor | tuple | None):
            Mirrors the shape of `initial_state`: a tensor when `normalize=False`, a
            `(kv_state, z_state)` tuple when `normalize=True`, or `None` when
            `output_final_state=False`.
    """
    if normalize and isinstance(initial_state, tuple):
        kv_init, z_init = initial_state
    else:
        kv_init, z_init = initial_state, None
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
                f"Please flatten variable-length inputs before processing.",
            )
        if kv_init is not None and kv_init.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {kv_init.shape[0]}.",
            )
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if out is not None:
        assert not normalize, "out= is not supported when normalize=True"
    out_dtype = q.dtype
    if normalize and out_dtype in (torch.float16, torch.bfloat16):
        # keep the unnormalized numerator in float32 so it does not overflow before normalization
        q, k, v = q.float(), k.float(), v.float()
    o, final_state = fused_recurrent_simple_gla(
        q=q,
        k=k,
        v=v,
        scale=scale,
        initial_state=kv_init,
        output_final_state=output_final_state,
        reverse=reverse,
        cu_seqlens=cu_seqlens,
        out=out,
    )
    if normalize:
        o, z_state = normalize_with_z_state(o, q, k, scale, z_init, reverse, cu_seqlens)
        return o.to(out_dtype), (final_state, z_state) if output_final_state else None
    return o, final_state
