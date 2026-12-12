# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Generic Triton backend for the momentum delta rule ops.

The community entries in ``fla/ops/momentum_delta_rule/{chunk,fused_recurrent}.py``
are kept as the PyTorch reference and are decorated with
``@dispatch('momentum_delta_rule')``. On CUDA/ROCm GPUs the dispatch routes to the
Triton kernels in this package; every other platform keeps the reference path.
"""

from __future__ import annotations

import torch

from fla.backends import BaseBackend, register


@register('momentum_delta_rule')
class TritonMomentumDeltaRuleBackend(BaseBackend):
    """Triton GPU backend for the momentum delta rule chunk/recurrent entries."""

    backend_type = 'triton'
    package_name = 'triton'
    env_var = 'FLA_TRITON'
    priority = 10

    @classmethod
    def is_available(cls) -> bool:
        from fla.utils import IS_AMD, IS_NVIDIA
        return IS_NVIDIA or IS_AMD

    def chunk_momentum_delta_rule_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        log_mu: torch.Tensor,
        p: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        eta: torch.Tensor | None = None,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        use_p_times_alpha: bool = True,
        chunk_size: int = 64,
    ) -> tuple[bool, str | None]:
        if q.device.type != "cuda":
            return False, "chunk_momentum_delta_rule Triton backend requires CUDA tensors"
        if q.dtype == torch.float32:
            return False, "chunk_momentum_delta_rule Triton backend requires a half-precision dtype"
        if k.shape[-1] < 16:
            return False, "K < 16 not supported by the momentum chunk kernels"
        if k.shape[-1] > 256:
            return False, "K > 256 not supported by the momentum chunk kernels"
        if k.shape[-1] > 128:
            from fla.utils import check_shared_mem
            # K > 128 keeps four 64-row state blocks live; BV=64 overflows the
            # ~99KB shared-memory budget of consumer GPUs.
            if not check_shared_mem():
                return False, "K > 128 needs more shared memory than this device provides"
        if chunk_size not in (16, 32, 64):
            return False, f"chunk_size must be 16, 32, or 64, got {chunk_size}"
        return True, None

    def chunk_momentum_delta_rule(self, *args, **kwargs):
        from fla.ops.momentum_delta_rule.backends.triton.chunk_momentum_delta import (
            chunk_momentum_delta_rule_triton,
        )
        return chunk_momentum_delta_rule_triton(*args, **kwargs)

    def fused_recurrent_momentum_delta_rule_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        log_mu: torch.Tensor,
        p: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        eta: torch.Tensor | None = None,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        use_p_times_alpha: bool = True,
        inplace_final_state: bool = False,
        out: torch.Tensor | None = None,
    ) -> tuple[bool, str | None]:
        if q.device.type != "cuda":
            return False, "fused_recurrent_momentum_delta_rule Triton backend requires CUDA tensors"
        if k.shape[-1] > 256:
            return False, "K > 256 not supported by the momentum recurrent kernel"
        return True, None

    def fused_recurrent_momentum_delta_rule(self, *args, **kwargs):
        from fla.ops.momentum_delta_rule.backends.triton.fused_recurrent import (
            fused_recurrent_momentum_delta_rule_triton,
        )
        return fused_recurrent_momentum_delta_rule_triton(*args, **kwargs)


__all__ = ['TritonMomentumDeltaRuleBackend']
