# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Triton-Ascend backend for CP pre-process and merge."""

from __future__ import annotations

from fla.backends import BaseBackend, register


def _verify_npu_input(args, kwargs) -> tuple[bool, str | None]:
    tensor = args[0] if args else kwargs.get('k')
    if tensor is None or tensor.device.type != 'npu':
        return False, 'input device is not NPU'
    return True, None


@register('cp')
class TritonAscendCPBackend(BaseBackend):
    """Ascend implementation of the CP state pre-process and merge entry points."""

    backend_type = 'triton_ascend'
    package_name = None
    env_var = None
    priority = 0

    @classmethod
    def is_available(cls) -> bool:
        from fla.utils import IS_NPU
        return IS_NPU

    def prepare_cp_graph_context_verifier(self, cu_seqlens, context):
        return _verify_npu_input((cu_seqlens,), {})

    def prepare_cp_graph_context(self, cu_seqlens, context):
        from fla.ops.cp.backends.triton_ascend.chunk_delta_h import prepare_cp_graph_context_npu
        return prepare_cp_graph_context_npu(cu_seqlens, context)

    def compress_h0_verifier(self, h0, context):
        if getattr(context, '_cp_graph_metadata', None) is None:
            return False, 'context has no Ascend CP graph metadata'
        return _verify_npu_input((h0,), {})

    def compress_h0(self, h0, context):
        from fla.ops.cp.backends.triton_ascend.chunk_delta_h import compress_h0_npu
        return compress_h0_npu(h0, context)

    def expand_h0_verifier(self, h0, context):
        return self.compress_h0_verifier(h0, context)

    def expand_h0(self, h0, context):
        from fla.ops.cp.backends.triton_ascend.chunk_delta_h import expand_h0_npu
        return expand_h0_npu(h0, context)

    def chunk_gated_delta_rule_fwd_h_pre_process_verifier(self, *args, **kwargs):
        return _verify_npu_input(args, kwargs)

    def chunk_gated_delta_rule_fwd_h_pre_process(self, *args, **kwargs):
        from fla.ops.cp.backends.triton_ascend.chunk_delta_h import (
            chunk_gated_delta_rule_fwd_h_pre_process_npu,
        )
        return chunk_gated_delta_rule_fwd_h_pre_process_npu(*args, **kwargs)

    def chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(self, *args, **kwargs):
        return _verify_npu_input(args, kwargs)

    def chunk_gated_delta_rule_bwd_dhu_pre_process(self, *args, **kwargs):
        from fla.ops.cp.backends.triton_ascend.chunk_delta_h import (
            chunk_gated_delta_rule_bwd_dhu_pre_process_npu,
        )
        return chunk_gated_delta_rule_bwd_dhu_pre_process_npu(*args, **kwargs)
