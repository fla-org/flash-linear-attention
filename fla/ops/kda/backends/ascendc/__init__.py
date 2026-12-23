# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Optional source-provided Ascend C KDA forward integration.

The native implementation is supplied by the companion NPU repository at
``flash-linear-attention-npu@6f7ea1c6``.  This package only connects that
implementation to FLA's existing KDA dispatch path.  It does not vendor the
NPU build system or any unrelated operators.
"""

from __future__ import annotations

from fla.backends import BaseBackend, register
from fla.ops.kda.chunk_fwd import chunk_kda_fwd
from fla.utils import IS_NPU, find_spec_cached


class AscendCKDABackend(BaseBackend):
    """Use the source-built ``fla_npu`` KDA forward when explicitly enabled."""

    backend_type = 'ascendc'
    package_name = 'fla_npu'
    env_var = 'FLA_KDA_ASCENDC'
    default_enable = False
    priority = 0

    @classmethod
    def is_available(cls) -> bool:
        return IS_NPU and find_spec_cached(cls.package_name) is not None


def _host_ints(value, fallback=None):
    value = fallback if fallback is not None else value
    if value is None:
        return None
    if hasattr(value, 'detach'):
        value = value.detach().cpu().tolist()
    return tuple(int(item) for item in value)


def _to_sequence_major(value):
    if value is None:
        return None
    if value.ndim != 4:
        raise RuntimeError(
            'AscendC KDA returned an intermediate tensor with an unsupported rank '
            f'{value.ndim}; expected rank 4.'
        )
    return value.permute(0, 2, 1, 3).contiguous()


def _promote_gate_parameter(value):
    if value is None:
        return None
    import torch

    return value.float() if value.dtype != torch.float32 else value


def _chunk_kda_fwd_verifier(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    A_log=None,
    dt_bias=None,
    use_gate_in_kernel=False,
    safe_gate=False,
    lower_bound=None,
    disable_recompute=False,
    return_intermediate_states=False,
    state_v_first=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    chunk_indices=None,
    chunk_offsets=None,
    chunk_size=64,
    cp_context=None,
    use_graph=False,
):
    if cp_context is not None:
        return False, 'AscendC KDA forward is kept out of the CP orchestration path'
    if use_graph:
        return False, 'AscendC KDA forward requires host chunk metadata and is not graph-capturable'
    if chunk_offsets is not None:
        return False, 'AscendC KDA forward does not consume chunk_offsets'
    if q.device.type != 'npu':
        return False, 'AscendC KDA forward requires an NPU tensor'
    if chunk_size not in (32, 64):
        return False, 'AscendC KDA forward supports chunk_size 32 or 64'
    return True, None


@register(chunk_kda_fwd, backend=AscendCKDABackend, verifier=_chunk_kda_fwd_verifier)
def _chunk_kda_fwd_ascendc(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    A_log=None,
    dt_bias=None,
    use_gate_in_kernel=False,
    safe_gate=False,
    lower_bound=None,
    disable_recompute=False,
    return_intermediate_states=False,
    state_v_first=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    chunk_indices=None,
    chunk_offsets=None,
    chunk_size=64,
    cp_context=None,
    use_graph=False,
):
    from fla_npu.ops.ascendc import chunk_kda_fwd

    outputs = list(
        chunk_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            chunk_size=chunk_size,
            layout='BSND',
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=_host_ints(cu_seqlens, cu_seqlens_cpu),
            chunk_indices=_host_ints(chunk_indices),
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=_promote_gate_parameter(A_log),
            dt_bias=_promote_gate_parameter(dt_bias),
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            state_v_first=state_v_first,
        )
    )
    if len(outputs) != 12:
        raise RuntimeError(f'fla_npu chunk_kda_fwd returned {len(outputs)} values; expected 12')
    for index in range(2, 10):
        outputs[index] = _to_sequence_major(outputs[index])
    return tuple(outputs)


__all__ = ['AscendCKDABackend']
