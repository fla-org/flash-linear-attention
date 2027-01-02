# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Opt-in Ascend C backend for KDA context-parallel state pre-process."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from fla.backends import AscendCBackend, register
from fla.ops.cp.chunk_merge import chunk_cp_merge
from fla.ops.cp.comm import all_gather_into_tensor
from fla.utils import ascendc as ascendc_utils

if TYPE_CHECKING:
    from fla.ops.cp.context import FLACPContext


def _to_bnsd(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.ndim == 3:
        return tensor.transpose(1, 2).contiguous()
    return tensor.permute(0, 2, 1, 3).contiguous()


def _host_cu_seqlens(
    cu_seqlens: torch.LongTensor,
    context: FLACPContext | None = None,
) -> list[int]:
    if (
        context is not None
        and context.cu_seqlens_cpu is not None
        and context.cu_seqlens_cpu.device.type == 'cpu'
        and (
            context.cu_seqlens is cu_seqlens
            or (
                context.cu_seqlens is not None
                and context.cu_seqlens.data_ptr() == cu_seqlens.data_ptr()
                and tuple(context.cu_seqlens.shape) == tuple(cu_seqlens.shape)
                and context.cu_seqlens.dtype == cu_seqlens.dtype
            )
        )
    ):
        return [int(x) for x in context.cu_seqlens_cpu.tolist()]
    return [int(x) for x in cu_seqlens.detach().cpu().tolist()]


def _verify_cp_common(
    k: torch.Tensor,
    w: torch.Tensor,
    val_tensor: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    bg: torch.Tensor | None,
    v: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None,
    context: FLACPContext | None,
    chunk_size: int,
    use_graph: bool,
    *,
    allowed_model_dtypes: tuple[torch.dtype, ...],
) -> tuple[bool, str | None]:
    arch = ascendc_utils.get_npu_arch(k.device)
    if arch != 'arch22':
        return False, f'AscendC CP pre-process currently supports Ascend A2/A3 (910B/910C/910_93) only, got {k.device}'
    if context is None or context.group is None:
        return False, 'AscendC CP pre-process requires an active CP context'
    if use_graph:
        return False, 'AscendC CP pre-process uses host cu_seqlens and is not graph-capturable'
    if cu_seqlens is None:
        return False, 'AscendC CP pre-process requires cu_seqlens'
    if chunk_size != 64:
        return False, f'AscendC CP pre-process requires chunk_size=64, got {chunk_size}'
    if bg is not None or v is not None:
        return False, 'AscendC CP pre-process does not support DPLR (bg/v)'
    if g is not None or gk is None:
        return False, 'AscendC CP pre-process currently supports KDA (4D gk) only'
    if k.ndim != 4 or w.ndim != 4 or val_tensor.ndim != 4:
        return False, 'AscendC CP pre-process requires 4D BSND tensors'
    if w.device != k.device or val_tensor.device != k.device:
        return False, 'AscendC CP pre-process requires all inputs on k.device'

    batch, seqlen, hk, k_dim = k.shape
    hv, v_dim = val_tensor.shape[2], val_tensor.shape[3]
    if batch != 1:
        return False, f'AscendC CP pre-process requires packed B=1, got B={batch}'
    if k_dim != 128 or v_dim != 128:
        return False, f'AscendC CP pre-process requires K=V=128, got K={k_dim}, V={v_dim}'
    if seqlen <= 0 or hk <= 0 or hv <= 0 or hv % hk != 0:
        return False, f'AscendC CP pre-process requires T>0 and HV % HK == 0, got T={seqlen}, HK={hk}, HV={hv}'
    if tuple(w.shape) != (1, seqlen, hv, 128) or tuple(val_tensor.shape[:2]) != (1, seqlen):
        return False, 'AscendC CP pre-process input shapes must match [1, T, H/HV, 128]'
    if k.dtype not in allowed_model_dtypes or w.dtype != k.dtype or val_tensor.dtype != k.dtype:
        return False, f'AscendC CP pre-process requires matching {allowed_model_dtypes} tensors, got {k.dtype}'

    if gk.device != k.device or tuple(gk.shape) != (1, seqlen, hv, 128):
        return False, 'AscendC CP pre-process requires gk shaped [1, T, HV, 128] on k.device'
    if gk.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False, f'AscendC CP pre-process requires FP32/BF16/FP16 gk, got {gk.dtype}'
    return True, None


def _all_gather_and_merge(
    out_state: torch.Tensor,
    local_hm: torch.Tensor,
    context: FLACPContext,
    *,
    forward: bool,
    state_v_first: bool,
) -> torch.Tensor:
    rank = dist.get_rank(group=context.group)
    ag_hm, _ = all_gather_into_tensor(local_hm, group=context.group)
    if context.layout == 'zigzag':
        hm_chain = torch.cat([ag_hm[:, 0], ag_hm[:, 1].flip(0)])
        world_size = dist.get_world_size(group=context.group)
        fns = context.front_num_seqs
        skip_flags = context.is_first_by_part if forward else context.is_last_by_part
        num_ranks_by_part = context.pre_num_ranks_by_part if forward else context.post_num_ranks_by_part
        targets = (out_state[0], out_state[fns]) if forward else (out_state[fns - 1], out_state[-1])
        for i_part in range(2):
            if not skip_flags[i_part]:
                chunk_cp_merge(
                    h=targets[i_part],
                    ag_hm=hm_chain,
                    num_ranks=num_ranks_by_part[i_part],
                    rank=rank if i_part == 0 else 2 * world_size - 1 - rank,
                    state_v_first=state_v_first,
                    forward=forward,
                    h_seq_idx=None,
                    use_graph=False,
                )
        return out_state

    skip = context.is_first_rank if forward else context.is_last_rank
    if not skip:
        chunk_cp_merge(
            h=out_state[0] if forward else out_state[-1],
            ag_hm=ag_hm,
            num_ranks=context.pre_num_ranks if forward else context.post_num_ranks,
            rank=rank,
            state_v_first=state_v_first,
            forward=forward,
            h_seq_idx=None,
            use_graph=False,
        )
    return out_state


@register('cp')
class AscendCCPBackend(AscendCBackend):
    """Use ``fla_npu`` Ascend C CP pre-process kernels with upstream state merge."""

    env_var = 'FLA_CP_ASCENDC'

    def chunk_gated_delta_rule_fwd_h_pre_process_verifier(
        self,
        k: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor | None = None,
        gk: torch.Tensor | None = None,
        bg: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        chunk_size: int = 64,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        initial_state: torch.Tensor | None = None,
        context: FLACPContext | None = None,
        use_graph: bool = False,
    ) -> tuple[bool, str | None]:
        ok, reason = _verify_cp_common(
            k=k,
            w=w,
            val_tensor=u,
            g=g,
            gk=gk,
            bg=bg,
            v=v,
            cu_seqlens=cu_seqlens,
            context=context,
            chunk_size=chunk_size,
            use_graph=use_graph,
            allowed_model_dtypes=(torch.bfloat16,),
        )
        if not ok:
            return False, reason
        if gk.dtype not in (torch.float32, torch.bfloat16):
            return False, f'AscendC CP forward pre-process requires FP32/BF16 gk, got {gk.dtype}'
        return ascendc_utils.has_fla_npu_entrypoint('fla_npu.ops.ascendc', 'pre_process_fwd_kernel_merged')

    def chunk_gated_delta_rule_fwd_h_pre_process(
        self,
        k: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor | None = None,
        gk: torch.Tensor | None = None,
        bg: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        chunk_size: int = 64,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        initial_state: torch.Tensor | None = None,
        context: FLACPContext | None = None,
        use_graph: bool = False,
    ) -> torch.Tensor | None:
        from fla_npu.ops.ascendc import pre_process_fwd_kernel_merged

        assert initial_state is None, 'When enable CP, the provided initial_state must be None.'
        cu_host = _host_cu_seqlens(cu_seqlens, context)
        n_seqs = len(cu_host) - 1
        _, _, _, K = k.shape
        HV, V = u.shape[2:]

        k_bnsd = w_bnsd = u_bnsd = gk_bnsd = None
        state_shape = (n_seqs, HV, V, K) if state_v_first else (n_seqs, HV, K, V)
        out_state = k.new_zeros(state_shape, dtype=torch.float32)

        if context.layout == 'zigzag':
            fns = context.front_num_seqs
            hm = k.new_zeros(2, HV, K, V + K, dtype=torch.float32)
            for i_part, (cu_win, is_last) in enumerate(zip(
                (cu_host[fns - 1: fns + 1], cu_host[-2:]),
                context.is_last_by_part,
            )):
                if not is_last and cu_win[1] > cu_win[0]:
                    if k_bnsd is None:
                        k_bnsd, w_bnsd, u_bnsd = _to_bnsd(k), _to_bnsd(w), _to_bnsd(u)
                        gk_bnsd = _to_bnsd(gk)
                    hm[i_part] = pre_process_fwd_kernel_merged(
                        k=k_bnsd,
                        w=w_bnsd,
                        u=u_bnsd,
                        g=None,
                        gk=gk_bnsd,
                        cu_seqlens=cu_win,
                        chunk_size=chunk_size,
                    )[0]
        else:
            hm = k.new_zeros(HV, K, V + K, dtype=torch.float32)
            cu_last = cu_host[-2:]
            if not context.is_last_rank and cu_last[1] > cu_last[0]:
                k_bnsd, w_bnsd, u_bnsd = _to_bnsd(k), _to_bnsd(w), _to_bnsd(u)
                gk_bnsd = _to_bnsd(gk)
                hm = pre_process_fwd_kernel_merged(
                    k=k_bnsd,
                    w=w_bnsd,
                    u=u_bnsd,
                    g=None,
                    gk=gk_bnsd,
                    cu_seqlens=cu_last,
                    chunk_size=chunk_size,
                )[0]

        return _all_gather_and_merge(out_state, hm, context, forward=True, state_v_first=state_v_first)

    def chunk_gated_delta_rule_bwd_dhu_pre_process_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        do: torch.Tensor,
        dv: torch.Tensor,
        g: torch.Tensor | None = None,
        gk: torch.Tensor | None = None,
        bg: torch.Tensor | None = None,
        scale: float | None = None,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        dht: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        context: FLACPContext | None = None,
        chunk_size: int = 64,
        use_graph: bool = False,
    ) -> tuple[bool, str | None]:
        ok, reason = _verify_cp_common(
            k=k,
            w=w,
            val_tensor=do,
            g=g,
            gk=gk,
            bg=bg,
            v=None,
            cu_seqlens=cu_seqlens,
            context=context,
            chunk_size=chunk_size,
            use_graph=use_graph,
            allowed_model_dtypes=(torch.bfloat16, torch.float16),
        )
        if not ok:
            return False, reason
        if q.device != k.device or dv.device != k.device:
            return False, 'AscendC CP backward pre-process requires q and dv on k.device'
        if q.ndim != 4 or tuple(q.shape) != tuple(k.shape) or q.dtype != k.dtype:
            return False, 'AscendC CP backward pre-process requires q matching k shape and dtype'
        if dv.ndim != 4 or tuple(dv.shape) != tuple(do.shape) or dv.dtype != do.dtype:
            return False, 'AscendC CP backward pre-process requires dv matching do shape and dtype'
        return ascendc_utils.has_fla_npu_entrypoint('fla_npu.ops.ascendc', 'pre_process_bwd_kernel_merged')

    def chunk_gated_delta_rule_bwd_dhu_pre_process(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        do: torch.Tensor,
        dv: torch.Tensor,
        g: torch.Tensor | None = None,
        gk: torch.Tensor | None = None,
        bg: torch.Tensor | None = None,
        scale: float | None = None,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        dht: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        context: FLACPContext | None = None,
        chunk_size: int = 64,
        use_graph: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        from fla_npu.ops.ascendc import pre_process_bwd_kernel_merged

        assert dht is None, 'When enable CP, the provided dht must be None.'
        cu_host = _host_cu_seqlens(cu_seqlens, context)
        n_seqs = len(cu_host) - 1
        _, _, _, K = q.shape
        HV, V = do.shape[2:]
        scale_val = K ** -0.5 if scale is None else float(scale)

        q_bnsd = k_bnsd = w_bnsd = do_bnsd = dv_bnsd = gk_bnsd = None
        state_shape = (n_seqs, HV, V, K) if state_v_first else (n_seqs, HV, K, V)
        out_dht = q.new_zeros(state_shape, dtype=torch.float32)

        if context.layout == 'zigzag':
            fns = context.front_num_seqs
            dhm = q.new_zeros(2, HV, K, V + K, dtype=torch.float32)
            for i_part, (cu_win, is_first) in enumerate(zip(
                (cu_host[:2], cu_host[fns: fns + 2]),
                context.is_first_by_part,
            )):
                if not is_first and cu_win[1] > cu_win[0]:
                    if q_bnsd is None:
                        q_bnsd, k_bnsd, w_bnsd = _to_bnsd(q), _to_bnsd(k), _to_bnsd(w)
                        do_bnsd, dv_bnsd = _to_bnsd(do), _to_bnsd(dv)
                        gk_bnsd = _to_bnsd(gk.float())
                    dhm[i_part] = pre_process_bwd_kernel_merged(
                        q=q_bnsd,
                        k=k_bnsd,
                        w=w_bnsd,
                        d_o=do_bnsd,
                        dv=dv_bnsd,
                        scale=scale_val,
                        chunk_size=chunk_size,
                        g=None,
                        gk=gk_bnsd,
                        cu_seqlens=cu_win,
                    )
        else:
            dhm = q.new_zeros(HV, K, V + K, dtype=torch.float32)
            cu_first = cu_host[:2]
            if not context.is_first_rank and cu_first[1] > cu_first[0]:
                q_bnsd, k_bnsd, w_bnsd = _to_bnsd(q), _to_bnsd(k), _to_bnsd(w)
                do_bnsd, dv_bnsd = _to_bnsd(do), _to_bnsd(dv)
                gk_bnsd = _to_bnsd(gk.float())
                dhm = pre_process_bwd_kernel_merged(
                    q=q_bnsd,
                    k=k_bnsd,
                    w=w_bnsd,
                    d_o=do_bnsd,
                    dv=dv_bnsd,
                    scale=scale_val,
                    chunk_size=chunk_size,
                    g=None,
                    gk=gk_bnsd,
                    cu_seqlens=cu_first,
                )

        return _all_gather_and_merge(out_dht, dhm, context, forward=False, state_v_first=state_v_first), None
