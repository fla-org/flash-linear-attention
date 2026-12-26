# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton

from fla.backends import TritonAscendBackend, register
from fla.ops.hgrn.chunk import (
    chunk_hgrn,
    chunk_hgrn_bwd_kernel_h,
    chunk_hgrn_bwd_kernel_o,
    chunk_hgrn_fwd_kernel_h,
    chunk_hgrn_fwd_kernel_o,
)
from fla.utils import input_guard, is_ascend_950


class ChunkHGRNFunctionNPU(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(ctx, x, g, initial_state=None, output_final_state=False):
        B, T, D = x.shape
        BT, BD = 128, min(64, triton.next_power_of_2(D))
        num_warps = 8 if BD == 64 else 4

        gc = torch.empty_like(g, dtype=torch.float)
        o = torch.empty_like(x, dtype=torch.float)
        def grid(meta): return (triton.cdiv(D, meta['BD']) * triton.cdiv(T, meta['BT']), B)
        chunk_hgrn_fwd_kernel_h[grid](x, g, gc, o, initial_state, T=T, D=D, BT=BT, USE_INITIAL_STATE=initial_state is not None)
        chunk_hgrn_fwd_kernel_o[(triton.cdiv(D, BD), B)](
            gc, o,
            *o.stride(),
            T=T,
            D=D,
            BT=BT,
            BD=BD,
            num_warps=num_warps,
        )
        final_state = None
        if output_final_state:
            final_state = o.select(1, -1).clone()
        o = o.to(x.dtype)
        ctx.save_for_backward(g, o, initial_state)
        return o, final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht=None):
        g, o, initial_state = ctx.saved_tensors
        B, T, D = do.shape
        # The 128 x 64 backward output tile exceeds the Ascend 950 unified buffer.
        BT, BD = 128, min(32 if is_ascend_950 else 64, triton.next_power_of_2(D))
        num_warps = 8 if BD == 64 else 4
        if dht is not None:
            # the final state is o[:, -1], so its gradient flows in through the last output
            do = do.to(torch.float, copy=True)
            if is_ascend_950:
                # Updating the view in place avoids the extra slice write-back on Ascend 950.
                do.select(1, -1).add_(dht)
            else:
                do[:, -1] += dht

        gc = torch.empty_like(g, dtype=torch.float)
        dx = torch.empty_like(o, dtype=torch.float)
        def grid(meta): return (triton.cdiv(D, meta['BD']) * triton.cdiv(T, meta['BT']), B)
        chunk_hgrn_bwd_kernel_h[grid](g, gc, dx, do, T=T, D=D, BT=BT)

        dg = torch.empty_like(g, dtype=torch.float)
        chunk_hgrn_bwd_kernel_o[(triton.cdiv(D, BD), B)](
            g, gc, o, dx, dg,
            *o.stride(),
            T=T,
            D=D,
            BT=BT,
            BD=BD,
            num_warps=num_warps,
        )
        dh0 = None
        if initial_state is not None and is_ascend_950:
            # Sharing dx0 and exp_g0 across both gradients avoids redundant NPU operations on Ascend 950.
            dx0 = dx.select(1, 0)
            exp_g0 = g.select(1, 0).float().exp()
            dg.select(1, 0).copy_(initial_state * dx0 * exp_g0)
            dh0 = (dx0 * exp_g0).to(initial_state.dtype)
        elif initial_state is not None:
            dg[:, 0] = (initial_state * dx[:, 0] * g[:, 0].float().exp()).to(dg.dtype)
            dh0 = (dx[:, 0] * g[:, 0].float().exp()).to(initial_state.dtype)

        return dx.to(o.dtype), dg, dh0, None


def chunk_hgrn_verifier(x: torch.Tensor, *args, **kwargs) -> tuple[bool, str | None]:
    if x.device.type != 'npu':
        return False, 'input device is not NPU'
    return True, None


@register(chunk_hgrn, backend=TritonAscendBackend, verifier=chunk_hgrn_verifier)
def chunk_hgrn_npu(
    x: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return ChunkHGRNFunctionNPU.apply(x, g, initial_state, output_final_state)
