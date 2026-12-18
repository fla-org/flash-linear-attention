# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

import math
from functools import cache

import torch

from fla.ops.gated_delta_rule.backends.qla_cuda.gdn import run as chunked
from fla.ops.gated_delta_rule.backends.qla_cuda.gdn_cp import run as chunked_cp
from fla.ops.gated_delta_rule.backends.qla_cuda.gdn_cp import run_plain as chunked_plain
from fla.ops.gated_delta_rule.backends.qla_cuda.gdn_cp import sm_count

CONTEXTS = {8: 14, 16: 8, 24: 6, 32: 4, 48: 3, 64: 2}
SHORT_CONTEXTS = {
    2048: {8: 8, 16: 4, 24: 3, 32: 3},
    4096: {8: 8, 16: 6, 24: 5},
    8192: {8: 10, 16: 6, 24: 5},
    16384: {8: 12},
}

EXPORTED_HEADS = (
    (2, 8),
    (4, 16),
    (8, 24),
    (8, 32),
    (16, 16),
    (16, 32),
    (16, 48),
    (16, 64),
    (32, 32),
)
EXPORTED_OFFSETS = {
    (2048, 1): ((0, 2048),),
    (4096, 1): ((0, 4096),),
    (8192, 1): ((0, 8192),),
    (8192, 2): ((0, 1024, 8192), (0, 2048, 8192), (0, 4096, 8192), (0, 6144, 8192)),
    (8192, 4): ((0, 2048, 4096, 6144, 8192),),
    (8192, 8): ((0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192),),
    (16384, 1): ((0, 16384),),
    (16384, 2): ((0, 12288, 16384),),
    (32768, 1): ((0, 32768),),
    (32768, 2): (
        (0, 4096, 32768),
        (0, 8192, 32768),
        (0, 16384, 32768),
        (0, 24576, 32768),
        (0, 28672, 32768),
    ),
    (32768, 4): ((0, 8192, 16384, 24576, 32768),),
    (32768, 8): ((0, 4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768),),
}


def context_budget(t, n, hv):
    for length, budgets in SHORT_CONTEXTS.items():
        if n == 1 and length // 2 < t <= length and (hv in budgets):
            return budgets[hv]
    budget = CONTEXTS.get(hv, 0)
    if hv == 8 and 2 <= n <= 4 and (t >= 32768):
        budget = 16
    if hv == 8 and n == 2 and (t <= 8192):
        budget = 12
    if budget <= n or (n > 2 and budget < 2 * n):
        return 0
    if t // n <= 2048 or (hv <= 8 and t <= 4096):
        return 0
    return budget


def check_device(device):
    if device.type != "cuda":
        raise ValueError("The CUDA runner requires a B300 CUDA device")
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        raise ValueError("The CUDA runner requires B300 SM103 with 148 SMs")


@cache
def device_offsets(t, n, device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the exported configuration before CUDA graph capture")
    return torch.tensor(EXPORTED_OFFSETS[t, n], device=device, dtype=torch.int32)


def run(q, k, v, g, beta, scale, initial_state=None, cu_seqlens=None):
    """Run inference with explicit scale, FP32 K-first state and packed offsets.

    Initial state and offsets are required tensors. Always returns BF16 output
    and FP32 final state; gradient-enabled differentiable inputs are rejected.
    """
    tensors = (q, k, v, g, beta, initial_state, cu_seqlens)
    if torch.is_grad_enabled() and any(isinstance(x, torch.Tensor) and x.requires_grad for x in (*tensors, scale)):
        raise RuntimeError("The CUDA runner is inference-only; disable grad mode for inputs requiring gradients")
    if any(not isinstance(x, torch.Tensor) for x in tensors):
        raise ValueError("The fixed CUDA runner requires tensor inputs, initial_state and packed cu_seqlens")
    if any(tensor.ndim != 4 or tensor.shape[0] != 1 for tensor in (q, k, v)):
        raise ValueError("q, k and v must have rank four and batch size one")
    if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must be a nonempty int32 packed partition")
    t, hq, hv, n = q.shape[1], q.shape[2], v.shape[2], cu_seqlens.numel() - 1
    patterns = EXPORTED_OFFSETS.get((t, n))
    if (hq, hv) not in EXPORTED_HEADS or patterns is None:
        raise ValueError("Input configuration was not exported")
    if k.shape != q.shape or q.shape[-1] != 128 or v.shape != (1, t, hv, 128):
        raise ValueError("Q/K/V shapes must match the exported token, head and dimension contract")
    if any(x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise ValueError("Q/K/V must have BF16 dtype")
    if any(x.shape != (1, t, hv) or x.dtype != torch.float32 for x in (g, beta)):
        raise ValueError("g and beta must be FP32 tensors shaped [1, T, Hv]")
    if initial_state.shape != (n, hv, 128, 128) or initial_state.dtype != torch.float32:
        raise ValueError("initial_state must be FP32 with shape [N, Hv, 128, 128]")
    if any(x.device != q.device or not x.is_contiguous() for x in tensors):
        raise ValueError("All inputs must be contiguous and on the same device")
    if q.device.type != "meta" and any(x.data_ptr() % 16 for x in tensors):
        raise ValueError("All inputs must be 16-byte aligned")
    if not isinstance(scale, (int, float)) or not math.isfinite(scale):
        raise ValueError("scale must be a finite number")
    if cu_seqlens.device.type == "cpu" and tuple(cu_seqlens.tolist()) not in patterns:
        raise ValueError("Packed offsets do not match an exported configuration")
    check_device(q.device)
    if cu_seqlens.is_cuda:
        expected = device_offsets(t, n, cu_seqlens.device)
        torch._assert_async(
            (cu_seqlens[None, :] == expected).all(dim=1).any(),
            "Packed offsets were not exported",
        )
    return dispatch(q, k, v, g, beta, scale, initial_state, cu_seqlens)


def dispatch(q, k, v, g, beta, scale, initial_state, cu_seqlens):
    if v.shape[2] % q.shape[2]:
        raise ValueError("The number of value heads must be divisible by q/k heads")
    args = (q, k, v, g, beta, scale, initial_state, cu_seqlens)
    t, hv = (q.shape[1], v.shape[2])
    if cu_seqlens is not None and q.shape[-1] == 128 and (v.shape[-1] == 128):
        n = cu_seqlens.numel() - 1
        hq = q.shape[2]
        if n == 4 and t >= 32768 and (hq == hv == 16 or (hv == 24 and hq == 8)):
            return chunked_plain(*args)
        if n == 1 and 2048 < t <= 4096 and (hv >= 64) and (hv >= 3 * hq):
            return chunked_plain(*args)
        budget = context_budget(t, n, hv)
        if t <= 2048 and hv == 32 and (q.shape[2] < hv):
            budget = 0
        if budget:
            overlap = 0
            spin = hv * (2 * budget - 2 * n - 1)
            sms = sm_count(q.device)
            if t >= 4096 and 3 * spin <= 2 * sms or (t >= 16384 and n >= 4 and (spin < sms)):
                overlap = 2
            elif t >= 16384 and (hv >= 16 or t >= 32768) or (t >= 2048 and q.shape[2] == hv) or (t >= 8192 and hv >= 24):
                overlap = 1
            return chunked_cp(*args, jmax=budget, overlap=overlap)
        wide = n * hv > 16 or (hv >= 16 and t // n <= 4096)
        if wide and (not (hv <= 16 and n <= 2 and (t // n >= 8192))):
            if n * hv <= 64 and hq == hv and ((t // 64 + n) * hq >= 1024):
                return chunked_plain(*args)
            if n * hv <= 64 and hv >= 3 * hq:
                return chunked_plain(*args)
            return chunked(*args)
        if t >= 4096 or (t >= 2048 and hv <= 32):
            raise ValueError("Input configuration was not exported")
    raise ValueError("Input configuration was not exported")
