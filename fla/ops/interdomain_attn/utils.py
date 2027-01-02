# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch

from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets

InterdomainState = tuple[torch.Tensor, torch.Tensor]


def validate_cu_seqlens(
    cu_seqlens: torch.LongTensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    """Build private device and host offsets from the same validated boundaries."""
    if cu_seqlens is None:
        if cu_seqlens_cpu is not None:
            raise ValueError("`cu_seqlens_cpu` requires `cu_seqlens`.")
        return None, None, batch_size
    if batch_size != 1:
        raise ValueError(f"Packed variable-length inputs require batch size 1, got B={batch_size}.")
    if cu_seqlens.device.type != 'cpu' and cu_seqlens.device != device:
        raise ValueError(f"`cu_seqlens` must reside on CPU or {device}.")
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("`cu_seqlens` must be a 1-D int32 or int64 tensor with at least two elements.")
    if cu_seqlens_cpu is not None:
        if cu_seqlens_cpu.device.type != 'cpu' or cu_seqlens_cpu.dtype not in (torch.int32, torch.int64):
            raise ValueError("`cu_seqlens_cpu` must be an int32 or int64 CPU tensor.")
        if cu_seqlens_cpu.shape != cu_seqlens.shape or (cu_seqlens.is_cpu and not torch.equal(cu_seqlens, cu_seqlens_cpu)):
            raise ValueError("`cu_seqlens_cpu` must match `cu_seqlens`.")
    bounds = (cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens).tolist()
    if bounds[0] != 0 or bounds[-1] != seq_len:
        raise ValueError(f"`cu_seqlens` must start at 0 and end at T={seq_len}.")
    if any(a >= b for a, b in zip(bounds[:-1], bounds[1:], strict=True)):
        raise ValueError("`cu_seqlens` must be strictly increasing (empty segments are unsupported).")
    host = torch.tensor(bounds, dtype=torch.int64, device='cpu')
    return host.to(device, non_blocking=True), host, len(bounds) - 1


def prepare_chunk_schedule(
    cu_seqlens_cpu: torch.Tensor,
    chunk_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = prepare_chunk_indices(cu_seqlens_cpu, chunk_size)
    offsets = prepare_chunk_offsets(cu_seqlens_cpu, chunk_size)
    return indices.to(device, non_blocking=True), offsets.to(device, non_blocking=True)


def check_state_overlap(state: InterdomainState, *inputs: torch.Tensor) -> None:
    """Reject intersecting byte ranges before writing either contiguous state in place."""
    def interval(t):
        start = t.data_ptr()
        span = t.numel()
        if not t.is_contiguous():
            span = 1 + sum((size - 1) * stride for size, stride in zip(t.shape, t.stride(), strict=True))
        return start, start + span * t.element_size()

    hk, hv = map(interval, state)
    if hk[0] < hv[1] and hv[0] < hk[1]:
        raise ValueError("The two state tensors must not overlap.")
    for tensor in inputs:
        start, end = interval(tensor)
        if (start < hk[1] and hk[0] < end) or (start < hv[1] and hv[0] < end):
            raise ValueError("In-place state must not overlap an input.")


def validate_interdomain_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    readout: torch.Tensor,
    *,
    allow_fp64: bool = False,
) -> tuple[int, int, int, int, int, int, int]:
    """Validate core tensor shapes, devices, and dtypes for Interdomain Attention."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("`q`, `k`, and `v` must be 4-D tensors with shape [B, T, H, D].")
    B, T, H, K = q.shape
    Bk, Tk, Hkv, Kk = k.shape
    Bv, Tv, Hkv_v, V = v.shape
    if (Bk, Tk) != (B, T) or (Bv, Tv) != (B, T):
        raise ValueError(f"`q`, `k`, and `v` must share (B, T), got {q.shape[:2]}, {k.shape[:2]}, {v.shape[:2]}.")
    if Kk != K:
        raise ValueError(f"`q` and `k` must share key dim K, got {K} and {Kk}.")
    if Hkv != Hkv_v:
        raise ValueError(f"`k` and `v` must share KV head count Hkv, got {Hkv} and {Hkv_v}.")
    if B <= 0 or T <= 0 or H <= 0 or Hkv <= 0 or K <= 0 or V <= 0:
        raise ValueError(
            f"Dimensions (B, T, H, Hkv, K, V) must all be strictly positive, got {(B, T, H, Hkv, K, V)}.",
        )
    if H % Hkv != 0:
        raise ValueError(f"Query head count H={H} must be divisible by KV head count Hkv={Hkv}.")
    if k.device != q.device or v.device != q.device or log_decay.device != q.device or readout.device != q.device:
        raise ValueError("All input tensors must reside on the same device.")
    if not (q.is_floating_point() and k.is_floating_point() and v.is_floating_point()):
        raise ValueError(
            f"`q`, `k`, and `v` must be floating-point tensors, got {q.dtype}, {k.dtype}, {v.dtype}.",
        )
    supported = (torch.bfloat16, torch.float32)
    if allow_fp64 and q.dtype == k.dtype == v.dtype == torch.float64:
        supported = (torch.float64,)
    if any(t.dtype not in supported for t in (q, k, v)):
        raise ValueError("Use BF16 or FP32 inputs. Only the references accept all three inputs in FP64.")

    allowed_param_dtypes = (torch.float32, torch.float64) if allow_fp64 else (torch.float32,)
    if log_decay.ndim != 3 or log_decay.shape[0] != Hkv or log_decay.shape[2] != 2:
        raise ValueError(f"`log_decay` must have shape [Hkv={Hkv}, M, 2], got {tuple(log_decay.shape)}.")
    M = log_decay.shape[1]
    if M <= 0:
        raise ValueError(f"Number of modes M must be positive, got {M}.")
    if log_decay.dtype not in allowed_param_dtypes:
        raise ValueError(f"`log_decay` must have dtype in {allowed_param_dtypes}, got {log_decay.dtype}.")

    if readout.ndim != 4 or readout.shape != (H, M, M, 2):
        raise ValueError(f"`readout` must have shape [H={H}, M={M}, M={M}, 2], got {tuple(readout.shape)}.")
    if readout.dtype not in allowed_param_dtypes:
        raise ValueError(f"`readout` must have dtype in {allowed_param_dtypes}, got {readout.dtype}.")
    if allow_fp64 and log_decay.dtype != readout.dtype:
        raise ValueError(f"`log_decay` and `readout` must share the same dtype, got {log_decay.dtype} and {readout.dtype}.")

    return B, T, H, Hkv, K, V, M


def validate_initial_state(
    initial_state: InterdomainState | None,
    *,
    num_seqs: int,
    num_kv_heads: int,
    K: int,
    V: int,
    M: int,
    device: torch.device,
    state_dtype: torch.dtype = torch.float32,
    require_contiguous: bool = False,
) -> InterdomainState | None:
    """Validate both states and return contiguous tensors."""
    if initial_state is None:
        return None
    if not isinstance(initial_state, tuple | list) or len(initial_state) != 2:
        raise ValueError("`initial_state` must be a tuple of two tensors `(h_k, h_v)`.")
    h_k0, h_v0 = initial_state
    if not isinstance(h_k0, torch.Tensor) or not isinstance(h_v0, torch.Tensor):
        raise ValueError("`initial_state` must contain two tensors.")
    expected_hk = (num_seqs, num_kv_heads, K, M, 2)
    expected_hv = (num_seqs, num_kv_heads, M, V, 2)
    if h_k0.shape != expected_hk:
        raise ValueError(f"`initial_state[0]` (h_k) must have shape {expected_hk}, got {tuple(h_k0.shape)}.")
    if h_v0.shape != expected_hv:
        raise ValueError(f"`initial_state[1]` (h_v) must have shape {expected_hv}, got {tuple(h_v0.shape)}.")
    if h_k0.device != device or h_v0.device != device:
        raise ValueError("`initial_state` tensors must be on the same device as `q`.")
    if h_k0.dtype != state_dtype or h_v0.dtype != state_dtype:
        raise ValueError(
            f"`initial_state` tensors must have dtype {state_dtype}, got {h_k0.dtype} and {h_v0.dtype}.",
        )
    if require_contiguous and (not h_k0.is_contiguous() or not h_v0.is_contiguous()):
        raise ValueError("`initial_state` tensors must be contiguous.")
    return h_k0.contiguous(), h_v0.contiguous()
