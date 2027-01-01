# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# HDA contributions (c) 2027 Vladislav Balashov (XRedMzK), available under MIT or CC BY 4.0.

from functools import partial

import torch
from torch.nn import functional as F

from fla.ops.hda.naive import blend, history, prepare
from fla.ops.hda.state import HDAState, segmented, validate
from fla.utils import IS_NVIDIA


def _solve(q, k, v, g, c, w, initial):
    batch, length, heads, d = v.shape
    L = 32
    ph = batch * heads
    pad = (-length) % L
    blocks = (length + pad) // L

    def chunk(t):
        x = t.transpose(1, 2).reshape(ph, length, -1)
        return F.pad(x, (0, 0, 0, pad)).view(ph, blocks, L, -1)

    q, k, v, g, c, w = map(chunk, (q, k, v, g, c, w))
    # Short intervals following a large reset lose mantissa bits when differencing FP32 prefixes.
    log = torch.cumsum(g, dim=2, dtype=torch.float64)
    # clamp unused future-token differences before exp to avoid inf * 0 in backward
    diff = (log.unsqueeze(-2) - log.unsqueeze(-3)).to(g.dtype).clamp_max(0)
    prior_keys = diff.exp() * k.unsqueeze(-3)
    kk = (prior_keys * k.unsqueeze(-2)).sum(-1).tril(-1)
    qk = (prior_keys * q.unsqueeze(-2)).sum(-1).tril()
    del diff, prior_keys
    prefix = log.to(g.dtype).exp()
    end_keys = k * (log[:, :, -1:] - log).to(g.dtype).exp()
    system = c * kk + torch.eye(L, device=q.device, dtype=q.dtype)
    kp, qp = k * prefix, q * prefix
    val = w * v
    state = q.new_zeros(ph, d, d) if initial is None else initial.reshape(ph, d, d)
    outs = []
    for t in range(blocks):
        p0 = kp[:, t] @ state
        rhs = val[:, t] - c[:, t] * p0
        writes = torch.linalg.solve_triangular(system[:, t], rhs, upper=False, unitriangular=True)
        out = qp[:, t] @ state + qk[:, t] @ writes
        outs.append(out)
        state = prefix[:, t, -1, :, None] * state + end_keys[:, t].transpose(-1, -2) @ writes
    y = torch.cat(outs, dim=1)[:, :length].reshape(batch, heads, length, d)
    return y.transpose(1, 2), state.view(batch, heads, d, d)


def _chunk(q, k, v, g, beta, state, save, *, scale):
    out_dtype = v.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    q, k, v, g, beta = (x.to(work_dtype) for x in (q, k, v, g, beta))
    lookup = history
    if IS_NVIDIA and v.is_cuda and work_dtype == torch.float32:
        from fla.ops.hda.slots import slot_history
        lookup = partial(slot_history, cu_seqlens=None)
    q, k, g, c, w, tags, meta, payload = prepare(q, k, v, g, beta, state, lookup)
    initial = None if state is None else state.matrix
    y, last = _solve(q, k, v, g, c, w, initial)
    return (blend(y, payload) * scale).to(out_dtype), HDAState(last, tags, meta) if save else None


def chunk_hda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: HDAState | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, HDAState | None]:
    r"""
    Apply Hydrogenium Delta Attention 2.0 with differentiable matrix updates and discrete slot routing.

    Args:
        q (torch.Tensor):
            Queries of shape [B, T, H, D]. D is 64 or 128.
        k (torch.Tensor):
            Keys of the same shape and dtype. HDA normalizes both q and k internally.
        v (torch.Tensor):
            Values of shape [B, T, HV, D]. HV must be divisible by H.
        g (torch.Tensor):
            Per-channel log decays of shape [B, T, HV, D], clamped to [-104, 0].
        beta (torch.Tensor):
            Write strengths of shape [B, T, HV], clamped to [0, 1].
        scale (float, Optional):
            Output multiplier after retrieval. Default: D ** -0.5.
        initial_state (HDAState, Optional):
            Matrix, slots and masks for each sequence. Default: empty state.
        output_final_state (bool, Optional):
            Return a new state for continuation. Default: False.
        cu_seqlens (torch.Tensor, Optional):
            Strictly increasing offsets from 0 to T on the input device for packed inputs with B = 1.
            Default: None.

    Returns:
        A pair of the output shaped like v and an optional HDAState.
        Gradients flow through q, k, v, g, beta and the matrix, with stored slot values detached.
        The NVIDIA BF16 block kernels support first-order derivatives only.
    """
    scale, offsets = validate(q, k, v, g, beta, scale, initial_state, cu_seqlens)
    fn = partial(_chunk, scale=scale)
    inputs = q, k, v, g, beta
    with torch.autocast(device_type=q.device.type, enabled=False):
        if IS_NVIDIA and q.is_cuda:
            with torch.cuda.device(q.device):
                if v.dtype == torch.bfloat16:
                    packed = cu_seqlens.contiguous() if cu_seqlens is not None else None
                    if torch.is_grad_enabled() and (
                        any(x.requires_grad for x in inputs) or (initial_state is not None and initial_state.matrix.requires_grad)
                    ):
                        from fla.ops.hda.backward import differentiable_hda
                        return differentiable_hda(*inputs, initial_state, scale, output_final_state, packed)
                    from fla.ops.hda.prefill import prefill
                    return prefill(*inputs, initial_state, scale, output_final_state, packed)
                return segmented(fn, inputs, initial_state, output_final_state, offsets)
        return segmented(fn, inputs, initial_state, output_final_state, offsets)
