# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.common.fused_recurrent import fused_recurrent_bwd, fused_recurrent_fwd
from fla.ops.gsa.gate import prepare_gsa_gate
from fla.ops.utils import softmax_bwd
from fla.ops.utils.op import exp
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


@triton.heuristics({
    'STORE_FINAL_STATE': lambda args: args['hkt'] is not None,
})
@triton.jit
def fused_recurrent_gsa_inference_kernel(
    q,
    k,
    v,
    s,
    g,
    o,
    hk0,
    hv0,
    hkt,
    hvt,
    scale,
    K: tl.constexpr,
    V: tl.constexpr,
    M: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BM: tl.constexpr,
    NG: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
):
    i_bh = tl.program_id(0).to(tl.int64)
    i_bg = i_bh // NG

    o_m = tl.arange(0, BM).to(tl.int64)
    m_m = o_m < M
    b_s = tl.load(s + i_bg * M + o_m, mask=m_m, other=0).to(tl.float32)
    b_g = tl.load(g + i_bg * M + o_m, mask=m_m, other=0).to(tl.float32)
    b_g = exp(b_g)

    b_ok = tl.zeros([BM], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)

        if STATE_V_FIRST:
            o_hk = o_m[:, None] * K + o_k[None, :]
        else:
            o_hk = o_k[None, :] * M + o_m[:, None]
        p_hk0 = hk0 + i_bg * K * M + o_hk
        # [BK,]
        mask_k = o_k < K
        # [BM, BK]
        mask_hk = m_m[:, None] & mask_k[None, :]
        # [BM, BK]
        b_hk = tl.load(p_hk0, mask=mask_hk, other=0.).to(tl.float32)
        # [BK,]
        b_q = tl.load(q + i_bh * K + o_k, mask=mask_k, other=0.).to(tl.float32) * scale
        b_k = tl.load(k + i_bg * K + o_k, mask=mask_k, other=0.).to(tl.float32)
        b_hk = b_hk * b_g[:, None] + b_k[None, :] * b_s[:, None]
        b_ok += tl.sum(b_hk * b_q[None, :], axis=1)

        if STORE_FINAL_STATE:
            if i_bh % NG == 0:
                p_hkt = hkt + i_bg * K * M + o_hk
                tl.store(p_hkt, b_hk.to(p_hkt.dtype.element_ty), mask=mask_hk)

    b_qv = tl.softmax(tl.where(m_m, b_ok, float('-inf')))
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)

        if STATE_V_FIRST:
            o_hv = o_v[:, None] * M + o_m[None, :]
        else:
            o_hv = o_m[None, :] * V + o_v[:, None]
        p_hv0 = hv0 + i_bg * M * V + o_hv
        # [BV,]
        mask_v = o_v < V
        # [BV, BM]
        mask_hv = mask_v[:, None] & m_m[None, :]
        # [BV, BM]
        b_hv = tl.load(p_hv0, mask=mask_hv, other=0).to(tl.float32)
        # [BV,]
        b_v = tl.load(v + i_bg * V + o_v, mask=mask_v, other=0).to(tl.float32)
        b_hv = b_hv * b_g[None, :] + b_s[None, :] * b_v[:, None]
        b_ov = tl.sum(b_hv * b_qv[None, :], axis=1)

        tl.store(o + i_bh * V + o_v, b_ov.to(o.dtype.element_ty), mask=mask_v)

        if STORE_FINAL_STATE:
            if i_bh % NG == 0:
                p_hvt = hvt + i_bg * M * V + o_hv
                tl.store(p_hvt, b_hv.to(p_hvt.dtype.element_ty), mask=mask_hv)


def fused_recurrent_gsa_inference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    scale: float = 1.,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
) -> torch.Tensor:
    B, T, H, K, V, M = *k.shape, v.shape[-1], s.shape[-1]
    HQ = q.shape[2]
    BK, BV = min(triton.next_power_of_2(K), 64), min(triton.next_power_of_2(V), 64)
    NG = HQ // H

    if initial_state is not None and initial_state[0] is not None:
        hk0, hv0 = initial_state
    elif state_v_first:
        hk0 = q.new_zeros(B, H, M, K, dtype=torch.float)
        hv0 = q.new_zeros(B, H, V, M, dtype=torch.float)
    else:
        hk0 = q.new_zeros(B, H, K, M, dtype=torch.float)
        hv0 = q.new_zeros(B, H, M, V, dtype=torch.float)

    hkt, hvt = None, None
    if output_final_state:
        if state_v_first:
            hkt = q.new_empty(B, H, M, K, dtype=torch.float)
            hvt = q.new_empty(B, H, V, M, dtype=torch.float)
        else:
            hkt = q.new_empty(B, H, K, M, dtype=torch.float)
            hvt = q.new_empty(B, H, M, V, dtype=torch.float)

    o = v.new_empty(B, T, HQ, V)
    grid = (B * HQ,)
    fused_recurrent_gsa_inference_kernel[grid](
        q=q,
        k=k,
        v=v,
        s=s,
        g=g,
        o=o,
        hk0=hk0,
        hv0=hv0,
        hkt=hkt,
        hvt=hvt,
        scale=scale,
        K=K,
        V=V,
        M=M,
        BK=BK,
        BV=BV,
        BM=triton.next_power_of_2(M),
        NG=NG,
        STATE_V_FIRST=state_v_first,
    )
    return o, (hkt, hvt)


def fused_recurrent_gsa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    scale: float = 1.,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    reverse: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor]]:
    if q.shape[2] != k.shape[2]:
        raise ValueError("GQA is only supported for single-token inference.")
    hk0, hv0 = (None, None) if initial_state is None else initial_state
    ok, hkt = fused_recurrent_fwd(
        q=q,
        k=k,
        v=s,
        gv=g,
        scale=scale,
        initial_state=hk0,
        output_final_state=output_final_state,
        reverse=reverse,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    qv = ok.softmax(-1, dtype=torch.float32)
    ov, hvt = fused_recurrent_fwd(
        q=qv,
        k=s,
        v=v,
        gk=g,
        scale=1.,
        initial_state=hv0,
        output_final_state=output_final_state,
        reverse=reverse,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return ok, hkt, qv, ov, hvt


def fused_recurrent_gsa_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    qv: torch.Tensor,
    hk0: torch.Tensor | None = None,
    hv0: torch.Tensor | None = None,
    ok: torch.Tensor | None = None,
    do: torch.Tensor | None = None,
    dhkt: torch.Tensor | None = None,
    dhvt: torch.Tensor | None = None,
    scale: float = 1.,
    reverse: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor]:
    dqv, dsv, dv, _, dgv, _, dhv0 = fused_recurrent_bwd(
        q=qv,
        k=s,
        v=v,
        gk=g,
        do=do,
        dht=dhvt,
        scale=1.,
        initial_state=hv0,
        reverse=reverse,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    dok = softmax_bwd(qv, dqv, dtype=torch.float32)
    dq, dk, dsk, _, _, dgk, dhk0 = fused_recurrent_bwd(
        q=q,
        k=k,
        v=s,
        gv=g,
        o=ok,
        do=dok,
        dht=dhkt,
        scale=scale,
        initial_state=hk0,
        reverse=reverse,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return dq, dk, dv, dsk.add_(dsv), dgk.add_(dgv), dhk0, dhv0


class FusedRecurrentGSAFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        s: torch.Tensor,
        g: torch.Tensor,
        scale: float | None = None,
        hk0: torch.Tensor | None = None,
        hv0: torch.Tensor | None = None,
        output_final_state: bool = False,
        reverse: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor]]:
        T = q.shape[1]
        # the decode kernel assumes one token per dense sequence and does not save tensors for backward.
        if T == 1 and not any(ctx.needs_input_grad) and cu_seqlens is None:
            o, (hkt, hvt) = fused_recurrent_gsa_inference(
                q=q,
                k=k,
                v=v,
                s=s,
                g=g,
                scale=scale,
                initial_state=(hk0, hv0),
                output_final_state=output_final_state,
                state_v_first=state_v_first,
            )
            return o, hkt, hvt
        ok, hkt, qv, ov, hvt = fused_recurrent_gsa_fwd(
            q=q,
            k=k,
            v=v,
            s=s,
            g=g,
            scale=scale,
            initial_state=(hk0, hv0),
            output_final_state=output_final_state,
            reverse=reverse,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
        )
        ctx.save_for_backward(q, k, v, s, g, qv, hk0, hv0, ok)
        ctx.scale = scale
        ctx.reverse = reverse
        ctx.cu_seqlens = cu_seqlens
        ctx.state_v_first = state_v_first
        return ov.to(q.dtype), hkt, hvt

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dhkt=None, dhvt=None):
        q, k, v, s, g, qv, hk0, hv0, ok = ctx.saved_tensors
        scale = ctx.scale
        reverse = ctx.reverse
        cu_seqlens = ctx.cu_seqlens
        state_v_first = ctx.state_v_first

        dq, dk, dv, ds, dg, dhk0, dhv0 = fused_recurrent_gsa_bwd(
            q=q,
            k=k,
            v=v,
            s=s,
            g=g,
            qv=qv,
            hk0=hk0,
            hv0=hv0,
            ok=ok,
            do=do,
            dhkt=dhkt,
            dhvt=dhvt,
            scale=scale,
            reverse=reverse,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
        )
        return dq.to(q), dk.to(k), dv.to(v), ds.to(s), dg.to(g), None, dhk0, dhv0, None, None, None, None


def fused_recurrent_gsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: tuple[torch.Tensor, ...] | None = None,
    output_final_state: bool = False,
    reverse: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    *,
    output_normalizer: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        s (torch.Tensor):
            slot representations of shape `[B, T, H, M]`.
        g (torch.Tensor):
            Forget gates of shape `[B, T, H, M]` applied along the slot dimension.
            If omitted, slots are cumulatively normalized as in ABC.
        scale (Optional[float]):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[Tuple[torch.Tensor, ...]]):
            Initial states of shape `[N, H, K, M]` and `[N, H, M, V]` for `N` input sequences,
            or `[N, H, M, K]` and `[N, H, V, M]` if `state_v_first=True`.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final states in the layout selected by `state_v_first`.
            Default: `False`.
        reverse (Optional[bool]):
            If `True`, process the state passing in reverse order. Default: `False`.
        state_v_first (bool, Optional):
            Store the recurrent states in V-first `[M, K]` and `[V, M]` layouts.
            Initial/final states and their gradients follow the selected layout. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        output_normalizer (bool):
            Append the FP32 slot log-normalizer of shape `[N, 1, H, M]`. Default: `False`.
            Requires forward traversal with `g=None` and `output_final_state=True`.
            Pass all three tensors as `initial_state` to continue normalization across calls.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (list):
            Final states of shape `[N, H, K, M]` and `[N, H, M, V]`,
            or `[N, H, M, K]` and `[N, H, V, M]` if `state_v_first=True`.
            Both entries are `None` if `output_final_state=False`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gsa import fused_recurrent_gsa
        # inputs with equal lengths
        >>> B, T, H, K, V, M = 4, 2048, 4, 512, 512, 64
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = torch.randn(B, T, H, K, device='cuda')
        >>> v = torch.randn(B, T, H, V, device='cuda')
        >>> s = torch.randn(B, T, H, M, device='cuda')
        >>> g = F.logsigmoid(torch.randn(B, T, H, M, device='cuda'))
        >>> h0 = (torch.randn(B, H, K, M, device='cuda'), torch.randn(B, H, M, V, device='cuda'))
        >>> o, (hk, hv) = fused_recurrent_gsa(
            q, k, v, s, g,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, s, g = map(lambda x: rearrange(x, 'b t h d -> 1 (b t) h d'), (q, k, v, s, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, (hk_var, hv_var) = fused_recurrent_gsa(
            q, k, v, s, g,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
        >>> assert o.allclose(o_var.view(o.shape))
        >>> assert hk.allclose(hk_var)
        >>> assert hv.allclose(hv_var)
    """
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state[0].shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state[0].shape[0]}.",
            )
    s, g, initial_state, z = prepare_gsa_gate(
        s, g, initial_state, output_final_state, output_normalizer, cu_seqlens, k.dtype, reverse=reverse,
    )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if initial_state is None:
        initial_state = (None, None)
    o, *final_state = FusedRecurrentGSAFunction.apply(
        q,
        k,
        v,
        s,
        g,
        scale,
        *initial_state,
        output_final_state,
        reverse,
        state_v_first,
        cu_seqlens,
    )
    if output_normalizer:
        final_state.append(z)
    return o, final_state
