# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import warnings

import torch
import triton

from fla.backends import dispatch
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
from fla.ops.cp import FLACPContext
from fla.ops.gated_delta_rule.chunk_bwd import chunk_gated_delta_rule_bwd
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_indices_static
from fla.utils import IS_NPU, autocast_custom_bwd, autocast_custom_fwd, input_guard


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        cp_context: FLACPContext | None = None,
        chunk_size: int = 64,
        return_intermediate_states: bool = False,
        disable_recompute: bool = False,
        use_graph: bool = False,
    ):
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = fused_beta_sigmoid(x=beta_raw, scale=2.0 if allow_neg_eigval else 1.0)

        chunk_offsets = None
        if use_graph and q.device.type == 'npu':
            from fla.ops.gated_delta_rule.backends.triton_ascend.graph import chunk_gated_delta_rule_graph_fwd

            nt_max = triton.cdiv(q.shape[1], chunk_size) + len(cu_seqlens) - 2
            chunk_indices, chunk_offsets = prepare_chunk_indices_static(
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                nt_max=nt_max,
            )
            g, o, A, final_state = chunk_gated_delta_rule_graph_fwd(
                q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens, chunk_indices, chunk_offsets,
            )
            g_input = None
            w = v_new = h = None
        else:
            if cu_seqlens is not None and use_graph:
                nt_max = triton.cdiv(q.shape[1], chunk_size) + len(cu_seqlens) - 2
                chunk_indices, chunk_offsets = prepare_chunk_indices_static(
                    cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size,
                    nt_max=nt_max,
                )
            elif cu_seqlens is not None and chunk_indices is None:
                chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            g, o, A, final_state, initial_state, g_input, h, w, v_new = chunk_gated_delta_rule_fwd(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                cp_context=cp_context,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
                chunk_size=chunk_size,
                return_intermediate_states=return_intermediate_states,
                disable_recompute=disable_recompute,
                use_graph=use_graph and cu_seqlens is not None,
            )
            if return_intermediate_states:
                return o.to(q.dtype), final_state, h
            if not disable_recompute:
                h = None
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta_raw,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices,
            g_input,
            A_log,
            dt_bias,
            w,
            v_new,
            h,
            chunk_offsets,
        )
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.cp_context = cp_context
        ctx.state_v_first = state_v_first
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_graph = use_graph
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor,
    ):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta_raw,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices,
            g_input,
            A_log,
            dt_bias,
            w,
            v_new,
            h,
            chunk_offsets,
        ) = ctx.saved_tensors
        if ctx.use_graph and q.device.type != 'npu':
            raise NotImplementedError('GDN graph mode supports the forward pass only.')
        if ctx.use_graph and torch.is_grad_enabled():
            raise RuntimeError("GDN graph execution supports first-order gradients only")
        dq, dk, dv, db, dg, dh0, dA_log, ddt_bias = chunk_gated_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            state_v_first=ctx.state_v_first,
            cu_seqlens=cu_seqlens,
            cp_context=ctx.cp_context,
            chunk_indices=chunk_indices,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            g_input=g_input,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=ctx.chunk_size,
            w=w,
            v_new=v_new,
            h=h,
            use_graph=ctx.use_graph,
            chunk_offsets=chunk_offsets,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        if ctx.use_beta_sigmoid_in_kernel:
            db = fused_beta_sigmoid_bwd(x=beta_raw, dy=db, scale=2.0 if ctx.allow_neg_eigval else 1.0)
        return (
            dq.to(q), dk.to(k), dv.to(v), dg.to(g), db.to(beta_raw),
            None, dh0, None, None, None, None, None, None, None, dA_log, ddt_bias,
            None, None, None, None, None, None, None,
        )


@torch.compiler.disable
@dispatch
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    return_intermediate_states: bool = False,
    disable_recompute: bool = False,
    use_graph: bool = False,
    max_num_seqs: int | None = None,
    **kwargs,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`.
            GVA (Grouped Value Attention) is applied if `HV > H`, where `HV` must be divisible by `H`.
        g (torch.Tensor):
            (forget) gating tensor of shape `[B, T, HV]`.
            When `use_gate_in_kernel=False` (default), `g` should be in log space (pre-computed decay).
            When `use_gate_in_kernel=True`, `g` is the raw input before gate activation;
            the kernel fuses `-exp(A_log) * softplus(g + dt_bias)` + chunk cumsum internally.
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        scale (float, Optional):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (torch.Tensor, Optional):
            Initial state of shape `[N, HV, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to output the final state of shape `[N, HV, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to apply L2norm to the q/k tensor internally. Default: `False`.
        use_gate_in_kernel (bool, Optional):
            Whether to compute the log-space GDN decay internally.
            When `True`, the passed `g` is the raw input, and `A_log` must be provided.
            The kernel fuses gate activation + chunk cumsum in a single pass.
            Default: `False`.
        A_log (torch.Tensor, Optional):
            Decay parameter of shape `[HV]`. Required when `use_gate_in_kernel=True`.
        dt_bias (torch.Tensor, Optional):
            Bias added to `g` before activation, of shape `[HV]`.
            Only used when `use_gate_in_kernel=True`.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether to apply `torch.sigmoid(beta)` before launching the chunk kernel.
            - If `True`, the passed `beta` acts as the raw beta logits.
            - If `False`, `beta` is expected to already be in post-sigmoid space.
            Default: `False`.
        allow_neg_eigval (bool, Optional):
            Whether to allow negative eigenvalues by scaling `beta` to `[0, 2)`.
            Only takes effect together with `use_beta_sigmoid_in_kernel=True`, in which case
            the kernel computes `2 * sigmoid(beta)` instead of `sigmoid(beta)`. Default: `False`.
        state_v_first (bool, Optional):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        chunk_indices (torch.LongTensor, Optional):
            Pre-computed chunk indices for variable-length inputs.
            If provided, they are used directly instead of being computed from `cu_seqlens`. Default: `None`.
        cp_context (FLACPContext, Optional):
            Context parallel context for distributed training across multiple devices.
            When provided, `initial_state` and `output_final_state` are not supported,
            and `cu_seqlens` will be overridden by the context. Default: `None`.
        return_intermediate_states (bool, Optional):
            Return the recurrent state entering each chunk as a third output.
            Requires `torch.no_grad()` or `torch.inference_mode()`, and `disable_recompute=False`;
            backward is unsupported. Default: `False`.
        disable_recompute (bool, Optional):
            Whether to disable gradient recomputation in the kernel. When `True`,
            the kernel will save all intermediate activations for backward pass,
            which is beneficial for training small models at the cost of increased memory usage.
            Only the Triton path recomputes; fused backends such as FlashQLA ignore it. Default: `False`.
        use_graph (bool, Optional):
            On NPU, opt into fixed-capacity packed forward and first-order backward graph replay.
            Requires contiguous fp16/bf16 q/k/v, fp32 log-space g, post-sigmoid beta, equal head counts,
            K=V in {64, 128}, chunk_size=64, and device cu_seqlens. Shapes and addresses must stay fixed
            during replay; offsets and tensor values may change. Offsets must start at zero, be nondecreasing,
            and end at most at T. Empty sequences preserve initial state and propagate final-state gradients
            to h0; inactive output tokens and token gradients are zero. Fused gates, normalization, GVA, CP,
            and higher-order gradients are unsupported. Complete each forward/backward pair before replaying
            the same graph again; captured outputs are reused by subsequent replays, so clone them to retain
            a snapshot.
            On other backends, build a fixed-shape varlen chunk list on-device for caller-managed forward
            graph capture (without `cp_context` or `chunk_indices`). Pad `cu_seqlens` with zero-length tail
            sequences to `max_num_seqs + 1` entries, shape `initial_state` as `[max_num_seqs, ...]`, and warm
            up eagerly before capture; output rows past `cu_seqlens[-1]` are undefined and backward is
            unsupported. Default: `False`.
        max_num_seqs (int, Optional):
            Static upper bound of the sequence count used together with `use_graph`.
            Uses `cu_seqlens.shape[0] - 1` when omitted. Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.
        h (torch.Tensor):
            Returned only when `return_intermediate_states=True`, with shape `[B, NT, HV, K, V]`
            (or `[B, NT, HV, V, K]` if `state_v_first=True`) and dtype `k.dtype`.
            Each entry is the state before its chunk. Sequences start from their initial state or zero,
            or from the incoming cross-rank state with context parallelism.
            `NT = ceil(T / chunk_size)`, where `chunk_size` defaults to 64.
            For variable-length inputs, `B=1` and `NT` is the sum of per-sequence chunk counts,
            with entries ordered by sequence and then chunk. The final state is returned separately.
            With `use_graph=True`, `NT` is the static chunk capacity;
            only entries corresponding to actual chunks contain valid states.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, HV, K, V = 4, 2048, 4, 8, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, HV, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, HV, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    if return_intermediate_states:
        if use_graph:
            raise ValueError("use_graph=True does not support return_intermediate_states")
        assert not torch.is_grad_enabled(), 'return_intermediate_states requires gradients to be disabled'
        assert disable_recompute is False, 'return_intermediate_states must be used with disable_recompute=False'
    if 'transpose_state_layout' in kwargs:
        if state_v_first:
            raise ValueError('Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.')
        warnings.warn(
            '`transpose_state_layout` is deprecated and renamed to `state_v_first`.',
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop('transpose_state_layout')

    if beta.shape != v.shape[:3]:
        raise ValueError(f"beta must have shape [B, T, HV]={list(v.shape[:3])}, got {list(beta.shape)}.")

    if use_graph:
        if IS_NPU or q.device.type == 'cpu':
            from fla.ops.gated_delta_rule.graph import _validate_graph_inputs

            _validate_graph_inputs(
                q, k, v, g, beta, scale, initial_state, cu_seqlens,
                dict(
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                    allow_neg_eigval=allow_neg_eigval,
                    state_v_first=state_v_first,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    chunk_indices=chunk_indices,
                    cp_context=cp_context,
                    disable_recompute=disable_recompute,
                    **kwargs,
                ),
            )
            if not isinstance(output_final_state, bool):
                raise ValueError("graph output_final_state must be a Python bool")
        elif cp_context is not None or chunk_indices is not None:
            raise NotImplementedError(
                'GDN graph mode is not supported with context parallelism or with precomputed chunk_indices.',
            )

    # Validate head dimensions
    if q.shape[2] != k.shape[2]:
        raise ValueError(
            f"q and k must have the same number of heads, "
            f"but got q.shape[2]={q.shape[2]} and k.shape[2]={k.shape[2]}"
        )
    H, HV = q.shape[2], v.shape[2]
    if HV % H != 0:
        raise ValueError(
            f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by "
            f"num_heads (H={H}), but got HV % H = {HV % H}"
        )

    if 'head_first' in kwargs:
        raise DeprecationWarning(
            'head_first has been removed. Inputs must be in `[B, T, H, ...]` format.',
        )

    chunk_size = kwargs.pop('chunk_size', 64)
    if chunk_size not in (16, 32, 64):
        raise ValueError(f"`chunk_size` must be 16, 32, or 64 for Gated Delta Rule, got {chunk_size}.")

    if cp_context is not None:
        assert initial_state is None, 'Initial state is not supported for CP'
        assert output_final_state is False, 'Output final state is not supported for CP'
        assert cp_context.cu_seqlens is not None, 'cu_seqlens is required for CP'
        cu_seqlens = cp_context.cu_seqlens
        if cp_context.cu_seqlens_cpu is not None:
            cu_seqlens_cpu = cp_context.cu_seqlens_cpu

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
        if use_graph and max_num_seqs is not None and len(cu_seqlens) - 1 != max_num_seqs:
            raise ValueError(
                f"cu_seqlens must be padded with zero-length tail sequences to max_num_seqs + 1 entries, "
                f"got {len(cu_seqlens) - 1} sequences with max_num_seqs={max_num_seqs}.",
            )
    use_gate_in_kernel = kwargs.get('use_gate_in_kernel', False)
    A_log = kwargs.get('A_log')
    dt_bias = kwargs.get('dt_bias')
    if use_gate_in_kernel:
        assert A_log is not None, 'A_log must be provided when use_gate_in_kernel=True.'
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError('`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.')

    if scale is None:
        scale = k.shape[-1] ** -0.5
    return ChunkGatedDeltaRuleFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        A_log,
        dt_bias,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        cp_context,
        chunk_size,
        return_intermediate_states,
        disable_recompute,
        use_graph,
    )


chunk_gdn = chunk_gated_delta_rule
