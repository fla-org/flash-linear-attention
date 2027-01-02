# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# related files are modified and supported by the Moonshot AI Team

import warnings

import torch

from fla.backends import _DISPATCH_DISABLED, dispatch
from fla.modules.norm.l2norm import l2norm_fwd
from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
from fla.ops.cp import FLACPContext
from fla.ops.kda.chunk_bwd import chunk_kda_bwd
from fla.ops.kda.chunk_fwd import chunk_kda_fwd
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_indices_static
from fla.utils import IS_NPU, autocast_custom_bwd, autocast_custom_fwd, input_guard


class ChunkKDAFunction(torch.autograd.Function):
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
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        chunk_size: int = 64,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        cp_context: FLACPContext | None = None,
        use_graph: bool = False,
        max_num_seqs: int | None = None,
        activation_policy: str | None = None,
    ):
        original_q, original_k = q, k
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = fused_beta_sigmoid(x=beta_raw, scale=2.0 if allow_neg_eigval else 1.0)

        chunk_indices, chunk_offsets = None, None
        if cu_seqlens is not None:
            if use_graph:
                if max_num_seqs is None:
                    max_num_seqs = cu_seqlens.shape[0] - 1
                assert cu_seqlens.shape[0] - 1 == max_num_seqs, (
                    f"cu_seqlens must be padded with zero-length tail sequences to exactly "
                    f"max_num_seqs + 1 entries, got {cu_seqlens.shape[0] - 1} sequences "
                    f"with max_num_seqs={max_num_seqs}"
                )
                nt_max = (q.shape[1] + chunk_size - 1) // chunk_size + max_num_seqs - 1
                chunk_indices, chunk_offsets = prepare_chunk_indices_static(
                    cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size,
                    nt_max=nt_max,
                )
            else:
                chunk_indices = prepare_chunk_indices(
                    cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )

        g_input = g if use_gate_in_kernel else None

        (o, final_state, g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state) = chunk_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            A_log=A_log,
            dt_bias=dt_bias,
            use_gate_in_kernel=use_gate_in_kernel,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            chunk_size=chunk_size,
            cp_context=cp_context,
            packed_matrices=activation_policy == 'packed_matrices',
            use_graph=use_graph,
        )

        if return_intermediate_states:
            return o.type_as(q), final_state, h

        ctx.activation_policy = activation_policy
        if activation_policy is not None:
            # The CP entry belongs to this invocation. Rebuild per-token activations locally.
            q, k = original_q, original_k
            q_rstd = k_rstd = beta = g_cumsum = None
            g_input = g
            if activation_policy == 'qkv_gate_beta':
                Aqk = Akk = None
            elif activation_policy == 'packed_matrices':
                # One tensor owns both triangles, including under saved-tensor hooks.
                Akk = None
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            g_input,
            beta_raw,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
        )
        ctx.use_graph = use_graph
        ctx.chunk_size = chunk_size
        ctx.safe_gate = safe_gate
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.disable_recompute = disable_recompute
        ctx.cp_context = cp_context
        ctx.state_v_first = state_v_first
        ctx.g_dtype = g.dtype
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor):
        (q, q_rstd, k, k_rstd, v, g_cumsum, g_input, beta_raw, beta, A_log, dt_bias, Aqk, Akk,
         w, u, qg, kg, v_new, h,
         initial_state, cu_seqlens, chunk_indices, chunk_offsets) = (
            ctx.saved_tensors
        )

        if ctx.activation_policy is not None:
            if ctx.use_qk_l2norm_in_kernel:
                q, q_rstd = l2norm_fwd(q)
                k, k_rstd = l2norm_fwd(k)
            beta = beta_raw
            if ctx.use_beta_sigmoid_in_kernel:
                beta = fused_beta_sigmoid(x=beta_raw, scale=2.0 if ctx.allow_neg_eigval else 1.0)
        dq, dk, dv, db, dg, dh0, dA, dbias = chunk_kda_bwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            g=g_cumsum,
            g_org=g_input,
            A_log=A_log,
            dt_bias=dt_bias,
            q_rstd=q_rstd if ctx.use_qk_l2norm_in_kernel else None,
            k_rstd=k_rstd if ctx.use_qk_l2norm_in_kernel else None,
            w=w,
            u=u,
            qg=qg,
            kg=kg,
            v_new=v_new,
            h=h,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            safe_gate=ctx.safe_gate,
            lower_bound=ctx.lower_bound,
            disable_recompute=ctx.disable_recompute,
            state_v_first=ctx.state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            chunk_size=ctx.chunk_size,
            cp_context=ctx.cp_context,
            packed_matrices=ctx.activation_policy == 'packed_matrices',
            use_graph=ctx.use_graph,
            output_dtype=None if (ctx.use_qk_l2norm_in_kernel or ctx.use_graph or q.dtype != k.dtype) else q.dtype,
        )
        if ctx.use_beta_sigmoid_in_kernel:
            db = fused_beta_sigmoid_bwd(x=beta_raw, dy=db, scale=2.0 if ctx.allow_neg_eigval else 1.0)

        # graph scratch buffers may be reused before autograd accumulates these gradients.
        if dh0 is not None and ctx.use_graph:
            dh0 = dh0.clone()
        return (dq.to(q, copy=ctx.use_graph), dk.to(k, copy=ctx.use_graph), dv.to(v, copy=ctx.use_graph),
                dg.to(ctx.g_dtype), db.to(beta_raw), dA, dbias, None, dh0,
                None, None, None, None, None, None, None, None, None, None, None, None, None, None,
                None, None, None)


@torch.compiler.disable
@dispatch
def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    use_graph: bool = False,
    max_num_seqs: int | None = None,
    activation_policy: str | None = None,
    **kwargs,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            values of shape ``[B, T, HV, V]``.
            GVA (Grouped Value Attention) is applied if ``HV > H``, where ``HV`` must be divisible by ``H``.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape ``[B, T, HV, K]``.
            When ``use_gate_in_kernel=False`` (default), ``g`` should be the pre-computed decay value.
            When ``use_gate_in_kernel=True``, ``g`` is the raw input before gate activation;
            the kernel fuses ``-exp(A_log) * softplus(g + dt_bias)`` + chunk cumsum internally.
        beta (torch.Tensor):
            betas of shape ``[B, T, HV]``.
        scale (float, Optional):
            Scale factor for the KDA attention scores.
            If not provided, it will default to ``1 / sqrt(K)``. Default: ``None``.
        initial_state (torch.Tensor, Optional):
            Initial state of shape ``[N, HV, K, V]`` for ``N`` input sequences.
            For equal-length input sequences, ``N`` equals the batch size ``B``.
            Default: ``None``.
        output_final_state (bool, Optional):
            Whether to output the final state of shape ``[N, HV, K, V]``. Default: ``False``.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to apply L2norm to the q,k tensor internally. Default: ``False``.
        use_gate_in_kernel (bool, Optional):
            Whether to compute the log-space KDA decay internally.
            - If ``True``:
              The passed ``g`` acts as the raw input for ``-exp(A_log) * softplus(g + dt_bias.view(HV, K))``.
              ``A_log`` (shape ``[HV]``) and ``dt_bias`` (shape ``[HV * K]``) are optional.
              When ``A_log`` is ``None``, the decay scale is 1, equivalent to ``A_log=0``.
              When ``lower_bound`` is set, the gate is ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``.
            - If ``False``, ``g`` is expected to be the pre-computed decay value.
            Default: ``False``.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether to apply ``torch.sigmoid(beta)`` before launching the chunk kernel.
            - If ``True``, the passed ``beta`` acts as the raw beta logits.
            - If ``False``, ``beta`` is expected to already be in post-sigmoid space.
            Default: ``False``.
        allow_neg_eigval (bool, Optional):
            Whether to allow negative eigenvalues by scaling ``beta`` to ``[0, 2)``.
            Only takes effect together with ``use_beta_sigmoid_in_kernel=True``,
            in which case the kernel computes ``2 * sigmoid(beta)`` instead of ``sigmoid(beta)``.
            Default: ``False``.
        safe_gate (bool, Optional):
            Whether to enable M=16 TensorCore acceleration for bounded gates.
            With ``use_gate_in_kernel=True``, requires ``lower_bound`` and bounds gates to ``[lower_bound, 0)``.
            Otherwise, the caller must provide pre-computed bounded gates.
            Default: ``False``.
        lower_bound (float, Optional):
            Lower bound for the forget gate (in log space). When set together with ``safe_gate=True``,
            the gate uses ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``,
            replacing ``-exp(A_log) * softplus(g + dt_bias)`` and clamping the output to ``[lower_bound, 0)``.
            Recommended value: ``-5`` (i.e., per-step decay ``exp(-5) ≈ 0.0067``).
            Default: ``None``.
        disable_recompute (bool, Optional):
            Whether to disable gradient recomputation in the kernel. When ``True``,
            the kernel will save all intermediate activations for backward pass,
            which is beneficial for training small models at the cost of increased memory usage. Default: ``False``.
        activation_policy (str, Optional):
            Controls saved activations for contiguous Ascend CP training with BF16,
            equal query and value heads, 128-wide states and 64-token chunks.
            ``None`` preserves normal behavior. ``'qkv_gate_beta'`` saves the projected
            Q, K, V, gate and beta operands, any gate parameters, CP entry and
            indexing metadata. Backward reconstructs the local matrices.
            ``'matrices'`` also retains Aqk and Akk. ``'packed_matrices'`` retains the
            same information in one BF16 tensor of shape [1, T, H, 64], storing
            Aqk on and below the diagonal and transposed strict-lower Akk above it.
            All three require ``disable_recompute=False`` and rebuild WY and local states.
            Region-level checkpoint replay is controlled independently.
        return_intermediate_states (bool, Optional):
            Return the recurrent state entering each chunk as a third output.
            Requires ``torch.no_grad()`` or ``torch.inference_mode()``, and ``disable_recompute=False``;
            backward is unsupported. Default: ``False``.
        state_v_first (bool, Optional):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape ``[N+1]`` used for variable-length training,
            consistent with the FlashAttention API. Default: `None`.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape ``[N+1]`` used for variable-length training,
            consistent with the FlashAttention API. Default: `None`.
        cp_context (FLACPContext, Optional):
            Context parallel context for distributed training across multiple devices.
            When provided, ``initial_state`` and ``output_final_state`` are not supported,
            and ``cu_seqlens`` will be overridden by the context. Default: ``None``.
        use_graph (bool, Optional):
            Whether to build a fixed-shape varlen chunk list on-device for CUDA or NPU graph capture.
            Forward and backward can then be replayed after only the contents of ``cu_seqlens`` change. Requires:

            - Pad ``cu_seqlens`` with zero-length tail sequences to exactly ``max_num_seqs + 1`` entries;
              kernels return immediately on sentinel rows (segment id < 0),
              so output/gradient rows not covered by real tokens are left undefined on CUDA and zeroed on Ascend.
            - Shape ``initial_state`` and the incoming ``dht`` gradient (when used) as ``[max_num_seqs, ...]``.
            - Warm up the captured step eagerly so kernel autotuning runs outside the graph;
              with ``cp_context``, this also includes NCCL communicator setup.

            With ``cp_context``, the cross-rank state all-gathers are recorded into the graph. This additionally requires:

            - A graph-capturable (non-blocking) NCCL communicator;
              all ranks must capture and replay the same collectives in the same order.
            - A persistent padded ``cp_context.cu_seqlens`` buffer, refreshed in place before each replay.
            - Persistent int32 device scalars ``cp_context.pre_num_ranks_dev`` and ``post_num_ranks_dev``,
              refreshed in place before each replay.

            Ascend currently requires flattened variable-length inputs and does not support context parallelism in graph mode.
            ``disable_recompute=True`` is not supported. Default: ``False``.
        max_num_seqs (int, Optional):
            Static upper bound of the sequence count used together with ``use_graph``.
            Uses ``cu_seqlens.shape[0] - 1`` when omitted. Default: ``None``.

    Returns:
        - Normal mode (return_intermediate_states=False): A tuple (o, final_state)
            o (torch.Tensor):
                Outputs of shape ``[B, T, HV, V]``.
            final_state (torch.Tensor):
                Final state of shape ``[N, HV, K, V]`` if ``output_final_state=True`` else ``None``.
        - Inference mode (return_intermediate_states=True): A tuple (o, final_state, h)
            o (torch.Tensor):
                Outputs of shape ``[B, T, HV, V]``.
            final_state (torch.Tensor):
                Final state of shape ``[N, HV, K, V]`` if ``output_final_state=True`` else ``None``.
            h (torch.Tensor):
                Intermediate states of shape ``[B, NT, HV, K, V]``
                (or ``[B, NT, HV, V, K]`` if ``state_v_first=True``) and dtype ``k.dtype``.
                Each entry is the state before its chunk. Sequences start from their initial state or zero,
                or from the incoming cross-rank state with context parallelism.
                ``NT = ceil(T / chunk_size)``, where ``chunk_size`` defaults to 64.
                For variable-length inputs, ``B=1`` and ``NT`` is the sum of per-sequence chunk counts,
                with entries ordered by sequence and then chunk. The final state is returned separately.
                With ``use_graph=True``, ``NT`` is the static chunk capacity;
                only entries corresponding to actual chunks contain valid states.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.kda import chunk_kda
        # inputs with equal lengths (no GVA, HV == H)
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda')
        >>> g = torch.rand(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> h0 = torch.randn(B, H, K, V, dtype=torch.bfloat16, device='cuda')
        >>> A_log = torch.randn(H, dtype=torch.float32, device='cuda')
        >>> dt_bias = torch.randn(H * K, dtype=torch.float32, device='cuda')
        >>> o, ht = chunk_kda(
        ...     q=q,
        ...     k=k,
        ...     v=v,
        ...     g=g,
        ...     beta=beta,
        ...     initial_state=h0,
        ...     output_final_state=True,
        ...     use_qk_l2norm_in_kernel=True,
        ...     use_gate_in_kernel=True,
        ...     A_log=A_log,
        ...     dt_bias=dt_bias,
        ... )
        # GVA mode (HV > H)
        # 2x more value heads than qk heads
        >>> HV = 8
        >>> v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device='cuda')
        >>> g = torch.rand(B, T, HV, K, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, HV, dtype=torch.bfloat16, device='cuda')
        >>> h0 = torch.randn(B, HV, K, V, dtype=torch.bfloat16, device='cuda')
        >>> A_log = torch.randn(HV, dtype=torch.float32, device='cuda')
        >>> dt_bias = torch.randn(HV * K, dtype=torch.float32, device='cuda')
        >>> o, ht = chunk_kda(
        ...     q=q,
        ...     k=k,
        ...     v=v,
        ...     g=g,
        ...     beta=beta,
        ...     initial_state=h0,
        ...     output_final_state=True,
        ...     use_qk_l2norm_in_kernel=True,
        ...     use_gate_in_kernel=True,
        ...     A_log=A_log,
        ...     dt_bias=dt_bias,
        ... )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = chunk_kda(
        ...     q=q,
        ...     k=k,
        ...     v=v,
        ...     g=g,
        ...     beta=beta,
        ...     initial_state=h0,
        ...     output_final_state=True,
        ...     use_qk_l2norm_in_kernel=True,
        ...     use_gate_in_kernel=True,
        ...     cu_seqlens=cu_seqlens,
        ...     A_log=A_log,
        ...     dt_bias=dt_bias,
        ... )
    """
    if return_intermediate_states:
        assert not torch.is_grad_enabled(), "return_intermediate_states requires gradients to be disabled"
        assert disable_recompute is False, "return_intermediate_states must be used with disable_recompute=False"
    if 'transpose_state_layout' in kwargs:
        if state_v_first:
            raise ValueError("Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.")
        warnings.warn(
            "`transpose_state_layout` is deprecated and renamed to `state_v_first`.",
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop('transpose_state_layout')

    if use_graph and IS_NPU:
        if cp_context is not None:
            raise NotImplementedError("Ascend KDA graph mode does not currently support context parallelism.")
        if cu_seqlens is None:
            raise NotImplementedError("Ascend KDA graph mode currently requires flattened variable-length inputs.")

    if cp_context is not None:
        assert initial_state is None, "Initial state is not supported for CP"
        assert output_final_state is False, "Output final state is not supported for CP"
        assert cp_context.cu_seqlens is not None, "cu_seqlens is required for CP"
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
    if initial_state is not None:
        assert initial_state.dtype == torch.float32, "initial_state must be in float32."

    A_log, dt_bias = None, None
    if use_gate_in_kernel:
        A_log, dt_bias = kwargs.get("A_log"), kwargs.get("dt_bias")

    chunk_size = kwargs.pop("chunk_size", 64)
    if chunk_size not in (32, 64):
        raise ValueError(f"`chunk_size` must be either 32 or 64 for KDA, got {chunk_size}.")

    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError("`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.")
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")

    B, T, H, K, HV = *q.shape, v.shape[2]
    assert q.shape == k.shape, f"q and k must have the same shape, got q={q.shape} vs k={k.shape}"
    assert K <= 256, f"Currently we only support key headdim <=256 for KDA, got {K}."
    assert HV % H == 0, (
        f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by num_qk_heads (H={H}), "
        f"but got HV % H = {HV % H}"
    )
    assert g.shape == (B, T, HV, K), f"g must have shape [B, T, HV, K]={[B, T, HV, K]}, got {list(g.shape)}"
    assert beta.shape == (B, T, HV), f"beta must have shape [B, T, HV]={[B, T, HV]}, got {list(beta.shape)}"

    if scale is None:
        scale = K ** -0.5
    if activation_policy is not None:
        if activation_policy not in ('qkv_gate_beta', 'matrices', 'packed_matrices'):
            raise ValueError("activation_policy must be 'qkv_gate_beta', 'matrices', 'packed_matrices', or None.")
        if _DISPATCH_DISABLED:
            raise ValueError("The activation policy requires Triton-Ascend backend dispatch.")
        if disable_recompute or return_intermediate_states:
            raise ValueError("activation_policy requires operator recomputation without intermediate outputs.")
        if not (IS_NPU and q.device.type == 'npu' and cp_context is not None and cp_context.group is not None
                and cp_context.layout == 'contiguous' and not use_graph and chunk_size == 64
                and H == HV and K == v.shape[-1] == 128 and q.dtype == k.dtype == v.dtype == torch.bfloat16):
            raise ValueError("The activation policy requires contiguous Ascend CP with BF16 Hq=Hv, K=V=128 and BT=64.")
    return ChunkKDAFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        safe_gate,
        lower_bound,
        chunk_size,
        disable_recompute,
        return_intermediate_states,
        cp_context,
        use_graph,
        max_num_seqs,
        activation_policy,
    )
