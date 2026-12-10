# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.cp import FLACPContext
from fla.ops.gated_delta_product.chunk_bwd import chunk_gated_delta_product_bwd
from fla.ops.gated_delta_product.chunk_fwd import chunk_gated_delta_product_fwd
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


class ChunkGatedDeltaProductFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None,
        beta: torch.Tensor,
        scale: float,
        num_householder: int,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        cp_context: FLACPContext | None = None,
    ):
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        else:
            q_rstd, k_rstd = None, None

        chunk_indices = None
        chunk_indices_dp = None
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens=cu_seqlens,
                chunk_size=64,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
            cu_seqlens_cpu_dp = cu_seqlens_cpu * num_householder if cu_seqlens_cpu is not None else None
            chunk_indices_dp = prepare_chunk_indices(
                cu_seqlens=cu_seqlens * num_householder,
                chunk_size=64,
                cu_seqlens_cpu=cu_seqlens_cpu_dp,
            )

        g, g_interleaved, o, A, final_state, initial_state = chunk_gated_delta_product_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            output_final_state=output_final_state,
            num_householder=num_householder,
            chunk_indices=chunk_indices,
            chunk_indices_dp=chunk_indices_dp,
            cp_context=cp_context,
        )
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_interleaved,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices_dp,
        )
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.num_householder = num_householder
        ctx.cp_context = cp_context
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor | None,
    ):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices_dp,
        ) = ctx.saved_tensors
        dq, dk, dv, db, dg, dh0 = chunk_gated_delta_product_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            scale=ctx.scale,
            num_householder=ctx.num_householder,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices_dp=chunk_indices_dp,
            cp_context=ctx.cp_context,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        return dq.to(q), dk.to(k), dv.to(v), dg, db.to(beta), None, None, dh0, None, None, None, None, None


@torch.compiler.disable
def chunk_gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    num_householder: int,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T * num_householder, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T * num_householder, H, V]`.
        g (torch.Tensor, Optional):
            (forget) gating tensor (in log space!) of shape `[B, T, H]`.
        beta (torch.Tensor):
            betas of shape `[B, T * num_householder, H]`.
        num_householder (int):
            Number of Householder transformations to apply per token.
        scale (float, Optional):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (torch.Tensor, Optional):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to apply qk L2 normalization within the kernel. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API. Default: `None`.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            CPU mirror of `cu_seqlens` of shape `[N+1]`. Default: `None`.
        cp_context (FLACPContext, Optional):
            Context parallel context for distributed training across multiple devices.
            When provided, `g` is required, `initial_state` and `output_final_state`
            are not supported, and `cu_seqlens` will be overridden by the context.
            Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_product import chunk_gated_delta_product
        # inputs with equal lengths (num_householder=2)
        >>> B, T, H, K, V, n = 4, 2048, 4, 128, 128, 2
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T * n, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T * n, H, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T * n, H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_product(
        ...     q=q,
        ...     k=k,
        ...     v=v,
        ...     g=g,
        ...     beta=beta,
        ...     num_householder=n,
        ...     initial_state=h0,
        ...     output_final_state=True,
        ... )
    """
    assert q.dtype != torch.float32, 'ChunkGatedDeltaProductFunction does not support float32. Please use bfloat16.'
    B, T, H, K, V = *q.shape, v.shape[-1]
    assert k.shape == (B, T * num_householder, H, K)
    assert v.shape == (B, T * num_householder, H, V)
    assert beta.shape == (B, T * num_householder, H)
    if g is not None:
        assert g.shape == (B, T, H)

    if cp_context is not None:
        assert g is not None, 'Non-gated GDP is not supported for CP'
        assert initial_state is None, 'Initial state is not supported for CP'
        assert output_final_state is False, 'Output final state is not supported for CP'
        assert cp_context.cu_seqlens is not None, 'cu_seqlens is required for CP'
        cu_seqlens = cp_context.cu_seqlens
        if cp_context.cu_seqlens_cpu is not None:
            cu_seqlens_cpu = cp_context.cu_seqlens_cpu

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f'The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`.'
                f'Please flatten variable-length inputs before processing.',
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f'The number of initial states is expected to be equal to the number of input sequences, '
                f'i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.',
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    o, final_state = ChunkGatedDeltaProductFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        num_householder,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        cu_seqlens_cpu,
        cp_context,
    )
    return o, final_state
