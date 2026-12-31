# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils.op import exp, unflatten_program_id
from fla.ops.utils.softplus import softplus
from fla.utils import assert_inference_only, input_guard


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_GATE_IN_KERNEL': lambda args: args['A_log'] is not None,
    'HAS_DT_BIAS': lambda args: args['dt_bias'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_gated_delta_product_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    cu_seqlens,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    USE_G: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    ALLOW_NEG_EIGVAL: tl.constexpr,
):
    i_v, i_hv, i_n = unflatten_program_id(tl.cdiv(V, BV), HV)
    i_nh = i_n * HV + i_hv
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
    bos_h = bos * NUM_HOUSEHOLDER

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos_h * H + i_h) * K + o_k
    p_v = v + (bos_h * HV + i_hv) * V + o_v
    if USE_G:
        p_g = g + bos * HV + i_hv
    if IS_BETA_HEADWISE:
        p_beta = beta + bos_h * HV + i_hv
    else:
        p_beta = beta + (bos_h * HV + i_hv) * V + o_v
    p_o = o + (bos * HV + i_hv) * V + o_v

    m_k = o_k < K
    m_v = o_v < V
    if STATE_V_FIRST:
        m_h = m_v[:, None] & m_k[None, :]
        b_h = tl.zeros([BV, BK], dtype=tl.float32)
    else:
        m_h = m_k[:, None] & m_v[None, :]
        b_h = tl.zeros([BK, BV], dtype=tl.float32)

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0 = h0 + i_nh * K * V + o_v[:, None] * K + o_k[None, :]
        else:
            p_h0 = h0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_h += tl.load(p_h0, mask=m_h, other=0).to(tl.float32)

    if USE_G and USE_GATE_IN_KERNEL:
        b_neg_A = -exp(tl.load(A_log + i_hv).to(tl.float32))
        if HAS_DT_BIAS:
            b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)

    for _ in tl.range(0, T):
        if USE_G:
            b_g = tl.load(p_g).to(tl.float32)
            if USE_GATE_IN_KERNEL:
                if HAS_DT_BIAS:
                    b_g = b_g + b_dt_bias
                b_g = b_neg_A * softplus(b_g)
            b_h *= exp(b_g)
            p_g += HV

        for _ in tl.static_range(NUM_HOUSEHOLDER):
            b_k = tl.load(p_k, mask=m_k, other=0).to(tl.float32)
            b_v = tl.load(p_v, mask=m_v, other=0).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            if IS_BETA_HEADWISE:
                b_beta = tl.load(p_beta).to(tl.float32)
            else:
                b_beta = tl.load(p_beta, mask=m_v, other=0).to(tl.float32)
            if APPLY_BETA_SIGMOID:
                b_beta = tl.sigmoid(b_beta)
                if ALLOW_NEG_EIGVAL:
                    b_beta = b_beta * 2

            if STATE_V_FIRST:
                b_v = b_beta * (b_v - tl.sum(b_h * b_k[None, :], 1))
                b_h += b_v[:, None] * b_k[None, :]
            else:
                b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
                b_h += b_k[:, None] * b_v

            p_k += H * K
            p_v += HV * V
            p_beta += HV * (1 if IS_BETA_HEADWISE else V)

        b_q = tl.load(p_q, mask=m_k, other=0).to(tl.float32)
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_q = b_q * scale
        if STATE_V_FIRST:
            b_o = tl.sum(b_h * b_q[None, :], 1)
        else:
            b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_v)

        p_q += H * K
        p_o += HV * V

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + i_nh * K * V + o_v[:, None] * K + o_k[None, :]
        else:
            p_ht = ht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=m_h)


def fused_recurrent_gated_delta_product_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    num_householder: int = 1,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    if scale is None:
        scale = K ** -0.5
    if beta is None:
        beta = torch.ones_like(v[..., 0])
    BK = triton.next_power_of_2(K)
    BV = min(8, triton.next_power_of_2(V))
    NV = triton.cdiv(V, BV)

    if out is None:
        o = v.new_empty(B, T, HV, V)
    else:
        assert_inference_only(q, k, v, g, beta, initial_state)
        assert out.shape == (B, T, HV, V)
        assert out.is_contiguous()
        o = out
    if inplace_final_state:
        assert_inference_only(q, k, v, g, beta, initial_state)
        assert initial_state is not None, 'inplace_final_state=True requires an initial_state'
        assert initial_state.is_contiguous()
        # each program loads its slice of h0 before storing the same slice of ht, so they can alias
        final_state = initial_state
    elif output_final_state:
        if state_v_first:
            final_state = q.new_empty(N, HV, V, K, dtype=torch.float32)
        else:
            final_state = q.new_empty(N, HV, K, V, dtype=torch.float32)
    else:
        final_state = None

    grid = (NV * HV * N,)
    fused_recurrent_gated_delta_product_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        NUM_HOUSEHOLDER=num_householder,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_BETA_HEADWISE=beta.ndim != v.ndim,
        STATE_V_FIRST=state_v_first,
        APPLY_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
        ALLOW_NEG_EIGVAL=allow_neg_eigval,
        num_warps=1,
        num_stages=3,
    )
    return o, final_state


class FusedRecurrentGatedDeltaProductFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        scale: float | None = None,
        num_householder: int = 1,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
    ):
        o, final_state = fused_recurrent_gated_delta_product_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            num_householder=num_householder,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
        )
        return o, final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht):
        raise NotImplementedError(
            'Backward pass is not implemented for fused_recurrent_gated_delta_product; '
            'use chunk_gated_delta_product for training.',
        )


def fused_recurrent_gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    num_householder: int = 1,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    r"""
    Forward-only fused recurrent Triton kernel for Gated Delta Product inference.
    Backward is not supported (`NotImplementedError`); use `chunk_gated_delta_product` for training.

    Args:
        q (torch.Tensor):
            Queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            Keys of shape `[B, T * num_householder, H, K]`.
        v (torch.Tensor):
            Values of shape `[B, T * num_householder, HV, V]`.
            GVA (Grouped Value Attention) is applied when `HV > H`, where `HV` must be divisible by `H`.
        g (torch.Tensor, Optional):
            Forget gate tensor of shape `[B, T, HV]`. Default: `None`.
            When `use_gate_in_kernel=False`, `g` is expected in log space.
            When `use_gate_in_kernel=True`, `g` is the raw pre-activation input and the kernel computes
            `-exp(A_log) * softplus(g + dt_bias)` per token.
        beta (torch.Tensor, Optional):
            Betas of shape `[B, T * num_householder, HV]` or `[B, T * num_householder, HV, V]`.
            Uses all-ones when `None`. Default: `None`.
        num_householder (int, Optional):
            Number of Householder transformations applied per token. Default: 1.
        scale (float, Optional):
            Scale factor for the queries (`1 / sqrt(K)` when `None`). Default: `None`.
        initial_state (torch.Tensor, Optional):
            Initial state of shape `[N, HV, K, V]` (or `[N, HV, V, K]` when `state_v_first=True`) for `N` sequences.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final recurrent state. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to apply L2 normalization to `q` and `k` inside the kernel. Default: `False`.
        use_gate_in_kernel (bool, Optional):
            Whether to fuse `-exp(A_log) * softplus(g + dt_bias)` inside the kernel. Default: `False`.
        A_log (torch.Tensor, Optional):
            Log decay parameter of shape `[HV]`. Required when `use_gate_in_kernel=True`. Default: `None`.
        dt_bias (torch.Tensor, Optional):
            Bias added to `g` before softplus, of shape `[HV]`. Only used when `use_gate_in_kernel=True`. Default: `None`.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether to apply `sigmoid` to `beta` inside the kernel. Default: `False`.
        allow_neg_eigval (bool, Optional):
            Whether to scale `sigmoid(beta)` by 2 inside the kernel. Requires `use_beta_sigmoid_in_kernel=True`.
            Default: `False`.
        state_v_first (bool, Optional):
            Store the recurrent state in `[V, K]` layout instead of `[K, V]`. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N + 1]` in token units for variable-length sequences (`B == 1`).
            Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor | None):
            Final state of shape `[N, HV, K, V]` (or `[N, HV, V, K]` if `state_v_first=True`) when
            `output_final_state=True`, else `None`.
    """
    if num_householder < 1:
        raise ValueError(f'`num_householder` must be >= 1, got {num_householder}.')
    if q.ndim != 4:
        raise ValueError(f'Expected 4D `q` of shape `[B, T, H, K]`, got {tuple(q.shape)}.')
    if v.ndim != 4:
        raise ValueError(f'Expected 4D `v` of shape `[B, T * num_householder, HV, V]`, got {tuple(v.shape)}.')

    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if k.shape != (B, T * num_householder, H, K):
        raise ValueError(f'Expected `k` of shape {(B, T * num_householder, H, K)}, got {tuple(k.shape)}.')
    if v.shape[:2] != (B, T * num_householder):
        raise ValueError(f'Expected `v` of shape {(B, T * num_householder, HV, V)}, got {tuple(v.shape)}.')
    if HV % H != 0:
        raise ValueError(
            f'For GVA, num_v_heads (HV={HV}) must be evenly divisible by '
            f'num_heads (H={H}), but got HV % H = {HV % H}.',
        )
    if g is not None and g.shape != (B, T, HV):
        raise ValueError(f'Expected `g` of shape {(B, T, HV)}, got {tuple(g.shape)}.')
    if beta is None:
        beta = torch.ones_like(v[..., 0])
    elif beta.shape not in ((B, T * num_householder, HV), (B, T * num_householder, HV, V)):
        raise ValueError(
            f'Expected `beta` of shape {(B, T * num_householder, HV)} or {(B, T * num_householder, HV, V)}, '
            f'got {tuple(beta.shape)}.',
        )

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f'The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. '
                f'Please flatten variable-length inputs before processing.',
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f'The number of initial states is expected to be equal to the number of input sequences, '
                f'i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.',
            )
    if initial_state is not None:
        N = B if cu_seqlens is None else len(cu_seqlens) - 1
        expected_state_shape = (N, HV, V, K) if state_v_first else (N, HV, K, V)
        if initial_state.shape != expected_state_shape:
            raise ValueError(
                f'Expected `initial_state` of shape {expected_state_shape}, got {tuple(initial_state.shape)}.',
            )

    if scale is None:
        scale = K ** -0.5
    if use_gate_in_kernel:
        if A_log is None:
            raise ValueError('`A_log` must be provided when `use_gate_in_kernel=True`.')
        if g is None:
            raise ValueError('`g` (raw pre-activation) must be provided when `use_gate_in_kernel=True`.')
    else:
        A_log = None
        dt_bias = None
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError('`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.')

    o, final_state = FusedRecurrentGatedDeltaProductFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        num_householder,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        state_v_first,
        cu_seqlens,
    )
    return o, final_state


fused_recurrent_gdp = fused_recurrent_gated_delta_product
