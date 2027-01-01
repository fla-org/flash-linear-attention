# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""
Reference PyTorch implementations of the ParaTTT memory.

The memory of one head is a two-layer MLP whose weights are updated by one gradient step per token:

    f_W(k) = W2 phi(k),    phi(k) = proj(silu(W1 k + b1)),    proj(x) = x / max(1, |x|)

with W1 = W1_0 + dW1 and W2 = W2_0 + dW2.
`W1_0`, `b1` and `W2_0` are parameters ("slow" weights);
dW1 and dW2 are the recurrent state ("fast" weights), zero at the start of a sequence.
The parameter `gain` scales the read of dW1 in the pre-activation, W1_0 k + b1 + gain * dW1 k;
it does not enter the gradient step.

`naive_recurrent_parattt` evaluates the exact token-by-token recurrence.
`naive_picard_parattt` evaluates the parallel-in-time iteration with sequential scans,
which is the algorithm the chunkwise kernels implement; the exact recurrence is its fixed point.

Shapes: B batch, T tokens, H heads, K key dim, D hidden (feature) dim, V value dim.
States are stored transposed, as in the other delta-rule operators:
the readout state is [B, H, D, V] and the hidden states are [B, H, K, D].
"""

import torch
import torch.nn.functional as F

READOUT_MODES = ('centered', 'uncentered', 'zero')


def unit_ball_proj(h: torch.Tensor) -> torch.Tensor:
    r"""Project onto the unit ball: :math:`h / \max(1, \|h\|)`."""
    r = (h.square().sum(-1, keepdim=True) + 1e-24).sqrt()
    return h * (1.0 / r).clamp(max=1.0)


def hidden_grad(e: torch.Tensor, z: torch.Tensor, lr_readout: torch.Tensor) -> torch.Tensor:
    r"""
    Back-propagate the readout's feature gradient to the hidden pre-activation.
    The division by the readout learning rate clamps it at `1e-4`.

    Args:
        e (torch.Tensor):
            Feature gradient of shape `[..., D]`, scaled by the readout learning rate, as the readout scan returns it.
        z (torch.Tensor):
            Hidden pre-activation of shape `[..., D]`.
        lr_readout (torch.Tensor):
            Readout learning rate of shape `[...]`.

    Returns:
        dz (torch.Tensor):
            :math:`\partial \ell / \partial z` of shape `[..., D]`.
    """
    g = e / lr_readout.clamp(min=1e-4).unsqueeze(-1)
    # transposed Jacobian of the unit-ball projection: identity inside the ball, (I - h h^T / |h|^2) / |h| outside
    h = F.silu(z)
    r = (h.square().sum(-1, keepdim=True) + 1e-24).sqrt()
    h_hat = h / r
    g = torch.where(r >= 1.0, (g - h_hat * (h_hat * g).sum(-1, keepdim=True)) / r, g)
    s = torch.sigmoid(z)
    return g * s * (1.0 + z * (1.0 - s))


def _slow_readout(x: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    # x: [..., H, D], W2: [H, D, V]
    return torch.einsum('...hd,hdv->...hv', x, W2)


def recurrent_step_parattt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lr_readout: torch.Tensor,
    lr_hidden: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor | None,
    W2: torch.Tensor | None,
    gain: torch.Tensor | None,
    state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    readout: str = 'centered',
    update_hidden: bool = True,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    r"""
    One token of the exact recurrence: decay the fast weights,
    take one gradient step on :math:`\frac12\|f_W(k_t) - v_t\|^2` at the decayed weights,
    and read the query from the updated weights.

    Args:
        q (torch.Tensor):
            Queries of shape `[B, H, K]`, expected to be RMS-normalized.
        k (torch.Tensor):
            Keys of shape `[B, H, K]`, expected to be RMS-normalized.
        v (torch.Tensor):
            Values of shape `[B, H, V]`.
        g (torch.Tensor):
            Log decay of shape `[B, H]`, shared by both layers of the memory.
        lr_readout (torch.Tensor):
            Learning rate of the readout layer, of shape `[B, H]`.
        lr_hidden (torch.Tensor):
            Learning rate of the hidden layer, of shape `[B, H]`.
        W1 (torch.Tensor):
            Slow hidden weight of shape `[H, D, K]`.
        b1 (torch.Tensor, Optional):
            Slow hidden bias of shape `[H, D]`.
        W2 (torch.Tensor, Optional):
            Slow readout of shape `[H, D, V]`; `None` if and only if `readout='zero'`.
        gain (torch.Tensor, Optional):
            Gain of shape `[H]` on the fast part of the hidden pre-activation.
        state (tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
            `(S, M_k, M_q)`: the fast readout `S` of shape `[B, H, D, V]`,
            and two copies `M_k`, `M_q` of the fast hidden weights of shape `[B, H, K, D]`, read by keys and by queries.
            The copies coincide on the exact recurrence; after a prefill with a finite number of iterations they differ,
            and each is continued consistently (the query copy follows a delta rule anchored at the key copy's read).
        readout (str, Optional):
            `'centered'` (output :math:`dW_2\phi + W_{2,0}(\phi - \phi_0)`),
            `'uncentered'` (:math:`(dW_2 + W_{2,0})\phi`) or `'zero'` (:math:`dW_2\phi`). Default: `'centered'`.
        update_hidden (bool, Optional):
            If `False`, the hidden layer is not updated:
            the memory is a delta rule on the features of the slow hidden layer. Default: `True`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, H, V]`.
        state (tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
            The updated `(S, M_k, M_q)`.
    """
    assert readout in READOUT_MODES
    S, M_k, M_q = state
    D = W1.shape[-2]
    decay = g.exp()[..., None, None]
    n = k.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k_hat = k / n

    z0_k = torch.einsum('hdk,bhk->bhd', W1, k)
    z0_q = torch.einsum('hdk,bhk->bhd', W1, q)
    if b1 is not None:
        z0_k, z0_q = z0_k + b1, z0_q + b1
    kappa = 1.0 if gain is None else gain[None, :, None]

    # features of the key under the decayed hidden weights
    M_k = M_k * decay
    r_k = torch.einsum('bhkd,bhk->bhd', M_k, k_hat)
    z_k = z0_k + kappa * n * r_k
    phi_k = unit_ball_proj(F.silu(z_k))

    # readout: corrected value, the write u_t and the feature gradient e_t = -(S + W2) u_t
    S = S * decay
    if readout == 'centered':
        c_k = phi_k - unit_ball_proj(F.silu(z0_k))
    elif readout == 'uncentered':
        c_k = phi_k
    v_t = v if readout == 'zero' else v - _slow_readout(c_k, W2)
    u = lr_readout.unsqueeze(-1) * (v_t - torch.einsum('bhdv,bhd->bhv', S, phi_k))
    e = -torch.einsum('bhdv,bhv->bhd', S if readout == 'zero' else S + W2, u)

    # hidden layer: one gradient step, written with the full key (= n * k_hat)
    M_q = M_q * decay
    if update_hidden:
        p = -lr_hidden.unsqueeze(-1) * hidden_grad(e, z_k, lr_readout)
        w_k = n * p
        w_q = w_k + lr_hidden.clamp(max=1.0).unsqueeze(-1) * (r_k - torch.einsum('bhkd,bhk->bhd', M_q, k_hat))
        M_k = M_k + k_hat.unsqueeze(-1) * w_k.unsqueeze(-2)
        M_q = M_q + k_hat.unsqueeze(-1) * w_q.unsqueeze(-2)

    # features of the query under the updated hidden weights, read from the updated readout
    z_q = z0_q + kappa * torch.einsum('bhkd,bhk->bhd', M_q, q)
    phi_q = unit_ball_proj(F.silu(z_q))
    S = S + phi_k.unsqueeze(-1) * u.unsqueeze(-2)
    o = torch.einsum('bhdv,bhd->bhv', S, phi_q)
    if readout == 'centered':
        o = o + _slow_readout(phi_q - unit_ball_proj(F.silu(z0_q)), W2)
    elif readout == 'uncentered':
        o = o + _slow_readout(phi_q, W2)
    return o * D ** -0.5, (S, M_k, M_q)


def init_state_parattt(
    B: int,
    H: int,
    K: int,
    D: int,
    V: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The state `(S, M_k, M_q)` at the start of a sequence: zero fast weights."""
    return (
        torch.zeros(B, H, D, V, device=device, dtype=dtype),
        torch.zeros(B, H, K, D, device=device, dtype=dtype),
        torch.zeros(B, H, K, D, device=device, dtype=dtype),
    )


def naive_recurrent_parattt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lr_readout: torch.Tensor,
    lr_hidden: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor | None = None,
    W2: torch.Tensor | None = None,
    gain: torch.Tensor | None = None,
    readout: str = 'centered',
    update_hidden: bool = True,
    initial_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
):
    """
    The exact sequential recurrence of the ParaTTT memory, one gradient step per token.

    The arguments are those of `recurrent_step_parattt` with a time dimension:
    `q`, `k` of shape `[B, T, H, K]`, `v` of shape `[B, T, H, V]`, and `g`, `lr_readout`, `lr_hidden` of shape `[B, T, H]`.

    Args:
        initial_state (tuple[torch.Tensor, torch.Tensor, torch.Tensor], Optional):
            State `(S, M_k, M_q)` to start from. Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final state. Default: `False`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None):
            `(S, M_k, M_q)` if `output_final_state=True`, else `None`.
    """
    B, T, H, K = k.shape
    state = initial_state
    if state is None:
        state = init_state_parattt(B, H, K, W1.shape[-2], v.shape[-1], device=k.device, dtype=k.dtype)
    o = []
    for t in range(T):
        o_t, state = recurrent_step_parattt(
            q=q[:, t],
            k=k[:, t],
            v=v[:, t],
            g=g[:, t],
            lr_readout=lr_readout[:, t],
            lr_hidden=lr_hidden[:, t],
            W1=W1,
            b1=b1,
            W2=W2,
            gain=gain,
            state=state,
            readout=readout,
            update_hidden=update_hidden,
        )
        o.append(o_t)
    return torch.stack(o, 1), (state if output_final_state else None)


def naive_recurrent_delta_rule(q, k, v, g, beta, shifted: bool = False):
    r"""
    Gated delta rule :math:`M_t = \alpha_t M_{t-1} + \beta_t k_t (v_t - \alpha_t M_{t-1}^\top k_t)^\top`.

    The unshifted read is :math:`M_t^\top q_t`;
    the shifted read :math:`(\alpha_t M_{t-1})^\top q_t` excludes the token's own write.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[B, H, K, V]`.
    """
    B, T, H, K = k.shape
    M = k.new_zeros(B, H, K, v.shape[-1])
    o = []
    for t in range(T):
        M = M * g[:, t].exp()[..., None, None]
        if shifted:
            o.append(torch.einsum('bhkv,bhk->bhv', M, q[:, t]))
        u = beta[:, t].unsqueeze(-1) * (v[:, t] - torch.einsum('bhkv,bhk->bhv', M, k[:, t]))
        M = M + k[:, t].unsqueeze(-1) * u.unsqueeze(-2)
        if not shifted:
            o.append(torch.einsum('bhkv,bhk->bhv', M, q[:, t]))
    return torch.stack(o, 1), M


def naive_recurrent_kgrad(k, v, g, beta, readout_offset=None):
    r"""
    Feature gradient of the gated delta rule's per-token loss, scaled by the learning rate:

    .. math::
        e_t = \beta_t \, \partial_{k_t} \tfrac12 \|\bar S_{t-1}^\top k_t - v_t\|^2
            = -(\bar S_{t-1} + S_0)\, u_t,
        \qquad u_t = \beta_t (v_t - \bar S_{t-1}^\top k_t),

    where :math:`\bar S_{t-1} = \alpha_t S_{t-1}`.
    `readout_offset` :math:`S_0` (`[H, K, V]`) is a constant added to the weight through which the error is back-propagated.

    Returns:
        e (torch.Tensor):
            Gradients of shape `[B, T, H, K]`.
    """
    B, T, H, K = k.shape
    S = k.new_zeros(B, H, K, v.shape[-1])
    e = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        u = beta[:, t].unsqueeze(-1) * (v[:, t] - torch.einsum('bhkv,bhk->bhv', S, k[:, t]))
        e.append(-torch.einsum('bhkv,bhv->bhk', S if readout_offset is None else S + readout_offset, u))
        S = S + k[:, t].unsqueeze(-1) * u.unsqueeze(-2)
    return torch.stack(e, 1)


class DampedShiftedDeltaRuleFunction(torch.autograd.Function):
    r"""
    `naive_recurrent_delta_rule` with the shifted read, whose gradient with respect to the values is divided by
    :math:`\sqrt{1 + \lambda \|dv\|^2 / (\|do\|^2 + \epsilon)}`, with the norms over time for each sequence, head and channel.
    """

    @staticmethod
    def forward(ctx, q, k, v, g, beta, damping, eps):
        with torch.enable_grad():
            ctx.inputs = [x.detach().requires_grad_() for x in (q, k, v, g, beta)]
            ctx.outputs = naive_recurrent_delta_rule(*ctx.inputs, shifted=True)
        ctx.damping, ctx.eps = damping, eps
        return tuple(x.detach() for x in ctx.outputs)

    @staticmethod
    def backward(ctx, do, dht):
        dq, dk, dv, dg, db = torch.autograd.grad(ctx.outputs, ctx.inputs, (do, dht))
        dv = dv / torch.sqrt(1 + ctx.damping * dv.square().sum(1, keepdim=True) / (do.square().sum(1, keepdim=True) + ctx.eps))
        return dq, dk, dv, dg, db, None, None


def naive_picard_parattt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    lr_readout: torch.Tensor,
    lr_hidden: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor | None = None,
    W2: torch.Tensor | None = None,
    gain: torch.Tensor | None = None,
    num_iters: int = 2,
    damping: float = 0.8,
    readout: str = 'centered',
    output_final_state: bool = False,
    hidden_grad_damping: float | None = None,
    hidden_grad_damping_eps: float = 1e-12,
):
    r"""
    ParaTTT iteration with sequential scans.

    The estimate is one vector per token ("pseudo-label"):
    the value :math:`p_t = -\eta^{(1)}_t \partial\ell_t/\partial z_t` that the token writes to the hidden layer.
    Each iteration evaluates the hidden layer for all tokens from the current estimate (a shifted delta-rule scan),
    the readout and its feature gradient on the resulting features (`naive_recurrent_kgrad`),
    and back-propagates to obtain a new estimate, mixed in with `damping`.
    The final estimate gives the key features (shifted read) and the query features (unshifted read),
    which are passed through one delta rule of the readout.
    With `num_iters=0` the hidden layer is frozen.

    The hidden layer's fast weights follow a delta rule on unit keys whose target is anchored at the previous iteration's read,
    :math:`y_t = \tilde r_t + (\|k_t\| / \beta_t) p_t`;
    at the fixed point it reduces to the plain accumulation :math:`M_t = \alpha_t M_{t-1} + k_t p_t^\top`.

    `hidden_grad_damping` damps the gradient with respect to the values of the key-side hidden scans,
    see `DampedShiftedDeltaRuleFunction`; it does not change the outputs.
    The other arguments and the returns are those of `naive_recurrent_parattt` (without `initial_state`).
    """
    assert readout in READOUT_MODES
    B, T, H, K = k.shape
    D = W1.shape[-2]
    n = k.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k_hat = k / n
    beta = lr_hidden.clamp(max=1.0)
    kappa = 1.0 if gain is None else gain[None, None, :, None]

    z0_k = torch.einsum('hdk,bthk->bthd', W1, k)
    z0_q = torch.einsum('hdk,bthk->bthd', W1, q)
    if b1 is not None:
        z0_k, z0_q = z0_k + b1, z0_q + b1
    phi0_k = unit_ball_proj(F.silu(z0_k))

    def hidden_scan(p, r_prev, query, shifted):
        # a token with a zero learning rate writes nothing; the clamp keeps its target finite
        target = p * (n / beta.clamp(min=1e-12).unsqueeze(-1))
        if r_prev is not None:
            target = target + r_prev
        if shifted and hidden_grad_damping:
            # the damping is defined on the scan that reads with the unnormalized keys
            o, M = DampedShiftedDeltaRuleFunction.apply(
                n * query,
                k_hat,
                target,
                g,
                beta,
                hidden_grad_damping,
                hidden_grad_damping_eps,
            )
            return o / n, M
        return naive_recurrent_delta_rule(q=query, k=k_hat, v=target, g=g, beta=beta, shifted=shifted)

    def corrected_values(phi_k):
        if readout == 'centered':
            return v - _slow_readout(phi_k - phi0_k, W2)
        if readout == 'uncentered':
            return v - _slow_readout(phi_k, W2)
        return v

    p, r_prev = None, None
    for _ in range(num_iters):
        if p is None:
            z_k = z0_k
        else:
            r_prev, _ = hidden_scan(p, r_prev, k_hat, shifted=True)
            z_k = z0_k + kappa * n * r_prev
        phi_k = unit_ball_proj(F.silu(z_k))
        e = naive_recurrent_kgrad(k=phi_k, v=corrected_values(phi_k), g=g, beta=lr_readout, readout_offset=W2)
        p_new = -lr_hidden.unsqueeze(-1) * hidden_grad(e, z_k, lr_readout)
        p = damping * p_new if p is None else p + damping * (p_new - p)

    M_k = M_q = None
    if p is None:
        phi_k, phi_q = phi0_k, unit_ball_proj(F.silu(z0_q))
    else:
        r_prev, M_k = hidden_scan(p, r_prev, k_hat, shifted=True)
        phi_k = unit_ball_proj(F.silu(z0_k + kappa * n * r_prev))
        o_q, M_q = hidden_scan(p, r_prev, q, shifted=False)
        phi_q = unit_ball_proj(F.silu(z0_q + kappa * o_q))

    o, S = naive_recurrent_delta_rule(q=phi_q, k=phi_k, v=corrected_values(phi_k), g=g, beta=lr_readout)
    if readout == 'centered':
        o = o + _slow_readout(phi_q - unit_ball_proj(F.silu(z0_q)), W2)
    elif readout == 'uncentered':
        o = o + _slow_readout(phi_q, W2)
    o = o * D ** -0.5
    if not output_final_state:
        return o, None
    if M_k is None:
        M_k, M_q = k.new_zeros(B, H, K, D), k.new_zeros(B, H, K, D)
    return o, (S, M_k, M_q)
