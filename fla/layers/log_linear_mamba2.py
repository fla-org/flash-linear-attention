# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange
from transformers.activations import ACT2FN
from transformers.utils import logging

from fla.layers.mamba2 import apply_mask_to_padding_states, causal_conv1d_fn, causal_conv1d_update, is_fast_path_available
from fla.layers.utils import get_layer_cache, get_unpad_indices_and_cu, index_first_axis, pad_input, update_layer_cache
from fla.modules.norm.layernorm_gated import RMSNormGated, rmsnorm_fn
from fla.ops.log_linear_attn.chunk import LogLinearAttentionState, chunk_log_linear_attn

if TYPE_CHECKING:
    from fla.models.cache_utils import Cache

logger = logging.get_logger(__name__)


def ceil_log(x: int, b: int) -> int:
    return math.ceil(math.log(x, b))


def get_num_levels(length: int, base: int) -> int:
    return ceil_log(length, base) + 1


MAX_SEQUENCE_LENGTH = 2048 * 8
LAMBDA_LEVEL_BASE = 2
MAX_NUM_LEVELS = get_num_levels(length=MAX_SEQUENCE_LENGTH, base=LAMBDA_LEVEL_BASE)


def hmamba_chunk_scan_combined(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dl: torch.Tensor,
    L: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: LogLinearAttentionState | None = None,
    seq_idx: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    attention_mask: torch.Tensor | None = None,
):
    if seq_idx is not None:
        raise NotImplementedError
    if dt_softplus is not True:
        raise NotImplementedError
    if tuple(dt_limit) != (0.0, float("inf")):
        raise NotImplementedError
    if chunk_size != 64:
        raise NotImplementedError
    if not B.shape == C.shape:
        raise ValueError("B and C must have the same shape")

    squeeze_seqlen = x.dim() == 3
    if squeeze_seqlen:
        x = rearrange(x, "b h p -> b 1 h p")
        dt = rearrange(dt, "b h -> b 1 h")
        B = rearrange(B, "b g n -> b 1 g n")
        C = rearrange(C, "b g n -> b 1 g n")
        dl = rearrange(dl, "b h ell -> b 1 h ell")
        if z is not None:
            z = rearrange(z, "b h p -> b 1 h p")

    if D is not None:
        if D.dim() == 1:
            D = rearrange(D, "h -> 1 1 h 1")
            D_residual = x * D
        elif D.dim() == 2:
            if D.shape != x.shape[-2:]:
                raise ValueError("2D D must have shape (nheads, headdim)")
            D_residual = x * rearrange(D, "h p -> 1 1 h p")
        else:
            raise ValueError("D must be 1D or 2D")

    if dt_bias is not None:
        dt = dt + rearrange(dt_bias, "h -> 1 1 h")
    if dt_softplus:
        dt = torch.nn.functional.softplus(dt)
    if dt_limit != (0.0, float("inf")):
        dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1])
    x = (x * rearrange(dt, "b l h -> b l h 1")).to(x.dtype)
    A = rearrange(A, "h -> 1 1 h") * dt

    L = torch.nn.functional.softplus(rearrange(L, "h ell -> 1 1 h ell") * dl).to(L.dtype)

    batch_size, seq_len = x.shape[:2]
    indices = None
    packed_decode = (
        squeeze_seqlen and batch_size > 1 and initial_states is not None
        and not torch.equal(initial_states.offsets[1:], initial_states.offsets[:-1])
    )
    if packed_decode:
        # Dense decoding requires a shared offset. Each sequence here appends one token.
        C, B, x, A, L = (t.transpose(0, 1) for t in (C, B, x, A, L))
        cu_seqlens = torch.arange(batch_size + 1, dtype=torch.int32, device=x.device)
    elif attention_mask is not None and attention_mask.shape == (batch_size, seq_len):
        valid_indices, cu = get_unpad_indices_and_cu(attention_mask)
        if valid_indices.numel() == 0:
            return x * 0, None
        if valid_indices.numel() < batch_size * seq_len:
            # The binary hierarchy uses token positions, so zeroing padding alone shifts the levels.
            indices, cu_seqlens = valid_indices, cu
            C, B, x, A, L = (index_first_axis(t.flatten(0, 1), indices).unsqueeze(0) for t in (C, B, x, A, L))

    y, state = chunk_log_linear_attn(
        q=C,
        k=B,
        v=x,
        g=A,
        level_scales=L,
        initial_state=initial_states,
        output_final_state=return_final_states,
        cu_seqlens=cu_seqlens,
        scale=1.0,
    )

    if packed_decode:
        y = y.transpose(0, 1)
    elif indices is not None:
        y = pad_input(y.squeeze(0), indices, batch_size, seq_len)
    if D is not None:
        y = y + D_residual
    if z is not None:
        if z.shape != y.shape:
            raise ValueError("z must match x shape")
        y = y * torch.nn.functional.silu(z)
    if squeeze_seqlen:
        y = rearrange(y, "b 1 h p -> b h p")

    return y, state


def hmamba_split_conv1d_scan_combined(
    zxbcdtdl: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv1d_bias: torch.Tensor,
    dt_bias: torch.Tensor,
    A: torch.Tensor,
    L: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    activation: str = "silu",
    rmsnorm_weight: torch.Tensor | None = None,
    rmsnorm_eps: float = 1e-6,
    outproj_weight: torch.Tensor | None = None,
    outproj_bias: torch.Tensor | None = None,
    headdim: int | None = None,
    ngroups: int = 1,
    norm_before_gate: bool = True,
    conv1d_fn=None,
    conv_backend: str = "cuda",
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Argument:
        zxbcdtdl: (batch, seqlen, 2 * dim + 2 * ngroups * dstate + nheads) where dim == nheads * headdim
        conv1d_weight: (dim + 2 * ngroups * dstate, width)
        conv1d_bias: (dim + 2 * ngroups * dstate,)
        dt_bias: (nheads,)
        A: (nheads)
        L: (nheads, nlevels)
        D: (nheads, headdim) or (nheads,)
        initial_states: (batch, nheads, headdim, dstate)
        seq_idx: (batch, seqlen), int32
        rmsnorm_weight: (dim,)
        outproj_weight: (out_dim, dim)
        outproj_bias: (out_dim,)
        headdim: if D is 1D, headdim must be passed in
        norm_before_gate: if True, we do RMSNorm(x) * F.silu(z). If False, we do RMSNorm(x * F.silu(z))
        attention_mask: padding mask with shape (batch, seqlen)
    Return:
        out: (batch, seqlen, dim)
    """
    if initial_states is not None:
        raise NotImplementedError
    if seq_idx is not None:
        raise NotImplementedError
    if dt_limit != (0.0, float("inf")):
        raise NotImplementedError
    if return_final_states is not False:
        raise NotImplementedError
    if activation not in ["silu", "swish"]:
        raise NotImplementedError

    batch, seqlen, _ = zxbcdtdl.shape
    dlambda = L.shape[-1]
    if D.dim() == 1:
        nheads = D.shape[0]
        if headdim is None:
            raise ValueError
    elif D.dim() == 2:
        nheads, d_headdim = D.shape
        if headdim is None:
            headdim = d_headdim
        elif headdim != d_headdim:
            raise ValueError("headdim must match D.shape[1] when D is 2D")
    else:
        raise ValueError("D must be 1D or 2D")
    dim = nheads * headdim
    dstate = (zxbcdtdl.shape[-1] - 2 * dim - nheads - nheads * dlambda) // ngroups // 2

    if nheads % ngroups != 0:
        raise ValueError
    if zxbcdtdl.shape != (
        batch,
        seqlen,
        2 * dim + 2 * ngroups * dstate + nheads + nheads * dlambda,
    ):
        raise ValueError
    if dt_bias.shape != (nheads,):
        raise ValueError
    if A.shape != (nheads,):
        raise ValueError
    if L.shape != (nheads, dlambda):
        raise ValueError
    if D.dim() == 1 and D.shape != (nheads,):
        raise ValueError
    if D.dim() == 2 and D.shape != (nheads, headdim):
        raise ValueError
    zxBCdtl_splits = [dim, dim + 2 * ngroups * dstate, nheads, nheads * dlambda]
    xBC_splits = [dim, ngroups * dstate, ngroups * dstate]
    z, xBC, dt, dl = torch.split(zxbcdtdl, zxBCdtl_splits, dim=-1)
    xBC = apply_mask_to_padding_states(xBC, attention_mask)
    _conv_fn = conv1d_fn if conv1d_fn is not None else causal_conv1d_fn
    if conv_backend == 'triton':
        xBC, _ = _conv_fn(
            x=xBC,
            weight=conv1d_weight,
            bias=conv1d_bias,
            activation=activation,
            seq_idx=seq_idx,
        )
    else:
        xBC = rearrange(
            _conv_fn(
                x=rearrange(xBC, "b s d -> b d s"),
                weight=conv1d_weight,
                bias=conv1d_bias,
                activation=activation,
                seq_idx=seq_idx,
            ),
            "b d s -> b s d",
        )
    xBC = apply_mask_to_padding_states(xBC, attention_mask)
    x, B, C = torch.split(xBC, xBC_splits, dim=-1)
    x = rearrange(x, "b l (h p) -> b l h p", h=nheads, p=headdim)
    B = rearrange(B, "b l (g n) -> b l g n", g=ngroups, n=dstate)
    C = rearrange(C, "b l (g n) -> b l g n", g=ngroups, n=dstate)
    dl = rearrange(dl, "b l (h ell) -> b l h ell", h=nheads, ell=dlambda)
    y, _ = hmamba_chunk_scan_combined(
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        dl=dl,
        L=L,
        chunk_size=chunk_size,
        D=D,
        z=rearrange(z, "b l (h p) -> b l h p", h=nheads, p=headdim) if rmsnorm_weight is None else None,
        dt_bias=dt_bias,
        dt_softplus=True,
        seq_idx=seq_idx,
        attention_mask=attention_mask,
        dt_limit=dt_limit,
        return_final_states=return_final_states,
    )

    y = rearrange(y, "b l h p -> b l (h p)")
    if rmsnorm_weight is not None:
        y = rmsnorm_fn(
            x=y,
            weight=rmsnorm_weight,
            bias=None,
            z=z,
            eps=rmsnorm_eps,
            group_size=dim // ngroups,
            norm_before_gate=norm_before_gate,
        )
    out = torch.nn.functional.linear(y, outproj_weight, outproj_bias)
    return out


class LogLinearMamba2(nn.Module):
    """
    Compute ∆, A, B, C, and D the state space parameters and compute the `contextualized_states`.
    A, D are input independent (see Mamba paper [1] Section 3.5.2 "Interpretation of A" for why A isn't selective)
    ∆, B, C are input-dependent (this is a key difference between Mamba and the linear time invariant S4,
    and is why Mamba is called **selective** state spaces)
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int = 64,
        hidden_size: int = 2048,
        state_size: int = 128,
        expand: int = 2,
        n_groups: int = 1,
        conv_kernel: int = 4,
        conv_init: float | None = None,
        use_conv_bias: bool = False,
        hidden_act: str = "silu",
        rmsnorm: bool = True,
        D_has_hdim: bool = False,
        norm_before_gate: bool = False,
        chunk_size: int = 64,
        dt_limit: tuple[float, float] = (0.0, float("inf")),
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        use_bias: bool = True,
        norm_eps: float = 1e-5,
        layer_idx: int = None,
        backend: str = "cuda",
    ):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.ssm_state_size = state_size
        self.conv_kernel_size = conv_kernel
        self.conv_init = conv_init
        self.intermediate_size = int(expand * self.hidden_size)
        self.layer_idx = layer_idx
        self.use_conv_bias = use_conv_bias
        self.activation = hidden_act
        self.act = ACT2FN[hidden_act]

        self.layer_norm_epsilon = norm_eps
        self.rmsnorm = rmsnorm
        self.D_has_hdim = D_has_hdim
        self.norm_before_gate = norm_before_gate

        self.n_groups = n_groups
        self.head_dim = head_dim
        self.chunk_size = chunk_size

        self.dt_limit = dt_limit
        if tuple(dt_limit) != (0.0, float("inf")):
            raise NotImplementedError("Non-default `dt_limit` is not implemented for `LogLinearMamba2` yet.")
        self.dt_min = dt_min
        self.dt_max = dt_max

        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=use_conv_bias,
            kernel_size=conv_kernel,
            groups=self.conv_dim,
            padding=conv_kernel - 1,
        )
        if self.conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)

        self.num_lambda_dims = MAX_NUM_LEVELS
        self.lambda_level_module = None

        # projection of the input hidden states
        projection_size = (
            self.intermediate_size
            + self.conv_dim
            + self.num_heads * (self.num_lambda_dims + 1)
        )
        self.in_proj = nn.Linear(
            self.hidden_size,
            projection_size,
            bias=use_bias,
        )
        # selective projection used to make dt, B and C input-dependent

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        dt = torch.exp(
            torch.rand(self.num_heads) * (
                math.log(self.dt_max) - math.log(self.dt_min)
            ) + math.log(self.dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # S4D real initialization. These are not discretized!
        # The core is to load them, compute the discrete states, then write the updated state. Keeps the memory bounded
        A = torch.arange(1, self.num_heads + 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        self.lambda_mode = "positive"
        L = torch.ones(self.num_heads, self.num_lambda_dims)
        self.L = nn.Parameter(L)
        self.L._no_weight_decay = True

        self.norm = None
        if self.rmsnorm:
            self.norm = RMSNormGated(
                self.intermediate_size,
                eps=self.layer_norm_epsilon,
                norm_before_gate=self.norm_before_gate,
                group_size=self.intermediate_size // self.n_groups,
            )
        self.D = nn.Parameter(
            torch.ones(self.intermediate_size if self.D_has_hdim else self.num_heads),
        )
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=use_bias,
        )
        self.use_bias = use_bias

        if not is_fast_path_available:
            logger.warning_once(
                "The fast path is not available because one of "
                "`(selective_state_update, causal_conv1d_fn, causal_conv1d_update)` is None. "
                "Falling back to the naive implementation. "
                "To install follow https://github.com/state-spaces/mamba/#installation and"
                "https://github.com/Dao-AILab/causal-conv1d",
            )
        import os
        backend = os.environ.get('FLA_CONV_BACKEND', backend)
        assert backend in ['cuda', 'triton'], f"Unsupported backend: {backend}"
        if backend == 'cuda' and causal_conv1d_fn is None:
            logger.warning_once(
                "The CUDA backend is not available because `causal_conv1d` is None. "
                "Falling back to the Triton backend. "
                "To install follow https://github.com/Dao-AILab/causal-conv1d",
            )
            backend = 'triton'
        if backend == 'triton':
            from fla.modules.causal_conv1d import causal_conv1d as causal_conv1d_triton
            from fla.modules.causal_conv1d import causal_conv1d_update as causal_conv1d_update_triton
            self.causal_conv1d_fn = causal_conv1d_triton
            self.causal_conv1d_update = causal_conv1d_update_triton
            logger.warning(
                "LogLinearMamba2 does not recommend using Triton's conv1d backend, "
                "as it is untested and may contain bugs.",
            )
        else:
            self.causal_conv1d_fn = causal_conv1d_fn
            self.causal_conv1d_update = causal_conv1d_update
        self.backend = backend

    def _get_D(self) -> torch.Tensor:
        if self.D_has_hdim:
            return rearrange(self.D, "(h p) -> h p", p=self.head_dim)
        return self.D

    def cuda_kernels_forward(
        self,
        hidden_states: torch.Tensor,
        last_state: dict | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
    ):
        if self.activation not in ["silu", "swish"]:
            raise ValueError

        # 1. Gated MLP's linear projection
        # Only apply padding mask during prefill (last_state is None).
        # During decode, attention_mask has shape (B, accumulated_len) which
        # mismatches hidden_states (B, 1, D).
        hidden_states = apply_mask_to_padding_states(
            hidden_states=hidden_states,
            attention_mask=attention_mask if last_state is None else None,
        )
        projected_states = self.in_proj(hidden_states)

        # Set up dimensions for reshapes later
        batch_size, seq_len, _ = hidden_states.shape
        groups_time_state_size = self.n_groups * self.ssm_state_size
        d_mlp = (
            projected_states.shape[-1]
            - 2 * self.intermediate_size
            - 2 * self.n_groups * self.ssm_state_size
            - self.num_heads * (self.num_lambda_dims + 1)
        ) // 2
        if d_mlp != 0:
            raise ValueError

        # Single step calculations via cache
        if last_state is not None:
            if hidden_states.shape[1] != 1:
                raise ValueError("LogLinearMamba2 cached decoding only supports a single new token per step.")

            gate, xBC, dt, dl = torch.split(
                projected_states.squeeze(1),
                [
                    self.intermediate_size,
                    self.conv_dim,
                    self.num_heads,
                    self.num_heads * self.num_lambda_dims,
                ],
                dim=-1,
            )

            # 2. Convolution sequence transformation
            conv_state = last_state['conv_state']
            conv_weight = rearrange(self.conv1d.weight, "d 1 w -> d w")
            if self.backend == 'triton':
                xBC, conv_state = self.causal_conv1d_update(
                    x=xBC,
                    cache=conv_state,
                    weight=conv_weight,
                    bias=self.conv1d.bias,
                    activation=self.activation,
                )
            else:
                xBC = self.causal_conv1d_update(
                    xBC,
                    conv_state,
                    conv_weight,
                    self.conv1d.bias,
                    self.activation,
                )

            x, B, C = torch.split(
                xBC,
                [
                    self.intermediate_size,
                    groups_time_state_size,
                    groups_time_state_size,
                ],
                dim=-1,
            )

            # 3. SSM transformation
            A = -torch.exp(self.A_log.float())  # (nheads,)
            B = rearrange(
                B,
                "b (g n) -> b g n",
                b=batch_size,
                g=self.n_groups,
                n=self.ssm_state_size,
            )
            C = rearrange(
                C,
                "b (g n) -> b g n",
                b=batch_size,
                g=self.n_groups,
                n=self.ssm_state_size,
            )
            x_reshaped = rearrange(
                x,
                "b (h p) -> b h p",
                b=batch_size,
                h=self.num_heads,
                p=self.head_dim,
            )
            dl_reshaped = rearrange(
                dl,
                "b (h ell) -> b h ell",
                b=batch_size,
                h=self.num_heads,
                ell=self.num_lambda_dims,
            )
            y, hssm_state = hmamba_chunk_scan_combined(
                x_reshaped,
                dt=dt,
                A=A,
                B=B,
                C=C,
                dl=dl_reshaped,
                L=self.L,
                chunk_size=self.chunk_size,
                D=self._get_D(),
                z=None,
                dt_bias=self.dt_bias,
                dt_softplus=True,
                initial_states=last_state['recurrent_state'],
                return_final_states=True,
            )
            y = rearrange(
                y,
                "b h p -> b (h p)",
                b=batch_size,
                h=self.num_heads,
                p=self.head_dim,
            )
            if self.rmsnorm:
                y = self.norm(y, gate)
            else:
                y = y * self.act(gate)

            # 4. Final linear projection
            out = self.out_proj(y)[:, None, ...]
            return out, conv_state, hssm_state

        # Fused calculations or step by step if no initialized cache is found
        else:
            A = -torch.exp(
                self.A_log.float(),
            )  # (num_heads) or (intermediate_size, state_size)
            dt_limit_kwargs = (
                {}
                if self.dt_limit == (0.0, float("inf"))
                else {"dt_limit": self.dt_limit}
            )

            # 2-4. Fused kernel for conv1d, SSM, and the final projection
            if self.training and not use_cache:
                out = torch.utils.checkpoint.checkpoint(
                    hmamba_split_conv1d_scan_combined,
                    use_reentrant=False,
                    # function arguments
                    zxbcdtdl=projected_states,
                    conv1d_weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    conv1d_bias=self.conv1d.bias,
                    dt_bias=self.dt_bias,
                    A=A,
                    L=self.L,
                    D=self._get_D(),
                    chunk_size=self.chunk_size,
                    conv1d_fn=self.causal_conv1d_fn,
                    conv_backend=self.backend,
                    seq_idx=None,  # was seq_idx
                    activation=self.activation,
                    rmsnorm_weight=self.norm.weight if self.rmsnorm else None,
                    rmsnorm_eps=self.norm.eps if self.rmsnorm else 1e-6,
                    outproj_weight=self.out_proj.weight,
                    outproj_bias=self.out_proj.bias,
                    headdim=None if self.D_has_hdim else self.head_dim,
                    ngroups=self.n_groups,
                    norm_before_gate=self.norm_before_gate,
                    return_final_states=False,
                    attention_mask=attention_mask,
                    **dt_limit_kwargs,
                )
                return out, None, None

            else:
                gate, xBC, dt, dl = torch.split(
                    projected_states,
                    [
                        self.intermediate_size,
                        self.conv_dim,
                        self.num_heads,
                        self.num_heads * self.num_lambda_dims,
                    ],
                    dim=-1,
                )

                # 2. Convolution sequence transformation
                # Init cache
                masked_xBC = apply_mask_to_padding_states(xBC, attention_mask)
                new_conv_state = None
                if use_cache:
                    xBC_t = rearrange(masked_xBC, "b l d -> b d l")
                    new_conv_state = torch.nn.functional.pad(
                        xBC_t,
                        (self.conv_kernel_size - xBC_t.shape[-1], 0),
                    )

                if self.backend == 'cuda':
                    xBC = self.causal_conv1d_fn(
                        x=masked_xBC.transpose(1, 2),
                        weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                        bias=self.conv1d.bias,
                        activation=self.activation,
                    ).transpose(1, 2)
                elif self.backend == 'triton':
                    xBC, _ = self.causal_conv1d_fn(
                        x=masked_xBC,
                        weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                        bias=self.conv1d.bias,
                        activation=self.activation,
                    )
                else:
                    raise ValueError(f"Unsupported backend: {self.backend}")

                xBC = apply_mask_to_padding_states(
                    hidden_states=xBC,
                    attention_mask=attention_mask,
                )

                x, B, C = torch.split(
                    xBC,
                    [
                        self.intermediate_size,
                        groups_time_state_size,
                        groups_time_state_size,
                    ],
                    dim=-1,
                )

                # 3. SSM transformation
                y, hssm_state = hmamba_chunk_scan_combined(
                    rearrange(
                        x,
                        "b l (h p) -> b l h p",
                        b=batch_size,
                        l=seq_len,
                        p=self.head_dim,
                    ),
                    dt=dt,
                    A=A,
                    B=rearrange(
                        B,
                        "b l (g n) -> b l g n",
                        b=batch_size,
                        l=seq_len,
                        g=self.n_groups,
                    ),
                    C=rearrange(
                        C,
                        "b l (g n) -> b l g n",
                        b=batch_size,
                        l=seq_len,
                        g=self.n_groups,
                    ),
                    dl=rearrange(
                        dl,
                        "b l (h ell) -> b l h ell",
                        b=batch_size,
                        h=self.num_heads,
                        ell=self.num_lambda_dims,
                    ),
                    L=self.L,
                    chunk_size=self.chunk_size,
                    D=self._get_D(),
                    z=None if self.rmsnorm else rearrange(gate, "b l (h p) -> b l h p", h=self.num_heads, p=self.head_dim),
                    seq_idx=None,
                    attention_mask=attention_mask,
                    return_final_states=True,
                    dt_bias=self.dt_bias,
                    dt_softplus=True,
                    **dt_limit_kwargs,
                )

                y = rearrange(
                    y,
                    "b l h p -> b l (h p)",
                    b=batch_size,
                    l=seq_len,
                    h=self.num_heads,
                    p=self.head_dim,
                )
                # Multiply "gate" branch and apply extra normalization layer
                if self.rmsnorm:
                    y = self.norm(y, gate)

                # 4. Final linear projection
                out = self.out_proj(y)

                return out, new_conv_state, hssm_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        last_state = get_layer_cache(self, past_key_values)

        if "cuda" in self.in_proj.weight.device.type:
            output, conv_state, hssm_state = self.cuda_kernels_forward(
                hidden_states, last_state, use_cache, attention_mask
            )
        else:
            raise NotImplementedError

        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=hssm_state,
            conv_state=conv_state,
            offset=hidden_states.shape[1],
        )

        return output, None, past_key_values
