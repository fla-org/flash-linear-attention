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
import torch.nn.functional as F
from einops import rearrange

from fla.ops.delta_softmax import parallel_delta_softmax_attn

if TYPE_CHECKING:
    from fla.models.cache_utils import Cache


def _stiefel_polar_project(weight: torch.Tensor, iters: int = 5) -> torch.Tensor:
    with torch.amp.autocast(device_type=weight.device.type, enabled=False):
        wf = weight.float()
        gram0 = torch.matmul(wf, wf.transpose(-1, -2))
        gershgorin_max = gram0.abs().sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        x = wf / torch.sqrt(gershgorin_max)
        for _ in range(iters):
            gram = torch.matmul(x, x.transpose(-1, -2))
            x = 1.5 * x - 0.5 * torch.matmul(gram, x)
    return x.to(dtype=weight.dtype)


def _rectified_write_gate(raw_gamma: torch.Tensor, gamma_floor: float = 0.15) -> torch.Tensor:
    sig = torch.sigmoid(raw_gamma)
    if gamma_floor <= 0.0:
        return sig
    return ((sig - float(gamma_floor)) / (1.0 - float(gamma_floor))).clamp(0.0, 1.0)


def _linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        dt = torch.promote_types(x.dtype, weight.dtype)
        return F.linear(x.to(dt), weight.to(dt)).float()


class DeltaSoftmaxAttention(nn.Module):
    """
    Delta-Softmax Attention layer with key-selective spherical-cap erasure and page-aligned state contraction.

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 2048.
        num_heads (int, Optional):
            The number of query heads. Default: 32.
        num_kv_heads (int, Optional):
            The number of key/value heads. If `None`, equals `num_heads`. Default: `None`.
        head_dim (int, Optional):
            Per-head dimension. If `None`, uses `hidden_size // num_heads`. Default: `None`.
        erase_dim (int, Optional):
            Spherical-cap erasure subspace dimension. Default: 64.
        block_size (int, Optional):
            Page granularity for page-aligned survival accumulation. Default: 16.
        init_margin (float, Optional):
            Initial cosine threshold for the spherical-cap kernel. Default: 0.27.
        min_margin (float, Optional):
            Lower bound on per-head cosine threshold. Default: 0.24.
        gamma_floor (float, Optional):
            Rectified write-gate floor ensuring exact zero write susceptibility below floor. Default: 0.15.
        init_write_bias (float, Optional):
            Initial bias of the write susceptibility gate. Default: 1.5.
        init_erase_scale (float, Optional):
            Initial positive scale factor on the erase rate. Default: 4.0.
        init_beta_bias (float, Optional):
            Initial bias of the erase rate gate. Default: -4.5.
        evict_eps (float, Optional):
            Optional hard page-eviction threshold in `(0, 1)`. Default: `None`.
        stiefel_erase_proj (bool, Optional):
            Whether to project per-head erase weights onto the Stiefel manifold. Default: `True`.
        use_key_salience (bool, Optional):
            Whether to apply learned key salience weights when pooling page erase keys. Default: `True`.
        erase_bias_max_norm (float, Optional):
            Maximum L2 norm for per-head erase projection biases. Default: 0.35.
        qkv_bias (bool, Optional):
            Whether to include bias in QKV linear projections. Default: `False`.
        qk_norm (bool, Optional):
            Whether to apply FP32 RMSNorm to queries and keys. Default: `True`.
        use_output_gate (bool, Optional):
            Whether to apply a sigmoid output gate before `o_proj`. Default: `False`.
        layer_idx (int, Optional):
            The index of the layer. Default: `None`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 32,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        erase_dim: int = 64,
        block_size: int = 16,
        init_margin: float = 0.27,
        min_margin: float = 0.24,
        gamma_floor: float = 0.15,
        init_write_bias: float = 1.5,
        init_erase_scale: float = 4.0,
        init_beta_bias: float = -4.5,
        evict_eps: float | None = None,
        stiefel_erase_proj: bool = True,
        use_key_salience: bool = True,
        erase_bias_max_norm: float = 0.35,
        qkv_bias: bool = False,
        qk_norm: bool = True,
        use_output_gate: bool = False,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_heads if num_kv_heads is None else num_kv_heads)
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads}).")
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = int(self.hidden_size // self.num_heads if head_dim is None else head_dim)
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.erase_dim = int(erase_dim)
        self.block_size = int(block_size)
        if self.erase_dim < 1:
            raise ValueError(f"erase_dim must be >= 1, got {self.erase_dim}.")
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}.")
        if evict_eps is not None and not (0.0 < float(evict_eps) < 1.0):
            raise ValueError(f"evict_eps must be None or in (0, 1), got {evict_eps}.")
        self.min_margin = float(min_margin)
        self.gamma_floor = float(gamma_floor)
        self.evict_eps = evict_eps
        self.stiefel_erase_proj = bool(stiefel_erase_proj)
        self.use_key_salience = bool(use_key_salience)
        self.erase_bias_max_norm = float(erase_bias_max_norm)
        self.qk_norm = bool(qk_norm)
        self.use_output_gate = bool(use_output_gate)
        self.layer_idx = layer_idx
        self._eval_proj_cache: (
            tuple[tuple[int, int, int, int, torch.device, torch.dtype], torch.Tensor, torch.Tensor] | None
        ) = None
        self._register_load_state_dict_pre_hook(lambda *_: setattr(self, "_eval_proj_cache", None))

        self.q_proj = nn.Linear(self.hidden_size, self.q_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=qkv_bias)
        if self.use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.q_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, self.hidden_size, bias=False)

        if self.qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6, dtype=torch.float32)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6, dtype=torch.float32)

        proj_dim = self.num_kv_heads * self.erase_dim
        self.w_q_erase = nn.Linear(self.hidden_size, proj_dim, bias=self.stiefel_erase_proj)
        self.w_k_erase = nn.Linear(self.hidden_size, proj_dim, bias=self.stiefel_erase_proj)
        self.erase_gate = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)
        self.write_gate = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)
        self.salience_gate = (
            nn.Linear(self.hidden_size, self.num_kv_heads, bias=False) if self.use_key_salience else None
        )

        span = max(1e-6, 1.0 - self.min_margin)
        prob = min(max((float(init_margin) - self.min_margin) / span, 1e-6), 1.0 - 1e-6)
        raw_m = math.log(prob / (1.0 - prob))
        self.raw_margin = nn.Parameter(torch.full((self.num_kv_heads,), raw_m, dtype=torch.float32))
        self.erase_bias = nn.Parameter(torch.full((1, 1, self.num_kv_heads), float(init_beta_bias), dtype=torch.float32))
        self.write_bias = nn.Parameter(torch.full((1, 1, self.num_kv_heads), float(init_write_bias), dtype=torch.float32))
        self.log_erase_scale = nn.Parameter(
            torch.full((1, 1, self.num_kv_heads), math.log(max(1e-6, float(init_erase_scale))), dtype=torch.float32)
        )
        self.salience_bias = (
            nn.Parameter(torch.zeros((1, 1, self.num_kv_heads), dtype=torch.float32))
            if self.use_key_salience
            else None
        )
        self.register_buffer(
            "adaptive_min_margin",
            torch.full((self.num_kv_heads,), self.min_margin, dtype=torch.float32),
            persistent=True,
        )

    def train(self, mode: bool = True) -> DeltaSoftmaxAttention:
        self._eval_proj_cache = None
        return super().train(mode)

    def _apply(self, fn):
        self._eval_proj_cache = None
        return super()._apply(fn)

    def _effective_erase_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.stiefel_erase_proj:
            return self.w_q_erase.weight, self.w_k_erase.weight
        use_cache = not self.training and not torch.is_grad_enabled()
        wq_p, wk_p = self.w_q_erase.weight, self.w_k_erase.weight
        key = (wq_p.data_ptr(), wq_p._version, wk_p.data_ptr(), wk_p._version, wq_p.device, wq_p.dtype)
        if use_cache and self._eval_proj_cache is not None and self._eval_proj_cache[0] == key:
            return self._eval_proj_cache[1], self._eval_proj_cache[2]
        h_kv, d_e, d_h = self.num_kv_heads, self.erase_dim, self.hidden_size
        wq_3d = wq_p.view(h_kv, d_e, d_h)
        wk_3d = wk_p.view(h_kv, d_e, d_h)
        q_ortho, k_ortho = _stiefel_polar_project(torch.cat([wq_3d, wk_3d], dim=0), iters=5).chunk(2, dim=0)
        wq = q_ortho.reshape(h_kv * d_e, d_h)
        wk = k_ortho.reshape(h_kv * d_e, d_h)
        if use_cache:
            self._eval_proj_cache = (key, wq.detach(), wk.detach())
        return wq, wk

    def _clamp_bias(self, bias: torch.Tensor | None) -> torch.Tensor | None:
        if bias is None:
            return None
        bf = bias.float().view(self.num_kv_heads, self.erase_dim)
        if self.erase_bias_max_norm <= 0.0:
            return bf.reshape(-1)
        bn = bf.norm(p=2.0, dim=-1, keepdim=True)
        scale = torch.clamp(self.erase_bias_max_norm / bn.clamp_min(1e-12), max=1.0)
        return (bf * scale).reshape(-1)

    def kappa(self) -> torch.Tensor:
        floor = torch.maximum(self.adaptive_min_margin, torch.full_like(self.adaptive_min_margin, self.min_margin))
        return floor + (1.0 - floor) * torch.sigmoid(self.raw_margin.clamp(-6.0, 6.0))

    def _project_erasure(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = hidden_states.shape
        wq, wk = self._effective_erase_weights()

        u_raw = _linear_fp32(hidden_states, wq)
        w_raw = _linear_fp32(hidden_states, wk)
        bq = self._clamp_bias(self.w_q_erase.bias)
        bk = self._clamp_bias(self.w_k_erase.bias)
        if bq is not None:
            u_raw = u_raw + bq
        if bk is not None:
            w_raw = w_raw + bk
        u = F.normalize(u_raw.view(B, T, self.num_kv_heads, self.erase_dim), p=2.0, dim=-1, eps=1e-6)
        w_dir = F.normalize(w_raw.view(B, T, self.num_kv_heads, self.erase_dim), p=2.0, dim=-1, eps=1e-6)

        if self.salience_gate is not None and self.salience_bias is not None:
            sal_lin = _linear_fp32(hidden_states, self.salience_gate.weight)
            sal = F.softplus(sal_lin + self.salience_bias.float())
            w = sal.unsqueeze(-1) * w_dir
        else:
            w = w_dir

        scale = self.log_erase_scale.float().exp().clamp(max=50.0)
        erase_lin = _linear_fp32(hidden_states, self.erase_gate.weight)
        beta = scale * F.softplus(erase_lin + self.erase_bias.float())
        write_lin = _linear_fp32(hidden_states, self.write_gate.weight)
        gamma = _rectified_write_gate(
            write_lin + self.write_bias.float(),
            gamma_floor=self.gamma_floor,
        )
        return u, w, beta, gamma

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        if cu_seqlens is not None or kwargs.get('cu_seqlens') is not None or kwargs.get('seq_idx') is not None:
            raise NotImplementedError(
                "DeltaSoftmaxAttention parallel FLA layer does not yet implement "
                "packed variable-length cu_seqlens; pass cu_seqlens=None."
            )
        del kwargs
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"hidden_states must have shape [B, T, {self.hidden_size}], got {tuple(hidden_states.shape)}."
            )
        if use_cache or past_key_values is not None:
            raise NotImplementedError(
                "DeltaSoftmaxAttention parallel FLA layer does not yet implement "
                "stateful cache decoding; pass use_cache=False."
            )
        if output_attentions:
            raise NotImplementedError("DeltaSoftmaxAttention does not return attention weights; pass output_attentions=False.")
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("DeltaSoftmaxAttention parallel FLA layer requires unpadded sequences (all-ones attention_mask).")

        q = rearrange(self.q_proj(hidden_states), 'b t (h d) -> b t h d', d=self.head_dim)
        k = rearrange(self.k_proj(hidden_states), 'b t (h d) -> b t h d', d=self.head_dim)
        v = rearrange(self.v_proj(hidden_states), 'b t (h d) -> b t h d', d=self.head_dim)
        if self.qk_norm:
            q = self.q_norm(q.to(self.q_norm.weight.dtype)).to(hidden_states.dtype)
            k = self.k_norm(k.to(self.k_norm.weight.dtype)).to(hidden_states.dtype)
        u, w, beta, gamma = self._project_erasure(hidden_states)

        o = parallel_delta_softmax_attn(
            q=q,
            k=k,
            v=v,
            u=u,
            w=w,
            beta=beta,
            gamma=gamma,
            kappa=self.kappa(),
            block_size=self.block_size,
            evict_eps=self.evict_eps,
            cu_seqlens=cu_seqlens,
        )
        o = rearrange(o, 'b t h d -> b t (h d)')
        if self.use_output_gate:
            o = self.g_proj(hidden_states).sigmoid() * o
        o = self.o_proj(o)
        return o, None, past_key_values
