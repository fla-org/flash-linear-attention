# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Portions of this file are adapted from SwiLA:
#   Copyright (c) 2026 Hyun Dong Lee

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.nn import functional as F
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.utils.deprecation import deprecate_kwarg

from fla.layers.swila import SwitchingLinearAttention
from fla.models.cache_utils import Cache
from fla.models.generation_utils import FLAUnsupportedCacheGenerationMixin
from fla.models.modeling_utils import FLAForCausalLM, FLAModel, FLAPreTrainedModel
from fla.models.swila.configuration_swila import SwiLAConfig
from fla.modules import GatedMLP as SwiLAMLP
from fla.modules import RMSNorm

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack


class SwiLABlock(GradientCheckpointingLayer):
    def __init__(self, config: SwiLAConfig, layer_idx: int):
        super().__init__()

        self.config = config
        self.layer_idx = layer_idx

        self.attn_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)
        self.attn = SwitchingLinearAttention(
            hidden_size=config.hidden_size,
            expand_k=config.expand_k,
            expand_v=config.expand_v,
            num_heads=config.num_heads,
            num_experts=config.num_experts,
            scale=config.scale,
            use_short_conv=config.use_short_conv,
            conv_size=config.conv_size,
            conv_bias=config.conv_bias,
            pi_proj_rank=config.pi_proj_rank,
            b_proj_rank=config.b_proj_rank,
            norm_eps=config.norm_eps,
            mi_loss_weight=config.mi_loss_weight,
            layer_idx=layer_idx,
            use_gate=config.use_gate,
        )
        self.mlp_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)
        self.mlp = SwiLAMLP(
            hidden_size=config.hidden_size,
            hidden_ratio=config.hidden_ratio,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            fuse_swiglu=config.fuse_swiglu,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | list[torch.FloatTensor] | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None, torch.Tensor | None]:
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        hidden_states, attentions, past_key_values, aux_loss = self.attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kwargs,
        )

        if self.config.fuse_norm:
            hidden_states, residual = self.mlp_norm(x=hidden_states, residual=residual, prenorm=True)
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp_norm(hidden_states)

        hidden_states = self.mlp(hidden_states, **kwargs)
        hidden_states = residual + hidden_states

        outputs = (hidden_states, attentions, past_key_values, aux_loss)
        return outputs


def init_normal(proj: nn.Linear, scale: float = 1.0) -> None:
    if not getattr(proj.weight, '_is_hf_initialized', False):
        nn.init.normal_(proj.weight, std=scale * proj.in_features**-0.5)


class SwiLAPreTrainedModel(FLAPreTrainedModel):
    config_class = SwiLAConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["SwiLABlock"]
    _supports_cache_class = True

    def __init__(self, *inputs, **kwargs):
        super().__init__(*inputs, **kwargs)

    def _init_weights(
        self,
        module: nn.Module,
        prenorm_residual_strategy: str | None = None,
        num_residuals_per_layer: int = 2,
    ):
        if isinstance(module, SwitchingLinearAttention) and next(module.parameters()).device.type != "meta":
            with torch.no_grad():
                if not getattr(module.init_state, '_is_hf_initialized', False):
                    nn.init.zeros_(module.init_state)

                router = module.pi_q_proj
                pairs = [(module.pi_q_input_proj, module.pi_k_input_proj), (router, module.pi_k_proj)]
                if module.use_short_conv:
                    pairs.append((module.pi_q_conv1d, module.pi_k_conv1d))
                else:
                    init_normal(module.pi_q_input_proj)

                init_normal(router.gate)
                init_normal(router.feat)
                init_normal(router.out, scale=0.2)
                for query, key in pairs:
                    for source, target in zip(query.parameters(), key.parameters(), strict=True):
                        if not getattr(target, '_is_hf_initialized', False):
                            target.copy_(source)

                up = module.b_proj.up.weight
                if not getattr(up, '_is_hf_initialized', False):
                    value = torch.randn(up.shape, device=up.device, dtype=up.dtype)
                    value = F.normalize(value, dim=-1, eps=1e-6)
                    if isinstance(up, DTensor):
                        value = distribute_tensor(value, device_mesh=up.device_mesh, placements=up.placements)
                    up.copy_(value)
        super()._init_weights(module, prenorm_residual_strategy, num_residuals_per_layer)


@dataclass
class SwiLAOutputWithPast(BaseModelOutputWithPast):
    """Decoder output with optional weighted router MI loss summed across layers."""

    aux_loss: torch.Tensor | None = None


class SwiLAModel(SwiLAPreTrainedModel, FLAModel):
    def __init__(self, config: SwiLAConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([SwiLABlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(config.hidden_size, eps=config.norm_eps)

        self.gradient_checkpointing = False

        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        past_key_values: Cache | list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        output_aux_loss: bool = False,
        **kwargs: Unpack[dict],
    ) -> tuple | SwiLAOutputWithPast:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        if output_attentions:
            warnings.warn(f"`{self.__class__.__name__}` does not `output_attentions` now, setting it to `False`.")
            output_attentions = False
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else (self.config.use_cache if not self.training else False)
        return_dict = return_dict if return_dict is not None else self.config.return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)
        hidden_states = inputs_embeds

        if use_cache and not isinstance(past_key_values, Cache):
            past_key_values = Cache.from_legacy_cache(past_key_values)

        all_hidden_states = () if output_hidden_states else None
        total_aux_loss = None

        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            hidden_states, _, past_key_values, aux_loss = layer(
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_aux_loss=output_aux_loss,
                **kwargs,
            )

            if aux_loss is not None:
                total_aux_loss = aux_loss if total_aux_loss is None else total_aux_loss.to(aux_loss.device) + aux_loss

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        past_key_values = past_key_values if use_cache else None
        if not return_dict:
            return tuple(i for i in [hidden_states, past_key_values, all_hidden_states, total_aux_loss] if i is not None)
        return SwiLAOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            aux_loss=total_aux_loss,
        )


@dataclass
class SwiLACausalLMOutputWithPast(CausalLMOutputWithPast):
    """Causal LM output with optional weighted router MI loss included in `loss`."""

    aux_loss: torch.Tensor | None = None


class SwiLAForCausalLM(SwiLAPreTrainedModel, FLAForCausalLM, FLAUnsupportedCacheGenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embeddings.weight"}
    # let Trainer average the entire CE+MI objective across accumulation microbatches
    accepts_loss_kwargs = False

    def __init__(self, config: SwiLAConfig):
        super().__init__(config)
        self.model = SwiLAModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.criterion = None

        self.post_init()

    @deprecate_kwarg("num_logits_to_keep", version="4.50", new_name="logits_to_keep")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        past_key_values: Cache | list[torch.FloatTensor] | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor | None = 0,
        num_items_in_batch: int | torch.Tensor | None = None,
        **kwargs: Unpack[dict],
    ) -> tuple | SwiLACausalLMOutputWithPast:
        """Training with labels adds `aux_loss` to cross-entropy when `mi_loss_weight` is positive.

        Each layer contributes its weighted negative normalized router MI. Set `output_aux_loss=False` to skip this term.
        With `cu_seqlens`, cross-entropy excludes predictions across sequence boundaries.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.return_dict

        output_aux_loss = kwargs.pop('output_aux_loss', True) and labels is not None
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            output_aux_loss=output_aux_loss,
            **kwargs,
        )

        hidden_states = outputs[0]

        cu_seqlens = kwargs.get('cu_seqlens')
        if labels is not None and cu_seqlens is not None and len(cu_seqlens) > 2:
            ignore_index = self.criterion.ignore_index if self.criterion is not None else -100
            starts = cu_seqlens[1:-1].to(device=labels.device, dtype=torch.long)
            # the left shift drops label 0, so trailing empty sequences can safely mask it
            starts = starts.masked_fill(starts == labels.shape[-1], 0)
            labels = labels.index_fill(-1, starts, ignore_index)

        loss, logits = self._compute_logits_and_loss(
            hidden_states=hidden_states,
            labels=labels,
            logits_to_keep=logits_to_keep,
            num_items_in_batch=num_items_in_batch,
        )

        aux_loss = outputs.aux_loss
        if loss is not None and aux_loss is not None:
            loss = loss + aux_loss.to(loss.device)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return SwiLACausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            aux_loss=aux_loss,
        )
