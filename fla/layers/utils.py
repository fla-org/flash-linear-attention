# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
from einops import rearrange

from fla.ops.utils.index import prepare_cu_seqlens_from_lens, prepare_lens_from_mask
from fla.ops.utils.padding import (
    IndexFirstAxis,
    IndexPutFirstAxis,
    get_unpad_data,
    index_first_axis,
    index_put_first_axis,
    pad_input,
    unpad_input,
)
from fla.utils import tensor_cache

_LAYER_IDX_REQUIRED_MSG = "{cls} requires `layer_idx` when `past_key_values` is provided."


@tensor_cache
def _get_unpad_indices_and_cu(
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lens = prepare_lens_from_mask(attention_mask)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    cu_seqlens = prepare_cu_seqlens_from_lens(lens)
    return indices, cu_seqlens


@tensor_cache
def _get_last_token_unpad_indices_and_cu(
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _get_unpad_indices_and_cu(attention_mask[:, -1:])


def get_unpad_indices_and_cu(
    attention_mask: torch.Tensor,
    q_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unpadding indices and cumulative sequence lengths."""
    if q_len is None or attention_mask.shape[-1] == q_len:
        return _get_unpad_indices_and_cu(attention_mask)
    if q_len == 1:
        return _get_last_token_unpad_indices_and_cu(attention_mask)
    return _get_unpad_indices_and_cu(attention_mask[:, -q_len:])


def unpad_hidden_states(
    hidden_states: torch.Tensor,
    cu_seqlens: torch.LongTensor | None,
    attention_mask: torch.Tensor | None,
    q_len: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.LongTensor | None]:
    """Unpad hidden states via attention_mask, unless explicit cu_seqlens are given.

    Explicit `cu_seqlens` take precedence: when they are provided, the input is
    returned unchanged and no unpadding happens. Only when `cu_seqlens` is None
    and `attention_mask` is present are the hidden states unpadded via the mask.

    Arguments:
        hidden_states (`torch.Tensor`):
            Input hidden states with padding. Shape: [batch_size, q_len, ...].
        cu_seqlens (`torch.LongTensor | None`):
            Explicit cumulative sequence lengths provided by the caller.
        attention_mask (`torch.Tensor | None`):
            Boolean or int tensor of shape (batch_size, sequence_length), 1 means valid and 0 means not valid.
        q_len (`int`):
            Target length.

    Return:
        hidden_states (`torch.Tensor`):
            The unpadded hidden states of shape [1, total_tokens, ...],
            or the input unchanged when unpadding is skipped.
        indices (`torch.Tensor | None`):
            The indices of non-masked tokens, or None when unpadding is skipped.
        cu_seqlens (`torch.LongTensor | None`):
            The cumulative sequence lengths derived from the mask,
            or the explicit value passed in when unpadding is skipped.
    """
    if cu_seqlens is None and attention_mask is not None:
        indices, cu_seqlens = get_unpad_indices_and_cu(attention_mask, q_len)
        hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)
        return hidden_states, indices, cu_seqlens
    return hidden_states, None, cu_seqlens


def repad_hidden_states(
    hidden_states: torch.Tensor,
    indices: torch.Tensor | None,
    batch_size: int,
    q_len: int,
) -> torch.Tensor:
    """Inverse of `unpad_hidden_states`; a no-op when `indices` is None.

    Arguments:
        hidden_states (`torch.Tensor`):
            Hidden states of shape [1, total_tokens, ...].
        indices (`torch.Tensor | None`):
            The indices returned by `unpad_hidden_states`, or None.
        batch_size (`int`):
            Batch size for the padded sequence.
        q_len (`int`):
            Target length.

    Return:
        hidden_states of shape [batch_size, q_len, ...],
        or the input unchanged when `indices` is None.
    """
    if indices is None:
        return hidden_states
    return pad_input(hidden_states.squeeze(0), indices, batch_size, q_len)


def require_cache_layer_idx(module, past_key_values):
    layer_idx = getattr(module, "layer_idx", None)
    if past_key_values is not None and layer_idx is None:
        raise ValueError(_LAYER_IDX_REQUIRED_MSG.format(cls=module.__class__.__name__))
    return layer_idx


def get_layer_cache(module, past_key_values):
    layer_idx = require_cache_layer_idx(module, past_key_values)
    if past_key_values is not None and len(past_key_values) > layer_idx:
        return past_key_values[layer_idx]
    return None


def update_layer_cache(module, past_key_values, **kwargs):
    layer_idx = require_cache_layer_idx(module, past_key_values)
    if past_key_values is not None:
        return past_key_values.update(layer_idx=layer_idx, **kwargs)
    return None


__all__ = [
    "IndexFirstAxis",
    "IndexPutFirstAxis",
    "get_layer_cache",
    "get_unpad_data",
    "get_unpad_indices_and_cu",
    "index_first_axis",
    "index_put_first_axis",
    "pad_input",
    "repad_hidden_states",
    "require_cache_layer_idx",
    "unpad_hidden_states",
    "unpad_input",
    "update_layer_cache",
]
