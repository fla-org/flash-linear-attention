# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Code is adapted from flash-attn.bert_padding.py

import torch
from einops import rearrange, repeat

from fla.ops.utils.index import prepare_cu_seqlens_from_mask, prepare_lens_from_mask
from fla.utils import tensor_cache


class IndexFirstAxis(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, indices):
        ctx.save_for_backward(indices)
        assert x.ndim >= 2
        ctx.first_axis_dim, other_shape = x.shape[0], x.shape[1:]
        second_dim = other_shape.numel()
        # torch.gather is faster than indexing along the first axis.
        return torch.gather(
            input=rearrange(x, "b ... -> b (...)"),
            dim=0,
            index=repeat(indices, "z -> z d", d=second_dim),
        ).reshape(-1, *other_shape)

    @staticmethod
    def backward(ctx, do):
        (indices,) = ctx.saved_tensors
        assert do.ndim >= 2
        other_shape = do.shape[1:]
        do = rearrange(do, "b ... -> b (...)")
        dx = torch.zeros([ctx.first_axis_dim, do.shape[1]], device=do.device, dtype=do.dtype)
        # torch.scatter_ is faster than indexing along the first axis.
        dx.scatter_(0, repeat(indices, "z -> z d", d=do.shape[1]), do)
        return dx.reshape(ctx.first_axis_dim, *other_shape), None


index_first_axis = IndexFirstAxis.apply


class IndexPutFirstAxis(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, indices, first_axis_dim):
        ctx.save_for_backward(indices)
        assert indices.ndim == 1
        assert x.ndim >= 2
        y = torch.zeros(first_axis_dim, *x.shape[1:], device=x.device, dtype=x.dtype)
        y[indices] = x
        return y

    @staticmethod
    def backward(ctx, do):
        (indices,) = ctx.saved_tensors
        dx = do[indices]
        return dx, None, None


index_put_first_axis = IndexPutFirstAxis.apply


@tensor_cache
def get_unpad_data(
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Retrieves indexing metadata required to unpad and repad ragged sequences.

    Args:
        attention_mask (torch.Tensor):
            Boolean or int tensor of shape `[batch_size, seq_len]`, where 1 indicates valid tokens.

    Returns:
        indices (torch.Tensor):
            Flat indices of non-masked tokens in `[batch_size * seq_len]`.
        cu_seqlens (torch.Tensor):
            Cumulative sequence lengths of shape `[batch_size + 1]`.
        max_seqlen_in_batch (int):
            Maximum sequence length in the batch.
    """
    lens = prepare_lens_from_mask(attention_mask)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = lens.max().item()
    cu_seqlens = prepare_cu_seqlens_from_mask(attention_mask)
    return indices, cu_seqlens, max_seqlen_in_batch


def unpad_input(
    q: torch.Tensor | tuple[torch.Tensor, ...],
    states: tuple[torch.Tensor, ...],
    attention_mask: torch.Tensor,
    q_len: int,
    keepdim: bool = False,
):
    """
    Unpads query and state tensors into ragged packed sequences along a single token dimension.

    Args:
        q (torch.Tensor | tuple[torch.Tensor, ...]):
            Padded query tensor (or tuple of tensors) of shape `[batch_size, q_len, ...]`.
        states (tuple[torch.Tensor, ...]):
            Padded state tensors of shape `[batch_size, seq_len, ...]`.
        attention_mask (torch.Tensor):
            Boolean or int tensor of shape `[batch_size, seq_len]`, where 1 indicates valid tokens.
        q_len (int):
            Query sequence length (`q_len == seq_len` for prefilling or `q_len == 1` for decoding).
        keepdim (bool, Optional):
            Whether to keep a leading batch dimension of size 1. Default: `False`.

    Returns:
        q (torch.Tensor | tuple[torch.Tensor, ...]):
            Unpadded query tensor (or tuple), shaped `[1, total_q, ...]` if `keepdim=True` else `[total_q, ...]`.
        states (tuple[torch.Tensor, ...]):
            Unpadded state tensors, shaped `[1, total_k, ...]` if `keepdim=True` else `[total_k, ...]`.
        indices_q (torch.Tensor):
            Indices of non-masked query tokens in the flattened padded tensor.
        cu_seqlens (tuple[torch.Tensor, torch.Tensor]):
            `(cu_seqlens_q, cu_seqlens_k)`, each of shape `[batch_size + 1]`.
        max_seqlens (tuple[int, int]):
            `(max_seqlen_in_batch_q, max_seqlen_in_batch_k)`.
    """
    indices_k, cu_seqlens_k, max_seqlen_in_batch_k = get_unpad_data(attention_mask)
    batch_size, seq_len, *_ = states[0].shape

    state = tuple(index_first_axis(rearrange(s, "b s ... -> (b s) ..."), indices_k) for s in states)
    if isinstance(q, torch.Tensor):
        q = (q,)
        cast_tuple = True
    else:
        cast_tuple = False

    if q_len == seq_len:
        q = tuple(index_first_axis(rearrange(q_, "b s ... -> (b s) ..."), indices_k) for q_ in q)
        cu_seqlens_q = cu_seqlens_k
        max_seqlen_in_batch_q = max_seqlen_in_batch_k
        indices_q = indices_k
    elif q_len == 1:
        max_seqlen_in_batch_q = 1
        cu_seqlens_q = torch.arange(batch_size + 1, dtype=torch.int32, device=q[0].device)
        indices_q = cu_seqlens_q[:-1]
        q = tuple(q_.squeeze(1) for q_ in q)
    else:
        raise NotImplementedError("We only support either q_len == k_len (prefilling) or q_len == 1 (decoding)")

    if keepdim:
        q = tuple(q_.unsqueeze(0) for q_ in q)
        state = tuple(s.unsqueeze(0) for s in state)
    if cast_tuple:
        q = q[0]

    return q, state, indices_q, (cu_seqlens_q, cu_seqlens_k), (max_seqlen_in_batch_q, max_seqlen_in_batch_k)


def pad_input(
    hidden_states: torch.Tensor,
    indices: torch.LongTensor,
    batch_size: int,
    seq_len: int,
) -> torch.Tensor:
    """
    Scatters packed non-masked tokens back into a zero-padded `[batch_size, seq_len, ...]` tensor.

    Args:
        hidden_states (torch.Tensor):
            Packed tensor of shape `[total_tokens, ...]`.
        indices (torch.LongTensor):
            Flat indices of shape `[total_tokens]` mapping packed tokens to padded positions.
        batch_size (int):
            Batch size of the padded output tensor.
        seq_len (int):
            Sequence length of the padded output tensor.

    Returns:
        output (torch.Tensor):
            Padded tensor of shape `[batch_size, seq_len, ...]`.
    """
    output = index_put_first_axis(hidden_states, indices, batch_size * seq_len)
    return rearrange(output, "(b s) ... -> b s ...", b=batch_size)


__all__ = [
    "IndexFirstAxis",
    "IndexPutFirstAxis",
    "get_unpad_data",
    "index_first_axis",
    "index_put_first_axis",
    "pad_input",
    "unpad_input",
]
