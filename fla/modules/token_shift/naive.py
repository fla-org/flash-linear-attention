# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch


def naive_token_shift(
    x: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    cache: torch.Tensor | None = None,
    output_cache: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reference pure-PyTorch token shift (`x_{t-1} - x_t`).

    Args:
        x (torch.Tensor):
            Input tensor of shape `[B, T, D]`, or `[1, T, D]` when `cu_seqlens` is provided.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N + 1]` for packed variable-length inputs. Default: `None`.
        cache (torch.Tensor, Optional):
            Previous token cache of shape `[N, D]` used as `x_{-1}` for each sequence. Default: `None`.
        output_cache (bool, Optional):
            Whether to also return the last token `[N, D]` of each sequence. Default: `False`.

    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            Shifted delta tensor of shape `[B, T, D]`, or `(delta, cache_out)` when `output_cache=True`.
    """
    if cu_seqlens is not None:
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError(f"Expected input shape [1, T, D] when `cu_seqlens` is provided, got {tuple(x.shape)}.")
        cu_seqlens_list = cu_seqlens.tolist()
        N = len(cu_seqlens_list) - 1
        y_list = []
        cache_list = []
        for i_n in range(N):
            bos, eos = cu_seqlens_list[i_n], cu_seqlens_list[i_n + 1]
            x_n = x[0, bos:eos]
            c_n = x.new_zeros(1, x.shape[-1]) if cache is None else cache[i_n:i_n + 1]
            shifted = torch.cat((c_n, x_n[:-1]), dim=0) if x_n.shape[0] > 0 else x_n
            y_list.append(shifted - x_n)
            if output_cache:
                cache_list.append(x_n[-1] if x_n.shape[0] > 0 else c_n.squeeze(0))
        y = torch.cat(y_list, dim=0).unsqueeze(0)
        if output_cache:
            return y, torch.stack(cache_list, dim=0)
        return y

    c0 = x.new_zeros(x.shape[0], 1, x.shape[-1]) if cache is None else cache.unsqueeze(1)
    shifted = torch.cat((c0, x[:, :-1]), dim=1) if x.shape[1] > 0 else x
    y = shifted - x
    if output_cache:
        cache_out = x[:, -1] if x.shape[1] > 0 else c0.squeeze(1)
        return y, cache_out
    return y
