# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""FP32 reference for packed query sparse attention."""

import torch


def naive_qsa(q, k, v, allowed, scale=1 / 16):
    """Return BF16 output, FP32 output and natural-log LSE for a boolean selection.

    Args:
        q, k, v (torch.Tensor):
            Packed tensors of shape [T, Hq, 256], [T, Hkv, 256], [T, Hkv, 256].
        allowed (torch.Tensor):
            Boolean [T, T] selection mask, including sequence and causal bounds.
        scale (float, Optional):
            Score multiplier. Default: 1 / 16.
    """
    keys = k.float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    values = v.float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    scores = torch.einsum("thd,shd->hts", q.float(), keys) * scale
    scores = scores.masked_fill(~allowed[None], -torch.inf)
    lse = scores.logsumexp(-1)
    probabilities = scores.softmax(-1).nan_to_num()
    output = torch.einsum("hts,shd->thd", probabilities, values)
    return output.to(q.dtype), output, lse
