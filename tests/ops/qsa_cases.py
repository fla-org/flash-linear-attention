# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import torch


def _inputs(lengths=(3, 5, 9), heads=12, device="cuda"):
    total = sum(lengths)
    torch.manual_seed(42)
    data = {
        "q": torch.randn(total, heads, 256, device=device, dtype=torch.bfloat16),
        "k": torch.randn(total, heads // 12, 256, device=device, dtype=torch.bfloat16),
        "v": torch.randn(total, heads // 12, 256, device=device, dtype=torch.bfloat16),
    }
    starts, ends, token_bases, block_bases = [], [], [], []
    offset = 0
    for length in lengths:
        token_bases.extend([offset] * length)
        block_bases.extend([len(starts)] * length)
        for start in range(offset, offset + length, 4):
            starts.append(start)
            ends.append(min(start + 3, offset + length - 1))
        offset += length
    for name, values in {
        "lo": token_bases,
        "hi": list(range(total)),
        "tok_base": token_bases,
        "blk_base": block_bases,
        "block_first": starts,
        "block_last": ends,
    }.items():
        data[name] = torch.tensor(values, device=device, dtype=torch.int32)
    selected = torch.randint(0, 2, (total, len(starts)), device=device, dtype=torch.uint8)
    selected[0].zero_()
    data["sel_blocks"] = selected
    return data


def _indices(data):
    tokens = data["block_first"][None, :, None] + torch.arange(4, device=data["q"].device, dtype=torch.int32)
    valid = (
        data["sel_blocks"][:, :, None].bool()
        & (tokens <= data["block_last"][None, :, None])
        & (tokens >= data["lo"][:, None, None])
        & (tokens <= data["hi"][:, None, None])
    )
    return torch.where(valid, tokens, -1).flatten(1).contiguous()


def allowed(data):
    total = data["q"].shape[0]
    token = torch.arange(total, device=data["q"].device)
    block = data["blk_base"][:, None] + (token[None] - data["tok_base"][:, None]) // 4
    return (
        (token[None] >= data["lo"][:, None])
        & (token[None] <= data["hi"][:, None])
        & data["sel_blocks"].gather(1, block.clamp(0, data["sel_blocks"].shape[1] - 1).long()).bool()
    )


BENCHMARK_CASES = [
    (False, lengths, heads, scale)
    for lengths in ((3, 5, 9), (65, 129), (255, 257), (255, 258))
    for scale in (1 / 16, 0.0, -0.1)
    for heads in (12, 24)
] + [(True, lengths, 12, 1 / 16) for lengths in ((3, 5, 9), (65, 129))]
