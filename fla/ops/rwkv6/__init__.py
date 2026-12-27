# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from fla.backends import TileLangBackend, TritonAscendBackend

from .chunk import chunk_rwkv6
from .fused_recurrent import fused_recurrent_rwkv6

__all__ = [
    'chunk_rwkv6',
    'fused_recurrent_rwkv6',
]


if TileLangBackend.is_available():
    from fla.ops.rwkv6.backends import tilelang  # noqa: F401

if TritonAscendBackend.is_available():
    from fla.ops.rwkv6.backends import triton_ascend  # noqa: F401
