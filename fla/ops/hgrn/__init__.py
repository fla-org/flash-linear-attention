# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from fla.backends import TritonAscendBackend

from .chunk import chunk_hgrn
from .fused_recurrent import fused_recurrent_hgrn

__all__ = [
    'chunk_hgrn',
    'fused_recurrent_hgrn',
]


if TritonAscendBackend.is_available():
    from fla.ops.hgrn.backends import triton_ascend  # noqa: F401
