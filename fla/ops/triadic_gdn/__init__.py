# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from .chunk import chunk_triadic_gdn
from .fused_recurrent import fused_recurrent_triadic_gdn
from .naive import naive_chunk_triadic_gdn, naive_recurrent_triadic_gdn

__all__ = [
    "chunk_triadic_gdn",
    "fused_recurrent_triadic_gdn",
    "naive_chunk_triadic_gdn",
    "naive_recurrent_triadic_gdn",
]

from fla.backends import TritonAscendBackend

if TritonAscendBackend.is_available():
    from fla.ops.triadic_gdn.backends import triton_ascend  # noqa: F401
