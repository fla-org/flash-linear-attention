# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from fla.backends import TritonAscendBackend
from fla.ops.gated_delta_product.chunk import chunk_gated_delta_product
from fla.ops.gated_delta_product.chunk_ref import chunk_gated_delta_product_ref
from fla.ops.gated_delta_product.naive import naive_recurrent_gated_delta_product

if TritonAscendBackend.is_available():
    from fla.ops.gated_delta_product.backends import triton_ascend  # noqa: F401

__all__ = [
    'chunk_gated_delta_product',
    'chunk_gated_delta_product_ref',
    'naive_recurrent_gated_delta_product',
]
