# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from fla.ops.gated_delta_rule.backends.triton_ascend import (  # noqa: F401
    chunk,
    chunk_bwd_wy,
    chunk_fwd_intra,
    chunk_fwd_wy,
    gate,
)
