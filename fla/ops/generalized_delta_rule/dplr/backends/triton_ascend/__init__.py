# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from fla.ops.generalized_delta_rule.dplr.backends.triton_ascend import (  # noqa: F401
    chunk_A_bwd,
    chunk_A_fwd,
    chunk_h_fwd,
    chunk_o_bwd,
    wy_fast_bwd,
)
