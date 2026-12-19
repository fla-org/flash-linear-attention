# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Portions of this file are adapted from SwiLA:
#   Copyright (c) 2026 Hyun Dong Lee

from fla.ops.swila.fused_recurrent import fused_recurrent_swila
from fla.ops.swila.naive import naive_recurrent_swila

__all__ = ["fused_recurrent_swila", "naive_recurrent_swila"]
