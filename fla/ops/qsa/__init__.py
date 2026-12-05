# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""Explicit public query sparse attention forward runners."""

from fla.ops.qsa.backends.qsa_cuda.api import qsa_forward as qsa_cuda_forward
from fla.ops.qsa.backends.qsa_cuda.api import qsa_indexed_forward as qsa_cuda_indexed_forward

__all__ = ["qsa_cuda_forward", "qsa_cuda_indexed_forward"]
