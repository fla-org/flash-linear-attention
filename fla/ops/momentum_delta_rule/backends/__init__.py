# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Momentum delta rule backends."""

from fla.ops.momentum_delta_rule.backends.triton import TritonMomentumDeltaRuleBackend
from fla.ops.momentum_delta_rule.backends.triton_ascend import TritonAscendMomentumDeltaRuleBackend

__all__ = ['TritonAscendMomentumDeltaRuleBackend', 'TritonMomentumDeltaRuleBackend']
