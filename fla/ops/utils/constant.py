# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Approximate value of 1/ln(2), used for log/exp base conversion
# Best FP32 approximation: 1.4426950216 (hex 0x3FB8AA3B)
RCP_LN2 = 1.4426950216

# Floor applied to per-step log gates before the chunk-local cumsum. A gate of -inf (a state reset)
# makes the cumsum -inf for the rest of the chunk, and the chunk kernels then compute
# exp2((-inf) - (-inf)) = NaN. Below this floor exp(g) and exp2(g * RCP_LN2) are exactly 0 in fp32
# (subnormals included), so clamping changes no decay; gates at or above it pass through unchanged.
# NOTE: this keeps a reset finite, not exact. After a reset the chunk-local cumsum sits at about
# GATE_LOG_MIN, where fp32 spacing is 2**-17, so a later gate in the same chunk smaller than that
# in magnitude is lost from the prefix differences, as it is on main whenever a chunk's cumsum
# reaches this range. Resets at sequence boundaries are exact through `cu_seqlens`.
GATE_LOG_MIN = -110.0
