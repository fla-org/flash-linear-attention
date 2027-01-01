# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Copyright © 2026 Huawei Technologies Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Conservative on-chip working set limits for Ascend linear attention. See ENVs.md for overrides."""

from __future__ import annotations

import os

#: Per-core Unified Buffer size in bytes (192 KiB: the smaller of A2 / A5).
UB_BYTES: int = int(os.environ.get("FLA_ASCEND_UB_BYTES", 192 * 1024))

#: Fraction of the UB a kernel is allowed to plan for.
SAFETY_MARGIN: float = float(os.environ.get("FLA_ASCEND_UB_SAFETY_MARGIN", 0.80))

#: Working-set cap for the ``chunk_bwd_dh`` kernel when ``dht`` is present.
DH_UB_BUDGET_BYTES: int = int(os.environ.get("FLA_ASCEND_DH_UB_BUDGET_BYTES", 48 * 1024))

#: Maximum element count for a 2-D ``tl.cumsum`` tile (scan temporary ~96 B/elem).
MAX_VECTOR_TILE_ELEMS: int = int(os.environ.get("FLA_ASCEND_MAX_CUMSUM_TILE_ELEMS", 1024))


def ub_budget_bytes() -> int:
    """Bytes a hand-written cost model may plan for (UB size × safety margin)."""
    return int(UB_BYTES * SAFETY_MARGIN)


__all__ = [
    "DH_UB_BUDGET_BYTES",
    "MAX_VECTOR_TILE_ELEMS",
    "SAFETY_MARGIN",
    "UB_BYTES",
    "ub_budget_bytes",
]
