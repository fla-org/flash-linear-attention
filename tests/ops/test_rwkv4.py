# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.rwkv4 import fused_recurrent_rwkv4
from fla.utils import device


@pytest.mark.parametrize(('T', 'C', 'dtype'), [(1, 63, torch.float32), (257, 129, torch.bfloat16)])
def test_inference_state(T, C, dtype):
    torch.manual_seed(42)
    w, u = torch.randn(2, C, device=device)
    k, v = torch.randn(2, 2, T, C, dtype=dtype, device=device)
    state = torch.zeros(2, 3, 1, C, dtype=torch.float32, device=device)
    ref = fused_recurrent_rwkv4(w, u, k.detach().requires_grad_(), v, state)
    for requires_grad in (True, False):
        with torch.set_grad_enabled(not requires_grad):
            out, final = fused_recurrent_rwkv4(w, u, k.detach().requires_grad_(requires_grad), v, state)
        torch.testing.assert_close(out, ref[0], rtol=0, atol=0)
        torch.testing.assert_close(final, ref[1], rtol=0, atol=0)
        assert final.untyped_storage().nbytes() == final.nbytes
