# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.modules.fused_bitlinear import BitLinear, FusedBitLinear
from fla.utils import assert_close, device


def test_bitlinear_bias():
    torch.manual_seed(42)
    x = torch.randn(2, 8, 64, device=device, dtype=torch.float32)
    m_ref = BitLinear(64, 64, bias=True).to(device)
    m_fused = FusedBitLinear(64, 64, bias=True).to(device)
    with torch.no_grad():
        m_ref.bias.fill_(5.0)
        m_fused.load_state_dict(m_ref.state_dict())

    y_ref = m_ref(x)
    y_fused = m_fused(x)
    assert_close('y', y_ref, y_fused, ratio=1e-2)

    y_ref.sum().backward()
    assert m_ref.bias.grad is not None
    assert_close('bias.grad', m_ref.bias.grad, torch.full_like(m_ref.bias, 16.0), ratio=1e-5)
