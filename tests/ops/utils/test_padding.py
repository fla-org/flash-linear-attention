# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.utils.padding import pad_input, unpad_input


@pytest.mark.parametrize(
    ("keepdim", "tuple_q"),
    [
        pytest.param(False, False, id="tensor-q"),
        pytest.param(True, False, id="keepdim"),
        pytest.param(False, True, id="tuple-q"),
    ],
)
def test_unpad_and_pad_input_prefill(keepdim: bool, tuple_q: bool):
    torch.manual_seed(42)
    B, T, H, D = 2, 5, 2, 4
    q = torch.randn(B, T, H, D, requires_grad=True)
    k = torch.randn(B, T, H, D, requires_grad=True)
    v = torch.randn(B, T, H, D, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1]])

    q_in = (q, q * 2) if tuple_q else q
    q_unpad, (k_unpad, v_unpad), indices_q, (cu_q, cu_k), (max_q, max_k) = unpad_input(
        q_in, (k, v), mask, T, keepdim=keepdim,
    )
    assert cu_q.tolist() == [0, 3, 7]
    assert cu_k.tolist() == [0, 3, 7]
    assert (max_q, max_k) == (4, 4)

    q_main = q_unpad[0] if tuple_q else q_unpad
    if keepdim:
        assert q_main.shape == (1, 7, H, D)
        merged = (q_main + k_unpad + v_unpad).squeeze(0)
    else:
        assert q_main.shape == (7, H, D)
        merged = q_main + k_unpad + v_unpad
        if tuple_q:
            merged = merged + q_unpad[1]

    out = pad_input(merged, indices_q, B, T)
    out.sum().backward()

    mask_4d = mask.view(B, T, 1, 1).expand_as(q).to(q.dtype)
    q_coeff = 3.0 if tuple_q else 1.0
    expected = (q_coeff * q.detach() + k.detach() + v.detach()) * mask_4d
    assert torch.allclose(out.detach(), expected)
    assert torch.equal(q.grad, mask_4d * q_coeff)
    assert torch.equal(k.grad, mask_4d)
    assert torch.equal(v.grad, mask_4d)


@pytest.mark.parametrize(
    "keepdim",
    [
        pytest.param(False, id="flat"),
        pytest.param(True, id="keepdim"),
    ],
)
def test_unpad_input_decode_tuple_q(keepdim: bool):
    torch.manual_seed(42)
    B, T, H, D = 2, 5, 2, 4
    q1 = torch.randn(B, 1, H, D, requires_grad=True)
    q2 = torch.randn(B, 1, H, D, requires_grad=True)
    k = torch.randn(B, T, H, D, requires_grad=True)
    mask = torch.tensor([[1, 1, 0, 0, 0], [0, 1, 1, 1, 1]])

    (q1_u, q2_u), (k_u,), indices_q, (cu_q, cu_k), (max_q, max_k) = unpad_input(
        (q1, q2), (k,), mask, q_len=1, keepdim=keepdim,
    )
    assert cu_q.tolist() == [0, 1, 2]
    assert cu_k.tolist() == [0, 2, 6]
    assert (max_q, max_k) == (1, 4)
    assert indices_q.tolist() == [0, 1]
    assert q1_u.shape == ((1, B, H, D) if keepdim else (B, H, D))
    assert q2_u.shape == ((1, B, H, D) if keepdim else (B, H, D))
    assert k_u.shape == ((1, 6, H, D) if keepdim else (6, H, D))

    (q1_u.sum() + q2_u.sum() + k_u.sum()).backward()
    assert torch.equal(q1.grad, torch.ones_like(q1))
    assert torch.equal(q2.grad, torch.ones_like(q2))
    assert torch.equal(k.grad, mask.view(B, T, 1, 1).expand_as(k).to(k.dtype))
