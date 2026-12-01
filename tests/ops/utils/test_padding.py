# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.ops.utils.padding import pad_input, unpad_input
from fla.utils import assert_close


@pytest.mark.parametrize(
    ("keepdim", "tuple_q"),
    [
        pytest.param(False, False, id="tensor-q"),
        pytest.param(True, False, id="keepdim"),
        pytest.param(False, True, id="tuple-q"),
    ],
)
def test_unpad_and_pad_input(keepdim: bool, tuple_q: bool):
    torch.manual_seed(42)
    B, T, H, D = 2, 7, 2, 4
    q = torch.randn(B, T, H, D, requires_grad=True)
    k = torch.randn(B, T, H, D, requires_grad=True)
    v = torch.randn(B, T, H, D, requires_grad=True)
    attention_mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1]])

    query = (q, q * 2) if tuple_q else q
    q_unpad, (k_unpad, v_unpad), indices_q, (cu_seqlens_q, cu_seqlens_k), (max_seqlen_q, max_seqlen_k) = unpad_input(
        q=query,
        states=(k, v),
        attention_mask=attention_mask,
        q_len=T,
        keepdim=keepdim,
    )
    assert cu_seqlens_q.tolist() == [0, 3, 8]
    assert cu_seqlens_k.tolist() == [0, 3, 8]
    assert max_seqlen_q == 5
    assert max_seqlen_k == 5

    q_main = q_unpad[0] if tuple_q else q_unpad
    if keepdim:
        assert q_main.shape == (1, 8, H, D)
        merged = (q_main + k_unpad + v_unpad).squeeze(0)
    else:
        assert q_main.shape == (8, H, D)
        merged = q_main + k_unpad + v_unpad
        if tuple_q:
            merged = merged + q_unpad[1]

    out = pad_input(hidden_states=merged, indices=indices_q, batch_size=B, seq_len=T)
    out.sum().backward()

    mask_4d = attention_mask.view(B, T, 1, 1).expand_as(q).to(q.dtype)
    q_scale = 3.0 if tuple_q else 1.0
    expected = (q_scale * q.detach() + k.detach() + v.detach()) * mask_4d
    assert_close("o", expected, out.detach(), 0)
    assert_close("dq", mask_4d * q_scale, q.grad, 0)
    assert_close("dk", mask_4d, k.grad, 0)
    assert_close("dv", mask_4d, v.grad, 0)


@pytest.mark.parametrize(
    "keepdim",
    [
        pytest.param(False, id="flat"),
        pytest.param(True, id="keepdim"),
    ],
)
def test_unpad_input_decode(keepdim: bool):
    torch.manual_seed(42)
    B, T, H, D = 2, 7, 2, 4
    q1 = torch.randn(B, 1, H, D, requires_grad=True)
    q2 = torch.randn(B, 1, H, D, requires_grad=True)
    k = torch.randn(B, T, H, D, requires_grad=True)
    attention_mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1]])

    (q1_unpad, q2_unpad), (k_unpad,), indices_q, (cu_seqlens_q, cu_seqlens_k), (max_seqlen_q, max_seqlen_k) = unpad_input(
        q=(q1, q2),
        states=(k,),
        attention_mask=attention_mask,
        q_len=1,
        keepdim=keepdim,
    )
    assert cu_seqlens_q.tolist() == [0, 1, 2]
    assert cu_seqlens_k.tolist() == [0, 2, 7]
    assert max_seqlen_q == 1
    assert max_seqlen_k == 5
    assert indices_q.tolist() == [0, 1]
    assert q1_unpad.shape == ((1, B, H, D) if keepdim else (B, H, D))
    assert q2_unpad.shape == ((1, B, H, D) if keepdim else (B, H, D))
    assert k_unpad.shape == ((1, 7, H, D) if keepdim else (7, H, D))

    (q1_unpad.sum() + q2_unpad.sum() + k_unpad.sum()).backward()
    assert_close("dq1", torch.ones_like(q1), q1.grad, 0)
    assert_close("dq2", torch.ones_like(q2), q2.grad, 0)
    assert_close("dk", attention_mask.view(B, T, 1, 1).expand_as(k).to(k.dtype), k.grad, 0)
