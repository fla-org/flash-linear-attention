# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.modules.grpo import fused_grpo_loss, grpo_loss_with_old_logps
from fla.modules.grpo.ops import grpo_loss_torch
from fla.utils import IS_NVIDIA_HOPPER, assert_close, device, device_torch_lib


@pytest.mark.parametrize('is_npu', ['0', '1'], ids=['cpu-compile', 'npu-eager'])
def test_grpo_compile_policy_is_local_to_its_function(run_python, is_npu):
    run_python(
        """
        import os
        import sys
        import torch
        from fla import utils

        assert 'fla.modules.grpo.ops' not in sys.modules
        original_compile = torch.compile
        utils.IS_NPU = os.environ['TEST_IS_NPU'] == '1'
        from fla.modules import grpo

        assert torch.compile is original_compile
        assert hasattr(grpo.grpo_loss_with_old_logps, '_torchdynamo_orig_callable') == (not utils.IS_NPU)
        """,
        TEST_IS_NPU=is_npu,
    )


def grpo_loss_with_old_logps_torch(
    logps: torch.Tensor,
    ref_logps: torch.Tensor,
    old_logps: torch.Tensor,
    pad_mask: torch.Tensor,
    logits_to_keep: int,
    rewards: torch.Tensor,
    beta: float,
    epsilon: float,
) -> torch.Tensor:
    batch_size = logps.shape[0]
    rewards_shaped = rewards.view(-1, batch_size)
    advantages = (rewards_shaped - rewards_shaped.mean(dim=1, keepdim=True)) / (rewards_shaped.std(dim=1, keepdim=True) + 1e-8)
    advantages = advantages.view(-1, 1)

    log_ratio = logps - old_logps
    importance_weights = torch.exp(log_ratio)
    importance_weights_clipped = torch.clamp(importance_weights, 1 - epsilon, 1 + epsilon)
    per_token_kl = torch.expm1(ref_logps - logps) - (ref_logps - logps)
    completion_mask = (torch.arange(logits_to_keep, device=logps.device)[None, :] >= 0) & pad_mask
    per_token_objective = torch.min(
        advantages * importance_weights,
        advantages * importance_weights_clipped,
    ) - beta * per_token_kl
    return -(per_token_objective * completion_mask).sum() / completion_mask.sum()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case", ["unclipped", "clipped", "kl", "masked"])
def test_grpo_loss_with_old_logps(dtype: torch.dtype, case: str):
    device_torch_lib.manual_seed(42)
    batch_size, num_tokens = 4, 5
    logps = (torch.randn(batch_size, num_tokens, device=device, dtype=dtype) * 0.1).requires_grad_(True)
    ref_logps = logps.detach().clone()
    old_logps = logps.detach().clone()
    pad_mask = torch.ones(batch_size, num_tokens, device=device, dtype=torch.bool)
    rewards = torch.tensor([1.5, -0.5, 2.0, -1.0], device=device)
    beta = 0.0
    epsilon = 0.2

    if case == "clipped":
        old_logps = old_logps + torch.tensor([[-0.5], [0.5], [-0.5], [0.5]], device=device, dtype=dtype)
    elif case == "kl":
        ref_logps = ref_logps + 0.3
        beta = 0.2
    elif case == "masked":
        pad_mask[0, 1:] = False
        pad_mask[2, 3:] = False

    reference_logps = logps.detach().clone().requires_grad_(True)
    expected = grpo_loss_with_old_logps_torch(
        logps=reference_logps,
        ref_logps=ref_logps,
        old_logps=old_logps,
        pad_mask=pad_mask,
        logits_to_keep=num_tokens,
        rewards=rewards,
        beta=beta,
        epsilon=epsilon,
    )
    actual = grpo_loss_with_old_logps(
        logps=logps,
        ref_logps=ref_logps,
        old_logps=old_logps,
        pad_mask=pad_mask,
        logits_to_keep=num_tokens,
        rewards=rewards,
        beta=beta,
        epsilon=epsilon,
    )
    expected.backward()
    actual.backward()

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
    torch.testing.assert_close(logps.grad, reference_logps.grad, atol=atol, rtol=0)


@pytest.mark.parametrize(("dtype", "mask_dtype"), [(torch.float32, torch.bool), (torch.bfloat16, torch.int32)])
def test_grpo_loss_with_old_logps_padding(dtype: torch.dtype, mask_dtype: torch.dtype):
    # a suppressed PAD token can have -inf log probability in each policy, or a gap large enough to overflow exp
    logps = torch.tensor([[-1., -torch.inf, -100.], [-2., -1., 0.]], device=device, dtype=dtype, requires_grad=True)
    ref_logps = torch.tensor([[-0.5, -torch.inf, 0.], [-1.5, -1., 0.]], device=device, dtype=dtype)
    old_logps = torch.tensor([[-1.1, -torch.inf, 0.], [-2., -1., -100.]], device=device, dtype=dtype)
    pad_mask = torch.tensor([[1, 0, 0], [1, 1, 0]], device=device, dtype=mask_dtype)
    rewards = torch.tensor([0., 1.], device=device)

    padding = pad_mask == 0
    reference_logps = logps.detach().masked_fill(padding, 0.).requires_grad_()
    expected = grpo_loss_with_old_logps_torch(
        logps=reference_logps,
        ref_logps=ref_logps.masked_fill(padding, 0.),
        old_logps=old_logps.masked_fill(padding, 0.),
        pad_mask=pad_mask,
        logits_to_keep=3,
        rewards=rewards,
        beta=0.2,
        epsilon=0.2,
    )
    actual = grpo_loss_with_old_logps(logps, ref_logps, old_logps, pad_mask, logits_to_keep=3, rewards=rewards)
    expected.backward()
    actual.backward()

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
    torch.testing.assert_close(logps.grad, reference_logps.grad, atol=atol, rtol=0)
    assert torch.count_nonzero(logps.grad[padding]) == 0


def test_grpo_loss_with_old_logps_fully_masked():
    logps = torch.full((2, 3), -torch.inf, device=device, requires_grad=True)
    ref_logps = logps.detach().clone().requires_grad_()
    old_logps = logps.detach().clone().requires_grad_()
    pad_mask = torch.zeros_like(logps, dtype=torch.bool)
    rewards = torch.tensor([0., 1.], device=device, requires_grad=True)

    loss = grpo_loss_with_old_logps(logps, ref_logps, old_logps, pad_mask, logits_to_keep=3, rewards=rewards)
    loss.backward()

    assert loss.item() == 0
    for tensor in (logps, ref_logps, old_logps, rewards):
        assert torch.count_nonzero(tensor.grad) == 0


@pytest.mark.parametrize(
    ('logp', 'ref_logp'),
    [(0., 0.), (-100., -1.)],
    ids=['equal', 'overflowing-kl'],
)
def test_grpo_loss_with_old_logps_gradient_direction(logp: float, ref_logp: float):
    logps = torch.full((2, 1), logp, device=device, dtype=torch.float32, requires_grad=True)
    ref_logps = torch.full_like(logps, ref_logp, requires_grad=True)
    rewards = torch.tensor([1.0, -1.0], device=device)
    loss = grpo_loss_with_old_logps(
        logps=logps,
        ref_logps=ref_logps,
        old_logps=torch.full_like(logps, logp),
        pad_mask=torch.ones_like(logps, dtype=torch.bool),
        logits_to_keep=1,
        rewards=rewards,
        beta=0.0,
        epsilon=0.2,
    )
    loss.backward()

    # The sample std of [1, -1] is sqrt(2). At unit importance weights the
    # two advantages cancel and each gradient is -advantage / 2.
    expected_grad = -rewards[:, None] / (2 * 2**0.5)
    torch.testing.assert_close(loss, loss.new_zeros(()))
    torch.testing.assert_close(logps.grad, expected_grad)
    torch.testing.assert_close(ref_logps.grad, torch.zeros_like(ref_logps))


@pytest.mark.parametrize("upstream", ["main", "kl", "combined"])
def test_fused_grpo_kl_backward(upstream: str):
    device_torch_lib.manual_seed(42)
    B, T, V = 2, 5, 17
    logits = torch.randn(B, T + 1, V, device=device, dtype=torch.bfloat16, requires_grad=True)
    ref_logp = -torch.rand(B, T, device=device, dtype=torch.float32)
    input_ids = torch.randint(0, V, (B, T + 3), device=device)
    advantages = torch.randn(B, device=device, dtype=torch.float32)
    completion_mask = torch.ones(B, T, device=device, dtype=torch.int32)
    completion_mask[0, -1] = 0
    loss_upstream = torch.randn(B, T, device=device, dtype=torch.float32)
    kl_upstream = torch.randn_like(loss_upstream)
    if upstream == "main":
        kl_upstream.zero_()
    elif upstream == "kl":
        loss_upstream.zero_()

    loss, kl = fused_grpo_loss(
        logits, ref_logp, input_ids, advantages, 0.04, completion_mask, save_kl=True, inplace=False,
    )
    ((loss * loss_upstream).sum() + (kl * kl_upstream).sum()).backward()

    ref_logits = logits.detach().clone().float().requires_grad_(True)
    ref_loss, ref_kl = grpo_loss_torch(
        ref_logits, ref_logp, input_ids, advantages, 0.04, completion_mask, save_kl=True,
    )
    ((ref_loss * loss_upstream).sum() + (ref_kl * kl_upstream).sum()).backward()

    assert_close("loss", ref_loss, loss, 3e-3)
    assert_close("kl", ref_kl, kl, 3e-3)
    assert_close("dlogits", ref_logits.grad, logits.grad, 3e-3)


def test_grpo_small_diff_kl():
    torch.manual_seed(42)
    B, T, V = 2, 8, 32
    logits = torch.randn(B, T + 1, V, device=device, dtype=torch.float32, requires_grad=True)
    input_ids = torch.randint(0, V, (B, T + 3), device=device)
    # NPU fp64 log_softmax/expm1 evaluate in fp32 internally, so compute the reference on CPU.
    target_ids = input_ids[:, -T:].cpu().unsqueeze(-1)
    logp64 = torch.log_softmax(logits[:, :-1].detach().cpu().double(), dim=-1).gather(2, target_ids).squeeze(-1)
    delta = (torch.rand(B, T, device=device, dtype=torch.float64) * 0.5 + 0.5) * 1e-4
    delta[::2] = -delta[::2]
    ref_logp = (logp64 + delta.cpu()).float().to(device)
    advantages = torch.randn(B, device=device, dtype=torch.float32)
    beta = 0.1

    loss, kl = fused_grpo_loss(logits, ref_logp, input_ids, advantages, beta, save_kl=True, inplace=False)
    (loss.sum() + kl.sum()).backward()

    ref_logits = logits.detach().cpu().double().requires_grad_()
    ref_loss, ref_kl = grpo_loss_torch(
        ref_logits, ref_logp.cpu().double(), input_ids.cpu(), advantages.cpu().double(), beta, save_kl=True,
    )
    (ref_loss.sum() + ref_kl.sum()).backward()

    assert (kl > 0).all()
    torch.testing.assert_close(kl, ref_kl.float().to(device), rtol=5e-2, atol=1e-11)
    torch.testing.assert_close(logits.grad, ref_logits.grad.float().to(device), rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("B", [2])
@pytest.mark.parametrize("T", [16, 1024, 4096])
@pytest.mark.parametrize("V", [32000, 65536])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("repeat", [100])
def test_fused_grpos(B: int, T: int, V: int, dtype: torch.dtype, inplace: bool, repeat: int):
    device_torch_lib.manual_seed(42)
    for i in range(repeat):
        if not IS_NVIDIA_HOPPER and T == 4096:
            pytest.skip("Skip test for T=4096 on Intel Alchemist")

        def get_random_ref_log_probs(logits, input_ids):
            with torch.inference_mode():
                logits = logits[:, :-1]
                per_token_logps = []
                for logits_row, input_ids_row in zip(logits, input_ids[:, -logits.size(1):], strict=False):
                    log_probs = torch.randn_like(logits_row).log_softmax(dim=-1)
                    token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
                    per_token_logps.append(token_log_prob)
                if hasattr(device_torch_lib, 'empty_cache'):
                    device_torch_lib.empty_cache()
                return torch.stack(per_token_logps)

        logits = torch.randn(B, T + 1, V, device=device, dtype=dtype)
        logits.requires_grad_(True)
        advantages = torch.randn(B, device=device, dtype=torch.float32)
        input_ids = torch.randint(0, V-1, (B, T + 64), device=device)
        ref_logp = get_random_ref_log_probs(logits, input_ids)
        beta = 0.04
        completion_mask = torch.ones(B, T, dtype=torch.int32, device=device)
        completion_mask[::2, T//3: T//2] = 0
        save_kl = True

        gold_logits = logits.detach().clone().float()
        gold_logits.requires_grad_(True)
        gold_ref_logp = ref_logp.clone().float()
        if hasattr(device_torch_lib, 'empty_cache'):
            device_torch_lib.empty_cache()
        y1 = fused_grpo_loss(logits, ref_logp, input_ids, advantages, beta, completion_mask, save_kl=save_kl, inplace=inplace)
        y2 = grpo_loss_torch(gold_logits, gold_ref_logp, input_ids, advantages, beta, completion_mask, save_kl)
        if save_kl:
            y1, kl2 = y1
            y2, kl3 = y2
            assert (kl2-kl3).abs().max() <= 2e-3
        dy = torch.randn_like(y1) * 10
        y1.backward(dy)
        y2.backward(dy.float())
        assert (y1-y2).abs().max() < 1e-3
        assert_close(" dlogits", gold_logits.grad, logits.grad, 3e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pattern", ["leading_neginf_block", "single_finite_tail"])
@pytest.mark.parametrize("inplace", [False, True])
def test_fused_grpo_all_neginf_vocab_blocks(dtype: torch.dtype, pattern: str, inplace: bool):
    device_torch_lib.manual_seed(42)
    B, T, V = 2, 4, 16384
    logits = torch.full((B, T + 1, V), float("-inf"), device=device, dtype=dtype)
    if pattern == "leading_neginf_block":
        logits[:, :, 8192:] = torch.randn((B, T + 1, V - 8192), device=device, dtype=dtype)
        input_ids = torch.randint(8192, V, (B, T + 2), device=device)
    else:
        target_id = V - 1
        logits[:, :, target_id] = torch.randn((B, T + 1), device=device, dtype=dtype)
        input_ids = torch.full((B, T + 2), target_id, device=device, dtype=torch.long)

    ref_logp = -torch.rand(B, T, device=device, dtype=torch.float32)
    advantages = torch.randn(B, device=device, dtype=torch.float32)
    completion_mask = torch.ones(B, T, device=device, dtype=torch.int32)
    completion_mask[0, -1] = 0
    loss_upstream = torch.randn(B, T, device=device, dtype=torch.float32)
    kl_upstream = torch.randn(B, T, device=device, dtype=torch.float32)

    ref_logits = logits.detach().clone().float().requires_grad_(True)
    ref_loss, ref_kl = grpo_loss_torch(
        ref_logits, ref_logp, input_ids, advantages, beta=0.04, completion_mask=completion_mask, save_kl=True,
    )
    ((ref_loss * loss_upstream).sum() + (ref_kl * kl_upstream).sum()).backward()

    tri_logits = logits.detach().clone().requires_grad_(True)
    tri_loss, tri_kl = fused_grpo_loss(
        tri_logits,
        ref_logp,
        input_ids,
        advantages,
        beta=0.04,
        completion_mask=completion_mask,
        save_kl=True,
        inplace=inplace,
    )
    ((tri_loss * loss_upstream).sum() + (tri_kl * kl_upstream).sum()).backward()

    assert torch.isfinite(tri_loss).all()
    assert torch.isfinite(tri_kl).all()
    assert torch.isfinite(tri_logits.grad).all()

    tol = 1e-4 if dtype == torch.float32 else 3e-3
    assert_close("loss", ref_loss, tri_loss, tol)
    assert_close("kl", ref_kl, tri_kl, tol)
    assert_close("dlogits", ref_logits.grad, tri_logits.grad, tol)


@pytest.mark.parametrize(
    ("dtype", "beta", "save_kl", "inplace"),
    [
        (torch.float32, 0.0, False, False),
        (torch.float32, 0.0, True, True),
        (torch.bfloat16, 0, False, True),
        (torch.bfloat16, 0, True, False),
    ],
    ids=[
        "fp32-float0-nosave-oop",
        "fp32-float0-savekl-ip",
        "bf16-int0-nosave-ip",
        "bf16-int0-savekl-oop",
    ],
)
def test_fused_grpo_beta_zero_skips_overflowing_kl(
    dtype: torch.dtype,
    beta: float,
    save_kl: bool,
    inplace: bool,
):
    device_torch_lib.manual_seed(42)
    B, T, V = 2, 2, 16
    logits = torch.full((B, T + 1, V), -100.0, device=device, dtype=dtype)
    logits[:, :, 1] = 0.0
    input_ids = torch.zeros((B, T + 2), device=device, dtype=torch.long)
    ref_logp = torch.full((B, T), -1.0, device=device, dtype=torch.float32)
    advantages = torch.tensor([1.0, -1.0], device=device, dtype=torch.float32)
    completion_mask = torch.tensor([[1, 0], [1, 1]], device=device, dtype=torch.int32)
    dy = torch.randn(B, T, device=device, dtype=torch.float32)

    ref_logits = logits.detach().clone().float().requires_grad_(True)
    ref_out = grpo_loss_torch(
        ref_logits,
        ref_logp,
        input_ids,
        advantages,
        beta=beta,
        completion_mask=completion_mask,
        save_kl=save_kl,
    )
    if save_kl:
        ref_loss, ref_kl = ref_out
    else:
        ref_loss = ref_out
    ref_loss.backward(dy.float())

    tri_logits = logits.detach().clone().requires_grad_(True)
    tri_out = fused_grpo_loss(
        tri_logits,
        ref_logp,
        input_ids,
        advantages,
        beta=beta,
        completion_mask=completion_mask,
        save_kl=save_kl,
        inplace=inplace,
    )
    if save_kl:
        tri_loss, tri_kl = tri_out
    else:
        tri_loss = tri_out
    tri_loss.backward(dy)

    expected_loss = -advantages[:, None] * completion_mask
    tol = 1e-4 if dtype == torch.float32 else 3e-3
    assert torch.isfinite(tri_loss).all()
    assert_close("loss", expected_loss, tri_loss, tol)
    assert_close("ref_loss", ref_loss, tri_loss, tol)
    if save_kl:
        assert torch.isposinf(tri_kl[completion_mask == 1]).all()
        assert torch.isposinf(ref_kl[completion_mask == 1]).all()
        assert (tri_kl[completion_mask == 0] == 0).all()

    assert torch.isfinite(tri_logits.grad).all()
    assert (tri_logits.grad[:, :-1][completion_mask == 0] == 0).all()
    assert (tri_logits.grad[:, -1, :] == 0).all()
    assert_close("dlogits", ref_logits.grad, tri_logits.grad, tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_grpo_beta_zero_save_kl_backward(dtype: torch.dtype):
    device_torch_lib.manual_seed(42)
    B, T, V = 2, 5, 17
    logits = torch.randn(B, T + 1, V, device=device, dtype=dtype)
    ref_logp = -torch.rand(B, T, device=device, dtype=torch.float32)
    input_ids = torch.randint(0, V, (B, T + 3), device=device)
    advantages = torch.randn(B, device=device, dtype=torch.float32)
    completion_mask = torch.ones(B, T, device=device, dtype=torch.int32)
    completion_mask[0, -1] = 0
    loss_upstream = torch.randn(B, T, device=device, dtype=torch.float32)
    kl_upstream = torch.randn_like(loss_upstream)

    ref_logits = logits.detach().clone().float().requires_grad_(True)
    ref_loss, ref_kl = grpo_loss_torch(
        ref_logits, ref_logp, input_ids, advantages, beta=0.0, completion_mask=completion_mask, save_kl=True,
    )
    ((ref_loss * loss_upstream).sum() + (ref_kl * kl_upstream).sum()).backward()

    tri_logits = logits.detach().clone().requires_grad_(True)
    tri_loss, tri_kl = fused_grpo_loss(
        tri_logits, ref_logp, input_ids, advantages, beta=0.0, completion_mask=completion_mask, save_kl=True, inplace=False,
    )
    ((tri_loss * loss_upstream).sum() + (tri_kl * kl_upstream).sum()).backward()

    tol = 1e-4 if dtype == torch.float32 else 3e-3
    assert_close("loss", ref_loss, tri_loss, tol)
    assert_close("kl", ref_kl, tri_kl, tol)
    assert_close("dlogits", ref_logits.grad, tri_logits.grad, tol)
