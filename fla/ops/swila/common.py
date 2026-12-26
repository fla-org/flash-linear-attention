# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Portions of this file are adapted from SwiLA:
#   Copyright (c) 2026 Hyun Dong Lee

import triton
import triton.language as tl

from fla.utils import IS_NVIDIA_HOPPER

EPS = tl.constexpr(1e-8)
NUM_WARPS = [1, 2, 4] if IS_NVIDIA_HOPPER else [1, 2, 4, 8]
BWD_BV_LIST = [8, 16, 32, 64]


# expert routing
@triton.jit
def expert_softmax(logits):
    maximum = tl.max(logits, axis=1)
    maximum = tl.where(maximum == float('-inf'), 0.0, maximum)
    exps = tl.exp(logits - maximum[:, None])
    return exps / tl.maximum(tl.sum(exps, axis=1)[:, None], EPS)


@triton.jit
def load_router_logits(p_pi_k, p_pi_q, m_ve):
    b_pi_k = tl.load(p_pi_k, mask=m_ve, other=0).to(tl.float32)
    b_pi_q = tl.load(p_pi_q, mask=m_ve, other=0).to(tl.float32)
    return b_pi_k, b_pi_q


@triton.jit
def compute_router_probs(b_pi_k, b_pi_q, b_u, E: tl.constexpr):
    if E == 1:
        b_r = tl.full(b_u.shape, 1.0, tl.float32)
        return b_r, b_r
    b_r = expert_softmax(b_pi_k - 0.5 * (b_u * b_u))
    b_rho = expert_softmax(b_pi_q)
    return b_r, b_rho


# online mutual information loss
@triton.jit
def router_entropy(p):
    return -tl.sum(p * tl.log(p + EPS), axis=1)


@triton.jit
def init_mi_stats(BV: tl.constexpr, E: tl.constexpr):
    p_sum = tl.zeros([BV, E], tl.float32)
    entropy_sum = tl.zeros([BV], tl.float32)
    return p_sum, entropy_sum, tl.zeros_like(p_sum), tl.zeros_like(entropy_sum)


@triton.jit
def kahan_add(total, error, value):
    # compensation limits drift when the two entropies nearly cancel over long sequences
    y = value - error
    updated = total + y
    return updated, (updated - total) - y


@triton.jit
def update_mi_stats(p, stats):
    p_sum, entropy_sum, p_error, entropy_error = stats
    p_sum, p_error = kahan_add(p_sum, p_error, p)
    entropy_sum, entropy_error = kahan_add(entropy_sum, entropy_error, router_entropy(p))
    return p_sum, entropy_sum, p_error, entropy_error


@triton.jit
def compute_mean_and_negative_mi(stats, length):
    p_sum, entropy_sum, _, _ = stats
    # fully padded rows have zero sums and contribute zero MI
    length = tl.maximum(length, 1.0)
    mean = p_sum / length
    return mean, entropy_sum / length - router_entropy(mean)


@triton.jit
def mi_loss_bwd(p, mean, factor):
    # differentiate -p log(p + eps) including the finite slope at zero
    dp = tl.log(p + EPS) + p / (p + EPS)
    dm = tl.log(mean + EPS) + mean / (mean + EPS)
    return factor * (dm - dp)


# backward autotuning and gradient reduction
def prune_bwd_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    max_bv = max(min(BWD_BV_LIST), triton.next_power_of_2(args['V']))
    # avoid oversized BV=64 state tiles on Hopper
    if IS_NVIDIA_HOPPER and args['BK'] * args['E'] >= 256:
        max_bv = min(max_bv, 32)
    return [config for config in configs if config.kwargs['BV'] <= max_bv]


@triton.jit(do_not_specialize=['n'])
def fused_recurrent_swila_bwd_kernel_reduce(partials, dx, n, NV: tl.constexpr, BLOCK: tl.constexpr):
    n = n.to(tl.int64)
    o_x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m_x = o_x < n
    b_dx = tl.zeros([BLOCK], tl.float32)
    for i_v in tl.range(0, NV, num_stages=3):
        b_dx += tl.load(partials + i_v * n + o_x, mask=m_x, other=0)
    tl.store(dx + o_x, b_dx, mask=m_x)
