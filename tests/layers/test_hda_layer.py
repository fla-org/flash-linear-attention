# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# HDA contributions (c) 2027 Vladislav Balashov (XRedMzK), available under MIT or CC BY 4.0.

import pytest
import torch
from torch.nn import functional as F

from fla import HydrogeniumDeltaAttention
from fla.layers import KimiDeltaAttention
from fla.models.cache_utils import Cache
from fla.ops.hda import HDAState, chunk_hda
from fla.ops.kda import naive_kda_gate
from fla.utils import IS_NVIDIA, assert_close, device


@pytest.mark.parametrize(
    'conv',
    [False, pytest.param(True, marks=pytest.mark.skipif(not IS_NVIDIA, reason='CUDA convolution'))],
)
@torch.no_grad()
def test_hda_cache(conv):
    torch.manual_seed(42)
    config = dict(hidden_size=128, num_heads=1, num_v_heads=2, head_dim=64, layer_idx=0, use_short_conv=conv)
    module = HydrogeniumDeltaAttention(**config)
    module.load_state_dict(KimiDeltaAttention(**config).state_dict(), strict=True)
    dtype = torch.bfloat16 if IS_NVIDIA else torch.float32
    module = module.to(device=device, dtype=dtype).eval()
    x = torch.randn(2, 70, 128, device=device, dtype=dtype)
    ref = module(x)[0]
    cache = Cache()
    prefix, _, returned = module(x[:, :-1], past_key_values=cache, use_cache=True)
    assert returned is cache and cache.get_seq_length() == 69
    assert isinstance(cache[0]['recurrent_state'], HDAState)
    order = torch.tensor([1, 0, 1], device=device)
    cache.reorder_cache(order)
    saved = [t.clone() for t in cache[0]['recurrent_state']]
    token = x[order, -1:]
    peek = module(token, past_key_values=cache, use_cache=False)[0]
    assert cache.get_seq_length() == 69
    assert all(torch.equal(x, y) for x, y in zip(saved, cache[0]['recurrent_state'], strict=True))
    suffix = module(token, past_key_values=cache, use_cache=True)[0]
    assert cache.get_seq_length() == 70
    torch.testing.assert_close(peek, suffix, atol=0, rtol=0)
    tol = 0.015 if IS_NVIDIA else 3e-5
    assert_close('prefill', ref[:, :-1], prefix, tol)
    assert_close('decode', ref[order, -1:], suffix, tol)


def test_hda_padding_and_backward():
    torch.manual_seed(42)
    module = HydrogeniumDeltaAttention(hidden_size=64, head_dim=64, num_heads=1, mode='fused_recurrent').to(device).eval()
    x = torch.randn(2, 13, 64, device=device, requires_grad=True)
    mask = torch.ones(2, 13, dtype=torch.long, device=device)
    mask[0, :4] = 0
    y, attention, cache = module(x, attention_mask=mask)
    assert attention is None and cache is None
    assert not y[0, :4].count_nonzero()
    ref = module(x[:1, 4:])[0]
    assert_close('unpadded', ref, y[:1, 4:], 3e-5)
    grads = torch.autograd.grad(y.sum(), (x, *module.parameters()))
    assert not grads[0][0, :4].count_nonzero()
    assert all(t.isfinite().all() for t in grads)
    with pytest.raises(ValueError, match='layer_idx'):
        module(x, past_key_values=Cache())
    with pytest.raises(ValueError, match='positive multiple'):
        HydrogeniumDeltaAttention(num_heads=2, num_v_heads=1)


@pytest.mark.skipif(not IS_NVIDIA, reason='CUDA fused decay')
def test_layer_bf16_gradients():
    torch.manual_seed(42)
    module = HydrogeniumDeltaAttention(hidden_size=128, head_dim=128, num_heads=1, num_v_heads=2)
    module = module.to(device=device, dtype=torch.bfloat16).eval()
    x = torch.randn(1, 153, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    params = (x, *module.parameters())

    def heads(z):
        return z.unflatten(-1, (-1, 128))

    q, k, v = (heads(F.silu(proj(x))) for proj in (module.q_proj, module.k_proj, module.v_proj))
    g = naive_kda_gate(heads(module.f_proj(x)), module.A_log, module.dt_bias)
    beta = module.b_proj(x).float().sigmoid()
    o = chunk_hda(q, k, v, g, beta, output_final_state=True)[0]
    ref = module.o_proj(module.o_norm(o, heads(module.g_proj(x))).flatten(-2))
    out = module(x, use_cache=False)[0]
    assert_close('output', ref, out, .007)
    refs = torch.autograd.grad(ref, params, dy)
    results = torch.autograd.grad(out, params, dy)
    for name, a, b in zip(('input', *dict(module.named_parameters())), refs, results, strict=True):
        assert_close(name, a, b, .008)
