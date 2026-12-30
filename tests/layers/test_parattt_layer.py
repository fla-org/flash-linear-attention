# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.layers.parattt import ParaTTT
from fla.models.cache_utils import Cache
from fla.ops.parattt import naive_recurrent_parattt
from fla.utils import assert_close, device


def naive_layer(layer: ParaTTT, x: torch.Tensor) -> torch.Tensor:
    """The layer on dense inputs: the exact recurrence of the memory and a masked softmax for the attention branch."""
    B, T, _ = x.shape
    H, K, V = layer.num_heads, layer.head_k_dim, layer.head_v_dim
    q = layer.q_conv1d(layer.q_proj(x))[0].view(B, T, H, K)
    k = layer.k_conv1d(layer.k_proj(x))[0].view(B, T, H, K)
    v = layer.v_conv1d(layer.v_proj(x))[0].view(B, T, H, V)
    lr_hidden, lr_readout = layer.lr_proj(x).sigmoid().chunk(2, dim=-1)
    o, _ = naive_recurrent_parattt(
        q=layer.q_norm(q),
        k=layer.k_norm(k),
        v=v,
        g=-layer.A_log.exp() * F.softplus(layer.a_proj(x) + layer.dt_bias),
        lr_readout=lr_readout,
        lr_hidden=lr_hidden,
        W1=layer.W1,
        b1=layer.b1,
        W2=layer.W2,
        gain=layer.log_gain.exp(),
        readout=layer.readout,
        update_hidden=layer.num_iters > 0,
    )
    o = layer.o_norm(o)
    if layer.swa_window_size is not None:
        if layer.swa_norm:
            q, k, v = layer.swa_q_norm(q), layer.swa_k_norm(k), layer.swa_v_norm(v)
        t = torch.arange(T, device=x.device)
        angle = t[:, None, None] * layer.swa_rope_theta ** (-torch.arange(0, K, 2, device=x.device) / K)
        q, k = (
            torch.cat([x1 * angle.cos() - x2 * angle.sin(), x1 * angle.sin() + x2 * angle.cos()], -1)
            for x1, x2 in (q.chunk(2, dim=-1), k.chunk(2, dim=-1))
        )
        visible = (t[None] <= t[:, None]) & (t[None] > t[:, None] - layer.swa_window_size)
        scores = torch.einsum('bthk,bshk->bhts', q, k) * K ** -0.5
        o = o + torch.einsum('bhts,bshv->bthv', scores.masked_fill(~visible, float('-inf')).softmax(-1), v)
    return layer.o_proj(o.flatten(-2, -1))


@torch.no_grad()
@pytest.mark.parametrize(
    ('readout', 'num_iters', 'swa_window_size', 'swa_norm'),
    [
        pytest.param(*test, id="{}-N{}-window{}-norm{}".format(*test))
        for test in [
            ('centered', 0, None, False),
            ('centered', 40, None, False),
            ('uncentered', 40, 7, False),
            ('zero', 40, 100, True),
        ]
    ],
)
def test_layer(readout: str, num_iters: int, swa_window_size: int | None, swa_norm: bool):
    # cached decoding follows the exact recurrence, and so does a full forward pass at the fixed point,
    # which T undamped iterations reach (as does a frozen hidden layer, num_iters=0)
    torch.manual_seed(42)
    B, T, H, D = 2, 40, 2, 32
    layer = ParaTTT(
        hidden_size=H * D,
        head_dim=D,
        num_heads=H,
        num_iters=num_iters,
        damping=1.0,
        readout=readout,
        swa_window_size=swa_window_size,
        swa_norm=swa_norm,
        layer_idx=0,
    ).to(device).eval()
    layer.b1.normal_(std=0.1)
    layer.log_gain.normal_(std=0.2)
    if layer.W2 is not None:
        layer.W2.normal_(std=0.1)
    if swa_norm:
        for norm in (layer.swa_q_norm, layer.swa_k_norm, layer.swa_v_norm):
            norm.weight.normal_(mean=2.0, std=0.3)
    x = torch.randn(B, T, H * D, device=device)

    ref = naive_layer(layer, x)
    past_key_values = Cache()
    stepwise = torch.cat([layer(x[:, t:t + 1], past_key_values=past_key_values, use_cache=True)[0] for t in range(T)], 1)
    assert_close('stepwise', ref, stepwise, 1e-3)
    assert_close('full', ref, layer(x)[0], 0.01)


@torch.no_grad()
@pytest.mark.parametrize(
    ('padding', 'swa_norm'),
    [
        pytest.param(*test, id="{}-norm{}".format(*test))
        for test in [
            ('left', False),
            ('left', True),
            ('right', True),
        ]
    ],
)
def test_swa_cache_padding(padding: str, swa_norm: bool):
    # a padded batch that is prefilled and then continued token by token matches its sequences processed alone,
    # for windows that are shorter and longer than the sequences
    torch.manual_seed(42)
    B, T, H, D, window_size, num_new = 3, 40, 2, 32, 24, 30
    # T undamped iterations reach the fixed point, where the prefill agrees with the exact recurrence
    layer = ParaTTT(
        hidden_size=H * D,
        head_dim=D,
        num_heads=H,
        num_iters=T,
        damping=1.0,
        swa_window_size=window_size,
        swa_norm=swa_norm,
        layer_idx=0,
    ).to(device).eval()
    layer.W2.normal_(std=0.1)
    if swa_norm:
        for norm in (layer.swa_q_norm, layer.swa_k_norm, layer.swa_v_norm):
            norm.weight.normal_(mean=2.0, std=0.3)
    lengths = [T, 9, 30]
    x = torch.randn(B, T + num_new, H * D, device=device)
    attention_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    prompt = torch.zeros(B, T, H * D, device=device)
    for b, length in enumerate(lengths):
        positions = slice(T - length, T) if padding == 'left' else slice(0, length)
        attention_mask[b, positions] = True
        prompt[b, positions] = x[b, :length]

    def decode(prompt, attention_mask, new):
        past_key_values = Cache()
        o = [layer(prompt, attention_mask=attention_mask, past_key_values=past_key_values, use_cache=True)[0]]
        for t in range(new.shape[1]):
            o.append(layer(new[:, t:t + 1], past_key_values=past_key_values, use_cache=True)[0])
        return o[0], torch.cat(o[1:], 1)

    o_prompt, o_new = decode(prompt, attention_mask, x[:, T:])
    for b, length in enumerate(lengths):
        ref_prompt, ref_new = decode(x[b:b + 1, :length], None, x[b:b + 1, T:])
        assert_close('prompt', ref_prompt, o_prompt[b:b + 1][attention_mask[b:b + 1]].unsqueeze(0), 1e-3)
        assert_close('new', ref_new, o_new[b:b + 1], 1e-3)
        # the same tokens one at a time from an empty cache
        full = torch.cat([x[b:b + 1, :length], x[b:b + 1, T:]], 1)
        past_key_values = Cache()
        stepwise = torch.cat([
            layer(full[:, t:t + 1], past_key_values=past_key_values, use_cache=True)[0] for t in range(full.shape[1])
        ], 1)
        assert_close('stepwise', stepwise[:, length:], o_new[b:b + 1], 0.01)


@torch.no_grad()
@pytest.mark.parametrize('T', [1, 8], ids=['T1', 'T8'])
def test_empty_row(T: int):
    # rows of a padded batch without any token leave the other rows as they are on their own
    torch.manual_seed(42)
    layer = ParaTTT(
        hidden_size=64,
        head_dim=32,
        num_heads=2,
        num_iters=T,
        damping=1.0,
        swa_window_size=4,
    ).to(device).eval()
    layer.W2.normal_(std=0.1)
    x = torch.randn(4, T, 64, device=device)
    attention_mask = torch.ones(4, T, dtype=torch.bool, device=device)
    attention_mask[0] = attention_mask[3] = False
    o, _, _ = layer(x, attention_mask=attention_mask)
    for b in (1, 2):
        assert_close(f'o[{b}]', layer(x[b:b + 1])[0], o[b:b + 1], 0.005)


def test_cache_unsupported():
    torch.manual_seed(42)
    layer = ParaTTT(hidden_size=64, head_dim=32, num_heads=2, layer_idx=0).to(device)
    x = torch.randn(2, 9, 64, device=device)
    past_key_values = Cache()
    with torch.no_grad():
        layer(x[:, :8], past_key_values=past_key_values, use_cache=True)

    with pytest.raises(NotImplementedError, match='continue a cached state'):
        layer(x[:, 8:], attention_mask=x.new_zeros(2, 1), past_key_values=past_key_values, use_cache=True)
    with pytest.raises(ValueError, match='The state holds 2 sequences'):
        layer(x[:1, 8:], past_key_values=past_key_values, use_cache=True)
    # the exact recurrence has no backward pass, whether or not the call updates the cache
    for use_cache in (False, True):
        o, _, _ = layer(x[:, 8:], past_key_values=past_key_values, use_cache=use_cache)
        with pytest.raises(NotImplementedError, match='inference-only'):
            o.sum().backward()


def test_unsupported_sizes():
    # the chunkwise kernels take keys of at most 256 dimensions, which the features of the memory are to its readout
    with pytest.raises(ValueError, match='memory_dim'):
        ParaTTT(hidden_size=64, head_dim=32, num_heads=2, memory_dim=512)
    with pytest.raises(ValueError, match='head_dim'):
        ParaTTT(hidden_size=1024, head_dim=512, num_heads=2)


@torch.no_grad()
def test_reset_parameters():
    # every parameter of the memory is initialized again, including the decay parameters
    torch.manual_seed(42)
    layer = ParaTTT(hidden_size=64, head_dim=32, num_heads=2).to(device)
    names = ('A_log', 'dt_bias', 'W1', 'b1', 'log_gain', 'W2')
    for name in names:
        getattr(layer, name).fill_(float('nan'))
    layer.reset_parameters()
    for name in names:
        assert torch.isfinite(getattr(layer, name)).all(), name
    # the decay of a token lies between exp(-16 * softplus(dt)) and 1, with dt in [0.001, 0.1]
    assert (layer.A_log.exp() <= 16).all()
    assert ((F.softplus(layer.dt_bias) >= 1e-3 - 1e-6) & (F.softplus(layer.dt_bias) <= 0.1 + 1e-6)).all()


def test_iteration_options():
    # the options of the iteration reach the kernels: each changes the outputs, the gradient damping only the gradients
    torch.manual_seed(42)
    x = torch.randn(2, 50, 64, device=device)

    def run(**options):
        torch.manual_seed(42)
        layer = ParaTTT(hidden_size=64, head_dim=32, num_heads=2, **options).to(device)
        with torch.no_grad():
            layer.W2.normal_(std=0.1)
        o, _, _ = layer(x)
        grad, = torch.autograd.grad(o.square().sum(), layer.v_proj.weight)
        return o, grad

    o, grad = run(hidden_grad_damping=None)
    for options in (dict(num_iters=3), dict(damping=0.5), dict(memory_dim=48)):
        assert not torch.allclose(o, run(hidden_grad_damping=None, **options)[0], atol=1e-4), options
    o_damped, grad_damped = run(hidden_grad_damping=1.0)
    assert torch.equal(o, o_damped)
    assert not torch.allclose(grad, grad_damped, rtol=1e-3)


@pytest.mark.parametrize(
    ('swa_window_size', 'T'),
    [
        # a single token without autograd takes the convolution step that updates its cache in place
        pytest.param(None, 1, id='memory-T1'),
        # the attention branch continues from its cached positions, keys and values
        pytest.param(8, 5, id='window8-T5'),
    ],
)
def test_use_cache_false_preserves_cache(swa_window_size: int | None, T: int):
    """`use_cache=False` leaves empty and populated caches untouched: it reads a populated cache without updating it."""
    torch.manual_seed(42)
    layer = ParaTTT(
        hidden_size=64,
        head_dim=32,
        num_heads=2,
        layer_idx=0,
        swa_window_size=swa_window_size,
        swa_norm=swa_window_size is not None,
    ).to(device)
    with torch.no_grad():
        layer.W2.normal_(std=0.1)

    prefix = torch.randn(2, 12, 64, device=device)
    probe = torch.randn(2, T, 64, device=device, requires_grad=True)
    tail = torch.randn(2, 4, 64, device=device)

    # 1. Empty cache: `use_cache=False` neither populates the cache nor blocks backward,
    #    and a later `use_cache=True` prefill matches a fresh cache.
    empty_cache = Cache()
    out_empty, _, _ = layer(probe, past_key_values=empty_cache, use_cache=False)
    out_empty.sum().backward()
    assert probe.grad is not None and torch.isfinite(probe.grad).all()
    assert len(empty_cache) == 0
    assert empty_cache.get_seq_length() == 0

    fresh_cache = Cache()
    with torch.no_grad():
        o_after_empty, _, _ = layer(prefix, past_key_values=empty_cache, use_cache=True)
        o_fresh, _, _ = layer(prefix, past_key_values=fresh_cache, use_cache=True)
        assert_close('prefill_after_use_cache_false', o_fresh, o_after_empty, 1e-6)

    # 2. Populated cache: `use_cache=False` continues it as `use_cache=True` does,
    #    leaves every cached tensor and token count unchanged, and does not perturb subsequent `use_cache=True` decoding.
    state = empty_cache[0]
    saved_rec = [s.clone() for s in state['recurrent_state']]
    saved_conv = [s.clone() for s in state['conv_state']]
    saved_attn = [s.clone() for s in state['attn_state']] if state['attn_state'] is not None else None
    saved_seen = empty_cache.get_seq_length()

    with torch.no_grad():
        out_pop, _, _ = layer(probe, past_key_values=empty_cache, use_cache=False)
        # a cache in the legacy format reaches the layer as a tuple
        out_legacy, _, _ = layer(probe, past_key_values=empty_cache.to_legacy_cache(), use_cache=False)
        assert_close('use_cache_false_legacy', out_pop, out_legacy, 1e-6)

    state = empty_cache[0]
    assert empty_cache.get_seq_length() == saved_seen
    for s0, s1 in zip(saved_rec, state['recurrent_state']):
        assert torch.equal(s0, s1)
    for c0, c1 in zip(saved_conv, state['conv_state']):
        assert torch.equal(c0, c1)
    if saved_attn is not None:
        for a0, a1 in zip(saved_attn, state['attn_state']):
            assert torch.equal(a0, a1)

    with torch.no_grad():
        o_pop_cached, _, _ = layer(probe, past_key_values=empty_cache, use_cache=True)
        layer(probe, past_key_values=fresh_cache, use_cache=True)
        assert_close('use_cache_false_continuation', o_pop_cached, out_pop, 1e-6)
        o_cont_after, _, _ = layer(tail, past_key_values=empty_cache, use_cache=True)
        o_cont_fresh, _, _ = layer(tail, past_key_values=fresh_cache, use_cache=True)
        assert_close('decode_after_use_cache_false', o_cont_fresh, o_cont_after, 1e-6)
