# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from fla.layers.linear_attn import LinearAttention
from fla.models.cache_utils import Cache
from fla.ops.linear_attn import chunk_linear_attn, fused_chunk_linear_attn, fused_recurrent_linear_attn
from fla.ops.linear_attn.backends import TritonAscendLinearAttentionBackend
from fla.ops.linear_attn.naive import naive_chunk_linear_attn, naive_recurrent_linear_attn
from fla.utils import IS_NPU, assert_close, device


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'scale', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-scale{}-{}".format(*test))
        for test in [
            (1, 64, 1, 64, None, torch.float),
            (2, 512, 4, 60, None, torch.float),
            (3, 1024, 8, 128, 1., torch.float),
            (3, 1024, 8, 128, 0.1, torch.float),
            (3, 1024, 8, 128, None, torch.float),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    D: int,
    scale: float | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    h0 = torch.randn((B, H, D, D), dtype=torch.float, device=device).requires_grad_()
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    ref, ref_ht = naive_recurrent_linear_attn(q, k, v, scale=scale, initial_state=h0, output_final_state=True, normalize=False)
    ((ref * do).sum() + (ref_ht * dht).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_ht = fused_recurrent_linear_attn(q, k, v, scale=scale, initial_state=h0, output_final_state=True, normalize=False)
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dh0, h0.grad = h0.grad.clone(), None
    assert tri_dq.dtype == dtype, f'dq dtype {tri_dq.dtype} != input dtype {dtype}'
    assert tri_dk.dtype == dtype
    assert tri_dv.dtype == dtype

    assert_close('o', ref, tri, 0.001)
    assert_close('ht', ref_ht, tri_ht, 0.001)
    assert_close('dq', ref_dq, tri_dq, 0.001)
    assert_close('dk', ref_dk, tri_dk, 0.001)
    assert_close('dv', ref_dv, tri_dv, 0.001)
    assert_close('dh0', ref_dh0, tri_dh0, 0.001)

    out = torch.empty_like(v)
    with torch.no_grad():
        o_out, ht_out = fused_recurrent_linear_attn(
            q, k, v, scale=scale, initial_state=h0, output_final_state=True, normalize=False, out=out,
        )
    assert o_out.data_ptr() == out.data_ptr()
    assert_close('o_out', ref, o_out, 0.001)
    assert_close('ht_out', ref_ht, ht_out, 0.001)


@pytest.mark.parametrize('K', [16, 128])
def test_fused_recurrent_out(K: int):
    """Packed reverse decode must write the caller buffer, including when K spans two tiles."""
    q = torch.ones(1, 5, 2, K, device=device, requires_grad=True)
    k = torch.ones_like(q)
    v = torch.ones(1, 5, 2, 32, device=device)
    cu_seqlens = torch.tensor([0, 2, 2, 5], device=device)
    out = torch.empty_like(v, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match='inference-only'):
        fused_recurrent_linear_attn(q, k, v, out=out)
    with torch.no_grad():
        with pytest.raises(AssertionError, match='normalize'):
            fused_recurrent_linear_attn(q, k, v, normalize=True, out=out)
        with pytest.raises(AssertionError):
            fused_recurrent_linear_attn(q, k, v, out=torch.empty(1, 5, 2, 64, device=device)[..., ::2])
        result, state = fused_recurrent_linear_attn(q, k, v, 1 / K, None, True, True, False, cu_seqlens, out)
    assert result.data_ptr() == out.data_ptr()
    assert result.dtype == out.dtype
    assert (result == q.new_tensor([2, 1, 3, 2, 1]).view(1, 5, 1, 1)).all()
    assert (state == q.new_tensor([2, 0, 3]).view(3, 1, 1, 1)).all()


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'normalize', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-norm{}-{}".format(*test))
        for test in [
            (1, 128, 2, 64, False, torch.float),
            (2, 256, 4, 60, False, torch.float),
            (1, 128, 2, 64, True, torch.float),
            (2, 256, 4, 60, True, torch.float),
        ]
    ],
)
def test_naive_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    normalize: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn((B, T, H, D), dtype=dtype, device=device)
    k = torch.randn((B, T, H, D), dtype=dtype, device=device)
    v = torch.randn((B, T, H, D), dtype=dtype, device=device)

    ref, _ = naive_recurrent_linear_attn(q, k, v, normalize=normalize)
    tri = naive_chunk_linear_attn(q, k, v, normalize=normalize)

    assert_close('o', ref, tri, 1e-3)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        (1, 63, 1, 64, torch.bfloat16),
        (2, 500, 3, 60, torch.bfloat16),
        (3, 1000, 4, 64, torch.bfloat16),
        (2, 2048, 4, 256, torch.bfloat16),
    ],
)
@pytest.mark.smoke
def test_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    h0 = torch.randn((B, H, D, D), dtype=torch.float, device=device).requires_grad_()
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    ref, ref_ht = fused_recurrent_linear_attn(
        q.to(torch.float32),
        k.to(torch.float32),
        v.to(torch.float32),
        initial_state=h0,
        output_final_state=True,
        normalize=False,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_ht = chunk_linear_attn(
        q=q,
        k=k,
        v=v,
        initial_state=h0,
        output_final_state=True,
        normalize=False,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dh0, h0.grad = h0.grad.clone(), None
    assert tri_dq.dtype == dtype, f'dq dtype {tri_dq.dtype} != input dtype {dtype}'
    assert tri_dk.dtype == dtype
    assert tri_dv.dtype == dtype

    # Round the FP32 reference once to the public output dtype, as for the leaf gradients.
    assert tri.dtype == dtype
    assert_close('o', ref.to(dtype), tri, 0.001)
    assert_close('ht', ref_ht, tri_ht, 0.001)
    assert_close('dq', ref_dq, tri_dq, 0.001)
    assert_close('dk', ref_dk, tri_dk, 0.001)
    assert_close('dv', ref_dv, tri_dv, 0.001)
    assert_close('dh0', ref_dh0, tri_dh0, 0.001)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'D', 'dtype'),
    [
        (1, 63, 1, 64, torch.bfloat16),
        (2, 500, 3, 60, torch.bfloat16),
        (3, 1000, 4, 64, torch.bfloat16),
        (2, 2048, 4, 256, torch.bfloat16),
    ],
)
def test_fused_chunk(
    B: int,
    T: int,
    H: int,
    D: int,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    q = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    k = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=dtype, device=device).requires_grad_()
    h0 = torch.randn((B, H, D, D), dtype=torch.float, device=device).requires_grad_()
    do = torch.randn_like(v)
    dht = torch.randn_like(h0)

    ref, ref_ht = fused_recurrent_linear_attn(
        q.to(torch.float32),
        k.to(torch.float32),
        v.to(torch.float32),
        initial_state=h0,
        output_final_state=True,
        normalize=False,
    )
    ((ref * do).sum() + (ref_ht * dht).sum()).backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None
    ref_dh0, h0.grad = h0.grad.clone(), None

    tri, tri_ht = fused_chunk_linear_attn(
        q=q,
        k=k,
        v=v,
        initial_state=h0,
        output_final_state=True,
        normalize=False,
    )
    ((tri * do).sum() + (tri_ht * dht).sum()).backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None
    tri_dh0, h0.grad = h0.grad.clone(), None
    assert tri_dq.dtype == dtype, f'dq dtype {tri_dq.dtype} != input dtype {dtype}'
    assert tri_dk.dtype == dtype
    assert tri_dv.dtype == dtype

    # Round the FP32 reference once to the public output dtype, as for the leaf gradients.
    assert tri.dtype == dtype
    assert_close('o', ref.to(dtype), tri, 0.001)
    assert_close('ht', ref_ht, tri_ht, 0.001)
    assert_close('dq', ref_dq, tri_dq, 0.001)
    assert_close('dk', ref_dk, tri_dk, 0.001)
    assert_close('dv', ref_dv, tri_dv, 0.001)
    assert_close('dh0', ref_dh0, tri_dh0, 0.001)


@pytest.mark.parametrize(
    ('fn', 'B', 'T', 'split', 'H', 'D'),
    [
        pytest.param(fn, 2, 256, 128, 4, 64, id=f"{name}-split128")
        for fn, name in [
            (fused_recurrent_linear_attn, 'fused_recurrent'),
            (fused_chunk_linear_attn, 'fused_chunk'),
            (chunk_linear_attn, 'chunk'),
        ]
    ],
)
def test_normalize_split_resume(fn, B: int, T: int, split: int, H: int, D: int):
    """Splitting at `split` and resuming via the returned (kv_state, z_state)
    must reproduce the single-call output when normalize=True."""
    torch.manual_seed(42)
    q = torch.randn((B, T, H, D), dtype=torch.float32, device=device)
    k = torch.randn((B, T, H, D), dtype=torch.float32, device=device)
    v = torch.randn((B, T, H, D), dtype=torch.float32, device=device)

    o_full, _ = fn(q=q, k=k, v=v, output_final_state=True, normalize=True)

    o_a, state_a = fn(
        q=q[:, :split], k=k[:, :split], v=v[:, :split],
        output_final_state=True, normalize=True,
    )
    o_b, _ = fn(
        q=q[:, split:], k=k[:, split:], v=v[:, split:],
        initial_state=state_a, output_final_state=True, normalize=True,
    )
    o_split = torch.cat([o_a, o_b], dim=1)

    assert_close('o', o_full, o_split, 0.002)


@pytest.mark.parametrize(
    ('fn', 'B', 'T', 'H', 'D'),
    [
        pytest.param(fn, 2, 256, 4, 64, id=f"{name}-normgrad")
        for fn, name in [
            (fused_recurrent_linear_attn, 'fused_recurrent'),
            (fused_chunk_linear_attn, 'fused_chunk'),
            (chunk_linear_attn, 'chunk'),
        ]
    ],
)
def test_normalize_grad(fn, B: int, T: int, H: int, D: int):
    """Gradient parity for `normalize=True` against the naive recurrent reference.

    Regression test for the missing `dk` denominator-path contribution: pre-fix,
    `chunk_global_cumsum` had no autograd so the chain `k -> k_cum -> denom` was
    severed and `dk` collapsed to the numerator-only contribution.

    Uses strictly-positive q, k ( normalize=True is designed for);
    """
    torch.manual_seed(42)
    eps = 0.01
    q = (torch.randn((B, T, H, D), dtype=torch.float32, device=device).abs() + eps).requires_grad_()
    k = (torch.randn((B, T, H, D), dtype=torch.float32, device=device).abs() + eps).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=torch.float32, device=device).requires_grad_()
    do = torch.randn_like(v)

    ref, _ = naive_recurrent_linear_attn(q, k, v, normalize=True)
    (ref * do).sum().backward()
    ref_dq, q.grad = q.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dv, v.grad = v.grad.clone(), None

    tri, _ = fn(q=q, k=k, v=v, normalize=True)
    (tri * do).sum().backward()
    tri_dq, q.grad = q.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dv, v.grad = v.grad.clone(), None

    assert_close('o', ref, tri, 0.005)
    assert_close('dq', ref_dq, tri_dq, 0.005)
    assert_close('dk', ref_dk, tri_dk, 0.005)
    assert_close('dv', ref_dv, tri_dv, 0.005)


@pytest.mark.parametrize(
    ('fn', 'B', 'T', 'split', 'H', 'D'),
    [
        pytest.param(fn, 2, 256, 128, 4, 64, id=f"{name}-zinitgrad")
        for fn, name in [
            (fused_recurrent_linear_attn, 'fused_recurrent'),
            (fused_chunk_linear_attn, 'fused_chunk'),
            (chunk_linear_attn, 'chunk'),
        ]
    ],
)
def test_normalize_zinit_grad(fn, B: int, T: int, split: int, H: int, D: int):
    """Gradient parity when chaining via `(kv_state, z_state)`: splitting at
    `split` and resuming with the prior `z_state` as `z_init` must produce the
    same q/k/v gradients as a single-call run."""
    torch.manual_seed(42)
    eps = 0.01
    q = (torch.randn((B, T, H, D), dtype=torch.float32, device=device).abs() + eps).requires_grad_()
    k = (torch.randn((B, T, H, D), dtype=torch.float32, device=device).abs() + eps).requires_grad_()
    v = torch.randn((B, T, H, D), dtype=torch.float32, device=device).requires_grad_()
    do = torch.randn_like(v)

    o_full, _ = fn(q=q, k=k, v=v, normalize=True)
    (o_full * do).sum().backward()
    full_dq, q.grad = q.grad.clone(), None
    full_dk, k.grad = k.grad.clone(), None
    full_dv, v.grad = v.grad.clone(), None

    o_a, state_a = fn(
        q=q[:, :split], k=k[:, :split], v=v[:, :split],
        output_final_state=True, normalize=True,
    )
    o_b, _ = fn(
        q=q[:, split:], k=k[:, split:], v=v[:, split:],
        initial_state=state_a, normalize=True,
    )
    o_split = torch.cat([o_a, o_b], dim=1)
    (o_split * do).sum().backward()
    split_dq, q.grad = q.grad.clone(), None
    split_dk, k.grad = k.grad.clone(), None
    split_dv, v.grad = v.grad.clone(), None

    assert_close('o', o_full, o_split, 0.002)
    assert_close('dq', full_dq, split_dq, 0.005)
    assert_close('dk', full_dk, split_dk, 0.005)
    assert_close('dv', full_dv, split_dv, 0.005)


@pytest.mark.parametrize(
    ('fn', 'dtype'),
    [
        pytest.param(chunk_linear_attn, torch.bfloat16, id='chunk-bf16'),
        pytest.param(fused_chunk_linear_attn, torch.bfloat16, id='fused_chunk-bf16'),
        pytest.param(fused_recurrent_linear_attn, torch.bfloat16, id='fused_recurrent-bf16'),
    ],
)
def test_normalize_numerator_overflow(fn, dtype: torch.dtype):
    """With normalize=True, the unnormalized numerator must stay in float32 before dividing by z_state."""
    torch.manual_seed(42)
    shape = (1, 128, 1, 16)
    scale, split = 0.25, 64
    # q, k in [4, 4.1] and v in [16, 17] push the numerator past fp16's max (65504) from t=63 onward;
    # bf16 does not overflow here, so its cases verify pre-normalization mantissa precision instead
    q = (4 + torch.rand(shape, device=device) * 0.1).to(dtype).requires_grad_(True)
    k = (4 + torch.rand(shape, device=device) * 0.1).to(dtype).requires_grad_(True)
    v = (16 + torch.rand(shape, device=device)).to(dtype).requires_grad_(True)
    do = torch.randn_like(v)

    ref_q, ref_k, ref_v = (x.float().detach().requires_grad_(True) for x in (q, k, v))
    ref, ref_state = naive_recurrent_linear_attn(
        ref_q, ref_k, ref_v, scale=scale, output_final_state=True, normalize=True,
    )
    ref_grads = torch.autograd.grad((ref * do.float()).sum(), (ref_q, ref_k, ref_v))

    tri, tri_state = fn(q=q, k=k, v=v, scale=scale, output_final_state=True, normalize=True)
    assert tri.dtype == dtype
    assert torch.isfinite(tri).all(), 'o contains non-finite values'
    tri_grads = torch.autograd.grad((tri * do).sum(), (q, k, v))

    tri_a, state_a = fn(q=q[:, :split], k=k[:, :split], v=v[:, :split], scale=scale, output_final_state=True, normalize=True)
    tri_b, state_b = fn(
        q=q[:, split:], k=k[:, split:], v=v[:, split:],
        scale=scale, initial_state=state_a, output_final_state=True, normalize=True,
    )
    tri_split = torch.cat([tri_a, tri_b], dim=1)
    assert tri_split.dtype == dtype
    split_grads = torch.autograd.grad((tri_split * do).sum(), (q, k, v))

    assert_close('o', ref, tri, 0.005)
    assert_close('o_split', ref, tri_split, 0.005)
    assert_close('kv_state', ref_state[0], tri_state[0], 0.005)
    assert_close('z_state', ref_state[1], tri_state[1], 0.005)
    assert_close('kv_state_split', ref_state[0], state_b[0], 0.005)
    assert_close('z_state_split', ref_state[1], state_b[1], 0.005)
    for name, ref_grad, tri_grad, split_grad in zip(('dq', 'dk', 'dv'), ref_grads, tri_grads, split_grads):
        assert torch.isfinite(tri_grad).all(), f'{name} contains non-finite values'
        assert_close(name, ref_grad, tri_grad, 0.005)
        assert_close(f'{name}_split', ref_grad, split_grad, 0.005)


@pytest.mark.smoke
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('packed', [False, True], ids=['padded', 'packed'])
def test_layer_padding_grad(dtype: torch.dtype, packed: bool):
    torch.manual_seed(42)
    layer = LinearAttention(
        hidden_size=128,
        num_heads=2,
        feature_map='elu',
        norm_k=True,
        do_feature_map_norm=True,
        layer_idx=0,
    ).to(device=device, dtype=dtype)
    x = torch.randn(3, 73, 128, device=device, dtype=dtype, requires_grad=True)
    mask = torch.zeros(3, 73, device=device, dtype=torch.bool)
    mask[1, 7:72] = True
    mask[2, :67] = True
    cu_seqlens = torch.tensor([0, 0, 65, 132], device=device, dtype=torch.int32)

    refs = []
    for i in [1, 2]:
        ref, _, ref_cache = layer(x[i:i+1, mask[i]], past_key_values=Cache(), use_cache=True)
        refs.append(ref.squeeze(0))
    ref = torch.cat(refs)
    ref_z = ref_cache[0]['recurrent_state'][1][-1]

    cache = Cache()
    if packed:
        out = layer(x[mask].unsqueeze(0), past_key_values=cache, use_cache=True, cu_seqlens=cu_seqlens)[0].squeeze(0)
    else:
        out = layer(x, attention_mask=mask, past_key_values=cache, use_cache=True)[0]
        assert torch.count_nonzero(out[~mask]) == 0
        out = out[mask]
    z = cache[0]['recurrent_state'][1][-1]
    assert_close('o', ref, out, 1e-3)

    # a loss on the last sequence must not affect the preceding sequences
    do = torch.zeros_like(ref)
    do[65:] = torch.randn_like(ref[65:])
    inputs = {'x': x, **dict(layer.named_parameters())}
    ref_grads = torch.autograd.grad((ref * do).sum() + ref_z.sum(), tuple(inputs.values()))
    grads = torch.autograd.grad((out * do).sum() + z.sum(), tuple(inputs.values()))
    assert torch.count_nonzero(grads[0][~mask]) == 0
    assert torch.count_nonzero(grads[0][1]) == 0
    for name, ref_grad, grad in zip(inputs, ref_grads, grads):
        assert_close(f'd{name}', ref_grad, grad, 1e-3)

    out = layer(x, attention_mask=torch.zeros_like(mask))[0]
    assert torch.count_nonzero(out) == 0
    for grad in torch.autograd.grad(out.sum(), tuple(inputs.values())):
        assert torch.count_nonzero(grad) == 0


@pytest.mark.smoke
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('mode', ['chunk', 'fused_chunk', 'fused_recurrent'])
@pytest.mark.parametrize('lengths', [(0, 65, 67), (0, 0, 0)], ids=['mixed', 'empty'])
@torch.no_grad()
def test_layer_padding_cache(dtype: torch.dtype, mode: str, lengths: tuple[int, ...]):
    torch.manual_seed(42)
    layer = LinearAttention(
        mode=mode,
        hidden_size=128,
        num_heads=2,
        feature_map='elu',
        do_feature_map_norm=True,
        layer_idx=0,
    ).to(device=device, dtype=dtype)
    x = torch.randn(3, 73, 128, device=device, dtype=dtype)
    mask = torch.arange(73, device=device)[None] < torch.tensor(lengths, device=device)[:, None]

    out, _, cache = layer(x, attention_mask=mask, past_key_values=Cache(), use_cache=True)
    assert torch.count_nonzero(out[~mask]) == 0
    states = tuple(state.clone() for state in cache[0]['recurrent_state'])

    next_x = torch.randn(3, 1, 128, device=device, dtype=dtype)
    mask = torch.cat([mask, torch.zeros_like(mask[:, :1])], dim=1)
    layer(next_x, attention_mask=mask, past_key_values=cache, use_cache=True)
    for before, after in zip(states, cache[0]['recurrent_state']):
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
    next_out = layer(next_x, attention_mask=mask, past_key_values=cache, use_cache=True)[0]
    assert cache.get_seq_length(0) == x.shape[1] + 2

    for i, length in enumerate(lengths):
        ref_cache = Cache()
        if length:
            ref, _, ref_cache = layer(x[i:i+1, :length], past_key_values=ref_cache, use_cache=True)
            assert_close('o', ref, out[i:i+1, :length], 1e-3)
            for ref_state, state in zip(ref_cache[0]['recurrent_state'], states):
                assert_close('state', ref_state, state[i:i+1], 1e-3)
        else:
            for state in states:
                assert torch.count_nonzero(state[i]) == 0
        ref = layer(next_x[i:i+1], past_key_values=ref_cache, use_cache=True)[0]
        assert_close('decode', ref, next_out[i:i+1], 1e-3)


def _fake_attn_inputs(*, device_type: str = 'npu', dtype: torch.dtype = torch.float16,
                      ndim: int = 4, shape: tuple = (1, 64, 2, 64)) -> dict:
    tensor = SimpleNamespace(
        device=SimpleNamespace(type=device_type),
        dtype=dtype,
        ndim=ndim,
        shape=shape,
    )
    return {'q': tensor, 'k': tensor, 'v': tensor}


@pytest.mark.parametrize(
    ('inputs', 'expected'),
    [
        pytest.param(_fake_attn_inputs(), (True, None), id='npu-fp16'),
        pytest.param(_fake_attn_inputs(dtype=torch.bfloat16), (True, None), id='npu-bf16'),
        pytest.param(_fake_attn_inputs(dtype=torch.float32), (True, None), id='npu-fp32'),
        pytest.param(_fake_attn_inputs(device_type='cpu'), (False, 'q, k, and v must be on NPU'), id='cpu'),
        pytest.param(_fake_attn_inputs(dtype=torch.float64), (False, 'only fp16, bf16, and fp32 are supported'), id='fp64'),
        pytest.param(_fake_attn_inputs(ndim=3), (False, 'q, k, and v must be rank-4 tensors'), id='rank-3'),
    ],
)
def test_linear_attn_ascend_verifier(inputs, expected):
    backend = TritonAscendLinearAttentionBackend()
    assert backend.chunk_linear_attn_verifier(**inputs) == expected


def test_linear_attn_ascend_verifier_requires_all_inputs():
    backend = TritonAscendLinearAttentionBackend()
    assert backend.fused_chunk_linear_attn_verifier(q=None, k=None, v=None) == (False, 'q, k, and v are required')


@pytest.mark.parametrize('entry', [chunk_linear_attn, fused_chunk_linear_attn, fused_recurrent_linear_attn])
def test_linear_attn_ascend_verifier_rejects_unpacked_varlen(entry):
    backend = TritonAscendLinearAttentionBackend()
    inputs = _fake_attn_inputs(shape=(2, 64, 2, 64))
    inputs['cu_seqlens'] = torch.tensor([0, 32, 64])
    expected = (False, 'packed variable-length input requires B=1')
    assert backend.verify(entry.__name__, **inputs) == expected
    args = (inputs['q'], inputs['k'], inputs['v'], None, None, False)
    if entry is fused_recurrent_linear_attn:
        args += (False,)
    assert backend.verify(entry.__name__, *args, True, inputs['cu_seqlens']) == expected


def test_linear_attn_ascend_registration(run_python):
    run_python(
        """
        import inspect
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch

        from fla.ops.linear_attn import (
            chunk_linear_attn,
            fused_chunk_linear_attn,
            fused_recurrent_linear_attn,
        )
        from fla.ops.linear_attn.backends import triton_ascend
        from fla.ops.linear_attn.backends.triton_ascend import (
            fused_linear_attn,
            linear_attn,
            naive_chunk,
        )
        from fla.ops.linear_attn.naive import naive_chunk_linear_attn

        backend = triton_ascend.TritonAscendLinearAttentionBackend()
        tensor = SimpleNamespace(device=SimpleNamespace(type='npu'), dtype=torch.float16, ndim=4, shape=(1, 64, 1, 16))
        cpu = torch.ones(1, 64, 1, 16)

        entries = {
            'chunk_linear_attn': chunk_linear_attn,
            'fused_chunk_linear_attn': fused_chunk_linear_attn,
            'fused_recurrent_linear_attn': fused_recurrent_linear_attn,
            'naive_chunk_linear_attn': naive_chunk_linear_attn,
        }
        implementations = {
            'chunk_linear_attn': linear_attn.chunk_linear_attn,
            'fused_chunk_linear_attn': fused_linear_attn.fused_chunk_linear_attn,
            'fused_recurrent_linear_attn': fused_linear_attn.fused_recurrent_linear_attn,
            'naive_chunk_linear_attn': naive_chunk.naive_chunk_linear_attn,
        }
        fallbacks = {
            'chunk_linear_attn': 'fla.ops.linear_attn.chunk.chunk_simple_gla',
            'fused_chunk_linear_attn': 'fla.ops.linear_attn.fused_chunk.fused_chunk_simple_gla',
            'fused_recurrent_linear_attn': 'fla.ops.linear_attn.fused_recurrent.fused_recurrent_simple_gla',
            'naive_chunk_linear_attn': 'fla.ops.linear_attn.naive._naive_chunk_linear_attn',
        }
        for name, entry in entries.items():
            assert backend.get_implementation(name) is not None
            with (
                patch.object(type(backend), 'is_available', return_value=True) as available,
                patch.object(type(backend), name) as selected,
                patch(fallbacks[name], return_value=(cpu, None)) as default,
            ):
                assert entry(tensor, tensor, tensor) is selected.return_value
                selected.assert_called_once_with(tensor, tensor, tensor)
                default.assert_not_called()
                entry(cpu, cpu, cpu, normalize=False)
                default.assert_called_once()
                available.return_value = False
                entry(tensor, tensor, tensor, normalize=False)
                assert default.call_count == 2
                assert selected.call_count == 1

            expected = inspect.signature(entry).parameters
            actual = inspect.signature(implementations[name]).parameters
            assert expected.keys() == actual.keys(), name
            for parameter in expected:
                assert expected[parameter].kind == actual[parameter].kind, name
                assert expected[parameter].default == actual[parameter].default, name
        """,
        FLA_DISABLE_BACKEND_DISPATCH='0',
    )


@pytest.mark.parametrize(
    ('entry', 'packed'),
    [
        pytest.param(chunk_linear_attn, False, id='dense-chunk'),
        pytest.param(chunk_linear_attn, True, id='packed-chunk'),
        pytest.param(fused_chunk_linear_attn, True, id='packed-fused-chunk'),
        pytest.param(fused_recurrent_linear_attn, False, id='dense-recurrent'),
    ],
)
def test_linear_attn_launch_windows(monkeypatch, entry, packed):
    """Compare state and gradients across launch boundaries with an independent recurrent reference."""
    if IS_NPU:
        from fla.ops.linear_attn.backends.triton_ascend import (
            chunk_h,
            chunk_h_ascend,
            chunk_o,
            chunk_o_ascend_bwd,
            fused_linear_attn,
            global_cumsum,
        )
        from fla.utils.ascend_ub_manager import launch_grid_chunked

        # force multiple launches with small tensors, including a partial last window
        for module in (chunk_h, chunk_h_ascend, chunk_o, chunk_o_ascend_bwd, fused_linear_attn, global_cumsum):
            monkeypatch.setattr(module, 'launch_grid_chunked', partial(launch_grid_chunked, budget=3))

    torch.manual_seed(42)
    lengths = (65, 17, 2) if packed else (65, 65)
    B, T = (1, sum(lengths)) if packed else (len(lengths), lengths[0])
    H, D = 2, 32
    cu_seqlens = torch.tensor((0, *lengths), device=device).cumsum(0) if packed else None
    q = torch.rand(B, T, H, D, device=device, requires_grad=True)
    k = torch.rand_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    h0 = torch.randn(len(lengths), H, D, D, device=device, requires_grad=True)
    z0 = torch.rand(len(lengths), 1, H, D, device=device, requires_grad=True)

    def segments(tensor):
        return tensor.split(lengths, dim=1) if packed else tensor.split(1, dim=0)

    refs, states, sums = [], [], []
    for i, (qi, ki, vi) in enumerate(zip(segments(q), segments(k), segments(v))):
        ref, (state, z) = naive_recurrent_linear_attn(
            qi, ki, vi, initial_state=(h0[i:i + 1], z0[i:i + 1]), output_final_state=True, normalize=True,
        )
        refs.append(ref)
        states.append(state)
        sums.append(z)
    expected = (torch.cat(refs, dim=1 if packed else 0), torch.cat(states), torch.cat(sums))
    out, (ht, zt) = entry(q, k, v, initial_state=(h0, z0), output_final_state=True, normalize=True, cu_seqlens=cu_seqlens)
    actual = (out, ht, zt)
    for name, ref, result in zip(('o', 'ht', 'zt'), expected, actual):
        assert_close(name, ref, result, 0.001)
    grad_outputs = tuple(torch.randn_like(x) for x in expected)
    inputs = (q, k, v, h0, z0)
    ref_grads = torch.autograd.grad(expected, inputs, grad_outputs)
    grads = torch.autograd.grad(actual, inputs, grad_outputs)
    for name, ref, grad in zip(('dq', 'dk', 'dv', 'dh0', 'dz0'), ref_grads, grads):
        assert_close(name, ref, grad, 0.001)


@pytest.mark.parametrize(
    ('lengths', 'K', 'V'),
    [
        ((0, 65, 1, 0, 192, 63, 0), 32, 16),
        ((31, 1025, 0, 1087, 2), 32, 16),
        ((31, 1026, 0, 1087, 2), 64, 64),
    ],
)
@pytest.mark.parametrize('stateful', [False, True])
def test_linear_attn_packed_states(stateful: bool, lengths: tuple[int, ...], K: int, V: int):
    """Compare uneven, empty and partial segments against independent causal attention."""
    torch.manual_seed(42)
    H = 2
    q, k = [torch.randn(1, sum(lengths), H, K, device=device, requires_grad=True) for _ in range(2)]
    v = torch.randn(1, sum(lengths), H, V, device=device, requires_grad=True)
    h0 = torch.randn(len(lengths), H, K, V, device=device, requires_grad=True) if stateful else None
    cu = torch.tensor((0, *lengths), device=device).cumsum(0)
    out, ht = chunk_linear_attn(
        q=q,
        k=k,
        v=v,
        initial_state=h0,
        output_final_state=stateful,
        normalize=False,
        cu_seqlens=cu,
    )

    outputs, states = [], []
    segments = [x.transpose(1, 2).split(lengths, dim=2) for x in (q, k, v)]
    for i, (qi, ki, vi) in enumerate(zip(*segments)):
        if lengths[i] == 0:
            if stateful:
                states.append(h0[i])
            continue
        scores = (qi @ ki.transpose(-1, -2)).tril()
        value = scores @ vi
        if stateful:
            value = value + qi @ h0[i]
            states.append(h0[i] + ki[0].transpose(-1, -2) @ vi[0])
        outputs.append(value * (K ** -0.5))
    ref = torch.cat(outputs, dim=2).transpose(1, 2)
    assert_close('o', ref, out, 0.001)
    if stateful:
        assert_close('ht', torch.stack(states), ht, 0.001)
    else:
        assert ht is None
    inputs = (q, k, v, h0) if stateful else (q, k, v)
    expected = (ref, torch.stack(states)) if stateful else (ref,)
    actual = (out, ht) if stateful else (out,)
    grad_outputs = tuple(torch.randn_like(x) for x in expected)
    ref_grads = torch.autograd.grad(expected, inputs, grad_outputs)
    grads = torch.autograd.grad(actual, inputs, grad_outputs)
    for name, ref_grad, grad in zip(('dq', 'dk', 'dv', 'dh0'), ref_grads, grads):
        assert_close(name, ref_grad, grad, 0.001)


@pytest.mark.skipif(not IS_NPU, reason='Requires the NPU autocast context')
@pytest.mark.parametrize('name', ['chunk_linear_attn', 'fused_chunk_linear_attn', 'fused_recurrent_linear_attn'])
def test_linear_attn_ascend_autocast(name):
    """Autocast the activation tensors while retaining FP32 state and leaf gradients."""
    torch.manual_seed(42)
    entry = TritonAscendLinearAttentionBackend().get_implementation(name)
    q, k, v = [torch.rand(1, 2, 65, 32, device=device).transpose(1, 2).requires_grad_() for _ in range(3)]
    h0 = torch.randn(1, 2, 32, 32, device=device, requires_grad=True)
    with torch.autocast('npu', dtype=torch.float16):
        out, ht = entry(q, k, v, initial_state=h0, output_final_state=True, normalize=False)
    assert out.dtype == torch.float16
    assert ht.dtype == torch.float32
    grads = torch.autograd.grad((out, ht), (q, k, v, h0), (torch.ones_like(out), torch.ones_like(ht)))
    for grad in grads:
        assert grad.dtype == torch.float32
        assert torch.isfinite(grad).all()
