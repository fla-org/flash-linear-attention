# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import copy
import inspect

import pytest
import torch
from torch import nn

from fla.layers.kda import KimiDeltaAttention
from fla.models.cache_utils import Cache
from fla.models.kda import KDAConfig
from fla.utils import assert_close, device


def _measure_non_param_saved_bytes(fn, module: nn.Module) -> tuple[int, list[torch.Tensor]]:
    param_ptrs = {p.untyped_storage().data_ptr() for p in module.parameters()}
    seen: dict[tuple[int, int], int] = {}
    raw_saved: list[torch.Tensor] = []

    def pack_hook(t: torch.Tensor):
        raw_saved.append(t)
        st = t.untyped_storage()
        ptr, nbytes = st.data_ptr(), st.nbytes()
        if ptr not in param_ptrs and nbytes > 0:
            seen[(ptr, nbytes)] = nbytes
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
        out = fn()
    del out
    return sum(seen.values()), raw_saved


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'D', 'expand_v', 'safe_gate', 'allow_neg_eigval', 'conv_bias', 'cu_seqlens', 'dtype'),
    [
        pytest.param(
            *case,
            id=(
                f"B{case[0]}-T{case[1]}-H{case[2]}-HV{case[3]}-D{case[4]}-ev{case[5]}"
                f"-safe{case[6]}-neg{case[7]}-varlen{case[9] is not None}-{case[10]}"
            ),
        )
        for case in [
            (2, 128, 4, 4, 64, 1.0, False, False, False, None, torch.bfloat16),
            (2, 99, 4, 4, 64, 2.0, True, False, True, None, torch.bfloat16),
            (1, 160, 2, 4, 64, 1.0, False, True, False, [0, 50, 113, 160], torch.bfloat16),
            (1, 130, 2, 4, 64, 2.0, True, False, False, [0, 64, 65, 130], torch.float16),
        ]
    ],
)
def test_kda_recompute_activations_parity(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    expand_v: float,
    safe_gate: bool,
    allow_neg_eigval: bool,
    conv_bias: bool,
    cu_seqlens: list[int] | None,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    hidden_size = H * D
    kwargs = dict(
        hidden_size=hidden_size,
        expand_v=expand_v,
        head_dim=D,
        num_heads=H,
        num_v_heads=HV,
        conv_bias=conv_bias,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=-5.0 if safe_gate else None,
        layer_idx=0,
    )
    ref_layer = KimiDeltaAttention(**kwargs, recompute_activations=False).to(device=device, dtype=dtype).train()
    opt_layer = KimiDeltaAttention(**kwargs, recompute_activations=True).to(device=device, dtype=dtype).train()
    assert set(ref_layer.state_dict()) == set(opt_layer.state_dict())
    opt_layer.load_state_dict(copy.deepcopy(ref_layer.state_dict()), strict=True)

    x = torch.randn(B, T, hidden_size, device=device, dtype=dtype) * 0.5
    do = torch.randn_like(x) * 0.2
    cu = torch.tensor(cu_seqlens, device=device, dtype=torch.long) if cu_seqlens is not None else None
    call_kwargs = {'cu_seqlens': cu} if cu is not None else {}

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref, _, _ = ref_layer(x_ref, **call_kwargs)
    (y_ref * do).sum().backward()

    x_opt = x.detach().clone().requires_grad_(True)
    y_opt, _, _ = opt_layer(x_opt, **call_kwargs)
    (y_opt * do).sum().backward()

    tol = 5e-3 if dtype == torch.bfloat16 else 2e-3
    assert_close('y', y_ref, y_opt, tol)
    assert_close('dx', x_ref.grad, x_opt.grad, tol)
    for name, p_ref in ref_layer.named_parameters():
        p_opt = dict(opt_layer.named_parameters())[name]
        assert_close(f'd{name}', p_ref.grad, p_opt.grad, tol)


def test_kda_recompute_saved_memory_and_stateful_chunks():
    torch.manual_seed(42)
    B, T, H, D = 1, 512, 4, 64
    hidden_size = H * D
    cu = torch.tensor([0, 192, 512], device=device, dtype=torch.long)
    N = len(cu) - 1

    base = KimiDeltaAttention(
        hidden_size=hidden_size,
        expand_v=2.0,
        head_dim=D,
        num_heads=H,
        layer_idx=0,
        recompute_activations=False,
    ).to(device=device, dtype=torch.bfloat16).train()
    recomp = copy.deepcopy(base)
    recomp.recompute_activations = True

    x1 = torch.randn(B, T, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
    base_bytes, _ = _measure_non_param_saved_bytes(lambda: base(x1, cu_seqlens=cu)[0], base)
    recomp_bytes, raw_saved = _measure_non_param_saved_bytes(lambda: recomp(x1, cu_seqlens=cu)[0], recomp)

    # dropped: q_norm, k_norm, g_raw ([T, 256] bf16), v_conv, g_full, o_norm_out ([T, 512] bf16), plus q/k rstd
    expected_drop = T * (256 * 3 + 512 * 3) * 2 + 2 * T * H * 4
    assert base_bytes - recomp_bytes >= int(expected_drop * 0.95), (base_bytes, recomp_bytes, expected_drop)
    param_ids = {id(p) for p in recomp.parameters()}
    saved_param_ids = {id(t) for t in raw_saved if id(t) in param_ids}
    assert id(recomp.q_conv1d.weight) in saved_param_ids
    assert id(recomp.o_proj.weight) in saved_param_ids

    # multi-chunk stateful training with initial_state and conv_state gradients
    h0_init = torch.randn(N, H, D * 2, D, device=device, dtype=torch.float32) * 0.05
    c0_init = (
        torch.randn(N, hidden_size, 4, device=device, dtype=torch.bfloat16) * 0.05,
        torch.randn(N, hidden_size, 4, device=device, dtype=torch.bfloat16) * 0.05,
        torch.randn(N, hidden_size * 2, 4, device=device, dtype=torch.bfloat16) * 0.05,
    )
    x1_0 = x1.detach().clone()
    x2_0 = torch.randn_like(x1_0) * 0.3
    dy1, dy2 = torch.randn_like(x1_0) * 0.2, torch.randn_like(x1_0) * 0.2

    def _run_two_chunks(layer: KimiDeltaAttention):
        layer.zero_grad(set_to_none=True)
        xa = x1_0.clone().requires_grad_(True)
        xb = x2_0.clone().requires_grad_(True)
        h0 = h0_init.clone().requires_grad_(True)
        c0 = tuple(c.clone().requires_grad_(True) for c in c0_init)
        cache = Cache()
        cache.update(recurrent_state=h0, conv_state=c0, layer_idx=0, offset=0)
        ya, _, cache = layer(xa, past_key_values=cache, use_cache=True, cu_seqlens=cu)
        yb, _, cache = layer(xb, past_key_values=cache, use_cache=True, cu_seqlens=cu)
        st = cache[0]
        loss = (
            (ya.float() * dy1.float()).sum()
            + (yb.float() * dy2.float()).sum()
            + st['recurrent_state'].float().sum() * 1e-2
            + sum(c.float().sum() for c in st['conv_state']) * 1e-2
        )
        loss.backward()
        return ya.detach(), yb.detach(), xa.grad, xb.grad, h0.grad, c0[0].grad

    ref_outs = _run_two_chunks(base)
    opt_outs = _run_two_chunks(recomp)
    for name, ref_t, opt_t in zip(('ya', 'yb', 'dxa', 'dxb', 'dh0', 'dc0'), ref_outs, opt_outs):
        assert_close(name, ref_t, opt_t, 5e-3)


def test_kda_recompute_fallbacks_and_config_roundtrip():
    for cls in (KimiDeltaAttention, KDAConfig):
        params = list(inspect.signature(cls.__init__).parameters.values())
        assert params[-2].name == 'recompute_activations' and params[-2].default is False
        assert params[-1].kind == inspect.Parameter.VAR_KEYWORD

    cfg = KDAConfig(hidden_size=128, num_heads=2, head_dim=64, recompute_activations=True)
    restored = KDAConfig.from_dict(cfg.to_dict())
    assert restored.recompute_activations is True

    torch.manual_seed(42)
    x = torch.randn(2, 64, 128, device=device, dtype=torch.bfloat16, requires_grad=True)

    # autocast with fp32 parameters and partially frozen weights preserves fp32 gradients and None on frozen leaves
    ref_amp = KimiDeltaAttention(hidden_size=128, head_dim=64, num_heads=2, recompute_activations=False).to(device).train()
    opt_amp = copy.deepcopy(ref_amp)
    opt_amp.recompute_activations = True
    for mod in (ref_amp, opt_amp):
        mod.q_conv1d.weight.requires_grad_(False)
        mod.f_proj[1].weight.requires_grad_(False)
        mod.o_proj.weight.requires_grad_(False)
    do = torch.randn_like(x)
    x_r = x.detach().clone().requires_grad_(True)
    x_o = x.detach().clone().requires_grad_(True)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
        (ref_amp(x_r)[0] * do).sum().backward()
        (opt_amp(x_o)[0] * do).sum().backward()
    assert_close('dx_amp', x_r.grad, x_o.grad, 5e-3)
    for name, p_ref in ref_amp.named_parameters():
        p_opt = dict(opt_amp.named_parameters())[name]
        if not p_ref.requires_grad:
            assert p_opt.grad is None
        else:
            assert p_opt.grad.dtype == torch.float32
            assert_close(f'd{name}_amp', p_ref.grad, p_opt.grad, 5e-3)

    # use_short_conv=False and single-linear g_proj both fall back cleanly without breaking gradients
    layer = KimiDeltaAttention(
        hidden_size=128,
        head_dim=64,
        num_heads=2,
        use_short_conv=False,
        recompute_activations=True,
    ).to(device=device, dtype=torch.bfloat16).train()
    layer.g_proj = nn.Linear(128, 128, bias=False, device=device, dtype=torch.bfloat16)
    out, _, _ = layer(x)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # forward hooks on sub-modules are honored via automatic fallback
    hooked = KimiDeltaAttention(
        hidden_size=128,
        head_dim=64,
        num_heads=2,
        recompute_activations=True,
    ).to(device=device, dtype=torch.bfloat16).train()
    seen = {'called': 0}
    handle = hooked.q_conv1d.register_forward_hook(lambda *_: seen.__setitem__('called', seen['called'] + 1))
    try:
        x_h = x.detach().clone().requires_grad_(True)
        hooked(x_h)[0].sum().backward()
    finally:
        handle.remove()
    assert seen['called'] == 1
