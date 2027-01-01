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


def _make_pair(dtype: torch.dtype | None = torch.bfloat16, **kwargs) -> tuple[KimiDeltaAttention, KimiDeltaAttention]:
    ref = KimiDeltaAttention(**kwargs, recompute_activations=False).to(device=device, dtype=dtype).train()
    opt = copy.deepcopy(ref)
    opt.recompute_activations = True
    return ref, opt


def _assert_grad_parity(ref: nn.Module, opt: nn.Module, tol: float, suffix: str = '', expect_dtype=None):
    opt_params = dict(opt.named_parameters())
    for name, p_ref in ref.named_parameters():
        p_opt = opt_params[name]
        if not p_ref.requires_grad:
            assert p_opt.grad is None
        else:
            if expect_dtype is not None:
                assert p_opt.grad.dtype == expect_dtype
            assert_close(f'd{name}{suffix}', p_ref.grad, p_opt.grad, tol)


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
    ref_layer, opt_layer = _make_pair(
        dtype=dtype,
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
    assert set(ref_layer.state_dict()) == set(opt_layer.state_dict())

    x = torch.randn(B, T, hidden_size, device=device, dtype=dtype) * 0.5
    do = torch.randn_like(x) * 0.2
    call_kwargs = {'cu_seqlens': torch.tensor(cu_seqlens, device=device, dtype=torch.long)} if cu_seqlens is not None else {}

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref, _, _ = ref_layer(x_ref, **call_kwargs)
    (y_ref * do).sum().backward()

    x_opt = x.detach().clone().requires_grad_(True)
    y_opt, _, _ = opt_layer(x_opt, **call_kwargs)
    (y_opt * do).sum().backward()

    tol = 5e-3 if dtype == torch.bfloat16 else 2e-3
    assert_close('y', y_ref, y_opt, tol)
    assert_close('dx', x_ref.grad, x_opt.grad, tol)
    _assert_grad_parity(ref_layer, opt_layer, tol)


def test_kda_recompute_saved_memory_and_stateful_chunks():
    torch.manual_seed(42)
    B, T, H, D = 1, 512, 4, 64
    hidden_size = H * D
    cu = torch.tensor([0, 192, 512], device=device, dtype=torch.long)
    N = len(cu) - 1

    base, recomp = _make_pair(hidden_size=hidden_size, expand_v=2.0, head_dim=D, num_heads=H, layer_idx=0)
    x1 = torch.randn(B, T, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
    base_bytes, _ = _measure_non_param_saved_bytes(lambda: base(x1, cu_seqlens=cu)[0], base)
    recomp_bytes, raw_saved = _measure_non_param_saved_bytes(lambda: recomp(x1, cu_seqlens=cu)[0], recomp)

    # dropped: q_norm, k_norm, g_raw ([T, key_dim] bf16), v_conv, g_full, o_norm_out ([T, value_dim] bf16), q/k rstd
    expected_drop = T * (base.key_dim * 3 + base.value_dim * 3) * 2 + 2 * T * H * 4
    assert base_bytes - recomp_bytes >= int(expected_drop * 0.95), (base_bytes, recomp_bytes, expected_drop)
    saved_param_ids = {id(t) for t in raw_saved if id(t) in {id(p) for p in recomp.parameters()}}
    for param in (
        recomp.q_conv1d.weight,
        recomp.f_proj[1].weight,
        recomp.g_proj[1].weight,
        recomp.o_norm.weight,
        recomp.o_proj.weight,
    ):
        assert id(param) in saved_param_ids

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
        xa, xb = x1_0.clone().requires_grad_(True), x2_0.clone().requires_grad_(True)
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

    for name, ref_t, opt_t in zip(('ya', 'yb', 'dxa', 'dxb', 'dh0', 'dc0'), _run_two_chunks(base), _run_two_chunks(recomp)):
        assert_close(name, ref_t, opt_t, 5e-3)

    # read-only cache semantics when use_cache=False (no conv_state overwrite or offset advance)
    ro_cache = Cache()
    recomp(x1_0, past_key_values=ro_cache, use_cache=True, cu_seqlens=cu)
    conv_before = tuple(c.clone() for c in ro_cache[0]['conv_state'])
    seen_before = ro_cache.get_seq_length(0)
    recomp(x2_0, past_key_values=ro_cache, use_cache=False, cu_seqlens=cu)
    assert ro_cache.get_seq_length(0) == seen_before
    for before, after in zip(conv_before, ro_cache[0]['conv_state']):
        assert after is not None and torch.equal(before, after)

    # state-only backward (do=None, dht!=None and do=None, dht=None, dconv!=None)
    for conv_only in (False, True):
        base.zero_grad(set_to_none=True)
        recomp.zero_grad(set_to_none=True)
        xr, xo = x1_0.clone().requires_grad_(True), x1_0.clone().requires_grad_(True)
        cr, co = Cache(), Cache()
        base(xr, past_key_values=cr, use_cache=True, cu_seqlens=cu)
        recomp(xo, past_key_values=co, use_cache=True, cu_seqlens=cu)
        loss_r = sum(c.float().sum() for c in cr[0]['conv_state']) if conv_only else cr[0]['recurrent_state'].float().sum()
        loss_o = sum(c.float().sum() for c in co[0]['conv_state']) if conv_only else co[0]['recurrent_state'].float().sum()
        loss_r.backward()
        loss_o.backward()
        assert_close(f'dx_state_only_{conv_only}', xr.grad, xo.grad, 5e-3)


def test_kda_recompute_amp_frozen_grads():
    torch.manual_seed(42)
    x = torch.randn(2, 64, 128, device=device, dtype=torch.bfloat16)
    do = torch.randn_like(x)
    ref, opt = _make_pair(dtype=None, hidden_size=128, head_dim=64, num_heads=2)

    # partially frozen weights cover need_dnorm=True, need_dlinear_w=False and selective conv/f_proj grads
    for mod in (ref, opt):
        for p in (mod.q_conv1d.weight, mod.f_proj[1].weight, mod.g_proj[1].bias, mod.o_proj.weight):
            p.requires_grad_(False)
    x_r, x_o = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
        (ref(x_r)[0] * do).sum().backward()
        (opt(x_o)[0] * do).sum().backward()
    assert_close('dx_amp', x_r.grad, x_o.grad, 5e-3)
    _assert_grad_parity(ref, opt, 5e-3, suffix='_amp', expect_dtype=torch.float32)

    # freezing everything except o_proj.weight covers need_dnorm=False, need_dlinear_w=True
    for mod in (ref, opt):
        mod.zero_grad(set_to_none=True)
        for p in mod.parameters():
            p.requires_grad_(False)
        mod.o_proj.weight.requires_grad_(True)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
        (ref(x)[0] * do).sum().backward()
        (opt(x)[0] * do).sum().backward()
    _assert_grad_parity(ref, opt, 5e-3, suffix='_oproj', expect_dtype=torch.float32)

    # nested autocast(enabled=False) forward with outer bf16 autocast during backward must not downcast
    # custom autograd parameters inside KDAConvChunkFunction / KDAGateNormLinearFunction
    ref_fp32, opt_fp32 = _make_pair(dtype=torch.float32, hidden_size=128, head_dim=64, num_heads=2)
    x_fp32 = torch.randn(2, 32, 128, device=device, dtype=torch.float32) * 0.5
    do_fp32 = torch.randn_like(x_fp32) * 0.2
    xr, xo = x_fp32.clone().requires_grad_(True), x_fp32.clone().requires_grad_(True)
    yr, _, _ = ref_fp32(xr)
    (yr * do_fp32).sum().backward()
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
        with torch.amp.autocast(device_type=device, enabled=False):
            yo, _, _ = opt_fp32(xo)
        (yo * do_fp32).sum().backward()
    assert_close('y_fp32_nested', yr, yo, 1e-5)
    for name in (
        'A_log', 'dt_bias', 'q_conv1d.weight', 'k_conv1d.weight', 'v_conv1d.weight',
        'f_proj.1.weight', 'g_proj.1.weight', 'g_proj.1.bias', 'o_norm.weight', 'o_proj.weight',
    ):
        p_ref = dict(ref_fp32.named_parameters())[name]
        p_opt = dict(opt_fp32.named_parameters())[name]
        assert p_opt.grad.dtype == torch.float32
        assert_close(f'd{name}_fp32_nested', p_ref.grad, p_opt.grad, 1e-5)


def test_kda_recompute_fallbacks_padding_and_config():
    for cls in (KimiDeltaAttention, KDAConfig):
        params = list(inspect.signature(cls.__init__).parameters.values())
        assert params[-2].name == 'recompute_activations' and params[-2].default is False
        assert params[-1].kind == inspect.Parameter.VAR_KEYWORD

    cfg = KDAConfig(hidden_size=128, num_heads=2, head_dim=64, recompute_activations=True)
    assert KDAConfig.from_dict(cfg.to_dict()).recompute_activations is True

    torch.manual_seed(42)
    x = torch.randn(2, 64, 128, device=device, dtype=torch.bfloat16)
    do = torch.randn_like(x) * 0.2
    mask = torch.ones(2, 64, device=device, dtype=torch.long)
    mask[0, :12] = 0
    mask[1, 50:] = 0

    ref, opt = _make_pair(hidden_size=128, head_dim=64, num_heads=2)
    x_r, x_o = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    y_r, _, _ = ref(x_r, attention_mask=mask)
    y_o, _, _ = opt(x_o, attention_mask=mask)
    (y_r * do).sum().backward()
    (y_o * do).sum().backward()
    assert_close('y_mask', y_r, y_o, 5e-3)
    assert_close('dx_mask', x_r.grad, x_o.grad, 5e-3)

    ref.eval()
    opt.eval()
    with torch.no_grad():
        assert_close('y_eval', ref(x[:, :32])[0], opt(x[:, :32])[0], 2e-3)
    ref.train()
    opt.train()

    # use_short_conv=False falls back on entry, single-linear g_proj dispatches via rms_norm_gated_linear
    # including num_v_heads=1 where norm_dim == value_dim must still return 3D [B, T, hidden_size]
    for h_cnt in (2, 1):
        dim = h_cnt * 64
        x_fb = torch.randn(2, 32, dim, device=device, dtype=torch.bfloat16)
        do_fb = torch.randn_like(x_fb) * 0.2
        ref_fb, opt_fb = _make_pair(hidden_size=dim, head_dim=64, num_heads=h_cnt, use_short_conv=False)
        ref_fb.g_proj = nn.Linear(dim, dim, bias=False, device=device, dtype=torch.bfloat16)
        opt_fb.g_proj = copy.deepcopy(ref_fb.g_proj)
        x_r, x_o = x_fb.clone().requires_grad_(True), x_fb.clone().requires_grad_(True)
        y_r = ref_fb(x_r)[0]
        y_o = opt_fb(x_o)[0]
        assert y_o.shape == y_r.shape == (2, 32, dim)
        (y_r * do_fb).sum().backward()
        (y_o * do_fb).sum().backward()
        assert_close(f'dx_fallback_h{h_cnt}', x_r.grad, x_o.grad, 5e-3)
        assert_close(f'dg_single_h{h_cnt}', ref_fb.g_proj.weight.grad, opt_fb.g_proj.weight.grad, 5e-3)

    # forward hooks and instance-patched forward methods trigger automatic fallback
    for attr in ('q_conv1d', 'o_norm'):
        hooked = KimiDeltaAttention(hidden_size=128, head_dim=64, num_heads=2, recompute_activations=True).to(
            device=device,
            dtype=torch.bfloat16,
        ).train()
        seen = {'called': 0}
        handle = getattr(hooked, attr).register_forward_hook(lambda *_: seen.__setitem__('called', seen['called'] + 1))
        try:
            hooked(x.clone().requires_grad_(True))[0].sum().backward()
        finally:
            handle.remove()
        assert seen['called'] == 1

    patched_mod = KimiDeltaAttention(hidden_size=128, head_dim=64, num_heads=2, recompute_activations=True).to(
        device=device,
        dtype=torch.bfloat16,
    ).train()
    patched_calls = {'n': 0}
    orig_oproj_fwd = patched_mod.o_proj.forward

    def _wrapped_oproj(inp):
        patched_calls['n'] += 1
        return orig_oproj_fwd(inp)

    patched_mod.o_proj.forward = _wrapped_oproj
    patched_mod(x.clone().requires_grad_(True))[0].sum().backward()
    assert patched_calls['n'] == 1
