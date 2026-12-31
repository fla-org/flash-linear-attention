# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.layers import GatedDeltaNet2, KimiDeltaAttention
from fla.models.cache_utils import Cache
from fla.modules.gate_quant import quantize_forget_gate, quantize_write_gate
from fla.ops.gdn2 import naive_recurrent_gdn2
from fla.ops.kda import naive_recurrent_kda
from fla.utils import IS_AMD, IS_NPU, IS_NVIDIA, assert_close, device

GRID = [2**-j for j in range(8, 0, -1)] + [1 - 2**-k for k in range(2, 17)]
requires_accelerator = pytest.mark.skipif(not (IS_NVIDIA or IS_AMD or IS_NPU), reason="CUDA/ROCm or Ascend NPU required")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"])
def test_shift_forget_gate(dtype):
    grid = torch.tensor(GRID, device=device, dtype=torch.float32)
    alpha = torch.cat((grid, torch.linspace(0, 1, 1001, device=device))).to(dtype).requires_grad_()
    rounded = quantize_forget_gate(alpha)
    assert rounded.dtype == torch.float32
    assert torch.isin(rounded, grid).all()
    distances = (alpha.float()[:, None] - grid).abs()
    assert torch.equal((alpha.float() - rounded).abs(), distances.amin(-1))
    rounded.sum().backward()
    inside = (alpha.float() >= grid[0]) & (alpha.float() <= grid[-1])
    assert torch.equal(alpha.grad, inside.to(dtype))


@pytest.mark.parametrize("allow_neg_eigval", [False, True], ids=["unit", "doubled"])
def test_shift_write_gate(allow_neg_eigval):
    gate = torch.linspace(0, 1, 129, device=device, requires_grad=True)
    scale = 2 if allow_neg_eigval else 1
    rounded = quantize_write_gate(gate, allow_neg_eigval=allow_neg_eigval)
    assert torch.equal(rounded, (gate * scale * 16).round() / 16)
    rounded.sum().backward()
    assert torch.equal(gate.grad, torch.full_like(gate, scale))


@pytest.mark.parametrize("layer_cls", [KimiDeltaAttention, GatedDeltaNet2], ids=["kda", "gdn2"])
def test_invalid_gate_quant(layer_cls):
    with pytest.raises(ValueError, match="gate_quant"):
        layer_cls(gate_quant="unknown")


@pytest.mark.parametrize("lower_bound", [None, -6.0, 0.0], ids=["missing", "too-low", "zero"])
def test_shift_gate_safe_range(lower_bound):
    with pytest.raises(ValueError, match="lower_bound"):
        KimiDeltaAttention(safe_gate=True, lower_bound=lower_bound, gate_quant="shift")


@requires_accelerator
@pytest.mark.parametrize("layer_cls", [KimiDeltaAttention, GatedDeltaNet2], ids=["kda", "gdn2"])
def test_gate_quant_disabled(layer_cls):
    torch.manual_seed(42)
    kwargs = dict(hidden_size=128, head_dim=64, num_heads=2, use_short_conv=False)
    default = layer_cls(**kwargs).to(device)
    disabled = layer_cls(**kwargs, gate_quant=None).to(device)
    disabled.load_state_dict(default.state_dict())
    x = torch.randn(1, 97, 128, device=device, requires_grad=True)
    do = torch.randn_like(x)
    ref = default(x)[0]
    out = disabled(x)[0]
    assert torch.equal(ref, out)
    ref_grads = torch.autograd.grad(ref, (x, *default.parameters()), do)
    grads = torch.autograd.grad(out, (x, *disabled.parameters()), do)
    for expected, actual in zip(ref_grads, grads, strict=True):
        assert torch.equal(expected, actual)


@requires_accelerator
@pytest.mark.parametrize(
    ("layer_cls", "kwargs"),
    [
        pytest.param(KimiDeltaAttention, {}, id="kda"),
        pytest.param(KimiDeltaAttention, dict(safe_gate=True, lower_bound=-5), id="kda-bounded"),
        pytest.param(GatedDeltaNet2, {}, id="gdn2"),
    ],
)
def test_shift_gate_reference(layer_cls, kwargs):
    """Check the training path against a linear-space grid search and the PyTorch recurrence."""
    torch.manual_seed(42)
    layer = layer_cls(
        hidden_size=128,
        head_dim=64,
        num_heads=2,
        use_short_conv=False,
        allow_neg_eigval=True,
        layer_idx=0,
        gate_quant="shift",
        **kwargs,
    ).to(device)
    x = torch.randn(1, 97, 128, device=device, requires_grad=True)
    cache = Cache()
    out = layer(x, past_key_values=cache, use_cache=True)[0]
    state = cache[0]["recurrent_state"]

    q, k, v = (F.silu(proj(x)).unflatten(-1, (2, 64)) for proj in (layer.q_proj, layer.k_proj, layer.v_proj))
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    logits = (layer.f_proj(x) + layer.dt_bias).unflatten(-1, (2, 64))
    rate = layer.A_log.exp()[:, None]
    if "lower_bound" in kwargs:
        decay = kwargs["lower_bound"] * (rate * logits).sigmoid()
    else:
        decay = -rate * F.softplus(logits)
    alpha = decay.exp().clamp(GRID[0], GRID[-1])
    grid = x.new_tensor(GRID)
    nearest = grid[(alpha[..., None] - grid).abs().argmin(-1)]
    g = (alpha + (nearest - alpha).detach()).log()
    b = 2 * layer.b_proj(x).sigmoid()
    b = b + ((b * 16).round() / 16 - b).detach()
    if layer_cls is KimiDeltaAttention:
        ref, ref_state = naive_recurrent_kda(q=q, k=k, v=v, g=g, beta=b, output_final_state=True)
        ref_state = ref_state.transpose(-1, -2)
    else:
        b = b.unflatten(-1, (2, 64))
        w = layer.w_proj(x).sigmoid().unflatten(-1, (2, 64))
        w = w + ((w * 16).round() / 16 - w).detach()
        ref, ref_state = naive_recurrent_gdn2(q=q, k=k, v=v, g=g, b=b, w=w, output_final_state=True)
    ref = layer.o_proj(layer.o_norm(ref, layer.g_proj(x).unflatten(-1, (2, 64))).flatten(-2))
    assert_close("output", ref, out, 0.005)
    assert_close("state", ref_state, state, 0.005)
    do = torch.randn_like(out)
    inputs = {"input": x, **dict(layer.named_parameters())}
    ref_grads = torch.autograd.grad(ref, tuple(inputs.values()), do)
    grads = torch.autograd.grad(out, tuple(inputs.values()), do)
    for name, expected, actual in zip(inputs, ref_grads, grads, strict=True):
        assert torch.isfinite(actual).all()
        assert_close(name, expected, actual, 0.005)


@requires_accelerator
@torch.no_grad()
@pytest.mark.parametrize(
    ("layer_cls", "dtype", "kwargs"),
    [
        pytest.param(KimiDeltaAttention, torch.float32, dict(safe_gate=True, lower_bound=-5), id="kda-bounded"),
        pytest.param(KimiDeltaAttention, torch.bfloat16, dict(allow_neg_eigval=True), id="kda-bf16"),
        pytest.param(GatedDeltaNet2, torch.float32, dict(num_v_heads=4), id="gdn2-grouped"),
        pytest.param(GatedDeltaNet2, torch.bfloat16, dict(allow_neg_eigval=True), id="gdn2-bf16"),
    ],
)
def test_shift_gate_modes(layer_cls, dtype, kwargs):
    torch.manual_seed(42)
    layer = layer_cls(
        hidden_size=128,
        head_dim=64,
        num_heads=2,
        use_short_conv=False,
        layer_idx=0,
        gate_quant="shift",
        **kwargs,
    ).to(device=device, dtype=dtype).eval()
    # shorter eval sequences automatically select the recurrent path.
    x = torch.randn(1, 97, 128, device=device, dtype=dtype)
    chunk_cache, recurrent_cache = Cache(), Cache()
    chunk = layer(x, past_key_values=chunk_cache, use_cache=True)[0]
    layer.mode = "fused_recurrent"
    recurrent = layer(x, past_key_values=recurrent_cache, use_cache=True)[0]
    assert chunk.dtype == recurrent.dtype == dtype
    assert_close("output", recurrent, chunk, 0.01 if dtype == torch.bfloat16 else 0.005)
    assert_close("state", recurrent_cache[0]["recurrent_state"], chunk_cache[0]["recurrent_state"], 0.005)
