# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""
Op registry, input factory, and shape configs for the unified benchmark system.

See ``benchmarks/ops/run.py`` docstring for full usage and how to register new ops.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shape helpers: reusable callables  (B, T, H, D, **kw) -> tuple
# ---------------------------------------------------------------------------


def shape_BTHD(B, T, H, D, **kw):
    return (B, T, H, D)


def shape_BTH(B, T, H, D, **kw):
    return (B, T, H)


def shape_BTH1(B, T, H, D, **kw):
    return (B, T, H, 1)


def shape_BHDD(B, T, H, D, **kw):
    return (B, H, D, D)


def shape_BTD(B, T, H, D, **kw):
    return (B, T, H * D)


def shape_H(B, T, H, D, **kw):
    return (H,)


def shape_HD(B, T, H, D, **kw):
    return (H, D)


def shape_D(B, T, H, D, **kw):
    return (D,)


def shape_LBTD(B, T, H, D, L=None, **kw):
    """AttnRes-style residuals stack: [L, B, T, D] where L is the number of residual sources."""
    if L is None:
        raise ValueError("shape_LBTD requires the 'L' shape config key")
    return (L, B, T, D)


def shape_BTHNN(B, T, H, D, N, **kw):
    return (B, T, H, N, N)


def shape_BTND(B, T, H, D, N, **kw):
    return (B, T, N, D)


def shape_BTN(B, T, H, D, N, **kw):
    return (B, T, N)


def shape_BTNN(B, T, H, D, N, **kw):
    return (B, T, N, N)


def shape_q_hq(B, T, H, D, HQ=None, **kw):
    """q with HQ query heads (GQA); k/v keep H heads. Used by NSA."""
    if HQ is None:
        raise ValueError("shape_q_hq requires the 'HQ' (query-head) shape config key")
    return (B, T, HQ, D)


# ---------------------------------------------------------------------------
# Transform helpers
# ---------------------------------------------------------------------------

logsigmoid = F.logsigmoid


def sigmoid_transform(t):
    return t.sigmoid()


def logsigmoid_clamp(t):
    return F.logsigmoid(t).clamp_min(-5)


RWKV7_W_MIN = -0.6065306597126334


def rwkv7_w_transform(t):
    w = RWKV7_W_MIN * t.sigmoid()
    return w.clamp(min=RWKV7_W_MIN, max=-1e-6)


# ---------------------------------------------------------------------------
# TensorSpec: describes how to create one input tensor
# ---------------------------------------------------------------------------


@dataclass
class TensorSpec:
    """Specification for generating a single benchmark input tensor.

    Args:
        shape_fn:       (B, T, H, D, **kw) -> tuple of ints
        requires_grad:  whether the tensor needs gradients
        dtype:          'default' inherits from the benchmark, or 'float32'/'long'
        transform:      applied after randn, e.g. F.logsigmoid
    """
    shape_fn: Callable
    requires_grad: bool = True
    dtype: str = 'default'
    transform: Callable | None = None


# ---------------------------------------------------------------------------
# OpConfig: registry entry for one op
# ---------------------------------------------------------------------------


@dataclass
class OpConfig:
    """Registry entry describing how to benchmark a single op.

    Args:
        name (str):
            Display and registry name, such as `chunk_gla`.
        import_path (str):
            Python module path, such as `fla.ops.gla`.
        inputs (dict[str, TensorSpec]):
            Mapping from function argument names to tensor specs.
        func_name (str, Optional):
            Function attribute name to import when it differs from `name`.
            Default: None.
        extra_kwargs (dict[str, Any], Optional):
            Constant keyword arguments passed to the op. Default: `{}`.
        output_is_tuple (bool):
            Whether the op returns a tuple whose first item is the tensor used for `.backward()`. Default: `True`.
        skip_backward (bool):
            Whether to skip forward-backward benchmark mode. Default: `False`.
        post_init (Callable, Optional):
            Callback invoked as `post_init(inputs, B=B, T=T, H=H, D=D, **kw)` for custom input mutation. Default: None.
        category (str):
            Grouping label used in reports. Default: `''`.
        dim_constraints (dict, Optional):
            Shape constraints, such as `{'D': [64, 128]}`. Shapes that do not match are skipped. Default: None.
        default_shapes (dict[str, dict[str, int]], Optional):
            Per-op shape configs used instead of the global `SHAPE_CONFIGS`.
            This is useful when the op's shape semantics differ from `B/T/H/D`,
            for example when AttnRes uses an extra `L` residual-source axis.
            Default: None.
        test_file (str, Optional):
            Path (relative to repo root) to the op's pytest file,
            used as the frozen correctness gate by `benchmarks/ops/verify.py`.
            When None, the gate is derived from `import_path`'s last segment (e.g. `fla.ops.gla` -> `tests/ops/test_gla.py`).
            Set this only when the derived path is wrong. Default: None.
        backend_env (dict[str, str], Optional):
            Maps a `--backend <name>` value to the environment variable that enables that backend's
            dispatch (e.g. `{'gluon': 'FLA_ATTNRES_GLUON'}`). The runner sets it before launching the
            op; ops selected purely by a runtime verifier need no entry. Default: None.
    """
    name: str
    import_path: str
    inputs: dict[str, TensorSpec]
    func_name: str | None = None
    extra_kwargs: dict[str, Any] = field(default_factory=dict)
    output_is_tuple: bool = True
    skip_backward: bool = False
    post_init: Callable | None = None
    category: str = ''
    dim_constraints: dict | None = None
    default_shapes: dict[str, dict[str, int]] | None = None
    test_file: str | None = None
    backend_env: dict[str, str] | None = None


# ---------------------------------------------------------------------------
# Global registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, OpConfig] = {}


def register_op(config: OpConfig) -> None:
    _REGISTRY[config.name] = config


def get_op(name: str) -> OpConfig:
    if name not in _REGISTRY:
        raise KeyError(f"Op '{name}' not registered. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_ops() -> list[str]:
    return sorted(_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Shape configs
# ---------------------------------------------------------------------------

SHAPE_CONFIGS = {
    'B1_T8192_H96_D128':  {'B': 1,  'T': 8192,  'H': 96, 'D': 128},
    'B2_T16384_H16_D128': {'B': 2,  'T': 16384, 'H': 16, 'D': 128},
    'B4_T2048_H16_D128':  {'B': 4,  'T': 2048,  'H': 16, 'D': 128},
    'B4_T4096_H64_D128':  {'B': 4,  'T': 4096,  'H': 64, 'D': 128},
    'B8_T2048_H32_D256':  {'B': 8,  'T': 2048,  'H': 32, 'D': 256},
    'B8_T1024_H8_D64':    {'B': 8,  'T': 1024,  'H': 8,  'D': 64},
}


# ---------------------------------------------------------------------------
# Input factory
# ---------------------------------------------------------------------------


def generate_inputs(
    config: OpConfig,
    B: int, T: int, H: int, D: int,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = 'cuda',
    **extra_shape_kw,
) -> dict[str, torch.Tensor]:
    """Create input tensors for *config* at the given shape.

    Returns a dict mapping parameter names to tensors.
    Raises ValueError if dim_constraints are not satisfied (caller should skip).
    """
    # Check dim constraints
    if config.dim_constraints:
        shape_vals = {'B': B, 'T': T, 'H': H, 'D': D, **extra_shape_kw}
        for dim_name, allowed in config.dim_constraints.items():
            val = shape_vals.get(dim_name)
            if val is not None and val not in allowed:
                raise ValueError(
                    f"Op '{config.name}' requires {dim_name} in {allowed}, got {val}"
                )

    inputs = {}
    for param_name, spec in config.inputs.items():
        shape = spec.shape_fn(B, T, H, D, **extra_shape_kw)

        # Determine dtype
        if spec.dtype == 'default':
            tensor_dtype = dtype
        elif spec.dtype == 'float32':
            tensor_dtype = torch.float32
        elif spec.dtype == 'long':
            tensor_dtype = torch.long
        else:
            tensor_dtype = dtype

        if tensor_dtype == torch.long:
            tensor = torch.randint(0, 10, shape, dtype=tensor_dtype, device=device)
        else:
            tensor = torch.randn(shape, dtype=tensor_dtype, device=device)

        if spec.transform is not None:
            tensor = spec.transform(tensor)

        if spec.requires_grad and tensor.is_floating_point():
            tensor = tensor.requires_grad_(True)

        inputs[param_name] = tensor

    # Custom post-init mutation
    if config.post_init is not None:
        config.post_init(inputs, B=B, T=T, H=H, D=D, **extra_shape_kw)

    return inputs


# ===========================================================================
# Op registrations
# ===========================================================================


def shape_cyfa_readout(B, T, H, D, M=128, **kw):
    return (H, M - 1, M - 1)


def init_cyfa_inputs(inputs, **kwargs):
    with torch.no_grad():
        inputs['q_norm_weight'].fill_(1)
        inputs['k_norm_weight'].fill_(1)
        readout = inputs['readout']
        readout.copy_(torch.eye(readout.shape[-1], dtype=readout.dtype, device=readout.device))


register_op(OpConfig(
    name='chunk_cyfa',
    import_path='fla.ops.cyfa',
    inputs={
        'q': TensorSpec(shape_BTHD),
        'k': TensorSpec(shape_BTHD),
        'v': TensorSpec(shape_BTHD),
        'g': TensorSpec(shape_BTH, dtype='float32', transform=logsigmoid),
        'delta': TensorSpec(shape_BTH, dtype='float32', transform=sigmoid_transform),
        'beta': TensorSpec(shape_BTH, dtype='float32', transform=sigmoid_transform),
        'readout': TensorSpec(shape_cyfa_readout, dtype='float32'),
        'q_norm_weight': TensorSpec(shape_D, dtype='float32'),
        'k_norm_weight': TensorSpec(shape_D, dtype='float32'),
    },
    extra_kwargs={'q_norm_eps': 1e-6, 'k_norm_eps': 1e-6, 'output_final_state': True},
    post_init=init_cyfa_inputs,
))


def shape_interdomain_log_decay(B, T, H, D, M=64, **kw):
    return (H, M, 2)


def shape_interdomain_readout(B, T, H, D, M=64, **kw):
    return (H, M, M, 2)


def init_interdomain_inputs(inputs, **kwargs):
    with torch.no_grad():
        inputs['q'].copy_(F.normalize(inputs['q'].float(), p=2, dim=-1).to(inputs['q'].dtype))
        k_norm = F.normalize(inputs['k'].float(), p=2, dim=-1)
        inputs['k'].copy_((k_norm * torch.rsqrt(k_norm.square().mean(dim=-1, keepdim=True) + 1e-5)).to(inputs['k'].dtype))
        v_f = inputs['v'].float()
        inputs['v'].copy_((v_f * torch.rsqrt(v_f.square().mean(dim=-1, keepdim=True) + 1e-5)).to(inputs['v'].dtype))
        log_decay = inputs['log_decay']
        M = log_decay.shape[1]
        dt = 0.05
        a_imag = M / math.pi * (M / (2 * torch.arange(M, device=log_decay.device, dtype=torch.float32) + 1) - 1)
        log_decay[..., 0].fill_(-0.5 * dt)
        log_decay[..., 1].copy_(dt * a_imag)
        readout = inputs['readout']
        readout.mul_(0.05 / math.sqrt(M))


_interdomain_default_shapes = {
    'B2_T1024_H16_D64_M64': {'B': 2, 'T': 1024, 'H': 16, 'D': 64, 'M': 64},
    'B2_T1024_H16_D96_M64': {'B': 2, 'T': 1024, 'H': 16, 'D': 96, 'M': 64},
    'B1_T4096_H16_D64_M64': {'B': 1, 'T': 4096, 'H': 16, 'D': 64, 'M': 64},
    'B1_T4096_H16_D96_M64': {'B': 1, 'T': 4096, 'H': 16, 'D': 96, 'M': 64},
}

register_op(OpConfig(
    name='chunk_interdomain_attn',
    import_path='fla.ops.interdomain_attn',
    inputs={
        'q': TensorSpec(shape_BTHD),
        'k': TensorSpec(shape_BTHD),
        'v': TensorSpec(shape_BTHD),
        'log_decay': TensorSpec(shape_interdomain_log_decay, dtype='float32'),
        'readout': TensorSpec(shape_interdomain_readout, dtype='float32'),
    },
    extra_kwargs={'output_final_state': True},
    post_init=init_interdomain_inputs,
    default_shapes=_interdomain_default_shapes,
    test_file='tests/ops/test_interdomain_attn.py',
))

# --- Simple qkv (no extra inputs) ---

_simple_qkv = {
    'q': TensorSpec(shape_BTHD),
    'k': TensorSpec(shape_BTHD),
    'v': TensorSpec(shape_BTHD),
}

register_op(OpConfig(
    name='chunk_retention',
    import_path='fla.ops.retention',
    inputs={**_simple_qkv},
    category='simple_qkv',
))

register_op(OpConfig(
    name='chunk_linear_attn',
    import_path='fla.ops.linear_attn',
    inputs={**_simple_qkv},
    category='simple_qkv',
))

# --- +elem gate (g=[B,T,H,D] with logsigmoid_clamp) ---

register_op(OpConfig(
    name='chunk_gla',
    import_path='fla.ops.gla',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTHD, transform=logsigmoid_clamp),
    },
    category='elem_gate',
))


def _gsa_slot_shape(B, T, H, D, M=None, **kw):
    return (B, T, H, D if M is None else M)


def _gsa_post_init(inputs, B, T, H, D, varlen=False, **kw):
    g = (inputs['g'].detach() / 8).requires_grad_()
    inputs['g'] = g
    inputs['s'] = (1 - g.detach().exp()).requires_grad_()
    if varlen:
        inputs.update({name: x.detach().flatten(0, 1).unsqueeze(0).requires_grad_() for name, x in inputs.items()})
        inputs['cu_seqlens'] = torch.arange(B + 1, device=g.device, dtype=torch.int32) * T


for _gsa_mode, _gsa_lengths in [('chunk', [65, 1024, 8192]), ('fused_recurrent', [1, 16, 64])]:
    register_op(OpConfig(
        name=f'{_gsa_mode}_gsa',
        import_path='fla.ops.gsa',
        inputs={
            'q': TensorSpec(shape_BTHD, transform=F.silu),
            'k': TensorSpec(shape_BTHD, transform=F.silu),
            'v': TensorSpec(shape_BTHD, transform=F.silu),
            'g': TensorSpec(_gsa_slot_shape, transform=logsigmoid),
        },
        post_init=_gsa_post_init,
        extra_kwargs={'scale': 1.},
        category='slot_gate',
        default_shapes={f'B2_T{T}_H8_D64_M64': {'B': 2, 'T': T, 'H': 8, 'D': 64, 'M': 64} for T in _gsa_lengths},
    ))

# --- +beta (beta=[B,T,H] with sigmoid) ---

register_op(OpConfig(
    name='chunk_delta_rule',
    import_path='fla.ops.delta_rule',
    inputs={
        **_simple_qkv,
        'beta': TensorSpec(shape_BTH, transform=sigmoid_transform),
    },
    category='beta',
    test_file='tests/ops/test_delta.py',
))

# --- Delta-rule variants with decay and update gates ---

register_op(OpConfig(
    name='chunk_gdn',
    import_path='fla.ops.gated_delta_rule',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTH, transform=logsigmoid),
        'beta': TensorSpec(shape_BTH, transform=sigmoid_transform),
    },
    func_name='chunk_gated_delta_rule',
    extra_kwargs={'use_qk_l2norm_in_kernel': True},
    category='gate_beta',
    test_file='tests/ops/test_gdn.py',
))

_gdn2_default_shapes = {
    **SHAPE_CONFIGS,
    'B1_T32768_H1_D32': {'B': 1, 'T': 32768, 'H': 1, 'D': 32},
}

register_op(OpConfig(
    name='chunk_gdn2',
    import_path='fla.ops.gdn2',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTHD, transform=logsigmoid),
        'b': TensorSpec(shape_BTHD, transform=sigmoid_transform),
        'w': TensorSpec(shape_BTHD, transform=sigmoid_transform),
    },
    extra_kwargs={'use_qk_l2norm_in_kernel': True},
    category='gate_beta',
    default_shapes=_gdn2_default_shapes,
    test_file='tests/ops/test_gdn2.py',
))


def l2norm_fp32_transform(t):
    return F.normalize(t, p=2, dim=-1)


register_op(OpConfig(
    name='chunk_oja2',
    import_path='fla.ops.gated_oja_rule2',
    inputs={
        'q': TensorSpec(shape_BTHD),
        'k': TensorSpec(shape_BTHD),
        # the slot code has M = D slots and stays in fp32, as the GSA2 layer feeds it
        'v': TensorSpec(shape_BTHD, dtype='float32', transform=l2norm_fp32_transform),
        'gv': TensorSpec(shape_BTHD, dtype='float32', transform=logsigmoid),
        'b': TensorSpec(shape_BTHD, transform=sigmoid_transform),
        'c': TensorSpec(shape_BTHD, transform=sigmoid_transform),
    },
    func_name='chunk_gated_oja_rule2',
    extra_kwargs={'use_q_l2norm': True, 'use_k_l2norm': True},
    category='gate_beta',
    dim_constraints={'D': [64, 128, 256]},
    test_file='tests/ops/test_gated_oja_rule2.py',
))

register_op(OpConfig(
    name='chunk_ttt',
    import_path='fla.ops.ttt',
    inputs={
        **_simple_qkv,
        'w': TensorSpec(shape_HD),
        'b': TensorSpec(shape_HD),
        'eta': TensorSpec(shape_BTH1, transform=lambda t: t * 5e-3),
    },
    func_name='chunk_ttt_linear',
    category='ttt',
    test_file='tests/ops/test_ttt.py',
))

register_op(OpConfig(
    name='chunk_kda',
    import_path='fla.ops.kda',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTHD, transform=logsigmoid),
        'beta': TensorSpec(shape_BTH, transform=sigmoid_transform),
    },
    extra_kwargs={'use_qk_l2norm_in_kernel': True, 'safe_gate': True, 'lower_bound': -5},
    category='gate_beta',
))


def _recurrent_kda_post_init(inputs, B, T, H, D, packed=False, **kw):
    inputs['A_log'].uniform_(1, 16).log_()
    dt = inputs['dt_bias'].uniform_(math.log(1e-3), math.log(1e-1)).exp_()
    inputs['dt_bias'] = (dt + torch.log(-torch.expm1(-dt))).reshape(-1)
    if packed:
        for name in ('q', 'k', 'v', 'g', 'beta'):
            tensor = inputs[name]
            inputs[name] = tensor.reshape(1, B * T, *tensor.shape[2:])
        offsets = torch.arange(B + 1, dtype=torch.long, device=inputs['q'].device) * T
        offsets[1:-1] -= torch.arange(1, B, device=offsets.device) % 2 * (T // 2)
        inputs['cu_seqlens'] = offsets


_recurrent_kda_shapes = {
    'B1_T1_H16_D128': {'B': 1, 'T': 1, 'H': 16, 'D': 128},
    'B8_T1_H16_D128': {'B': 8, 'T': 1, 'H': 16, 'D': 128},
    'B32_T1_H32_D128': {'B': 32, 'T': 1, 'H': 32, 'D': 128},
    'B8_T4_H16_D128': {'B': 8, 'T': 4, 'H': 16, 'D': 128},
    'B2_T16_H4_D64': {'B': 2, 'T': 16, 'H': 4, 'D': 64},
}

for _name, _packed in (('fused_recurrent_kda', False), ('fused_recurrent_kda_varlen', True)):
    register_op(OpConfig(
        name=_name,
        import_path='fla.ops.kda',
        func_name='fused_recurrent_kda',
        inputs={
            **{name: TensorSpec(shape_BTHD, requires_grad=False) for name in ('q', 'k', 'v', 'g')},
            'beta': TensorSpec(shape_BTH, requires_grad=False),
            'A_log': TensorSpec(shape_H, requires_grad=False, dtype='float32'),
            'dt_bias': TensorSpec(shape_HD, requires_grad=False, dtype='float32'),
            'initial_state': TensorSpec(shape_BHDD, requires_grad=False, dtype='float32'),
        },
        extra_kwargs={
            'use_qk_l2norm_in_kernel': True,
            'use_gate_in_kernel': True,
            'use_beta_sigmoid_in_kernel': True,
            'output_final_state': True,
            'state_v_first': True,
        },
        skip_backward=True,
        post_init=_recurrent_kda_post_init,
        default_shapes={name: {**shape, 'packed': _packed} for name, shape in _recurrent_kda_shapes.items()},
        category='gate_beta',
    ))


def shape_BTHE(B, T, H, D, E=8, **kw):
    return (B, T, H, E)


def init_triadic_gdn_inputs(inputs, **kwargs):
    with torch.no_grad():
        for name in ('q', 'k'):
            inputs[name].copy_(F.normalize(inputs[name].float(), p=2, dim=-1))
        for name in ('k2', 'q2'):
            inputs[name].copy_(F.normalize(F.softplus(inputs[name]), p=2, dim=-1))


register_op(OpConfig(
    name='chunk_triadic_gdn',
    import_path='fla.ops.triadic_gdn',
    inputs={
        **_simple_qkv,
        'k2': TensorSpec(shape_BTHE, dtype='float32'),
        'q2': TensorSpec(shape_BTHE, dtype='float32'),
        'g': TensorSpec(shape_BTHE, dtype='float32', transform=logsigmoid),
        'beta': TensorSpec(shape_BTH, dtype='float32', transform=sigmoid_transform),
    },
    post_init=init_triadic_gdn_inputs,
    category='gate_beta',
))


def shape_BHEDD(B, T, H, D, E=8, **kw):
    return (B, H, E, D, D)


def _recurrent_triadic_gdn_post_init(inputs, B, T, H, D, packed=False, **kw):
    init_triadic_gdn_inputs(inputs)
    if packed:
        for name in ('q', 'k', 'v', 'k2', 'q2', 'g', 'beta'):
            tensor = inputs[name]
            inputs[name] = tensor.reshape(1, B * T, *tensor.shape[2:])
        offsets = torch.arange(B + 1, dtype=torch.long, device=inputs['q'].device) * T
        offsets[1:-1] -= torch.arange(1, B, device=offsets.device) % 2 * (T // 2)
        inputs['cu_seqlens'] = offsets


for _name, _packed in (('fused_recurrent_triadic_gdn', False), ('fused_recurrent_triadic_gdn_varlen', True)):
    register_op(OpConfig(
        name=_name,
        import_path='fla.ops.triadic_gdn',
        func_name='fused_recurrent_triadic_gdn',
        inputs={
            **{name: TensorSpec(shape_BTHD, requires_grad=False) for name in ('q', 'k', 'v')},
            'k2': TensorSpec(shape_BTHE, requires_grad=False, dtype='float32'),
            'q2': TensorSpec(shape_BTHE, requires_grad=False, dtype='float32'),
            'g': TensorSpec(shape_BTHE, requires_grad=False, dtype='float32', transform=logsigmoid),
            'beta': TensorSpec(shape_BTH, requires_grad=False, dtype='float32', transform=sigmoid_transform),
            'initial_state': TensorSpec(shape_BHEDD, requires_grad=False, dtype='float32'),
        },
        extra_kwargs={'output_final_state': True},
        skip_backward=True,
        post_init=_recurrent_triadic_gdn_post_init,
        default_shapes={name: {**shape, 'packed': _packed} for name, shape in _recurrent_kda_shapes.items()},
        category='gate_beta',
    ))

register_op(OpConfig(
    name='fused_recurrent_gdn2',
    import_path='fla.ops.gdn2',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTHD, transform=logsigmoid),
        'b': TensorSpec(shape_BTHD, transform=sigmoid_transform),
        'w': TensorSpec(shape_BTHD, transform=sigmoid_transform),
    },
    extra_kwargs={'use_qk_l2norm_in_kernel': True, 'output_final_state': True},
    skip_backward=True,
    category='gdn2',
))

register_op(OpConfig(
    name='fused_recurrent_oja2',
    import_path='fla.ops.gated_oja_rule2',
    inputs={
        'q': TensorSpec(shape_BTHD),
        'k': TensorSpec(shape_BTHD),
        'v': TensorSpec(shape_BTHD, dtype='float32', transform=l2norm_fp32_transform),
        'gv': TensorSpec(shape_BTHD, dtype='float32', transform=logsigmoid),
        'b': TensorSpec(shape_BTHD, transform=sigmoid_transform),
        'c': TensorSpec(shape_BTHD, transform=sigmoid_transform),
    },
    func_name='fused_recurrent_gated_oja_rule2',
    extra_kwargs={'use_q_l2norm': True, 'use_k_l2norm': True, 'output_final_state': True},
    skip_backward=True,
    category='oja2',
    dim_constraints={'D': [64, 128]},
    default_shapes={f'B4_T{T}_H8_D128': {'B': 4, 'T': T, 'H': 8, 'D': 128} for T in (1, 16, 64)},
    test_file='tests/ops/test_gated_oja_rule2.py',
))

register_op(OpConfig(
    name='chunk_iso_kdn',
    import_path='fla.ops.iso_kdn',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTHD, transform=logsigmoid),
        'omega': TensorSpec(shape_BTH, dtype='float32', transform=F.softplus),
        'r': TensorSpec(shape_BTH, dtype='float32', transform=F.softplus),
    },
    extra_kwargs={'use_qk_l2norm_in_kernel': True},
    category='gate_beta',
))

register_op(OpConfig(
    name='fused_recurrent_oja',
    import_path='fla.ops.gated_oja_rule',
    inputs={
        **_simple_qkv,
        'gv': TensorSpec(shape_BTHD, transform=logsigmoid),
        'beta': TensorSpec(shape_BTH, transform=sigmoid_transform),
    },
    func_name='fused_recurrent_gated_oja_rule',
    extra_kwargs={'output_final_state': True},
    skip_backward=True,
    category='gate_beta',
    dim_constraints={'D': [64, 128]},
    test_file='tests/ops/test_oja.py',
))

register_op(OpConfig(
    name='chunk_precond_gdn',
    import_path='fla.ops.precond_gated_delta_rule',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTH, transform=logsigmoid),
        'beta': TensorSpec(shape_BTH, transform=sigmoid_transform),
        'g_atk': TensorSpec(shape_BTH, transform=logsigmoid),
        'beta_atk': TensorSpec(shape_BTH, transform=sigmoid_transform),
        'log_atk_scale': TensorSpec(shape_H, dtype='float32'),
    },
    func_name='chunk_precond_gated_delta_rule',
    extra_kwargs={'use_qk_l2norm_in_kernel': True, 'x': 1.5},
    category='gate_beta',
    test_file='tests/ops/test_precond_gated_delta.py',
))

register_op(OpConfig(
    name='chunk_momentum_delta',
    import_path='fla.ops.momentum_delta_rule',
    func_name='chunk_momentum_delta_rule',
    inputs={
        **_simple_qkv,
        'p': TensorSpec(shape_BTHD),
        'log_alpha': TensorSpec(shape_BTH, dtype='float32'),
        'log_mu': TensorSpec(shape_BTH, dtype='float32'),
        'beta': TensorSpec(shape_BTH, transform=lambda t: torch.rand_like(t)),
        'eta': TensorSpec(shape_BTH, transform=lambda t: torch.rand_like(t) + 0.5),
    },
    extra_kwargs={'use_qk_l2norm_in_kernel': False, 'use_p_times_alpha': False},
    category='momentum',
    test_file='tests/ops/test_momentum_delta.py',
))

register_op(OpConfig(
    name='chunk_precond_kda',
    import_path='fla.ops.precond_kda',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTHD, transform=logsigmoid),
        'beta': TensorSpec(shape_BTH, transform=sigmoid_transform),
        'g_atk': TensorSpec(shape_BTH, transform=logsigmoid),
        'beta_atk': TensorSpec(shape_BTH, transform=sigmoid_transform),
        'log_atk_scale': TensorSpec(shape_H, dtype='float32'),
    },
    func_name='chunk_precond_kda',
    extra_kwargs={'x': 1.5},
    category='gate_beta',
    test_file='tests/ops/test_precond_kda.py',
))

# --- +head gate (g=[B,T,H] with logsigmoid) ---

register_op(OpConfig(
    name='chunk_simple_gla',
    import_path='fla.ops.simple_gla',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTH, transform=logsigmoid),
    },
    category='head_gate',
))

register_op(OpConfig(
    name='chunk_gka',
    import_path='fla.ops.gka',
    inputs={
        **_simple_qkv,
        'g': TensorSpec(shape_BTH, transform=logsigmoid),
        'gk': TensorSpec(shape_BTH, transform=logsigmoid),
        'alpha': TensorSpec(shape_BTH, transform=sigmoid_transform),
    },
    category='head_gate',
    dim_constraints={'D': [64, 128]},
))

# --- RWKV ---


def _rwkv7_post_init(inputs, B, T, H, D, **kw):
    """RWKV7 needs a/b to be initialized as small positive values."""
    with torch.no_grad():
        inputs['a'] = (torch.randn_like(inputs['a']) * 0.1).requires_grad_(True)
        inputs['b'] = (torch.randn_like(inputs['b']) * 0.1).requires_grad_(True)


register_op(OpConfig(
    name='chunk_rwkv6',
    import_path='fla.ops.rwkv6',
    inputs={
        'r': TensorSpec(shape_BTHD),
        'k': TensorSpec(shape_BTHD),
        'v': TensorSpec(shape_BTHD),
        'w': TensorSpec(shape_BTHD, transform=logsigmoid),
        'u': TensorSpec(shape_HD, requires_grad=False),
    },
    category='rwkv',
))

register_op(OpConfig(
    name='chunk_rwkv7',
    import_path='fla.ops.rwkv7',
    inputs={
        'r': TensorSpec(shape_BTHD),
        'w': TensorSpec(shape_BTHD, transform=rwkv7_w_transform),
        'k': TensorSpec(shape_BTHD),
        'v': TensorSpec(shape_BTHD),
        'a': TensorSpec(shape_BTHD),
        'b': TensorSpec(shape_BTHD),
    },
    extra_kwargs={'safe_gate': True, 'chunk_size': 64},
    post_init=_rwkv7_post_init,
    category='rwkv',
))

# --- Comba ---

register_op(OpConfig(
    name='chunk_comba',
    import_path='fla.ops.comba',
    inputs={
        **_simple_qkv,
        'p': TensorSpec(shape_BTHD),
        'g': TensorSpec(shape_BTH, transform=logsigmoid),
        'beta': TensorSpec(shape_BTH, transform=sigmoid_transform),
    },
    extra_kwargs={'use_qk_l2norm_in_kernel': True},
    category='comba',
))

# --- HGRN (x, g only, no qkv) ---

register_op(OpConfig(
    name='fused_recurrent_hgrn',
    import_path='fla.ops.hgrn',
    inputs={
        'x': TensorSpec(shape_BTD),
        'g': TensorSpec(shape_BTD, transform=logsigmoid),
    },
    category='hgrn',
))

register_op(OpConfig(
    name='fused_recurrent_slstm',
    import_path='fla.ops.slstm',
    inputs={
        'x': TensorSpec(lambda B, T, H, D, **kw: (B, T, 4, H, D)),
        'recurrent_weight': TensorSpec(lambda B, T, H, D, **kw: (H, 4, D, D), transform=lambda t: t / t.shape[-1] ** 0.5),
    },
    category='slstm',
))

# --- Generalized delta rule (DPLR) ---

register_op(OpConfig(
    name='chunk_dplr_delta_rule',
    import_path='fla.ops.generalized_delta_rule',
    inputs={
        **_simple_qkv,
        'a': TensorSpec(shape_BTHD),
        'b': TensorSpec(shape_BTHD),
        'gk': TensorSpec(shape_BTHD, transform=logsigmoid),
    },
    category='gen_delta',
    test_file='tests/ops/test_dplr_delta.py',
))

# --- Lightning attention (needs layer_idx, num_layers) ---

register_op(OpConfig(
    name='chunk_lightning_attn',
    import_path='fla.ops.lightning_attn',
    inputs={**_simple_qkv},
    extra_kwargs={'layer_idx': 0, 'num_layers': 12},
    category='lightning',
))

# --- Attention baselines ---

register_op(OpConfig(
    name='parallel_attn',
    import_path='fla.ops.attn',
    inputs={**_simple_qkv},
    output_is_tuple=False,
    category='attn',
))

register_op(OpConfig(
    name='parallel_stickbreaking_attn',
    import_path='fla.ops.stickbreaking_attn',
    inputs={**_simple_qkv},
    category='attn',
))

# --- Wall attention (per-channel multiplicative-decay attention) ---


def wall_log_decay(t):
    """Small-negative per-channel log-decay gate for Wall attention (``g <= 0``)."""
    return -t.abs() * 0.05


# Wall attention is quadratic in T with per-channel gates, so the global shape
# matrix (up to T=16384 / H=96 / D=256) is too heavy for the NPU benchmark CI;
# use a bounded per-op matrix (dense only, fwd + fwdbwd).
_wall_attn_default_shapes = {
    'B1_T1024_H8_D64':   {'B': 1, 'T': 1024, 'H': 8,  'D': 64},
    'B1_T2048_H8_D128':  {'B': 1, 'T': 2048, 'H': 8,  'D': 128},
    'B2_T1024_H16_D128': {'B': 2, 'T': 1024, 'H': 16, 'D': 128},
    'B1_T4096_H4_D128':  {'B': 1, 'T': 4096, 'H': 4,  'D': 128},
}

register_op(OpConfig(
    name='parallel_wall_attn',
    import_path='fla.ops.wall_attn',
    inputs={
        'q': TensorSpec(shape_BTHD),
        'k': TensorSpec(shape_BTHD),
        'v': TensorSpec(shape_BTHD),
        'g': TensorSpec(shape_BTHD, transform=wall_log_decay),
    },
    output_is_tuple=False,
    category='attn',
    default_shapes=_wall_attn_default_shapes,
))


register_op(OpConfig(
    name='flash_attn',
    import_path='flash_attn',
    inputs={**_simple_qkv},
    func_name='flash_attn_func',
    extra_kwargs={'causal': True},
    output_is_tuple=False,
    category='flash_attn',
))


# --- Parallax (parameterized local linear attention) ---


register_op(OpConfig(
    name='parallel_parallax',
    import_path='fla.ops.parallax',
    inputs={
        'q': TensorSpec(shape_BTHD),
        'r': TensorSpec(shape_BTHD),
        'k': TensorSpec(shape_BTHD),
        'v': TensorSpec(shape_BTHD),
    },
    output_is_tuple=False,
    category='parallax',
))

# --- layer-axis residual aggregation (AttnRes, mHC, ...) ---
# These ops attend / aggregate over an `L` axis of stacked residual sources.
# Inputs and shape sweeps are shared so future ops (mHC etc.) can reuse them.

_layer_default_shapes = {
    'L8_B1_T8K_D2K':   {'L': 8,  'B': 1, 'T': 8192,  'H': 1, 'D': 2048},
    'L8_B1_T32K_D2K':  {'L': 8,  'B': 1, 'T': 32768, 'H': 1, 'D': 2048},
    'L10_B1_T8K_D4K':  {'L': 10, 'B': 1, 'T': 8192,  'H': 1, 'D': 4096},
    'L10_B1_T32K_D4K': {'L': 10, 'B': 1, 'T': 32768, 'H': 1, 'D': 4096},
    'L32_B1_T8K_D2K':  {'L': 64, 'B': 1, 'T': 8192,  'H': 1, 'D': 8192},
}


_attnres_inputs = {
    'query': TensorSpec(shape_D),
    'residuals': TensorSpec(shape_LBTD),
    'rms_weight': TensorSpec(shape_D),
}


def _attnres_post_init(inputs, B, T, H, D, L=None, **kw):
    # fused_attnres expects a sequence of [B, T, D] tensors, not the stacked [L, B, T, D] buffer.
    res = inputs['residuals']
    if isinstance(res, torch.Tensor) and res.ndim == 4:
        inputs['residuals'] = [
            res[i].detach().clone().requires_grad_(True) for i in range(res.shape[0])
        ]


register_op(OpConfig(
    name='fused_attnres',
    import_path='fla.ops.attnres',
    inputs=_attnres_inputs,
    post_init=_attnres_post_init,
    output_is_tuple=False,
    default_shapes=_layer_default_shapes,
    category='fused_attnres',
    backend_env={'gluon': 'FLA_ATTNRES_GLUON'},
))

register_op(OpConfig(
    name='naive_attnres',
    import_path='fla.ops.attnres',
    inputs=_attnres_inputs,
    post_init=_attnres_post_init,
    output_is_tuple=False,
    default_shapes=_layer_default_shapes,
    category='naive_attnres',
))

_hc_default_shapes = {
    'B1_T8K_H1_N4_D2K':  {'B': 1, 'T': 8192,  'H': 1, 'N': 4, 'D': 2048},
    'B1_T8K_H1_N8_D2K':  {'B': 1, 'T': 8192,  'H': 1, 'N': 8, 'D': 2048},
    'B1_T32K_H1_N4_D2K': {'B': 1, 'T': 32768, 'H': 1, 'N': 4, 'D': 2048},
    'B1_T32K_H1_N8_D2K': {'B': 1, 'T': 32768, 'H': 1, 'N': 8, 'D': 2048},
    'B1_T8K_H1_N4_D4K':  {'B': 1, 'T': 8192,  'H': 1, 'N': 4, 'D': 4096},
    'B1_T8K_H1_N8_D4K':  {'B': 1, 'T': 8192,  'H': 1, 'N': 8, 'D': 4096},
    'B1_T32K_H1_N4_D4K': {'B': 1, 'T': 32768, 'H': 1, 'N': 4, 'D': 4096},
    'B1_T32K_H1_N8_D4K': {'B': 1, 'T': 32768, 'H': 1, 'N': 8, 'D': 4096},
    'B1_T8K_H1_N4_D8K':  {'B': 1, 'T': 8192,  'H': 1, 'N': 4, 'D': 8192},
    'B1_T8K_H1_N8_D8K':  {'B': 1, 'T': 8192,  'H': 1, 'N': 8, 'D': 8192},
}

_hc_pre_inputs = {
    'x': TensorSpec(shape_fn=shape_BTND),
    'pre': TensorSpec(shape_fn=shape_BTN, dtype='float32'),
}

_hc_post_inputs = {
    'x': TensorSpec(shape_fn=shape_BTND),
    'branch': TensorSpec(shape_fn=shape_BTD),
    'post': TensorSpec(shape_fn=shape_BTN, dtype='float32'),
}

_mhc_post_inputs = {
    **_hc_post_inputs,
    'mixing': TensorSpec(shape_fn=shape_BTNN, dtype='float32'),
}

register_op(OpConfig(
    name='fused_hc_pre',
    import_path='fla.ops.hc',
    inputs=_hc_pre_inputs,
    output_is_tuple=False,
    category='hc',
    dim_constraints={'H': [1]},
    default_shapes=_hc_default_shapes,
    backend_env={'gluon': 'FLA_GLUON', 'tilelang': 'FLA_TILELANG'},
))

register_op(OpConfig(
    name='naive_hc_pre',
    import_path='fla.ops.hc',
    inputs=_hc_pre_inputs,
    output_is_tuple=False,
    category='hc',
    dim_constraints={'H': [1]},
    default_shapes=_hc_default_shapes,
))

register_op(OpConfig(
    name='fused_ihc_post',
    import_path='fla.ops.hc',
    inputs=_hc_post_inputs,
    func_name='fused_hc_post',
    output_is_tuple=False,
    category='hc',
    dim_constraints={'H': [1]},
    default_shapes=_hc_default_shapes,
    backend_env={'gluon': 'FLA_GLUON', 'tilelang': 'FLA_TILELANG'},
))

register_op(OpConfig(
    name='naive_ihc_post',
    import_path='fla.ops.hc',
    inputs=_hc_post_inputs,
    func_name='naive_hc_post',
    output_is_tuple=False,
    category='hc',
    dim_constraints={'H': [1]},
    default_shapes=_hc_default_shapes,
))

register_op(OpConfig(
    name='fused_mhc_post',
    import_path='fla.ops.hc',
    inputs=_mhc_post_inputs,
    func_name='fused_hc_post',
    output_is_tuple=False,
    category='hc',
    dim_constraints={'H': [1]},
    default_shapes=_hc_default_shapes,
    backend_env={'gluon': 'FLA_GLUON', 'tilelang': 'FLA_TILELANG'},
))

register_op(OpConfig(
    name='naive_mhc_post',
    import_path='fla.ops.hc',
    inputs=_mhc_post_inputs,
    func_name='naive_hc_post',
    output_is_tuple=False,
    category='hc',
    dim_constraints={'H': [1]},
    default_shapes=_hc_default_shapes,
))

_sinkhorn_default_shapes = {
    'B1_T8K_H1_N4':  {'B': 1, 'T': 8192,  'H': 1, 'N': 4, 'D': 1},
    'B1_T8K_H1_N8':  {'B': 1, 'T': 8192,  'H': 1, 'N': 8, 'D': 1},
    'B1_T32K_H1_N4': {'B': 1, 'T': 32768, 'H': 1, 'N': 4, 'D': 1},
    'B1_T32K_H1_N8': {'B': 1, 'T': 32768, 'H': 1, 'N': 8, 'D': 1},
}

_sinkhorn_inputs = {
    'logits': TensorSpec(shape_fn=shape_BTHNN, dtype='float32'),
}

register_op(OpConfig(
    name='sinkhorn',
    import_path='fla.ops.utils.sinkhorn',
    inputs=_sinkhorn_inputs,
    output_is_tuple=False,
    category='sinkhorn',
    test_file='tests/ops/utils/test_sinkhorn.py',
    dim_constraints={'H': [1]},
    default_shapes=_sinkhorn_default_shapes,
    backend_env={'gluon': 'FLA_GLUON', 'tilelang': 'FLA_TILELANG'},
))

register_op(OpConfig(
    name='naive_sinkhorn',
    import_path='fla.ops.utils.sinkhorn',
    inputs=_sinkhorn_inputs,
    output_is_tuple=False,
    category='sinkhorn',
    test_file='tests/ops/utils/test_sinkhorn.py',
    dim_constraints={'H': [1]},
    default_shapes=_sinkhorn_default_shapes,
))


# --- NSA (native sparse attention) — GQA + structured block selection ---
# q carries HQ query heads while k/v carry H kv heads (GQA; HQ/H a power of two
# and >= 16). block_indices is a causal random selection that must be built
# explicitly — the generic randn/randint input factory cannot produce a valid one.


def _shape_nsa_gate(B, T, H, D, HQ=None, **kw):
    if HQ is None:
        raise ValueError("NSA gate shape requires HQ")
    return (B, T, HQ)


def _shape_nsa_compressed_k(B, T, H, D, block_size=64, **kw):
    return (B, (T + block_size - 1) // block_size, H, D)


def _shape_nsa_compressed_v(B, T, H, D, V=None, block_size=64, **kw):
    if V is None:
        raise ValueError("NSA value shape requires V")
    return (B, (T + block_size - 1) // block_size, H, V)


def _shape_nsa_v(B, T, H, D, V=None, **kw):
    if V is None:
        raise ValueError("NSA value shape requires V")
    return (B, T, H, V)


def _nsa_compression_post_init(inputs, B, T, H, D, block_size=64, **kw):
    inputs['TK'] = T
    inputs['block_size'] = block_size
    inputs['scale'] = D**-0.5


def _nsa_windowed_post_init(inputs, B, T, H, D, S=16, block_size=64, window_size=512, **kw):
    inputs['block_counts'] = S
    inputs['block_size'] = block_size
    inputs['scale'] = D**-0.5
    inputs['window_size'] = window_size


_nsa_compression_bq_shapes = {
    'B1_T8K_H4_HQ64_K32_V32': {
        'B': 1, 'T': 8192, 'H': 4, 'HQ': 64, 'D': 32, 'V': 32, 'S': 16, 'block_size': 64,
    },
    'B1_T16K_H4_HQ64_K32_V32': {
        'B': 1, 'T': 16384, 'H': 4, 'HQ': 64, 'D': 32, 'V': 32, 'S': 16, 'block_size': 64,
    },
    'B1_T32K_H4_HQ64_K32_V32': {
        'B': 1, 'T': 32768, 'H': 4, 'HQ': 64, 'D': 32, 'V': 32, 'S': 16, 'block_size': 64,
    },
    'B1_T16K_H4_HQ64_K64_V128': {
        'B': 1, 'T': 16384, 'H': 4, 'HQ': 64, 'D': 64, 'V': 128, 'S': 16, 'block_size': 64,
    },
}


register_op(OpConfig(
    name='parallel_nsa_compression',
    import_path='fla.ops.nsa.compression',
    inputs={
        'q': TensorSpec(shape_q_hq),
        'k': TensorSpec(_shape_nsa_compressed_k),
        'v': TensorSpec(_shape_nsa_compressed_v),
    },
    post_init=_nsa_compression_post_init,
    output_is_tuple=True,
    default_shapes=_nsa_compression_bq_shapes,
    category='nsa',
    test_file='tests/ops/test_nsa.py',
))

register_op(OpConfig(
    name='parallel_nsa_windowed',
    import_path='fla.ops.nsa',
    func_name='parallel_nsa',
    inputs={
        'q': TensorSpec(shape_q_hq),
        'k': TensorSpec(shape_BTHD),
        'v': TensorSpec(_shape_nsa_v),
        'g_cmp': TensorSpec(_shape_nsa_gate, transform=sigmoid_transform),
        'g_slc': TensorSpec(_shape_nsa_gate, transform=sigmoid_transform),
        'g_swa': TensorSpec(_shape_nsa_gate, transform=sigmoid_transform),
    },
    post_init=_nsa_windowed_post_init,
    output_is_tuple=False,
    default_shapes=_nsa_compression_bq_shapes,
    category='nsa',
    test_file='tests/ops/test_nsa.py',
))


def _nsa_post_init(inputs, B, T, H, D, HQ=None, S=16, block_size=64, **kw):
    # build block_indices [B, T, H, S]: for each query t, pick S of the causal
    # blocks (block i is selectable iff i <= t // block_size), -1-padded when
    # fewer than S exist, then sorted — mirroring tests/ops/test_nsa.py.
    device = inputs['q'].device
    NS = (T + block_size - 1) // block_size
    valid = (torch.arange(NS, device=device)[None, None, None, :]
             <= (torch.arange(T, device=device) // block_size)[None, :, None, None])
    scores = torch.rand(B, T, H, NS, device=device).masked_fill(~valid, float('-inf'))
    topv, topi = scores.topk(min(S, NS), dim=-1)
    block_indices = topi.masked_fill(topv == float('-inf'), -1).sort(-1)[0].to(torch.long)
    inputs['block_indices'] = block_indices.contiguous()
    inputs['block_counts'] = S
    inputs['block_size'] = block_size


_nsa_shapes = {
    'B1_T8K_H1_HQ32_D128_S16':  {'B': 1, 'T': 8192,  'H': 1, 'HQ': 32, 'D': 128, 'S': 16, 'block_size': 64},
    'B1_T16K_H1_HQ64_D128_S16': {'B': 1, 'T': 16384, 'H': 1, 'HQ': 64, 'D': 128, 'S': 16, 'block_size': 64},
    'B1_T32K_H1_HQ64_D256_S16': {'B': 1, 'T': 32768, 'H': 1, 'HQ': 64, 'D': 256, 'S': 16, 'block_size': 64},
    'B1_T64K_H1_HQ128_D256_S16': {'B': 1, 'T': 65536, 'H': 1, 'HQ': 128, 'D': 256, 'S': 16, 'block_size': 64},
    'B1_T128K_H1_HQ128_D256_S16': {'B': 1, 'T': 131072, 'H': 1, 'HQ': 128, 'D': 256, 'S': 16, 'block_size': 64},
}

register_op(OpConfig(
    name='parallel_nsa',
    import_path='fla.ops.nsa',
    inputs={
        'q': TensorSpec(shape_q_hq),
        'k': TensorSpec(shape_BTHD),
        'v': TensorSpec(shape_BTHD),
    },
    post_init=_nsa_post_init,
    output_is_tuple=False,
    default_shapes=_nsa_shapes,
    category='nsa',
    test_file='tests/ops/test_nsa.py',
))


# --- Fused GEMM utilities (fla.ops.utils.matmul / addmm) ---

def shape_MK(B, T, H, D, **kw):
    return (T, H * D)


def shape_KN(B, T, H, D, **kw):
    return (H * D, H * D)


def shape_MN(B, T, H, D, **kw):
    return (T, H * D)


_matmul_shapes = {
    'M2048_K2048_N2048': {'B': 1, 'T': 2048, 'H': 16, 'D': 128},
    'M4096_K4096_N4096': {'B': 1, 'T': 4096, 'H': 32, 'D': 128},
    'M8192_K2048_N2048': {'B': 1, 'T': 8192, 'H': 16, 'D': 128},
    'M1024_K512_N512':   {'B': 1, 'T': 1024, 'H': 4,  'D': 128},
    'M2048_K256_N256':   {'B': 1, 'T': 2048, 'H': 2,  'D': 128},
    'M8192_K64_N64':     {'B': 1, 'T': 8192, 'H': 1,  'D': 64},
}

register_op(OpConfig(
    name='matmul',
    import_path='fla.ops.utils',
    inputs={
        'a': TensorSpec(shape_MK, requires_grad=False),
        'b': TensorSpec(shape_KN, requires_grad=False),
    },
    output_is_tuple=False,
    skip_backward=True,
    default_shapes=_matmul_shapes,
    category='utils',
    test_file='tests/ops/utils/test_matmul.py',
))

register_op(OpConfig(
    name='addmm',
    import_path='fla.ops.utils',
    inputs={
        'x': TensorSpec(shape_MN, requires_grad=False),
        'a': TensorSpec(shape_MK, requires_grad=False),
        'b': TensorSpec(shape_KN, requires_grad=False),
    },
    output_is_tuple=False,
    skip_backward=True,
    default_shapes=_matmul_shapes,
    category='utils',
    test_file='tests/ops/utils/test_matmul.py',
))
