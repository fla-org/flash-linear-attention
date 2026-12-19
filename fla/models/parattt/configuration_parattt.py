# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from transformers.configuration_utils import PreTrainedConfig

from fla.models.configuration_utils import (
    AttentionConfig,
    AttentionConfigBase,
    validate_attnres_config,
    validate_loss_config,
)


class ParaTTTConfig(AttentionConfigBase, PreTrainedConfig):
    model_type = 'parattt'
    keys_to_ignore_at_inference = ['past_key_values']

    def __init__(
        self,
        attn_mode: str = "chunk",
        hidden_size: int = 2048,
        expand_v: float = 1.0,
        use_short_conv: bool = True,
        conv_size: int = 4,
        head_dim: int = 128,
        num_heads: int = 16,
        memory_dim: int | None = None,
        num_iters: int = 2,
        damping: float = 0.8,
        readout: str = "centered",
        poisson_iters: bool = False,
        poisson_iters_mean: float = 2.0,
        poisson_iters_max: int = 5,
        hidden_grad_damping: float | None = 2e-4,
        swa_window_size: int | None = None,
        swa_norm: bool = False,
        swa_rope_theta: float = 10000.,
        max_position_embeddings: int = 2048,
        hidden_ratio: int | None = 4,
        intermediate_size: int | None = None,
        hidden_act: str = "swish",
        num_hidden_layers: int = 24,
        norm_eps: float = 1e-6,
        attn: AttentionConfig = None,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_norm: bool = True,
        fuse_swiglu: bool = True,
        fuse_cross_entropy: bool = True,
        fuse_linear_cross_entropy: bool = False,
        use_l2warp: bool = False,
        vocab_size: int = 32000,
        attnres_block_size: int | None = None,
        **kwargs,
    ):
        self.attn_mode = attn_mode
        self.hidden_size = hidden_size
        self.expand_v = expand_v
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.memory_dim = memory_dim
        self.num_iters = num_iters
        self.damping = damping
        self.readout = readout
        self.poisson_iters = poisson_iters
        self.poisson_iters_mean = poisson_iters_mean
        self.poisson_iters_max = poisson_iters_max
        self.hidden_grad_damping = hidden_grad_damping
        self.swa_window_size = swa_window_size
        self.swa_norm = swa_norm
        self.swa_rope_theta = swa_rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.num_hidden_layers = num_hidden_layers
        self.norm_eps = norm_eps
        self.attn = attn
        self.use_cache = use_cache
        self.initializer_range = initializer_range

        self.fuse_norm = fuse_norm
        self.fuse_swiglu = fuse_swiglu
        self.fuse_cross_entropy = fuse_cross_entropy
        self.fuse_linear_cross_entropy = fuse_linear_cross_entropy
        self.use_l2warp = use_l2warp
        self.vocab_size = vocab_size
        self.attnres_block_size = attnres_block_size

        if readout not in ("centered", "uncentered", "zero"):
            raise ValueError(f"readout must be 'centered', 'uncentered', or 'zero', got {readout!r}.")
        if num_iters < 0:
            raise ValueError(f"num_iters must be non-negative, got {num_iters}.")
        if swa_window_size is not None and swa_window_size < 1:
            raise ValueError(f"swa_window_size must be positive, got {swa_window_size}.")

        validate_loss_config(fuse_cross_entropy=fuse_cross_entropy, fuse_linear_cross_entropy=fuse_linear_cross_entropy)

        validate_attnres_config(attnres_block_size=attnres_block_size)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
