# Interdomain Attention

[Interdomain Attention, §3.2](https://arxiv.org/abs/2605.24330) keeps a pair of complex memories per KV head. Both follow the same diagonal S4D transition. A dense readout mixes the modes separately for each query head.

## Recurrence

For query head $h$ in KV group $g = \lfloor h / (H / H_{kv}) \rfloor$, let $\lambda_g = \exp(\ell_g)$ with $\operatorname{Re}(\ell_g) < 0$. Folding the input response into the columns of $\tilde C_h = C_h \operatorname{diag}(\bar B_g)$ lets both memories store unscaled inputs.

$$
\begin{aligned}
h_k[t, g] &= h_k[t - 1, g] \operatorname{diag}(\lambda_g) + k_t \mathbf{1}_M^\top \in \mathbb{C}^{K \times M}, \\
h_v[t, g] &= \operatorname{diag}(\lambda_g) h_v[t - 1, g] + \mathbf{1}_M v_t^\top \in \mathbb{C}^{M \times V}, \\
a_{t, h} &= h_k[t, g]^\top q_{t, h} \in \mathbb{C}^M, \qquad
\alpha_{t, h} = 2 \operatorname{Re}(\tilde{C}_h a_{t, h}) \in \mathbb{R}^M, \\
\beta_{t, h} &= \tilde{C}_h^\top \alpha_{t, h} \in \mathbb{C}^M, \qquad
o_{t, h} = 2 \operatorname{Re}(h_v[t, g]^\top \beta_{t, h}) \in \mathbb{R}^V.
\end{aligned}
$$

The transposes are ordinary transposes without conjugation. Contracting the query first costs $\mathcal{O}(M(K+V)+M^2)$ per head per step. Within a chunk, a write at position $s$ contributes a factor $\lambda^{t-s}$ to position $t \ge s$. These powers stay bounded even for strongly damped modes.

## Usage

Use `chunk_interdomain_attn` for training and prefill. Backward accepts gradients from the output and either final state. It saves five FP32 activations of shape `[B, T, H, M]` and the key and value states at chunk boundaries to avoid recomputing them.

Use `fused_recurrent_interdomain_attn` for inference. Setting `inplace_final_state=True` overwrites the contiguous, non-overlapping initial states even if `output_final_state=False`. Sequential FP32 rounding can accumulate over long prefills.

Both operators return `(o, final_state)`. Pass `output_final_state=True` to get the state tuple for the next call. The PyTorch references `naive_chunk_interdomain_attn` and `naive_recurrent_interdomain_attn` also support FP64 when all three input features are FP64.

- `q` has shape `[B, T, H, K]`, `k` has shape `[B, T, Hkv, K]`, and `v` has shape `[B, T, Hkv, V]`. Each can independently use BF16 or FP32. The output `[B, T, H, V]` uses `q.dtype` and each gradient uses its input dtype. Require `H % Hkv == 0`.
- `log_decay` has shape `[Hkv, M, 2]` and `readout` has shape `[H, M, M, 2]`. The state tuple contains `h_k` of shape `[N, Hkv, K, M, 2]` and `h_v` of shape `[N, Hkv, M, V, 2]`. Triton expects FP32 real and imaginary pairs throughout. The caller must supply negative real log-decays. Only the references check this condition to avoid a device readback in the kernels.
- Dense batches use `N = B`. For packed batches, set `B = 1` and supply `N + 1` strictly increasing `cu_seqlens` from zero to `T`. An optional `cu_seqlens_cpu` must match those offsets. For accelerator inputs, the operator trusts this copy for both scheduling and kernel bounds to avoid a device readback.
