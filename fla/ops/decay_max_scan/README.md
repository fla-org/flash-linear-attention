# decay_max_scan

Input-dependent decay running-max scan: `e_t = max(x_t, g_t * e_{t-1})` with `g_t = exp(-softplus(x_t * v_d + b_d))`.

## Recurrence

Per lane (b, d, h), with input `x_t` and per-channel decay parameters `v_d, b_d`:

```
g_t = exp(-softplus(x_t * v_d + b_d))    # input-dependent decay, g_t in (0, 1)
e_t = max(x_t, g_t * e_{t-1})
```

`e_t` is the decay-weighted running maximum `max_{s<=t} x_s * prod_{r=s+1..t} g_r`. Unlike cummax it can decrease, because the gate forgets the running peak, while the maximum is still retrieved exactly.

A sequence starts from its initial state if one is given and from `x_0` otherwise; no sentinel value stands in for a missing state. When `x_t` ties with `g_t * e_{t-1}`, the input branch wins, so the gradient of that step goes to `x_t` only.

## Entry points

- `chunk_decay_max_scan(x, decay_v, decay_b, initial_state, cu_seqlens)` evaluates a whole sequence for training and prefill.
  It returns the outputs `[B, T, D, H]` in `x.dtype`, the final states `[N, D, H]` in float32, and the gradients of `x`, `initial_state`, `decay_v` and `decay_b`.
- `fused_recurrent_decay_max_scan(x, decay_v, decay_b, initial_state)` updates a `[B, D, H]` state from a single token.
- `torch_decay_max_scan` is the vectorized torch evaluation and `naive_decay_max_scan` the sequential reference used by the tests.

A packed batch has a batch size of 1 and comes with `cu_seqlens`, which must start at zero, increase strictly and end at `T`; it then needs one `[D, H]` initial state per sequence. `decay_v` and `decay_b` are given together; without them the scan is a pure running max.

## Evaluation

`e_t = max_{s<=t} x_s * prod_{r=s+1..t} g_r` is a scan under the associative semiring `(max, *)`:

```
combine((m_l, d_l), (m_r, d_r)) = (max(m_r, d_r * m_l), d_r * d_l)
```

The torch fallback runs a Hillis-Steele doubling scan over 128-token chunks and chains the chunks with the same combination. It needs no division, so a decayed history term underflows to zero instead of being amplified by `x / prefix`, and decay products are never clamped.

The Triton backend runs dense and packed batches through the same scan over chunks of packed rows. A dense batch is `B` sequences of equal length, so its layout follows from `T` alone; a packed batch reads it from `cu_seqlens`. Each direction runs as three passes: a chunk-local reverse scan that produces the carry of every chunk, one sequential sweep per sequence that composes the carries into the state (forward) or the incoming gradient (backward) of each chunk, and a pass with one program per chunk that writes the outputs or the gradients. The sequential sweep visits `T / 128` chunks, so the work stays linear in `T`, and the backward recomputes the per-position coefficients from the saved tensors instead of materializing them. Lanes `(d, h)` are flattened so that loads are contiguous, and all address arithmetic is in int64.

## State and memory

The recurrent state is one scalar per lane, so decoding with `fused_recurrent_decay_max_scan` is O(1) in the sequence length. Training with `chunk_decay_max_scan` is not: its backward saves the `[B, T, D, H]` inputs and outputs, and its peak memory grows with `B * T * D * H`.
