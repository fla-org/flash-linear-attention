---
name: fla-kda
description: Modify or review KDA gates, chunk and recurrent kernels, backend routes, and their correctness coverage.
---

# KDA

Use this skill for `fla/ops/kda/` and its tests. Public entry points are `chunk_kda` and `fused_recurrent_kda`; inspect the affected entry point's signature before changing its implementation.

## Code map

- `gate.py` defines standalone gate activations; shared chunk cumulative gate scans (`chunk_gate_cumsum_fwd` and `chunk_gate_cumsum_bwd`) live in `fla/ops/common/gate.py`.
- `chunk_fwd.py` and `chunk_bwd.py` coordinate training and shape-aware NVIDIA fused routes; `chunk_fwd_intra.py`, `chunk_fwd_wy.py`, `chunk_fwd_h.py`, `chunk_bwd_h.py`, `chunk_bwd_o.py`, `chunk_bwd_wy.py`, and `chunk_bwd_intra.py` implement the forward and backward stages.
- `backends/` contains alternative implementations and verifiers (such as `triton_ascend` and `tilelang`). Follow [backend dispatch](../fla-dispatch-backends/SKILL.md) when changing routing.
- `tests/ops/test_kda.py` contains the reference comparisons, graph capture checks, and supported gate-mode cases.

## Gate contracts

`chunk_kda` takes log-space decay when `use_gate_in_kernel=False`. With it enabled, the caller supplies raw gates and optional bias:

- Without a lower bound, activation is `-exp(A_log) * softplus(g + dt_bias)` and `A_log` is required.
- With a lower bound, activation is `lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`. Omitting `A_log` uses a multiplier of one.

`safe_gate` selects the intra-chunk implementation independently of gate activation. Safe in-kernel activation requires `-5 <= lower_bound < 0`. Pre-gated safe mode requires bounded log-space gates supplied by the caller; tests cover `[-5, 0]`, but the wrapper does not validate tensor values.

## Numerical invariants

The safe intra path uses 16-token diagonal blocks anchored to the first row of each block minus a fixed causal shift, keeping the same block size on partial blocks so appending tokens cannot move the anchor. With log gates bounded in `[-5, 0]`, 15 steps after the first row span `[-75, 0]` in natural-log units; this causal anchor bounds individual query and key rescaling factors in FP32 without leaking future gates through rounding. Preserve this causal anchoring rather than exponentiating full cumulative gates or anchoring on a future midpoint row. Inter-block decay uses paired differences whose exponents remain non-positive for monotonic decay.

The non-safe path uses token-parallel diagonal computation. Both paths share inter-block and triangular-solve stages (including hierarchical sub-chunk merges and recursive block doubling in `solve_tril`), and shape-aware NVIDIA fused routes preserve the same numerical contract. Changes to shared stages or fused routes require coverage of both safe and non-safe modes. Keep precision and tolerance changes within the design process in [AGENTS.md](../../../AGENTS.md#scope-and-direction).

## Validation

Use [correctness coverage](../fla-correctness-coverage/SKILL.md) for the test strategy. Select the KDA cases affected by the change:

- Dense and variable-length sequences; forward, final state, and supported gradients.
- Pre-gated and in-kernel gates, safe and non-safe paths, and omitted optional arguments.
- Beta activation and query/key normalization modes when touched.
- Grouped value heads and differing key/value dimensions when indexing or shapes change.
- Initial states, intermediate states, and context parallelism when their paths are touched.
- Shape-aware fused routes and graph capture (`use_graph=True`) when dispatch or static-buffer paths are touched.
- Accepted and rejected backend routes when changing verifiers.

For gate or decay changes, include the lower-bound limits, saturated gate inputs, extreme gate scales, long cumulative decay, and chunk or ragged-sequence boundaries. Test through the public entry point so the selected route and effective arguments are exercised.
