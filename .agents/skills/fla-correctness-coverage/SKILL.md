---
name: fla-correctness-coverage
description: Select and run correctness coverage for FLA kernels and modules, including gradients, dispatch boundaries, and Triton addressing changes.
---

# FLA Correctness Coverage

Use [fla-design-coverage](../fla-design-coverage/SKILL.md) when the change needs a new numerical or routing contract. This skill turns that contract into tests; [CONTRIBUTING.md](../../../CONTRIBUTING.md#testing) defines references, tolerances, test structure, and platform conventions.

## Select coverage

Read the affected tests and callers before adding cases. Follow [test organization and naming](../../../CONTRIBUTING.md#test-organization-and-naming): if existing entry-point tests already exercise a pure performance, refactor, or guard change, run and report them instead of adding synthetic tests. When new coverage is needed, try the existing parameter matrix first, and add a function or file only when its setup or scope requires one. Cover reachable gaps across the applicable dimensions together, rather than testing each flag only in isolation:

| Dimension   | Cases that can expose different behavior                                         |
| ----------- | -------------------------------------------------------------------------------- |
| Layout      | Dense and varlen, partial chunks, long sequences, asymmetric QK/value dimensions |
| Features    | Gate bounds, raw/post-sigmoid beta, QK normalization, grouped value attention    |
| State       | Initial state, final state, and state gradients where supported                  |
| Numerics    | Supported dtypes, affected conversion/reduction paths, numerical boundaries      |
| Graph       | Multi-replay capture, zero-length tail padding, partial tokens, and grad reuse   |
| Routing     | Default and selected backends, verifier acceptance, rejection, and fallback      |

Compare outputs and final states against the existing reference, and check that the reference computes normalizations, gates, and reductions in the precision matching the operator's contract (keep any reference fix separate from candidate changes). Training APIs also need every supported gradient; forward-only APIs must state that backward is unsupported. Use `torch.autograd.gradcheck` where the implementation supports its required precision.

Keep tests focused on public contracts under normal autotuning, as required by [test organization and naming](../../../CONTRIBUTING.md#test-organization-and-naming). Avoid mocked kernel launches, private-attribute or autotuner-config assertions, and standalone unfused-parity tests when existing reference tests already cover the entry point. Routing tests verify selection and argument forwarding; they do not replace numerical comparisons on the actual backend.

For addressing changes, inspect casts before multiplication and test shapes that expose large offsets, partial tiles, and varlen boundaries. Follow the `tl.int64` and platform requirements in [Triton Kernels](../../../CONTRIBUTING.md#triton-kernels). Exercise changed grid/address paths on affected supported platforms. Distinguish unsupported cases from tests skipped for unavailable hardware or dependencies; record the latter as validation gaps.

The NaN allocation guard covers eligible FLA allocations in operator/module tests, including the single-rank CP graph and intra-card cache cases moved from operator tests, but not layer/model tests, spawned CP workers, or every allocation. Add explicit finite-output and finite-gradient checks to adversarial cases, and investigate a poisoned-run failure even when an ad hoc run passes.

## Run the affected paths

Discover dependent tests from the repository root:

```bash
python scripts/find_dependent_tests.py fla/ops/kda/chunk.py
FLA_CI_ENV=0 pytest tests/ops/test_kda.py -v
```

The helper lists files; it does not run them. Include reported callers and relevant `tests/modules/`, `tests/layers/`, `tests/models/`, or `tests/cp/` coverage when the change reaches those paths. Inspect skips and warning-only comparisons before calling the run a pass. Record commands, backend flags, environment, and results; reproduce failures on the unchanged baseline before labeling them pre-existing.

Read operator math only when needed: [Delta Rule](../../../fla/ops/delta_rule/README.md), [Generalized Delta Rule](../../../fla/ops/generalized_delta_rule/README.md), [Simple GLA](../../../fla/ops/simple_gla/README.md), or [context parallelism](../../../fla/ops/cp/README.md).
