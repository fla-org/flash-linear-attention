## Summary

Fixes [issue #1611](https://github.com/fla-org/flash-linear-attention/issues/1611) by preventing synthetic left-padding tokens from being processed against an existing MoM short-convolution cache. Cached routed continuations now preserve the q/k/v convolution history, including cases where only one memory receives fewer than `conv_size` tokens.

The regression covers two fixed-routing cases with the short continuation assigned to different memories. It compares full-sequence execution with cached `4 + 5 + 1` execution, including the follow-on single-token decode that previously inherited corrupted state.

## Test plan

- `CUDA_VISIBLE_DEVICES=2 FLA_CI_ENV=0 python -m pytest -q tests/layers/test_layer_cache_layer_idx.py tests/layers/test_mom.py tests/models/test_hybrid_attention.py tests/models/test_modeling_mom.py tests/models/test_modeling_utils.py`
  - NVIDIA A800-SXM4-80GB
  - PyTorch `2.10.0+cu130`
  - Triton `3.6.0`
  - CUDA `13.0`
  - Result: **628 passed, 11 skipped**
- `python -m ruff check fla/layers/mom.py tests/layers/test_mom.py`
  - Result: passed
- `python scripts/check_header.py --check`
  - Result: passed
- `git diff --check`
  - Result: passed
- `python -m autopep8 --diff fla/layers/mom.py tests/layers/test_mom.py`
  - Result: no formatting differences

`python -m pre_commit run --files fla/layers/mom.py tests/layers/test_mom.py` passed all configured hooks, including Ruff, autopep8, private-key detection, conflict detection, and the Triton forbidden-pattern check.

## Benchmark / NCU

N/A. This is a correctness fix in the MoM cached-convolution path and does not change a kernel algorithm or introduce a performance optimization. No benchmark was run.

## Breaking changes

None. Public APIs, cache structures, checkpoint compatibility, routing behavior, and supported dtypes remain unchanged. The change affects cached MoM calls whose routed sequence contains a short continuation and preserves the logical convolution history for those calls.

## Checklist

- [x] I have read [CONTRIBUTING.md](https://github.com/fla-org/flash-linear-attention/blob/main/CONTRIBUTING.md) and follow its conventions (code style, docstrings, commit prefixes).
- [x] I have read [AGENTS.md](https://github.com/fla-org/flash-linear-attention/blob/main/AGENTS.md) and, where my change matches its scope, the relevant skill under [.agents/skills](https://github.com/fla-org/flash-linear-attention/tree/main/.agents/skills).
- [x] Dependent tests pass locally or in CI, and new behavior is covered by tests where applicable (tick as N/A for changes with no testable code, e.g. docs-only).
- [x] Kernel changes include same-hardware before/after benchmark numbers, dense + varlen where applicable (N/A: this PR changes a layer cache guard and tests, not a kernel).
- [ ] This PR is minor/cosmetic-only (typo, formatting, style-only tweaks) — tick only if it is, and justify below.
- [ ] I understand this PR exceeds 500 changed lines and have explained its single purpose and why it should stay together below.
