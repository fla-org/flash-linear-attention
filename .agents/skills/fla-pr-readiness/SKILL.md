---
name: fla-pr-readiness
description: Prepare or update an FLA pull request with focused scope, verified evidence, and the current repository template.
---

# FLA PR Readiness

Read [CONTRIBUTING.md](../../../CONTRIBUTING.md) and [AGENTS.md](../../../AGENTS.md) first. Use the current [PR template](../../../.github/pull_request_template.md) for headings and checkboxes; contribution policy and template wording are not duplicated here.

## Review scope and evidence

Read the complete diff against the PR base and audit affected shared callers. State its concrete outcome in one sentence and separate independent work. Check existing issues/PRs and the applicable design discussion. Follow [scope and size](../../../CONTRIBUTING.md#pr-scope-and-size) for a cohesive change above the normal limit, and [public compatibility](../../../CONTRIBUTING.md#public-api-compatibility) when interfaces or defaults are affected.

When a change needs splitting or dependent PRs need a native GitHub stack, use [PR stacks](../fla-pr-stacks/SKILL.md) to choose boundaries, reuse existing PRs, and verify the published stack.

For code changes, discover dependent tests and run the relevant targets. For example:

```bash
python scripts/find_dependent_tests.py fla/ops/kda/chunk.py
FLA_CI_ENV=0 pytest tests/ops/test_kda.py
pre-commit run --files fla/ops/kda/chunk.py tests/ops/test_kda.py
```

For documentation-only changes, validate links, examples, and formatting as described in [Evidence by Change Type](../../../CONTRIBUTING.md#evidence-by-change-type).

The dependency helper only lists tests. Check that regression coverage exercises the changed path and that required numerical comparisons passed, including supported gradients. Review new test functions and files against [test organization and naming](../../../CONTRIBUTING.md#test-organization-and-naming); use an existing test case where it fits. Record commands, tested revision, environment, and results; distinguish failures, skips, and unrun checks. Reproduce a failure on the baseline before calling it pre-existing.

For performance-relevant changes, collect same-hardware before/after measurements under [Benchmarking](../../../CONTRIBUTING.md#benchmarking) and the relevant hardware skill. A neutral result needs numbers; explain inapplicable checks.

## Trim and align the diff

Before publishing, do one subtraction and alignment pass over the full diff:

- **Trim tests**: drop low-signal tests (mocked launches, private-attribute or autotuner-config checks, isolated pass-through verifier mocks, redundant unfused-parity tests) when existing entry-point coverage already exercises the change, and fold new cases into existing matrices within their case limits under [test organization and naming](../../../CONTRIBUTING.md#test-organization-and-naming).
- **Simplify code**: remove one-off wrappers, unnecessary helper layers, reflection checks, stale comments, and edits outside the PR's stated outcome; leave scratch logs and raw profiles outside git.
- **Align interfaces and naming**: match sibling conventions, parameter order, and keyword calls, and confirm all registered backends and verifiers stay in sync when a public signature changes.
- **Check package boundaries**: for `fla/ops/` or `fla/modules/` changes, verify `fla-core` import hygiene and exports under [public compatibility](../../../CONTRIBUTING.md#public-api-compatibility), running `tests/test_public_api.py` and `tests/test_split_package_release.py` where relevant.
- **Final lint check**: rerun `pre-commit run --files ...` and `git diff --check` after the last edit so formatting and line-length wraps are clean before publishing.

## Prepare and publish

Write for a reviewer who has not seen the conversation. Follow [PR Description](../../../CONTRIBUTING.md#pr-description) and [Evidence by Change Type](../../../CONTRIBUTING.md#evidence-by-change-type): explain the problem, resulting behavior, affected users, and evidence. Include only useful rationale or limitations; omit file inventories and the history of attempts. Keep incomplete work in draft and leave claims and checklist items consistent with actual validation.

The `check-pr-title` workflow also checks the body and size exception on edits. Preserve template checklist wording and distinguish required items from conditional ones.

`gh pr edit` fails with this repository's classic-Projects integration. Write the complete body to a temporary file and update through REST:

```bash
gh api -X PATCH "repos/fla-org/flash-linear-attention/pulls/$pr_number" -F "body=@$pr_body_file"
```

Confirm the published description, head revision, and checks. After review changes, rerun affected validation and update evidence that no longer describes the current code. Publishing and git operations remain subject to the user's authorization and repository rules.
