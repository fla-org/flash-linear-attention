# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import subprocess
from pathlib import Path

from check_pr_readiness import check_body, check_worktree

BODY = """\
- [x] I have read [CONTRIBUTING.md](../CONTRIBUTING.md)
- [x] I have read [AGENTS.md](../AGENTS.md)
- [x] Dependent tests pass locally
- [x] Kernel changes include same-hardware before/after benchmark numbers
"""


def git(worktree: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(worktree), *args], check=True, stdout=subprocess.PIPE)


def make_worktree(tmp_path: Path, subject: str) -> tuple[Path, str]:
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    git(worktree, "init", "-q")
    git(worktree, "config", "user.email", "test@example.com")
    git(worktree, "config", "user.name", "Test")
    (worktree / "source.py").write_text("value = 1\n")
    git(worktree, "add", "source.py")
    git(worktree, "commit", "-qm", "[Misc] Test base")
    base = subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip()
    (worktree / "source.py").write_text("value = 2\n")
    git(worktree, "add", "source.py")
    git(worktree, "commit", "-qm", subject)
    return worktree, base


def test_valid_worktree_and_pr_body(tmp_path):
    worktree, base = make_worktree(tmp_path, "[Fix] Preserve cache state")
    body = tmp_path / "pr.md"
    body.write_text(BODY)

    assert check_worktree(worktree, base) == []
    assert check_body(body) == []


def test_rejects_plans_in_implementation_worktree(tmp_path):
    worktree, base = make_worktree(tmp_path, "[Fix] Preserve cache state")
    (worktree / "plans" / "prs").mkdir(parents=True)
    (worktree / "plans" / "prs" / "pr.md").write_text("draft\n")

    errors = check_worktree(worktree, base)
    assert any("contains plans/" in error for error in errors)


def test_rejects_invalid_subject_and_unchecked_body(tmp_path):
    worktree, base = make_worktree(tmp_path, "fix: preserve cache state")
    body = tmp_path / "pr.md"
    body.write_text(BODY.replace("[x]", "[ ]", 1))

    errors = check_worktree(worktree, base) + check_body(body)
    assert any("invalid commit subject" in error for error in errors)
    assert any("CONTRIBUTING" in error for error in errors)
