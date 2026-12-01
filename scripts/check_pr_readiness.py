#!/usr/bin/env python3
"""Check the local invariants required before creating an FLA pull request."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

COMMIT_SUBJECT = re.compile(r"^\[[A-Za-z][A-Za-z0-9]*\]\s.+")
REQUIRED_CHECKLIST = (
    r"I have read \[CONTRIBUTING\.md\]",
    r"I have read \[AGENTS\.md\]",
    r"Dependent tests pass",
    r"Kernel changes include",
)


def run_git(worktree: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(worktree), *args],
        check=True,
        text=True,
        capture_output=True,
    )
    return result.stdout


def changed_paths(worktree: Path) -> list[str]:
    paths = []
    for line in run_git(worktree, "status", "--short", "--untracked-files=all").splitlines():
        if not line:
            continue
        path = line[3:]
        if " -> " in path:
            path = path.rsplit(" -> ", 1)[-1]
        paths.append(path)
    return paths


def check_worktree(worktree: Path, base: str) -> list[str]:
    errors = []
    paths = changed_paths(worktree)
    leaked = [path for path in paths if path == "plans" or path.startswith("plans/")]
    if leaked:
        errors.append("implementation worktree contains plans/: " + ", ".join(leaked))

    for line in run_git(worktree, "log", "--format=%H%x00%P%x00%s", f"{base}..HEAD").splitlines():
        commit, parents, subject = line.split("\x00", 2)
        if len(parents.split()) > 1:
            continue
        if not COMMIT_SUBJECT.fullmatch(subject):
            errors.append(f"invalid commit subject {commit[:7]}: {subject}")
    return errors


def check_body(body_path: Path) -> list[str]:
    body = body_path.read_text()
    errors = []
    for pattern in REQUIRED_CHECKLIST:
        if not re.search(rf"^[ \t]*- \[x\][ \t].*{pattern}", body, re.IGNORECASE | re.MULTILINE):
            errors.append(f"PR body checklist is not checked: {pattern}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", type=Path, required=True)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--pr-body", type=Path, required=True)
    args = parser.parse_args()

    errors = check_worktree(args.worktree, args.base) + check_body(args.pr_body)
    paths = changed_paths(args.worktree)
    print(f"worktree: {args.worktree}")
    print(f"changed paths: {len(paths)}")
    print(f"pr body: {args.pr_body}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("PR readiness checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
