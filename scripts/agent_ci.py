# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

PLATFORMS = {"h100", "ascend-a2", "ascend-a5"}

COLLECT_NODEIDS = """
import json
import sys
from pathlib import Path

import pytest

class CollectionPlugin:
    def pytest_collection_finish(self, session):
        Path(sys.argv[1]).write_text(json.dumps([item.nodeid for item in session.items]), encoding="utf-8")

raise SystemExit(pytest.main(["--collect-only", "-q", *sys.argv[2:]], plugins=[CollectionPlugin()]))
"""


class AgentCIError(ValueError):
    pass


def load_catalog(path: Path) -> dict:
    catalog = json.loads(path.read_text())
    if catalog.get("schema_version") != 1 or not isinstance(catalog.get("suites"), dict):
        raise AgentCIError("Invalid agent test catalog")
    for name, suite in catalog["suites"].items():
        root = PurePosixPath(suite["root"])
        if root.is_absolute() or ".." in root.parts or not (suite["root"].startswith("tests/") or suite["root"] in {"tests", "scripts/tests"}):
            raise AgentCIError(f"Invalid root for suite {name}")
        if not suite.get("dispatch"):
            raise AgentCIError(f"Missing dispatch modes for suite {name}")
        platforms = suite.get("platforms", [])
        if not platforms or any(platform not in PLATFORMS for platform in platforms):
            raise AgentCIError(f"Invalid platforms for suite {name}")
    return catalog


def validate_platform(catalog: dict, suite_name: str, platform: str) -> None:
    if platform not in PLATFORMS:
        raise AgentCIError(f"Unsupported platform: {platform}")
    if platform not in catalog["suites"][suite_name]["platforms"]:
        raise AgentCIError(f"Suite {suite_name} is not supported on {platform}")


def validate_targets(catalog: dict, suite_name: str, raw_targets: str, repo: Path) -> list[str]:
    if suite_name not in catalog["suites"]:
        raise AgentCIError(f"Unknown test suite: {suite_name}")
    suite = catalog["suites"][suite_name]
    root = suite["root"]
    targets = raw_targets.split()
    if not targets:
        raise AgentCIError("At least one test target is required")
    for target in targets:
        file_part = target.split("::", 1)[0]
        path = PurePosixPath(file_part)
        if path.is_absolute() or ".." in path.parts:
            raise AgentCIError(f"Invalid test target: {target}")
        if file_part != root and not file_part.startswith(f"{root}/"):
            raise AgentCIError(f"Test target is outside {root}: {target}")
        if suite.get("top_level_only") and len(path.parts) != 2:
            raise AgentCIError(f"Test target is not a top-level test: {target}")
        repo_path = repo / file_part
        if path.suffix == ".py":
            if not repo_path.is_file():
                raise AgentCIError(f"Test target does not exist: {target}")
        elif not repo_path.is_dir():
            raise AgentCIError(f"Invalid test target: {target}")
        if target.startswith("-"):
            raise AgentCIError(f"Pytest options are not test targets: {target}")
    return targets


def validate_dispatch(catalog: dict, suite_name: str, dispatch: str) -> list[str]:
    allowed = catalog["suites"][suite_name]["dispatch"]
    if dispatch not in allowed:
        raise AgentCIError(f"Dispatch mode {dispatch} is not allowed for {suite_name}")
    if dispatch == "both":
        return ["on", "off"]
    return [dispatch]


def read_junit(path: Path) -> dict:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    result = {"tests": 0, "skipped": 0, "failures": 0, "errors": 0}
    for key in result:
        result[key] = sum(int(suite.attrib.get(key, "0")) for suite in suites)
    return result


def require_evidence(result: dict) -> None:
    if result["tests"] == 0:
        raise AgentCIError("Pytest collected zero tests; this is not passing evidence")
    if result["skipped"] == result["tests"]:
        raise AgentCIError("All tests were skipped; this is not passing evidence")


def collect_targets(repo: Path, targets: list[str], env: dict, output: Path) -> list[str]:
    paths = list(dict.fromkeys(target.split("::", 1)[0] for target in targets))
    output = output.resolve()
    output.unlink(missing_ok=True)
    completed = subprocess.run(
        [sys.executable, "-c", COLLECT_NODEIDS, str(output), *paths],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    log = output.with_suffix(".log")
    log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode != 0 or not output.is_file():
        raise AgentCIError(f"Pytest collection failed (exit {completed.returncode}); see {log}")
    nodeids = json.loads(output.read_text(encoding="utf-8"))
    if not nodeids:
        raise AgentCIError(f"Pytest collected zero tests; see {log}")
    failures = []
    for target in targets:
        path, separator, node = target.partition("::")
        selector = str(PurePosixPath(path)) + separator + node
        if any(nodeid == selector or nodeid.startswith((f"{selector}::", f"{selector}[", f"{selector}/")) for nodeid in nodeids):
            continue
        prefix = selector.split("[", 1)[0]
        candidates = [nodeid for nodeid in nodeids if nodeid.startswith(prefix)]
        available = "\n".join(candidates[:20]) or f"see {output}"
        failures.append(f"Unknown pytest target: {target}\nCollected node IDs (up to 20):\n{available}")
    if failures:
        raise AgentCIError("\n".join(failures))
    return nodeids


def run_targets(catalog: dict, repo: Path, platform: str, suite: str, targets: list[str], dispatch: str, results: Path) -> dict:
    records = []
    failures = []
    pytest_args = []
    if platform in {"ascend-a2", "ascend-a5"} and suite != "cp":
        pytest_args = ["-n", "8", "--dist", "load"]
    for mode in validate_dispatch(catalog, suite, dispatch):
        env = os.environ.copy()
        if mode == "off":
            env["FLA_DISABLE_BACKEND_DISPATCH"] = "1"
        else:
            env.pop("FLA_DISABLE_BACKEND_DISPATCH", None)
        try:
            collect_targets(repo, targets, env, results / f"{mode}-collection.json")
        except AgentCIError as error:
            failures.append(f"Pytest collection ({mode}): {error}")
            continue
        for index, target in enumerate(targets):
            junit = results / f"{mode}-{index}.xml"
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-s", "-v", "--exitfirst", *pytest_args, f"--junitxml={junit}", target],
                cwd=repo,
                env=env,
                check=False,
            )
            if not junit.is_file():
                failures.append(f"Pytest did not produce JUnit XML for {target} ({mode})")
                continue
            result = read_junit(junit)
            result.update({"target": target, "dispatch": mode, "exit_code": completed.returncode})
            records.append(result)
            try:
                require_evidence(result)
            except AgentCIError as error:
                failures.append(f"{target} ({mode}): {error}")
            if completed.returncode != 0:
                failures.append(f"Pytest failed for {target} ({mode}); see JUnit XML")
    return {"test_count": len(records), "results": records, "failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--platform", choices=sorted(PLATFORMS), required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--dispatch", choices=["off", "on", "both"], required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    repo = args.repo.resolve()
    catalog_path = args.catalog or repo / ".github/agent-tests/catalog.json"
    catalog = load_catalog(catalog_path)
    targets = validate_targets(catalog, args.suite, args.targets, repo)
    validate_platform(catalog, args.suite, args.platform)
    validate_dispatch(catalog, args.suite, args.dispatch)
    if args.validate_only:
        print(json.dumps({
            "valid": True,
            "platform": args.platform,
            "suite": args.suite,
            "targets": targets,
            "dispatch": args.dispatch,
        }))
        return 0
    if not args.results or not args.metadata:
        parser.error("--results and --metadata are required unless --validate-only is used")
    args.results.mkdir(parents=True, exist_ok=True)
    metadata = {
        "attempt_id": os.environ.get("FLA_AGENT_ATTEMPT_ID"),
        "base_sha": os.environ.get("FLA_AGENT_BASE_SHA"),
        "head_sha": os.environ.get("FLA_AGENT_HEAD_SHA"),
        "platform": args.platform,
        "suite": args.suite,
        "dispatch": args.dispatch,
    }
    summary = run_targets(catalog, repo, args.platform, args.suite, targets, args.dispatch, args.results)
    metadata.update({"status": "invalid_or_failed" if summary["failures"] else "passed", **summary})
    if summary["failures"]:
        metadata["error"] = "; ".join(summary["failures"])
    args.metadata.write_text(json.dumps(metadata, indent=2) + "\n")
    if summary["failures"]:
        raise AgentCIError(metadata["error"])
    print(json.dumps(metadata))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AgentCIError as error:
        print(f"agent-ci error: {error}", file=sys.stderr)
        raise SystemExit(2)
