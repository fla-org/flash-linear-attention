# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Build and install the pinned Ascend C ``fla_npu`` submodule from source."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBMODULE_REL = Path('third_party') / 'flash-linear-attention-npu'
_DEFAULT_PINNED_COMMIT = '6f7ea1c6d08fe6589fe491fe4d07a8b73ba3ef1c'


def _read_pinned_commit(repo_root: Path) -> str:
    submodule_posix = SUBMODULE_REL.as_posix()
    head_lookup = subprocess.run(
        ['git', '-C', str(repo_root), 'rev-parse', f'HEAD:{submodule_posix}'],
        capture_output=True,
        text=True,
        check=False,
    )
    if head_lookup.returncode == 0 and len(head_lookup.stdout.strip()) == 40:
        return head_lookup.stdout.strip()
    index_lookup = subprocess.run(
        ['git', '-C', str(repo_root), 'ls-files', '--stage', '--', submodule_posix],
        capture_output=True,
        text=True,
        check=False,
    )
    if index_lookup.returncode == 0:
        parts = index_lookup.stdout.strip().split()
        if len(parts) >= 2 and parts[0] == '160000' and len(parts[1]) == 40:
            return parts[1]
    return _DEFAULT_PINNED_COMMIT


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str], dry_run: bool) -> None:
    print(f"+ (cd {cwd} && {' '.join(cmd)})")
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def _ensure_submodule(repo_root: Path, submodule_dir: Path, *, init: bool, dry_run: bool) -> None:
    if (submodule_dir / 'setup.py').is_file():
        return
    if not init:
        raise RuntimeError(
            f'Submodule {SUBMODULE_REL} is not initialized. '
            f'Run `git submodule update --init --checkout {SUBMODULE_REL}` or pass --init.'
        )
    _run(
        ['git', 'submodule', 'update', '--init', '--checkout', SUBMODULE_REL.as_posix()],
        cwd=repo_root,
        env=os.environ.copy(),
        dry_run=dry_run,
    )


def _verify_commit(repo_root: Path, submodule_dir: Path, *, allow_mismatch: bool, dry_run: bool) -> None:
    if allow_mismatch or dry_run or not (submodule_dir / 'setup.py').is_file():
        return
    expected = _read_pinned_commit(repo_root)
    result = subprocess.run(
        ['git', '-C', str(submodule_dir), 'rev-parse', 'HEAD'],
        capture_output=True,
        text=True,
        check=True,
    )
    actual = result.stdout.strip()
    if actual != expected:
        raise RuntimeError(
            f'{SUBMODULE_REL} is at {actual}, expected pinned commit {expected}. '
            f'Run `git submodule update --checkout {SUBMODULE_REL}` or pass --allow-commit-mismatch.'
        )
    dirty_check = subprocess.run(
        ['git', '-C', str(submodule_dir), 'diff', '--quiet', 'HEAD', '--'],
        capture_output=True,
        text=True,
        check=False,
    )
    if dirty_check.returncode != 0:
        raise RuntimeError(
            f'{SUBMODULE_REL} has local modifications to tracked files relative to pinned commit {expected}. '
            f'Revert/clean the submodule or pass --allow-commit-mismatch for local development.'
        )


def build_and_install(
    *,
    repo_root: Path = REPO_ROOT,
    soc: str | None = None,
    ops: str | None = None,
    opp_run: str | None = None,
    init: bool = True,
    allow_commit_mismatch: bool = False,
    dry_run: bool = False,
) -> list[list[str]]:
    submodule_dir = repo_root / SUBMODULE_REL
    _ensure_submodule(repo_root, submodule_dir, init=init, dry_run=dry_run)
    _verify_commit(repo_root, submodule_dir, allow_mismatch=allow_commit_mismatch, dry_run=dry_run)

    env = os.environ.copy()
    if soc:
        env['FLA_NPU_SOC'] = soc
    if ops:
        env['FLA_NPU_OPS'] = ops
    if not dry_run and not any(env.get(k) for k in ('ASCEND_TOOLKIT_HOME', 'ASCEND_HOME_PATH', 'ASCEND_OPP_PATH')):
        raise RuntimeError('CANN environment not detected; source Ascend set_env.sh before building fla_npu.')

    commands: list[list[str]] = []
    if opp_run:
        with tempfile.TemporaryDirectory(prefix='fla_npu_build_') as tmp:
            dist_dir = Path(tmp) / 'dist'
            build_cmd = [
                sys.executable,
                'setup.py',
                'build_py',
                '--opp-run',
                str(Path(opp_run).resolve()),
                'bdist_wheel',
                '--dist-dir',
                str(dist_dir),
            ]
            commands.append(build_cmd)
            _run(build_cmd, cwd=submodule_dir, env=env, dry_run=dry_run)
            wheels = [str(p) for p in sorted(dist_dir.glob('*.whl'))] if not dry_run else [str(dist_dir / 'fla_npu.whl')]
            if not wheels:
                raise RuntimeError(f'No fla_npu wheel produced under {dist_dir}')
            install_cmd = [sys.executable, '-m', 'pip', 'install', '--no-deps', '--force-reinstall', *wheels]
            commands.append(install_cmd)
            _run(install_cmd, cwd=repo_root, env=env, dry_run=dry_run)
        return commands

    install_cmd = [sys.executable, '-m', 'pip', 'install', '--no-build-isolation', '--no-deps', str(submodule_dir)]
    commands.append(install_cmd)
    _run(install_cmd, cwd=repo_root, env=env, dry_run=dry_run)
    return commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Build and install the pinned fla_npu Ascend C submodule.')
    parser.add_argument('--soc', default=None, help='Target SoC passed via FLA_NPU_SOC (e.g. ascend910b, ascend910_93).')
    parser.add_argument('--ops', default=None, help='Optional operator filter passed via FLA_NPU_OPS.')
    parser.add_argument('--opp-run', default=None, help='Optional prebuilt OPP .run package to embed.')
    parser.add_argument('--no-init', action='store_true', help='Fail instead of running git submodule update --init.')
    parser.add_argument(
        '--allow-commit-mismatch',
        action='store_true',
        help='Skip pinned commit SHA and tracked-file cleanliness verification (for local development).',
    )
    parser.add_argument('--dry-run', action='store_true', help='Print build/install commands without executing them.')
    args = parser.parse_args(argv)

    build_and_install(
        soc=args.soc,
        ops=args.ops,
        opp_run=args.opp_run,
        init=not args.no_init,
        allow_commit_mismatch=args.allow_commit_mismatch,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
