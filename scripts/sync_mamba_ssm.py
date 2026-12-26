# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Vendor the mamba-ssm Triton kernels used by `fla.layers.mamba2`.

Copies the files below from a state-spaces/mamba checkout into `fla/ops/mamba2/third_party/mamba_ssm`.
The only change is that `from mamba_ssm...` imports point to the vendored package.

Usage:
    python scripts/sync_mamba_ssm.py --src /path/to/mamba            # copy
    python scripts/sync_mamba_ssm.py --src /path/to/mamba --check    # exit 1 if the vendored copy differs
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / 'fla' / 'ops' / 'mamba2' / 'third_party' / 'mamba_ssm'
PACKAGE = 'fla.ops.mamba2.third_party.mamba_ssm'

# the import closure of `mamba_chunk_scan_combined`, `mamba_split_conv1d_scan_combined` and `selective_state_update`
FILES = [
    'mamba_ssm/ops/triton/k_activations.py',
    'mamba_ssm/ops/triton/layernorm_gated.py',
    'mamba_ssm/ops/triton/selective_state_update.py',
    'mamba_ssm/ops/triton/softplus.py',
    'mamba_ssm/ops/triton/ssd_bmm.py',
    'mamba_ssm/ops/triton/ssd_chunk_scan.py',
    'mamba_ssm/ops/triton/ssd_chunk_state.py',
    'mamba_ssm/ops/triton/ssd_combined.py',
    'mamba_ssm/ops/triton/ssd_state_passing.py',
    'mamba_ssm/utils/determinism.py',
    'mamba_ssm/utils/torch.py',
]
# written empty: upstream's top-level `__init__.py` imports the CUDA extensions
INITS = [
    'mamba_ssm/__init__.py',
    'mamba_ssm/ops/__init__.py',
    'mamba_ssm/ops/triton/__init__.py',
    'mamba_ssm/utils/__init__.py',
]

README = """# Vendored mamba-ssm kernels

Files under this directory are copied from [state-spaces/mamba](https://github.com/state-spaces/mamba) \
{version} (commit `{commit}`) by `scripts/sync_mamba_ssm.py`, \
so that `fla.layers.mamba2` does not need `mamba_ssm` installed.
They are licensed under the Apache License 2.0 in [LICENSE](LICENSE).

The only modification is that `from mamba_ssm...` imports are rewritten to `from {package}...`, \
and the package `__init__.py` files are empty.
Only the entry points that `fla.ops.mamba2` exposes are supported: other functions here, \
such as `ssd_selective_scan`, may import upstream modules that are not vendored.
Do not edit these files by hand; run the script against a newer upstream release instead.
"""


def rewrite(text: str, name: str) -> str:
    if re.search(r'^\s*import mamba_ssm\b', text, flags=re.M):
        raise ValueError(f'{name}: `import mamba_ssm` cannot be rewritten by prefix; extend the script')
    return re.sub(r'^(\s*)from mamba_ssm\b', rf'\1from {PACKAGE}', text, flags=re.M)


def expected_files(src: Path) -> dict[str, str]:
    version = re.search(r'^__version__ = "(.+)"', (src / 'mamba_ssm' / '__init__.py').read_text(), flags=re.M).group(1)
    commit = subprocess.run(['git', '-C', str(src), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    files = {'LICENSE': (src / 'LICENSE').read_text()}
    files['README.md'] = README.format(version=f'v{version}', commit=commit.stdout.strip(), package=PACKAGE)
    for path in INITS:
        files[path.removeprefix('mamba_ssm/')] = ''
    for path in FILES:
        files[path.removeprefix('mamba_ssm/')] = rewrite((src / path).read_text(), path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--src', type=Path, required=True, help='path to a state-spaces/mamba checkout')
    parser.add_argument('--check', action='store_true', help='compare instead of writing')
    args = parser.parse_args()

    files = expected_files(args.src)
    if args.check:
        stale = [name for name, text in files.items() if not (DEST / name).is_file() or (DEST / name).read_text() != text]
        present = {str(p.relative_to(DEST)) for p in DEST.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
        extra = sorted(present - set(files))
        for name in stale:
            print(f'differs from upstream: {name}')
        for name in extra:
            print(f'not in upstream file list: {name}')
        sys.exit(1 if stale or extra else 0)

    for name, text in files.items():
        (DEST / name).parent.mkdir(parents=True, exist_ok=True)
        (DEST / name).write_text(text)
    print(f'vendored {len(files)} files into {DEST}')


if __name__ == '__main__':
    main()
