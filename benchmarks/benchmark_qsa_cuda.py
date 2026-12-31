# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""Benchmark the complete FLA QSA API against the external FlashInfer cuDNN backend.

Run: python benchmarks/benchmark_qsa_cuda.py --output results/qsa_cuda.json
"""

import argparse
import hashlib
import importlib.util
import json
import statistics
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch

from fla.ops.qsa import qsa_cuda_forward as qsa_forward
from fla.ops.qsa import qsa_cuda_indexed_forward as qsa_indexed_forward
from fla.ops.qsa.naive import naive_qsa

ROOT = Path(__file__).resolve().parents[1]


def measure(function):
    from flashinfer.testing import bench_gpu_time

    for _ in range(5):
        function()
    values = bench_gpu_time(
        function, enable_cupti=True, use_cuda_graph=True, dry_run_iters=3, repeat_iters=1, cold_l2_cache=True
    )
    assert len(values) == 1 and values[0] > 0
    return float(values[0]) * 1000


@torch.inference_mode()
def main():
    import flashinfer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("qsa_cases", ROOT / "tests/ops/qsa_cases.py")
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    torch.backends.cuda.matmul.allow_tf32 = False
    p = torch.cuda.get_device_properties(0)
    package = ROOT / "fla/ops/qsa"
    sources = [path for path in sorted(package.rglob("*")) if path.suffix in (".py", ".cu", ".cpp", ".json")]
    baseline_file = Path(flashinfer.__file__).resolve().with_name("qsa.py")
    report = {
        "candidate": "fla.ops.qsa.backends.qsa_cuda",
        "candidate_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "candidate_sources": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "baseline": "external flashinfer.qsa_forward / qsa_indexed_forward, backend=cudnn",
        "baseline_version": version("flashinfer-python"),
        "baseline_qsa_sha256": hashlib.sha256(baseline_file.read_bytes()).hexdigest(),
        "gpu": p.name,
        "gpu_uuid": str(p.uuid),
        "sm_count": p.multi_processor_count,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": {
            name: version(name)
            for name in ("apache-tvm-ffi", "nvidia-cutlass-dsl", "cuda-bindings", "cupti-python", "nvidia-cudnn-frontend")
        },
        "protocol": "Complete bitmap/indexed forward, BF16/FP32/LSE; cold L2, CUPTI GPU span, CUDA graph, median of 7 alternating paired samples; reference/input generation/compilation excluded",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, (indexed, lengths, heads, scale) in enumerate(fixtures.BENCHMARK_CASES):
        data = fixtures._inputs(lengths=lengths, heads=heads)
        if indexed:
            indices = fixtures._indices(data)

            def candidate():
                return qsa_indexed_forward(data["q"], data["k"], data["v"], indices, scale=scale)

            def baseline():
                return flashinfer.qsa_indexed_forward(data["q"], data["k"], data["v"], indices, scale=scale, backend="cudnn")
        else:

            def candidate():
                return qsa_forward(**data, scale=scale)

            def baseline():
                return flashinfer.qsa_forward(**data, scale=scale, backend="cudnn")

        expected = naive_qsa(data["q"], data["k"], data["v"], fixtures.allowed(data), scale)
        row = dict(indexed=indexed, lengths=lengths, heads=heads, scale=scale)
        for label, function in (("candidate", candidate), ("baseline", baseline)):
            errors = []
            for observed, target in zip(function(), expected, strict=True):
                torch.testing.assert_close(observed, target, atol=0.02, rtol=0.02)
                assert torch.equal(torch.isneginf(observed), torch.isneginf(target))
                finite = torch.isfinite(target)
                errors.append(
                    float((observed[finite].float() - target[finite]).norm() / target[finite].norm().clamp_min(1e-30))
                )
            row[label + "_relative_l2"] = errors
        samples = {"baseline": [], "candidate": []}
        sides = [("baseline", baseline), ("candidate", candidate)]
        for sample in range(7):
            for label, function in sides if (index + sample) % 2 == 0 else sides[::-1]:
                samples[label].append(measure(function))
        row.update(
            samples_us=samples,
            baseline_us=statistics.median(samples["baseline"]),
            candidate_us=statistics.median(samples["candidate"]),
        )
        row["speedup"] = row["baseline_us"] / row["candidate_us"]
        report["cases"].append(row)
        report["geomean_speedup"] = statistics.geometric_mean(case["speedup"] for case in report["cases"])
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
