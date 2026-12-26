# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""Compare the CuTe runner with FLA's FlashQLA backend on identical dense/packed inputs."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.ops import qla_cute_timing
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.backends.flash_qla import FlashQLABackend
from fla.ops.gated_delta_rule.backends.qla_cute import run

ROOT = Path(__file__).resolve().parents[2]
WORKLOADS = Path(__file__).with_name("qla_cute_workloads.json")


def errors(actual, expected):
    result = []
    for name, observed, reference in zip(("output", "final_state"), actual, expected, strict=True):
        assert observed.shape == reference.shape
        assert torch.isfinite(observed).all() and torch.isfinite(reference).all(), name
        ratio = ((observed.double() - reference.double()).norm() / reference.double().norm().clamp_min(1e-30)).item()
        result.append({"tensor": name, "relative_l2": ratio})
    return result


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def inputs(workload, seed):
    torch.manual_seed(seed)
    t, hq, hv = (workload[key] for key in ("T", "Hq", "Hv"))
    q, k = [F.normalize(torch.randn(1, t, hq, 128, device="cuda"), dim=-1).bfloat16() for _ in range(2)]
    v = torch.randn(1, t, hv, 128, device="cuda", dtype=torch.bfloat16)
    g = F.logsigmoid(torch.randn(1, t, hv, device="cuda")) / 16
    mask = torch.zeros(hv, dtype=torch.bool, device="cuda")
    mask[: math.ceil(0.75 * hv)] = True
    mask = mask[torch.randperm(hv, device="cuda")]
    g[:, :, ~mask] = 0
    beta = torch.randn(1, t, hv, device="cuda").sigmoid()
    h0 = torch.randn(len(workload["lengths"]), hv, 128, 128, device="cuda")
    cu = torch.tensor(workload["cu"], dtype=torch.int32, device="cuda") if len(workload["lengths"]) > 1 else None
    return dict(q=q, k=k, v=v, g=g, beta=beta, scale=128**-0.5, initial_state=h0, cu_seqlens=cu)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flashqla-ref", required=True, help="Pinned public FlashQLA source commit")
    parser.add_argument("--baseline-ref", required=True, help="Unmodified FLA commit for the FlashQLA adapter")
    options = parser.parse_args()
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") == "1" or os.environ.get("FLA_FLASH_QLA") != "1":
        raise RuntimeError("Enable FLA dispatch and set FLA_FLASH_QLA=1 to measure the FlashQLA backend")
    import flash_qla

    flashqla_root = Path(flash_qla.__file__).resolve().parents[1]
    flashqla_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=flashqla_root, text=True).strip()
    if (
        flashqla_commit != options.flashqla_ref
        or subprocess.check_output(["git", "status", "--porcelain"], cwd=flashqla_root, text=True).strip()
    ):
        raise RuntimeError("FlashQLA must match the clean pinned source commit")
    adapter_calls = 0
    implementation = FlashQLABackend.chunk_gated_delta_rule

    def tracked(self, *args, **kwargs):
        nonlocal adapter_calls
        adapter_calls += 1
        return implementation(self, *args, **kwargs)

    FlashQLABackend.chunk_gated_delta_rule = tracked
    baseline = git("rev-parse", options.baseline_ref)
    baseline_files = ["fla/ops/gated_delta_rule/chunk.py", "fla/ops/gated_delta_rule/backends/flash_qla.py"]
    if git("diff", baseline, "--", "fla", ":(exclude)fla/ops/gated_delta_rule/backends/qla_cute"):
        raise RuntimeError("FLA code must match the pinned baseline")
    config = json.loads(WORKLOADS.read_text())
    package = ROOT / "fla/ops/gated_delta_rule/backends/qla_cute"
    sources = list(package.glob("*.py")) + [Path(__file__).resolve(), Path(qla_cute_timing.__file__).resolve(), WORKLOADS]
    props = torch.cuda.get_device_properties(0)
    report = {
        "baseline": "FLA chunk_gated_delta_rule -> FlashQLABackend -> flash_qla.chunk_gated_delta_rule(auto_cp=True)",
        "flashqla_commit": flashqla_commit,
        "flashqla_version": flash_qla.__version__,
        "tilelang": version("tilelang"),
        "tvm_ffi": version("apache-tvm-ffi"),
        "baseline_commit": baseline,
        "baseline_files_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in baseline_files},
        "candidate_commit": git("rev-parse", "HEAD"),
        "candidate_dirty": bool(git("status", "--porcelain", "--untracked-files=all")),
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "command": list(sys.orig_argv),
        "gpu": props.name,
        "compute_capability": [props.major, props.minor],
        "sm_count": props.multi_processor_count,
        "torch": torch.__version__,
        "triton": version("triton"),
        "cutlass_dsl": version("nvidia-cutlass-dsl"),
        "cuda_bindings": version("cuda-bindings"),
        "protocol": "Cold L2 (512 MiB flush outside measured span), CUPTI full GPU activity span, one complete call per CUDA graph, five eager warmups and three dry-run graph replays per sample; median of seven paired rounds, alternating baseline/candidate order. Compilation, inputs, reference and CPU dispatch excluded.",
        "workloads": "171 checked-in configurations; seed=42+case index; normalized BF16 Q/K, normal V and initial state, FP32 logsigmoid gates divided by 16 with 25% zero-decay heads, sigmoid beta; single-sequence cases use the dense API, others packed int32 offsets.",
        "rows": [],
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    for index, workload in enumerate(config["workloads"]):
        row = {"workload": workload, "layout": "dense" if len(workload["lengths"]) == 1 else "packed"}
        print(json.dumps({"phase": "start", "case": workload["name"]}), flush=True)
        try:
            data = inputs(workload, 42 + index)

            def native(data=data):
                before = adapter_calls
                result = chunk_gated_delta_rule(**data, output_final_state=True)
                assert adapter_calls == before + 1, "FLA did not dispatch the FlashQLA adapter"
                return result

            def candidate(data=data):
                return run(**data)

            reference = fused_recurrent_gated_delta_rule(
                **dict(data, q=data["q"].float(), k=data["k"].float(), v=data["v"].float()), output_final_state=True
            )
            for label, function in (("baseline", native), ("candidate", candidate)):
                row[label + "_errors"] = errors(function(), reference)
            assert all(item["relative_l2"] <= 0.005 for item in row["candidate_errors"]), (
                "Candidate failed relative-L2 qualification"
            )
            del reference
            samples = {"baseline": [], "candidate": []}
            row["measurement_order"] = []
            for sample in range(7):
                sides = [("baseline", native), ("candidate", candidate)]
                if (index + sample) % 2:
                    sides.reverse()
                row["measurement_order"].append([label for label, _ in sides])
                for label, function in sides:
                    samples[label].append(qla_cute_timing.do_bench(function, warmup=5, rep=1) * 1000)
            for label in samples:
                row[label + "_samples_us"] = samples[label]
                row[label + "_us"] = statistics.median(samples[label])
            row.update(status="passed", baseline_adapter_verified=True, speedup=row["baseline_us"] / row["candidate_us"])
            del native, candidate, data
        except (AssertionError, RuntimeError, ValueError, TypeError):
            row.update(status="failed", error=traceback.format_exc())
        report["rows"].append(row)
        ratios = [row["speedup"] for row in report["rows"] if row["status"] == "passed"]
        report.update(
            passed=len(ratios),
            failed=len(report["rows"]) - len(ratios),
            geomean_speedup=statistics.geometric_mean(ratios) if ratios else None,
        )
        options.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    return int(report["failed"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
