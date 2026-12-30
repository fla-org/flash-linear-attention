# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""Compare the explicit FLA CUDA runner with the verified FLA FlashQLA backend."""

import argparse
import gc
import hashlib
import json
import math
import os
import queue
import statistics
import subprocess
import sys
import traceback
from importlib.metadata import version
from pathlib import Path

import qla_cuda_timing as timing
import torch
import torch.nn.functional as F
from torch import multiprocessing

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "fla/ops/gated_delta_rule/backends/qla_cuda"
WORKLOADS = PACKAGE / "workloads.json"


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def errors(actual, expected):
    result = []
    for name, observed, reference in zip(("output", "final_state"), actual, expected, strict=True):
        assert observed.shape == reference.shape
        assert torch.isfinite(observed).all() and torch.isfinite(reference).all(), name
        ratio = ((observed.double() - reference.double()).norm() / reference.double().norm().clamp_min(1e-30)).item()
        result.append({"tensor": name, "relative_l2": ratio})
    return result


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
    cu = torch.tensor(workload["cu"], dtype=torch.int32, device="cuda")
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "scale": 128**-0.5,
        "initial_state": h0,
        "cu_seqlens": cu,
    }


@torch.inference_mode()
def baseline_worker(link, reports, options):
    try:
        sys.path[:0] = [str(options.baseline_deps), str(options.flashqla)]
        import flash_qla

        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.ops.gated_delta_rule.backends.flash_qla import FlashQLABackend

        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=options.flashqla, text=True).strip()
        assert actual == options.flashqla_ref
        assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=options.flashqla, text=True).strip()
        count = 0
        implementation = FlashQLABackend.chunk_gated_delta_rule

        def tracked(self, *args, **kwargs):
            nonlocal count
            count += 1
            return implementation(self, *args, **kwargs)

        FlashQLABackend.chunk_gated_delta_rule = tracked
        reports.put(
            {
                "phase": "baseline_ready",
                "gpu": torch.cuda.get_device_name(),
                "tilelang": version("tilelang"),
                "tvm_ffi": version("apache-tvm-ffi"),
                "flashqla": flash_qla.__version__,
            }
        )
        for index, workload in enumerate(json.loads(WORKLOADS.read_text())["workloads"]):
            data = inputs(workload, 42 + index)

            def forward(data=data):
                before = count
                result = chunk_gated_delta_rule(**data, output_final_state=True)
                assert count == before + 1, "FLA did not dispatch FlashQLABackend"
                return result

            expected = forward()
            torch.cuda.synchronize()
            link.send(
                {
                    "index": index,
                    "workload": workload,
                    "inputs": data,
                    "baseline_outputs": expected,
                }
            )
            row = link.recv()
            if row["status"] == "passed":
                samples = {"baseline": [], "candidate": []}
                order_log = []
                for sample in range(7):
                    order = ["baseline", "candidate"] if (index + sample) % 2 == 0 else ["candidate", "baseline"]
                    order_log.append(order)
                    for label in order:
                        if label == "baseline":
                            value = timing.do_bench(forward, warmup=5, rep=1) * 1000
                        else:
                            link.send("measure")
                            value = link.recv()
                        samples[label].append(value)
                for label, values in samples.items():
                    row[label + "_samples_us"] = values
                    row[label + "_us"] = statistics.median(values)
                row.update(
                    measurement_order=order_log,
                    baseline_adapter_verified=True,
                    speedup=row["baseline_us"] / row["candidate_us"],
                )
            link.send("release")
            assert link.recv() == "released"
            reports.put(row)
            del data, expected, forward
            gc.collect()
            torch.cuda.empty_cache()
        link.send(None)
        assert link.recv() == "done"
        reports.put({"phase": "baseline_done"})
    except Exception:
        reports.put(
            {
                "phase": "error",
                "worker": "baseline",
                "traceback": traceback.format_exc(),
            }
        )
        raise
    finally:
        link.close()


@torch.inference_mode()
def candidate_worker(link, reports):
    try:
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        from fla.ops.gated_delta_rule.backends.qla_cuda import run

        reports.put(
            {
                "phase": "candidate_ready",
                "gpu": torch.cuda.get_device_name(),
                "tvm_ffi": version("apache-tvm-ffi"),
            }
        )
        while True:
            packet = link.recv()
            if packet is None:
                link.send("done")
                break
            data = packet["inputs"]
            row = {
                "workload": packet["workload"],
                "layout": "single_sequence" if len(packet["workload"]["lengths"]) == 1 else "packed",
            }

            def forward(data=data):
                return run(**data)

            try:
                reference = fused_recurrent_gated_delta_rule(
                    **dict(
                        data,
                        q=data["q"].float(),
                        k=data["k"].float(),
                        v=data["v"].float(),
                    ),
                    output_final_state=True,
                )
                row["baseline_errors"] = errors(packet["baseline_outputs"], reference)
                row["candidate_errors"] = errors(forward(), reference)
                assert all(item["relative_l2"] <= 0.005 for item in row["candidate_errors"])
                row["status"] = "passed"
                del reference
            except (AssertionError, RuntimeError, ValueError, TypeError):
                row.update(status="failed", error=traceback.format_exc())
            torch.cuda.synchronize()
            link.send(row)
            while True:
                command = link.recv()
                if command == "release":
                    break
                assert command == "measure"
                link.send(timing.do_bench(forward, warmup=5, rep=1) * 1000)
            del data, packet, forward
            gc.collect()
            torch.cuda.synchronize()
            link.send("released")
        reports.put({"phase": "candidate_done"})
    except Exception:
        reports.put(
            {
                "phase": "error",
                "worker": "candidate",
                "traceback": traceback.format_exc(),
            }
        )
        raise
    finally:
        link.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fla", type=Path, required=True)
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--flashqla-ref", required=True)
    parser.add_argument("--flashqla", type=Path, required=True)
    parser.add_argument("--baseline-deps", type=Path, required=True)
    options = parser.parse_args()
    command = list(sys.orig_argv)
    for flag, label in (
        ("--fla", "<fla-checkout>"),
        ("--flashqla", "<flashqla-checkout>"),
        ("--baseline-deps", "<baseline-dependencies>"),
        ("--output", "results.json"),
    ):
        command[command.index(flag) + 1] = label
    options.fla = options.fla.resolve()
    sys.path.insert(0, str(options.fla))
    options.flashqla = options.flashqla.resolve()
    options.baseline_deps = options.baseline_deps.resolve()
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") == "1" or os.environ.get("FLA_FLASH_QLA") != "1":
        raise RuntimeError("Enable FLA dispatch and set FLA_FLASH_QLA=1")
    baseline = git(options.fla, "rev-parse", options.baseline_ref)
    assert not git(
        options.fla,
        "diff",
        baseline,
        "--",
        "fla",
        ":(exclude)fla/ops/gated_delta_rule/backends/qla_cuda",
    )
    package = PACKAGE
    sources = [path for path in package.rglob("*") if path.is_file() and path.suffix in (".py", ".cpp", ".cu", ".json")]
    sources += [Path(__file__).resolve(), Path(timing.__file__).resolve(), WORKLOADS]
    sources = sorted(set(sources))
    report = {
        "candidate_commit": git(ROOT, "rev-parse", "HEAD"),
        "baseline": "FLA chunk_gated_delta_rule -> verified FlashQLABackend, auto_cp=True",
        "baseline_commit": baseline,
        "flashqla_commit": options.flashqla_ref,
        "candidate_source_sha256": hashlib.sha256(b"".join(path.read_bytes() for path in sorted(sources))).hexdigest(),
        "command_paths_normalized": True,
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "command": command,
        "torch": torch.__version__,
        "protocol": "Exact CUDA IPC input storage; isolated public TVM FFI runtimes. Cold L2 (512 MiB flush outside measured span), CUPTI full GPU activity span, one call per graph, five eager warmups and three dry-run graph replays per sample; median of seven paired rounds with alternating order. Compilation, inputs, reference and CPU dispatch excluded.",
        "workloads": "171 checked-in configurations, seed=42+case index; normalized BF16 Q/K, normal V and initial state, logsigmoid gates divided by 16 with 25% zero-decay heads, activated beta. All calls use packed int32 offsets, including 45 single-sequence cases.",
        "rows": [],
        "runtimes": {},
    }
    context = multiprocessing.get_context("spawn")
    producer, consumer = context.Pipe()
    reports = context.Queue()
    workers = [
        context.Process(target=baseline_worker, args=(producer, reports, options)),
        context.Process(target=candidate_worker, args=(consumer, reports)),
    ]
    options.output.parent.mkdir(parents=True, exist_ok=True)
    for worker in workers:
        worker.start()
    finished = 0
    try:
        while finished < 2:
            try:
                item = reports.get(timeout=30)
            except queue.Empty:
                if any(worker.exitcode not in (None, 0) for worker in workers):
                    raise RuntimeError("A comparison worker exited unexpectedly")
                continue
            if item.get("phase") == "error":
                raise RuntimeError(item["traceback"])
            if item.get("phase", "").endswith("_done"):
                finished += 1
            elif item.get("phase", "").endswith("_ready"):
                report["runtimes"][item["phase"].removesuffix("_ready")] = item
                report["gpu"] = item["gpu"]
            else:
                report["rows"].append(item)
                ratios = [row["speedup"] for row in report["rows"] if row["status"] == "passed"]
                report.update(
                    passed=len(ratios),
                    failed=len(report["rows"]) - len(ratios),
                    geomean_speedup=statistics.geometric_mean(ratios) if ratios else None,
                )
                options.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(item), flush=True)
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0
        assert len(report["rows"]) == 171
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=10)
    return int(report["failed"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
