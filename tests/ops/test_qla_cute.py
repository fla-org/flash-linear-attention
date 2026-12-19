# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""Reference coverage of the explicit CuTe DSL forward runner."""

import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.backends.qla_cute import kernel, run
from fla.utils import assert_close, device, get_device_capability

WORKLOADS = Path(__file__).resolve().parents[2] / "benchmarks/ops/qla_cute_workloads.json"


@pytest.fixture
def gpu():
    if device != "cuda" or get_device_capability() != (10, 3):
        pytest.skip("requires NVIDIA SM103")
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings")


@torch.inference_mode()
def check_forward(name, has_initial_state, packed, target_device=device):
    torch.manual_seed(42)
    config = json.loads(WORKLOADS.read_text())
    source = "m00_s00" if name == "empty_tc" else "m00_s03" if name.startswith("empty_") else name
    w = next(w for w in config["workloads"] if w["name"] == source).copy()
    if name.startswith("empty_"):
        w["cu"] = (
            [0, 0, 32768, 32768, 65536, 65536]
            if name == "empty_tc"
            else [0, 0, 4096]
            if name == "empty_mma_first"
            else [0, 4096, 4096]
        )
        w["T"] = w["cu"][-1]
        w["lengths"] = [b - a for a, b in zip(w["cu"], w["cu"][1:])]
    t, hq, hv = (w[key] for key in ("T", "Hq", "Hv"))
    q, k = [F.normalize(torch.randn(1, t, hq, 128, device=target_device), dim=-1).bfloat16() for _ in range(2)]
    v = torch.randn(1, t, hv, 128, device=target_device, dtype=torch.bfloat16)
    g = F.logsigmoid(torch.randn(1, t, hv, device=target_device)) / 16
    mask = torch.zeros(hv, dtype=torch.bool, device=target_device)
    mask[: math.ceil(0.75 * hv)] = True
    mask = mask[torch.randperm(hv, device=target_device)]
    g[:, :, ~mask] = 0
    beta = torch.randn(1, t, hv, device=target_device).sigmoid()
    initial_state = torch.randn(len(w["lengths"]), hv, 128, 128, device=target_device) if has_initial_state else None
    cu_seqlens = torch.tensor(w["cu"], dtype=torch.int32, device=target_device) if packed else None
    actual = run(q, k, v, g, beta, 128**-0.5, initial_state, cu_seqlens)
    with torch.cuda.device(q.device):
        capture_stream = torch.cuda.Stream(device=q.device)
        capture_stream.wait_stream(torch.cuda.current_stream(q.device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            actual = run(q, k, v, g, beta, 128**-0.5, initial_state, cu_seqlens)
        actual[0].fill_(float("nan"))
        actual[1].fill_(float("nan"))
        graph.replay()
    expected = fused_recurrent_gated_delta_rule(
        q=q.float(),
        k=k.float(),
        v=v.float(),
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    assert actual[0].dtype == torch.bfloat16 and actual[1].dtype == torch.float32
    assert torch.isfinite(actual[0]).all() and torch.isfinite(actual[1]).all()
    assert_close("output", expected[0], actual[0].float(), 0.005)
    assert_close("final_state", expected[1], actual[1], 0.005)

    if name.startswith("empty_"):
        empty = cu_seqlens[1:] == cu_seqlens[:-1]
        target = initial_state[empty] if has_initial_state else torch.zeros_like(actual[1][empty])
        torch.testing.assert_close(actual[1][empty], target, atol=0, rtol=0)


@pytest.mark.parametrize(
    "name", ["m00_s04", "m00_s00", "m00_s03", "m02_s10", "m03_s03", "m04_s05", "m05_s15", "m06_s06", "m07_s09", "m08_s12"]
)
def test_qla_cute_forward(gpu, name):
    check_forward(name, True, True)


@pytest.mark.parametrize("name", ["m00_s04", "m00_s03"])
def test_dense_without_initial_state(gpu, name):
    check_forward(name, False, False)


@pytest.mark.parametrize("name", ["empty_mma_first", "empty_mma_last", "empty_tc"])
def test_empty_with_initial_state(gpu, name):
    check_forward(name, True, True)


@pytest.mark.parametrize("name", ["empty_mma_first", "empty_mma_last", "empty_tc"])
def test_empty_without_initial_state(gpu, name):
    check_forward(name, False, True)


def check_input_validation(field, invalid):
    q = F.normalize(torch.randn(1, 32, 2, 128, device="cpu"), dim=-1).bfloat16()
    data = dict(
        q=q,
        k=q.clone(),
        v=q.clone(),
        g=torch.zeros(1, 32, 2, device="cpu"),
        beta=torch.ones(1, 32, 2, device="cpu"),
        initial_state=torch.zeros(1, 2, 128, 128, device="cpu"),
        cu_seqlens=torch.tensor([0, 32], dtype=torch.int32, device="cpu"),
    )
    original = data[field]
    if invalid == "dtype":
        data[field] = original.to(torch.int64 if field == "cu_seqlens" else torch.float16)
    else:
        storage = torch.empty(original.numel() * 2 + 1, dtype=original.dtype, device="cpu")
        data[field] = (
            storage[1: original.numel() + 1].view_as(original)
            if invalid == "alignment"
            else storage[: original.numel() * 2: 2].view_as(original)
        )
    error = "Expected" if invalid == "dtype" else "contiguous" if invalid == "stride" else "aligned"
    with pytest.raises((TypeError, ValueError), match=error):
        run(**data, scale=128**-0.5)


@pytest.mark.parametrize("field", ["q", "g", "beta", "initial_state", "cu_seqlens"])
def test_qla_cute_dtype(field):
    check_input_validation(field, "dtype")


@pytest.mark.parametrize("field", ["q", "g", "beta", "initial_state", "cu_seqlens"])
def test_qla_cute_stride(field):
    check_input_validation(field, "stride")


@pytest.mark.parametrize("field", ["q", "g", "beta", "initial_state", "cu_seqlens"])
def test_qla_cute_alignment(field):
    check_input_validation(field, "alignment")


def test_qla_cute_device_validation(monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(major=9, minor=0, multi_processor_count=132)
    )
    with pytest.raises(ValueError, match="B300"):
        kernel._check_device(torch.device("cuda", 0))


def host_inputs():
    q = torch.zeros(1, 32, 2, 128, dtype=torch.bfloat16)
    return dict(
        q=q,
        k=q.clone(),
        v=q.clone(),
        g=torch.zeros(1, 32, 2),
        beta=torch.ones(1, 32, 2),
        initial_state=torch.zeros(1, 2, 128, 128),
        cu_seqlens=None,
        scale=128**-0.5,
    )


@pytest.mark.parametrize("field", ["q", "k", "v", "g", "beta", "initial_state"])
def test_grad_enabled_rejected(field):
    data = host_inputs()
    data[field].requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        run(**data)


def test_cpu_inputs_rejected():
    with pytest.raises(ValueError, match="CUDA"):
        run(**host_inputs())


def test_input_device_context_and_no_grad(monkeypatch):
    active, calls = [0], []

    @contextmanager
    def context(device):
        old = active[0]
        active[0] = device.index
        calls.append(device)
        try:
            yield
        finally:
            active[0] = old

    def execute(*args, **kwargs):
        assert active[0] == 1
        return "forward"

    monkeypatch.setattr(kernel, "_validate", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "device", context)
    monkeypatch.setitem(sys.modules, "fla.ops.gated_delta_rule.backends.qla_cute.gdn", SimpleNamespace(run=execute))
    q = SimpleNamespace(shape=(1, 4096, 2, 128), device=torch.device("cuda", 1))
    v = SimpleNamespace(shape=(1, 4096, 8, 128))
    initial = torch.zeros(1, 8, 128, 128, requires_grad=True)
    with torch.no_grad():
        assert run(q, q, v, None, None, 1.0, initial) == "forward"
    assert active[0] == 0 and calls == [q.device]


def test_compilation_cache_is_per_device(monkeypatch):
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings")
    from fla.ops.gated_delta_rule.backends.qla_cute import gdn

    compiled, launches = [], []
    device = [0]

    def compile_kernel(*args):
        compiled.append(device[0])
        return lambda *args: launches.append(device[0])

    monkeypatch.setattr(gdn, "_COMPILED", {})
    monkeypatch.setattr(gdn.cute, "compile", compile_kernel)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device[0])
    for ordinal in (0, 1, 0):
        device[0] = ordinal
        gdn._call(("prep",), None, (), (), None)
    assert compiled == [0, 1] and launches == [0, 1, 0]


@torch.inference_mode()
def test_noncurrent_cuda_device(gpu):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    with torch.cuda.device(0):
        check_forward("m00_s04", True, True, target_device="cuda:1")
        assert torch.cuda.current_device() == 0
