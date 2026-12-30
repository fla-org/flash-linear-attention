# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""Validate CUDA source integrity, retry binding, and the explicit forward runner."""

import hashlib
import json
import math

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
from fla.ops.gated_delta_rule.backends.qla_cuda import _runtime, gdn_cp, run
from fla.utils import device, get_device_capability


def assert_relative_l2(expected, actual):
    error = (actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-30)
    assert torch.isfinite(actual).all() and error.item() <= 0.005


def test_qla_cuda_assets():
    manifest = json.loads((_runtime.ROOT / "manifest.json").read_text())
    assert manifest["complete"] and manifest["arch"] == "sm_103a"
    assert len(manifest["bindings"]) == 123
    for record in manifest["bindings"].values():
        for key in ("cuda", "shim"):
            assert hashlib.sha256((_runtime.ROOT / record[key]).read_bytes()).hexdigest() == record[key + "_sha256"]


def test_qla_cuda_retry(monkeypatch):
    selected = []

    def module(record):
        selected.append(record["kernel_name"])
        if len(selected) == 2:
            raise RuntimeError("transient load failure")
        return record["kernel_name"]

    monkeypatch.setattr(_runtime, "Module", module)
    gdn_cp.modules.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="transient load failure"):
            gdn_cp.modules(2, 8, 8, 1)
        result = gdn_cp.modules(2, 8, 8, 1)
        assert result == ("kernel_cp_state", "kernel_cp_comb", "kernel_cp_out")
        assert selected == ["kernel_cp_state", "kernel_cp_comb", *result]
    finally:
        gdn_cp.modules.cache_clear()


def check_forward(name, decay=None):
    pytest.importorskip("tvm_ffi")
    torch.manual_seed(42)
    config = json.loads((_runtime.ROOT / "workloads.json").read_text())
    w = next(w for w in config["workloads"] if w["name"] == name)
    t, hq, hv = (w[key] for key in ("T", "Hq", "Hv"))
    q, k = [F.normalize(torch.randn(1, t, hq, 128, device=device), dim=-1).bfloat16() for _ in range(2)]
    v = torch.randn(1, t, hv, 128, device=device, dtype=torch.bfloat16)
    g = F.logsigmoid(torch.randn(1, t, hv, device=device)) / 16
    mask = torch.zeros(hv, dtype=torch.bool, device=device)
    mask[: math.ceil(0.75 * hv)] = True
    mask = mask[torch.randperm(hv, device=device)]
    g[:, :, ~mask] = 0
    if decay is not None:
        g.fill_(decay)
    beta = torch.randn(1, t, hv, device=device).sigmoid()
    initial_state = torch.randn(len(w["lengths"]), hv, 128, 128, device=device)
    cu_seqlens = torch.tensor(w["cu"], dtype=torch.int32, device=device)
    actual = run(q, k, v, g, beta, 128**-0.5, initial_state, cu_seqlens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(q, k, v, g, beta, 128**-0.5, initial_state, cu_seqlens)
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
    assert_relative_l2(expected[0], actual[0].float())
    assert_relative_l2(expected[1], actual[1])


@pytest.mark.skipif(
    device != "cuda" or get_device_capability() != (10, 3),
    reason="requires NVIDIA SM103",
)
@pytest.mark.parametrize(
    "name",
    [
        "m00_s04",
        "m00_s00",
        "m02_s10",
        "m03_s03",
        "m04_s05",
        "m05_s15",
        "m06_s06",
        "m07_s09",
        "m08_s12",
        "m08_s18",
    ],
)
@torch.inference_mode()
def test_qla_cuda_forward(name):
    check_forward(name)


@pytest.mark.skipif(device != "cuda" or get_device_capability() != (10, 3), reason="requires NVIDIA SM103")
@pytest.mark.parametrize("name", ["m00_s04", "m00_s00"])
@torch.inference_mode()
def test_qla_cuda_strong_decay(name):
    check_forward(name, decay=-1.0)


def contract_inputs(t=2048, hq=2, hv=8, offsets=(0, 2048)):
    return {
        "q": torch.empty(1, t, hq, 128, dtype=torch.bfloat16),
        "k": torch.empty(1, t, hq, 128, dtype=torch.bfloat16),
        "v": torch.empty(1, t, hv, 128, dtype=torch.bfloat16),
        "g": torch.empty(1, t, hv),
        "beta": torch.empty(1, t, hv),
        "scale": 128**-0.5,
        "initial_state": torch.empty(len(offsets) - 1, hv, 128, 128),
        "cu_seqlens": torch.tensor(offsets, dtype=torch.int32),
    }


def check_input_contract(field, value, error):
    data = contract_inputs()
    if value == "grad":
        data[field].requires_grad_()
    elif value == "noncontiguous":
        data[field] = torch.empty(1, 2048, 2, 256, dtype=data[field].dtype)[..., ::2]
    elif value == "misaligned":
        data[field] = torch.empty(data[field].numel() + 1)[1:].view_as(data[field])
    elif value == "meta":
        data[field] = data[field].to("meta")
    elif isinstance(value, tuple):
        data[field] = torch.empty(value, dtype=data[field].dtype)
    elif isinstance(value, list):
        data[field] = torch.tensor(value, dtype=torch.int32)
    elif isinstance(value, torch.dtype):
        data[field] = data[field].to(value)
    else:
        data[field] = value
    with pytest.raises((ValueError, RuntimeError), match=error):
        run(**data)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("q", (2, 2048, 2, 128), "batch size one"),
        ("k", (2, 2048, 2, 128), "batch size one"),
        ("v", (2, 2048, 8, 128), "batch size one"),
        ("q", (2048, 2, 128), "batch size one"),
        ("k", (2048, 2, 128), "batch size one"),
        ("v", (2048, 8, 128), "batch size one"),
        ("initial_state", (0, 8, 128, 128), "initial_state"),
    ],
)
def test_qla_cuda_ranks(field, value, error):
    check_input_contract(field, value, error)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("q", "grad", "inference-only"),
        ("k", "grad", "inference-only"),
        ("v", "grad", "inference-only"),
        ("g", "grad", "inference-only"),
        ("beta", "grad", "inference-only"),
        ("initial_state", "grad", "inference-only"),
    ],
)
def test_qla_cuda_gradients(field, value, error):
    check_input_contract(field, value, error)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("q", (1, 2049, 2, 128), "not exported"),
        ("q", (1, 2048, 0, 128), "not exported"),
        ("q", (1, 2048, 2, 64), "Q/K/V shapes"),
        ("k", (1, 2047, 2, 128), "Q/K/V shapes"),
        ("v", (1, 2047, 8, 128), "Q/K/V shapes"),
        ("g", (1, 2047, 8), "g and beta"),
        ("beta", (1, 2048, 7), "g and beta"),
        ("initial_state", (1, 8, 64, 128), "initial_state"),
    ],
)
def test_qla_cuda_shapes(field, value, error):
    check_input_contract(field, value, error)


@pytest.mark.parametrize(
    "field,value,error", [("initial_state", None, "requires tensor inputs"), ("cu_seqlens", None, "requires tensor inputs")]
)
def test_qla_cuda_required_inputs(field, value, error):
    check_input_contract(field, value, error)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("q", torch.float32, "BF16"),
        ("k", torch.float16, "BF16"),
        ("v", torch.float16, "BF16"),
        ("g", torch.float16, "g and beta"),
        ("beta", torch.bfloat16, "g and beta"),
        ("initial_state", torch.bfloat16, "initial_state"),
    ],
)
def test_qla_cuda_dtypes(field, value, error):
    check_input_contract(field, value, error)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("cu_seqlens", torch.int64, "int32 packed partition"),
        ("cu_seqlens", [0], "nonempty int32 packed partition"),
        ("cu_seqlens", (1, 2), "int32 packed partition"),
        ("cu_seqlens", [-1, 2048], "Packed offsets"),
        ("cu_seqlens", [1, 2048], "Packed offsets"),
        ("cu_seqlens", [0, 2049], "Packed offsets"),
        ("cu_seqlens", [2048, 0], "Packed offsets"),
        ("cu_seqlens", [0, 0], "Packed offsets"),
    ],
)
def test_qla_cuda_offsets(field, value, error):
    check_input_contract(field, value, error)


@pytest.mark.parametrize(
    "field,value,error",
    [("k", "noncontiguous", "contiguous"), ("g", "misaligned", "16-byte aligned"), ("g", "meta", "same device")],
)
def test_qla_cuda_layout(field, value, error):
    check_input_contract(field, value, error)


@pytest.mark.parametrize("field,value,error", [("scale", float("nan"), "finite number")])
def test_qla_cuda_scale(field, value, error):
    check_input_contract(field, value, error)


def test_qla_cuda_grad_disabled(monkeypatch):
    from fla.ops.gated_delta_rule.backends.qla_cuda import kernel

    data = contract_inputs()
    data["q"].requires_grad_()
    monkeypatch.setattr(kernel, "check_device", lambda _: None)
    monkeypatch.setattr(kernel, "dispatch", lambda *args: "forward")
    with torch.no_grad():
        assert run(**data) == "forward"


@pytest.mark.parametrize(
    "name,expected,options",
    [
        ("m00_s00", "chunked_cp", {"jmax": 14, "overlap": 1}),
        ("m00_s01", "chunked_cp", {"jmax": 12, "overlap": 0}),
        ("m01_s15", "chunked_cp", {"jmax": 8, "overlap": 2}),
        ("m05_s15", "chunked_plain", {}),
        ("m08_s18", "chunked", {}),
    ],
)
def test_qla_cuda_routes(monkeypatch, name, expected, options):
    from fla.ops.gated_delta_rule.backends.qla_cuda import kernel

    config = json.loads((_runtime.ROOT / "workloads.json").read_text())
    w = next(w for w in config["workloads"] if w["name"] == name)
    monkeypatch.setattr(kernel, "check_device", lambda _: None)
    monkeypatch.setattr(kernel, "sm_count", lambda _: 148)
    for route in ("chunked", "chunked_plain", "chunked_cp"):
        monkeypatch.setattr(kernel, route, lambda *args, selected=route, **kwargs: (selected, kwargs))
    assert run(**contract_inputs(w["T"], w["Hq"], w["Hv"], w["cu"])) == (
        expected,
        options,
    )


def test_qla_cuda_exported_contract():
    from fla.ops.gated_delta_rule.backends.qla_cuda import kernel

    config = json.loads((_runtime.ROOT / "workloads.json").read_text())
    expected = {(w["T"], w["Hq"], w["Hv"], tuple(w["cu"])) for w in config["workloads"]}
    actual = {
        (t, hq, hv, offsets)
        for (t, _n), partitions in kernel.EXPORTED_OFFSETS.items()
        for offsets in partitions
        for hq, hv in kernel.EXPORTED_HEADS
    }
    assert actual == expected and len(actual) == 171
