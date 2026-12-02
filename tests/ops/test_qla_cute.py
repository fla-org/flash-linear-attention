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
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
from fla.utils import assert_close, device, get_device_capability

pytest.importorskip("cutlass")
pytest.importorskip("cuda.bindings")
run = pytest.importorskip("fla.ops.gated_delta_rule.backends.qla_cute").run


WORKLOADS = Path(__file__).resolve().parents[2] / "benchmarks/ops/qla_cute_workloads.json"
pytestmark = pytest.mark.skipif(device != "cuda" or get_device_capability() != (10, 3), reason="requires NVIDIA SM103")


@pytest.mark.parametrize(
    "name,has_initial_state,packed",
    [
        (name, True, True)
        for name in [
            "m00_s04",
            "m00_s00",
            "m00_s03",
            "m02_s10",
            "m03_s03",
            "m04_s05",
            "m05_s15",
            "m06_s06",
            "m07_s09",
            "m08_s12",
        ]
    ]
    + [(name, False, False) for name in ["m00_s04", "m00_s03"]]
    + [
        (name, has_initial_state, True)
        for name in ["empty_mma_first", "empty_mma_last", "empty_tc"]
        for has_initial_state in [False, True]
    ],
)
@torch.inference_mode()
def test_qla_cute_forward(name, has_initial_state, packed):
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
    q, k = [F.normalize(torch.randn(1, t, hq, 128, device=device), dim=-1).bfloat16() for _ in range(2)]
    v = torch.randn(1, t, hv, 128, device=device, dtype=torch.bfloat16)
    g = F.logsigmoid(torch.randn(1, t, hv, device=device)) / 16
    mask = torch.zeros(hv, dtype=torch.bool, device=device)
    mask[: math.ceil(0.75 * hv)] = True
    mask = mask[torch.randperm(hv, device=device)]
    g[:, :, ~mask] = 0
    beta = torch.randn(1, t, hv, device=device).sigmoid()
    initial_state = torch.randn(len(w["lengths"]), hv, 128, 128, device=device) if has_initial_state else None
    cu_seqlens = torch.tensor(w["cu"], dtype=torch.int32, device=device) if packed else None
    actual = run(q, k, v, g, beta, 128**-0.5, initial_state, cu_seqlens)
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


@pytest.mark.parametrize("field", ["q", "g", "beta", "initial_state", "cu_seqlens"])
@pytest.mark.parametrize("invalid", ["dtype", "stride", "alignment"])
def test_qla_cute_input_validation(field, invalid):
    q = F.normalize(torch.randn(1, 32, 2, 128, device=device), dim=-1).bfloat16()
    data = dict(
        q=q,
        k=q.clone(),
        v=q.clone(),
        g=torch.zeros(1, 32, 2, device=device),
        beta=torch.ones(1, 32, 2, device=device),
        initial_state=torch.zeros(1, 2, 128, 128, device=device),
        cu_seqlens=torch.tensor([0, 32], dtype=torch.int32, device=device),
    )
    original = data[field]
    if invalid == "dtype":
        data[field] = original.to(torch.int64 if field == "cu_seqlens" else torch.float16)
    else:
        storage = torch.empty(original.numel() * 2 + 1, dtype=original.dtype, device=device)
        data[field] = (
            storage[1: original.numel() + 1].view_as(original)
            if invalid == "alignment"
            else storage[: original.numel() * 2: 2].view_as(original)
        )
    with pytest.raises((TypeError, ValueError)):
        run(**data, scale=128**-0.5)


def test_qla_cute_device_validation(monkeypatch):
    from types import SimpleNamespace

    q = torch.zeros(1, 32, 2, 128, dtype=torch.bfloat16, device=device)
    gate = torch.zeros(1, 32, 2, device=device)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(major=9, minor=0, multi_processor_count=132)
    )
    with pytest.raises(ValueError, match="B300"):
        run(q, q, q, gate, gate, 128**-0.5)
