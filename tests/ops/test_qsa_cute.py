# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""Qualified QSA forward, validation and graph contracts."""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from fla.ops.qsa import qsa_cute_forward as qsa_forward
from fla.ops.qsa import qsa_cute_indexed_forward as qsa_indexed_forward
from fla.ops.qsa.naive import naive_qsa

spec = importlib.util.spec_from_file_location("qsa_cases", Path(__file__).with_name("qsa_cases.py"))
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    p = torch.cuda.get_device_properties(0)
    if (p.major, p.minor, p.multi_processor_count) != (10, 3, 148):
        pytest.skip("Qualified only on B300 SM103 with 148 SMs")


def call(data, indexed, scale=1 / 16, indices=None):
    if indexed:
        return qsa_indexed_forward(
            data["q"], data["k"], data["v"], fixtures._indices(data) if indices is None else indices, scale=scale
        )
    return qsa_forward(**data, scale=scale)


def assert_outputs(actual, expected):
    for result, target in zip(actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        torch.testing.assert_close(result, target, atol=0.02, rtol=0.02)
        assert torch.equal(torch.isneginf(result), torch.isneginf(target))


@pytest.mark.parametrize(
    "indexed,lengths,heads,scale",
    [
        (False, (3, 5, 9), 12, 1 / 16),
        (False, (3, 5, 9), 24, -0.1),
        (False, (65, 129), 12, 0.0),
        (False, (65, 129), 24, 1 / 16),
        (False, (255, 257), 24, -0.1),
        (False, (255, 258), 12, 1 / 16),
        (True, (3, 5, 9), 12, 1 / 16),
        (True, (65, 129), 12, 1 / 16),
    ],
)
def test_forward(gpu, indexed, lengths, heads, scale):
    data = fixtures._inputs(lengths=lengths, heads=heads)
    expected = naive_qsa(data["q"], data["k"], data["v"], fixtures.allowed(data), scale)
    assert_outputs(call(data, indexed, scale), expected)


@pytest.mark.parametrize(
    "rows,indexed",
    [(17, True), (64, False), (65, False), (256, True), (257, True)],
)
def test_boundaries(gpu, rows, indexed):
    data = fixtures._inputs(lengths=(rows,))
    expected = naive_qsa(data["q"], data["k"], data["v"], fixtures.allowed(data))
    assert_outputs(call(data, indexed), expected)


@pytest.mark.parametrize("rows,indexed", [(17, False), (194, False), (17, True), (194, True)])
def test_changed_selection_graph(gpu, rows, indexed):
    data = fixtures._inputs(lengths=(rows,))
    indices = fixtures._indices(data)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call(data, indexed, indices=indices)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = call(data, indexed, indices=indices)
    graph.replay()
    expected = naive_qsa(data["q"], data["k"], data["v"], fixtures.allowed(data))
    assert_outputs(outputs, expected)
    if indexed:
        indices.fill_(-1)
    else:
        data["sel_blocks"].zero_()
    graph.replay()
    assert torch.count_nonzero(outputs[0]) == 0
    assert torch.count_nonzero(outputs[1]) == 0
    assert torch.isneginf(outputs[2]).all()


@pytest.mark.parametrize("name", ["q", "k", "v"])
def test_forward_only(gpu, name):
    data = fixtures._inputs()
    data[name].requires_grad_(True)
    with pytest.raises(ValueError, match="forward-only"):
        call(data, False)
    with torch.no_grad():
        assert_outputs(call(data, False), naive_qsa(data["q"], data["k"], data["v"], fixtures.allowed(data)))


@pytest.mark.parametrize(
    "mutation,error",
    [
        ("scale", "finite"),
        ("dtype", "BF16"),
        ("block_size", "block_size"),
        ("heads", "geometry"),
        ("metadata", "metadata"),
        ("stride", "contiguous"),
        ("width", "multiple of four"),
        ("rows", "Qualified"),
        ("short", "Qualified"),
    ],
)
def test_validation(gpu, mutation, error):
    data = fixtures._inputs()
    kwargs = {}
    if mutation == "scale":
        kwargs["scale"] = float("nan")
    elif mutation == "dtype":
        data["q"] = data["q"].float()
    elif mutation == "block_size":
        kwargs["block_size"] = 8
    elif mutation == "heads":
        data["q"] = torch.empty((17, 13, 256), dtype=torch.bfloat16, device="cuda")
    elif mutation == "metadata":
        data["lo"] = data["lo"].long()
    elif mutation == "stride":
        data["q"] = data["q"].transpose(0, 1).contiguous().transpose(0, 1)
    elif mutation == "short":
        data = fixtures._inputs(lengths=(16,))
    elif mutation == "rows":
        data = fixtures._inputs(lengths=(514,))
    with pytest.raises((ValueError, NotImplementedError), match=error):
        if mutation == "width":
            qsa_indexed_forward(data["q"], data["k"], data["v"], torch.empty((17, 3), dtype=torch.int32, device="cuda"))
        else:
            qsa_forward(**data, **kwargs)


def test_cpu_rejected():
    with pytest.raises(ValueError, match="CUDA"):
        qsa_forward(**fixtures._inputs(device="cpu"))


def test_naive_empty_rows():
    data = fixtures._inputs(lengths=(1,), device="cpu")
    outputs = naive_qsa(data["q"], data["k"], data["v"], fixtures.allowed(data))
    assert torch.count_nonzero(outputs[0]) == torch.count_nonzero(outputs[1]) == 0
    assert torch.isneginf(outputs[2]).all()


@pytest.mark.parametrize("scale", [1e308, -1e38, math.nextafter(math.log(2), math.inf)])
def test_scale_rejected_before_launch(scale):
    with pytest.raises(ValueError, match="abs\(scale\)"):
        qsa_forward(**fixtures._inputs(device="cpu"), scale=scale)


@pytest.mark.parametrize("scale", [math.log(2), -math.log(2), math.nextafter(math.log(2), 0)])
def test_scale_boundary_passes_scalar_guard(scale):
    with pytest.raises(ValueError, match="CUDA"):
        qsa_forward(**fixtures._inputs(device="cpu"), scale=scale)


@pytest.mark.parametrize("indexed,scale", [(False, math.log(2)), (True, -math.log(2))])
def test_scale_boundary_numerics(gpu, indexed, scale):
    data = fixtures._inputs()
    expected = naive_qsa(data["q"], data["k"], data["v"], fixtures.allowed(data), scale)
    assert_outputs(call(data, indexed, scale), expected)


@pytest.mark.parametrize("indexed,scale", [(False, 1 / 16), (True, 1 / 16), (False, -0.1), (True, -0.1)])
def test_tc_rescale_underflow(gpu, indexed, scale):
    data = fixtures._inputs(lengths=(257,))
    data["q"].zero_()
    data["q"][..., 0] = 1
    data["k"].zero_()
    data["k"][64:128, :, 0] = 2000 if scale > 0 else -2000
    data["v"].zero_()
    data["v"][:64] = 1
    data["v"][64:128] = 2
    data["sel_blocks"].zero_()
    data["sel_blocks"][:, 0] = 1
    data["sel_blocks"][:, 16] = 1
    expected = naive_qsa(data["q"], data["k"], data["v"], fixtures.allowed(data), scale)
    actual = call(data, indexed, scale)
    assert_outputs(actual, expected)
    torch.testing.assert_close(actual[1][-1], torch.full_like(actual[1][-1], 2), atol=0.02, rtol=0.02)
