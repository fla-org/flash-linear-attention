# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import json
import sys

import pytest
import torch

from benchmarks.ops.graph_benchmark import benchmark_case, print_results
from benchmarks.ops.graph_registry import (
    GraphBenchmarkCase,
    _check_gdn_error,
    get_graph_op,
    list_graph_ops,
    make_cu_seqlens,
    normalize_gdn_shape,
    normalize_kda_shape,
)


def test_kda_graph_registration_and_common_shape_defaults():
    assert "chunk_kda" in list_graph_ops()
    config = get_graph_op("chunk_kda")
    assert config.supported_modes == ("fwd", "fwdbwd")
    assert all({"B", "T", "H", "D"} <= shape.keys() for shape in config.default_shapes.values())


def test_normalize_kda_shape_adds_graph_axes_without_changing_common_axes():
    shape = normalize_kda_shape({"B": 1, "T": 128, "H": 2, "D": 64}, default_dtype="bfloat16")
    assert {name: shape[name] for name in ("B", "T", "H", "D")} == {
        "B": 1,
        "T": 128,
        "H": 2,
        "D": 64,
    }
    assert shape["N"] == 1
    assert shape["actual_T"] == 128
    assert shape["HV"] == 2
    assert shape["DV"] == 64
    assert shape["dtype"] == "bfloat16"


def test_normalize_kda_shape_allows_more_sequence_slots_than_tokens():
    shape = normalize_kda_shape({"B": 1, "T": 2, "H": 2, "D": 64, "N": 4})
    assert shape["T"] == 2
    assert shape["N"] == 4


def test_kda_sequence_profiles_are_valid_cumulative_offsets():
    for profile in ("balanced", "ragged", "empty_tail"):
        offsets = make_cu_seqlens(actual_t=17, num_seqs=3, profile=profile)
        assert len(offsets) == 4
        assert offsets[0] == 0
        assert offsets[-1] == 17
        assert offsets == sorted(offsets)


def test_kda_shape_rejects_dense_batch_and_invalid_fused_options():
    with pytest.raises(ValueError, match="B=1"):
        normalize_kda_shape({"B": 2, "T": 128, "H": 2, "D": 64})
    with pytest.raises(ValueError, match="require fused_options"):
        normalize_kda_shape({"B": 1, "T": 128, "H": 2, "D": 64, "safe_gate": True})


def test_gdn_registry_forward_backward():
    config = get_graph_op('chunk_gdn')
    assert config.supported_modes == ('fwd', 'fwdbwd')
    dtypes = set()
    aligned = []
    partial_ragged = False
    for raw in config.default_shapes.values():
        shape = normalize_gdn_shape(raw)
        assert shape['T'] == raw['T']
        assert shape['actual_T'] == raw.get('actual_T', raw['T'])
        assert shape['N'] == raw.get('N', raw['B'])
        assert shape['B'] == 1
        assert shape['H'] == shape['HV']
        assert shape['D'] == shape['DV'] and shape['D'] in (64, 128)
        assert shape['chunk_size'] == 64
        dtypes.add(shape['dtype'])
        offsets = make_cu_seqlens(shape['actual_T'], shape['N'], shape['sequence_profile'])
        lengths = {end - start for start, end in zip(offsets, offsets[1:])}
        if shape['actual_T'] == shape['T'] and shape['sequence_profile'] == 'balanced':
            if len(lengths) == 1 and offsets[1] % shape['chunk_size'] == 0:
                aligned.append(shape)
        elif shape['actual_T'] < shape['T'] and shape['sequence_profile'] == 'ragged' and len(lengths) > 1:
            partial_ragged = True
    assert dtypes == {'float16', 'bfloat16'}
    assert {s['D'] for s in aligned} == {64, 128}
    # The state-backward regression needs multiple full chunks per sequence.
    assert any(s['D'] == 128 and s['T'] > s['N'] * s['chunk_size'] for s in aligned)
    assert partial_ragged


@pytest.mark.parametrize(
    'override',
    [{'B': True}, {'T': '128'}, {'actual_T': 127.5}],
    ids=['bool-batch', 'numeric-string', 'fractional-active-tokens'],
)
def test_gdn_normalization_rejects_noninteger_dimensions(override):
    with pytest.raises(ValueError, match='must be a positive integer'):
        normalize_gdn_shape({'B': 1, 'T': 128, 'H': 2, 'D': 64, **override})


def test_gdn_registry_rejects_unknown_mode_before_loading_runtime():
    with pytest.raises(ValueError, match='Unsupported GDN graph benchmark mode'):
        get_graph_op('chunk_gdn').build_case({'B': 1, 'T': 65, 'H': 1, 'D': 64}, 'bwd', 'npu', 0)


@pytest.mark.parametrize(
    'ref,delta,tolerance,passes',
    [
        (0.01, 1e-4, 0.003, False),
        (1.0, 0.02, 0.015, False),
        (1.0, 0.014, 0.015, True),
        (0.0, 5e-7, 0.003, True),
    ],
    ids=['fp16-rms-underflow', 'above-budget', 'below-budget', 'absolute-shortcut'],
)
def test_gdn_error_budget_is_strict(ref, delta, tolerance, passes):
    reference = torch.full((4096,), ref, dtype=torch.float16)
    actual = reference + delta
    if passes:
        _check_gdn_error('o', reference, actual, tolerance)
    else:
        with pytest.raises(AssertionError, match='GDN o'):
            _check_gdn_error('o', reference, actual, tolerance)


@pytest.mark.parametrize('value', [float('nan'), float('inf')], ids=['nan', 'infinity'])
def test_gdn_error_budget_rejects_nonfinite_values(value):
    with pytest.raises(AssertionError, match='Non-finite'):
        _check_gdn_error('dg', torch.zeros(1), torch.tensor([value]), 0.015)


@pytest.mark.parametrize(
    'override',
    [
        {'N': 0}, {'dtype': None}, {'actual_T': 257}, {'sequence_profile': 'unknown'}, {'fused_options': 1},
    ],
    ids=['zero-sequences', 'null-dtype', 'active-over-capacity', 'unknown-profile', 'integer-option'],
)
def test_gdn_registry_rejects_invalid_metadata(override):
    with pytest.raises(ValueError):
        normalize_gdn_shape({'B': 1, 'T': 256, 'H': 2, 'D': 64, **override})


@pytest.mark.parametrize(
    'override,match',
    [
        ({'HV': 4}, 'equal q/k/v'),
        ({'dtype': 'float32'}, 'fp16 or bf16'),
        ({'chunk_size': 32}, 'chunk_size'),
        ({'fused_options': True}, 'use_qk_l2norm_in_kernel'),
        ({'disable_recompute': True}, 'disable_recompute'),
    ],
    ids=['grouped-heads', 'float32', 'small-chunk', 'fused', 'disable-recompute'],
)
def test_gdn_benchmark_rejects_unsupported_graph_config(override, match):
    with pytest.raises(ValueError, match=match):
        get_graph_op('chunk_gdn').build_case(
            shape={'B': 1, 'T': 128, 'H': 2, 'D': 64, **override},
            mode='fwd',
            device='npu:0',
            seed=42,
        )


@pytest.mark.parametrize('mode', ['fwd', 'fwdbwd'])
def test_gdn_benchmark_partial_capacity(mode):
    from fla.utils import IS_NPU, device

    if not IS_NPU:
        pytest.skip("GDN graph benchmarks require Ascend NPU")
    torch.manual_seed(42)
    case = get_graph_op('chunk_gdn').build_case(
        shape={'B': 1, 'T': 128, 'actual_T': 65, 'H': 1, 'D': 64, 'N': 2},
        mode=mode,
        device=device,
        seed=42,
    )
    assert case.eager_args[0].shape == (1, 65, 1, 64)
    assert case.graph_args[0].shape == (1, 128, 1, 64)
    with torch.set_grad_enabled(mode == 'fwdbwd'):
        reference = case.run_once(case.eager_step, case.eager_args, True)
        actual = case.run_once(case.graph_step, case.graph_args, True)
        case.assert_close(actual, reference)
    if mode == 'fwdbwd':
        assert actual.keys() == {'o', 'ht', 'dq', 'dk', 'dv', 'dg', 'dbeta', 'dh0'}
    else:
        def poisoned_step(*args):
            o, ht = case.graph_step(*args)
            o[:, 65:] = float('nan')
            return o, ht

        with pytest.raises(AssertionError, match='Nonzero GDN inactive o'):
            case.run_once(poisoned_step, case.graph_args, True)


@pytest.mark.parametrize("mode", ["fwd", "fwdbwd"])
def test_benchmark_case_captures_once_validates_and_times_both_engines(mode):
    calls = []
    events = []

    def check_context():
        assert torch.is_grad_enabled() == (mode == "fwdbwd")
        assert not torch.is_inference_mode_enabled()

    def eager_step(*args):
        calls.append(("eager-step", args))
        events.append("eager")

    def graph_step(*args):
        calls.append(("graph-step", args))

    def run_once(step, args, collect):
        check_context()
        step(*args)
        return {"value": 1} if collect else {}

    comparisons = []
    case = GraphBenchmarkCase(
        eager_step=eager_step,
        graph_step=graph_step,
        capture_args=("capture",),
        eager_args=("eager",),
        graph_args=("live",),
        run_once=run_once,
        assert_close=lambda actual, reference: comparisons.append((actual, reference)),
    )

    captures = []

    def graph_factory(step, args):
        check_context()
        captures.append((step, args))
        events.append("capture")

        def replay(*live_args):
            calls.append(("graph-replay", live_args))

        return replay

    clock_values = iter(range(0, 15_000_000, 1_000_000))
    result = benchmark_case(
        case=case,
        mode=mode,
        engines=("eager", "graph"),
        warmup=1,
        iterations=2,
        graph_factory=graph_factory,
        synchronize=lambda: None,
        clock_ns=lambda: next(clock_values),
    )

    assert captures == [(graph_step, ("capture",))]
    assert comparisons == [({"value": 1}, {"value": 1})]
    assert result["validation"] == "passed"
    assert result["capture_ms"] == 1.0
    assert result["eager"]["p50_ms"] == 1.0
    assert result["graph"]["p95_ms"] == 1.0
    assert events.index("eager") < events.index("capture")
    assert any(kind == "graph-replay" and args == ("live",) for kind, args in calls)


@pytest.mark.parametrize("graph_index", [0, 2])
def test_run_routes_graph_arguments(monkeypatch, graph_index):
    from benchmarks.ops import graph_benchmark, run

    arguments = ["--op", "chunk_kda", "--no-base", "--modes", "fwd", "fwdbwd", "--iterations", "2"]
    forwarded = []
    monkeypatch.setattr(graph_benchmark, "run_graph_benchmark", lambda argv: forwarded.append(argv))
    argv = arguments.copy()
    argv.insert(graph_index, "--graph")
    monkeypatch.setattr(sys, "argv", ["run.py", *argv])
    run.main()
    assert forwarded == [arguments]


@pytest.mark.parametrize("graph", [False, True])
def test_run_help_and_list(monkeypatch, capsys, graph):
    from benchmarks.ops import run

    prefix = ["run.py", "--graph"] if graph else ["run.py"]
    monkeypatch.setattr(sys, "argv", [*prefix, "--help"])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert ("--iterations" if graph else "--graph") in help_text

    monkeypatch.setattr(sys, "argv", [*prefix, "--list"])
    run.main()
    assert "chunk_kda" in capsys.readouterr().out


def test_benchmark_case_rejects_reusing_capture_tensor_as_live_input():
    class FakeTensor:
        def data_ptr(self):
            return 1

    tensor = FakeTensor()
    case = GraphBenchmarkCase(
        eager_step=lambda *_: None,
        graph_step=lambda *_: None,
        capture_args=(tensor,),
        eager_args=(tensor,),
        graph_args=(tensor,),
        run_once=lambda *_: {},
        assert_close=lambda *_: None,
    )
    with pytest.raises(ValueError, match="reuses its capture address"):
        benchmark_case(
            case=case,
            mode="fwdbwd",
            engines=("graph",),
            warmup=0,
            iterations=1,
            graph_factory=lambda *_: None,
            synchronize=lambda: None,
        )


def test_graph_worker_imports_target_checkout(tmp_path, monkeypatch):
    from benchmarks.ops.graph_benchmark import _run_subprocess

    for checkout in ('head', 'base'):
        root = tmp_path / checkout
        root.mkdir()
        (root / 'fla.py').write_text(f'origin = {checkout!r}')
    # The copied runner lives outside both source trees.
    runner = tmp_path / 'runner.py'
    runner.write_text("from pathlib import Path\nimport fla\nPath('result').write_text(fla.origin)\n")
    monkeypatch.setenv('PYTHONPATH', str(tmp_path / 'head'))
    _run_subprocess(cwd=str(tmp_path / 'base'), command=[sys.executable, str(runner)])
    assert (tmp_path / 'base' / 'result').read_text() == 'base'


@pytest.mark.parametrize('selection', ['default', 'kda-only', 'shared', 'mixed'])
def test_graph_all_uses_supported_shapes(monkeypatch, capsys, selection):
    from benchmarks.ops import graph_benchmark

    workloads = {}

    def benchmark(op_name, shapes, **kwargs):
        workloads[op_name] = shapes
        return []

    def run_worker(cwd, command):
        graph_benchmark.run_graph_benchmark(command[command.index('--worker'):])

    monkeypatch.setattr(graph_benchmark, '_run_subprocess', run_worker)
    monkeypatch.setattr(graph_benchmark, '_machine_info', lambda _: {})
    monkeypatch.setattr(graph_benchmark, 'benchmark_graph_op', benchmark)
    monkeypatch.setattr(graph_benchmark, 'print_results', lambda *args: None)
    args = ['--op', 'all', '--no-base']
    if selection == 'default':
        expected = {name: get_graph_op(name).default_shapes for name in list_graph_ops()}
    else:
        shapes = {}
        if selection in ('kda-only', 'mixed'):
            shapes['k32'] = {'B': 1, 'T': 128, 'H': 2, 'D': 64, 'chunk_size': 32}
            shapes['grouped'] = {'B': 1, 'T': 128, 'H': 2, 'HV': 4, 'D': 64}
        if selection in ('shared', 'mixed'):
            shapes['common'] = {'B': 1, 'T': 128, 'H': 2, 'D': 64}
        args.extend(['--custom-shapes', json.dumps(shapes)])
        expected = {'chunk_kda': shapes}
        if 'common' in shapes:
            expected['chunk_gdn'] = {'common': shapes['common']}
    graph_benchmark.run_graph_benchmark(args)
    assert workloads == expected
    if selection in ('kda-only', 'mixed'):
        output = capsys.readouterr().out
        assert 'Skipping chunk_gdn for k32' in output
        assert 'Skipping chunk_gdn for grouped' in output


@pytest.mark.parametrize(
    ('override', 'match'),
    [
        ({'chunk_size': 16}, 'chunk_size'),
        ({'op': 'chunk_gdn'}, 'Unknown graph benchmark fields'),
        ({'mode': 'fwdbwd'}, 'Unknown graph benchmark fields'),
        ({'shape': 'other'}, 'Unknown graph benchmark fields'),
        ({'actual_T': 2.5}, 'must be a positive integer'),
    ],
)
def test_graph_all_rejects_invalid_shapes_before_execution(monkeypatch, override, match):
    from benchmarks.ops import graph_benchmark

    def unexpected_worker(*args, **kwargs):
        pytest.fail("invalid graph workloads must be rejected before starting a worker")

    monkeypatch.setattr(graph_benchmark, '_run_subprocess', unexpected_worker)
    shapes = {'invalid': {'B': 1, 'T': 128, 'H': 2, 'D': 64, **override}}
    with pytest.raises(ValueError, match=match):
        graph_benchmark.run_graph_benchmark(['--op', 'all', '--custom-shapes', json.dumps(shapes), '--no-base'])


def test_result_table_reports_base_and_graph_speedups(capsys):
    current = [{
        "op": "chunk_kda",
        "shape": "small",
        "mode": "fwdbwd",
        "B": 1,
        "T": 128,
        "H": 2,
        "D": 64,
        "N": 2,
        "eager": {"p50_ms": 2.0, "p95_ms": 4.0},
        "graph": {"p50_ms": 1.0, "p95_ms": 2.0},
    }]
    baseline = [{
        **current[0],
        "eager": {"p50_ms": 3.0, "p95_ms": 6.0},
        "graph": None,
    }]
    info = {"git_label": "ascend_graph[abc]", "device": "Ascend", "torch": "2.9", "torch_npu": "2.9"}
    base_info = {"git_label": "main[def]"}

    print_results(current, info, baseline, base_info)
    output = capsys.readouterr().out
    assert "main[def] eager / ascend_graph[abc] eager / ascend_graph[abc] graph" in output
    header = next(line for line in output.splitlines() if line.startswith("mode"))
    assert header.split()[:3] == ["mode", "case", "stat"]
    assert "graph x    config" in header
    assert header.endswith("config")
    assert output.count("1.50x") == 2
    assert output.count("2.00x") == 2
    assert "chunk_kda/small" not in output

    print_results([*current, {**current[0], "op": "chunk_gdn"}], info)
    mixed = capsys.readouterr().out
    assert mixed.count("chunk_kda/small") == 2
    assert mixed.count("chunk_gdn/small") == 2


@pytest.mark.parametrize("extra_dimensions", [False, True])
def test_result_table_reports_graph_specific_configuration(capsys, extra_dimensions):
    current = [{
        "op": "chunk_kda",
        "shape": "custom",
        "mode": "fwdbwd",
        "B": 1,
        "T": 128,
        "H": 2,
        "D": 64,
        "N": 2,
        "dtype": "bfloat16",
        "chunk_size": 32,
        "actual_T": 96 if extra_dimensions else 128,
        "HV": 4 if extra_dimensions else 2,
        "DV": 32 if extra_dimensions else 64,
        "fused_options": True,
        "sequence_profile": "ragged",
        "eager": {"p50_ms": 2.0, "p95_ms": 2.0},
        "graph": {"p50_ms": 1.0, "p95_ms": 1.0},
    }]
    info = {"git_label": "HEAD", "device": "Ascend", "torch": "2.9", "torch_npu": "2.9"}

    print_results(current, info)
    output = capsys.readouterr().out
    assert "dtype=bfloat16" in output
    assert "chunk_size=32" in output
    if extra_dimensions:
        assert "actual_T=96" in output
        assert "HV=4" in output
        assert "DV=32" in output
    else:
        assert "actual_T=" not in output
        assert "HV=" not in output
        assert "DV=" not in output
    assert "fused_options=True" in output
    assert "sequence_profile=ragged" in output
