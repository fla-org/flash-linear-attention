# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Graph capture/replay tests for the GDN chunk forward.

Captures one varlen forward with ``use_graph=True``, replays it with different ``cu_seqlens``
contents (zero-length sequences in the middle and at the tail, and fewer tokens than the static
capacity), and compares against the eager (``use_graph=False``) path.
"""

import pytest
import torch
import torch.nn.functional as F

from fla import backends
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.utils import IS_AMD, IS_NVIDIA, assert_close, device

pytestmark = pytest.mark.skipif(not (IS_NVIDIA or IS_AMD), reason="GDN graph mode requires CUDA/HIP")

# static capture capacity
T = 1024
H = 2
MAX_NUM_SEQS = 4

# (tag, cu_seqlens) -- trailing repeats are zero-length padding sequences
VARLEN_CASES = [
    ("4seq", [0, 300, 600, 900, 1024]),
    ("middle_empty", [0, 300, 300, 900, 1024]),
    ("2seq_zerotail", [0, 512, 1024, 1024, 1024]),
    ("partial_tokens", [0, 100, 350, 350, 350]),
]


@pytest.fixture(autouse=True)
def triton_eager_reference(monkeypatch):
    # graph mode runs the Triton kernels, so the eager reference does too
    monkeypatch.setenv("FLA_FLASH_QLA", "0")


def _make_inputs(seed: int, hv: int, d: int, gate: bool) -> dict[str, torch.Tensor | None]:
    generator = torch.Generator(device).manual_seed(seed)
    dtype = torch.bfloat16
    q = torch.randn(1, T, H, d, dtype=dtype, device=device, generator=generator)
    k = torch.randn(1, T, H, d, dtype=dtype, device=device, generator=generator)
    v = torch.randn(1, T, hv, d, dtype=dtype, device=device, generator=generator)
    if gate:
        g = torch.randn(1, T, hv, dtype=torch.float32, device=device, generator=generator)
        A_log = torch.log(torch.empty(hv, dtype=torch.float32, device=device).uniform_(1, 16, generator=generator))
        dt_bias = torch.randn(hv, dtype=torch.float32, device=device, generator=generator)
    else:
        g = F.logsigmoid(torch.randn(1, T, hv, dtype=torch.float32, device=device, generator=generator))
        A_log = dt_bias = None
    beta = torch.rand(1, T, hv, dtype=dtype, device=device, generator=generator).sigmoid()
    h0 = torch.randn(MAX_NUM_SEQS, hv, d, d, dtype=torch.float32, device=device, generator=generator)
    return dict(q=q, k=k, v=v, g=g, beta=beta, h0=h0, A_log=A_log, dt_bias=dt_bias)


def _run(inputs: dict[str, torch.Tensor | None], cu: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    return chunk_gated_delta_rule(
        q=inputs["q"],
        k=inputs["k"],
        v=inputs["v"],
        g=inputs["g"],
        beta=inputs["beta"],
        initial_state=inputs["h0"],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        use_gate_in_kernel=inputs["A_log"] is not None,
        A_log=inputs["A_log"],
        dt_bias=inputs["dt_bias"],
        **kwargs,
    )


@pytest.mark.parametrize(("hv", "d", "gate", "chunk_size"), [
    pytest.param(H, 64, False, 64, id="default"),
    pytest.param(2 * H, 64, False, 64, id="gva"),
    pytest.param(H, 128, False, 64, id="d128"),
    pytest.param(H, 64, True, 64, id="gate_in_kernel"),
    pytest.param(H, 64, False, 32, id="chunk32"),
    pytest.param(H, 64, False, 16, id="chunk16"),
])
@torch.inference_mode()
def test_chunk_gdn_graph_multi_replay_varlen(hv, d, gate, chunk_size):
    """Capture once, then replay against several cu_seqlens layouts and compare to eager.

    Each replay copies fresh inputs and a new cu_seqlens content into the static buffers; the
    device-side chunk table must be rebuilt from the live cu_seqlens, and sentinel rows skipped.
    """
    cu = torch.tensor(VARLEN_CASES[0][1], dtype=torch.long, device=device)
    static = _make_inputs(seed=0, hv=hv, d=d, gate=gate)

    def step():
        return _run(static, cu, use_graph=True, max_num_seqs=MAX_NUM_SEQS, chunk_size=chunk_size)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o, ht = step()

    for seed, (tag, sequence_offsets) in enumerate(VARLEN_CASES, start=1):
        inputs = _make_inputs(seed=seed * 17, hv=hv, d=d, gate=gate)
        for name, tensor in inputs.items():
            if tensor is not None:
                static[name].copy_(tensor)
        cu.copy_(torch.tensor(sequence_offsets, dtype=torch.long, device=device))

        graph.replay()
        torch.cuda.synchronize()

        # the eager reference sees only the real tokens; rows past the last sequence are undefined
        n = sequence_offsets[-1]
        sliced = {name: t[:, :n] if name in ("q", "k", "v", "g", "beta") else t for name, t in inputs.items()}
        ref_o, ref_ht = _run(sliced, torch.tensor(sequence_offsets, dtype=torch.long, device=device), chunk_size=chunk_size)
        assert_close(f"{tag}::o", ref_o, o[:, :n], 2e-3)
        assert_close(f"{tag}::ht", ref_ht, ht, 2e-3)


class FlashQLACalled(Exception):
    pass


@pytest.mark.skipif(backends._DISPATCH_DISABLED, reason="Backend dispatch was disabled before import")
@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_chunk_gdn_graph_declines_flash_qla(monkeypatch, use_graph):
    """At head size 128 the public entry dispatches eager calls to FlashQLA but keeps graph mode on Triton."""
    from fla.ops.gated_delta_rule.backends import flash_qla

    monkeypatch.setenv("FLA_FLASH_QLA", "1")
    monkeypatch.setattr(flash_qla, "IS_NVIDIA_HOPPER", True)
    monkeypatch.setattr(flash_qla.FlashQLABackend, "is_available", classmethod(lambda cls: True))

    def flash_forward(self, *args, **kwargs):
        raise FlashQLACalled

    monkeypatch.setattr(flash_qla.FlashQLABackend, "chunk_gated_delta_rule", flash_forward)
    inputs = _make_inputs(seed=0, hv=H, d=128, gate=False)
    cu = torch.tensor(VARLEN_CASES[1][1], dtype=torch.long, device=device)
    if not use_graph:
        with pytest.raises(FlashQLACalled):
            _run(inputs, cu)
        return
    o, ht = _run(inputs, cu, use_graph=True, max_num_seqs=MAX_NUM_SEQS)
    monkeypatch.setenv("FLA_FLASH_QLA", "0")
    ref_o, ref_ht = _run(inputs, cu)
    assert_close("o", ref_o, o, 2e-3)
    assert_close("ht", ref_ht, ht, 2e-3)


@pytest.mark.parametrize(("kwargs", "grad_input", "message"), [
    pytest.param({"chunk_indices": torch.zeros(1, 2, dtype=torch.long)}, None, "chunk_indices", id="chunk_indices"),
    pytest.param({}, "q", "forward pass only", id="grad_q"),
    pytest.param({}, "A_log", "forward pass only", id="grad_A_log"),
])
def test_chunk_gdn_graph_rejects_unsupported_options(kwargs, grad_input, message):
    inputs = _make_inputs(seed=0, hv=H, d=64, gate=True)
    if grad_input is not None:
        inputs[grad_input].requires_grad_()
    cu = torch.tensor(VARLEN_CASES[0][1], dtype=torch.long, device=device)
    with pytest.raises(NotImplementedError, match=message):
        _run(inputs, cu, use_graph=True, max_num_seqs=MAX_NUM_SEQS, **kwargs)
