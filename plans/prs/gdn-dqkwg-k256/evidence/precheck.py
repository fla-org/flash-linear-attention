"""Baseline launch capture for the GDN dqkwg K=256 precheck."""
import argparse
import statistics

import torch

from fla.ops.common import chunk_o
from fla.ops.gated_delta_rule import chunk_gated_delta_rule


def make_case(k, v, h=16, hv=16, packed=False, dtype=torch.bfloat16):
    b, t = (1, 16384) if packed else (2, 8192)
    torch.manual_seed(42)

    def rand(heads, dim):
        return torch.randn(b, t, heads, dim, device="cuda", dtype=dtype).requires_grad_()
    q, key, value = rand(h, k), rand(h, k), rand(hv, v)
    gate = torch.nn.functional.logsigmoid(torch.randn(b, t, hv, device="cuda")).requires_grad_()
    beta = torch.rand(b, t, hv, device="cuda", dtype=dtype).requires_grad_()
    dy = torch.randn_like(value)
    cu = None
    if packed:
        cu = torch.tensor([0, 4095, 8193, 12289, 16384], device="cuda", dtype=torch.long)
    return (q, key, value, gate, beta, dy, cu)


class Capture:
    def __init__(self, kernel):
        self.kernel = kernel
        self.calls = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            binary = self.kernel[grid](**kwargs)
            self.calls.append({
                "grid": grid,
                "BK": kwargs["BK"],
                "BV": kwargs["BV"],
                "K": kwargs["K"],
                "V": kwargs["V"],
                "BT": kwargs["BT"],
                "warps": getattr(binary, "n_warps", None),
                "regs": getattr(binary, "n_regs", None),
                "spills": getattr(binary, "n_spills", None),
                "shared": getattr(binary.metadata, "shared", None),
                "config": str(self.kernel.fn.best_config),
            })
            return binary
        return launch


def step(case):
    q, key, value, gate, beta, dy, cu = case
    output, _ = chunk_gated_delta_rule(
        q, key, value, gate, beta,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
    )
    return torch.autograd.grad(output, (q, key, value, gate, beta), dy)


def timed(fn, count=12):
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(count):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / count


def run(name, **kwargs):
    case = make_case(**kwargs)
    capture = Capture(chunk_o.chunk_bwd_kernel_dqkwg)
    original = chunk_o.chunk_bwd_kernel_dqkwg
    chunk_o.chunk_bwd_kernel_dqkwg = capture
    try:
        for _ in range(3):
            step(case)
        torch.cuda.synchronize()
        launch = capture.calls[-1]
        print(name, "launch", launch, "NK", (kwargs["k"] + launch["BK"] - 1) // launch["BK"], flush=True)
        samples = []
        for i in range(8):
            order = (0, 1) if i % 2 == 0 else (1, 0)
            pair = {j: timed(lambda: step(case)) for j in order}
            samples.append((pair[0], pair[1]))
        print(name, "baseline_ms", round(statistics.median(x[0] for x in samples), 5),
              "samples", samples, flush=True)
    finally:
        chunk_o.chunk_bwd_kernel_dqkwg = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="all")
    case_name = parser.parse_args().case
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), flush=True)
    cases = {
        "dense-k256-v256": (dict(k=256, v=256),),
        "dense-k256-v128": (dict(k=256, v=128),),
        "packed-k256-v256": (dict(k=256, v=256, packed=True),),
        "gva-k256-v256": (dict(k=256, v=256, h=8),),
        "fp16-k256-v256": (dict(k=256, v=256, dtype=torch.float16),),
        "dense-k128-v256": (dict(k=128, v=256),),
    }
    for name, (kwargs,) in cases.items():
        if case_name in ("all", name):
            run(name, **kwargs)
