"""Correctness and materialization-cost checks for the K=256 precheck."""
import torch

from fla.ops.common.chunk_o import chunk_bwd_dqkwg
from tests.ops.test_gdn_kernels import chunk_bwd_dqkwg_ref


def run(name, K, V, H, HV, dtype, use_g):
    B, T, BT = 2, 8192, 64
    NT = T // BT
    torch.manual_seed(42)
    q = torch.randn(B, T, H, K, device="cuda", dtype=dtype)
    k = torch.randn(B, T, H, K, device="cuda", dtype=dtype)
    v = torch.randn(B, T, HV, V, device="cuda", dtype=dtype)
    do = torch.randn_like(v)
    h = torch.randn(B, NT, HV, K, V, device="cuda", dtype=dtype)
    dh = torch.randn_like(h)
    w = torch.randn(B, T, HV, K, device="cuda", dtype=dtype)
    dv = torch.randn_like(v)
    g = torch.randn(B, T, HV, device="cuda", dtype=torch.float32) * 0.1 if use_g else None
    scale = K ** -0.5
    ref = chunk_bwd_dqkwg_ref(q, k, v, do, h, dh, w, dv, g, scale, BT)
    got = chunk_bwd_dqkwg(q=q, k=k, v=v, do=do, h=h, dh=dh, w=w, dv=dv, g=g, scale=scale, chunk_size=BT)
    errors = []
    equals = []
    for expected, actual in zip(ref, got):
        if expected is None:
            continue
        errors.append(float(((expected.float() - actual.float()).norm() / expected.float().norm()).item()))
        equals.append(torch.equal(expected, actual))
        assert torch.isfinite(actual).all()
    ds_mib = (B * NT * HV * BT * BT * 4) / 2**20
    print(name, "rrms", [f"{x:.3e}" for x in errors], "equal", equals, "ds_mib", ds_mib, flush=True)


print(torch.__version__, torch.cuda.get_device_name(), flush=True)
run("bf16-k256-gated", 256, 256, 16, 16, torch.bfloat16, True)
run("bf16-k256-ungated", 256, 256, 16, 16, torch.bfloat16, False)
run("bf16-k256-gva", 256, 256, 8, 16, torch.bfloat16, True)
run("fp16-k256-gated", 256, 256, 16, 16, torch.float16, True)
run("bf16-k128-control", 128, 256, 16, 16, torch.bfloat16, True)
