"""Local ds materialization prototype for the K=256 precheck."""
import statistics

import torch
import triton
import triton.language as tl

BT = 64
BV = 128


@triton.jit
def ds_kernel(v, do, ds, T, HV: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    NT = tl.cdiv(T, BT)
    i_h = pid % HV
    i_t = (pid // HV) % NT
    i_b = pid // (HV * NT)
    v += (i_b * T * HV + i_h) * V
    do += (i_b * T * HV + i_h) * V
    ds += ((i_b * NT + i_t) * HV + i_h) * BT * BT
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
        p_do = do + o_t[:, None] * (HV * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0)
        b_do = tl.load(p_do, mask=m_t[:, None] & m_v[None, :], other=0.0)
        b_ds = tl.dot(b_do, tl.trans(b_v), b_ds)
    p_ds = ds + tl.arange(0, BT)[:, None] * BT + tl.arange(0, BT)[None, :]
    tl.store(p_ds, b_ds, mask=m_t[:, None] & m_t[None, :])


def run(name, B, T, HV, V, repeats):
    torch.manual_seed(42)
    v = torch.randn(B, T, HV, V, device="cuda", dtype=torch.bfloat16)
    do = torch.randn_like(v)
    nt = (T + BT - 1) // BT
    ds = torch.empty(B, nt, HV, BT, BT, device="cuda", dtype=torch.float32)
    grid = (B * nt * HV,)

    def fn():
        return ds_kernel[grid](
            v, do, ds, T, HV=HV, V=V, BT=BT, BV=BV, num_warps=8, num_stages=2,
        )
    fn()
    torch.cuda.synchronize()
    samples = []
    for i in range(8):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(12):
            for _ in range(repeats):
                fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / (12 * repeats))
    print(name, "V", V, "passes", repeats, "median_ms", round(statistics.median(samples), 5),
          "samples", [round(x, 5) for x in samples], "ds_mib", round(ds.numel() * ds.element_size() / 2**20, 1), flush=True)


print(torch.__version__, torch.cuda.get_device_name(), flush=True)
run("dense-k256", 2, 8192, 16, 256, 1)
run("dense-k256", 2, 8192, 16, 256, 2)
run("dense-k128-control", 2, 8192, 16, 256, 1)
