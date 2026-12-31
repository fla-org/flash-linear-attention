# Packed query sparse attention

This optional forward backend computes query sparse attention (QSA) for
packed sequences. For selected token set $S_t$ and value head $h$,

$$
(O_{t,h}, L_{h,t}) = \left(
\frac{\sum_{j\in S_t}\exp(s Q_{t,h} K_{j,\lfloor h/12\rfloor}^{T}) V_{j,\lfloor h/12\rfloor}}
{\sum_{j\in S_t}\exp(s Q_{t,h} K_{j,\lfloor h/12\rfloor}^{T})},
\log\sum_{j\in S_t}\exp(s Q_{t,h} K_{j,\lfloor h/12\rfloor}^{T})\right).
$$

Empty selections return zero output and negative-infinite LSE. The return tuple
contains BF16 output `[T,Hq,256]`, FP32 output of the same shape, and FP32
natural-log LSE `[Hq,T]`. Selection includes causal and sequence bounds.

## Supported inputs

- NVIDIA B300, SM103, 148 SMs; BF16 contiguous, 16-byte-aligned CUDA Q/K/V.
- Packed Q `[T,Hq,256]`; K/V `[T,Hkv,256]`; `17 <= T <= 513`.
- Bitmap: `(Hq,Hkv)` is `(12,1)` or `(24,2)`; block size is four.
- Indexed: `(Hq,Hkv)=(12,1)`; width is a positive multiple of four, at most 2052.
- Forward only. Gradient-enabled calls with trainable inputs raise an error.
- Finite score scale with `abs(scale) <= log(2)`, default `1/16`; no model or existing backend dispatch changes.

The bitmap is uint8 `[T,B]`. `lo`, `hi`, `blk_base` and `tok_base` are int32
`[T]`; `block_first` and `block_last` are int32 `[B]`. All metadata must be
contiguous, aligned, and on the input device. For each query row, `lo..hi` is
an inclusive valid token interval in the same packed sequence (an empty interval
is allowed). `tok_base` is the sequence's first token, and `blk_base` is its
first bitmap block. Block descriptors must describe exactly the sequence's
four-token groups, with only the final block shortened. The implementation
uses these regular boundaries directly rather than loading each descriptor.

Indexed input is int32 `[T,W]` containing absolute token indices or `-1` padding.
Each four-slot group describes at most one contiguous four-token block. Selected
tokens must be unique, in range, in the query's sequence and within its causal
bound. These are device-value preconditions; the API checks metadata structure
without synchronizing to copy its contents to the host. Arbitrary block layouts
or repeated indices are outside the qualified contract.

## Installation and use

Install a CUDA PyTorch build and `pip install -e '.[cuda,qsa-cuda,test]'`.
Use `from fla.ops.qsa import qsa_cuda_forward, qsa_cuda_indexed_forward`.
`qsa_cuda_forward(q,k,v,sel_blocks,lo,hi,blk_base,tok_base,block_first,block_last)`
and `qsa_cuda_indexed_forward(q,k,v,indices)` accept an optional `scale`.
Warm up each shape before CUDA graph capture.

Ships four CUDA programs and their C++ launch adapters. Public NVRTC 13.2+
compiles device sources for `sm_103a`; public TVM FFI 0.1.16 builds the
adapters with a C++17 host compiler and CUDA headers. Set `CUDA_HOME`
to the public CUDA toolkit. SHA-256 manifest checks protect source integrity.
No precompiled device binaries or source generator are required.

## Validation and benchmark

```bash
python -m pytest -q tests/ops/test_qsa_cuda.py
python benchmarks/benchmark_qsa_cuda.py --output results/qsa_cuda.json
```

The benchmark requires public FlashInfer with QSA/cuDNN support, cuDNN Frontend
and CUPTI Python 13 or later. FLA has no native QSA baseline: the comparison is
explicitly against the external FlashInfer cuDNN backend, including the complete
selection and BF16/FP32/LSE interface. It replays all 26 public fixture shapes,
with the original `atol=rtol=0.02`, cold L2 for both sides, CUDA graphs and CUPTI.
Reported values are medians of seven paired samples with alternating order.
This is a kernel forward measurement, not model generation throughput.

The fixture-generation helpers derive from FlashInfer's
`tests/attention/test_qsa.py` at `c15d50bcb39317db9d71ad658131693b67b24183`
and retain Apache-2.0 attribution; see `tests/ops/qsa_fixtures.LICENSE`.
The backend source is MIT licensed; retained notices ship with the package.

The scale bound keeps the FP32 log2-domain multiplier at most one in magnitude,
so applying it cannot overflow a finite FP32 dot product. Larger scales are
rejected before compilation or conversion to the C++ launch ABI. As with the
FP32 reference, the unscaled dot products must be finite; BF16 storage alone
does not guarantee representable FP32 dot products for arbitrary input values.

The speedup claim covers only the 26 recorded fixtures, whose bitmap generator
selects blocks at approximately 50% density. Indexed performance is measured at
T=17 and T=194. Indexed T>194 and other selection densities have no reported
speedup; additional long-indexed and rescale cases are correctness tests only.
