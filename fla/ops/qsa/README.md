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
- Finite score scale, default `1/16`; no model or existing backend dispatch changes.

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

Install a CUDA PyTorch build and `pip install -e '.[cuda,qsa-cute,test]'`.
Use `from fla.ops.qsa.backends.qsa_cute import qsa_forward, qsa_indexed_forward`.
`qsa_forward(q,k,v,sel_blocks,lo,hi,blk_base,tok_base,block_first,block_last)`
and `qsa_indexed_forward(q,k,v,indices)` accept an optional `scale`.
Warm up each shape before CUDA graph capture.

Uses only public CuTe DSL 4.8.0 APIs. Kernel compilation is lazy.

## Validation and benchmark

```bash
python -m pytest -q tests/ops/test_qsa_cute.py
python benchmarks/benchmark_qsa_cute.py --output results/qsa_cute.json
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
