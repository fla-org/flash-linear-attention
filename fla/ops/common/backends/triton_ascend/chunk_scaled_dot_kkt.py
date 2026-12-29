# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Scaled key-key products for Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.backends.triton_ascend.chunk_delta_h import mload, mstore, need_dma_mask
from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.op import exp2
from fla.ops.utils.triton_ascend.addressing import load_chunk_indices
from fla.utils import input_guard, is_ascend_950
from fla.utils.ascend_ub_manager import compute_row_tile_block_size, get_npu_properties

# peak live fp32 tiles: b_A[BT,BT], b_k[BT,BK], tl.dot buffer; post-dot gate[BT,BT]
_CHUNK_SCALED_DOT_KKT_MEM_MULT = 4.0
_SAFETY_MARGIN = 0.85
_FALLBACK_BK = 16
_MAX_BK_FWD = 128


def _get_fwd_bk(BT: int, K: int) -> int:
    """UB-safe BK tile size for chunk_scaled_dot_kkt_fwd on NPU."""
    return compute_row_tile_block_size(
        row_dim=BT,
        fixed_dim=K,
        memory_multiplier=_CHUNK_SCALED_DOT_KKT_MEM_MULT,
        tiling_row=False,
        safety_margin=_SAFETY_MARGIN,
        dtype_size=4,
        fallback=_FALLBACK_BK,
        min_block=16,
        max_block=min(_MAX_BK_FWD, triton.next_power_of_2(K)),
    )


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T', 'B', 'task_num', 'num_core'])
def chunk_scaled_dot_kkt_fwd_kernel(
    k,
    g,
    beta,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    B,
    task_num: tl.int64,
    num_core,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_G: tl.constexpr,
    MASK_DMA: tl.constexpr,
    GROUP_SIZE: tl.constexpr = 1,
    G_T_CONTIG: tl.constexpr = True,
    USE_GRAPH: tl.constexpr = False,
):
    T = T.to(tl.int64)
    bt_stride = B.to(tl.int64) * T
    core_id = tl.program_id(0)
    o_i = tl.arange(0, BT)
    m_causal = o_i[:, None] > o_i[None, :]

    for task_id in tl.range(core_id, task_num, num_core):
        bh = B.to(tl.int64) * (HV // GROUP_SIZE)
        i_t = task_id.to(tl.int64) // bh
        i_bh = task_id.to(tl.int64) % bh
        i_b, i_h = i_bh // (HV // GROUP_SIZE), i_bh % (HV // GROUP_SIZE) * GROUP_SIZE
        is_valid = True
        if IS_VARLEN:
            if USE_GRAPH:
                i_n, i_t = load_chunk_indices(chunk_indices, i_t)
                is_valid = i_n >= 0
            else:
                i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        if is_valid:
            if IS_VARLEN:
                bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
                T = eos - bos
            else:
                bos = tl.cast(i_b, tl.int64) * T
            chunk_start = tl.cast(i_t, tl.int64) * BT
            o_t = chunk_start + o_i
            m_t = o_t < T
            m_A = m_causal & (m_t[:, None] & m_t)
            if chunk_start + 1 < T:
                # preserve operand lifetimes on the ungrouped fallback.
                if GROUP_SIZE == 1:
                    if G_T_CONTIG:
                        gate_offset = i_h * bt_stride + bos + o_t
                    else:
                        gate_offset = (bos + o_t) * HV + i_h
                    b_b = mload(beta + gate_offset, m_t, MASK_DMA).to(tl.float32)
                    if USE_G:
                        b_g = mload(g + gate_offset, m_t, MASK_DMA).to(tl.float32)
                b_A = tl.zeros([BT, BT], dtype=tl.float32)
                for i_k in range(tl.cdiv(K, BK)):
                    o_k = i_k * BK + tl.arange(0, BK)
                    m_k = (o_k >= 0) & (o_k < K)
                    m_p_k = m_t[:, None] & m_k[None, :]
                    p_k = k + (bos * H + i_h // (HV // H)) * K + o_t[:, None] * (H * K) + o_k[None, :]
                    b_k = mload(p_k, m_p_k, MASK_DMA).to(tl.float32)
                    b_A = tl.dot(b_k, tl.trans(b_k), b_A, allow_tf32=False)

                # only the raw Gram is shared; gates and beta remain value-head specific.
                for group in range(GROUP_SIZE):
                    head = i_h + group
                    if G_T_CONTIG:
                        gate_offset = head * bt_stride + bos + o_t
                    else:
                        gate_offset = (bos + o_t) * HV + head
                    if GROUP_SIZE > 1:
                        b_b = mload(beta + gate_offset, m_t, MASK_DMA).to(tl.float32)
                    b_scaled = b_A
                    if USE_G:
                        if GROUP_SIZE > 1:
                            b_g = mload(g + gate_offset, m_t, MASK_DMA).to(tl.float32)
                        # mask first so upper-triangle g_i-g_j cannot overflow to inf.
                        b_g_diff = tl.where(m_A, b_g[:, None] - b_g[None, :], 0)
                        b_scaled = b_scaled * exp2(b_g_diff)
                    b_scaled = tl.where(m_A, b_scaled * b_b[:, None], 0)
                    p_A = A + (bos * HV + head) * BT + o_t[:, None] * (BT * HV) + o_i[None, :]
                    mstore(p_A, b_scaled.to(p_A.dtype.element_ty), m_t[:, None], MASK_DMA)
            elif not IS_VARLEN and chunk_start < T:
                # dense allocations are fully written, including singleton tail rows.
                for group in range(GROUP_SIZE):
                    head = i_h + group
                    p_A = A + ((bos + chunk_start) * HV + head) * BT + o_i
                    tl.store(p_A, tl.full([BT], 0, tl.float32).to(A.dtype.element_ty))


def chunk_scaled_dot_kkt_fwd_verifier(
    k,
    g=None,
    beta=None,
    cu_seqlens=None,
    chunk_size=64,
    output_dtype=torch.float32,
    chunk_indices=None,
    use_graph=False,
) -> tuple[bool, str | None]:
    from fla.utils import IS_NPU
    if not IS_NPU:
        return False, "not running on NPU"
    if k.device.type != "npu":
        return False, "input device is not NPU"
    tensors = (k, beta) if g is None else (k, g, beta)
    if all(t.dtype in (torch.float32, torch.float16, torch.bfloat16) for t in tensors):
        return True, None
    return False, "unsupported dtype for NPU chunk_scaled_dot_kkt_fwd"


@register(chunk_scaled_dot_kkt_fwd, backend=TritonAscendBackend, verifier=chunk_scaled_dot_kkt_fwd_verifier)
@input_guard
def chunk_scaled_dot_kkt_fwd_npu(
    k: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.float32,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> torch.Tensor:
    r"""
    Compute beta * K * K^T.

    Args:
        k (torch.Tensor):
            The key tensor of shape `[B, T, H, K]` where `H` is the number of query/key heads.
        g (torch.Tensor, Optional):
            The cumulative sum of the gate tensor of shape `[B, T, HV]`. Default: `None`.
        beta (torch.Tensor):
            The beta tensor of shape `[B, T, HV]` where `HV` is the number of value/output heads.
        cu_seqlens (torch.LongTensor, Optional):
            The cumulative sequence lengths of the input tensor. Default: `None`.
        chunk_size (int, Optional):
            The chunk size. Default: 64.
        output_dtype (torch.dtype, Optional):
            The dtype of the output tensor. Default: `torch.float32`.
        chunk_indices (torch.LongTensor, Optional):
            The chunk indices of the input tensor. Default: `None`.

    Returns:
        A (torch.Tensor):
            beta * K * K^T of shape `[B, T, HV, BT]` where `BT` is the chunk size.
            For GVA, H < HV and HV % H == 0. For standard attention, H == HV.
    """
    B, T, H, K, HV = *k.shape, beta.shape[2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    dense_bf16 = is_ascend_950 and k.dtype == torch.bfloat16 and BT == 64 and K == 128 and cu_seqlens is None
    grouped = is_ascend_950 and k.dtype == torch.bfloat16 and BT == 64 and K == 128 and 1 < HV // H <= 4
    # small dense inputs do not amortize gate transposes; large ungrouped inputs need contiguous DMA.
    native_gates = grouped or (dense_bf16 and H == HV and B * T * HV <= 32768)
    if dense_bf16:
        A = torch.empty(B, T, HV, BT, device=k.device, dtype=output_dtype)
    else:
        # packed capacity beyond the final sequence can remain unused by all tasks.
        A = torch.zeros(B, T, HV, BT, device=k.device, dtype=output_dtype)
    BK = _get_fwd_bk(BT=BT, K=K)

    num_core = get_npu_properties()['num_aicore']
    group_size = HV // H if grouped else 1
    g_arg = g if native_gates or g is None else torch.permute(g, (2, 0, 1)).contiguous()
    beta_arg = beta if native_gates else torch.permute(beta, (2, 0, 1)).contiguous()
    chunk_scaled_dot_kkt_fwd_kernel[(num_core,)](
        k=k,
        g=g_arg,
        beta=beta_arg,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        task_num=NT * B * (HV // group_size),
        num_core=num_core,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BK=BK,
        MASK_DMA=use_graph or need_dma_mask(T, BT, K, BK, K, BK, cu_seqlens is not None, cu_seqlens),
        GROUP_SIZE=group_size,
        G_T_CONTIG=not native_gates,
        USE_GRAPH=use_graph,
    )
    return A
