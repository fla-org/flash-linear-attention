# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Forward WY-representation kernels adapted for triton-ascend on Ascend NPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.backends import TritonAscendBackend, register
from fla.ops.common.backends.triton_ascend.chunk_delta_h import (
    add_token_rows,
    chunk_token_rows,
    mload,
    mstore,
    need_dma_mask,
)
from fla.ops.gated_delta_rule.chunk_fwd_wy import chunk_gated_delta_rule_fwd_wy
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.index import ensure_cu_seqlens_cpu, partition_chunk_indices_full_tail
from fla.ops.utils.op import exp2
from fla.ops.utils.triton_ascend.addressing import load_chunk_indices
from fla.utils import (
    ascend_compile_kwargs,
    ascend_disable_dynamiccv,
    get_multiprocessor_count,
    input_guard,
    is_ascend_950,
)
from fla.utils.ascend_ub_manager import (
    ASCEND_MAX_GRID_DIM,
    compute_row_tile_block_size,
    get_npu_properties,
    max_grid_axis_chunks,
)

SAFETY_MARGIN = 0.75
FALLBACK_TILE = 8
FWD_WY_MEM_MULT = 3.5
MAX_TILE_FWD = 128
PREFERRED_TILE = 64


@triton.jit(do_not_specialize=['T'])
def prepare_gate_beta_fwd_kernel(
    g,
    beta,
    g_out,
    beta_out,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
):
    nt = tl.cdiv(T, BT)
    nh: tl.constexpr = tl.cdiv(H, BH)
    i_core = tl.cast(tl.program_id(0), tl.int64)
    for i_task in tl.range(i_core, B * nt * nh, tl.num_programs(0)):
        i_b = i_task // (nt * nh)
        i_t = (i_task // nh) % nt
        i_h = i_task % nh
        o_t = i_t * BT + tl.arange(0, BT)
        o_h = i_h * BH + tl.arange(0, BH)
        o_in = (i_b * T + o_t[:, None]) * H + o_h[None, :]
        m_in = (o_t[:, None] < T) & (o_h[None, :] < H)
        b_g = tl.load(g + o_in, m_in, other=0)
        b_beta = tl.load(beta + o_in, m_in, other=0)
        o_out = (i_b * H + o_h[:, None]) * T + o_t[None, :]
        m_out = (o_h[:, None] < H) & (o_t[None, :] < T)
        tl.store(g_out + o_out, tl.trans(b_g), m_out)
        tl.store(beta_out + o_out, tl.trans(b_beta), m_out)


def prepare_gate_input(g: torch.Tensor | None, HV: int) -> tuple[torch.Tensor | None, bool]:
    if g is None or HV == 1:
        return g, False
    return g.transpose(1, 2).contiguous(), True


def prepare_beta_input(beta: torch.Tensor, HV: int) -> tuple[torch.Tensor, bool]:
    if HV == 1:
        return beta, False
    return beta.transpose(1, 2).contiguous(), True


def allocate_time_buffer(B: int, T: int, HV: int, *, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, bool]:
    if HV == 1:
        return torch.empty(B, T, HV, dtype=dtype, device=device), False
    return torch.empty(B, HV, T, dtype=dtype, device=device), True


def get_wy_block_size(BT: int, dim: int, mem_mult: float, max_tile: int) -> int:
    return compute_row_tile_block_size(
        row_dim=BT,
        fixed_dim=dim,
        memory_multiplier=mem_mult,
        tiling_row=False,
        safety_margin=SAFETY_MARGIN,
        fallback=FALLBACK_TILE,
        min_block=8,
        max_block=min(max_tile, triton.next_power_of_2(dim)),
    )


def get_fwd_block_sizes(dim: int) -> list[int]:
    cap = min(MAX_TILE_FWD, triton.next_power_of_2(dim))
    return [b for b in (PREFERRED_TILE, MAX_TILE_FWD, 32, 16, FALLBACK_TILE) if b <= cap] or [FALLBACK_TILE]


@triton.jit
def get_gate_base(g, bos, i_b, i_h, T_seq, HV, IS_VARLEN: tl.constexpr):
    if IS_VARLEN:
        return g + bos + i_h * T_seq
    return g + tl.cast(i_b, tl.int64) * HV * T_seq + i_h * T_seq


@triton.jit
def get_row_ptr(base, row_base, rows, CONTIG: tl.constexpr, HV: tl.constexpr, SPLIT: tl.constexpr):
    if CONTIG:
        return add_token_rows(base, row_base, rows, 1, SPLIT)
    return add_token_rows(base, row_base, rows, HV, SPLIT)


def launch_wy_kernel(
    kernel, *, NT: int, bh_total: int, kernel_kwargs: dict, compile_kwargs: dict | None = None,
) -> None:
    max_nt = max_grid_axis_chunks(NT, bh_total, max_grid=ASCEND_MAX_GRID_DIM)
    chunk_indices = kernel_kwargs.get('chunk_indices')
    cu_seqlens = kernel_kwargs.get('cu_seqlens')
    launch_opts = compile_kwargs or {}
    for nt_off in range(0, NT, max_nt):
        nt_len = min(max_nt, NT - nt_off)
        if cu_seqlens is not None and chunk_indices is not None and not kernel_kwargs.get('USE_GRAPH', False):
            kernel_kwargs['chunk_indices'] = chunk_indices[nt_off:nt_off + nt_len]
            kernel_kwargs['NT_OFFSET'] = 0
        else:
            kernel_kwargs['NT_OFFSET'] = nt_off
        max_bh = max_grid_axis_chunks(bh_total, nt_len, max_grid=ASCEND_MAX_GRID_DIM)
        for bh_off in range(0, bh_total, max_bh):
            bh_len = min(max_bh, bh_total - bh_off)
            kernel_kwargs['BH_OFFSET'] = bh_off
            kernel[(nt_len, bh_len)](**launch_opts, **kernel_kwargs)


def launch_wy_core_grid(
    kernel, *, task_num: int, kernel_kwargs: dict, disable_dynamic_cv_pipeline: bool = False,
    compile_kwargs: dict | None = None,
) -> None:
    num_core = min(get_npu_properties()['num_aicore'], max(1, task_num))
    launch_kwargs = ascend_compile_kwargs()
    if disable_dynamic_cv_pipeline:
        launch_kwargs.update(ascend_disable_dynamiccv())
    launch_kwargs.update(compile_kwargs or {})
    kernel[(num_core,)](task_num=task_num, num_core=num_core, **launch_kwargs, **kernel_kwargs)


def get_varlen_chunk_passes(cu_seqlens, chunk_indices, chunk_size):
    if torch.npu.is_current_stream_capturing():
        return [(chunk_indices, True)]
    cu_seqlens_cpu = ensure_cu_seqlens_cpu(cu_seqlens)
    full, tail = partition_chunk_indices_full_tail(chunk_indices, cu_seqlens_cpu, chunk_size)
    return [(indices, is_tail) for indices, is_tail in ((full, False), (tail, True)) if indices is not None]


def launch_wy_core_full_tail(
    kernel, *, task_num: int, kernel_kwargs: dict, feature_mask: bool, disable_dynamic_cv_pipeline: bool = False,
    compile_kwargs: dict | None = None,
) -> None:
    cu_seqlens = kernel_kwargs.get('cu_seqlens')
    if cu_seqlens is None or kernel_kwargs.get('USE_GRAPH', False) or torch.npu.is_current_stream_capturing():
        launch_wy_core_grid(
            kernel, task_num=task_num, kernel_kwargs=kernel_kwargs,
            disable_dynamic_cv_pipeline=disable_dynamic_cv_pipeline, compile_kwargs=compile_kwargs,
        )
        return
    for chunk_indices, is_tail in get_varlen_chunk_passes(
        cu_seqlens, kernel_kwargs['chunk_indices'], kernel_kwargs['BT'],
    ):
        pass_task_num = len(chunk_indices) * kernel_kwargs['B'] * kernel_kwargs['HV']
        kwargs = {
            **kernel_kwargs,
            'chunk_indices': chunk_indices,
            'MASK_DMA': feature_mask or is_tail,
        }
        if 'MASK_T' in kwargs:
            kwargs['MASK_T'] = is_tail
        launch_wy_core_grid(
            kernel, task_num=pass_task_num, kernel_kwargs=kwargs,
            disable_dynamic_cv_pipeline=disable_dynamic_cv_pipeline, compile_kwargs=compile_kwargs,
        )


def launch_wy_kernel_full_tail(
    kernel, *, NT: int, bh_total: int, kernel_kwargs: dict, feature_mask: bool = False,
    compile_kwargs: dict | None = None,
) -> None:
    cu_seqlens = kernel_kwargs.get('cu_seqlens')
    if cu_seqlens is None or kernel_kwargs.get('USE_GRAPH', False) or torch.npu.is_current_stream_capturing():
        launch_wy_kernel(
            kernel,
            NT=NT,
            bh_total=bh_total,
            kernel_kwargs=kernel_kwargs,
            compile_kwargs=compile_kwargs,
        )
        return
    for chunk_indices, is_tail in get_varlen_chunk_passes(
        cu_seqlens, kernel_kwargs['chunk_indices'], kernel_kwargs['BT'],
    ):
        kwargs = {**kernel_kwargs, 'chunk_indices': chunk_indices}
        if 'MASK_DMA' in kwargs:
            kwargs['MASK_DMA'] = feature_mask or is_tail
        if 'MASK_T' in kwargs:
            kwargs['MASK_T'] = is_tail
        launch_wy_kernel(
            kernel,
            NT=len(chunk_indices),
            bh_total=bh_total,
            kernel_kwargs=kwargs,
            compile_kwargs=compile_kwargs,
        )


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_G': lambda args: args['g'] is not None,
})
@triton.jit(do_not_specialize=['T', 'B', 'task_num', 'num_core'])
def chunk_gated_delta_rule_fwd_kernel_wy_npu(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    T,
    B,
    task_num,
    num_core,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_G: tl.constexpr,
    G_T_CONTIG: tl.constexpr,
    BETA_T_CONTIG: tl.constexpr,
    MASK_DMA: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    T_seq = T
    core_id = tl.program_id(0)
    for task_id in tl.range(core_id, task_num, num_core):
        i_t_o = task_id // (B * HV)
        i_bh = task_id % (B * HV)
        i_b, i_h = i_bh // HV, i_bh % HV
        is_valid = True
        if IS_VARLEN:
            if USE_GRAPH:
                i_n, i_t = load_chunk_indices(chunk_indices, i_t_o)
                is_valid = i_n >= 0
            else:
                i_n, i_t = tl.load(chunk_indices + i_t_o * 2).to(tl.int32), tl.load(
                    chunk_indices + i_t_o * 2 + 1
                ).to(tl.int32)
        if is_valid:
            if IS_VARLEN:
                bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
                    cu_seqlens + i_n + 1
                ).to(tl.int64)
                T = (eos - bos).to(tl.int32)
            else:
                i_t = i_t_o
                bos = tl.cast(i_b, tl.int64) * T_seq

            k_ptr = k + (bos * H + i_h // (HV // H)) * K
            v_ptr = v + (bos * HV + i_h) * V
            u_ptr = u + (bos * HV + i_h) * V
            w_ptr = w + (bos * HV + i_h) * K
            if BETA_T_CONTIG:
                beta_ptr = get_gate_base(beta, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
            else:
                beta_ptr = beta + bos * HV + i_h
            if not MASK_DMA:
                row_base, o_t, m_t = chunk_token_rows(i_t, T, BT)
            else:
                row_base = tl.cast(0, tl.int64)
                o_t = tl.cast(i_t, tl.int64) * BT + tl.arange(0, BT)
                m_t = (o_t >= 0) & (o_t < T)
            p_b = get_row_ptr(beta_ptr, row_base, o_t, BETA_T_CONTIG, HV, not MASK_DMA)
            b_b = mload(p_b, m_t, MASK_DMA)
            o_i = tl.arange(0, BT)
            m_p_A = m_t[:, None]
            p_A = add_token_rows(
                A + (bos * HV + i_h) * BT, row_base, o_t[:, None], HV * BT, not MASK_DMA,
            ) + o_i[None, :]
            b_A = mload(p_A, m_p_A, MASK_DMA)
            if USE_G:
                if G_T_CONTIG:
                    g_ptr = get_gate_base(g, bos, i_b, i_h, T_seq, HV, IS_VARLEN)
                else:
                    g_ptr = g + bos * HV + i_h
                p_g = get_row_ptr(g_ptr, row_base, o_t, G_T_CONTIG, HV, not MASK_DMA)
                b_g = exp2(mload(p_g, m_t, MASK_DMA).to(tl.float32))
            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_v = (o_v >= 0) & (o_v < V)
                m_p_v = m_t[:, None] & m_v[None, :]
                p_v = add_token_rows(v_ptr, row_base, o_t[:, None], HV * V, not MASK_DMA) + o_v[None, :]
                p_u = add_token_rows(u_ptr, row_base, o_t[:, None], HV * V, not MASK_DMA) + o_v[None, :]
                b_v = mload(p_v, m_p_v, MASK_DMA)
                b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
                b_u = tl.dot(b_A, b_vb, allow_tf32=False)
                mstore(p_u, b_u.to(p_u.dtype.element_ty), m_p_v, MASK_DMA)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = (o_k >= 0) & (o_k < K)
                m_p_k = m_t[:, None] & m_k[None, :]
                p_k = add_token_rows(k_ptr, row_base, o_t[:, None], H * K, not MASK_DMA) + o_k[None, :]
                p_w = add_token_rows(w_ptr, row_base, o_t[:, None], HV * K, not MASK_DMA) + o_k[None, :]
                b_k = mload(p_k, m_p_k, MASK_DMA)
                b_kb = b_k * b_b[:, None]
                if USE_G:
                    b_kb = b_kb * b_g[:, None]
                b_w = tl.dot(b_A, b_kb.to(b_k.dtype), allow_tf32=False)
                mstore(p_w, b_w.to(p_w.dtype.element_ty), m_p_k, MASK_DMA)


def chunk_gated_delta_rule_fwd_wy_verifier(
    k,
    v,
    beta,
    A,
    g=None,
    cu_seqlens=None,
    chunk_indices=None,
    use_graph=False,
) -> tuple[bool, str | None]:
    from fla.utils import IS_NPU
    if not IS_NPU:
        return False, 'not running on NPU'
    if k.device.type != 'npu':
        return False, 'input device is not NPU'
    if all(t.dtype in (torch.float32, torch.float16, torch.bfloat16)
           for t in (k, v, beta, A)):
        return True, None
    return False, 'unsupported dtype for NPU chunk_gated_delta_rule_fwd_wy'


@register(chunk_gated_delta_rule_fwd_wy, backend=TritonAscendBackend, verifier=chunk_gated_delta_rule_fwd_wy_verifier)
@input_guard
def chunk_gated_delta_rule_fwd_wy_npu(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = A.shape[-1]

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    # Minimize V/K slab iterations under independent UB budgets for u- and w-slabs.
    max_bk = get_wy_block_size(BT, K, FWD_WY_MEM_MULT, MAX_TILE_FWD)
    max_bv = get_wy_block_size(BT, V, FWD_WY_MEM_MULT, MAX_TILE_FWD)
    # Dividing tiles keep the kernel on static DMA. A partial last slab masks every load.
    k_tiles = [b for b in get_fwd_block_sizes(K) if b <= max_bk and K % b == 0]
    v_tiles = [b for b in get_fwd_block_sizes(V) if b <= max_bv and V % b == 0]
    if not k_tiles:
        k_tiles = [b for b in get_fwd_block_sizes(K) if b <= max_bk]
    if not v_tiles:
        v_tiles = [b for b in get_fwd_block_sizes(V) if b <= max_bv]
    # Slab counts decrease independently with tile width; the tie-break also prefers wider tiles.
    if k_tiles and v_tiles:
        BK, BV = max(k_tiles), max(v_tiles)
    else:
        BK = max(8, min(max_bk, triton.next_power_of_2(K)))
        BV = max(8, min(max_bv, triton.next_power_of_2(V)))

    u = (torch.zeros_like if use_graph else torch.empty_like)(v)
    w = (k.new_zeros if use_graph else k.new_empty)(B, T, HV, K)
    # On 950, strided gates can overflow UB with BF16 inputs when both tiles are 128 wide.
    wide_bf16 = g is not None and k.dtype == torch.bfloat16 and BK == BV == MAX_TILE_FWD
    if is_ascend_950 and B == 1 and T <= 2048 and cu_seqlens is None and not wide_bf16:
        # Short sequences do not amortize separate gate and beta transposes.
        beta_t_contig, g_t_contig = False, False
    elif (
        is_ascend_950
        and k.dtype == torch.bfloat16
        and BT == 64
        and K == V == 128
        and cu_seqlens is None
        and T % BT == 0
        and HV > 1
        and 262144 <= B * T * HV <= 1048576
        and g is not None
        and g.dtype in (torch.float32, torch.bfloat16)
        and beta.dtype in (torch.float32, torch.bfloat16)
    ):
        # vendor transposes remain faster outside this mid-sized layout regime.
        g_out = g.new_empty(B, HV, T)
        beta_out = beta.new_empty(B, HV, T)
        gate_bt, gate_bh = 64, 16
        num_core = min(get_multiprocessor_count(g.device.index), B * triton.cdiv(T, gate_bt) * triton.cdiv(HV, gate_bh))
        prepare_gate_beta_fwd_kernel[(num_core,)](
            g=g,
            beta=beta,
            g_out=g_out,
            beta_out=beta_out,
            T=T,
            B=B,
            H=HV,
            BT=gate_bt,
            BH=gate_bh,
            **ascend_compile_kwargs(),
        )
        g, beta = g_out, beta_out
        beta_t_contig, g_t_contig = True, True
    else:
        beta, beta_t_contig = prepare_beta_input(beta, HV)
        g, g_t_contig = prepare_gate_input(g, HV)

    launch_wy_core_grid(
        chunk_gated_delta_rule_fwd_kernel_wy_npu,
        task_num=NT * B * HV,
        kernel_kwargs=dict(
            k=k,
            v=v,
            beta=beta,
            w=w,
            u=u,
            A=A,
            g=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            B=B,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BK=BK,
            BV=BV,
            G_T_CONTIG=g_t_contig,
            BETA_T_CONTIG=beta_t_contig,
            USE_GRAPH=use_graph,
            MASK_DMA=use_graph or need_dma_mask(T, BT, K, BK, V, BV, cu_seqlens is not None, cu_seqlens),
        ),
    )
    return w, u
