"""Forward-only Moore Threads MUSA (MP31 / MTT S5000) Routed Sparse Attention kernels.

Includes:
  1. Zero-copy per-clip GPU workspace (`_ClipSparseWorkspaceMusa`) + batched MATE
     `flash_attn_varlen_func` cached target backend (`fast_target_sparse_attention_musa`).
  2. 100% GPU-vectorized Step-0 block-sparse fine attention (`fast_step0_fine_attention_musa`)
     with zero Python loops over blocks.
  3. TileLang-MUSA Warp-Specialized Hardware-TME forward kernel (`_get_sparse_fwd_ws_kernel`,
     56 KiB SMEM, 3 CTAs/MP) for 64x64 block-sparse attention on MP31.
"""

from functools import lru_cache
import weakref

import torch

from phystory.attention.sparse_routing import (
    fine_attention_reference,
    gated_merge_reference,
    weighted_pool_qkv_reference,
)
from .backend_policy import mate_available


def _get_mate():
    import mate
    return mate


@lru_cache(maxsize=1)
def _get_sparse_fwd_ws_kernel(head_dim: int = 128, block_m: int = 64, block_n: int = 64):
    """Forward-only 56 KiB Manual WS-TME TileLang-MUSA block-sparse attention kernel."""
    import tilelang
    import tilelang.language as T

    scale_log2 = (head_dim ** -0.5) * 1.4426950408889634
    prod_th = 128
    cons_th = 256
    threads = prod_th + cons_th

    cfg = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
    }
    flags = [
        "-fmusa-flush-denormals-to-zero",
        "-fno-signed-zeros",
        "-fno-strict-aliasing",
        "-mllvm", "-misched=mtgpu-max-ilp",
        "-mllvm", "-mtgpu-tiny-offset-hint=1",
        "-mllvm", "-misched-recompute-slotindex=1",
        "-mllvm", "-mtgpu-if-convert=1",
        "-mllvm", "-mtgpu-combine-fop-instr=1",
    ]

    @tilelang.jit(out_idx=[], pass_configs=cfg, compile_flags=flags)
    def _factory():
        BH = T.dynamic("BH")
        B = T.dynamic("B")
        N = T.dynamic("N")
        NNZ = T.dynamic("NNZ")
        NT = T.dynamic("NT")

        @T.prim_func
        def sparse_fwd_ws_mp31(
            Q: T.Tensor([BH, N, block_m, head_dim], "bfloat16"),
            K: T.Tensor([BH, N, block_n, head_dim], "bfloat16"),
            V: T.Tensor([BH, N, block_n, head_dim], "bfloat16"),
            ValidLo: T.Tensor([B, N], "int32"),
            ValidHi: T.Tensor([B, N], "int32"),
            RowPtr: T.Tensor([BH * N + 1], "int32"),
            RowIdx: T.Tensor([NNZ], "int32"),
            RowOrder: T.Tensor([NT], "int32"),
            Out: T.Tensor([BH, N, block_m, head_dim], "bfloat16"),
            num_heads: T.int32,
        ):
            with T.Kernel(NT, threads=threads) as (t_id,):
                row_id = RowOrder[t_id]
                bh = T.alloc_var(T.int32)
                qb = T.alloc_var(T.int32)
                b_idx = T.alloc_var(T.int32)
                bh = T.truncdiv(row_id, N)
                qb = T.truncmod(row_id, N)
                b_idx = T.truncdiv(bh, num_heads)
                r0 = RowPtr[row_id]
                r1 = RowPtr[row_id + 1]
                num_k = r1 - r0

                Q_s = T.alloc_shared([block_m, head_dim], "bfloat16")
                K_s = T.alloc_shared([block_n, head_dim], "bfloat16")
                V_s = T.alloc_shared([block_n, head_dim], "bfloat16")
                P_s = T.alloc_shared([block_m, block_n], "bfloat16")

                bar_p_end = T.alloc_barrier(arrive_count=prod_th)
                bar_c_p_wr = T.alloc_barrier(arrive_count=cons_th)
                bar_c_p_rd = T.alloc_barrier(arrive_count=cons_th)
                bar_q_r = T.alloc_barrier(arrive_count=prod_th)
                bar_k_r = T.alloc_barrier(arrive_count=prod_th)
                bar_v_r = T.alloc_barrier(arrive_count=prod_th)
                bar_k_f = T.alloc_barrier(arrive_count=cons_th)
                bar_v_f = T.alloc_barrier(arrive_count=cons_th)
                T.sync_threads()

                tid = T.get_thread_binding()
                if tid < prod_th:
                    if num_k > 0:
                        ph = T.alloc_var(T.int32)
                        ph = 0
                        T.copy(Q[bh, qb, 0:block_m, 0:head_dim], Q_s, barrier=bar_q_r)
                        T.barrier_arrive(bar_q_r)
                        for step in T.serial(num_k):
                            kb_raw = RowIdx[r0 + step]
                            kb = T.if_then_else(kb_raw >= N, kb_raw - N, kb_raw)
                            T.barrier_wait(bar_k_f, ph ^ 1)
                            T.copy(K[bh, kb, 0:block_n, 0:head_dim], K_s, barrier=bar_k_r)
                            T.barrier_arrive(bar_k_r)
                            T.barrier_wait(bar_v_f, ph ^ 1)
                            T.copy(V[bh, kb, 0:block_n, 0:head_dim], V_s, barrier=bar_v_r)
                            T.barrier_arrive(bar_v_r)
                            T.barrier_arrive(bar_p_end)
                            T.barrier_wait(bar_p_end, ph)
                            ph = ph ^ 1
                else:
                    acc_o = T.alloc_fragment([block_m, head_dim], "float32")
                    acc_s = T.alloc_fragment([block_m, block_n], "float32")
                    p_bf = T.alloc_fragment([block_m, block_n], "bfloat16")
                    m_i = T.alloc_fragment([block_m], "float32")
                    m_prev = T.alloc_fragment([block_m], "float32")
                    m_tile = T.alloc_fragment([block_m], "float32")
                    l_i = T.alloc_fragment([block_m], "float32")
                    l_tile = T.alloc_fragment([block_m], "float32")
                    o_scale = T.alloc_fragment([block_m], "float32")
                    T.clear(acc_o)
                    T.fill(m_i, -1.0e20)
                    T.fill(l_i, 0.0)

                    if num_k > 0:
                        T.barrier_wait(bar_q_r, 0)
                        ph = T.alloc_var(T.int32)
                        ph = 0
                        for step in T.serial(num_k):
                            kb_raw = RowIdx[r0 + step]
                            T.barrier_wait(bar_k_r, ph)
                            T.gemm(
                                Q_s, K_s, acc_s,
                                clear_accum=True, transpose_B=True, wg_wait=-1,
                                policy=T.GemmWarpPolicy.FullRow,
                            )
                            T.wait_wgmma(0)
                            T.barrier_arrive(bar_k_f)

                            if kb_raw >= N:
                                kb_m = kb_raw - N
                                km_lo = ValidLo[b_idx, kb_m]
                                km_hi = ValidHi[b_idx, kb_m]
                                for i, j in T.Parallel(block_m, block_n):
                                    w = T.if_then_else(j < 32, km_lo, km_hi)
                                    acc_s[i, j] = T.if_then_else(
                                        ((w >> (j & 31)) & 1) != 0, acc_s[i, j], -1.0e30
                                    )

                            T.copy(m_i, m_prev)
                            T.reduce_max(acc_s, m_tile, dim=1, clear=True)
                            for i in T.Parallel(block_m):
                                m_i[i] = T.max(m_prev[i], m_tile[i] * scale_log2)
                                o_scale[i] = T.exp2(m_prev[i] - m_i[i])
                            for i, d in T.Parallel(block_m, head_dim):
                                acc_o[i, d] *= o_scale[i]
                            for i, j in T.Parallel(block_m, block_n):
                                acc_s[i, j] = T.exp2(acc_s[i, j] * scale_log2 - m_i[i])
                            T.reduce_sum(acc_s, l_tile, dim=1, clear=True)
                            for i in T.Parallel(block_m):
                                l_i[i] = l_i[i] * o_scale[i] + l_tile[i]

                            T.copy(acc_s, p_bf)
                            T.barrier_wait(bar_c_p_rd, ph ^ 1)
                            for i, j in T.Parallel(block_m, block_n):
                                P_s[i, j] = p_bf[i, j]
                            T.lma_wait()
                            T.barrier_arrive(bar_c_p_wr)
                            T.barrier_wait(bar_c_p_wr, ph)

                            T.barrier_wait(bar_v_r, ph)
                            T.gemm(
                                P_s, V_s, acc_o,
                                clear_accum=False, wg_wait=-1,
                                policy=T.GemmWarpPolicy.FullRow,
                            )
                            T.wait_wgmma(0)
                            T.barrier_arrive(bar_v_f)
                            T.barrier_arrive(bar_c_p_rd)
                            ph = ph ^ 1

                    qm_lo = ValidLo[b_idx, qb]
                    qm_hi = ValidHi[b_idx, qb]
                    for i, d in T.Parallel(block_m, head_dim):
                        qw = T.if_then_else(i < 32, qm_lo, qm_hi)
                        qv = ((qw >> (i & 31)) & 1) != 0
                        acc_o[i, d] = T.if_then_else(qv and (l_i[i] > 0.0), acc_o[i, d] / l_i[i], 0.0)
                    T.copy(acc_o, Q_s)
                    T.lma_wait()
                    T.barrier_arrive(bar_c_p_wr)
                    T.barrier_wait(bar_c_p_wr, num_k & 1)
                    T.copy(Q_s, Out[bh, qb, 0:block_m, 0:head_dim])

        return sparse_fwd_ws_mp31

    return _factory()


class _ClipSparseWorkspaceMusa:
    """Per-clip pre-allocated MUSA GPU workspace attached to SparseMemoryPayload."""

    def __init__(self, memory, targets: int, valid_target: torch.Tensor, selected_mask: torch.Tensor):
        batch, heads, memories, tokens, dim = memory.key.shape
        logical = memories + targets
        device = memory.key.device
        dtype = memory.key.dtype

        self.batch = batch
        self.heads = heads
        self.memories = memories
        self.targets = targets
        self.logical = logical
        self.tokens = tokens
        self.dim = dim

        self.k_buf = torch.empty((batch, heads, logical, tokens, dim), dtype=dtype, device=device)
        self.v_buf = torch.empty((batch, heads, logical, tokens, dim), dtype=dtype, device=device)
        self.k_buf[:, :, :memories].copy_(memory.key)
        self.v_buf[:, :, :memories].copy_(memory.value)

        self.valid_buf = torch.empty((batch, logical, tokens), dtype=torch.bool, device=device)
        self.valid_buf[:, :memories].copy_(memory.valid)
        self.valid_buf[:, memories:logical].copy_(valid_target)
        self.cube_valid = self.valid_buf.any(dim=-1)

        self.coarse_k = torch.empty((batch, heads, logical, dim), dtype=dtype, device=device)
        self.coarse_v = torch.empty((batch, heads, logical, dim), dtype=dtype, device=device)
        self.coarse_k[:, :, :memories].copy_(memory.coarse_key)
        self.coarse_v[:, :, :memories].copy_(memory.coarse_value)
        self.route_plan = self._build_target_varlen_plan(selected_mask)

    @torch.no_grad()
    def _build_target_varlen_plan(self, selected: torch.Tensor) -> dict:
        device = selected.device
        B, H, T_q, L = selected.shape
        T = self.tokens
        BH = B * H

        q_blk_valid = self.cube_valid[:, self.memories : self.logical]
        k_blk_valid = self.cube_valid
        sel_bh = (selected & q_blk_valid[:, None, :, None] & k_blk_valid[:, None, None, :]).reshape(BH, T_q, L)
        active_pairs = torch.nonzero(sel_bh.any(dim=-1), as_tuple=False)
        if active_pairs.numel() == 0:
            return {"empty": True}

        act_bh = active_pairs[:, 0]
        act_qb = active_pairs[:, 1]
        act_b = torch.div(act_bh, H, rounding_mode="floor")
        t_arange = torch.arange(T, device=device, dtype=torch.int64)

        q_tok_mask = self.valid_buf[act_b, self.memories + act_qb]
        q_len_per_seq = q_tok_mask.sum(dim=-1, dtype=torch.int32)
        q_idx = ((act_bh * T_q + act_qb) * T).unsqueeze(1) + t_arange.unsqueeze(0)
        q_idx = q_idx[q_tok_mask].contiguous()

        nz_seq_kb = torch.nonzero(sel_bh[act_bh, act_qb], as_tuple=False)
        pair_seq, pair_kb = nz_seq_kb[:, 0], nz_seq_kb[:, 1]
        pair_bh, pair_b = act_bh[pair_seq], act_b[pair_seq]

        k_tok_mask = self.valid_buf[pair_b, pair_kb]
        k_idx = ((pair_bh * L + pair_kb) * T).unsqueeze(1) + t_arange.unsqueeze(0)
        k_idx = k_idx[k_tok_mask].contiguous()

        k_len_per_seq = torch.zeros((act_bh.shape[0],), device=device, dtype=torch.int32)
        k_len_per_seq.scatter_add_(0, pair_seq, k_tok_mask.sum(dim=-1, dtype=torch.int32))

        cu_q = torch.zeros((act_bh.shape[0] + 1,), device=device, dtype=torch.int32)
        cu_k = torch.zeros((act_bh.shape[0] + 1,), device=device, dtype=torch.int32)
        torch.cumsum(q_len_per_seq, dim=0, out=cu_q[1:])
        torch.cumsum(k_len_per_seq, dim=0, out=cu_k[1:])

        return {
            "empty": False,
            "q_idx": q_idx,
            "k_idx": k_idx,
            "cu_q": cu_q,
            "cu_k": cu_k,
            "max_q": int(q_len_per_seq.max().item()),
            "max_k": int(k_len_per_seq.max().item()),
            "total_q_slots": BH * T_q * T,
        }


_MUSA_WORKSPACES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@torch.no_grad()
def fast_target_sparse_attention_musa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    memory,
    *,
    gate_logits: torch.Tensor,
    pool_logits: torch.Tensor,
    selected_mask: torch.Tensor,
) -> torch.Tensor:
    """Zero-copy cached target-only Routed Sparse attention via MATE varlen on MTT S5000."""
    B, H, T_q, T, D = q.shape
    memories = int(memory.key.shape[2])
    logical = memories + T_q

    ws = _MUSA_WORKSPACES.get(memory)
    if ws is None or ws.targets != T_q or ws.memories != memories:
        ws = _ClipSparseWorkspaceMusa(memory, T_q, valid, selected_mask)
        _MUSA_WORKSPACES[memory] = ws

    qc, kc, vc = weighted_pool_qkv_reference(q, k, v, pool_logits, valid)
    ws.coarse_k[:, :, memories:logical].copy_(kc)
    ws.coarse_v[:, :, memories:logical].copy_(vc)

    scale = D ** -0.5
    c_scores = torch.matmul(qc, ws.coarse_k.transpose(-1, -2)).float() * scale
    vis_h = (ws.cube_valid[:, memories:logical, None] & ws.cube_valid[:, None, :])[:, None, :, :]
    has_any = vis_h.any(dim=-1, keepdim=True)
    safe = torch.where(has_any, c_scores.masked_fill(~vis_h, float("-inf")), torch.zeros_like(c_scores))
    probs = safe.softmax(dim=-1).masked_fill(~vis_h, 0.0)
    coarse = torch.matmul(probs.to(vc.dtype), ws.coarse_v).to(q.dtype)

    ws.k_buf[:, :, memories:logical].copy_(k)
    ws.v_buf[:, :, memories:logical].copy_(v)

    plan = ws.route_plan
    if plan["empty"]:
        fine = torch.zeros_like(q)
    else:
        BH = B * H
        q_packed = q.reshape(BH * T_q * T, D).index_select(0, plan["q_idx"]).unsqueeze(1).contiguous()
        k_packed = ws.k_buf.reshape(BH * logical * T, D).index_select(0, plan["k_idx"]).unsqueeze(1).contiguous()
        v_packed = ws.v_buf.reshape(BH * logical * T, D).index_select(0, plan["k_idx"]).unsqueeze(1).contiguous()

        mate = _get_mate()
        out_packed = mate.flash_attn_varlen_func(
            q_packed,
            k_packed,
            v_packed,
            cu_seqlens_q=plan["cu_q"],
            cu_seqlens_k=plan["cu_k"],
            max_seqlen_q=plan["max_q"],
            max_seqlen_k=plan["max_k"],
            softmax_scale=scale,
            causal=False,
        )
        if isinstance(out_packed, tuple):
            out_packed = out_packed[0]
        out_flat = torch.zeros((plan["total_q_slots"], D), device=q.device, dtype=q.dtype)
        out_flat.index_copy_(0, plan["q_idx"], out_packed.squeeze(1).to(q.dtype))
        fine = out_flat.reshape(B, H, T_q, T, D)

    return gated_merge_reference(fine, coarse, gate_logits, valid)


@torch.no_grad()
def fast_step0_fine_attention_musa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    block_types: torch.Tensor,
    selected: torch.Tensor,
    *,
    head_chunk: int = 6,
) -> torch.Tensor:
    """GPU-vectorized MATE varlen block-sparse fine attention for Step 0 on MTT S5000."""
    B, H, N, T, D = q.shape
    device, dtype = q.device, q.dtype
    scale = D ** -0.5

    forbidden = (block_types[:, :, None] == 0) & (block_types[:, None, :] == 1)
    cube_valid = valid.any(dim=-1)
    sel = selected.detach() & ~forbidden[:, None] & cube_valid[:, None, :, None] & cube_valid[:, None, None, :]

    BH = B * H
    q_bh = q.reshape(BH, N, T, D).contiguous()
    k_bh = k.reshape(BH, N, T, D).contiguous()
    v_bh = v.reshape(BH, N, T, D).contiguous()
    sel_bh = sel.reshape(BH, N, N)
    t_arange = torch.arange(T, device=device, dtype=torch.int64)
    mate = _get_mate()

    out_chunks = []
    step = max(1, int(head_chunk))
    for c0 in range(0, BH, step):
        c1 = min(BH, c0 + step)
        C = c1 - c0
        s_c = sel_bh[c0:c1]
        active_pairs = torch.nonzero(s_c.any(dim=-1), as_tuple=False)
        if active_pairs.numel() == 0:
            out_chunks.append(torch.zeros((C, N, T, D), device=device, dtype=dtype))
            continue

        act_c, act_qb = active_pairs[:, 0], active_pairs[:, 1]
        act_b = torch.div(act_c + c0, H, rounding_mode="floor")
        q_tok_mask = valid[act_b, act_qb]
        q_len_per_seq = q_tok_mask.sum(dim=-1, dtype=torch.int32)
        q_idx = (((act_c * N + act_qb) * T).unsqueeze(1) + t_arange.unsqueeze(0))[q_tok_mask].contiguous()

        nz_seq_kb = torch.nonzero(s_c[act_c, act_qb], as_tuple=False)
        pair_seq, pair_kb = nz_seq_kb[:, 0], nz_seq_kb[:, 1]
        pair_c, pair_b = act_c[pair_seq], act_b[pair_seq]
        k_tok_mask = valid[pair_b, pair_kb]
        k_idx = (((pair_c * N + pair_kb) * T).unsqueeze(1) + t_arange.unsqueeze(0))[k_tok_mask].contiguous()

        k_len_per_seq = torch.zeros((act_c.shape[0],), device=device, dtype=torch.int32)
        k_len_per_seq.scatter_add_(0, pair_seq, k_tok_mask.sum(dim=-1, dtype=torch.int32))
        cu_q = torch.zeros((act_c.shape[0] + 1,), device=device, dtype=torch.int32)
        cu_k = torch.zeros((act_c.shape[0] + 1,), device=device, dtype=torch.int32)
        torch.cumsum(q_len_per_seq, dim=0, out=cu_q[1:])
        torch.cumsum(k_len_per_seq, dim=0, out=cu_k[1:])

        q_packed = q_bh[c0:c1].reshape(C * N * T, D).index_select(0, q_idx).unsqueeze(1).contiguous()
        k_packed = k_bh[c0:c1].reshape(C * N * T, D).index_select(0, k_idx).unsqueeze(1).contiguous()
        v_packed = v_bh[c0:c1].reshape(C * N * T, D).index_select(0, k_idx).unsqueeze(1).contiguous()

        out_packed = mate.flash_attn_varlen_func(
            q_packed,
            k_packed,
            v_packed,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=int(q_len_per_seq.max().item()),
            max_seqlen_k=int(k_len_per_seq.max().item()),
            softmax_scale=scale,
            causal=False,
        )
        if isinstance(out_packed, tuple):
            out_packed = out_packed[0]
        out_flat = torch.zeros((C * N * T, D), device=device, dtype=dtype)
        out_flat.index_copy_(0, q_idx, out_packed.squeeze(1).to(dtype))
        out_chunks.append(out_flat.reshape(C, N, T, D))

    return torch.cat(out_chunks, dim=0).reshape(B, H, N, T, D)


@torch.no_grad()
def fine_attention_musa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    block_types: torch.Tensor,
    selected: torch.Tensor,
) -> torch.Tensor:
    if mate_available():
        return fast_step0_fine_attention_musa(q, k, v, valid, block_types, selected)
    return fine_attention_reference(q, k, v, valid, valid, block_types, block_types, selected)
