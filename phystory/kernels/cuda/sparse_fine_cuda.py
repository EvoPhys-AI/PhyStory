"""Forward-only GPU-vectorized CUDA fine block-sparse attention for RoutedSparseAttention.

Eliminates per-(batch, head, block) Python loops on CUDA by dispatching to:
  1. FlashAttention-3 (`flash_attn_interface.flash_attn_varlen_func`) or FlashAttention-2
     (`flash_attn.flash_attn_varlen_func`) varlen execution when installed, or
  2. Batched Tensor-Core `F.scaled_dot_product_attention` over gathered active key blocks
     (`gathered_fine_rect_sdpa`, zero external dependencies beyond PyTorch).

Also provides a zero-copy per-clip cached target workspace (`_ClipSparseWorkspaceCuda`)
reusing Step-0 memory K/V and route indices across denoising steps 1..N-1.
"""

from __future__ import annotations

import os
from typing import Optional
import weakref

import torch
import torch.nn.functional as F

from phystory.attention.sparse_routing import gated_merge_reference, weighted_pool_qkv_reference
from .sparse_ops import gated_merge_cuda, weighted_pool_qkv_cuda

try:
    import flash_attn_interface as _fa3_mod

    _FA3_VARLEN = getattr(_fa3_mod, "flash_attn_varlen_func", None)
except Exception:
    _FA3_VARLEN = None

try:
    import flash_attn as _fa2_mod

    _FA2_VARLEN = getattr(_fa2_mod, "flash_attn_varlen_func", None)
    if _FA2_VARLEN is None:
        from flash_attn.flash_attn_interface import flash_attn_varlen_func as _FA2_VARLEN
except Exception:
    _FA2_VARLEN = None


_VARLEN_PROBE_CACHE: dict[tuple[str, int, torch.dtype, int], bool] = {}


def _supports_varlen_runtime(name: str, fn, device: torch.device, dtype: torch.dtype, head_dim: int) -> bool:
    if fn is None or device.type != "cuda":
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (name, int(dev_idx), dtype, int(head_dim))
    cached = _VARLEN_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        q = torch.zeros((4, 1, head_dim), device=device, dtype=dtype)
        cu = torch.tensor([0, 2, 4], device=device, dtype=torch.int32)
        _ = fn(
            q,
            q,
            q,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=2,
            max_seqlen_k=2,
            softmax_scale=head_dim ** -0.5,
            causal=False,
        )
        ok = True
    except Exception:
        ok = False
    _VARLEN_PROBE_CACHE[key] = ok
    return ok


def _get_cuda_varlen_fa(dtype: torch.dtype, head_dim: int, device: Optional[torch.device] = None):
    if os.environ.get("PHYSTORY_CUDA_SPARSE_SDPA_ONLY", "0") == "1":
        return None
    if dtype not in (torch.bfloat16, torch.float16) or head_dim > 256:
        return None
    if device is not None and device.type != "cuda":
        return None
    if not torch.cuda.is_available():
        return None
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else device
    if _supports_varlen_runtime("fa3", _FA3_VARLEN, dev, dtype, head_dim):
        return _FA3_VARLEN
    if _supports_varlen_runtime("fa2", _FA2_VARLEN, dev, dtype, head_dim):
        return _FA2_VARLEN
    return None


@torch.no_grad()
def gathered_fine_rect_sdpa(
    q_dt: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    valid_dt: torch.Tensor,
    valid_all: torch.Tensor,
    selected_dt: torch.Tensor,
    *,
    q_block_chunk: int = 16,
) -> torch.Tensor:
    """Batched gathered rectangular block-sparse SDPA without per-head Python loops."""
    bsz, heads, nq, tok, dim = q_dt.shape
    nk = int(k_all.shape[2])
    keep_blk = selected_dt.bool() & valid_all.any(dim=-1)[:, None, None, :]
    out_full = torch.zeros_like(q_dt)
    if keep_blk.numel() == 0:
        return out_full
    k_max_global = int(keep_blk.sum(dim=-1).max().item())
    if k_max_global == 0:
        return out_full

    v_exp = valid_all[:, None, :, :].expand(bsz, heads, nk, tok)
    scale = dim ** -0.5
    step = max(1, min(int(q_block_chunk), 512 // max(k_max_global, 1)))
    for q0 in range(0, nq, step):
        q1 = min(nq, q0 + step)
        nb = q1 - q0
        keep_c = keep_blk[:, :, q0:q1, :]
        k_max = int(keep_c.sum(dim=-1).max().item())
        if k_max == 0:
            continue

        vals, idx = torch.topk(keep_c.to(torch.int8), k=k_max, dim=-1, largest=True, sorted=False)
        blk_active = vals > 0
        idx_flat = idx.reshape(bsz, heads, nb * k_max)
        idx_exp = idx_flat[:, :, :, None, None].expand(bsz, heads, nb * k_max, tok, dim)
        k_sel = torch.gather(k_all, 2, idx_exp).reshape(bsz * heads * nb, 1, k_max * tok, dim)
        v_sel = torch.gather(v_all, 2, idx_exp).reshape(bsz * heads * nb, 1, k_max * tok, dim)

        idx_v = idx_flat[:, :, :, None].expand(bsz, heads, nb * k_max, tok)
        k_tok_valid = torch.gather(v_exp, 2, idx_v).reshape(bsz, heads, nb, k_max, tok)
        k_mask = (blk_active.unsqueeze(-1) & k_tok_valid).reshape(bsz * heads * nb, 1, 1, k_max * tok)
        k_has_any = k_mask.any(dim=-1, keepdim=True)
        safe_k_mask = k_mask.clone()
        safe_k_mask[:, :, :, :1] = safe_k_mask[:, :, :, :1] | ~k_has_any

        q_valid = valid_dt[:, None, q0:q1, :].expand(bsz, heads, nb, tok).reshape(bsz * heads * nb, 1, tok, 1)
        q_flat = q_dt[:, :, q0:q1, :, :].reshape(bsz * heads * nb, 1, tok, dim)
        out_c = F.scaled_dot_product_attention(
            q_flat, k_sel, v_sel, attn_mask=safe_k_mask, is_causal=False, scale=scale
        )
        active_rows = (q_valid & k_has_any).to(out_c.dtype)
        out_full[:, :, q0:q1, :, :] = (out_c * active_rows).reshape(bsz, heads, nb, tok, dim)
    return out_full.masked_fill(~valid_dt[:, None, :, :, None], 0).contiguous()


@torch.no_grad()
def fast_step0_fine_attention_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    block_types: torch.Tensor,
    selected: torch.Tensor,
    *,
    head_chunk: int = 6,
) -> torch.Tensor:
    """GPU-vectorized Step-0 block-sparse fine attention on CUDA (FA3/FA2 varlen or batched SDPA)."""
    B, H, N, T, D = q.shape
    forbidden = (block_types[:, :, None] == 0) & (block_types[:, None, :] == 1)
    cube_valid = valid.any(dim=-1)
    sel = selected.detach() & ~forbidden[:, None] & cube_valid[:, None, :, None] & cube_valid[:, None, None, :]

    varlen_fn = _get_cuda_varlen_fa(q.dtype, D, q.device)
    if varlen_fn is None:
        return gathered_fine_rect_sdpa(q, k, v, valid, valid, sel)

    device, dtype = q.device, q.dtype
    scale = D ** -0.5
    BH = B * H
    q_bh = q.reshape(BH, N, T, D).contiguous()
    k_bh = k.reshape(BH, N, T, D).contiguous()
    v_bh = v.reshape(BH, N, T, D).contiguous()
    sel_bh = sel.reshape(BH, N, N)
    t_arange = torch.arange(T, device=device, dtype=torch.int64)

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

        out_packed = varlen_fn(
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


class _ClipSparseWorkspaceCuda:
    """Per-clip pre-allocated CUDA GPU workspace attached to SparseMemoryPayload."""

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

        self.selected_mask = selected_mask
        self.varlen_fn = _get_cuda_varlen_fa(dtype, dim, device)
        self.route_plan = self._build_target_varlen_plan(selected_mask) if self.varlen_fn is not None else None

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


_CUDA_WORKSPACES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _pool_cuda_or_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pool_logits: torch.Tensor, valid: torch.Tensor):
    if q.dtype == torch.bfloat16:
        try:
            return weighted_pool_qkv_cuda(q, k, v, pool_logits, valid)
        except Exception:
            pass
    return weighted_pool_qkv_reference(q, k, v, pool_logits, valid)


def _merge_cuda_or_ref(fine: torch.Tensor, coarse: torch.Tensor, gate_logits: torch.Tensor, valid: torch.Tensor):
    if fine.dtype == torch.bfloat16:
        try:
            return gated_merge_cuda(fine, coarse, gate_logits, valid)
        except Exception:
            pass
    return gated_merge_reference(fine, coarse, gate_logits, valid)


@torch.no_grad()
def fast_target_sparse_attention_cuda(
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
    """Zero-copy cached target-only Routed Sparse attention on CUDA."""
    B, H, T_q, T, D = q.shape
    memories = int(memory.key.shape[2])
    logical = memories + T_q

    ws = _CUDA_WORKSPACES.get(memory)
    if ws is None or ws.targets != T_q or ws.memories != memories:
        ws = _ClipSparseWorkspaceCuda(memory, T_q, valid, selected_mask)
        _CUDA_WORKSPACES[memory] = ws

    qc, kc, vc = _pool_cuda_or_ref(q, k, v, pool_logits, valid)
    ws.coarse_k[:, :, memories:logical].copy_(kc)
    ws.coarse_v[:, :, memories:logical].copy_(vc)

    scale = D ** -0.5
    c_scores = torch.matmul(qc.float(), ws.coarse_k.float().transpose(-1, -2)) * scale
    vis_h = (ws.cube_valid[:, memories:logical, None] & ws.cube_valid[:, None, :])[:, None, :, :]
    has_any = vis_h.any(dim=-1, keepdim=True)
    safe = torch.where(has_any, c_scores.masked_fill(~vis_h, float("-inf")), torch.zeros_like(c_scores))
    probs = safe.softmax(dim=-1).masked_fill(~vis_h, 0.0)
    coarse = torch.matmul(probs, ws.coarse_v.float()).to(q.dtype)

    ws.k_buf[:, :, memories:logical].copy_(k)
    ws.v_buf[:, :, memories:logical].copy_(v)

    if ws.varlen_fn is not None and ws.route_plan is not None:
        plan = ws.route_plan
        if plan["empty"]:
            fine = torch.zeros_like(q)
        else:
            BH = B * H
            q_packed = q.reshape(BH * T_q * T, D).index_select(0, plan["q_idx"]).unsqueeze(1).contiguous()
            k_packed = ws.k_buf.reshape(BH * logical * T, D).index_select(0, plan["k_idx"]).unsqueeze(1).contiguous()
            v_packed = ws.v_buf.reshape(BH * logical * T, D).index_select(0, plan["k_idx"]).unsqueeze(1).contiguous()

            out_packed = ws.varlen_fn(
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
    else:
        fine = gathered_fine_rect_sdpa(q, ws.k_buf, ws.v_buf, valid, ws.valid_buf, selected_mask)

    return _merge_cuda_or_ref(fine, coarse, gate_logits, valid)


@torch.no_grad()
def fine_attention_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    block_types: torch.Tensor,
    selected: torch.Tensor,
) -> torch.Tensor:
    return fast_step0_fine_attention_cuda(q, k, v, valid, block_types, selected)
