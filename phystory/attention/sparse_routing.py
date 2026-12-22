"""7-layer VSA2 Routed Block-Sparse Softmax attention for PhyStory.

Implements exact inference semantics matching published PhyStory checkpoints:
  - 13 parameter tensors per layer (10 inherited Q/K/V/O/norm + pool_scores.weight + gate.{weight,bias})
  - 4x4x4 fine tiles (64 tokens) with 2x2x2 probability-mass router sub-cubes (router_groups=8)
  - Shared-memory top-k=32 budget with full target-to-target attention and M->T masking
  - Coarse/fine gated merge: `fine + tanh(gate) * coarse`
  - Step-0 SparseMemoryPayload caching and target-only cached forward for Steps 1..N-1
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Callable, Optional

import torch
from torch import nn
import torch.nn.functional as F

from phystory.config import SparseRoutingConfig
from .layout import CubeLayout, build_cube_layout


class SparsePoolScores(nn.Linear):
    """Zero-initialized hidden -> head scalar pooling projection (`pool_scores.weight`: `[H, D_model]`)."""

    def __init__(self, hidden_dim: int, num_heads: int, *, device=None, dtype=None):
        super().__init__(hidden_dim, num_heads, bias=False, device=device, dtype=dtype)
        if self.weight.device.type != "meta":
            nn.init.zeros_(self.weight)


@dataclass(frozen=True)
class SparseMemoryPayload:
    key: torch.Tensor
    value: torch.Tensor
    valid: torch.Tensor
    coarse_key: torch.Tensor
    coarse_value: torch.Tensor
    router_key: torch.Tensor
    router_valid: torch.Tensor


@dataclass
class SparseClipPayload:
    memory: SparseMemoryPayload
    target_layout: CubeLayout
    config: SparseRoutingConfig
    target_selected_mask: Optional[torch.Tensor] = None
    shared_mem_score_window: Optional[torch.Tensor] = None
    shared_mem_k_rem: int = 0


def weighted_pool_qkv_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pool_logits: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scalar-per-head learned QKV pooling with FP32 masked softmax over 64-token cubes."""
    allowed = valid[:, None, :, :]
    logits = pool_logits.float().masked_fill(~allowed, float("-inf"))
    has_any = allowed.any(dim=-1, keepdim=True)
    safe_logits = torch.where(has_any, logits, torch.zeros_like(logits))
    weights = safe_logits.softmax(dim=-1).masked_fill(~allowed, 0.0).unsqueeze(-1)
    qc = (q.float() * weights).sum(dim=-2).to(q.dtype)
    kc = (k.float() * weights).sum(dim=-2).to(k.dtype)
    vc = (v.float() * weights).sum(dim=-2).to(v.dtype)
    return qc, kc, vc


def pool_qk_router_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    valid: torch.Tensor,
    groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean-pool `64 // groups` consecutive tokens into `groups` router sub-cubes per block."""
    batch, heads, blocks, tokens, dim = q.shape
    sub = tokens // groups
    vg = valid.reshape(batch, blocks, groups, sub)
    rv = vg.any(dim=-1)
    denom = vg.sum(dim=-1, keepdim=True).clamp_min(1).float()[:, None, :, :, :]
    mask = vg[:, None, :, :, :, None]
    qg = q.reshape(batch, heads, blocks, groups, sub, dim)
    kg = k.reshape(batch, heads, blocks, groups, sub, dim)
    zero = torch.zeros((), device=q.device, dtype=torch.float32)
    qr = (torch.where(mask, qg.float(), zero).sum(dim=-2) / denom).to(q.dtype)
    kr = (torch.where(mask, kg.float(), zero).sum(dim=-2) / denom).to(k.dtype)
    return qr.contiguous(), kr.contiguous(), rv.contiguous()


@torch.no_grad()
def router_block_scores_reference(
    qr: torch.Tensor,
    kr: torch.Tensor,
    qvalid: torch.Tensor,
    kvalid: torch.Tensor,
    qtypes: torch.Tensor,
    ktypes: torch.Tensor,
    *,
    chunk_rows: int = 512,
) -> torch.Tensor:
    """Exact G-subcube probability-mass routing returning FP32 `[B, H, Nq, Nk]` block scores."""
    batch, heads, nq, groups, dim = qr.shape
    nk = int(kr.shape[2])
    scale = dim ** -0.5

    chunk_blocks = max(1, int(chunk_rows) // groups)
    kr_flat = kr.reshape(batch, heads, nk * groups, dim)
    kvalid_flat = kvalid.reshape(batch, nk * groups)
    ktype_flat = ktypes.unsqueeze(-1).expand(batch, nk, groups).reshape(batch, nk * groups)

    qc_cnt = qvalid.sum(dim=-1)
    kc_cnt = kvalid.sum(dim=-1)
    out = torch.full((batch, heads, nq, nk), float("-inf"), device=qr.device, dtype=torch.float32)

    for qb0 in range(0, nq, chunk_blocks):
        qb1 = min(nq, qb0 + chunk_blocks)
        nb = qb1 - qb0
        q_chunk = qr[:, :, qb0:qb1].reshape(batch, heads, nb * groups, dim)
        logits = torch.matmul(q_chunk.float(), kr_flat.float().transpose(-1, -2)) * scale

        qt_blk = qtypes[:, qb0:qb1]
        qt_row = qt_blk.unsqueeze(-1).expand(batch, nb, groups).reshape(batch, nb * groups)
        vis_pair = ~((qt_row.unsqueeze(-1) == 0) & (ktype_flat.unsqueeze(1) == 1))
        qv_row = qvalid[:, qb0:qb1].reshape(batch, nb * groups)
        vis = vis_pair & kvalid_flat.unsqueeze(1) & qv_row.unsqueeze(-1)

        logits = logits.masked_fill(~vis.unsqueeze(1), float("-inf"))
        row_has_any = vis.any(dim=-1, keepdim=True).unsqueeze(1)
        safe_logits = torch.where(row_has_any, logits, torch.zeros_like(logits))
        probs = safe_logits.softmax(dim=-1).masked_fill(~vis.unsqueeze(1), 0.0)

        mass = probs.reshape(batch, heads, nb, groups, nk, groups).sum(dim=(3, 5))
        blk_vis = ~((qt_blk.unsqueeze(-1) == 0) & (ktypes.unsqueeze(1) == 1))
        qc_b = qc_cnt[:, qb0:qb1].unsqueeze(-1)
        kc_b = kc_cnt.unsqueeze(1)
        denom = (qc_b * kc_b).float()
        blk_ok = blk_vis & (qc_b > 0) & (kc_b > 0)
        out[:, :, qb0:qb1, :] = torch.where(
            blk_ok.unsqueeze(1),
            mass / denom.clamp_min(1.0).unsqueeze(1),
            torch.full_like(mass, float("-inf")),
        )
    return out


def _sequence_budget(scores: torch.Tensor, topk: int) -> torch.Tensor:
    batch, heads, nq, nk = scores.shape
    count = min(nq * int(topk), nq * nk)
    flat = scores.flatten(-2)
    if count == 0:
        return torch.zeros((batch, heads, nq, nk), dtype=torch.bool, device=scores.device)
    values, indices = torch.topk(flat, count, dim=-1, sorted=False)
    selected = torch.zeros_like(flat, dtype=torch.bool)
    selected.scatter_(-1, indices, torch.isfinite(values))
    return selected.view(batch, heads, nq, nk)


def select_block_budget(
    scores: torch.Tensor,
    topk: int,
    *,
    budget_scope: str = "shared_memory",
    memory_blocks: int = 0,
    target_full_attention: bool = True,
) -> torch.Tensor:
    """Select active sparse block edges honoring `shared_memory` or `memory_target` budgets."""
    if budget_scope == "shared_memory":
        memory_edges = _sequence_budget(scores[..., :memory_blocks], topk)
        target_edges = torch.isfinite(scores[..., memory_blocks:])
        query_is_target = torch.arange(scores.shape[-2], device=scores.device) >= memory_blocks
        target_edges = target_edges & query_is_target[None, None, :, None]
        return torch.cat((memory_edges, target_edges), dim=-1)
    if budget_scope == "memory_target":
        mem = _sequence_budget(scores[:, :, :memory_blocks], topk)
        tgt_mem = _sequence_budget(scores[:, :, memory_blocks:, :memory_blocks], topk)
        tgt_tgt = (
            torch.isfinite(scores[:, :, memory_blocks:, memory_blocks:])
            if target_full_attention
            else _sequence_budget(scores[:, :, memory_blocks:, memory_blocks:], topk)
        )
        return torch.cat((mem, torch.cat((tgt_mem, tgt_tgt), dim=-1)), dim=-2)
    raise ValueError(f"Unsupported budget_scope: {budget_scope!r}.")


def extract_shared_memory_score_window(
    router_scores: Optional[torch.Tensor],
    topk: int,
    memory_blocks: int,
    target_blocks: int,
) -> tuple[Optional[torch.Tensor], int]:
    """Extract invariant M->M score ranks competing with step-varying T->M scores."""
    if router_scores is None or memory_blocks <= 0 or target_blocks <= 0:
        return None, 0
    batch, heads = int(router_scores.shape[0]), int(router_scores.shape[1])
    m, t = int(memory_blocks), int(target_blocks)
    mm, tm = m * m, t * m
    k_total = min((m + t) * int(topk), (m + t) * m)
    k_hi = min(mm, k_total)
    k_lo = max(0, k_total - tm)
    k_rem = k_total - k_lo
    s_mm = router_scores[:, :, :m, :m].flatten(-2)
    if k_hi <= k_lo:
        win = s_mm.new_empty((batch, heads, 0))
    elif k_lo == 0:
        win = torch.topk(s_mm, k=k_hi, dim=-1, largest=True, sorted=False).values
    else:
        win = torch.topk(s_mm, k=k_hi, dim=-1, largest=True, sorted=True).values[:, :, k_lo:k_hi]
    return win.detach().contiguous(), int(k_rem)


def select_exact_shared_memory_target(
    scores: torch.Tensor,
    mem_score_window: torch.Tensor,
    k_rem: int,
    memory_blocks: int,
) -> torch.Tensor:
    batch, heads, targets, _ = scores.shape
    s_tm = scores[..., :memory_blocks].flatten(-2)
    k_rem = int(k_rem)
    if k_rem <= 0 or memory_blocks <= 0:
        sel_mem = torch.zeros((batch, heads, targets, memory_blocks), dtype=torch.bool, device=scores.device)
    elif mem_score_window.shape[-1] == 0:
        if k_rem >= s_tm.shape[-1]:
            sel_mem = torch.isfinite(s_tm).view(batch, heads, targets, memory_blocks)
        else:
            values, indices = torch.topk(s_tm, k_rem, dim=-1, largest=True, sorted=False)
            sel_flat = torch.zeros_like(s_tm, dtype=torch.bool)
            sel_flat.scatter_(-1, indices, torch.isfinite(values))
            sel_mem = sel_flat.view(batch, heads, targets, memory_blocks)
    else:
        w = int(mem_score_window.shape[-1])
        combined = torch.cat((mem_score_window, s_tm), dim=-1)
        values, indices = torch.topk(combined, k_rem, dim=-1, largest=True, sorted=False)
        sel_comb = torch.zeros_like(combined, dtype=torch.bool)
        sel_comb.scatter_(-1, indices, torch.isfinite(values))
        sel_mem = sel_comb[..., w:].view(batch, heads, targets, memory_blocks)
    sel_tgt = torch.isfinite(scores[..., memory_blocks:])
    return torch.cat((sel_mem, sel_tgt), dim=-1)


def coarse_attention_reference(
    qc: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    cube_valid: torch.Tensor,
    block_types: torch.Tensor,
    *,
    q_slice: Optional[slice] = None,
) -> torch.Tensor:
    """Asymmetric M->T masked attention on pooled cubes `[B, H, N, D]`."""
    scale = qc.shape[-1] ** -0.5
    q_in = qc if q_slice is None else qc[:, :, q_slice]
    q_valid = cube_valid if q_slice is None else cube_valid[:, q_slice]
    q_types = block_types if q_slice is None else block_types[:, q_slice]

    scores = torch.matmul(q_in.float(), kc.float().transpose(-1, -2)) * scale
    forbidden = (q_types[:, :, None] == 0) & (block_types[:, None, :] == 1)
    vis = (q_valid[:, :, None] & cube_valid[:, None, :] & ~forbidden)[:, None, :, :]
    has_any = vis.any(dim=-1, keepdim=True)
    safe = torch.where(has_any, scores.masked_fill(~vis, float("-inf")), torch.zeros_like(scores))
    probs = safe.softmax(dim=-1).masked_fill(~vis, 0.0)
    return torch.matmul(probs, vc.float()).to(qc.dtype)


def fine_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_valid: torch.Tensor,
    k_valid: torch.Tensor,
    q_types: torch.Tensor,
    k_types: torch.Tensor,
    selected: torch.Tensor,
) -> torch.Tensor:
    """Exact block-sparse fine attention on `[B, H, Nq, T, D]` against `[B, H, Nk, T, D]`."""
    batch, heads, nq, tokens, dim = q.shape
    nk = int(k.shape[2])
    scale = dim ** -0.5

    forbidden = (q_types[:, :, None] == 0) & (k_types[:, None, :] == 1)
    sel = selected & ~forbidden[:, None]
    out = torch.zeros_like(q)

    # Vectorized per-(batch, head, qb) sparse gather to avoid Nq*Nk*T*T memory blowup
    for b in range(batch):
        for h in range(heads):
            for qb in range(nq):
                qv = q_valid[b, qb]
                if not bool(qv.any()):
                    continue
                k_blks = torch.nonzero(sel[b, h, qb] & k_valid[b].any(dim=-1), as_tuple=False).squeeze(-1)
                if k_blks.numel() == 0:
                    continue
                kb_valid = k_valid[b, k_blks].reshape(-1)
                k_cat = k[b, h, k_blks].reshape(-1, dim)[kb_valid]
                v_cat = v[b, h, k_blks].reshape(-1, dim)[kb_valid]
                q_sel = q[b, h, qb][qv]
                scores = torch.matmul(q_sel.float(), k_cat.float().transpose(0, 1)) * scale
                probs = scores.softmax(dim=-1)
                out_sel = torch.matmul(probs, v_cat.float()).to(q.dtype)
                out[b, h, qb, qv] = out_sel
    return out


def gated_merge_reference(
    fine: torch.Tensor,
    coarse: torch.Tensor,
    gate_logits: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Exact coarse/fine gated merge: `where(valid, fine + tanh(gate) * coarse, 0)`."""
    mask = valid[:, None, :, :, None]
    g = torch.tanh(gate_logits.float())
    merged = fine.float() + g * coarse.float().unsqueeze(-2)
    return torch.where(mask, merged, torch.zeros_like(merged)).to(fine.dtype)


def _dispatch_pool(q, k, v, pool_logits, valid):
    if q.device.type == "cuda" and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1":
        try:
            from phystory.kernels.cuda.sparse_ops import weighted_pool_qkv_cuda

            return weighted_pool_qkv_cuda(q, k, v, pool_logits, valid)
        except Exception:
            pass
    return weighted_pool_qkv_reference(q, k, v, pool_logits, valid)


def _dispatch_merge(fine, coarse, gate_logits, valid):
    if fine.device.type == "cuda" and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1":
        try:
            from phystory.kernels.cuda.sparse_ops import gated_merge_cuda

            return gated_merge_cuda(fine, coarse, gate_logits, valid)
        except Exception:
            pass
    return gated_merge_reference(fine, coarse, gate_logits, valid)


def _dispatch_router(qr, kr, qvalid, kvalid, qtypes, ktypes, chunk_rows: int):
    if qr.device.type == "cuda" and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1":
        try:
            from phystory.kernels.cuda.sparse_ops import fine_router_scores_cuda

            return fine_router_scores_cuda(qr, kr, qvalid, kvalid, qtypes, ktypes, chunk_rows=chunk_rows)
        except Exception:
            pass
    return router_block_scores_reference(qr, kr, qvalid, kvalid, qtypes, ktypes, chunk_rows=chunk_rows)


def _dispatch_fine_step0(q, k, v, valid, block_types, selected):
    if q.device.type == "cuda" and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1":
        try:
            from phystory.kernels.cuda.sparse_fine_cuda import fine_attention_cuda

            return fine_attention_cuda(q, k, v, valid, block_types, selected)
        except Exception:
            pass
    if q.device.type == "musa" and os.environ.get("PHYSTORY_DISABLE_MUSA_KERNELS", "0") != "1":
        try:
            from phystory.kernels.musa.sparse_musa import fine_attention_musa

            return fine_attention_musa(q, k, v, valid, block_types, selected)
        except Exception:
            pass
    return fine_attention_reference(q, k, v, valid, valid, block_types, block_types, selected)


def _dispatch_fine_cached_target(q, k_full, v_full, valid_tgt, valid_full, selected_tgt, memories: int):
    if q.device.type == "cuda" and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1":
        try:
            from phystory.kernels.cuda.sparse_fine_cuda import gathered_fine_rect_sdpa

            return gathered_fine_rect_sdpa(q, k_full, v_full, valid_tgt, valid_full, selected_tgt)
        except Exception:
            pass
    batch, _, targets, _, _ = q.shape
    logical = int(k_full.shape[2])
    q_types = torch.ones((batch, targets), dtype=torch.int64, device=q.device)
    k_types = (torch.arange(logical, device=q.device) >= memories).long().unsqueeze(0).expand(batch, -1)
    return fine_attention_reference(q, k_full, v_full, valid_tgt, valid_full, q_types, k_types, selected_tgt)


class RoutedSparseAttention(nn.Module):
    """7-layer VSA2 Routed Block-Sparse Softmax attention matching HF checkpoint schema."""

    def __init__(
        self,
        dense: nn.Module,
        config: SparseRoutingConfig,
        *,
        rope_apply: Callable,
        layer_index: Optional[int] = None,
    ):
        super().__init__()
        self.dim = int(dense.dim)
        self.num_heads = int(dense.num_heads)
        self.head_dim = int(dense.head_dim)
        self.q = dense.q
        self.k = dense.k
        self.v = dense.v
        self.o = dense.o
        self.norm_q = dense.norm_q
        self.norm_k = dense.norm_k
        self.mask_memory_to_target = bool(getattr(dense, "mask_memory_to_target", True))
        self.config = config
        self.rope_apply = rope_apply
        self.layer_index = layer_index
        self.layout: Optional[CubeLayout] = None
        self.dynamic_reroute: bool = False

        factory = {"device": self.q.weight.device, "dtype": self.q.weight.dtype}
        self.pool_scores = SparsePoolScores(self.dim, self.num_heads, **factory)
        self.gate = nn.Linear(self.dim, self.num_heads, bias=True, **factory)
        if self.gate.weight.device.type != "meta":
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def _pack_heads(self, value: torch.Tensor, layout: CubeLayout, width: int) -> torch.Tensor:
        if (
            value.device.type == "cuda"
            and value.dtype == torch.bfloat16
            and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1"
        ):
            try:
                from phystory.kernels.cuda.sparse_ops import pack_layout_cuda

                return pack_layout_cuda(
                    value.reshape(value.shape[0], layout.token_count, self.num_heads, width),
                    layout.token_index,
                    layout.inverse_index,
                )
            except Exception:
                pass
        return (
            layout.pack(value)
            .reshape(value.shape[0], layout.block_count, layout.tokens_per_block, self.num_heads, width)
            .permute(0, 3, 1, 2, 4)
            .contiguous()
        )

    def _project(self, x: torch.Tensor, freqs: torch.Tensor, layout: CubeLayout):
        q = self._pack_heads(self.rope_apply(self.norm_q(self.q(x)), freqs, self.num_heads), layout, self.head_dim)
        k = self._pack_heads(self.rope_apply(self.norm_k(self.k(x)), freqs, self.num_heads), layout, self.head_dim)
        v = self._pack_heads(self.v(x), layout, self.head_dim)
        gate = self._pack_heads(self.gate(x), layout, 1)
        scores = self._pack_heads(self.pool_scores(x), layout, 1).squeeze(-1)
        return q, k, v, gate, scores

    def _readout(
        self,
        output: torch.Tensor,
        layout: CubeLayout,
        mask: Optional[torch.Tensor],
        *,
        target_only: bool = False,
    ) -> torch.Tensor:
        if (
            output.device.type == "cuda"
            and output.dtype == torch.bfloat16
            and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1"
        ):
            try:
                from phystory.kernels.cuda.sparse_ops import unpack_layout_cuda

                unpacked = unpack_layout_cuda(output, layout.inverse_index, layout.token_index).reshape(
                    output.shape[0], layout.token_count, self.dim
                )
            except Exception:
                unpacked = layout.unpack(
                    output.permute(0, 2, 3, 1, 4).reshape(
                        output.shape[0], layout.block_count, layout.tokens_per_block, self.dim
                    )
                )
        else:
            unpacked = layout.unpack(
                output.permute(0, 2, 3, 1, 4).reshape(
                    output.shape[0], layout.block_count, layout.tokens_per_block, self.dim
                )
            )
        if target_only:
            unpacked = unpacked[:, layout.memory_token_count :]
            mask = None if mask is None else mask[:, layout.memory_token_count :]
        out = self.o(unpacked)
        return out if mask is None else out.masked_fill(~mask.unsqueeze(-1), 0)

    def _build_memory_payload(
        self,
        q_mem: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        scores_mem: torch.Tensor,
        valid_mem: torch.Tensor,
    ) -> SparseMemoryPayload:
        _, kc, vc = _dispatch_pool(q_mem, k_mem, v_mem, scores_mem, valid_mem)
        groups = self.config.router_groups
        if groups == 1:
            kr, rv = kc.unsqueeze(-2), valid_mem.any(-1, keepdim=True)
        else:
            _, kr, rv = pool_qk_router_reference(q_mem, k_mem, valid_mem, groups)
        return SparseMemoryPayload(
            key=k_mem.detach().clone(),
            value=v_mem.detach().clone(),
            valid=valid_mem.detach().clone(),
            coarse_key=kc.detach().clone(),
            coarse_value=vc.detach().clone(),
            router_key=kr.detach().clone(),
            router_valid=rv.detach().clone(),
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        token_valid_mask: Optional[torch.Tensor] = None,
        memory_token_count: Optional[int] = None,
        sparse_attention_provider=None,
        sparse_attention_runtime=None,
        block_idx=None,
        target_only: bool = False,
        memory_cache_entry=None,
        selected_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del sparse_attention_provider, sparse_attention_runtime, block_idx
        layout = self.layout
        if layout is None:
            raise ValueError("prepare_sparse_layout must run before RoutedSparseAttention.")
        if memory_token_count is not None and memory_token_count != layout.memory_token_count:
            raise ValueError("RoutedSparseAttention memory_token_count disagrees with CubeLayout.")

        q, k, v, gate, scores = self._project(x, freqs, layout)
        valid = layout.valid_mask(token_valid_mask, batch_size=x.shape[0])
        types = layout.block_types[None].expand(x.shape[0], -1)
        qc, kc, vc = _dispatch_pool(q, k, v, scores, valid)
        cube_valid = valid.any(-1)

        from .memory_cache import current_clip_routes

        routes = current_clip_routes()
        if routes is not None and selected_mask is None:
            selected_mask = routes.mask(self.layer_index)

        router_scores = None
        if selected_mask is None:
            groups = self.config.router_groups
            if groups == 1:
                router_scores = _dispatch_router(
                    qc.unsqueeze(-2),
                    kc.unsqueeze(-2),
                    cube_valid.unsqueeze(-1),
                    cube_valid.unsqueeze(-1),
                    types,
                    types,
                    self.config.router_chunk_rows,
                )
            else:
                qr, kr, rv = pool_qk_router_reference(q, k, valid, groups)
                router_scores = _dispatch_router(qr, kr, rv, rv, types, types, self.config.router_chunk_rows)
            selected_mask = select_block_budget(
                router_scores,
                self.config.topk,
                budget_scope=self.config.budget_scope,
                memory_blocks=layout.memory_block_count,
                target_full_attention=self.config.target_full_attention,
            )
            if routes is not None:
                routes.capture(self.layer_index, selected_mask)

        coarse = coarse_attention_reference(qc, kc, vc, cube_valid, types)
        fine = _dispatch_fine_step0(q, k, v, valid, types, selected_mask)
        output = _dispatch_merge(fine, coarse, gate, valid)

        if memory_cache_entry is not None:
            m_blocks = layout.memory_block_count
            memory = self._build_memory_payload(
                q[:, :, :m_blocks],
                k[:, :, :m_blocks],
                v[:, :, :m_blocks],
                scores[:, :, :m_blocks],
                valid[:, :m_blocks],
            )
            tgt_layout = build_cube_layout(
                None,
                layout.target_grid,
                cube_shape=self.config.tile_shape,
                router_shape=self.config.router_pool_shape,
                device=q.device,
            )
            target_selected = selected_mask[:, :, m_blocks:].detach().clone()
            mem_win, k_rem = (
                extract_shared_memory_score_window(
                    router_scores, self.config.topk, m_blocks, layout.block_count - m_blocks
                )
                if (self.dynamic_reroute and router_scores is not None and self.config.budget_scope == "shared_memory")
                else (None, 0)
            )
            memory_cache_entry.capture_sparse(
                SparseClipPayload(
                    memory=memory,
                    target_layout=tgt_layout,
                    config=self.config,
                    target_selected_mask=target_selected,
                    shared_mem_score_window=mem_win,
                    shared_mem_k_rem=k_rem,
                )
            )

        return self._readout(output, layout, token_valid_mask, target_only=target_only)

    @torch.no_grad()
    def forward_cached_target(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        token_valid_mask: Optional[torch.Tensor],
        payload: SparseClipPayload,
        target_grid: tuple[int, int, int],
    ) -> torch.Tensor:
        """Target-only cached forward pass (Steps 1..N-1) reusing Step-0 SparseMemoryPayload."""
        layout = payload.target_layout
        if tuple(target_grid) != layout.target_grid:
            layout = build_cube_layout(
                None,
                target_grid,
                cube_shape=self.config.tile_shape,
                router_shape=self.config.router_pool_shape,
                device=x.device,
            )
        q, k, v, gate, scores = self._project(x, freqs, layout)
        valid = layout.valid_mask(token_valid_mask, batch_size=x.shape[0])
        mem = payload.memory
        memories = int(mem.key.shape[2])
        batch, _, targets, _, _ = q.shape

        selected = payload.target_selected_mask
        from .memory_cache import current_clip_routes

        routes = current_clip_routes()
        if routes is not None:
            selected = routes.mask(self.layer_index)[:, :, memories:]

        # CUDA fast cached zero-copy varlen/SDPA backend when frozen routes are used
        if (
            q.device.type == "cuda"
            and selected is not None
            and not self.dynamic_reroute
            and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1"
        ):
            try:
                from phystory.kernels.cuda.sparse_fine_cuda import fast_target_sparse_attention_cuda

                out = fast_target_sparse_attention_cuda(
                    q, k, v, valid, mem, gate_logits=gate, pool_logits=scores, selected_mask=selected
                )
                return self._readout(out, layout, token_valid_mask)
            except Exception:
                pass

        # MUSA fast cached zero-copy MATE varlen backend when frozen routes are used
        if (
            q.device.type == "musa"
            and selected is not None
            and not self.dynamic_reroute
            and os.environ.get("PHYSTORY_DISABLE_MUSA_KERNELS", "0") != "1"
        ):
            try:
                from phystory.kernels.musa.sparse_musa import fast_target_sparse_attention_musa

                out = fast_target_sparse_attention_musa(
                    q, k, v, valid, mem, gate_logits=gate, pool_logits=scores, selected_mask=selected
                )
                return self._readout(out, layout, token_valid_mask)
            except Exception:
                pass

        qc, kc, vc = _dispatch_pool(q, k, v, scores, valid)
        k_full = torch.cat((mem.key, k), dim=2)
        v_full = torch.cat((mem.value, v), dim=2)
        valid_full = torch.cat((mem.valid, valid), dim=1)
        coarse_k = torch.cat((mem.coarse_key, kc), dim=2)
        coarse_v = torch.cat((mem.coarse_value, vc), dim=2)
        cube_valid = valid_full.any(-1)
        types_full = (torch.arange(memories + targets, device=q.device) >= memories).long().unsqueeze(0).expand(batch, -1)

        if selected is None or self.dynamic_reroute:
            groups = self.config.router_groups
            qr, kr, rv = pool_qk_router_reference(q, k, valid, groups)
            router_k = torch.cat((mem.router_key, kr), dim=2)
            router_v = torch.cat((mem.router_valid, rv), dim=1)
            q_types = torch.ones((batch, targets), dtype=torch.int64, device=q.device)
            r_scores = _dispatch_router(qr, router_k, rv, router_v, q_types, types_full, self.config.router_chunk_rows)
            if payload.shared_mem_score_window is not None:
                selected = select_exact_shared_memory_target(
                    r_scores, payload.shared_mem_score_window, payload.shared_mem_k_rem, memories
                )
            else:
                selected = torch.cat(
                    (_sequence_budget(r_scores[..., :memories], self.config.topk), torch.isfinite(r_scores[..., memories:])),
                    dim=-1,
                )

        q_padded = torch.cat((qc.new_zeros(batch, self.num_heads, memories, self.head_dim), qc), dim=2)
        coarse = coarse_attention_reference(q_padded, coarse_k, coarse_v, cube_valid, types_full, q_slice=slice(memories, None))
        fine = _dispatch_fine_cached_target(q, k_full, v_full, valid, valid_full, selected, memories)
        output = _dispatch_merge(fine, coarse, gate, valid)
        return self._readout(output, layout, token_valid_mask)


def install_sparse_attention(
    dit: nn.Module,
    config: SparseRoutingConfig,
    *,
    layers: tuple[int, ...],
    rope_apply: Optional[Callable] = None,
) -> tuple[int, ...]:
    """Install RoutedSparseAttention on the 7 block-sparse softmax layers."""
    if rope_apply is None:
        from diffsynth.models.wan_video_dit import rope_apply as native_rope

        rope_apply = native_rope
    for idx in layers:
        dit.blocks[idx].self_attn = RoutedSparseAttention(
            dit.blocks[idx].self_attn, config, rope_apply=rope_apply, layer_index=idx
        )
    dit._sparse_config = config
    dit._sparse_layers = tuple(layers)
    dit._sparse_layout = None
    return dit._sparse_layers


def prepare_sparse_layout(
    dit: nn.Module,
    memory_grid: Optional[tuple[int, int, int]],
    target_grid: tuple[int, int, int],
    device,
) -> CubeLayout:
    memory_grid = None if memory_grid is None else tuple(int(v) for v in memory_grid)
    target_grid = tuple(int(v) for v in target_grid)
    dev = torch.device(device)
    layout = getattr(dit, "_sparse_layout", None)
    if (
        layout is None
        or layout.memory_grid != memory_grid
        or layout.target_grid != target_grid
        or layout.token_index.device != dev
    ):
        cfg: SparseRoutingConfig = dit._sparse_config
        layout = build_cube_layout(
            memory_grid,
            target_grid,
            cube_shape=cfg.tile_shape,
            router_shape=cfg.router_pool_shape,
            device=dev,
        )
        dit._sparse_layout = layout
        for idx in dit._sparse_layers:
            dit.blocks[idx].self_attn.layout = layout
    return layout
