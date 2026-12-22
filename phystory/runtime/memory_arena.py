"""Two-tier bounded-slot paged memory archive with 4-frame atomic cube retrieval.

Implements PhyStory's streaming memory management:
  - Tier 1 (Recent chronological window): retains the most recent `recent_window`
    (default 64) memory slots in strict chronological order.
  - Tier 2 (3D-frustum co-visible 4-frame atomic blocks): retrieves older 4-frame
    contiguous blocks aligned to VSA2 `(4, 4, 4)` tiles and 4-tap `TemporalKeyConv`
    scored by 3D frustum co-visibility against the current camera pose.
  - Preserves strict oldest-to-newest frame-index ordering, left-aligned `-inf`
    padding, and FP64 boundary-relative SE(3) poses (computed on CPU when running
    on MUSA to avoid GPU FP64).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch

from phystory.attention.camera_hand import IDENTITY_RELATIVE_POSE, NEG_INF_FRAME, relative_pose12_cpu_f64


class PagedMemoryArena:
    """Device-resident 2 fps historical memory archive supporting unbounded episodes."""

    def __init__(
        self,
        latent_shape: tuple[int, int, int],
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        capacity: int = 4096,
        *,
        atomic_block_frames: int = 4,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.capacity = int(capacity)
        self.atomic_block_frames = int(atomic_block_frames)
        self.latent_shape = tuple(int(v) for v in latent_shape)
        c, h, w = self.latent_shape

        self.rgb_latents = torch.zeros((self.capacity, c, h, w), dtype=dtype, device=self.device)
        self.kp_latents = torch.zeros((self.capacity, c, h, w), dtype=dtype, device=self.device)
        self.c2ws = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(self.capacity, 1, 1)
        self.frame_ids = torch.full((self.capacity,), -1, dtype=torch.int64, device=self.device)
        self.count = 0
        self._id_to_slot: dict[int, int] = {}
        self._eye12 = torch.tensor(IDENTITY_RELATIVE_POSE, dtype=torch.float32, device=self.device).view(1, 12)

        # Deterministic 64-point 3D frustum probe grid at manipulation depths [0.25m, 1.50m]
        self._tan_h = math.tan(math.radians(40.0))
        self._tan_v = math.tan(math.radians(30.0))
        us = torch.linspace(-0.70, 0.70, 4, device=self.device, dtype=torch.float32) * self._tan_h
        vs = torch.linspace(-0.70, 0.70, 4, device=self.device, dtype=torch.float32) * self._tan_v
        zs = torch.tensor([0.25, 0.55, 0.95, 1.50], device=self.device, dtype=torch.float32)
        gu, gv, gz = torch.meshgrid(us, vs, zs, indexing="ij")
        self._frustum_pts_cam = torch.stack((gu * gz, gv * gz, gz), dim=-1).reshape(-1, 3).contiguous()

    def clear(self) -> None:
        self.count = 0
        self._id_to_slot.clear()
        self.frame_ids.fill_(-1)

    @torch.no_grad()
    def put(
        self,
        frame_id: int,
        rgb_latent: torch.Tensor,
        kp_latent: Optional[torch.Tensor],
        c2w: torch.Tensor,
    ) -> int:
        """Append or overwrite one 2 fps memory slot."""
        fid = int(frame_id)
        if fid in self._id_to_slot:
            slot = self._id_to_slot[fid]
        else:
            if self.count >= self.capacity:
                raise RuntimeError(f"PagedMemoryArena exceeded capacity {self.capacity}.")
            slot = self.count
            self.count += 1
            self._id_to_slot[fid] = slot

        if rgb_latent.ndim == 5:
            rgb_latent = rgb_latent[0, :, 0]
        elif rgb_latent.ndim == 4:
            rgb_latent = rgb_latent[:, 0]
        rgb_dev = rgb_latent.to(device=self.device, dtype=self.dtype, non_blocking=True)
        self.rgb_latents[slot].copy_(rgb_dev)

        if kp_latent is None:
            self.kp_latents[slot].zero_()
        else:
            if kp_latent.ndim == 5:
                kp_latent = kp_latent[0, :, 0]
            elif kp_latent.ndim == 4:
                kp_latent = kp_latent[:, 0]
            self.kp_latents[slot].copy_(kp_latent.to(device=self.device, dtype=self.dtype, non_blocking=True))

        self.c2ws[slot].copy_(c2w.to(device=self.device, dtype=torch.float32, non_blocking=True))
        self.frame_ids[slot] = fid
        return slot

    def _relative_poses(self, anchor_c2w: torch.Tensor, poses_n44: torch.Tensor) -> torch.Tensor:
        if self.device.type == "musa":
            return relative_pose12_cpu_f64(anchor_c2w, poses_n44).to(device=self.device, non_blocking=True)
        anc = anchor_c2w.to(device=self.device, dtype=torch.float64)
        pos = poses_n44.to(device=self.device, dtype=torch.float64)
        rel = torch.matmul(torch.linalg.inv(anc).unsqueeze(0), pos)
        return rel[:, :3, :].reshape(-1, 12).to(torch.float32)

    @torch.no_grad()
    def frustum_covisibility(self, query_c2w: torch.Tensor, cand_slots: torch.Tensor) -> torch.Tensor:
        """Compute 3D frustum co-visibility overlap in `[0, 1]` between `query_c2w` and candidate slots."""
        if cand_slots.numel() == 0:
            return torch.empty((0,), device=self.device, dtype=torch.float32)
        q = query_c2w.to(device=self.device, dtype=torch.float32)
        cand_c2w = self.c2ws.index_select(0, cand_slots)
        if self.device.type == "musa":
            inv_c = torch.linalg.inv(cand_c2w.detach().cpu().to(torch.float64)).to(
                device=self.device, dtype=torch.float32
            )
        else:
            inv_c = torch.linalg.inv(cand_c2w.to(torch.float64)).to(torch.float32)

        pts_w = torch.matmul(self._frustum_pts_cam, q[:3, :3].transpose(0, 1)) + q[:3, 3].unsqueeze(0)
        pts_c = torch.matmul(pts_w.unsqueeze(0), inv_c[:, :3, :3].transpose(1, 2)) + inv_c[:, :3, 3].unsqueeze(1)
        zc = pts_c[..., 2]
        in_view = (
            (zc > 0.08)
            & (zc < 3.50)
            & ((pts_c[..., 0] / zc.clamp(min=1e-4)).abs() <= self._tan_h)
            & ((pts_c[..., 1] / zc.clamp(min=1e-4)).abs() <= self._tan_v)
        )
        return in_view.float().mean(dim=-1)

    @torch.no_grad()
    def select_slots(
        self,
        *,
        cutoff_frame: int,
        memory_bin: int,
        query_c2w: Optional[torch.Tensor] = None,
        recent_window: int = 64,
    ) -> torch.Tensor:
        """Select up to `memory_bin` chronologically ordered slot indices strictly before `cutoff_frame`.

        When active history exceeds `memory_bin`:
          - Tier 1 keeps the latest `recent_window` slots verbatim.
          - Tier 2 selects contiguous 4-frame atomic blocks from older history by max
            3D-frustum co-visibility (falling back to oldest-recency tie-break), then
            sorts the union strictly oldest-to-newest.
        """
        if self.count == 0:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        fids = self.frame_ids[: self.count]
        valid = torch.nonzero((fids >= 0) & (fids < int(cutoff_frame)), as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        order = torch.argsort(fids.index_select(0, valid))
        chron_slots = valid.index_select(0, order)
        n = int(chron_slots.numel())
        budget = int(memory_bin)
        if n <= budget:
            return chron_slots

        tier1_len = min(int(recent_window), budget)
        tier1_slots = chron_slots[n - tier1_len :]
        older_slots = chron_slots[: n - tier1_len]
        tier2_budget = budget - tier1_len
        if tier2_budget <= 0 or older_slots.numel() == 0:
            return tier1_slots

        blk = max(1, self.atomic_block_frames)
        n_full_blocks = int(older_slots.numel()) // blk
        max_blocks = tier2_budget // blk
        if n_full_blocks == 0 or max_blocks == 0:
            take = min(tier2_budget, int(older_slots.numel()))
            picked = torch.cat((older_slots[-take:], tier1_slots), dim=0)
            return picked

        blocks = older_slots[: n_full_blocks * blk].reshape(n_full_blocks, blk)
        if query_c2w is not None:
            flat_ov = self.frustum_covisibility(query_c2w, blocks.reshape(-1)).reshape(n_full_blocks, blk)
            # Combine max frustum overlap with slight recency preference for tie-breaking
            recency = torch.linspace(0.0, 1e-3, n_full_blocks, device=self.device)
            scores = flat_ov.max(dim=-1).values + recency
            k_blk = min(max_blocks, n_full_blocks)
            top_idx = torch.topk(scores, k=k_blk, largest=True, sorted=False).indices
            top_idx = torch.sort(top_idx).values
            tier2_slots = blocks.index_select(0, top_idx).reshape(-1)
        else:
            k_blk = min(max_blocks, n_full_blocks)
            tier2_slots = blocks[-k_blk:].reshape(-1)

        combined = torch.cat((tier2_slots, tier1_slots), dim=0)
        final_order = torch.argsort(self.frame_ids.index_select(0, combined))
        return combined.index_select(0, final_order)

    @torch.no_grad()
    def pack_slots(
        self,
        *,
        selected_slots: torch.Tensor,
        memory_bin: int,
        anchor_c2w: torch.Tensor,
        target_c2ws: torch.Tensor,
        target_frame_ids: Sequence[int],
        target_kp_latents: torch.Tensor,
        prompt_emb: torch.Tensor,
        gauge_anchor_c2w: Optional[torch.Tensor] = None,
        gauge_origin_fid: Optional[float] = None,
    ) -> dict[str, torch.Tensor]:
        """Pack selected memory slots + target conditioning into `WanVideoMemoryPipeline.forward` kwargs."""
        ref_c2w = anchor_c2w if gauge_anchor_c2w is None else gauge_anchor_c2w
        origin_fid = float(target_frame_ids[0]) if gauge_origin_fid is None else float(gauge_origin_fid)

        memory_bin = int(memory_bin)
        n_val = int(selected_slots.numel())
        if n_val > memory_bin:
            selected_slots = selected_slots[-memory_bin:]
            n_val = memory_bin
        pad = memory_bin - n_val
        c, h, w = self.latent_shape

        ctx_rgb = torch.zeros((1, c, memory_bin, h, w), dtype=self.dtype, device=self.device)
        ctx_kp = torch.zeros((1, c, memory_bin, h, w), dtype=self.dtype, device=self.device)
        ctx_pose = self._eye12.expand(memory_bin, -1).clone()
        ctx_fids = torch.full((memory_bin,), NEG_INF_FRAME, dtype=torch.float32, device=self.device)
        ctx_mask = torch.zeros((memory_bin,), dtype=torch.bool, device=self.device)

        if n_val > 0:
            ctx_rgb[0, :, pad:].copy_(self.rgb_latents.index_select(0, selected_slots).permute(1, 0, 2, 3))
            ctx_kp[0, :, pad:].copy_(self.kp_latents.index_select(0, selected_slots).permute(1, 0, 2, 3))
            ctx_pose[pad:].copy_(self._relative_poses(ref_c2w, self.c2ws.index_select(0, selected_slots)))
            ctx_fids[pad:].copy_(self.frame_ids.index_select(0, selected_slots).float())
            ctx_mask[pad:] = True

        ctx_offsets = torch.where(ctx_mask, ctx_fids - origin_fid, torch.zeros_like(ctx_fids))
        tgt_pose = self._relative_poses(ref_c2w, target_c2ws).unsqueeze(0)
        tgt_fids = torch.tensor([float(f) for f in target_frame_ids], dtype=torch.float32, device=self.device).unsqueeze(0)
        tgt_offsets = tgt_fids - origin_fid

        return {
            "context": prompt_emb.to(device=self.device, non_blocking=True),
            "context_latents": ctx_rgb,
            "context_keypoint_latents": ctx_kp,
            "context_pose": ctx_pose.unsqueeze(0),
            "context_frame_indices": ctx_fids.unsqueeze(0),
            "context_valid_mask": ctx_mask.unsqueeze(0),
            "context_time_offsets": ctx_offsets.unsqueeze(0),
            "target_keypoint_latents": target_kp_latents.to(device=self.device, dtype=self.dtype, non_blocking=True),
            "target_pose": tgt_pose,
            "target_frame_indices": tgt_fids,
            "target_time_offsets": tgt_offsets,
        }
