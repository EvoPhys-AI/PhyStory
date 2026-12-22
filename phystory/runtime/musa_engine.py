"""Native Moore Threads MTT S5000 (MUSA MP31) streaming engine for PhyStory.

Enforces MUSA MP31 numerical & runtime invariants:
  - Stateless BF16 `FastWanVAE` with `channels_last_3d` (no `torch.compile` overhead)
  - Strict CPU FP64 relative SE(3) poses -> FP32 (zero MUSA GPU FP64)
  - Pre-allocated GPU-resident `MusaMemoryPool` for zero-stack/cat memory packing
  - Fast cached target-only step runner (Steps 1..N-1) backed by zero-copy MATE varlen
    sparse attention (`phystory.kernels.musa.sparse_musa`) and MP31 TileLang P4-D kernels
    (`phystory.kernels.musa.flowdelta_musa`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from phystory.attention.camera_hand import IDENTITY_RELATIVE_POSE, NEG_INF_FRAME, relative_pose12_cpu_f64
from .engine import PhyStoryEngine


class MusaMemoryPool:
    """Pre-allocated MUSA GPU memory pool avoiding per-chunk host/device scatter-gathers."""

    def __init__(
        self,
        *,
        max_slots: int,
        memory_bin: int,
        latent_shape: tuple[int, int, int],
        device: str | torch.device = "musa:0",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.max_slots = int(max_slots)
        self.memory_bin = int(memory_bin)
        self.c, self.h, self.w = (int(v) for v in latent_shape)
        self.device = torch.device(device)
        self.dtype = dtype

        self.rgb_buf = torch.empty((self.max_slots, self.c, self.h, self.w), device=self.device, dtype=self.dtype)
        self.kp_buf = torch.empty((self.max_slots, self.c, self.h, self.w), device=self.device, dtype=self.dtype)
        self.c2w_cpu = torch.empty((self.max_slots, 4, 4), dtype=torch.float32)
        self.fids: list[int] = []
        self.count = 0

        self.out_rgb = torch.zeros((1, self.c, self.memory_bin, self.h, self.w), device=self.device, dtype=self.dtype)
        self.out_kp = torch.zeros((1, self.c, self.memory_bin, self.h, self.w), device=self.device, dtype=self.dtype)
        self.out_pose = torch.empty((1, self.memory_bin, 12), device=self.device, dtype=torch.float32)
        self.out_fids = torch.empty((1, self.memory_bin), device=self.device, dtype=torch.float32)
        self.out_mask = torch.empty((1, self.memory_bin), device=self.device, dtype=torch.bool)
        self._eye_cpu = torch.tensor(IDENTITY_RELATIVE_POSE, dtype=torch.float32).view(1, 12)

    def append(
        self,
        fid: int,
        rgb_lat_chw: torch.Tensor,
        kp_lat_chw: Optional[torch.Tensor],
        c2w_44: torch.Tensor,
    ) -> None:
        if self.count >= self.max_slots:
            raise RuntimeError(f"MusaMemoryPool overflow: count={self.count} >= max_slots={self.max_slots}.")
        idx = self.count
        self.rgb_buf[idx].copy_(rgb_lat_chw.to(device=self.device, dtype=self.dtype, non_blocking=True))
        if kp_lat_chw is None:
            self.kp_buf[idx].zero_()
        else:
            self.kp_buf[idx].copy_(kp_lat_chw.to(device=self.device, dtype=self.dtype, non_blocking=True))
        self.c2w_cpu[idx].copy_(c2w_44.detach().cpu().float())
        self.fids.append(int(fid))
        self.count += 1

    def pack_fifo(
        self,
        *,
        cutoff: int,
        anchor_c2w: torch.Tensor,
        target_c2ws: torch.Tensor,
        target_ids: Sequence[int],
        hand_lat: torch.Tensor,
        prompt: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        valid_pos = [i for i, fid in enumerate(self.fids) if fid < int(cutoff)][-self.memory_bin :]
        n_val = len(valid_pos)
        pad = self.memory_bin - n_val

        if pad > 0:
            self.out_rgb[:, :, :pad].zero_()
            self.out_kp[:, :, :pad].zero_()
        if n_val > 0:
            idx_t = torch.tensor(valid_pos, dtype=torch.long, device=self.device)
            self.out_rgb[0, :, pad:].copy_(self.rgb_buf.index_select(0, idx_t).permute(1, 0, 2, 3))
            self.out_kp[0, :, pad:].copy_(self.kp_buf.index_select(0, idx_t).permute(1, 0, 2, 3))

        idx_cpu = torch.tensor(valid_pos, dtype=torch.long)
        ctx_pose_val = (
            relative_pose12_cpu_f64(anchor_c2w, self.c2w_cpu.index_select(0, idx_cpu))
            if n_val > 0
            else torch.empty((0, 12), dtype=torch.float32)
        )
        if pad > 0:
            ctx_pose_full = torch.cat([self._eye_cpu.expand(pad, -1), ctx_pose_val], dim=0)
            ctx_fids_full = torch.cat(
                [
                    torch.full((pad,), NEG_INF_FRAME, dtype=torch.float32),
                    torch.tensor([self.fids[i] for i in valid_pos], dtype=torch.float32),
                ],
                dim=0,
            )
            ctx_mask_full = torch.cat(
                [torch.zeros((pad,), dtype=torch.bool), torch.ones((n_val,), dtype=torch.bool)], dim=0
            )
        else:
            ctx_pose_full = ctx_pose_val
            ctx_fids_full = torch.tensor([self.fids[i] for i in valid_pos], dtype=torch.float32)
            ctx_mask_full = torch.ones((n_val,), dtype=torch.bool)

        self.out_pose[0].copy_(ctx_pose_full, non_blocking=True)
        self.out_fids[0].copy_(ctx_fids_full, non_blocking=True)
        self.out_mask[0].copy_(ctx_mask_full, non_blocking=True)

        tgt_pose = relative_pose12_cpu_f64(anchor_c2w, target_c2ws).unsqueeze(0).to(device=self.device, non_blocking=True)
        tgt_fids = torch.tensor(list(target_ids), dtype=torch.float32).unsqueeze(0).to(device=self.device, non_blocking=True)

        return {
            "context": prompt,
            "context_latents": self.out_rgb,
            "context_keypoint_latents": self.out_kp,
            "context_pose": self.out_pose,
            "context_frame_indices": self.out_fids,
            "context_valid_mask": self.out_mask,
            "target_keypoint_latents": hand_lat,
            "target_pose": tgt_pose,
            "target_frame_indices": tgt_fids,
        }


class PhyStoryMusaEngine(PhyStoryEngine):
    """Specialized Moore Threads MTT S5000 (MUSA MP31) PhyStory streaming engine."""

    def __init__(
        self,
        checkpoint: str | Path = "EvoPhys-AI/PhyStory",
        *,
        subfolder: Optional[str] = "PhyStory-Streaming-5B",
        vae_path: Optional[str | Path] = None,
        device: str = "musa:0",
        epoch_gauge_chunks: int = 0,
    ):
        super().__init__(
            checkpoint=checkpoint,
            subfolder=subfolder,
            vae_path=vae_path,
            device=device,
            compile_vae=False,
            dynamic_reroute=False,
            epoch_gauge_chunks=epoch_gauge_chunks,
        )
