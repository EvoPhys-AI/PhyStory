"""Optional Epoch-Gauge amortized Step-0 prefill controller for real-time streaming.

Locks a periodic reference gauge `(epoch_anchor_c2w, epoch_origin_fid)` across
`epoch_chunks` consecutive chunks (default `E=4`):
  - Chunk `c == 0`: full Step-0 prefill capturing 23 FlowDelta terminal FP32 states,
    last-3-frame raw pre-conv QKV tails, and 7 RoutedSparseAttention memory payloads.
  - Chunks `c = 1 .. E-1`: reuses frozen long-memory states/KV and updates only the
    new 2 fps delta frames added since `c == 0` (or runs pure target Step-0 when no
    new memory frames arrived), triggering early pose-gated refresh on large head
    rotations/translations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Sequence

import torch

from diffsynth.models.wan_video_dit import modulate
from phystory.attention.memory_cache import ClipMemoryCache, ClipPrefix, target_attention, target_block
from phystory.attention.sparse_routing import SparseClipPayload


def compute_static_r_max(
    epoch_chunks: int,
    chunk_latents: int,
    memory_fps: float = 2.0,
    source_fps: float = 30.0,
) -> int:
    max_new = math.ceil(float(epoch_chunks * 4 * chunk_latents) * memory_fps / source_fps)
    return max(4, math.ceil(max_new / 4.0) * 4)


@dataclass
class EpochGaugeConfig:
    epoch_chunks: int = 4
    m_long: int = 160
    chunk_latents: int = 4
    r_max: int = 0
    max_rot_deg: float = 18.0
    max_trans_m: float = 0.18

    def __post_init__(self) -> None:
        if self.r_max <= 0:
            self.r_max = compute_static_r_max(self.epoch_chunks, self.chunk_latents)
        if self.m_long % 4 != 0 or self.r_max % 4 != 0:
            raise ValueError(f"m_long ({self.m_long}) and r_max ({self.r_max}) must be multiples of 4.")


def se3_pose_delta(ref_c2w: torch.Tensor, cur_c2w: torch.Tensor) -> tuple[float, float]:
    """Compute `(rot_deg, trans_m)` between two 4x4 c2w matrices."""
    r_ref = ref_c2w[:3, :3].float()
    r_cur = cur_c2w[:3, :3].float()
    tr = float((r_ref.transpose(0, 1) @ r_cur).trace().item())
    cos_a = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    rot_deg = math.degrees(math.acos(cos_a))
    trans_m = float(torch.linalg.norm(cur_c2w[:3, 3].float() - ref_c2w[:3, 3].float()).item())
    return rot_deg, trans_m


@torch.no_grad()
def run_cached_step_eager(
    dit,
    mc: ClipMemoryCache,
    context_emb: torch.Tensor,
    tgt_in: torch.Tensor,
    t_scalar: float,
) -> torch.Tensor:
    """Backend-agnostic target-only cached denoising step (Steps 1..N-1) for CUDA / MUSA / CPU."""
    device = tgt_in.device
    pref = mc.prefix.values
    ctx_tokens = int(mc.memory_tokens or 0)

    half_dim = int(dit.freq_dim) // 2
    inv_freq = torch.pow(
        torch.tensor(10000.0, dtype=torch.float32, device=device),
        -torch.arange(half_dim, dtype=torch.float32, device=device).div(half_dim),
    )
    ts2 = torch.tensor([0.0, float(t_scalar)], device=device, dtype=torch.float32)
    sinusoid = torch.outer(ts2, inv_freq)
    te_dtype = next(dit.time_embedding.parameters()).dtype
    tp_dtype = next(dit.time_projection.parameters()).dtype
    t_feat = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).to(dtype=te_dtype).unsqueeze(0)
    t_emb = dit.time_embedding(t_feat)
    t_mod = dit.time_projection(t_emb.to(dtype=tp_dtype)).unflatten(2, (6, dit.dim)).to(dtype=torch.bfloat16)
    t_emb_bf = t_emb.to(dtype=torch.bfloat16)

    x_p = dit.patchify(tgt_in.to(dtype=dit.patch_embedding.weight.dtype, device=device))
    f_tgt, h_tgt, w_tgt = int(x_p.shape[2]), int(x_p.shape[3]), int(x_p.shape[4])
    tgt_spatial = h_tgt * w_tgt
    t_grid = (f_tgt, h_tgt, w_tgt)
    x = x_p.flatten(2).transpose(1, 2).contiguous().to(dtype=torch.bfloat16)

    tgt_freqs = pref["freqs"][:, ctx_tokens:]
    cam_pose = pref["cam_emb"][1]
    tgt_hand = pref["aligned_keypoint_tokens"][:, ctx_tokens:]
    tgt_mask = torch.ones((1, f_tgt * tgt_spatial), dtype=torch.bool, device=device)
    ctx_src = pref.get("context")
    if ctx_src is None:
        if int(context_emb.shape[-1]) != int(dit.dim):
            ctx_src = dit.text_embedding(context_emb.to(dtype=next(dit.text_embedding.parameters()).dtype))
        else:
            ctx_src = context_emb
    ctx_bf = ctx_src.to(dtype=torch.bfloat16)

    for idx, block in enumerate(dit.blocks):
        entry = mc.layers[idx]
        vals = (block.modulation + t_mod).chunk(6, dim=2)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (v.squeeze(2) for v in vals)
        hidden = modulate(block.norm1(x), shift_msa, scale_msa, tgt_spatial)
        if hasattr(block, "cam_encoder"):
            hidden = hidden + block._expand_camera_embedding(hidden, cam_pose)
        if hasattr(block, "hand_fusion"):
            hidden = block.hand_fusion(hidden, tgt_hand)
        out_a = target_attention(block.self_attn, hidden, tgt_freqs, tgt_mask, entry, t_grid)
        if hasattr(block, "projector"):
            out_a = block.projector(out_a)
        x = block.gate(x, gate_msa, out_a, tgt_spatial)
        x = x + block.cross_attn(block.norm3(x), ctx_bf, query_mask=None)
        hidden = modulate(block.norm2(x), shift_mlp, scale_mlp, tgt_spatial)
        x = block.gate(x, gate_mlp, block.ffn(hidden), tgt_spatial)

    x_tgt = dit.head(x, t_emb_bf, time_group_split=tgt_spatial)
    return dit.unpatchify(x_tgt, t_grid)


@dataclass
class EpochSnapshot:
    epoch_anchor_c2w: torch.Tensor
    epoch_origin_fid: float
    m_long_slots: tuple[int, ...]
    flowdelta_states: dict[int, torch.Tensor] = field(default_factory=dict)
    sparse_payloads: dict[int, SparseClipPayload] = field(default_factory=dict)
    chunks_used: int = 0


class EpochGaugeController:
    """Manages periodic Epoch-Gauge Step-0 refresh (`c == 0`) and fast reuse (`c = 1..E-1`)."""

    def __init__(self, pipe, cfg: Optional[EpochGaugeConfig] = None):
        self.pipe = pipe
        self.dit = pipe.dit
        self.cfg = cfg or EpochGaugeConfig()
        self.snapshot: Optional[EpochSnapshot] = None
        self.stats = {"refresh_calls": 0, "pose_gate_refreshes": 0, "reuse_calls": 0}

    def reset(self) -> None:
        self.snapshot = None

    def should_refresh(self, cur_c2w: torch.Tensor, *, use_pose_gate: bool = True) -> tuple[bool, str]:
        snap = self.snapshot
        if snap is None:
            return True, "init"
        if snap.chunks_used >= self.cfg.epoch_chunks:
            return True, "epoch_limit"
        if use_pose_gate and (self.cfg.max_rot_deg > 0.0 or self.cfg.max_trans_m > 0.0):
            rot_deg, trans_m = se3_pose_delta(snap.epoch_anchor_c2w, cur_c2w)
            if (self.cfg.max_rot_deg > 0.0 and rot_deg > self.cfg.max_rot_deg) or (
                self.cfg.max_trans_m > 0.0 and trans_m > self.cfg.max_trans_m
            ):
                self.stats["pose_gate_refreshes"] += 1
                return True, f"pose_gate(rot={rot_deg:.1f}deg,trans={trans_m:.2f}m)"
        return False, "reuse"

    @torch.no_grad()
    def step0_refresh(
        self,
        *,
        arena,
        m_long_slots: torch.Tensor,
        anchor_c2w: torch.Tensor,
        target_c2ws: torch.Tensor,
        target_frame_ids: Sequence[int],
        target_kp_latents: torch.Tensor,
        prompt_emb: torch.Tensor,
        target_latents: torch.Tensor,
        timestep: torch.Tensor,
        mc: ClipMemoryCache,
    ) -> torch.Tensor:
        """Execute full `c == 0` Step-0 prefill and capture the epoch snapshot."""
        origin_fid = float(target_frame_ids[0])
        dit_kwargs = arena.pack_slots(
            selected_slots=m_long_slots,
            memory_bin=self.cfg.m_long,
            anchor_c2w=anchor_c2w,
            target_c2ws=target_c2ws,
            target_frame_ids=target_frame_ids,
            target_kp_latents=target_kp_latents,
            prompt_emb=prompt_emb,
            gauge_anchor_c2w=anchor_c2w,
            gauge_origin_fid=origin_fid,
        )
        pred = self.pipe.forward(
            memory_cache=mc,
            target_latents=target_latents,
            timestep=timestep,
            **dit_kwargs,
        )
        fd_states = {}
        sp_payloads = {}
        for idx, entry in enumerate(mc.layers):
            if entry.kind == "flowdelta":
                fd_states[idx] = entry.state.detach().clone()
            elif entry.kind == "routed_sparse":
                sp_payloads[idx] = entry.sparse
        self.snapshot = EpochSnapshot(
            epoch_anchor_c2w=anchor_c2w.detach().clone(),
            epoch_origin_fid=origin_fid,
            m_long_slots=tuple(int(x) for x in m_long_slots.tolist()),
            flowdelta_states=fd_states,
            sparse_payloads=sp_payloads,
            chunks_used=1,
        )
        self.stats["refresh_calls"] += 1
        return pred

    @torch.no_grad()
    def step0_reuse(
        self,
        *,
        arena,
        target_c2ws: torch.Tensor,
        target_frame_ids: Sequence[int],
        target_kp_latents: torch.Tensor,
        prompt_emb: torch.Tensor,
        target_latents: torch.Tensor,
        timestep: torch.Tensor,
        mc: ClipMemoryCache,
    ) -> torch.Tensor:
        """Execute fast target-only Step-0 reusing the epoch snapshot under the locked gauge."""
        snap = self.snapshot
        if snap is None:
            raise RuntimeError("step0_reuse called before step0_refresh.")
        dit = self.dit
        device = target_latents.device
        dtype = dit.blocks[0].self_attn.q.weight.dtype

        from einops import rearrange
        from phystory.attention.layout import VAE_TEMPORAL_STRIDE, _rope_at_positions

        tgt_pose = arena._relative_poses(snap.epoch_anchor_c2w, target_c2ws).unsqueeze(0).to(dtype)
        tgt_fids = torch.tensor([[float(f) for f in target_frame_ids]], dtype=torch.float32, device=device)
        tgt_pos = (tgt_fids - snap.epoch_origin_fid) / float(VAE_TEMPORAL_STRIDE)

        text_ctx = dit.text_embedding(prompt_emb.to(device=device, dtype=dit.text_embedding[0].weight.dtype))
        text_ctx = text_ctx.to(dtype=dtype)

        tgt_p = dit.patchify(target_latents.to(device=device, dtype=dit.patch_embedding.weight.dtype))
        f_tgt, h_tgt, w_tgt = int(tgt_p.shape[2]), int(tgt_p.shape[3]), int(tgt_p.shape[4])
        tgt_spatial = h_tgt * w_tgt
        t_grid = (f_tgt, h_tgt, w_tgt)
        x = rearrange(tgt_p, "b c f h w -> b (f h w) c").contiguous().to(dtype=dtype)

        tgt_kp = dit.target_keypoint_tokenizer(target_kp_latents.to(device=device, dtype=dit.target_keypoint_tokenizer.weight.dtype))
        tgt_kp = rearrange(tgt_kp, "b c f h w -> b (f h w) c").contiguous().to(dtype=dtype)

        temporal = _rope_at_positions(dit.freqs[0], tgt_pos)
        tgt_freqs = torch.cat(
            [
                temporal[:, :, None, None].expand(1, f_tgt, h_tgt, w_tgt, -1),
                dit.freqs[1][:h_tgt].to(device)[None, None, :, None].expand(1, f_tgt, h_tgt, w_tgt, -1),
                dit.freqs[2][:w_tgt].to(device)[None, None, None, :].expand(1, f_tgt, h_tgt, w_tgt, -1),
            ],
            dim=-1,
        ).reshape(1, f_tgt * tgt_spatial, 1, -1)

        t_emb, t_mod = self.pipe._build_time_embeddings(0, f_tgt, tgt_spatial, timestep, compact=True, batch_size=1)
        t_emb = t_emb.to(device=device, dtype=dtype)
        t_mod = t_mod.to(device=device, dtype=dtype)
        tgt_mask = torch.ones((1, f_tgt * tgt_spatial), dtype=torch.bool, device=device)

        mc.signature = ("epoch_reuse", id(snap), snap.chunks_used)
        mc.memory_tokens = 0
        mc.prefix = ClipPrefix(mc.signature)
        mc.prefix.values.update(
            freqs=tgt_freqs,
            cam_emb=(tgt_pose, tgt_pose),
            aligned_keypoint_tokens=tgt_kp,
            context=text_ctx,
        )
        mc.prefix.ready = True
        mc.next_layer = 0
        mc.active = True

        for idx, block in enumerate(dit.blocks):
            entry = mc.layer(idx)
            if idx in snap.flowdelta_states:
                entry.capture_state(snap.flowdelta_states[idx])
            else:
                entry.capture_sparse(snap.sparse_payloads[idx])
            x = target_block(
                block,
                x,
                text_ctx,
                t_mod,
                tgt_freqs,
                entry=entry,
                cam_pose=tgt_pose,
                hand_tokens=tgt_kp,
                token_valid_mask=tgt_mask,
                time_group_split=tgt_spatial,
                target_grid=t_grid,
            )

        x_tgt = dit.head(x, t_emb, time_group_split=tgt_spatial)
        mc.finish()
        snap.chunks_used += 1
        self.stats["reuse_calls"] += 1
        return dit.unpatchify(x_tgt, t_grid)
