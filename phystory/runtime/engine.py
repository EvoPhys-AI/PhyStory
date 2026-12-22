"""Unified PhyStory inference engine supporting PhyStory-Base-5B and PhyStory-Streaming-5B."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Optional, Sequence

import numpy as np
import torch

from diffsynth.core import ModelConfig
from diffsynth.pipelines.wan_video_memory import WanVideoMemoryPipeline
from phystory.attention.camera_hand import ANCHOR_LENGTH, MEMORY_SAMPLE_FPS, SOURCE_FPS, rounded_frame_stride
from phystory.attention.memory_cache import ClipMemoryCache, ClipRouteCache
from phystory.config import PhyStoryConfig
from phystory.model_loader import load_phystory_dit

from .epoch_gauge import EpochGaugeConfig, EpochGaugeController, run_cached_step_eager
from .memory_arena import PagedMemoryArena
from .vae_stream import FastWanVAE


def _auto_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device("musa:0")
    return torch.device("cpu")


def build_flow_matching_sigmas(
    num_steps: int,
    shift: float = 5.0,
    custom_sigmas: Optional[tuple[float, ...]] = None,
) -> list[float]:
    """Build shifted Flow-Matching sigma schedule `[sigma_0, ..., 0.0]`."""
    if custom_sigmas is not None:
        vals = [float(s) for s in custom_sigmas]
        if vals[-1] != 0.0:
            vals.append(0.0)
        return vals
    ts = np.linspace(1.0, 0.0, int(num_steps) + 1, dtype=np.float64)
    shifted = (shift * ts) / (1.0 + (shift - 1.0) * ts)
    shifted[-1] = 0.0
    return [float(s) for s in shifted]


@dataclass
class RolloutResult:
    frames_u8: np.ndarray  # (T, H, W, 3) uint8 RGB
    latents: list[torch.Tensor]
    chunk_times_s: list[float]
    total_time_s: float


class PhyStoryEngine:
    """Single-device inference engine for PhyStory-Base-5B and PhyStory-Streaming-5B.

    Supports CUDA (H100 / B200 / RTX PRO 6000), Moore Threads MUSA (MTT S5000),
    and CPU reference execution. Uses Step-0 ClipMemoryCache reuse, stateless
    BF16 Wan2.2 VAE encoding/decoding, and FP32 Euler Flow Matching integration.
    """

    def __init__(
        self,
        checkpoint: str | Path = "EvoPhys-AI/PhyStory",
        *,
        subfolder: Optional[str] = "PhyStory-Base-5B",
        vae_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        compile_vae: bool = False,
        dynamic_reroute: bool = False,
        epoch_gauge_chunks: int = 0,
    ):
        os.environ.setdefault("PHYSTORY_TARGET_ONLY_HEAD", "1")
        os.environ.setdefault("PHYSTORY_TARGET_ONLY_LAST_BLOCK", "1")
        os.environ.setdefault("PHYSTORY_COMPACT_TIME", "1")
        os.environ.setdefault("PHYSTORY_MASK_MEMORY_TO_TARGET", "1")

        self.device = _auto_device(device)
        self.dtype = torch.bfloat16
        self.dit, self.config = load_phystory_dit(checkpoint, subfolder=subfolder, device=self.device, strict=True)

        for idx in self.config.sparse_layers:
            self.dit.blocks[idx].self_attn.dynamic_reroute = bool(dynamic_reroute)

        self.pipe = WanVideoMemoryPipeline(device=str(self.device), torch_dtype=self.dtype)
        self.pipe.dit = self.dit

        self.vae: Optional[FastWanVAE] = None
        if vae_path is not None:
            vae_pipe = WanVideoMemoryPipeline.from_pretrained(
                torch_dtype=self.dtype,
                device=str(self.device),
                model_configs=[ModelConfig(path=str(vae_path))],
                tokenizer_config=None,
            )
            self.pipe.vae = vae_pipe.vae
            self.vae = FastWanVAE(
                vae_pipe.vae,
                device=self.device,
                dtype=self.dtype,
                compile_vae=compile_vae,
            )

        self.epoch_gauge: Optional[EpochGaugeController] = None
        if int(epoch_gauge_chunks) > 1:
            eg_cfg = EpochGaugeConfig(
                epoch_chunks=int(epoch_gauge_chunks),
                m_long=self.config.conditioning.active_memory_slots[0]
                if self.config.conditioning.active_memory_slots
                else 160,
                chunk_latents=self.config.conditioning.chunk_latents,
            )
            self.epoch_gauge = EpochGaugeController(self.pipe, eg_cfg)

    def _null_prompt_embedding(self, prompt_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """PhyStory checkpoints are action-conditioned (`text_conditioning=false`)."""
        if isinstance(prompt_emb, dict) and "context" in prompt_emb:
            prompt_emb = prompt_emb["context"]
        if prompt_emb is not None:
            return prompt_emb.to(device=self.device, dtype=self.dtype)
        return torch.zeros((1, 512, 4096), device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def denoise_chunk(
        self,
        *,
        dit_kwargs: dict[str, torch.Tensor],
        anchor_latent: torch.Tensor,
        chunk_latents: int,
        sigmas: Sequence[float],
        seed: Optional[int] = None,
        use_fast_cached_step: bool = True,
        step0_runner=None,
    ) -> torch.Tensor:
        """Denoise one chunk of `chunk_latents` future latent frames with Step-0 caching."""
        _, c, _, h, w = anchor_latent.shape
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))
        x = torch.randn((1, c, int(chunk_latents), h, w), generator=gen, dtype=torch.float32).to(self.device)
        anchor = anchor_latent.to(device=self.device, dtype=self.dtype)

        mc = ClipMemoryCache(len(self.dit.blocks))
        routes = ClipRouteCache(len(self.dit.blocks))
        try:
            for step_idx in range(len(sigmas) - 1):
                sigma = float(sigmas[step_idx])
                sigma_next = float(sigmas[step_idx + 1])
                dt = sigma_next - sigma
                t_val = sigma * 1000.0
                tgt_in = torch.cat([anchor, x.to(dtype=self.dtype)], dim=2)

                if step_idx == 0 and step0_runner is not None:
                    ts = torch.tensor([t_val], device=self.device, dtype=torch.float32)
                    v_pred = step0_runner(tgt_in, ts, mc)
                elif step_idx == 0 or not use_fast_cached_step:
                    ts = torch.tensor([t_val], device=self.device, dtype=torch.float32)
                    v_pred = self.pipe.forward(
                        memory_cache=mc,
                        route_cache=routes,
                        target_latents=tgt_in,
                        timestep=ts,
                        **dit_kwargs,
                    )
                else:
                    v_pred = run_cached_step_eager(
                        self.dit,
                        mc,
                        dit_kwargs["context"],
                        tgt_in,
                        t_val,
                    )
                # FP32 Euler Flow-Matching update on predicted future latents
                x = x + dt * v_pred[:, :, ANCHOR_LENGTH:].float()
        finally:
            mc.close()
            routes.close()
        return x.to(dtype=self.dtype)

    @torch.no_grad()
    def generate_rollout(
        self,
        *,
        initial_frame_u8: np.ndarray,
        c2ws: np.ndarray,
        keypoint_frames_u8: Optional[np.ndarray] = None,
        prompt_emb: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        sigmas: Optional[Sequence[float]] = None,
        memory_bin: Optional[int] = None,
        seed: int = 0,
    ) -> RolloutResult:
        """Run an autoregressive multi-chunk rollout from an initial RGB frame + camera trajectory."""
        if self.vae is None:
            raise RuntimeError("generate_rollout requires `vae_path` to be provided when initializing PhyStoryEngine.")

        t0_all = time.perf_counter()
        chunk_latents = int(self.config.conditioning.chunk_latents)
        chunk_frames = int(self.config.conditioning.chunk_frames)
        memory_stride = rounded_frame_stride(SOURCE_FPS, MEMORY_SAMPLE_FPS)
        total_frames = int(c2ws.shape[0])
        num_chunks = (total_frames - 1) // chunk_frames
        if num_chunks < 1:
            raise ValueError(f"Need at least {chunk_frames + 1} camera frames, got {total_frames}.")

        if sigmas is None:
            sigmas = build_flow_matching_sigmas(
                num_steps=num_steps or self.config.sampling.num_inference_steps,
                shift=self.config.sampling.timestep_shift,
                custom_sigmas=self.config.sampling.sigmas if num_steps is None else None,
            )

        mem_slots = int(
            memory_bin
            if memory_bin is not None
            else (
                self.config.conditioning.active_memory_slots[0]
                if self.config.conditioning.active_memory_slots
                else 128
            )
        )
        c2ws_t = torch.as_tensor(c2ws, dtype=torch.float32, device=self.device)
        prompt = self._null_prompt_embedding(prompt_emb)

        init_u8 = torch.as_tensor(initial_frame_u8, dtype=torch.uint8, device=self.device)
        seed_lat = self.vae.encode_u8_frames_batched(init_u8.unsqueeze(0))  # (1, 48, H_lat, W_lat)
        c, h_lat, w_lat = int(seed_lat.shape[1]), int(seed_lat.shape[2]), int(seed_lat.shape[3])

        arena = PagedMemoryArena(
            (c, h_lat, w_lat),
            device=self.device,
            dtype=self.dtype,
            atomic_block_frames=self.config.conditioning.atomic_block_frames,
        )
        init_kp_lat = None
        if keypoint_frames_u8 is not None:
            kp0 = torch.as_tensor(keypoint_frames_u8[0], dtype=torch.uint8, device=self.device)
            init_kp_lat = self.vae.encode_u8_frames_batched(kp0.unsqueeze(0))[0]
        arena.put(0, seed_lat[0], init_kp_lat, c2ws_t[0])

        all_frames = [init_u8.cpu().numpy()]
        all_latents = [seed_lat[0].unsqueeze(1).cpu()]
        chunk_times: list[float] = []
        anchor_latent = seed_lat.unsqueeze(2)  # (1, 48, 1, H_lat, W_lat)
        boundary_rgb_lat = anchor_latent
        if self.epoch_gauge is not None:
            self.epoch_gauge.reset()
            if mem_slots % 4 == 0:
                self.epoch_gauge.cfg.m_long = mem_slots

        for chunk_idx in range(num_chunks):
            tc0 = time.perf_counter()
            start_f = chunk_idx * chunk_frames
            anchor_pose_f = start_f if chunk_idx == 0 else start_f - 3
            pred_fids = [start_f + 1 + 4 * i for i in range(chunk_latents)]
            target_fids = [anchor_pose_f] + pred_fids
            target_c2ws = c2ws_t[torch.tensor(target_fids, dtype=torch.long, device=self.device)]

            if keypoint_frames_u8 is not None:
                kp_clip = torch.as_tensor(
                    keypoint_frames_u8[start_f : start_f + chunk_frames + 1],
                    dtype=torch.uint8,
                    device=self.device,
                )
                target_kp_lat = self.vae.encode_u8_video_clip(kp_clip)
            else:
                target_kp_lat = torch.zeros(
                    (1, c, 1 + chunk_latents, h_lat, w_lat), dtype=self.dtype, device=self.device
                )

            step0_runner = None
            if self.epoch_gauge is not None:
                need_refresh, _ = self.epoch_gauge.should_refresh(c2ws_t[anchor_pose_f])
                if need_refresh:
                    selected = arena.select_slots(
                        cutoff_frame=anchor_pose_f if chunk_idx > 0 else 1,
                        memory_bin=self.epoch_gauge.cfg.m_long,
                        query_c2w=c2ws_t[anchor_pose_f],
                        recent_window=self.config.conditioning.recent_window_slots,
                    )
                    dit_kwargs = {"context": prompt}
                    step0_runner = (
                        lambda tgt_in, ts, mc, _sel=selected, _anc=c2ws_t[anchor_pose_f], _tc=target_c2ws, _tf=target_fids, _tkp=target_kp_lat: self.epoch_gauge.step0_refresh(
                            arena=arena,
                            m_long_slots=_sel,
                            anchor_c2w=_anc,
                            target_c2ws=_tc,
                            target_frame_ids=_tf,
                            target_kp_latents=_tkp,
                            prompt_emb=prompt,
                            target_latents=tgt_in,
                            timestep=ts,
                            mc=mc,
                        )
                    )
                else:
                    dit_kwargs = {"context": prompt}
                    step0_runner = (
                        lambda tgt_in, ts, mc, _tc=target_c2ws, _tf=target_fids, _tkp=target_kp_lat: self.epoch_gauge.step0_reuse(
                            arena=arena,
                            target_c2ws=_tc,
                            target_frame_ids=_tf,
                            target_kp_latents=_tkp,
                            prompt_emb=prompt,
                            target_latents=tgt_in,
                            timestep=ts,
                            mc=mc,
                        )
                    )
            else:
                selected = arena.select_slots(
                    cutoff_frame=anchor_pose_f if chunk_idx > 0 else 1,
                    memory_bin=mem_slots,
                    query_c2w=c2ws_t[anchor_pose_f],
                    recent_window=self.config.conditioning.recent_window_slots,
                )
                dit_kwargs = arena.pack_slots(
                    selected_slots=selected,
                    memory_bin=mem_slots,
                    anchor_c2w=c2ws_t[anchor_pose_f],
                    target_c2ws=target_c2ws,
                    target_frame_ids=target_fids,
                    target_kp_latents=target_kp_lat,
                    prompt_emb=prompt,
                )

            pred_lat = self.denoise_chunk(
                dit_kwargs=dit_kwargs,
                anchor_latent=anchor_latent,
                chunk_latents=chunk_latents,
                sigmas=sigmas,
                seed=int(seed) + chunk_idx,
                step0_runner=step0_runner,
            )
            all_latents.append(pred_lat[0].cpu())

            decoded = self.vae.decode_clip_with_boundary(boundary_rgb_lat, pred_lat)
            rgb_u8 = self.vae.to_rgb_u8_gpu(decoded)  # (1 + chunk_frames, H, W, 3)
            new_frames = rgb_u8[1:]  # (chunk_frames, H, W, 3)
            all_frames.extend(new_frames.cpu().numpy())

            # Stateless single-frame feedback encode at 2 fps into PagedMemoryArena
            fb_local = [
                local_i
                for local_i in range(chunk_frames)
                if (start_f + 1 + local_i) % memory_stride == 0
            ]
            if fb_local:
                fb_idx_t = torch.tensor(fb_local, dtype=torch.long, device=self.device)
                fb_lats = self.vae.encode_u8_frames_batched(new_frames.index_select(0, fb_idx_t))
                fb_kp_lats = None
                if keypoint_frames_u8 is not None:
                    fb_kp_u8 = torch.as_tensor(
                        keypoint_frames_u8[[start_f + 1 + li for li in fb_local]],
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    fb_kp_lats = self.vae.encode_u8_frames_batched(fb_kp_u8)
                for k_i, li in enumerate(fb_local):
                    gf = start_f + 1 + li
                    arena.put(gf, fb_lats[k_i], None if fb_kp_lats is None else fb_kp_lats[k_i], c2ws_t[gf])

            # Next chunk's DiT anchor is the last predicted latent; VAE boundary is single-frame encoded RGB
            anchor_latent = pred_lat[:, :, -1:, :, :]
            boundary_rgb_lat = self.vae.encode_u8_frames_batched(new_frames[-1:].contiguous()).unsqueeze(2)
            chunk_times.append(time.perf_counter() - tc0)

        return RolloutResult(
            frames_u8=np.stack(all_frames, axis=0),
            latents=all_latents,
            chunk_times_s=chunk_times,
            total_time_s=time.perf_counter() - t0_all,
        )
