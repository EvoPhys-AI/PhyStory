"""Inference-only PhyStory Wan2.2 memory-augmented video pipeline."""

from __future__ import annotations

import math
import os
from contextlib import nullcontext
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from PIL import Image
from tqdm import tqdm

from phystory.attention.camera_hand import (
    ANCHOR_LENGTH,
    FRAMES_PER_SECTION,
    MEMORY_BINS,
    MEMORY_SAMPLE_FPS,
    NEG_INF_FRAME,
    PREDICT_FRAMES,
    SOURCE_FPS,
    TARGET_LENGTH,
    build_approximate_fps_frame_indices,
    chronological_context_order,
    compute_relative_pose,
    compute_relative_pose_from_matrices,
    frame_valid_mask,
    is_padding_frame,
    rounded_frame_stride,
    valid_frame_indices,
)
from phystory.attention.layout import (
    VAE_TEMPORAL_STRIDE,
    _rope_at_positions,
    build_hybrid_metadata,
    compute_context_rope,
    pad_for_3d_conv,
)
from phystory.attention.memory_cache import ClipMemoryCache, ClipRouteCache, target_block
from phystory.attention.sparse_routing import prepare_sparse_layout

from ..core import ModelConfig
from ..models.wan_memory_optim import memory_optimization_enabled
from ..models.wan_sparse_attention import (
    SparseAttentionProvider,
    build_sparse_attention_runtime,
)
from ..models.wan_video_dit import BlockProjector, HandTokenFusion, sinusoidal_embedding_1d
from .wan_video import WanVideoPipeline


def section_seed(seed, section_idx):
    return None if seed is None else int(seed) + int(section_idx)


def expand_context_valid_mask(
    context_valid_mask,
    batch_size: int,
    context_frames: int,
    context_spatial: int,
    target_tokens: int,
    device,
):
    if context_valid_mask is None:
        return None
    if context_valid_mask.ndim != 2 or tuple(context_valid_mask.shape) != (batch_size, context_frames):
        raise ValueError(
            f"context_valid_mask must have shape {(batch_size, context_frames)}, "
            f"got {tuple(context_valid_mask.shape)}."
        )
    frame_mask = context_valid_mask.to(device=device, dtype=torch.bool)
    context_token_mask = frame_mask.unsqueeze(-1).expand(-1, -1, context_spatial).reshape(batch_size, -1)
    target_token_mask = torch.ones((batch_size, target_tokens), dtype=torch.bool, device=device)
    return torch.cat([context_token_mask, target_token_mask], dim=1)


def select_temporal_binned_records(records, memory_max_size: int = 512):
    memory_max_size = int(memory_max_size)
    allowed_bins = [bucket for bucket in MEMORY_BINS if bucket <= memory_max_size]
    if not allowed_bins:
        raise ValueError(f"memory_max_size must be at least {MEMORY_BINS[0]}, got {memory_max_size}.")

    limit = allowed_bins[-1]
    ordered = sorted(
        enumerate(records),
        key=lambda item: (float(item[1]["time_position"]), item[0]),
    )[-limit:]
    real_count = len(ordered)
    bucket = next(
        (value for value in allowed_bins if value >= max(real_count, 1)),
        allowed_bins[-1],
    )
    selected = ordered[-bucket:]
    padding_count = bucket - real_count
    slots = [None] * padding_count + [record for _, record in selected]
    summary = {
        "mode": "temporal_binned",
        "candidate_count": len(records),
        "real_count": real_count,
        "bucket": bucket,
        "padding_count": padding_count,
        "memory_max_size": memory_max_size,
    }
    return slots, summary


class WanVideoMemoryPipeline(WanVideoPipeline):
    """Inference-only memory-conditioned Wan2.2 pipeline backing PhyStory."""

    @staticmethod
    def _module_dtype_device(module, fallback_dtype=None, fallback_device=None):
        if module is None:
            return fallback_dtype, fallback_device
        parameter = next(module.parameters(), None)
        if parameter is None:
            return fallback_dtype, fallback_device
        return parameter.dtype, parameter.device

    @staticmethod
    def _align_tensor_to_dtype_device(tensor, dtype=None, device=None):
        if tensor is None:
            return None
        kwargs = {}
        if dtype is not None:
            kwargs["dtype"] = dtype
        if device is not None:
            kwargs["device"] = device
        if not kwargs:
            return tensor
        if tensor.dtype == kwargs.get("dtype", tensor.dtype) and tensor.device == kwargs.get("device", tensor.device):
            return tensor
        return tensor.to(**kwargs)

    @classmethod
    def _align_tensor_to_module(cls, tensor, module, fallback_dtype=None, fallback_device=None):
        if tensor is None:
            return None
        dtype, device = cls._module_dtype_device(module, fallback_dtype, fallback_device)
        return cls._align_tensor_to_dtype_device(tensor, dtype=dtype, device=device)

    @classmethod
    def from_pretrained(cls, *args, tokenizer_config: Optional[ModelConfig] = None, **kwargs):
        if tokenizer_config is None:
            tokenizer_config = cls._infer_local_tokenizer_config(kwargs.get("model_configs", []))
        pipe = WanVideoPipeline.from_pretrained(*args, tokenizer_config=tokenizer_config, **kwargs)
        pipe.__class__ = cls
        return pipe

    @staticmethod
    def _infer_local_tokenizer_config(model_configs):
        for config in model_configs or []:
            path = getattr(config, "path", None)
            if path is None:
                continue
            candidate_paths = [path] if isinstance(path, str) else list(path)
            for candidate in candidate_paths:
                model_dir = candidate if os.path.isdir(candidate) else os.path.dirname(candidate)
                tokenizer_dir = os.path.join(model_dir, "google", "umt5-xxl")
                if os.path.isdir(tokenizer_dir):
                    return ModelConfig(path=tokenizer_dir)
        return None

    def encode_prompt(self, prompt):
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        prompt_emb = self.text_encoder(ids, mask)
        for i, seq_len in enumerate(seq_lens):
            prompt_emb[i, seq_len:] = 0
        return {"context": prompt_emb}

    def encode_video(self, input_video, tiled=False, tile_size=(34, 34), tile_stride=(18, 16)):
        return self.vae.encode(input_video, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)

    def decode_video(self, latents, tiled=False, tile_size=(34, 34), tile_stride=(18, 16)):
        return self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)

    def tensor2video(self, frames):
        if frames.dim() == 4:
            frames = frames.unsqueeze(0)
        return self.vae_output_to_video(frames)

    def denoising_model(self):
        return self.dit

    def set_sparse_attention_provider(
        self,
        provider: Optional[SparseAttentionProvider],
        *,
        recent_memory_frames: int = 8,
    ):
        if self.dit is None:
            raise ValueError("Cannot configure sparse attention before the DiT is loaded.")
        self.dit.set_sparse_attention_provider(provider)
        self._sparse_attention_recent_memory_frames = int(recent_memory_frames)
        return self

    def initialize_memory_modules(self, enable_keypoints: bool = True, pose_dim: int = 12):
        """Attach PhyStory camera, hand-skeleton, context-compressor, and block-projector modules."""
        pose_dim = int(pose_dim)
        dim = int(getattr(self.dit, "dim", self.dit.blocks[0].self_attn.q.weight.shape[0]))
        dtype = self.dit.patch_embedding.weight.dtype
        device = self.dit.patch_embedding.weight.device
        latent_channels = int(getattr(self.dit, "in_dim", self.dit.patch_embedding.weight.shape[1]))
        is_meta = device.type == "meta"

        for block in self.dit.blocks:
            if not hasattr(block, "cam_encoder") or tuple(block.cam_encoder.weight.shape) != (dim, pose_dim):
                block.cam_encoder = nn.Linear(pose_dim, dim, device=device, dtype=dtype)
                if not is_meta:
                    with torch.no_grad():
                        block.cam_encoder.weight.zero_()
                        block.cam_encoder.bias.zero_()
            if not hasattr(block, "projector") or tuple(block.projector.weight.shape) != (dim, dim):
                block.projector = BlockProjector(dim, dim, device=device, dtype=dtype)
                if not is_meta:
                    with torch.no_grad():
                        block.projector.weight.copy_(torch.eye(dim, device=device, dtype=dtype))
                        block.projector.bias.zero_()
            if enable_keypoints and (
                not hasattr(block, "hand_fusion")
                or not isinstance(block.hand_fusion, HandTokenFusion)
                or block.hand_fusion.fc2.out_features != dim
            ):
                block.hand_fusion = HandTokenFusion(dim=dim).to(device=device, dtype=dtype)
            if hasattr(block, "configure_memory_forward"):
                block.configure_memory_forward(
                    enable_hand_tokens=enable_keypoints,
                    enable_projector=True,
                )

        expected_shape = (dim, latent_channels, 1, 4, 4)
        if not hasattr(self.dit, "context_compressor") or tuple(self.dit.context_compressor.weight.shape) != expected_shape:
            self.dit.context_compressor = nn.Conv3d(
                latent_channels,
                dim,
                kernel_size=(1, 4, 4),
                stride=(1, 4, 4),
                device=device,
                dtype=dtype,
            )
            if not is_meta:
                with torch.no_grad():
                    w = self.dit.patch_embedding.weight.detach().clone()
                    b = self.dit.patch_embedding.bias.detach().clone()
                    self.dit.context_compressor.weight.copy_(
                        (w.repeat_interleave(2, dim=3).repeat_interleave(2, dim=4) / 4.0).to(dtype=dtype, device=device)
                    )
                    self.dit.context_compressor.bias.copy_(b.to(dtype=dtype, device=device))

        if (
            not hasattr(self.dit, "context_time_embedding")
            or self.dit.context_time_embedding[0].in_features != self.dit.freq_dim
            or self.dit.context_time_embedding[-1].out_features != dim
        ):
            self.dit.context_time_embedding = nn.Sequential(
                nn.Linear(self.dit.freq_dim, dim, device=device, dtype=dtype),
                nn.SiLU(),
                nn.Linear(dim, dim, device=device, dtype=dtype),
            )
            if not is_meta:
                with torch.no_grad():
                    self.dit.context_time_embedding[-1].weight.zero_()
                    self.dit.context_time_embedding[-1].bias.zero_()

        if enable_keypoints:
            target_kernel = tuple(self.dit.patch_embedding.kernel_size)
            target_stride = tuple(self.dit.patch_embedding.stride)
            target_shape = (dim, latent_channels, *target_kernel)
            if not hasattr(self.dit, "target_keypoint_tokenizer") or tuple(self.dit.target_keypoint_tokenizer.weight.shape) != target_shape:
                self.dit.target_keypoint_tokenizer = nn.Conv3d(
                    latent_channels,
                    dim,
                    kernel_size=target_kernel,
                    stride=target_stride,
                    device=device,
                    dtype=dtype,
                )
                if not is_meta:
                    with torch.no_grad():
                        self.dit.target_keypoint_tokenizer.weight.copy_(self.dit.patch_embedding.weight)
                        self.dit.target_keypoint_tokenizer.bias.copy_(self.dit.patch_embedding.bias)

            context_kernel = tuple(self.dit.context_compressor.kernel_size)
            context_stride = tuple(self.dit.context_compressor.stride)
            context_shape = (dim, latent_channels, *context_kernel)
            if not hasattr(self.dit, "context_keypoint_tokenizer") or tuple(self.dit.context_keypoint_tokenizer.weight.shape) != context_shape:
                self.dit.context_keypoint_tokenizer = nn.Conv3d(
                    latent_channels,
                    dim,
                    kernel_size=context_kernel,
                    stride=context_stride,
                    device=device,
                    dtype=dtype,
                )
                if not is_meta:
                    with torch.no_grad():
                        self.dit.context_keypoint_tokenizer.weight.copy_(self.dit.context_compressor.weight)
                        self.dit.context_keypoint_tokenizer.bias.copy_(self.dit.context_compressor.bias)
        return self

    def _build_time_embeddings(
        self,
        ctx_tokens: int,
        f_tgt: int,
        tgt_spatial: int,
        timestep: torch.Tensor,
        *,
        compact: bool = True,
        batch_size: Optional[int] = None,
    ):
        _, time_device = self._module_dtype_device(self.dit.time_embedding, fallback_device=timestep.device)
        timestep = self._align_tensor_to_dtype_device(timestep, dtype=torch.float32, device=time_device)

        def _project(t_in: torch.Tensor):
            t_cur = self._align_tensor_to_module(t_in, self.dit.time_projection)
            proj_dim = 2 if t_cur.ndim == 3 else 1
            return t_cur, self.dit.time_projection(t_cur).unflatten(proj_dim, (6, self.dit.dim))

        if self.dit.seperated_timestep and self.dit.fuse_vae_embedding_in_latents:
            w_slots = f_tgt - ANCHOR_LENGTH
            is_per_slot = (timestep.ndim == 2 and timestep.shape[1] == w_slots) or (
                (batch_size is None or batch_size == 1)
                and timestep.ndim == 1
                and timestep.shape[0] == w_slots
                and w_slots > 1
            )
            if is_per_slot:
                ts_slots = timestep.unsqueeze(0) if timestep.ndim == 1 else timestep
                bsz_t = ts_slots.shape[0]
                if compact:
                    ts_rows = torch.cat(
                        [torch.zeros((bsz_t, 1), dtype=ts_slots.dtype, device=ts_slots.device), ts_slots],
                        dim=1,
                    )
                    time_features = sinusoidal_embedding_1d(
                        self.dit.freq_dim, ts_rows.reshape(-1)
                    ).view(bsz_t, 1 + w_slots, self.dit.freq_dim)
                else:
                    head_zeros = torch.zeros((bsz_t, ctx_tokens + tgt_spatial), dtype=ts_slots.dtype, device=ts_slots.device)
                    slot_vals = ts_slots.repeat_interleave(tgt_spatial, dim=1)
                    full_ts = torch.cat([head_zeros, slot_vals], dim=1)
                    time_features = sinusoidal_embedding_1d(
                        self.dit.freq_dim, full_ts.reshape(-1)
                    ).view(bsz_t, full_ts.shape[1], self.dit.freq_dim)
                time_features = self._align_tensor_to_module(time_features, self.dit.time_embedding)
                return _project(self.dit.time_embedding(time_features))

            if timestep.ndim == 1 and timestep.shape[0] > 1:
                bsz_t = timestep.shape[0]
                if compact:
                    ts_rows = torch.stack([torch.zeros_like(timestep), timestep], dim=1)
                    time_features = sinusoidal_embedding_1d(
                        self.dit.freq_dim, ts_rows.reshape(-1)
                    ).view(bsz_t, 2, self.dit.freq_dim)
                else:
                    head_z = torch.zeros((bsz_t, ctx_tokens + tgt_spatial), dtype=timestep.dtype, device=timestep.device)
                    tail_t = timestep[:, None].expand(bsz_t, w_slots * tgt_spatial)
                    full_ts = torch.cat([head_z, tail_t], dim=1)
                    time_features = sinusoidal_embedding_1d(
                        self.dit.freq_dim, full_ts.reshape(-1)
                    ).view(bsz_t, full_ts.shape[1], self.dit.freq_dim)
                time_features = self._align_tensor_to_module(time_features, self.dit.time_embedding)
                return _project(self.dit.time_embedding(time_features))

            if compact:
                ts_pair = torch.cat([torch.zeros((1,), dtype=timestep.dtype, device=timestep.device), timestep.reshape(1)])
                time_features = sinusoidal_embedding_1d(self.dit.freq_dim, ts_pair).unsqueeze(0)
            else:
                timestep_values = torch.cat(
                    [
                        torch.zeros((ctx_tokens + tgt_spatial,), dtype=timestep.dtype, device=timestep.device),
                        torch.ones((w_slots * tgt_spatial,), dtype=timestep.dtype, device=timestep.device) * timestep,
                    ]
                )
                time_features = sinusoidal_embedding_1d(self.dit.freq_dim, timestep_values).unsqueeze(0)
            time_features = self._align_tensor_to_module(time_features, self.dit.time_embedding)
            return _project(self.dit.time_embedding(time_features))

        time_features = sinusoidal_embedding_1d(self.dit.freq_dim, timestep)
        time_features = self._align_tensor_to_module(time_features, self.dit.time_embedding)
        return _project(self.dit.time_embedding(time_features))

    @torch.no_grad()
    def forward(
        self,
        context_latents: torch.Tensor,
        target_latents: torch.Tensor,
        context_pose: torch.Tensor,
        target_pose: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_frame_indices: Optional[torch.Tensor] = None,
        target_frame_indices: Optional[torch.Tensor] = None,
        context_valid_mask: Optional[torch.Tensor] = None,
        context_time_offsets: Optional[torch.Tensor] = None,
        context_keypoint_latents: Optional[torch.Tensor] = None,
        target_keypoint_latents: Optional[torch.Tensor] = None,
        memory_cache: Optional[ClipMemoryCache] = None,
        route_cache: Optional[ClipRouteCache] = None,
        target_time_offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute one inference denoising forward pass with optional Step-0 clip caching."""
        dit = self.dit
        cache_signature = None
        if memory_cache is not None:
            if context_latents.shape[0] != 1 or not (dit.seperated_timestep and dit.fuse_vae_embedding_in_latents):
                raise ValueError("Clip memory caching requires batch size 1 and separated timestep.")
            fixed = (
                context_latents,
                context_pose,
                context_frame_indices,
                target_frame_indices,
                context_valid_mask,
                context_time_offsets,
                target_time_offsets,
                context_keypoint_latents,
                target_pose,
                target_keypoint_latents,
                context,
            )
            cache_signature = (
                id(dit),
                tuple(
                    None if v is None else (v.data_ptr(), tuple(v.shape), tuple(v.stride()), v.dtype, v.device)
                    for v in fixed
                ),
            )
            if hasattr(dit, "_sparse_config"):
                cache_signature += (dit._sparse_config,)

        sparse_attention_provider = dit.get_sparse_attention_provider()
        hybrid_config = getattr(dit, "_flowdelta_config", None)
        prefix = None if memory_cache is None else memory_cache.clip_prefix(cache_signature)
        reuse_prefix = prefix is not None and prefix.ready

        if reuse_prefix:
            text_ctx = prefix.values["context"]
        else:
            text_ctx = self._align_tensor_to_module(context, dit.text_embedding)
            text_ctx = dit.text_embedding(text_ctx)

        if reuse_prefix:
            ctx, (f_ctx, h_ctx, w_ctx) = prefix.values["ctx"], prefix.values["ctx_grid"]
        else:
            context_latents = context_latents.to(
                dtype=dit.context_compressor.weight.dtype,
                device=dit.context_compressor.weight.device,
            )
            ctx = dit.context_compressor(pad_for_3d_conv(context_latents, (1, 4, 4)))
            f_ctx, h_ctx, w_ctx = ctx.shape[2:]
            if context_time_offsets is None:
                context_time_offsets = context_frame_indices - target_frame_indices[:, :1]
                context_time_offsets = torch.where(
                    context_valid_mask,
                    context_time_offsets,
                    torch.zeros_like(context_time_offsets),
                )
            context_time_offsets = context_time_offsets.to(dtype=ctx.dtype, device=ctx.device)
            time_features = sinusoidal_embedding_1d(
                dit.freq_dim, context_time_offsets.reshape(-1)
            ).view(context_latents.shape[0], f_ctx, dit.freq_dim)
            time_features = self._align_tensor_to_module(time_features, dit.context_time_embedding)
            time_tokens = dit.context_time_embedding(time_features).to(dtype=ctx.dtype, device=ctx.device)
            ctx = ctx + rearrange(time_tokens, "b f c -> b c f 1 1")
            ctx = rearrange(ctx, "b c f h w -> b (f h w) c").contiguous()
            if prefix is not None:
                prefix.values.update(context=text_ctx, ctx=ctx, ctx_grid=(f_ctx, h_ctx, w_ctx))

        target_latents = target_latents.to(
            dtype=dit.patch_embedding.weight.dtype,
            device=dit.patch_embedding.weight.device,
        )
        tgt = dit.patchify(target_latents)
        f_tgt, h_tgt, w_tgt = tgt.shape[2:]
        tgt = rearrange(tgt, "b c f h w -> b (f h w) c").contiguous()
        x = torch.cat([ctx, tgt], dim=1)

        if hasattr(dit, "_sparse_config"):
            prepare_sparse_layout(dit, (f_ctx, h_ctx, w_ctx), (f_tgt, h_tgt, w_tgt), x.device)

        ctx_spatial = h_ctx * w_ctx
        tgt_spatial = h_tgt * w_tgt
        ctx_tokens = f_ctx * ctx_spatial

        token_valid_mask = expand_context_valid_mask(
            context_valid_mask=context_valid_mask,
            batch_size=context_latents.shape[0],
            context_frames=f_ctx,
            context_spatial=ctx_spatial,
            target_tokens=f_tgt * tgt_spatial,
            device=x.device,
        )

        hybrid_metadata = None
        if hybrid_config is not None:
            if any(v is None for v in (context_frame_indices, target_frame_indices, context_valid_mask)):
                raise ValueError("FlowDelta attention requires chronological frame indices and context_valid_mask.")
            raw_context_offsets = context_frame_indices.float() - target_frame_indices[:, :1].float()
            raw_context_offsets = torch.where(context_valid_mask, raw_context_offsets, 0.0)
            hybrid_metadata = build_hybrid_metadata(
                context_grid=(f_ctx, h_ctx, w_ctx),
                target_grid=(f_tgt, h_tgt, w_tgt),
                context_valid_frame_mask=context_valid_mask,
                context_frame_indices=context_frame_indices.float(),
                context_time_offsets=raw_context_offsets,
                target_rope_positions=torch.arange(f_tgt, device=x.device, dtype=torch.int64)
                .unsqueeze(0)
                .expand(x.shape[0], -1),
                token_valid_mask=token_valid_mask,
            )

        sparse_attention_runtime = None
        if sparse_attention_provider is not None:
            sparse_attention_runtime = build_sparse_attention_runtime(
                memory_grid=(f_ctx, h_ctx, w_ctx),
                target_grid=(f_tgt, h_tgt, w_tgt),
                token_valid_mask=token_valid_mask,
                context_valid_mask=context_valid_mask,
                batch_size=context_latents.shape[0],
                device=x.device,
                recent_memory_frames=getattr(self, "_sparse_attention_recent_memory_frames", 8),
                num_heads=dit.blocks[0].num_heads,
            )
            sparse_attention_provider.begin_forward(sparse_attention_runtime)

        if reuse_prefix:
            keypoint_tokens = prefix.values["keypoint_tokens"]
        else:
            if (context_keypoint_latents is None) != (target_keypoint_latents is None):
                raise ValueError("context_keypoint_latents and target_keypoint_latents must be provided together.")
            if context_keypoint_latents is None:
                context_keypoint_latents = torch.zeros_like(context_latents)
                target_keypoint_latents = torch.zeros_like(target_latents)
            context_keypoint_latents = context_keypoint_latents.to(
                dtype=dit.context_keypoint_tokenizer.weight.dtype,
                device=dit.context_keypoint_tokenizer.weight.device,
            )
            target_keypoint_latents = target_keypoint_latents.to(
                dtype=dit.target_keypoint_tokenizer.weight.dtype,
                device=dit.target_keypoint_tokenizer.weight.device,
            )
            ctx_kp = dit.context_keypoint_tokenizer(
                pad_for_3d_conv(context_keypoint_latents, tuple(dit.context_keypoint_tokenizer.kernel_size))
            )
            tgt_kp = dit.target_keypoint_tokenizer(target_keypoint_latents)
            ctx_kp = rearrange(ctx_kp, "b c f h w -> b (f h w) c").contiguous()
            tgt_kp = rearrange(tgt_kp, "b c f h w -> b (f h w) c").contiguous()
            keypoint_tokens = torch.cat([ctx_kp, tgt_kp], dim=1)
            if prefix is not None:
                prefix.values["keypoint_tokens"] = keypoint_tokens

        compact_time = (
            memory_optimization_enabled("PHYSTORY_COMPACT_TIME")
            and dit.seperated_timestep
            and dit.fuse_vae_embedding_in_latents
        )
        w_slots_ts = f_tgt - ANCHOR_LENGTH
        is_per_slot_ts = (timestep.ndim == 2 and timestep.shape[1] == w_slots_ts) or (
            x.shape[0] == 1 and timestep.ndim == 1 and timestep.shape[0] == w_slots_ts and w_slots_ts > 1
        )
        if compact_time:
            time_group_split = (ctx_tokens, tgt_spatial) if is_per_slot_ts else (ctx_tokens + tgt_spatial)
        else:
            time_group_split = None

        t, t_mod = self._build_time_embeddings(
            ctx_tokens, f_tgt, tgt_spatial, timestep, compact=compact_time, batch_size=x.shape[0]
        )
        if x.shape[0] != t.shape[0]:
            t = t.expand(x.shape[0], *t.shape[1:]).contiguous()
            t_mod = t_mod.expand(x.shape[0], *t_mod.shape[1:]).contiguous()

        if reuse_prefix:
            freqs = prefix.values["freqs"]
        else:
            context_freqs = compute_context_rope(
                dit=dit,
                f_ctx=f_ctx,
                h_tgt=h_tgt,
                w_tgt=w_tgt,
                h_ctx=h_ctx,
                w_ctx=w_ctx,
                device=x.device,
                context_time_offsets=context_time_offsets,
                raw_frames_per_latent=VAE_TEMPORAL_STRIDE,
            )
            if target_time_offsets is not None:
                tgt_pos = target_time_offsets.to(device=x.device, dtype=torch.float32) / float(VAE_TEMPORAL_STRIDE)
                if tgt_pos.ndim == 1:
                    tgt_pos = tgt_pos.unsqueeze(0)
                if tgt_pos.shape[0] != context_freqs.shape[0]:
                    tgt_pos = tgt_pos.expand(context_freqs.shape[0], -1)
                temporal = _rope_at_positions(dit.freqs[0], tgt_pos)
                target_freqs = torch.cat(
                    [
                        temporal[:, :, None, None].expand(context_freqs.shape[0], f_tgt, h_tgt, w_tgt, -1),
                        dit.freqs[1][:h_tgt].to(x.device)[None, None, :, None].expand(context_freqs.shape[0], f_tgt, h_tgt, w_tgt, -1),
                        dit.freqs[2][:w_tgt].to(x.device)[None, None, None, :].expand(context_freqs.shape[0], f_tgt, h_tgt, w_tgt, -1),
                    ],
                    dim=-1,
                ).reshape(context_freqs.shape[0], f_tgt * h_tgt * w_tgt, 1, -1)
            else:
                target_freqs = torch.cat(
                    [
                        dit.freqs[0][:f_tgt].view(f_tgt, 1, 1, -1).expand(f_tgt, h_tgt, w_tgt, -1),
                        dit.freqs[1][:h_tgt].view(1, h_tgt, 1, -1).expand(f_tgt, h_tgt, w_tgt, -1),
                        dit.freqs[2][:w_tgt].view(1, 1, w_tgt, -1).expand(f_tgt, h_tgt, w_tgt, -1),
                    ],
                    dim=-1,
                ).reshape(f_tgt * h_tgt * w_tgt, 1, -1).to(x.device)
                target_freqs = target_freqs.unsqueeze(0).expand(context_freqs.shape[0], -1, -1, -1)
            freqs = torch.cat([context_freqs, target_freqs], dim=1)

        first_block = dit.blocks[0]
        x = self._align_tensor_to_module(x, first_block.self_attn.q)
        text_ctx = self._align_tensor_to_module(text_ctx, first_block.cross_attn.k)
        t = self._align_tensor_to_dtype_device(t, dtype=x.dtype, device=x.device)
        t_mod = self._align_tensor_to_dtype_device(t_mod, dtype=x.dtype, device=x.device)
        if reuse_prefix:
            cam_emb = prefix.values["cam_emb"]
            keypoint_tokens = prefix.values["aligned_keypoint_tokens"]
        else:
            context_pose = self._align_tensor_to_module(context_pose, first_block.cam_encoder)
            target_pose = self._align_tensor_to_module(target_pose, first_block.cam_encoder)
            keypoint_tokens = self._align_tensor_to_module(keypoint_tokens, first_block.hand_fusion)
            cam_emb = (context_pose, target_pose)
            if prefix is not None:
                prefix.values.update(freqs=freqs, cam_emb=cam_emb, aligned_keypoint_tokens=keypoint_tokens)
                prefix.ready = True

        target_only_last_block = (
            memory_optimization_enabled("PHYSTORY_TARGET_ONLY_LAST_BLOCK")
            and memory_optimization_enabled("PHYSTORY_TARGET_ONLY_HEAD")
        )
        reuse_memory = False
        tgt_time_group_split = (
            (0, tgt_spatial)
            if isinstance(time_group_split, tuple)
            else (tgt_spatial if compact_time else None)
        )
        if memory_cache is not None:
            memory_cache.begin(ctx_tokens, cache_signature)
            reuse_memory = memory_cache.ready
            if reuse_memory:
                x = x[:, ctx_tokens:].contiguous()
                freqs_tgt = freqs[:, ctx_tokens:]
                hand_tgt = keypoint_tokens[:, ctx_tokens:]
                mask_tgt = (
                    torch.ones((x.shape[0], f_tgt * tgt_spatial), dtype=torch.bool, device=x.device)
                    if token_valid_mask is None
                    else token_valid_mask[:, ctx_tokens:]
                )
                t_mod_tgt = t_mod if compact_time or t_mod.ndim == 3 else t_mod[:, ctx_tokens:]

        block_indices = (
            torch.arange(len(dit.blocks), dtype=torch.int64, device="cpu")
            if sparse_attention_provider is not None
            else None
        )

        with nullcontext() if route_cache is None else route_cache:
            for block_idx, block in enumerate(dit.blocks):
                cache_entry = None if memory_cache is None else memory_cache.layer(block_idx)
                if reuse_memory:
                    x = target_block(
                        block,
                        x,
                        text_ctx,
                        t_mod_tgt,
                        freqs_tgt,
                        entry=cache_entry,
                        cam_pose=cam_emb[1],
                        hand_tokens=hand_tgt,
                        token_valid_mask=mask_tgt,
                        time_group_split=tgt_time_group_split,
                        target_grid=(f_tgt, h_tgt, w_tgt),
                        sparse_provider=sparse_attention_provider,
                        sparse_runtime=sparse_attention_runtime,
                        block_idx=None if block_indices is None else block_indices[block_idx],
                    )
                    continue

                hybrid_block_kwargs = {}
                if getattr(block.self_attn, "requires_hybrid_metadata", False):
                    if hybrid_metadata is None:
                        raise ValueError("FlowDelta attention requires explicit HybridAttentionMetadata.")
                    hybrid_block_kwargs["hybrid_metadata"] = hybrid_metadata

                x = block(
                    x,
                    text_ctx,
                    t_mod,
                    freqs,
                    cam_emb=cam_emb,
                    ctx_spatial=ctx_spatial,
                    tgt_spatial=tgt_spatial,
                    hand_tokens=keypoint_tokens,
                    token_valid_mask=token_valid_mask,
                    memory_token_count=ctx_tokens,
                    time_group_split=time_group_split,
                    target_only=target_only_last_block and block_idx == len(dit.blocks) - 1,
                    sparse_attention_provider=sparse_attention_provider,
                    sparse_attention_runtime=sparse_attention_runtime,
                    block_idx=None if block_indices is None else block_indices[block_idx],
                    **({"memory_cache_entry": cache_entry} if cache_entry is not None else {}),
                    **hybrid_block_kwargs,
                )

        target_slice = slice(ctx_tokens, ctx_tokens + f_tgt * tgt_spatial)
        if memory_optimization_enabled("PHYSTORY_TARGET_ONLY_HEAD"):
            target_time = t if compact_time or t.ndim == 2 else t[:, target_slice]
            target_hidden = x if (target_only_last_block or reuse_memory) else x[:, target_slice]
            x_tgt = dit.head(target_hidden, target_time, time_group_split=tgt_time_group_split)
        else:
            if reuse_memory:
                raise ValueError("Clip memory reuse requires PHYSTORY_TARGET_ONLY_HEAD=1.")
            x_tgt = dit.head(x, t, time_group_split=time_group_split)[:, target_slice]

        output = dit.unpatchify(x_tgt, (f_tgt, h_tgt, w_tgt))
        if memory_cache is not None:
            memory_cache.finish()
        return output
