"""GPU-resident stateless BF16 Wan2.2 3D VAE wrapper for PhyStory CUDA & MUSA inference."""

from __future__ import annotations

import os
from typing import Optional

import torch


def _patchify_2x(x: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    from diffsynth.models.wan_video_vae import patchify

    return patchify(x, patch_size=patch_size)


def _unpatchify_2x(x: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    from diffsynth.models.wan_video_vae import unpatchify

    return unpatchify(x, patch_size=patch_size)


def _count_conv3d(module: torch.nn.Module) -> int:
    from diffsynth.models.wan_video_vae import count_conv3d

    return int(count_conv3d(module))


class FastWanVAE:
    """Zero-CPU-bounce stateless BF16 wrapper around `WanVideoVAE38`."""

    def __init__(
        self,
        vae,
        device: str | torch.device,
        dtype: torch.dtype = torch.bfloat16,
        compile_vae: bool = False,
        channels_last: bool = True,
        single_frame_pad_to: Optional[int] = None,
    ):
        self.vae = vae
        self.model = vae.model
        self.device = torch.device(device)
        self.dtype = dtype
        self.z_dim = int(self.model.z_dim)

        if single_frame_pad_to is None:
            env_pad = os.environ.get("PHYSTORY_VAE_SINGLE_FRAME_PAD_TO", "").strip()
            single_frame_pad_to = int(env_pad) if env_pad else None
        self.single_frame_pad_to = None if single_frame_pad_to is None else int(single_frame_pad_to)

        self._scale_gpu = [s.to(device=self.device, dtype=self.dtype).contiguous() for s in vae.scale]
        self._mean_view = self._scale_gpu[0].view(1, self.z_dim, 1, 1, 1)
        self._inv_std_view = self._scale_gpu[1].view(1, self.z_dim, 1, 1, 1)
        self._dec_conv_num = _count_conv3d(self.model.decoder)
        self._enc_conv_num = _count_conv3d(self.model.encoder)

        if channels_last and self.device.type in ("cuda", "musa"):
            for m in self.model.modules():
                if isinstance(m, torch.nn.Conv3d):
                    m.to(memory_format=torch.channels_last_3d)
                elif isinstance(m, torch.nn.Conv2d):
                    m.to(memory_format=torch.channels_last)

        self.compiled = False
        self._enc_fn = self.model.encoder
        self._dec_fn = self.model.decoder
        if compile_vae and self.device.type == "cuda" and os.environ.get("TORCH_COMPILE_DISABLE", "0") != "1":
            mode = os.environ.get("PHYSTORY_VAE_COMPILE_MODE", "default")
            self._enc_fn = torch.compile(self.model.encoder, mode=mode)
            self._dec_fn = torch.compile(self.model.decoder, mode=mode)
            self.compiled = True

    def _reset_enc_cache(self) -> None:
        self.model._enc_conv_num = self._enc_conv_num
        self.model._enc_conv_idx = [0]
        self.model._enc_feat_map = [None] * self._enc_conv_num

    def _reset_dec_cache(self) -> None:
        self.model._conv_num = self._dec_conv_num
        self.model._conv_idx = [0]
        self.model._feat_map = [None] * self._dec_conv_num

    @torch.no_grad()
    def encode_gpu(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 3, T, H, W)` in `[-1, 1]` -> `(B, 48, 1 + (T-1)//4, H//16, W//16)`."""
        x = x.to(device=self.device, dtype=self.dtype, non_blocking=True)
        self._reset_enc_cache()
        xp = _patchify_2x(x, patch_size=2)
        t = int(xp.shape[2])
        self.model._enc_conv_idx = [0]
        out0, self.model._enc_feat_map, self.model._enc_conv_idx = self._enc_fn(
            xp[:, :, :1, :, :],
            feat_cache=self.model._enc_feat_map,
            feat_idx=self.model._enc_conv_idx,
        )
        if t == 1:
            out = out0
        else:
            self.model._enc_conv_idx = [0]
            out_tail, self.model._enc_feat_map, self.model._enc_conv_idx = self._enc_fn(
                xp[:, :, 1:, :, :],
                feat_cache=self.model._enc_feat_map,
                feat_idx=self.model._enc_conv_idx,
            )
            out = torch.cat((out0, out_tail), dim=2)
        mu, _ = self.model.conv1(out).chunk(2, dim=1)
        mu = (mu - self._mean_view) * self._inv_std_view
        self.model._enc_feat_map = [None] * self._enc_conv_num
        return mu.to(dtype=self.dtype)

    @torch.no_grad()
    def encode_u8_frames_batched(self, frames_bhwc_u8: torch.Tensor) -> torch.Tensor:
        """Encode `(B, H, W, 3)` uint8 frames independently as single-frame latents `(B, 48, H//16, W//16)`."""
        x = frames_bhwc_u8.to(device=self.device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).unsqueeze(2).to(dtype=torch.float32)
        x.mul_(1.0 / 127.5).sub_(1.0)
        b = int(x.shape[0])
        pad_n = self.single_frame_pad_to
        if pad_n is not None and b < pad_n:
            pad = torch.zeros((pad_n - b, *x.shape[1:]), dtype=self.dtype, device=self.device)
            lat = self.encode_gpu(torch.cat((x.to(dtype=self.dtype), pad), dim=0))[:b]
        else:
            lat = self.encode_gpu(x.to(dtype=self.dtype))
        return lat[:, :, 0].contiguous()

    @torch.no_grad()
    def encode_u8_video_clip(self, clip_thwc_u8: torch.Tensor) -> torch.Tensor:
        """Encode `(T, H, W, 3)` uint8 video clip -> `(1, 48, 1 + (T-1)//4, H//16, W//16)`."""
        x = clip_thwc_u8.to(device=self.device, non_blocking=True)
        x = x.permute(3, 0, 1, 2).unsqueeze(0).to(dtype=torch.float32)
        x.mul_(1.0 / 127.5).sub_(1.0)
        return self.encode_gpu(x.to(dtype=self.dtype))

    @torch.no_grad()
    def decode_gpu(self, z: torch.Tensor) -> torch.Tensor:
        """Stateless decode of `(B, 48, T_lat, H_lat, W_lat)` -> `(B, 3, 1 + 4*(T_lat-1), H, W)` in `[-1, 1]`."""
        z = z.to(device=self.device, dtype=self.dtype, non_blocking=True)
        self._reset_dec_cache()
        z_unscaled = z / self._inv_std_view + self._mean_view
        x = self.model.conv2(z_unscaled)
        t_lat = int(x.shape[2])
        self.model._conv_idx = [0]
        out0, self.model._feat_map, self.model._conv_idx = self._dec_fn(
            x[:, :, :1, :, :],
            feat_cache=self.model._feat_map,
            feat_idx=self.model._conv_idx,
            first_chunk=True,
        )
        if t_lat == 1:
            out = out0
        else:
            self.model._conv_idx = [0]
            out_tail, self.model._feat_map, self.model._conv_idx = self._dec_fn(
                x[:, :, 1:, :, :],
                feat_cache=self.model._feat_map,
                feat_idx=self.model._conv_idx,
                first_chunk=False,
            )
            out = torch.cat((out0, out_tail), dim=2)
        out = _unpatchify_2x(out, patch_size=2)
        self.model._feat_map = [None] * self._dec_conv_num
        return out.clamp_(-1.0, 1.0)

    @torch.no_grad()
    def decode_clip_with_boundary(self, boundary_code: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Stateless clip decode: `concat(boundary_code, state)` -> `(1, 3, 1 + 4*K, H, W)`."""
        b = boundary_code.to(device=self.device, dtype=self.dtype, non_blocking=True)
        s = state.to(device=self.device, dtype=self.dtype, non_blocking=True)
        return self.decode_gpu(torch.cat((b, s), dim=2))

    @staticmethod
    @torch.no_grad()
    def to_rgb_u8_gpu(video_bcthw: torch.Tensor) -> torch.Tensor:
        """Convert `(1, 3, T, H, W)` in `[-1, 1]` -> `(T, H, W, 3)` uint8."""
        return (
            video_bcthw[0]
            .clamp(-1.0, 1.0)
            .float()
            .add_(1.0)
            .mul_(127.5)
            .round_()
            .to(torch.uint8)
            .permute(1, 2, 3, 0)
            .contiguous()
        )
