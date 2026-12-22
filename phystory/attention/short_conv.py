"""4-tap depthwise temporal key convolution (TemporalKeyConv) for FlowDelta."""

from __future__ import annotations

import os
from typing import Optional, Sequence

import torch
from torch import nn


def _conv_1d_region_ref(
    key_region: torch.Tensor,
    weight: torch.Tensor,
    *,
    causal: bool,
    initial: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP32-accumulated 4-tap depthwise temporal conv on `[1, F, S, H, D]`."""
    _, frames, spatial, heads, dim = key_region.shape
    if frames == 0:
        return key_region
    key = key_region.float()
    prefix = key.new_zeros((1, 3, spatial, heads, dim))
    if initial is not None and initial.shape[1] > 0:
        if not causal:
            raise ValueError("Initial K prefix is only supported for causal convolution.")
        past = min(3, int(initial.shape[1]))
        prefix = torch.cat((prefix[:, : 3 - past], initial[:, -past:].float()), dim=1)
    source = torch.cat((prefix, key, key.new_zeros((1, 3, spatial, heads, dim))), dim=1)
    taps = weight[:, 0].reshape(heads, dim, 4).float()
    result = torch.zeros_like(key)
    for tap in range(4):
        result = result + source[:, tap : tap + frames] * taps[..., tap]
    if not causal:
        for tap in range(3):
            result = result + source[:, 6 - tap : 6 - tap + frames] * taps[..., tap]
    return result.to(key_region.dtype)


def temporal_key_conv_reference(
    qkv: torch.Tensor,
    weight: torch.Tensor,
    frames: int,
    spatial: int,
    *,
    causal: bool = False,
    initial: Optional[torch.Tensor] = None,
    target_frames: int = 0,
    target_spatial: int = 0,
    orders: Optional[Sequence[torch.Tensor]] = None,
    return_parts: bool = False,
):
    """Exact reference TemporalKeyConv on packed `[B, mf*ms + tf*ts, 3, H, D]` QKV."""
    mf, ms = int(frames), int(spatial)
    tf, ts = int(target_frames or 0), int(target_spatial or 0)
    batch, total_tokens, _, heads, dim = qkv.shape
    mem_tokens = mf * ms
    if total_tokens != mem_tokens + tf * ts:
        raise ValueError(f"TemporalKeyConv token mismatch: {total_tokens} != {mf * ms} + {tf * ts}.")

    raw_k = qkv[:, :, 1]
    new_k_samples = []
    for b in range(batch):
        parts = []
        if mf > 0:
            mem_k = raw_k[b : b + 1, :mem_tokens].reshape(1, mf, ms, heads, dim)
            init_b = None if initial is None else initial[b : b + 1]
            if orders is not None and len(orders) > 0:
                ord_b = orders[b]
                if ord_b.numel() > 0:
                    ordered = mem_k.index_select(1, ord_b)
                    conv_ord = _conv_1d_region_ref(ordered, weight, causal=causal, initial=init_b)
                    scatter_idx = ord_b.view(1, -1, 1, 1, 1).expand_as(conv_ord)
                    mem_out = mem_k.scatter(1, scatter_idx, conv_ord)
                else:
                    mem_out = mem_k
            else:
                mem_out = _conv_1d_region_ref(mem_k, weight, causal=causal, initial=init_b)
            parts.append(mem_out.reshape(1, mem_tokens, heads, dim))
        if tf > 0:
            tgt_k = raw_k[b : b + 1, mem_tokens:].reshape(1, tf, ts, heads, dim)
            # Target region is always bidirectional (symmetric) with zero prefix.
            tgt_out = _conv_1d_region_ref(tgt_k, weight, causal=False, initial=None)
            parts.append(tgt_out.reshape(1, tf * ts, heads, dim))
        new_k_samples.append(torch.cat(parts, dim=1))

    new_k = torch.cat(new_k_samples, dim=0)
    out = torch.stack((qkv[:, :, 0], new_k, qkv[:, :, 2]), dim=2).contiguous()
    if return_parts:
        return out[:, :mem_tokens], out[:, mem_tokens:]
    return out


class TemporalKeyConv(nn.Module):
    """Identity-initialized 4-tap depthwise temporal key convolution (`weight`: `[C, 1, 4]`)."""

    def __init__(self, channels: int, *, device=None, dtype=torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, 1, 4, device=device, dtype=dtype))
        if self.weight.device.type != "meta":
            with torch.no_grad():
                self.weight[:, :, -1].fill_(1.0)

    def forward(
        self,
        qkv: torch.Tensor,
        frames: int,
        spatial: int,
        *,
        causal: bool = False,
        initial: Optional[torch.Tensor] = None,
        target_frames: Optional[int] = None,
        target_spatial: Optional[int] = None,
        orders: Optional[Sequence[torch.Tensor]] = None,
        return_parts: bool = False,
    ):
        tf = 0 if target_frames is None else int(target_frames)
        ts = 0 if target_spatial is None else int(target_spatial)

        if (
            qkv.device.type == "cuda"
            and qkv.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
            and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1"
        ):
            try:
                from phystory.kernels.cuda.flowdelta_ops import temporal_key_conv_cuda

                out = temporal_key_conv_cuda(
                    qkv,
                    self.weight,
                    frames,
                    spatial,
                    target_frames=tf,
                    target_spatial=ts,
                    causal=causal,
                    orders=orders,
                    initial=initial,
                )
                if return_parts:
                    mem_tokens = int(frames) * int(spatial)
                    return out[:, :mem_tokens], out[:, mem_tokens:]
                return out
            except Exception:
                pass

        return temporal_key_conv_reference(
            qkv,
            self.weight,
            frames,
            spatial,
            causal=causal,
            initial=initial,
            target_frames=tf,
            target_spatial=ts,
            orders=orders,
            return_parts=return_parts,
        )
