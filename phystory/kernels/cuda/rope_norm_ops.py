"""Forward-only CUDA JIT extensions for fused RoPE and RMSNorm."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


_CSRC = Path(__file__).parent / "csrc"


@lru_cache(maxsize=1)
def _rope_ext():
    return load(
        name="phystory_rope_fwd",
        sources=[str(_CSRC / "rope_binding.cpp"), str(_CSRC / "rope_cuda.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


@lru_cache(maxsize=1)
def _rmsnorm_ext():
    return load(
        name="phystory_softmax_rmsnorm_fwd",
        sources=[str(_CSRC / "softmax_rmsnorm_binding.cpp"), str(_CSRC / "softmax_rmsnorm_forward.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


@torch.no_grad()
def rope_cuda(x: torch.Tensor, freqs: torch.Tensor, num_heads: int = 24, *, conjugate: bool = False) -> torch.Tensor:
    if num_heads != 24 or x.ndim != 3 or x.shape[-1] != 3072:
        raise ValueError(
            f"rope_cuda requires [B, N, 3072] with num_heads=24, got {tuple(x.shape)} (heads={num_heads})."
        )
    if freqs.ndim == 4 and freqs.shape[2] == 1:
        freqs_3d = freqs.squeeze(2)
    elif freqs.ndim == 3 and freqs.shape[1] == 1 and freqs.shape[0] == x.shape[1]:
        freqs_3d = freqs.squeeze(1).unsqueeze(0)
    elif freqs.ndim == 3:
        freqs_3d = freqs
    else:
        raise ValueError(f"Unsupported RoPE frequency shape for rope_cuda: {tuple(freqs.shape)}.")
    return _rope_ext().rotate(x.contiguous(), freqs_3d.to(torch.complex64).contiguous(), bool(conjugate))


@torch.no_grad()
def softmax_rmsnorm_cuda(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.ndim != 3 or x.shape[-1] != 3072:
        raise ValueError(f"softmax_rmsnorm_cuda requires [B, N, 3072] input, got {tuple(x.shape)}.")
    if x.numel() // 3072 < 16:
        normed = (x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(x.dtype)
        return normed * weight
    normed, _ = _rmsnorm_ext().forward(x.contiguous(), float(eps))
    return normed * weight
