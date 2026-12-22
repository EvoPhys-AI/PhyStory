"""Forward-only CUDA JIT extensions for FlowDelta (TemporalKeyConv, P4-D transform, summaries, readout)."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
from typing import Optional, Sequence

import torch
from torch.utils.cpp_extension import load


_CSRC = Path(__file__).parent / "csrc"


@lru_cache(maxsize=1)
def _temporal_key_conv_ext():
    return load(
        name="phystory_temporal_key_conv_fwd",
        sources=[str(_CSRC / "temporal_key_conv_fwd.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--fmad=false"],
        verbose=False,
    )


@lru_cache(maxsize=1)
def _p4_sm90_ext():
    return load(
        name="phystory_p4_sm90_fwd",
        sources=[str(_CSRC / "exact_flow_mma_io_sm90.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def _cutlass_include_paths() -> list[str]:
    paths: list[str] = []
    for env_key in ("PHYSTORY_CUTLASS_INCLUDE", "CUTLASS_INCLUDE_DIR"):
        val = os.environ.get(env_key, "").strip()
        if val and Path(val).is_dir():
            paths.append(val)
    for pkg_name in ("cutlass_library", "nvidia.cutlass"):
        spec = importlib.util.find_spec(pkg_name)
        if spec and spec.origin:
            for cand in (Path(spec.origin).parent / "source" / "include", Path(spec.origin).parent / "include"):
                if (cand / "cute" / "tensor.hpp").is_file():
                    paths.append(str(cand))
    for sys_cand in (Path("/usr/local/cutlass/include"), Path("/opt/cutlass/include")):
        if (sys_cand / "cute" / "tensor.hpp").is_file():
            paths.append(str(sys_cand))
    return list(dict.fromkeys(paths))


@lru_cache(maxsize=1)
def _p4_sm103_ext():
    return load(
        name="phystory_p4_sm103_fwd",
        sources=[str(_CSRC / "exact_flow_sm103.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_103a,code=sm_103a"],
        extra_include_paths=_cutlass_include_paths(),
        verbose=False,
    )


@lru_cache(maxsize=1)
def _summary_sm100_ext():
    return load(
        name="phystory_flowdelta_summary_fwd",
        sources=[str(_CSRC / "summary.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_100a,code=sm_100a"],
        extra_include_paths=_cutlass_include_paths(),
        verbose=False,
    )


@lru_cache(maxsize=1)
def _frame_readout_sm100_ext():
    return load(
        name="phystory_flowdelta_readout_fwd",
        sources=[str(_CSRC / "frame_readout_fused_sm100.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_100a,code=sm_100a"],
        extra_include_paths=_cutlass_include_paths(),
        verbose=False,
    )


@torch.no_grad()
def temporal_key_conv_cuda(
    qkv: torch.Tensor,
    weight: torch.Tensor,
    memory_frames: int,
    memory_spatial: int,
    *,
    target_frames: int = 0,
    target_spatial: int = 0,
    causal: bool = False,
    orders: Optional[Sequence[torch.Tensor]] = None,
    initial: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if qkv.device.type != "cuda" or qkv.dtype != torch.bfloat16:
        raise ValueError("temporal_key_conv_cuda requires CUDA BF16 QKV.")
    indices = [o.contiguous() for o in orders] if orders else []
    if initial is None:
        initial = qkv.new_empty((qkv.shape[0], 0, memory_spatial, qkv.shape[3], qkv.shape[4]))
    return _temporal_key_conv_ext().forward(
        qkv.contiguous(),
        weight.contiguous(),
        initial.contiguous(),
        indices,
        int(memory_frames),
        int(memory_spatial),
        int(target_frames),
        int(target_spatial),
        bool(causal),
    )


@torch.no_grad()
def p4_transform_cuda(
    correction: torch.Tensor,
    additive: torch.Tensor,
    decay: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward-only CUDA P4-D Remez transform (Blackwell SM103 / Hopper SM90+ MMA)."""
    if correction.device.type != "cuda" or correction.dtype != torch.bfloat16 or correction.shape[-1] != 128:
        raise ValueError("p4_transform_cuda requires CUDA BF16 [BH, F, 128, 128] tensors.")
    cap = torch.cuda.get_device_capability(correction.device)
    if cap == (10, 3):
        try:
            ext = _p4_sm103_ext()
        except Exception:
            ext = _p4_sm90_ext()
        out = ext.forward(correction.contiguous(), additive.contiguous(), decay.float().contiguous())
    elif cap >= (8, 0):
        out = _p4_sm90_ext().forward(correction.contiguous(), additive.contiguous(), decay.float().contiguous())
    else:
        raise RuntimeError(f"Unsupported CUDA capability {cap} for p4_transform_cuda.")
    return out[0], out[1]
