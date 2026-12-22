"""Forward-only two-group BF16 CUDA conditioning kernel for inference."""
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load
    return load(
        name="phystory_two_group_conditioning_fwd_v1",
        sources=[str(Path(__file__).parent / "conditioning_cuda/ops.cu")],
        extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false"],
        extra_cflags=["-O3"],
    )


@torch.no_grad()
def cuda_two_group_modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, split: int) -> torch.Tensor:
    return _extension().forward(x.contiguous(), shift.contiguous(), scale.contiguous(), int(split), False)


@torch.no_grad()
def cuda_two_group_gate(x: torch.Tensor, gate: torch.Tensor, residual: torch.Tensor, split: int) -> torch.Tensor:
    return _extension().forward(x.contiguous(), gate.contiguous(), residual.contiguous(), int(split), True)
