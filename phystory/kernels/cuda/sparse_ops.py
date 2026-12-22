"""Forward-only CUDA JIT extensions for 7-layer VSA2 RoutedSparseAttention."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


_CSRC = Path(__file__).parent / "csrc"


@lru_cache(maxsize=1)
def _layout_ext():
    return load(
        name="phystory_sparse_layout_fwd",
        sources=[str(_CSRC / "layout.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


@lru_cache(maxsize=1)
def _pool_ext():
    return load(
        name="phystory_sparse_pool_fwd",
        sources=[str(_CSRC / "sparse_pool_fwd.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


@lru_cache(maxsize=1)
def _merge_ext():
    return load(
        name="phystory_sparse_merge_fwd",
        sources=[str(_CSRC / "sparse_merge_fwd.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


@lru_cache(maxsize=1)
def _fine_router_ext():
    return load(
        name="phystory_sparse_fine_router_fwd",
        sources=[str(_CSRC / "fine_router.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        extra_ldflags=["-lcublas"],
        verbose=False,
    )


@lru_cache(maxsize=1)
def _router_gemm_mass_ext():
    return load(
        name="phystory_sparse_router_gemm_mass_fwd",
        sources=[str(_CSRC / "router_gemm_mass.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-DVSA2_ROUTER_FAST_EXP=1"],
        verbose=False,
    )


@torch.no_grad()
def pack_layout_cuda(tokens: torch.Tensor, token_index: torch.Tensor, inverse_index: torch.Tensor) -> torch.Tensor:
    del inverse_index
    return _layout_ext().pack(tokens.contiguous(), token_index.contiguous())


@torch.no_grad()
def unpack_layout_cuda(packed: torch.Tensor, inverse_index: torch.Tensor, token_index: torch.Tensor) -> torch.Tensor:
    del token_index
    return _layout_ext().unpack(packed.contiguous(), inverse_index.contiguous())


@torch.no_grad()
def weighted_pool_qkv_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pool_logits: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qc, kc, vc = _pool_ext().forward(
        q.contiguous(), k.contiguous(), v.contiguous(), pool_logits.contiguous(), valid.contiguous()
    )
    return qc, kc, vc


@torch.no_grad()
def fine_router_scores_cuda(
    qr: torch.Tensor,
    kr: torch.Tensor,
    qvalid: torch.Tensor,
    kvalid: torch.Tensor,
    qtypes: torch.Tensor,
    ktypes: torch.Tensor,
    *,
    chunk_rows: int = 512,
) -> torch.Tensor:
    return _fine_router_ext().scores(
        qr.contiguous(),
        kr.contiguous(),
        qvalid.contiguous(),
        kvalid.contiguous(),
        qtypes.int().contiguous(),
        ktypes.int().contiguous(),
        int(chunk_rows),
        True,
    )


@torch.no_grad()
def gated_merge_cuda(
    fine: torch.Tensor,
    coarse: torch.Tensor,
    gate_logits: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    return _merge_ext().forward(fine.contiguous(), coarse.contiguous(), gate_logits.contiguous(), valid.contiguous())
