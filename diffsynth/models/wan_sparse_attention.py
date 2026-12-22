"""Inference integration contract for pluggable Wan memory sparse attention."""

from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn


TokenGrid = Tuple[int, int, int]


class SparseAttentionRuntime(NamedTuple):
    """Per-forward metadata shared across DiT blocks.

    The memory and target sequences remain logically separate so the
    memory-to-target edge is absent by construction.
    """

    memory_grid: TokenGrid
    target_grid: TokenGrid
    token_valid_mask: Optional[torch.Tensor]
    recent_memory_token_start: torch.Tensor
    recent_memory_token_mask: torch.Tensor
    recent_memory_frame_count: torch.Tensor
    recent_memory_frames: int
    num_heads: int
    memory_to_target_enabled: bool

    @property
    def memory_token_count(self) -> int:
        frames, height, width = self.memory_grid
        return int(frames) * int(height) * int(width)

    @property
    def target_token_count(self) -> int:
        frames, height, width = self.target_grid
        return int(frames) * int(height) * int(width)


class SparseAttentionProvider(nn.Module):
    """Base class for a root-owned sparse-attention implementation.

    Implementations return ``(memory_output, target_output)``. The memory
    branch receives memory Q/K/V only; the target branch receives target Q/K/V
    plus memory K/V (M->M, T->M, T->T exist; M->T does not).
    """

    def begin_forward(self, runtime: Optional[SparseAttentionRuntime] = None) -> None:
        del runtime

    def forward_logical_qkv(
        self,
        *,
        block_idx: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        runtime: SparseAttentionRuntime,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        memory_tokens = runtime.memory_token_count
        return self(
            block_idx=block_idx,
            memory_query=query[:, :memory_tokens],
            memory_key=key[:, :memory_tokens],
            memory_value=value[:, :memory_tokens],
            target_query=query[:, memory_tokens:],
            target_key=key[:, memory_tokens:],
            target_value=value[:, memory_tokens:],
            runtime=runtime,
        )

    def forward(
        self,
        *,
        block_idx: torch.Tensor,
        memory_query: torch.Tensor,
        memory_key: torch.Tensor,
        memory_value: torch.Tensor,
        target_query: torch.Tensor,
        target_key: torch.Tensor,
        target_value: torch.Tensor,
        runtime: SparseAttentionRuntime,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


def build_sparse_attention_runtime(
    *,
    memory_grid: TokenGrid,
    target_grid: TokenGrid,
    token_valid_mask: Optional[torch.Tensor],
    context_valid_mask: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
    recent_memory_frames: int = 8,
    num_heads: int,
) -> SparseAttentionRuntime:
    """Build exact valid/recent metadata once for an entire DiT forward."""

    memory_grid = tuple(int(value) for value in memory_grid)
    target_grid = tuple(int(value) for value in target_grid)
    if len(memory_grid) != 3 or any(value <= 0 for value in memory_grid):
        raise ValueError(f"memory_grid must contain three positive values, got {memory_grid}.")
    if len(target_grid) != 3 or any(value <= 0 for value in target_grid):
        raise ValueError(f"target_grid must contain three positive values, got {target_grid}.")
    recent_memory_frames = int(recent_memory_frames)
    if recent_memory_frames < 0:
        raise ValueError(f"recent_memory_frames must be non-negative, got {recent_memory_frames}.")
    num_heads = int(num_heads)
    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}.")

    memory_frames, memory_height, memory_width = memory_grid
    memory_spatial = memory_height * memory_width
    memory_tokens = memory_frames * memory_spatial
    target_tokens = target_grid[0] * target_grid[1] * target_grid[2]

    if context_valid_mask is None:
        frame_valid_mask = torch.ones((batch_size, memory_frames), dtype=torch.bool, device=device)
    else:
        if tuple(context_valid_mask.shape) != (batch_size, memory_frames):
            raise ValueError(
                "context_valid_mask shape does not match memory_grid: "
                f"got {tuple(context_valid_mask.shape)}, expected {(batch_size, memory_frames)}."
            )
        frame_valid_mask = context_valid_mask.to(device=device, dtype=torch.bool)

    if token_valid_mask is not None:
        expected = (batch_size, memory_tokens + target_tokens)
        if tuple(token_valid_mask.shape) != expected:
            raise ValueError(
                f"token_valid_mask must have shape {expected}, got {tuple(token_valid_mask.shape)}."
            )
        token_valid_mask = token_valid_mask.to(device=device, dtype=torch.bool)
        expected_memory_mask = (
            frame_valid_mask.unsqueeze(-1)
            .expand(-1, -1, memory_spatial)
            .reshape(batch_size, memory_tokens)
        )
        if not torch.equal(token_valid_mask[:, :memory_tokens], expected_memory_mask):
            raise ValueError(
                "token_valid_mask memory segment must be the spatial expansion of context_valid_mask."
            )

    if recent_memory_frames == 0:
        recent_frame_mask = torch.zeros_like(frame_valid_mask)
    else:
        valid_rank_from_right = torch.flip(
            torch.cumsum(torch.flip(frame_valid_mask.to(torch.int64), dims=(1,)), dim=1),
            dims=(1,),
        )
        recent_frame_mask = frame_valid_mask & (valid_rank_from_right <= recent_memory_frames)

    recent_memory_frame_count = recent_frame_mask.sum(dim=1, dtype=torch.int64)
    frame_positions = torch.arange(memory_frames, device=device, dtype=torch.int64)
    frame_positions = frame_positions.unsqueeze(0).expand(batch_size, -1)
    no_recent_sentinel = torch.full_like(frame_positions, memory_frames)
    recent_start_frame = torch.where(recent_frame_mask, frame_positions, no_recent_sentinel).amin(dim=1)
    recent_memory_token_start = recent_start_frame * memory_spatial
    recent_memory_token_mask = (
        recent_frame_mask.unsqueeze(-1)
        .expand(-1, -1, memory_spatial)
        .reshape(batch_size, memory_tokens)
    )

    return SparseAttentionRuntime(
        memory_grid=memory_grid,
        target_grid=target_grid,
        token_valid_mask=token_valid_mask,
        recent_memory_token_start=recent_memory_token_start,
        recent_memory_token_mask=recent_memory_token_mask,
        recent_memory_frame_count=recent_memory_frame_count,
        recent_memory_frames=recent_memory_frames,
        num_heads=num_heads,
        memory_to_target_enabled=False,
    )


def validate_sparse_attention_outputs(
    outputs,
    *,
    memory_query: torch.Tensor,
    target_query: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Validate provider output tensor shapes, dtypes, and devices."""

    if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
        raise TypeError("SparseAttentionProvider must return (memory_output, target_output).")
    memory_output, target_output = outputs
    for name, output, reference in (
        ("memory_output", memory_output, memory_query),
        ("target_output", target_output, target_query),
    ):
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(output).__name__}.")
        if tuple(output.shape) != tuple(reference.shape):
            raise ValueError(
                f"{name} shape must match its query segment: "
                f"got {tuple(output.shape)}, expected {tuple(reference.shape)}."
            )
        if output.dtype != reference.dtype or output.device != reference.device:
            raise ValueError(
                f"{name} dtype/device must match its query segment: "
                f"got {output.dtype}/{output.device}, expected "
                f"{reference.dtype}/{reference.device}."
            )
    return memory_output, target_output
