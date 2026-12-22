"""3D cube layout permutations, chronological RoPE, and hybrid attention metadata."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from math import prod
from typing import Optional

import torch
import torch.nn.functional as F


VAE_TEMPORAL_STRIDE = 4.0
ROPE_THETA = 10000.0


def pad_for_3d_conv(x: torch.Tensor, kernel_size: tuple[int, int, int]) -> torch.Tensor:
    dtype = x.dtype
    device = x.device
    if x.dim() == 4:
        _, t, h, w = x.shape
    else:
        _, _, t, h, w = x.shape
    pt, ph, pw = kernel_size
    pad_t = (pt - (t % pt)) % pt
    pad_h = (ph - (h % ph)) % ph
    pad_w = (pw - (w % pw)) % pw
    return F.pad(x, (0, pad_w, 0, pad_h, 0, pad_t), mode="replicate").to(dtype=dtype, device=device)


def _rope_at_positions(reference_freqs: torch.Tensor, positions: torch.Tensor, theta: float = ROPE_THETA) -> torch.Tensor:
    """Build unit-magnitude complex RoPE values at arbitrary floating-point positions."""
    complex_dim = int(reference_freqs.shape[-1])
    if complex_dim < 1:
        raise ValueError("RoPE frequency dimension must be positive.")
    compute_dtype = torch.float32
    inv_freq = torch.pow(
        torch.tensor(theta, dtype=compute_dtype, device=positions.device),
        -torch.arange(complex_dim, dtype=compute_dtype, device=positions.device).div(complex_dim),
    )
    phase = positions.to(dtype=compute_dtype).unsqueeze(-1) * inv_freq
    return torch.complex(torch.cos(phase), torch.sin(phase)).to(torch.complex64)


def _replicate_pool_centers(source_length: int, output_length: int, device) -> torch.Tensor:
    if source_length < 1 or output_length < 1:
        raise ValueError(f"RoPE grid lengths must be positive, got {source_length} -> {output_length}.")
    kernel = max(1, math.ceil(source_length / output_length))
    starts = torch.arange(output_length, dtype=torch.float32, device=device) * kernel
    offsets = torch.arange(kernel, dtype=torch.float32, device=device)
    source_positions = (starts[:, None] + offsets[None, :]).clamp(max=float(source_length - 1))
    return source_positions.mean(dim=1)


def compute_context_rope(
    dit,
    f_ctx: int,
    h_tgt: int,
    w_tgt: int,
    h_ctx: int,
    w_ctx: int,
    device,
    context_time_offsets: torch.Tensor,
    raw_frames_per_latent: float = VAE_TEMPORAL_STRIDE,
) -> torch.Tensor:
    if context_time_offsets is None:
        raise ValueError("context_time_offsets is required.")
    if context_time_offsets.ndim != 2 or tuple(context_time_offsets.shape[1:]) != (f_ctx,):
        raise ValueError(
            f"context_time_offsets must have shape (batch, {f_ctx}), got {tuple(context_time_offsets.shape)}."
        )
    offsets = context_time_offsets.to(device=device, dtype=torch.float32)
    temporal_rope = _rope_at_positions(dit.freqs[0], offsets / float(raw_frames_per_latent))
    height_rope = _rope_at_positions(dit.freqs[1], _replicate_pool_centers(h_tgt, h_ctx, device))
    width_rope = _rope_at_positions(dit.freqs[2], _replicate_pool_centers(w_tgt, w_ctx, device))

    batch = int(offsets.shape[0])
    full_rope = torch.cat(
        [
            temporal_rope[:, :, None, None, :].expand(batch, f_ctx, h_ctx, w_ctx, -1),
            height_rope[None, None, :, None, :].expand(batch, f_ctx, h_ctx, w_ctx, -1),
            width_rope[None, None, None, :, :].expand(batch, f_ctx, h_ctx, w_ctx, -1),
        ],
        dim=-1,
    )
    return full_rope.reshape(batch, f_ctx * h_ctx * w_ctx, 1, -1)


@dataclass(frozen=True)
class CubeLayout:
    """Segment-local 3D tile -> router sub-cube -> token permutation."""

    memory_grid: Optional[tuple[int, int, int]]
    target_grid: tuple[int, int, int]
    cube_shape: tuple[int, int, int]
    router_shape: tuple[int, int, int]
    memory_token_count: int
    token_count: int
    token_index: torch.Tensor
    inverse_index: torch.Tensor
    coordinates: torch.Tensor
    block_types: torch.Tensor

    @property
    def block_count(self) -> int:
        return int(self.token_index.shape[0])

    @property
    def tokens_per_block(self) -> int:
        return int(prod(self.cube_shape))

    @property
    def memory_block_count(self) -> int:
        if self.memory_grid is None:
            return 0
        return int(prod((size + cube - 1) // cube for size, cube in zip(self.memory_grid, self.cube_shape)))

    @property
    def router_groups(self) -> int:
        return int(prod(c // r for c, r in zip(self.cube_shape, self.router_shape)))

    def to(self, device) -> "CubeLayout":
        return replace(
            self,
            token_index=self.token_index.to(device),
            inverse_index=self.inverse_index.to(device),
            coordinates=self.coordinates.to(device),
            block_types=self.block_types.to(device),
        )

    def pack(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pack `[B, S, ...]` into `[B, N_blocks, tokens_per_block, ...]`, zeroing structural padding."""
        if tokens.shape[1] != self.token_count:
            raise ValueError(f"Token length {tokens.shape[1]} does not match CubeLayout ({self.token_count}).")
        shape = (tokens.shape[0], self.block_count, self.tokens_per_block, *tokens.shape[2:])
        packed = tokens.index_select(1, self.token_index.flatten().clamp_min(0)).reshape(shape)
        mask = (self.token_index >= 0).reshape(
            1, self.block_count, self.tokens_per_block, *([1] * (tokens.ndim - 2))
        )
        return packed.masked_fill(~mask, 0)

    def unpack(self, packed: torch.Tensor) -> torch.Tensor:
        """Inverse of `pack`: restore `[B, N_blocks, tokens_per_block, ...]` to `[B, S, ...]`."""
        if tuple(packed.shape[1:3]) != (self.block_count, self.tokens_per_block):
            raise ValueError("Packed block shape does not match CubeLayout.")
        flat = packed.reshape(packed.shape[0], -1, *packed.shape[3:])
        return flat.index_select(1, self.inverse_index)

    def valid_mask(self, token_valid_mask: Optional[torch.Tensor], *, batch_size: int) -> torch.Tensor:
        if token_valid_mask is None:
            return (self.token_index >= 0).unsqueeze(0).expand(batch_size, -1, -1)
        if token_valid_mask.dtype != torch.bool or tuple(token_valid_mask.shape) != (batch_size, self.token_count):
            raise ValueError("Token validity must be bool [batch, original_tokens].")
        return self.pack(token_valid_mask)


def build_cube_layout(
    memory_grid: Optional[tuple[int, int, int]],
    target_grid: tuple[int, int, int],
    *,
    cube_shape: tuple[int, int, int] = (4, 4, 4),
    router_shape: tuple[int, int, int] = (2, 2, 2),
    device="cpu",
) -> CubeLayout:
    """Build segment-local `(4,4,4)` fine cube -> `(2,2,2)` router sub-cube permutation."""
    cube_shape = tuple(int(v) for v in cube_shape)
    router_shape = tuple(int(v) for v in router_shape)
    if len(cube_shape) != 3 or len(router_shape) != 3 or any(
        c <= 0 or r <= 0 or c % r != 0 for c, r in zip(cube_shape, router_shape)
    ):
        raise ValueError("Positive router dimensions must divide fine-cube dimensions.")

    target_grid = tuple(int(v) for v in target_grid)
    memory_grid = None if memory_grid is None else tuple(int(v) for v in memory_grid)
    indices, coordinates, types = [], [], []
    offset = 0
    memory_count = 0

    for kind, grid in ((0, memory_grid), (1, target_grid)):
        if grid is None or (kind == 1 and grid[0] == 0):
            continue
        if len(grid) != 3 or any(size <= 0 for size in grid):
            raise ValueError("Each present segment requires a positive (frames, height, width) grid.")
        blocks = tuple((size + cube - 1) // cube for size, cube in zip(grid, cube_shape))
        padded = tuple(block * cube for block, cube in zip(blocks, cube_shape))
        coord = torch.stack(
            torch.meshgrid(*(torch.arange(size, device=device) for size in padded), indexing="ij"),
            dim=-1,
        )
        f, h, w = coord.unbind(-1)
        real = (f < grid[0]) & (h < grid[1]) & (w < grid[2])
        index = (f * grid[1] + h) * grid[2] + w + offset
        index = torch.where(real, index, -1)
        groups = tuple(c // r for c, r in zip(cube_shape, router_shape))
        shape = tuple(size for axis in zip(blocks, groups, router_shape) for size in axis)
        order = (0, 3, 6, 1, 4, 7, 2, 5, 8)
        indices.append(index.reshape(shape).permute(order).reshape(-1, prod(cube_shape)))
        coordinates.append(coord.reshape(*shape, 3).permute(*order, 9).reshape(-1, prod(cube_shape), 3))
        types.append(torch.full((prod(blocks),), kind, dtype=torch.int64, device=device))
        count = int(prod(grid))
        if kind == 0:
            memory_count = count
        offset += count

    token_index = torch.cat(indices)
    flat = token_index.flatten()
    real = flat >= 0
    inverse = torch.empty(offset, dtype=torch.int64, device=device)
    inverse[flat[real]] = torch.arange(flat.numel(), device=device)[real]
    return CubeLayout(
        memory_grid=memory_grid,
        target_grid=target_grid,
        cube_shape=cube_shape,
        router_shape=router_shape,
        memory_token_count=memory_count,
        token_count=offset,
        token_index=token_index,
        inverse_index=inverse,
        coordinates=torch.cat(coordinates),
        block_types=torch.cat(types),
    )


def _grid_size(grid: tuple[int, int, int]) -> int:
    if not isinstance(grid, tuple) or len(grid) != 3 or any(not isinstance(i, int) or i <= 0 for i in grid):
        raise ValueError("Grid must be a positive integer (T, H, W) tuple.")
    return grid[0] * grid[1] * grid[2]


@dataclass(frozen=True)
class HybridAttentionMetadata:
    """Explicit chronological memory/target metadata for FlowDelta layers."""

    context_grid: tuple[int, int, int]
    target_grid: tuple[int, int, int]
    context_valid_frame_mask: torch.Tensor
    target_valid_frame_mask: torch.Tensor
    context_time_offsets: torch.Tensor
    target_rope_positions: torch.Tensor
    context_recurrence_frame_positions: torch.Tensor
    context_frame_indices: torch.Tensor
    token_valid_mask: torch.Tensor

    @property
    def context_tokens(self) -> int:
        return _grid_size(self.context_grid)

    @property
    def target_tokens(self) -> int:
        return _grid_size(self.target_grid)

    def validate(self, x: torch.Tensor, freqs: torch.Tensor) -> None:
        if x.ndim != 3 or x.shape[1] != self.context_tokens + self.target_tokens:
            raise ValueError("Input sequence length does not match HybridAttentionMetadata grids.")
        batch, sequence = x.shape[:2]
        cf, ch, cw = self.context_grid
        tf, th, tw = self.target_grid
        valid = self.context_valid_frame_mask
        if tuple(valid.shape) != (batch, cf) or valid.dtype is not torch.bool:
            raise ValueError("context_valid_frame_mask shape/dtype mismatch.")
        if (valid.sum(1) == 0).any() or not self.target_valid_frame_mask.all():
            raise ValueError("Every sample requires at least one valid context frame and all valid target frames.")
        if (valid[:, :-1] & ~valid[:, 1:]).any():
            raise ValueError("Padding context frames must be left-aligned.")
        if freqs.dtype is not torch.complex64 or freqs.device != x.device:
            raise TypeError("RoPE frequencies must be complex64 on the input device.")
        if freqs.ndim not in (3, 4) or freqs.shape[-2] != 1 or freqs.shape[-1] < 1:
            raise ValueError(f"Expected RoPE shape ([B,]S, 1, D/2), got {tuple(freqs.shape)}.")
        if freqs.ndim == 3 and freqs.shape[0] != sequence:
            raise ValueError(f"Expected RoPE sequence length {sequence}, got {freqs.shape[0]}.")
        if freqs.ndim == 4 and tuple(freqs.shape[:2]) != (batch, sequence):
            raise ValueError(f"Expected RoPE shape {(batch, sequence, 1, freqs.shape[-1])}, got {tuple(freqs.shape)}.")


def build_hybrid_metadata(
    *,
    context_grid: tuple[int, int, int],
    target_grid: tuple[int, int, int],
    context_valid_frame_mask: torch.Tensor,
    context_frame_indices: torch.Tensor,
    context_time_offsets: torch.Tensor,
    target_rope_positions: torch.Tensor,
    token_valid_mask: torch.Tensor,
) -> HybridAttentionMetadata:
    batch = context_valid_frame_mask.shape[0]
    device = context_valid_frame_mask.device
    return HybridAttentionMetadata(
        context_grid=tuple(int(v) for v in context_grid),
        target_grid=tuple(int(v) for v in target_grid),
        context_valid_frame_mask=context_valid_frame_mask.clone(),
        target_valid_frame_mask=torch.ones((batch, int(target_grid[0])), dtype=torch.bool, device=device),
        context_time_offsets=context_time_offsets.clone(),
        target_rope_positions=target_rope_positions.clone(),
        context_recurrence_frame_positions=torch.arange(int(context_grid[0]), device=device)
        .expand(batch, -1)
        .clone(),
        context_frame_indices=context_frame_indices.clone(),
        token_valid_mask=token_valid_mask.clone(),
    )
