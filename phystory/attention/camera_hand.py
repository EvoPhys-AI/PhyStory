"""SE(3) boundary-relative camera pose, frame-index, and chronological layout utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch


TARGET_LENGTH = 9
ANCHOR_LENGTH = 1
PREDICT_FRAMES = 32
FRAMES_PER_SECTION = 33
SHORT_CONTEXT_STRIDE = 4

MEMORY_BINS = (32, 64, 128, 256, 512, 1024, 2048)
SOURCE_FPS = 30.0
MEMORY_SAMPLE_FPS = 2.0

NEG_INF_FRAME = float("-inf")
IDENTITY_RELATIVE_POSE = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
)

# OpenCV (+X right, +Y down, +Z forward) to PhyStory camera convention (+X forward, +Y right, +Z up)
_OPENCV_TO_PHYSTORY = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def rounded_frame_stride(source_fps: float, target_fps: float) -> int:
    source_fps = float(source_fps)
    target_fps = float(target_fps)
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"source_fps must be finite and positive, got {source_fps}.")
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError(f"target_fps must be finite and positive, got {target_fps}.")
    return max(1, int(math.floor(source_fps / target_fps + 0.5)))


def build_approximate_fps_frame_indices(frame_limit: int, source_fps: float, target_fps: float) -> tuple[list[int], int]:
    stride = rounded_frame_stride(source_fps, target_fps)
    return list(range(0, max(0, int(frame_limit)), stride)), stride


def is_padding_frame(frame_idx) -> bool:
    if frame_idx is None:
        return True
    return isinstance(frame_idx, float) and math.isinf(frame_idx) and frame_idx < 0


def valid_frame_indices(frame_indices: Iterable) -> list[int]:
    return [int(idx) for idx in frame_indices if not is_padding_frame(idx)]


def frame_valid_mask(frame_indices: Iterable, device=None) -> torch.Tensor:
    return torch.tensor(
        [not is_padding_frame(idx) for idx in frame_indices],
        dtype=torch.bool,
        device=device,
    )


def chronological_context_order(time_positions: Sequence) -> list[int]:
    """Return left-padding-first, oldest-to-newest chronological context order."""
    padding = []
    valid = []
    for index, pos in enumerate(time_positions):
        if is_padding_frame(pos):
            padding.append(index)
            continue
        numeric = float(pos)
        if not math.isfinite(numeric):
            raise ValueError(f"Context time position must be finite, got {pos!r}.")
        valid.append((numeric, index))
    valid.sort(key=lambda item: (item[0], item[1]))
    return padding + [index for _, index in valid]


def anchor_layout_for_clip(clip_idx: int, chunk_frames: int = PREDICT_FRAMES) -> tuple[int, list[int]]:
    start = int(clip_idx) * int(chunk_frames)
    if clip_idx == 0:
        return start, [start]
    return start - 3, list(range(start - 3, start + 1))


def target_frame_indices_for_clip(
    clip_idx: int,
    chunk_latents: int = 8,
    stride: int = SHORT_CONTEXT_STRIDE,
) -> list[int]:
    chunk_frames = int(chunk_latents) * int(stride)
    start = int(clip_idx) * chunk_frames
    anchor_pose_frame, _ = anchor_layout_for_clip(clip_idx, chunk_frames=chunk_frames)
    predict_frames = [start + 1 + int(stride) * idx for idx in range(int(chunk_latents))]
    return [anchor_pose_frame] + predict_frames


def c2w_to_12dim(c2w: np.ndarray) -> np.ndarray:
    return np.asarray(c2w, dtype=np.float64)[:3, :].reshape(12)


def convert_c2w_opencv_to_phystory(c2w: np.ndarray) -> np.ndarray:
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.shape[-2:] != (4, 4):
        raise ValueError(f"Expected c2w shape (..., 4, 4), got {c2w.shape}.")
    return c2w @ _OPENCV_TO_PHYSTORY


def identity_pose_tensor(length: int, dtype=torch.float32, device=None) -> torch.Tensor:
    row = torch.tensor(IDENTITY_RELATIVE_POSE, dtype=dtype, device=device)
    return row.unsqueeze(0).repeat(int(length), 1)


def compute_relative_pose(c2ws: Sequence[np.ndarray], reference_idx: int, target_indices: Iterable[int]) -> torch.Tensor:
    """Compute FP64 boundary-relative SE(3) poses `inv(c2w_ref) @ c2w_i`, flattened to `[N, 12]`."""
    c2w_ref = np.asarray(c2ws[int(reference_idx)], dtype=np.float64)
    w2c_ref = np.linalg.inv(c2w_ref)
    poses = [c2w_to_12dim(w2c_ref @ np.asarray(c2ws[int(idx)], dtype=np.float64)) for idx in target_indices]
    return torch.tensor(np.stack(poses, axis=0), dtype=torch.float32)


def compute_relative_pose_from_matrices(anchor_c2w: np.ndarray, c2w_list: Sequence[np.ndarray]) -> torch.Tensor:
    """Compute FP64 boundary-relative SE(3) poses against an explicit 4x4 anchor matrix."""
    w2c_ref = np.linalg.inv(np.asarray(anchor_c2w, dtype=np.float64))
    poses = [c2w_to_12dim(w2c_ref @ np.asarray(c2w, dtype=np.float64)) for c2w in c2w_list]
    return torch.tensor(np.stack(poses, axis=0), dtype=torch.float32)


def relative_poses_for_frame_indices(
    c2ws: Sequence[np.ndarray],
    anchor_frame_idx: int,
    frame_indices: Iterable,
) -> torch.Tensor:
    """Compute boundary-relative poses, substituting identity pose12 for `-inf` padding slots."""
    w2c_ref = np.linalg.inv(np.asarray(c2ws[int(anchor_frame_idx)], dtype=np.float64))
    poses = []
    for frame_idx in frame_indices:
        if is_padding_frame(frame_idx):
            poses.append(np.asarray(IDENTITY_RELATIVE_POSE, dtype=np.float64))
        else:
            poses.append(c2w_to_12dim(w2c_ref @ np.asarray(c2ws[int(frame_idx)], dtype=np.float64)))
    return torch.tensor(np.stack(poses, axis=0), dtype=torch.float32)


def relative_pose12_cpu_f64(anchor_c2w: torch.Tensor, poses_n44: torch.Tensor) -> torch.Tensor:
    """Compute `inv(anchor_c2w) @ poses` strictly on CPU float64 -> float32 (zero GPU float64)."""
    anc = anchor_c2w.detach().cpu().to(torch.float64)
    pos = poses_n44.detach().cpu().to(torch.float64)
    inv_anc = torch.linalg.inv(anc)
    rel = torch.matmul(inv_anc.unsqueeze(0), pos)
    return rel[:, :3, :].reshape(-1, 12).to(torch.float32)


def load_c2ws_from_file(path: str | Path, start_frame: int = 0, num_frames: int | None = None) -> np.ndarray:
    """Load `(N, 4, 4)` FP64 camera-to-world trajectory from `.npy` or `.json`."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        c2ws = np.asarray(np.load(p), dtype=np.float64)
    else:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "c2ws" in data:
            c2ws = np.asarray(data["c2ws"], dtype=np.float64)
        elif isinstance(data, list):
            c2ws = np.asarray(data, dtype=np.float64)
        else:
            raise KeyError(f"{p} must contain a top-level 'c2ws' array or list of 4x4 matrices.")
    if c2ws.ndim != 3 or c2ws.shape[-2:] != (4, 4):
        raise ValueError(f"Expected c2ws shape (N, 4, 4), got {c2ws.shape}.")
    end = None if num_frames is None else int(start_frame) + int(num_frames)
    sliced = c2ws[int(start_frame) : end]
    if len(sliced) == 0:
        raise ValueError("No camera poses remain after slicing.")
    return sliced
