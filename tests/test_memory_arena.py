"""Unit tests for PagedMemoryArena two-tier 4-frame atomic paging and SE(3) pose invariance."""

import numpy as np
import torch

from phystory.attention.camera_hand import compute_relative_pose, relative_pose12_cpu_f64
from phystory.runtime.memory_arena import PagedMemoryArena


def _make_pose(tx: float, ty: float = 0.0, tz: float = 0.0, yaw_deg: float = 0.0) -> torch.Tensor:
    rad = np.deg2rad(yaw_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    m = torch.eye(4, dtype=torch.float32)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
    return m


def test_se3_boundary_relative_pose_invariance():
    # Rigid world transform G applied to every pose must leave inv(G*A) @ (G*B) == inv(A) @ B
    poses = torch.stack([_make_pose(0.1 * i, 0.02 * i, -0.05 * i, yaw_deg=5.0 * i) for i in range(6)])
    g = _make_pose(1.5, -0.7, 2.3, yaw_deg=37.0)
    poses_transformed = torch.matmul(g.unsqueeze(0), poses)

    rel_a = relative_pose12_cpu_f64(poses[0], poses)
    rel_b = relative_pose12_cpu_f64(poses_transformed[0], poses_transformed)
    assert torch.allclose(rel_a, rel_b, atol=1e-5)

    rel_np = compute_relative_pose(poses.numpy(), 0, list(range(6)))
    assert torch.allclose(rel_a, rel_np, atol=1e-5)


def test_paged_memory_arena_two_tier_atomic_selection():
    arena = PagedMemoryArena((4, 2, 2), device="cpu", dtype=torch.bfloat16, capacity=256, atomic_block_frames=4)
    # Ingest 100 frames (15-frame stride = 2 fps). Frames 8..11 look at query pose; rest look away.
    query_pose = _make_pose(0.0, 0.0, 0.0, yaw_deg=0.0)
    for i in range(100):
        fid = i * 15
        pose = query_pose if 8 <= i <= 11 else _make_pose(3.0, 0.0, 0.0, yaw_deg=180.0)
        arena.put(fid, torch.full((4, 2, 2), float(i), dtype=torch.bfloat16), None, pose)

    selected = arena.select_slots(cutoff_frame=100 * 15, memory_bin=32, query_c2w=query_pose, recent_window=16)
    assert selected.numel() == 32
    fids = arena.frame_ids.index_select(0, selected).tolist()
    # Strictly chronological oldest-to-newest
    assert fids == sorted(fids)
    # Tier 1 keeps latest 16 slots (84..99)
    assert fids[-16:] == [i * 15 for i in range(84, 100)]
    # Tier 2 retrieves the co-visible 4-frame atomic block (8..11) intact!
    for i in range(8, 12):
        assert i * 15 in fids
