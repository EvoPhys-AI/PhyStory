#!/usr/bin/env python3
"""Real-time interactive streaming CLI for PhyStory-Streaming-5B (K=4, 3-NFE, CUDA & MUSA)."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch

from phystory.attention.camera_hand import load_c2ws_from_file
from phystory.runtime.engine import PhyStoryEngine
from phystory.runtime.musa_engine import PhyStoryMusaEngine


def _load_image_u8(path: Path, height: int, width: int) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((width, height), Image.BICUBIC)
    return np.array(img, dtype=np.uint8, copy=True)


def _load_video_u8(path: Path, height: int, width: int, num_frames: int) -> np.ndarray:
    reader = imageio.get_reader(str(path))
    frames = []
    for frame in reader:
        img = Image.fromarray(frame).convert("RGB").resize((width, height), Image.BICUBIC)
        frames.append(np.asarray(img, dtype=np.uint8))
        if len(frames) >= num_frames:
            break
    reader.close()
    if len(frames) < num_frames:
        raise ValueError(f"Keypoint video {path} has only {len(frames)} frames; expected {num_frames}.")
    return np.stack(frames, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="PhyStory-Streaming-5B real-time streaming rollout.")
    parser.add_argument("--checkpoint", default="EvoPhys-AI/PhyStory", help="HF repo id or local checkpoint dir.")
    parser.add_argument("--subfolder", default="PhyStory-Streaming-5B", help="Checkpoint subfolder inside repo.")
    parser.add_argument("--vae-path", required=True, help="Path to Wan2.2_VAE.pth from Wan-AI/Wan2.2-TI2V-5B.")
    parser.add_argument("--init-image", required=True, help="Path to initial RGB frame (PNG/JPG).")
    parser.add_argument("--poses", required=True, help="Path to (N, 4, 4) c2w trajectory (.npy or .json).")
    parser.add_argument("--hand-video", default=None, help="Optional projected bimanual 21-joint skeleton video.")
    parser.add_argument("--prompt-emb", default=None, help="Optional precomputed null/text embedding .pt file.")
    parser.add_argument("--output", default="phystory_streaming_rollout.mp4", help="Output MP4 video path.")
    parser.add_argument("--memory-slots", type=int, default=160, help="Active paged memory slots (160 or 256).")
    parser.add_argument("--epoch-gauge", type=int, default=0, help="Epoch-Gauge refresh period E (0=off, e.g. 4).")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed.")
    parser.add_argument("--device", default=None, help="Device override (e.g. cuda:0, musa:0, cpu).")
    parser.add_argument("--compile-vae", action="store_true", help="Enable torch.compile on Wan2.2 VAE (CUDA).")
    args = parser.parse_args()

    use_musa = (args.device is not None and args.device.startswith("musa")) or (
        args.device is None and not torch.cuda.is_available() and hasattr(torch, "musa") and torch.musa.is_available()
    )
    if use_musa:
        engine: PhyStoryEngine = PhyStoryMusaEngine(
            checkpoint=args.checkpoint,
            subfolder=args.subfolder or None,
            vae_path=args.vae_path,
            device=args.device or "musa:0",
            epoch_gauge_chunks=args.epoch_gauge,
        )
    else:
        engine = PhyStoryEngine(
            checkpoint=args.checkpoint,
            subfolder=args.subfolder or None,
            vae_path=args.vae_path,
            device=args.device,
            compile_vae=args.compile_vae,
            epoch_gauge_chunks=args.epoch_gauge,
        )

    height, width = engine.config.conditioning.resolution
    c2ws = load_c2ws_from_file(args.poses)
    init_u8 = _load_image_u8(Path(args.init_image), height=height, width=width)
    kp_u8 = (
        _load_video_u8(Path(args.hand_video), height=height, width=width, num_frames=len(c2ws))
        if args.hand_video
        else None
    )
    prompt_emb = torch.load(args.prompt_emb, map_location="cpu", weights_only=True) if args.prompt_emb else None

    result = engine.generate_rollout(
        initial_frame_u8=init_u8,
        c2ws=c2ws,
        keypoint_frames_u8=kp_u8,
        prompt_emb=prompt_emb,
        memory_bin=args.memory_slots,
        seed=args.seed,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_path), list(result.frames_u8), fps=engine.config.conditioning.fps)
    fps_eff = (len(result.frames_u8) - 1) / max(result.total_time_s, 1e-6)
    print(
        f"Saved {len(result.frames_u8)} frames to {out_path} in {result.total_time_s:.2f}s "
        f"(effective {fps_eff:.2f} fps across {len(result.chunk_times_s)} chunks)."
    )


if __name__ == "__main__":
    main()
