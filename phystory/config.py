"""Configuration schemas matching Hugging Face PhyStory-Base-5B and PhyStory-Streaming-5B checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Optional, Tuple


DEFAULT_FLOWDELTA_LAYERS: Tuple[int, ...] = (
    0, 1, 2,
    4, 5, 6,
    8, 9, 10,
    12, 13, 14,
    16, 17, 18,
    20, 21, 22,
    24, 25, 26,
    28, 29,
)
DEFAULT_SPARSE_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27)
DEFAULT_P4_COEFFICIENTS: Tuple[float, float, float, float] = (
    0.49996419543247855,
    0.16606849104245758,
    0.03956639701147105,
    0.0055802728230956505,
)


@dataclass(frozen=True)
class FlowDeltaConfig:
    """23-layer Framewise Bidirectional FlowDelta (P4-D) linear attention configuration."""

    dim: int = 3072
    num_heads: int = 24
    head_dim: int = 128
    gate_rank: int = 128
    num_layers: int = 30
    sparse_layers: Tuple[int, ...] = DEFAULT_SPARSE_LAYERS
    use_k_short_conv: bool = True
    k_short_conv_kernel_size: int = 4
    k_short_conv_memory_causal: bool = False
    polynomial_degree: int = 4
    coefficients: Tuple[float, float, float, float] = DEFAULT_P4_COEFFICIENTS

    def __post_init__(self) -> None:
        if self.dim != self.num_heads * self.head_dim:
            raise ValueError(f"dim ({self.dim}) must equal num_heads * head_dim ({self.num_heads * self.head_dim}).")
        if self.use_k_short_conv and self.k_short_conv_kernel_size != 4:
            raise ValueError("TemporalKeyConv requires kernel size 4.")
        if len(self.coefficients) != 4:
            raise ValueError("P4-D Remez transform requires exactly 4 polynomial coefficients.")

    @property
    def flowdelta_layers(self) -> Tuple[int, ...]:
        return tuple(i for i in range(self.num_layers) if i not in self.sparse_layers)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SparseRoutingConfig:
    """7-layer VSA2 Routed Block-Sparse Softmax attention configuration."""

    topk: int = 32
    tile_shape: Tuple[int, int, int] = (4, 4, 4)
    router_pool_shape: Tuple[int, int, int] = (2, 2, 2)
    pooling: str = "scalar_head_learned"
    gate: str = "scalar"
    budget_scope: str = "shared_memory"
    target_full_attention: bool = True
    router_chunk_rows: int = 512

    @property
    def router_groups(self) -> int:
        c0, c1, c2 = self.tile_shape
        r0, r1, r2 = self.router_pool_shape
        return (c0 // r0) * (c1 // r1) * (c2 // r2)

    def __post_init__(self) -> None:
        if self.topk < 0:
            raise ValueError(f"topk must be non-negative, got {self.topk}.")
        if any(c <= 0 or r <= 0 or c % r != 0 for c, r in zip(self.tile_shape, self.router_pool_shape)):
            raise ValueError(
                f"router_pool_shape {self.router_pool_shape} must divide tile_shape {self.tile_shape}."
            )
        if self.budget_scope not in ("shared_memory", "memory_target"):
            raise ValueError(f"Unsupported budget_scope: {self.budget_scope!r}.")


@dataclass(frozen=True)
class ConditioningConfig:
    resolution: Tuple[int, int] = (480, 640)
    fps: int = 30
    memory_archive_fps: int = 2
    chunk_latents: int = 8
    chunk_frames: int = 32
    max_memory_frames: int = 2048
    active_memory_slots: Tuple[int, ...] = ()
    recent_window_slots: int = 64
    atomic_block_frames: int = 4
    head_pose: str = "se3_boundary_relative"
    hand_skeleton: str = "bimanual_21_joint_projected"
    text_conditioning: bool = False


@dataclass(frozen=True)
class SamplingConfig:
    num_inference_steps: int = 25
    timestep_shift: float = 5.0
    sigmas: Optional[Tuple[float, ...]] = None
    guidance_scale: float = 1.0


@dataclass(frozen=True)
class VAEConfig:
    pretrained_model: str = "Wan-AI/Wan2.2-TI2V-5B"
    dtype: str = "bfloat16"
    stateless_memory_encode: bool = True


@dataclass(frozen=True)
class PhyStoryConfig:
    """Top-level PhyStory checkpoint configuration."""

    model_type: str = "phystory_dit"
    model_name: str = "PhyStory-Base-5B"
    num_layers: int = 30
    parameter_count: int = 5573893678
    parameter_tensors: int = 1453
    flowdelta_layers: Tuple[int, ...] = DEFAULT_FLOWDELTA_LAYERS
    sparse_layers: Tuple[int, ...] = DEFAULT_SPARSE_LAYERS
    mask_memory_to_target: bool = True
    flowdelta: FlowDeltaConfig = field(default_factory=FlowDeltaConfig)
    sparse_routing: SparseRoutingConfig = field(default_factory=SparseRoutingConfig)
    conditioning: ConditioningConfig = field(default_factory=ConditioningConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    vae: VAEConfig = field(default_factory=VAEConfig)

    @classmethod
    def base_5b(cls) -> "PhyStoryConfig":
        """Canonical PhyStory-Base-5B configuration (K=8, 25-step Flow Matching)."""
        return cls(
            model_name="PhyStory-Base-5B",
            conditioning=ConditioningConfig(
                resolution=(480, 640),
                fps=30,
                memory_archive_fps=2,
                chunk_latents=8,
                chunk_frames=32,
                max_memory_frames=2048,
            ),
            sampling=SamplingConfig(num_inference_steps=25, timestep_shift=5.0, sigmas=None, guidance_scale=1.0),
        )

    @classmethod
    def streaming_5b(cls) -> "PhyStoryConfig":
        """Canonical PhyStory-Streaming-5B configuration (K=4, 3-NFE real-time streaming)."""
        return cls(
            model_name="PhyStory-Streaming-5B",
            conditioning=ConditioningConfig(
                resolution=(480, 640),
                fps=30,
                memory_archive_fps=2,
                chunk_latents=4,
                chunk_frames=16,
                max_memory_frames=2048,
                active_memory_slots=(160, 256),
                recent_window_slots=64,
                atomic_block_frames=4,
            ),
            sampling=SamplingConfig(
                num_inference_steps=3,
                timestep_shift=5.0,
                sigmas=(1.0, 0.8, 0.34, 0.0),
                guidance_scale=1.0,
            ),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhyStoryConfig":
        arch = data.get("architecture", {})
        fd_raw = arch.get("flowdelta_config", {})
        sp_raw = arch.get("sparse_routing_config", {})
        cond_raw = data.get("conditioning", {})
        samp_raw = data.get("sampling", {})
        vae_raw = data.get("vae", {})

        sparse_layers = tuple(int(i) for i in arch.get("sparse_layers", DEFAULT_SPARSE_LAYERS))
        flowdelta_layers = tuple(int(i) for i in arch.get("flowdelta_layers", DEFAULT_FLOWDELTA_LAYERS))
        num_layers = int(arch.get("num_layers", 30))

        fd = FlowDeltaConfig(
            dim=int(fd_raw.get("dim", 3072)),
            num_heads=int(fd_raw.get("num_heads", 24)),
            head_dim=int(fd_raw.get("head_dim", 128)),
            gate_rank=int(fd_raw.get("gate_rank", 128)),
            num_layers=num_layers,
            sparse_layers=sparse_layers,
            use_k_short_conv=bool(fd_raw.get("use_k_short_conv", True)),
            k_short_conv_kernel_size=int(fd_raw.get("k_short_conv_kernel_size", 4)),
            k_short_conv_memory_causal=bool(fd_raw.get("k_short_conv_memory_causal", False)),
            polynomial_degree=int(fd_raw.get("polynomial_degree", 4)),
            coefficients=tuple(float(c) for c in fd_raw.get("coefficients", DEFAULT_P4_COEFFICIENTS)),
        )
        sp = SparseRoutingConfig(
            topk=int(sp_raw.get("topk", 32)),
            tile_shape=tuple(int(v) for v in sp_raw.get("tile_shape", (4, 4, 4))),
            router_pool_shape=tuple(int(v) for v in sp_raw.get("router_pool_shape", (2, 2, 2))),
            pooling=str(sp_raw.get("pooling", "scalar_head_learned")),
            gate=str(sp_raw.get("gate", "scalar")),
            budget_scope=str(sp_raw.get("budget_scope", "shared_memory")),
            target_full_attention=bool(sp_raw.get("target_full_attention", True)),
            router_chunk_rows=int(sp_raw.get("router_chunk_rows", 512)),
        )
        cond = ConditioningConfig(
            resolution=tuple(int(v) for v in cond_raw.get("resolution", (480, 640))),
            fps=int(cond_raw.get("fps", 30)),
            memory_archive_fps=int(cond_raw.get("memory_archive_fps", 2)),
            chunk_latents=int(cond_raw.get("chunk_latents", 8)),
            chunk_frames=int(cond_raw.get("chunk_frames", 32)),
            max_memory_frames=int(cond_raw.get("max_memory_frames", 2048)),
            active_memory_slots=tuple(int(v) for v in cond_raw.get("active_memory_slots", ())),
            recent_window_slots=int(cond_raw.get("recent_window_slots", 64)),
            atomic_block_frames=int(cond_raw.get("atomic_block_frames", 4)),
            head_pose=str(cond_raw.get("head_pose", "se3_boundary_relative")),
            hand_skeleton=str(cond_raw.get("hand_skeleton", "bimanual_21_joint_projected")),
            text_conditioning=bool(cond_raw.get("text_conditioning", False)),
        )
        sigmas_raw = samp_raw.get("sigmas")
        samp = SamplingConfig(
            num_inference_steps=int(samp_raw.get("num_inference_steps", 25)),
            timestep_shift=float(samp_raw.get("timestep_shift", 5.0)),
            sigmas=None if sigmas_raw is None else tuple(float(s) for s in sigmas_raw),
            guidance_scale=float(samp_raw.get("guidance_scale", 1.0)),
        )
        vae = VAEConfig(
            pretrained_model=str(vae_raw.get("pretrained_model", "Wan-AI/Wan2.2-TI2V-5B")),
            dtype=str(vae_raw.get("dtype", "bfloat16")),
            stateless_memory_encode=bool(vae_raw.get("stateless_memory_encode", True)),
        )
        return cls(
            model_type=str(data.get("model_type", "phystory_dit")),
            model_name=str(data.get("model_name", "PhyStory-Base-5B")),
            num_layers=num_layers,
            parameter_count=int(arch.get("parameter_count", 5573893678)),
            parameter_tensors=int(arch.get("parameter_tensors", 1453)),
            flowdelta_layers=flowdelta_layers,
            sparse_layers=sparse_layers,
            mask_memory_to_target=bool(arch.get("mask_memory_to_target", True)),
            flowdelta=fd,
            sparse_routing=sp,
            conditioning=cond,
            sampling=samp,
            vae=vae,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "PhyStoryConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
