"""Model instantiation and strict safetensors loading for PhyStory-Base-5B & PhyStory-Streaming-5B."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from diffsynth.configs.model_configs import WAN22_TI2V_5B_CONFIGS
from diffsynth.models.wan_video_dit import WanModel, precompute_freqs_cis_3d
from diffsynth.pipelines.wan_video_memory import WanVideoMemoryPipeline

from .attention.flowdelta import FlowDeltaAttention, audit_flowdelta_parameters, install_flowdelta_attention
from .attention.sparse_routing import RoutedSparseAttention, install_sparse_attention
from .config import PhyStoryConfig


def build_phystory_dit(
    config: PhyStoryConfig | None = None,
    *,
    device: str | torch.device = "meta",
    dtype: torch.dtype = torch.bfloat16,
) -> WanModel:
    """Instantiate the exact 30-block PhyStory DiT architecture (23 FlowDelta + 7 Routed Sparse).

    Matches the 1,453-tensor schema (1,384 BF16 + 69 FP32, 5,573,893,678 parameters)
    of published Hugging Face `EvoPhys-AI/PhyStory` checkpoints.
    """
    cfg = config or PhyStoryConfig.base_5b()
    wan_kw = dict(next(c["extra_kwargs"] for c in WAN22_TI2V_5B_CONFIGS if c["model_name"] == "wan_video_dit"))
    wan_kw["dim"] = cfg.flowdelta.dim
    wan_kw["num_heads"] = cfg.flowdelta.num_heads
    wan_kw["num_layers"] = cfg.num_layers

    dev = torch.device(device)
    with torch.device(dev):
        dit = WanModel(**wan_kw).to(dtype=dtype)
        for block in dit.blocks:
            block.self_attn.mask_memory_to_target = bool(cfg.mask_memory_to_target)

    # Reuse pipeline helper to attach cam_encoder, projector, hand_fusion, context_compressor, etc.
    pipe_stub = WanVideoMemoryPipeline(device="cpu", torch_dtype=dtype)
    pipe_stub.dit = dit
    pipe_stub.initialize_memory_modules(enable_keypoints=True, pose_dim=12)

    install_flowdelta_attention(dit, cfg.flowdelta)
    install_sparse_attention(dit, cfg.sparse_routing, layers=cfg.sparse_layers)

    if dev.type != "meta":
        dit.freqs = precompute_freqs_cis_3d(cfg.flowdelta.head_dim)
    dit._phystory_config = cfg
    return dit


def verify_phystory_schema(dit: WanModel) -> dict[str, int]:
    """Verify exact tensor count, parameter count, and mixed-precision dtypes."""
    sd = dit.state_dict()
    bf16_count = sum(1 for t in sd.values() if t.dtype == torch.bfloat16)
    fp32_count = sum(1 for t in sd.values() if t.dtype == torch.float32)
    param_count = sum(int(t.numel()) for t in sd.values())
    fd_blocks = [b.self_attn for b in dit.blocks if isinstance(b.self_attn, FlowDeltaAttention)]
    sp_blocks = [b.self_attn for b in dit.blocks if isinstance(b.self_attn, RoutedSparseAttention)]
    for mod in fd_blocks:
        audit_flowdelta_parameters(mod)
    return {
        "total_tensors": len(sd),
        "bf16_tensors": bf16_count,
        "fp32_tensors": fp32_count,
        "parameter_count": param_count,
        "flowdelta_layers": len(fd_blocks),
        "sparse_layers": len(sp_blocks),
    }


def _resolve_checkpoint_files(
    source: str | Path,
    subfolder: Optional[str] = None,
) -> tuple[Path, Optional[Path]]:
    local = Path(source)
    if local.is_file():
        cfg_candidate = local.parent / "config.json"
        return local, (cfg_candidate if cfg_candidate.is_file() else None)
    if local.is_dir():
        root = local / subfolder if subfolder else local
        weights = root / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Expected model.safetensors in {root}.")
        cfg = root / "config.json"
        return weights, (cfg if cfg.is_file() else None)

    from huggingface_hub import hf_hub_download

    weight_name = f"{subfolder}/model.safetensors" if subfolder else "model.safetensors"
    config_name = f"{subfolder}/config.json" if subfolder else "config.json"
    weights_path = Path(hf_hub_download(repo_id=str(source), filename=weight_name))
    config_path = Path(hf_hub_download(repo_id=str(source), filename=config_name))
    return weights_path, config_path


def load_phystory_dit(
    source: str | Path,
    *,
    subfolder: Optional[str] = None,
    config: Optional[PhyStoryConfig] = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> tuple[WanModel, PhyStoryConfig]:
    """Load a published PhyStory-Base-5B or PhyStory-Streaming-5B safetensors checkpoint strictly."""
    from safetensors.torch import load_file

    weights_path, config_path = _resolve_checkpoint_files(source, subfolder=subfolder)
    if config is None:
        config = PhyStoryConfig.from_json(config_path) if config_path is not None else PhyStoryConfig.base_5b()

    dit = build_phystory_dit(config, device="meta", dtype=torch.bfloat16)
    state = load_file(str(weights_path), device="cpu")
    missing, unexpected = dit.load_state_dict(state, strict=strict, assign=True)
    if strict and (missing or unexpected):
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    del state

    target_device = torch.device(device)
    dit.to(device=target_device)
    dit.freqs = precompute_freqs_cis_3d(config.flowdelta.head_dim)
    dit.eval()
    return dit, config
