"""Verify exact 1,453-tensor PhyStory DiT schema & config compatibility on meta device."""

import torch

from phystory import PhyStoryConfig, build_phystory_dit
from phystory.model_loader import verify_phystory_schema


def test_base_and_streaming_meta_schema():
    for cfg in (PhyStoryConfig.base_5b(), PhyStoryConfig.streaming_5b()):
        dit = build_phystory_dit(cfg, device="meta", dtype=torch.bfloat16)
        schema = verify_phystory_schema(dit)
        assert schema["total_tensors"] == 1453
        assert schema["bf16_tensors"] == 1384
        assert schema["fp32_tensors"] == 69
        assert schema["parameter_count"] == 5573893678
        assert schema["flowdelta_layers"] == 23
        assert schema["sparse_layers"] == 7

        sd = dit.state_dict()
        # Verify mixed-precision FP32 parameters belong strictly to the 23 FlowDelta layers
        fp32_keys = sorted(k for k, v in sd.items() if v.dtype == torch.float32)
        assert len(fp32_keys) == 69
        for layer_idx in cfg.flowdelta_layers:
            assert f"blocks.{layer_idx}.self_attn.A_log" in fp32_keys
            assert f"blocks.{layer_idx}.self_attn.dt_bias" in fp32_keys
            assert f"blocks.{layer_idx}.self_attn.o_norm.weight" in fp32_keys
            assert tuple(sd[f"blocks.{layer_idx}.self_attn.conv_k.weight"].shape) == (3072, 1, 4)
            assert tuple(sd[f"blocks.{layer_idx}.self_attn.gate_proj.0.weight"].shape) == (128, 3072)
            assert tuple(sd[f"blocks.{layer_idx}.self_attn.gate_proj.1.weight"].shape) == (3072, 128)
        for layer_idx in cfg.sparse_layers:
            assert tuple(sd[f"blocks.{layer_idx}.self_attn.pool_scores.weight"].shape) == (24, 3072)
            assert tuple(sd[f"blocks.{layer_idx}.self_attn.gate.weight"].shape) == (24, 3072)
            assert tuple(sd[f"blocks.{layer_idx}.self_attn.gate.bias"].shape) == (24,)


def test_hf_config_roundtrip():
    raw = {
        "model_type": "phystory_dit",
        "model_name": "PhyStory-Streaming-5B",
        "architecture": {
            "num_layers": 30,
            "parameter_count": 5573893678,
            "parameter_tensors": 1453,
            "flowdelta_layers": list(PhyStoryConfig.streaming_5b().flowdelta_layers),
            "sparse_layers": [3, 7, 11, 15, 19, 23, 27],
            "mask_memory_to_target": True,
            "flowdelta_config": {
                "dim": 3072,
                "num_heads": 24,
                "head_dim": 128,
                "gate_rank": 128,
                "use_k_short_conv": True,
                "k_short_conv_kernel_size": 4,
                "k_short_conv_memory_causal": False,
                "polynomial_degree": 4,
                "coefficients": [
                    0.49996419543247855,
                    0.16606849104245758,
                    0.03956639701147105,
                    0.0055802728230956505,
                ],
            },
            "sparse_routing_config": {
                "topk": 32,
                "tile_shape": [4, 4, 4],
                "router_pool_shape": [2, 2, 2],
                "pooling": "scalar_head_learned",
                "gate": "scalar",
                "budget_scope": "shared_memory",
                "target_full_attention": True,
                "router_chunk_rows": 512,
            },
        },
        "conditioning": {
            "resolution": [480, 640],
            "fps": 30,
            "memory_archive_fps": 2,
            "chunk_latents": 4,
            "chunk_frames": 16,
            "active_memory_slots": [160, 256],
            "recent_window_slots": 64,
            "atomic_block_frames": 4,
        },
        "sampling": {
            "num_inference_steps": 3,
            "sigmas": [1.0, 0.8, 0.34, 0.0],
            "guidance_scale": 1.0,
        },
    }
    cfg = PhyStoryConfig.from_dict(raw)
    assert cfg.model_name == "PhyStory-Streaming-5B"
    assert cfg.sparse_routing.router_groups == 8
    assert cfg.sampling.sigmas == (1.0, 0.8, 0.34, 0.0)
    assert cfg.conditioning.chunk_latents == 4
