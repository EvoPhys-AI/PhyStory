"""Unit tests for FlowDelta P4-D Remez transform, TemporalKeyConv, and Step-0 cache parity."""

import torch

from diffsynth.models.wan_video_dit import SelfAttention
from phystory.attention.flowdelta import (
    FlowDeltaAttention,
    p4_transform,
    polynomial_transform,
)
from phystory.attention.layout import build_hybrid_metadata
from phystory.attention.memory_cache import LayerMemory
from phystory.attention.short_conv import TemporalKeyConv
from phystory.config import FlowDeltaConfig


def test_p4_transform_matches_matrix_exp_and_is_contractive():
    torch.manual_seed(42)
    bh, f, d, s = 4, 3, 16, 12
    # Construct PSD negative Gram matrices C = -K^T diag(beta) K with ||K||_2 <= 1, decay in (0.1, 1.0]
    k = torch.randn(bh, f, s, d, dtype=torch.float64)
    k = k / (k.norm(dim=-1, keepdim=True) + 1e-6) * (s ** -0.5)
    beta = torch.rand(bh, f, s, 1, dtype=torch.float64) * 0.9
    v = torch.randn(bh, f, s, d, dtype=torch.float64)
    c = -(k.transpose(-1, -2) @ (beta * k))
    a = k.transpose(-1, -2) @ (beta * v)
    g = torch.rand(bh, f, d, dtype=torch.float64) * 0.85 + 0.15

    # Exact oracle via matrix_exp(N)
    n = c * g[..., None, :] + torch.diag_embed(g - 1.0)
    eye = torch.eye(d, dtype=torch.float64).expand_as(n)
    c_oracle = torch.matrix_exp(n) - eye
    c_p12, a_p12 = polynomial_transform(c, a, g, degree=12)
    c_p4, a_p4 = p4_transform(c, a, g)

    assert (c_p12 - c_oracle).abs().max().item() < 1e-9
    assert (c_p4 - c_oracle).abs().max().item() < 2e-4
    assert (a_p4 - a_p12).abs().max().item() < 2e-4

    # 1-Lipschitz stability: spectral norm of (I + C_eff) <= 1 + eps
    transition = eye + c_p4
    sv = torch.linalg.svdvals(transition)
    assert sv.max().item() <= 1.0 + 1e-4


def test_temporal_key_conv_identity_and_symmetric():
    torch.manual_seed(0)
    conv = TemporalKeyConv(channels=32, dtype=torch.bfloat16)
    qkv = torch.randn(1, 6 * 4, 3, 2, 16, dtype=torch.bfloat16)
    # Identity initialization (tap -1 = 1, others = 0) preserves K exactly
    out = conv(qkv, frames=6, spatial=4, causal=False)
    assert torch.equal(out[:, :, 0], qkv[:, :, 0])
    assert torch.equal(out[:, :, 2], qkv[:, :, 2])
    assert torch.allclose(out[:, :, 1].float(), qkv[:, :, 1].float(), atol=1e-3)


def test_flowdelta_step0_cache_exact_parity():
    torch.manual_seed(7)
    dim, heads, head_dim = 64, 4, 16
    cfg = FlowDeltaConfig(dim=dim, num_heads=heads, head_dim=head_dim, gate_rank=16, num_layers=1, sparse_layers=())
    base = SelfAttention(dim=dim, num_heads=heads).to(dtype=torch.bfloat16)
    mod = FlowDeltaAttention(base, cfg).eval()

    cf, ch, cw = 4, 2, 2
    tf, th, tw = 3, 2, 2
    ct, tt = cf * ch * cw, tf * th * tw
    x = torch.randn(1, ct + tt, dim, dtype=torch.bfloat16)
    phase = torch.randn(1, ct + tt, 1, head_dim // 2)
    freqs = torch.complex(torch.cos(phase), torch.sin(phase)).to(torch.complex64)

    ctx_valid = torch.tensor([[False, True, True, True]], dtype=torch.bool)
    ctx_fids = torch.tensor([[float("-inf"), 0.0, 15.0, 30.0]], dtype=torch.float32)
    ctx_off = torch.tensor([[0.0, -30.0, -15.0, 0.0]], dtype=torch.float32)
    tok_mask = torch.cat([ctx_valid.repeat_interleave(ch * cw, 1), torch.ones(1, tt, dtype=torch.bool)], dim=1)
    meta = build_hybrid_metadata(
        context_grid=(cf, ch, cw),
        target_grid=(tf, th, tw),
        context_valid_frame_mask=ctx_valid,
        context_frame_indices=ctx_fids,
        context_time_offsets=ctx_off,
        target_rope_positions=torch.arange(tf, dtype=torch.int64).unsqueeze(0),
        token_valid_mask=tok_mask,
    )

    entry = LayerMemory()
    with torch.no_grad():
        full_out = mod(
            x,
            freqs,
            metadata=meta,
            token_valid_mask=tok_mask,
            memory_token_count=ct,
            memory_cache_entry=entry,
        )
        assert entry.kind == "flowdelta"
        assert tuple(entry.state.shape) == (1, heads, head_dim, head_dim)
        assert entry.state.dtype == torch.float32

        cached_out = mod.forward_cached_target(
            x[:, ct:].contiguous(),
            freqs[:, ct:],
            tok_mask[:, ct:],
            entry.state,
            (tf, th, tw),
        )

    assert torch.allclose(full_out[:, ct:].float(), cached_out.float(), atol=1e-3, rtol=1e-3)


def test_end_to_end_hybrid_pipeline_step0_and_cached_step1():
    """Verify full 2-block hybrid (1 FlowDelta + 1 RoutedSparse) WanVideoMemoryPipeline Step-0 -> Step-1 parity."""
    from diffsynth.models.wan_video_dit import WanModel, precompute_freqs_cis_3d
    from diffsynth.pipelines.wan_video_memory import WanVideoMemoryPipeline
    from phystory.attention.flowdelta import install_flowdelta_attention
    from phystory.attention.memory_cache import ClipMemoryCache, ClipRouteCache
    from phystory.attention.sparse_routing import install_sparse_attention
    from phystory.config import SparseRoutingConfig
    from phystory.runtime.epoch_gauge import run_cached_step_eager

    torch.manual_seed(123)
    dim, heads, head_dim = 64, 2, 32
    dit = WanModel(
        dim=dim,
        in_dim=4,
        ffn_dim=128,
        out_dim=4,
        text_dim=16,
        freq_dim=32,
        eps=1e-6,
        patch_size=(1, 2, 2),
        num_heads=heads,
        num_layers=2,
        seperated_timestep=True,
        fuse_vae_embedding_in_latents=True,
    ).to(dtype=torch.bfloat16)
    dit.freqs = precompute_freqs_cis_3d(head_dim)
    for b in dit.blocks:
        b.self_attn.mask_memory_to_target = True

    pipe = WanVideoMemoryPipeline(device="cpu", torch_dtype=torch.bfloat16)
    pipe.dit = dit
    pipe.initialize_memory_modules(enable_keypoints=True, pose_dim=12)
    fd_cfg = FlowDeltaConfig(dim=dim, num_heads=heads, head_dim=head_dim, gate_rank=16, num_layers=2, sparse_layers=(1,))
    sp_cfg = SparseRoutingConfig(topk=2, tile_shape=(4, 4, 4), router_pool_shape=(2, 2, 2))
    install_flowdelta_attention(dit, fd_cfg)
    install_sparse_attention(dit, sp_cfg, layers=(1,))
    dit.eval()

    # Context: 4 frames of (4, 8, 8) -> context_compressor (1,4,4) -> (4, 2, 2)
    # Target:  3 frames of (4, 8, 8) -> patch_embedding (1,2,2)    -> (3, 4, 4)
    ctx_lat = torch.randn(1, 4, 4, 8, 8, dtype=torch.bfloat16)
    tgt_lat = torch.randn(1, 4, 3, 8, 8, dtype=torch.bfloat16)
    ctx_pose = torch.randn(1, 4, 12, dtype=torch.bfloat16)
    tgt_pose = torch.randn(1, 3, 12, dtype=torch.bfloat16)
    text_ctx = torch.zeros(1, 4, 16, dtype=torch.bfloat16)
    ctx_fids = torch.tensor([[float("-inf"), 0.0, 15.0, 30.0]], dtype=torch.float32)
    tgt_fids = torch.tensor([[30.0, 31.0, 35.0]], dtype=torch.float32)
    ctx_mask = torch.tensor([[False, True, True, True]], dtype=torch.bool)
    ts = torch.tensor([500.0], dtype=torch.float32)

    mc = ClipMemoryCache(2)
    rc = ClipRouteCache(2)
    with torch.no_grad():
        out_step0 = pipe.forward(
            context_latents=ctx_lat,
            target_latents=tgt_lat,
            context_pose=ctx_pose,
            target_pose=tgt_pose,
            timestep=ts,
            context=text_ctx,
            context_frame_indices=ctx_fids,
            target_frame_indices=tgt_fids,
            context_valid_mask=ctx_mask,
            memory_cache=mc,
            route_cache=rc,
        )
        out_step1_pipe = pipe.forward(
            context_latents=ctx_lat,
            target_latents=tgt_lat,
            context_pose=ctx_pose,
            target_pose=tgt_pose,
            timestep=ts,
            context=text_ctx,
            context_frame_indices=ctx_fids,
            target_frame_indices=tgt_fids,
            context_valid_mask=ctx_mask,
            memory_cache=mc,
            route_cache=rc,
        )
        out_step1_eager = run_cached_step_eager(dit, mc, text_ctx, tgt_lat, 500.0)
    mc.close()
    rc.close()

    assert out_step0.shape == tgt_lat.shape
    assert torch.allclose(out_step0.float(), out_step1_pipe.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(out_step1_pipe.float(), out_step1_eager.float(), atol=1e-2, rtol=1e-2)
