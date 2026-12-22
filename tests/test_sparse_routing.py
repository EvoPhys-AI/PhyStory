"""Unit tests for CubeLayout round-trip, RoutedSparseAttention, and Step-0 cache parity."""

import torch

from diffsynth.models.wan_video_dit import SelfAttention, rope_apply
from phystory.attention.layout import build_cube_layout
from phystory.attention.memory_cache import LayerMemory
from phystory.attention.sparse_routing import RoutedSparseAttention, fine_attention_reference
from phystory.config import SparseRoutingConfig
from phystory.kernels.cuda.sparse_fine_cuda import gathered_fine_rect_sdpa


def test_cube_layout_pack_unpack_roundtrip():
    layout = build_cube_layout(
        memory_grid=(6, 5, 7),
        target_grid=(5, 6, 8),
        cube_shape=(4, 4, 4),
        router_shape=(2, 2, 2),
        device="cpu",
    )
    assert layout.tokens_per_block == 64
    assert layout.router_groups == 8
    x = torch.randn(2, layout.token_count, 16)
    packed = layout.pack(x)
    assert packed.shape == (2, layout.block_count, 64, 16)
    unpacked = layout.unpack(packed)
    assert torch.equal(x, unpacked)


def test_routed_sparse_step0_cache_exact_parity():
    torch.manual_seed(11)
    dim, heads, head_dim = 64, 4, 16
    cfg = SparseRoutingConfig(
        topk=2,
        tile_shape=(4, 4, 4),
        router_pool_shape=(2, 2, 2),
        budget_scope="shared_memory",
        target_full_attention=True,
    )
    dense = SelfAttention(dim=dim, num_heads=heads).to(dtype=torch.bfloat16)
    dense.mask_memory_to_target = True
    mod = RoutedSparseAttention(dense, cfg, rope_apply=rope_apply, layer_index=0).eval()
    with torch.no_grad():
        mod.pool_scores.weight.normal_(0.0, 0.05)
        mod.gate.weight.normal_(0.0, 0.05)
        mod.gate.bias.fill_(0.25)

    mem_grid = (4, 4, 4)
    tgt_grid = (4, 4, 4)
    layout = build_cube_layout(mem_grid, tgt_grid, cube_shape=cfg.tile_shape, router_shape=cfg.router_pool_shape)
    mod.layout = layout

    x = torch.randn(1, layout.token_count, dim, dtype=torch.bfloat16)
    phase = torch.randn(1, layout.token_count, 1, head_dim // 2)
    freqs = torch.complex(torch.cos(phase), torch.sin(phase)).to(torch.complex64)
    mask = torch.ones(1, layout.token_count, dtype=torch.bool)
    mask[:, :16] = False  # Simulate left-padded memory frame

    entry = LayerMemory()
    with torch.no_grad():
        full_out = mod(
            x,
            freqs,
            token_valid_mask=mask,
            memory_token_count=layout.memory_token_count,
            memory_cache_entry=entry,
        )
        assert entry.kind == "routed_sparse"
        cached_out = mod.forward_cached_target(
            x[:, layout.memory_token_count :].contiguous(),
            freqs[:, layout.memory_token_count :],
            mask[:, layout.memory_token_count :],
            entry.sparse,
            tgt_grid,
        )

    assert torch.allclose(
        full_out[:, layout.memory_token_count :].float(),
        cached_out.float(),
        atol=1e-2,
        rtol=1e-2,
    )
    # Invalid memory tokens must remain zeroed
    assert torch.equal(full_out[:, :16], torch.zeros_like(full_out[:, :16]))


def test_gathered_fine_rect_sdpa_matches_reference():
    torch.manual_seed(23)
    B, H, Nq, Nk, T, D = 1, 4, 7, 10, 64, 32
    q = torch.randn(B, H, Nq, T, D, dtype=torch.bfloat16)
    k = torch.randn(B, H, Nk, T, D, dtype=torch.bfloat16)
    v = torch.randn(B, H, Nk, T, D, dtype=torch.bfloat16)

    q_valid = torch.ones(B, Nq, T, dtype=torch.bool)
    q_valid[:, 0, :20] = False
    q_valid[:, 2, :] = False  # completely invalid query cube
    k_valid = torch.ones(B, Nk, T, dtype=torch.bool)
    k_valid[:, 0, :] = False  # completely padded memory cube
    k_valid[:, 1, :12] = False

    q_types = torch.tensor([[0, 0, 0, 0, 1, 1, 1]], dtype=torch.int64)
    k_types = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.int64)
    selected = torch.rand(B, H, Nq, Nk) > 0.45
    forbidden = (q_types[:, :, None] == 0) & (k_types[:, None, :] == 1)
    sel_masked = selected & ~forbidden[:, None]

    ref = fine_attention_reference(q, k, v, q_valid, k_valid, q_types, k_types, selected)
    fast = gathered_fine_rect_sdpa(q, k, v, q_valid, k_valid, sel_masked, q_block_chunk=3)
    assert torch.isfinite(fast).all()
    assert torch.allclose(ref.float(), fast.float(), atol=1.5e-2, rtol=1.5e-2)
    assert torch.equal(fast[:, :, 2], torch.zeros_like(fast[:, :, 2]))
