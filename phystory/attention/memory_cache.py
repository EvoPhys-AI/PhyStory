"""Step-0 ClipMemoryCache, ClipRouteCache, and cached target-only block runner."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Optional

import torch


_ACTIVE_CLIP_ROUTES: ContextVar[Optional["ClipRouteCache"]] = ContextVar(
    "phystory_active_clip_routes",
    default=None,
)


def current_clip_routes() -> Optional["ClipRouteCache"]:
    return _ACTIVE_CLIP_ROUTES.get()


class ClipRouteCache:
    """Optional Step-0 sparse route mask cache reused across denoising steps of one clip."""

    def __init__(self, num_layers: int):
        self._masks: list[Optional[torch.Tensor]] = [None] * int(num_layers)
        self._token = None
        self.closed = False

    def mask(self, layer_index: int) -> Optional[torch.Tensor]:
        if self.closed or layer_index is None:
            return None
        return self._masks[int(layer_index)]

    def capture(self, layer_index: int, selected_mask: torch.Tensor) -> None:
        if self.closed or layer_index is None:
            return
        self._masks[int(layer_index)] = selected_mask.detach().clone()

    def close(self) -> None:
        self._masks.clear()
        self.closed = True

    def __enter__(self):
        self._token = _ACTIVE_CLIP_ROUTES.set(self)
        return self

    def __exit__(self, *exc):
        if self._token is not None:
            _ACTIVE_CLIP_ROUTES.reset(self._token)
            self._token = None


class LayerMemory:
    """Per-layer captured Step-0 memory state (FlowDelta FP32 state or Sparse payload)."""

    def __init__(self) -> None:
        self.kind: Optional[str] = None
        self.state: Optional[torch.Tensor] = None
        self.sparse = None
        self.key: Optional[torch.Tensor] = None
        self.value: Optional[torch.Tensor] = None
        self.mask: Optional[torch.Tensor] = None

    def capture_state(self, state: torch.Tensor) -> None:
        if self.kind is not None:
            raise RuntimeError("Layer memory was already captured.")
        self.state = state.detach().clone()
        self.kind = "flowdelta"

    def capture_sparse(self, payload) -> None:
        if self.kind is not None:
            raise RuntimeError("Layer memory was already captured.")
        self.sparse = payload
        self.kind = "routed_sparse"

    def capture_kv(self, key: torch.Tensor, value: torch.Tensor, mask: Optional[torch.Tensor]) -> None:
        if self.kind is not None:
            raise RuntimeError("Layer memory was already captured.")
        self.key = key.detach().clone()
        self.value = value.detach().clone()
        self.mask = None if mask is None else mask.detach().clone()
        self.kind = "softmax"


class ClipPrefix:
    """Step-invariant forward inputs of one clip (text/context/hand tokens, RoPE, poses)."""

    def __init__(self, signature) -> None:
        self.signature = signature
        self.values: dict = {}
        self.ready: bool = False


class ClipMemoryCache:
    """Inference-only Step-0 memory cache for one denoising clip."""

    def __init__(self, num_layers: int):
        self.layers = [LayerMemory() for _ in range(int(num_layers))]
        self.ready = False
        self.closed = False
        self.active = False
        self.signature = None
        self.memory_tokens: Optional[int] = None
        self.next_layer = 0
        self.steps = 0
        self.prefix: Optional[ClipPrefix] = None

    def clip_prefix(self, signature) -> ClipPrefix:
        if self.closed:
            raise RuntimeError("ClipMemoryCache is closed.")
        if self.prefix is None or self.prefix.signature != signature:
            self.prefix = ClipPrefix(signature)
        return self.prefix

    def begin(self, memory_tokens: int, signature) -> None:
        if self.closed or self.active:
            raise RuntimeError("ClipMemoryCache is closed or already active.")
        if memory_tokens <= 0:
            raise ValueError("ClipMemoryCache requires nonempty memory.")
        if self.ready:
            if memory_tokens != self.memory_tokens or (self.signature is not None and signature != self.signature):
                raise ValueError("Clip conditions changed; create a new ClipMemoryCache.")
            if self.signature is None:
                self.signature = signature
        else:
            self.memory_tokens = int(memory_tokens)
            self.signature = signature
        self.next_layer = 0
        self.active = True

    def layer(self, index: int) -> LayerMemory:
        if not self.active or index != self.next_layer:
            raise RuntimeError("ClipMemoryCache layers must execute in sequential order.")
        self.next_layer += 1
        return self.layers[index]

    def finish(self) -> None:
        if not self.active or self.next_layer != len(self.layers):
            raise RuntimeError("ClipMemoryCache step did not execute every layer.")
        if any(layer.kind is None for layer in self.layers):
            raise RuntimeError("ClipMemoryCache step did not capture every layer.")
        self.ready = True
        self.active = False
        self.steps += 1

    def close(self) -> None:
        self.layers.clear()
        self.prefix = None
        self.signature = None
        self.ready = False
        self.active = False
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@torch.no_grad()
def target_attention(
    attention,
    x: torch.Tensor,
    freqs: torch.Tensor,
    mask: Optional[torch.Tensor],
    entry: LayerMemory,
    target_grid: tuple[int, int, int],
    sparse_provider=None,
    sparse_runtime=None,
    block_idx=None,
) -> torch.Tensor:
    del sparse_provider, sparse_runtime, block_idx
    if entry.kind == "flowdelta":
        return attention.forward_cached_target(x, freqs, mask, entry.state, target_grid)
    if entry.kind == "routed_sparse":
        return attention.forward_cached_target(x, freqs, mask, entry.sparse, target_grid)
    if entry.kind == "softmax":
        from diffsynth.models.wan_video_dit import rope_apply

        q = rope_apply(attention.norm_q(attention.q(x)), freqs, attention.num_heads)
        k = torch.cat((entry.key, rope_apply(attention.norm_k(attention.k(x)), freqs, attention.num_heads)), dim=1)
        v = torch.cat((entry.value, attention.v(x)), dim=1)
        key_mask = None if entry.mask is None or mask is None else torch.cat((entry.mask, mask), dim=1)
        out = attention.o(attention.attn(q, k, v, query_mask=mask, key_mask=key_mask))
        return out if mask is None else out.masked_fill(~mask.unsqueeze(-1), 0)
    raise ValueError(f"Layer has unsupported cached memory kind: {entry.kind!r}.")


@torch.no_grad()
def target_block(
    block,
    x: torch.Tensor,
    context: torch.Tensor,
    t_mod: torch.Tensor,
    freqs: torch.Tensor,
    *,
    entry: LayerMemory,
    cam_pose: torch.Tensor,
    hand_tokens: torch.Tensor,
    token_valid_mask: Optional[torch.Tensor],
    time_group_split,
    target_grid: tuple[int, int, int],
    sparse_provider=None,
    sparse_runtime=None,
    block_idx=None,
) -> torch.Tensor:
    """Execute one DiT block strictly on target tokens using cached Step-0 memory."""
    from diffsynth.models.wan_video_dit import modulate

    has_sequence = t_mod.ndim == 4
    values = (block.modulation + t_mod).chunk(6, dim=2 if has_sequence else 1)
    if has_sequence:
        values = tuple(v.squeeze(2) for v in values)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = values

    hidden = modulate(block.norm1(x), shift_msa, scale_msa, time_group_split)
    if hasattr(block, "cam_encoder"):
        hidden = hidden + block._expand_camera_embedding(hidden, cam_pose)
    if hasattr(block, "hand_fusion"):
        hidden = block.hand_fusion(hidden, hand_tokens)

    out_a = target_attention(
        block.self_attn,
        hidden,
        freqs,
        token_valid_mask,
        entry,
        target_grid,
        sparse_provider=sparse_provider,
        sparse_runtime=sparse_runtime,
        block_idx=block_idx,
    )
    if hasattr(block, "projector"):
        out_a = block.projector(out_a)
    if token_valid_mask is not None:
        out_a = out_a.masked_fill(~token_valid_mask.unsqueeze(-1), 0)
    x = block.gate(x, gate_msa, out_a, time_group_split)
    x = x + block.cross_attn(block.norm3(x), context, query_mask=token_valid_mask)
    hidden = modulate(block.norm2(x), shift_mlp, scale_mlp, time_group_split)
    return block.gate(x, gate_mlp, block.ffn(hidden), time_group_split)
