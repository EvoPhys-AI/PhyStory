"""Inference-only PhyStory DiT backbone (Wan2.2 5B hybrid architecture)."""
from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .wan_memory_optim import (
    multi_group_gate,
    multi_group_modulate,
    two_group_gate,
    two_group_modulate,
)
from .wan_sparse_attention import (
    SparseAttentionProvider,
    SparseAttentionRuntime,
    validate_sparse_attention_outputs,
)

try:
    import flash_attn_interface

    _FLASH_ATTN_3_VARLEN_FUNC = getattr(flash_attn_interface, "flash_attn_varlen_func", None)
    FLASH_ATTN_3_AVAILABLE = hasattr(flash_attn_interface, "flash_attn_func")
    FLASH_ATTN_3_VARLEN_AVAILABLE = _FLASH_ATTN_3_VARLEN_FUNC is not None
except ModuleNotFoundError:
    flash_attn_interface = None
    _FLASH_ATTN_3_VARLEN_FUNC = None
    FLASH_ATTN_3_AVAILABLE = False
    FLASH_ATTN_3_VARLEN_AVAILABLE = False

try:
    import flash_attn

    _FLASH_ATTN_2_VARLEN_FUNC = getattr(flash_attn, "flash_attn_varlen_func", None)
    if _FLASH_ATTN_2_VARLEN_FUNC is None:
        from flash_attn.flash_attn_interface import flash_attn_varlen_func as _FLASH_ATTN_2_VARLEN_FUNC
    FLASH_ATTN_2_AVAILABLE = _FLASH_ATTN_2_VARLEN_FUNC is not None
except ModuleNotFoundError:
    _FLASH_ATTN_2_VARLEN_FUNC = None
    FLASH_ATTN_2_AVAILABLE = False


def _musa_disable_flash_sdpa() -> bool:
    return os.environ.get("PHYSTORY_MUSA_DISABLE_FLASH_SDPA", "1") != "0"


def _mask_memory_to_target() -> bool:
    return os.environ.get("PHYSTORY_MASK_MEMORY_TO_TARGET", "1").lower() in ("1", "true", "yes", "on")


def _use_cuda_fa3_varlen() -> bool:
    return os.environ.get("PHYSTORY_CUDA_USE_FA3_VARLEN", "0").lower() in ("1", "true", "yes", "on")


def _use_cuda_fa4() -> bool:
    return os.environ.get("PHYSTORY_CUDA_USE_FA4", "0") == "1"


def _configure_musa_sdpa_backends() -> None:
    if not getattr(torch.version, "musa", None) or not _musa_disable_flash_sdpa():
        return
    torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)


_configure_musa_sdpa_backends()


def _scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask=None):
    if q.device.type in ("musa", "npu") and _musa_disable_flash_sdpa():
        backends = [
            torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
            torch.nn.attention.SDPBackend.MATH,
        ]
        with torch.nn.attention.sdpa_kernel(backends):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)


def _normalize_musa_attention_dtype(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    if q.device.type not in ("musa", "npu"):
        return q, k, v
    if not any(t.dtype == torch.float64 for t in (q, k, v)):
        return q, k, v
    target_dtype = next((t.dtype for t in (q, k, v) if t.dtype in (torch.bfloat16, torch.float16)), torch.bfloat16)
    return q.to(target_dtype), k.to(target_dtype), v.to(target_dtype)


def _normalize_attention_mask(mask, batch_size: int, seq_len: int, device: torch.device, name: str):
    if mask is None:
        return None
    if mask.ndim != 2 or tuple(mask.shape) != (batch_size, seq_len):
        raise ValueError(f"{name} must have shape {(batch_size, seq_len)}, got {tuple(mask.shape)}.")
    return mask.to(device=device, dtype=torch.bool)


def _masked_sdpa_attention(q, k, v, num_heads, query_mask, key_mask):
    q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
    k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
    v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
    attn_mask = None if key_mask is None else key_mask[:, None, None, :]
    x = _scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    if query_mask is not None:
        x = x.masked_fill(~query_mask[:, None, :, None], 0)
    return rearrange(x, "b n s d -> b s (n d)", n=num_heads)


def _flash_attention_2_varlen(q, k, v, num_heads, query_mask=None, key_mask=None):
    batch_size, q_seq_len = q.shape[:2]
    k_seq_len = k.shape[1]
    q = rearrange(q, "b s (n d) -> (b s) n d", n=num_heads).contiguous()
    k = rearrange(k, "b s (n d) -> (b s) n d", n=num_heads).contiguous()
    v = rearrange(v, "b s (n d) -> (b s) n d", n=num_heads).contiguous()
    if query_mask is not None or key_mask is not None:
        return _masked_sdpa_attention(
            rearrange(q, "(b s) n d -> b s (n d)", b=batch_size, s=q_seq_len),
            rearrange(k, "(b s) n d -> b s (n d)", b=batch_size, s=k_seq_len),
            rearrange(v, "(b s) n d -> b s (n d)", b=batch_size, s=k_seq_len),
            num_heads,
            query_mask,
            key_mask,
        )
    cu_q = torch.arange(batch_size + 1, device=q.device, dtype=torch.int32) * q_seq_len
    cu_k = torch.arange(batch_size + 1, device=q.device, dtype=torch.int32) * k_seq_len
    x = _FLASH_ATTN_2_VARLEN_FUNC(
        q, k, v,
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=q_seq_len, max_seqlen_k=k_seq_len,
        dropout_p=0.0, causal=False,
    )
    if isinstance(x, tuple):
        x = x[0]
    return rearrange(x.unflatten(0, (batch_size, q_seq_len)), "b s n d -> b s (n d)", n=num_heads)


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    compatibility_mode: bool = False,
    query_mask: Optional[torch.Tensor] = None,
    key_mask: Optional[torch.Tensor] = None,
):
    q, k, v = _normalize_musa_attention_dtype(q, k, v)
    output_dtype = v.dtype
    batch_size, q_seq_len = q.shape[:2]
    k_seq_len = k.shape[1]
    query_mask = _normalize_attention_mask(query_mask, batch_size, q_seq_len, q.device, "query_mask")
    key_mask = _normalize_attention_mask(key_mask, batch_size, k_seq_len, k.device, "key_mask")
    has_mask = query_mask is not None or key_mask is not None

    if compatibility_mode or has_mask or q.device.type != "cuda":
        x = _masked_sdpa_attention(q, k, v, num_heads, query_mask, key_mask)
    elif _use_cuda_fa4() and torch.cuda.get_device_capability(q.device)[0] == 10:
        from flash_attn.cute import interface as fa4_interface
        q4 = q.unflatten(-1, (num_heads, -1))
        k4 = k.unflatten(-1, (num_heads, -1))
        v4 = v.unflatten(-1, (num_heads, -1))
        out4, _ = fa4_interface.flash_attn_func(q4, k4, v4, causal=False)
        x = out4.flatten(2)
    elif FLASH_ATTN_3_AVAILABLE:
        q3 = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k3 = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v3 = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q3, k3, v3)
        if isinstance(x, tuple):
            x = x[0]
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        x = _flash_attention_2_varlen(q, k, v, num_heads)
    else:
        x = _masked_sdpa_attention(q, k, v, num_heads, None, None)
    return x if x.dtype == output_dtype else x.to(output_dtype)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, group_split=None):
    if isinstance(group_split, tuple):
        return multi_group_modulate(x, shift, scale, group_split)
    if group_split is not None:
        return two_group_modulate(x, shift, scale, group_split)
    return x * (1 + scale) + shift


def _same_dtype_device(tensor: torch.Tensor, dtype: torch.dtype, device: torch.device) -> bool:
    return tensor.dtype == dtype and tensor.device == device


def _to_dtype_device_if_needed(tensor: Optional[torch.Tensor], dtype: torch.dtype, device: torch.device):
    if tensor is None or _same_dtype_device(tensor, dtype, device):
        return tensor
    return tensor.to(dtype=dtype, device=device)


def _require_dtype_device(tensor: torch.Tensor, dtype: torch.dtype, device: torch.device, name: str):
    if not _same_dtype_device(tensor, dtype, device):
        raise RuntimeError(
            f"{name} must be on dtype={dtype} device={device}, got dtype={tensor.dtype} device={tensor.device}."
        )
    return tensor


def _require_same_dtype_device(tensor: torch.Tensor, reference: torch.Tensor, name: str, reference_name: str):
    return _require_dtype_device(tensor, reference.dtype, reference.device, f"{name} vs {reference_name}")


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    compute_dtype = torch.float32
    inv_freq = torch.pow(
        torch.tensor(10000.0, dtype=compute_dtype, device=position.device),
        -torch.arange(dim // 2, dtype=compute_dtype, device=position.device).div(dim // 2),
    )
    sinusoid = torch.outer(position.to(dtype=compute_dtype), inv_freq)
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0) -> torch.Tensor:
    compute_dtype = torch.float32
    freqs = torch.pow(
        torch.tensor(theta, dtype=compute_dtype),
        -torch.arange(0, dim, 2, dtype=compute_dtype)[: (dim // 2)].div(dim),
    )
    freqs = torch.outer(torch.arange(end, device=freqs.device, dtype=compute_dtype), freqs)
    return torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def _musa_rope_apply_eager(x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
    x_float = x.to(torch.float32)
    x_pairs = x_float.reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2)
    x_a, x_b = x_pairs[..., 0], x_pairs[..., 1]
    out_a = x_a * freqs_cos - x_b * freqs_sin
    out_b = x_a * freqs_sin + x_b * freqs_cos
    return torch.stack([out_a, out_b], dim=-1).flatten(2).to(x.dtype)


def rope_apply(x: torch.Tensor, freqs: torch.Tensor, num_heads: int) -> torch.Tensor:
    if (
        x.device.type == "cuda"
        and x.dtype == torch.bfloat16
        and os.environ.get("PHYSTORY_CUDA_FUSED_ROPE", "0") == "1"
        and num_heads == 24
        and x.ndim == 3
        and x.shape[-1] == 3072
    ):
        from phystory.kernels.cuda.rope_norm_ops import rope_cuda

        return rope_cuda(x, freqs, num_heads)
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    if x.device.type in ("musa", "npu"):
        return _musa_rope_apply_eager(x, freqs.real, freqs.imag)
    x_out = torch.view_as_complex(x.to(torch.float32).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs.to(torch.complex64)).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.use_torch_norm = os.environ.get("PHYSTORY_USE_TORCH_RMS_NORM", "0").lower() in ("1", "true", "yes", "on")
        self.normalized_shape = (dim,)

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        if self.use_torch_norm:
            return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
        return self.norm(x.float()).to(dtype) * self.weight


class AttentionModule(nn.Module):
    def __init__(self, num_heads: int):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v, query_mask=None, key_mask=None):
        return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, query_mask=query_mask, key_mask=key_mask)


def memory_target_asymmetric_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    memory_token_count: int,
    token_valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Asymmetric attention: memory tokens never attend to noisy target tokens."""
    sequence_length = q.shape[1]
    if memory_token_count is None or memory_token_count <= 0 or memory_token_count >= sequence_length:
        raise ValueError(
            f"memory_token_count must split non-empty memory and target segments, "
            f"got memory_token_count={memory_token_count}, sequence_length={sequence_length}."
        )
    memory_mask = None
    target_mask = None
    if token_valid_mask is not None:
        token_valid_mask = _normalize_attention_mask(
            token_valid_mask, q.shape[0], sequence_length, q.device, "token_valid_mask"
        )
        memory_mask = token_valid_mask[:, :memory_token_count]
        target_mask = token_valid_mask[:, memory_token_count:]
    memory_output = flash_attention(
        q=q[:, :memory_token_count],
        k=k[:, :memory_token_count],
        v=v[:, :memory_token_count],
        num_heads=num_heads,
        query_mask=memory_mask,
        key_mask=memory_mask,
    )
    target_output = flash_attention(
        q=q[:, memory_token_count:],
        k=k,
        v=v,
        num_heads=num_heads,
        query_mask=target_mask,
        key_mask=token_valid_mask,
    )
    return torch.cat([memory_output, target_output], dim=1)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.mask_memory_to_target = _mask_memory_to_target()
        self.attn = AttentionModule(self.num_heads)

    def forward(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        token_valid_mask: Optional[torch.Tensor] = None,
        memory_token_count: Optional[int] = None,
        sparse_attention_provider: Optional[SparseAttentionProvider] = None,
        sparse_attention_runtime: Optional[SparseAttentionRuntime] = None,
        block_idx: Optional[torch.Tensor] = None,
        target_only: bool = False,
        memory_cache_entry=None,
    ) -> torch.Tensor:
        _require_same_dtype_device(x, self.q.weight, "self_attn.x", "self_attn.q.weight")
        if target_only and memory_token_count is None:
            raise ValueError("Target-only attention requires memory_token_count.")
        target_only_query = target_only and sparse_attention_provider is None
        query_input = x[:, memory_token_count:] if target_only_query else x
        q = self.norm_q(self.q(query_input))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        query_freqs = freqs
        if target_only_query:
            query_freqs = freqs[:, memory_token_count:] if freqs.ndim == 4 else freqs[memory_token_count:]
        q = rope_apply(q, query_freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)

        if memory_cache_entry is not None:
            memory_mask = None if token_valid_mask is None else token_valid_mask[:, :memory_token_count]
            memory_cache_entry.capture_kv(k[:, :memory_token_count], v[:, :memory_token_count], memory_mask)

        if target_only_query:
            query_mask = None if token_valid_mask is None else token_valid_mask[:, memory_token_count:]
            x = self.attn(q, k, v, query_mask=query_mask, key_mask=token_valid_mask)
        elif sparse_attention_provider is not None:
            memory_output, target_output = validate_sparse_attention_outputs(
                sparse_attention_provider.forward_logical_qkv(
                    block_idx=block_idx, query=q, key=k, value=v, runtime=sparse_attention_runtime
                ),
                memory_query=q[:, :memory_token_count],
                target_query=q[:, memory_token_count:],
            )
            x = target_output if target_only else torch.cat((memory_output, target_output), dim=1)
        elif self.mask_memory_to_target and memory_token_count is not None:
            x = memory_target_asymmetric_attention(
                q=q, k=k, v=v, num_heads=self.num_heads,
                memory_token_count=memory_token_count, token_valid_mask=token_valid_mask,
            )
        else:
            x = self.attn(q, k, v, query_mask=token_valid_mask, key_mask=token_valid_mask)

        x = self.o(x)
        if token_valid_mask is not None:
            output_mask = token_valid_mask[:, memory_token_count:] if target_only else token_valid_mask
            x = x.masked_fill(~output_mask.unsqueeze(-1), 0)
        return x


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor, query_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        _require_same_dtype_device(x, self.q.weight, "cross_attn.x", "cross_attn.q.weight")
        _require_same_dtype_device(y, self.k.weight, "cross_attn.y", "cross_attn.k.weight")
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(y))
        v = self.v(y)
        x = self.attn(q, k, v, query_mask=query_mask)
        return self.o(x)


class GateModule(nn.Module):
    def forward(self, x, gate, residual, group_split=None):
        if isinstance(group_split, tuple):
            return multi_group_gate(x, gate, residual, group_split)
        if group_split is not None:
            return two_group_gate(x, gate, residual, group_split)
        return x + gate * residual


class HandTokenFusion(nn.Module):
    """Per-block bimanual 21-joint hand skeleton residual injection."""

    def __init__(self, dim: int, hidden_dim: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(128, dim // 24)
        self.visual_norm = nn.LayerNorm(dim, eps=eps)
        self.keypoint_norm = nn.LayerNorm(dim, eps=eps)
        self.fc1 = nn.Linear(dim * 2, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.fusion_scale = nn.Parameter(torch.ones(1))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, visual_tokens: torch.Tensor, keypoint_tokens: torch.Tensor) -> torch.Tensor:
        _require_dtype_device(keypoint_tokens, visual_tokens.dtype, visual_tokens.device, "hand_fusion.keypoint_tokens")
        fused = torch.cat([self.visual_norm(visual_tokens), self.keypoint_norm(keypoint_tokens)], dim=-1)
        delta = self.fc2(self.act(self.fc1(fused)))
        scale = _to_dtype_device_if_needed(self.fusion_scale, visual_tokens.dtype, visual_tokens.device)
        return visual_tokens + scale * delta


class WanFeedForward(nn.Sequential):
    def __init__(self, dim: int, ffn_dim: int):
        super().__init__(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )


class BlockProjector(nn.Linear):
    pass


class DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self._flowdelta_enabled = False
        self.cross_attn = CrossAttention(dim, num_heads, eps)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = WanFeedForward(dim, ffn_dim)
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()
        self._memory_forward_enabled = False
        self._hand_forward_enabled = False
        self._projector_forward_enabled = False

    def configure_memory_forward(self, enable_hand_tokens: bool = True, enable_projector: bool = True):
        self._memory_forward_enabled = True
        self._hand_forward_enabled = bool(enable_hand_tokens)
        self._projector_forward_enabled = bool(enable_projector)

    def _expand_camera_embedding(self, input_x, cam_emb, ctx_spatial=None, tgt_spatial=None):
        pose_dim = self.cam_encoder.in_features
        if isinstance(cam_emb, tuple):
            if ctx_spatial is None or tgt_spatial is None:
                raise ValueError("ctx_spatial and tgt_spatial are required when cam_emb is a tuple.")
            context_pose, target_pose = cam_emb
            _require_same_dtype_device(context_pose, self.cam_encoder.weight, "context_pose", "cam_encoder.weight")
            _require_same_dtype_device(target_pose, self.cam_encoder.weight, "target_pose", "cam_encoder.weight")
            ctx_cam = rearrange(self.cam_encoder(context_pose).unsqueeze(2).expand(-1, -1, ctx_spatial, -1), "b f s d -> b (f s) d")
            tgt_cam = rearrange(self.cam_encoder(target_pose).unsqueeze(2).expand(-1, -1, tgt_spatial, -1), "b f s d -> b (f s) d")
            cam_tokens = torch.cat([ctx_cam, tgt_cam], dim=1)
        else:
            _require_same_dtype_device(cam_emb, self.cam_encoder.weight, "cam_emb", "cam_encoder.weight")
            if cam_emb.shape[-1] != pose_dim:
                raise ValueError(f"cam_emb dim mismatch: got {cam_emb.shape[-1]}, expected {pose_dim}.")
            num_cam_frames = cam_emb.shape[1]
            spatial_size = input_x.shape[1] // num_cam_frames
            cam_tokens = rearrange(self.cam_encoder(cam_emb).unsqueeze(2).expand(-1, -1, spatial_size, -1), "b f s d -> b (f s) d")
        if cam_tokens.shape[1] != input_x.shape[1]:
            raise ValueError(f"Camera token length mismatch: {cam_tokens.shape[1]} vs {input_x.shape[1]}.")
        return _require_dtype_device(cam_tokens, input_x.dtype, input_x.device, "camera_tokens")

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        t_mod: torch.Tensor,
        freqs: torch.Tensor,
        cam_emb=None,
        ctx_spatial: Optional[int] = None,
        tgt_spatial: Optional[int] = None,
        hand_tokens: Optional[torch.Tensor] = None,
        token_valid_mask: Optional[torch.Tensor] = None,
        memory_token_count: Optional[int] = None,
        sparse_attention_provider: Optional[SparseAttentionProvider] = None,
        sparse_attention_runtime: Optional[SparseAttentionRuntime] = None,
        block_idx: Optional[torch.Tensor] = None,
        time_group_split=None,
        target_only: bool = False,
        memory_cache_entry=None,
        hybrid_metadata=None,
    ) -> torch.Tensor:
        _require_same_dtype_device(x, self.self_attn.q.weight, "block.x", "self_attn.q.weight")
        _require_same_dtype_device(context, self.cross_attn.k.weight, "block.context", "cross_attn.k.weight")
        _require_dtype_device(t_mod, x.dtype, x.device, "block.t_mod")
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        modulation = self.modulation + t_mod
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                v.squeeze(2) for v in (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
            )

        input_x = modulate(self.norm1(x), shift_msa, scale_msa, time_group_split)

        if self._memory_forward_enabled or hasattr(self, "cam_encoder"):
            if cam_emb is not None and hasattr(self, "cam_encoder"):
                input_x = input_x + self._expand_camera_embedding(input_x, cam_emb, ctx_spatial=ctx_spatial, tgt_spatial=tgt_spatial)
            if hand_tokens is not None and hasattr(self, "hand_fusion"):
                input_x = self.hand_fusion(input_x, hand_tokens)

        attn_kwargs = {}
        if memory_cache_entry is not None:
            attn_kwargs["memory_cache_entry"] = memory_cache_entry
        if getattr(self.self_attn, "requires_hybrid_metadata", False):
            attn_kwargs["metadata"] = hybrid_metadata

        attn_output = self.self_attn(
            input_x,
            freqs,
            token_valid_mask=token_valid_mask,
            memory_token_count=memory_token_count,
            sparse_attention_provider=sparse_attention_provider,
            sparse_attention_runtime=sparse_attention_runtime,
            block_idx=block_idx,
            target_only=target_only,
            **attn_kwargs,
        )

        if hasattr(self, "projector") and (self._projector_forward_enabled or not self._memory_forward_enabled):
            attn_output = self.projector(attn_output)

        if target_only and memory_token_count is not None:
            x = x[:, memory_token_count:]
            if token_valid_mask is not None:
                token_valid_mask = token_valid_mask[:, memory_token_count:]
            if isinstance(time_group_split, tuple):
                time_group_split = (time_group_split[0] - memory_token_count, time_group_split[1])
            elif time_group_split is not None:
                time_group_split -= memory_token_count
            elif has_seq and gate_msa.shape[1] != 1:
                gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                    v[:, memory_token_count:] for v in (gate_msa, shift_mlp, scale_mlp, gate_mlp)
                )

        if token_valid_mask is not None:
            attn_output = attn_output.masked_fill(~token_valid_mask.unsqueeze(-1), 0)
        x = self.gate(x, gate_msa, attn_output, time_group_split)
        x = x + self.cross_attn(self.norm3(x), context, query_mask=token_valid_mask)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp, time_group_split)
        x = self.gate(x, gate_mlp, self.ffn(input_x), time_group_split)
        return x


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x: torch.Tensor, t_mod: torch.Tensor, time_group_split=None) -> torch.Tensor:
        _require_dtype_device(t_mod, x.dtype, x.device, "head.t_mod")
        _require_dtype_device(self.modulation, x.dtype, x.device, "head.modulation")
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0) + t_mod.unsqueeze(2)).chunk(2, dim=2)
            return self.head(modulate(self.norm(x), shift.squeeze(2), scale.squeeze(2), time_group_split))
        shift, scale = (self.modulation + t_mod).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + scale) + shift)


class WanModel(torch.nn.Module):
    _repeated_blocks = ["DiTBlock"]

    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        seperated_timestep: bool = False,
        fuse_vae_embedding_in_latents: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([DiTBlock(dim, num_heads, ffn_dim, eps) for _ in range(num_layers)])
        self.head = Head(dim, out_dim, patch_size, eps)
        self.freqs = precompute_freqs_cis_3d(dim // num_heads)

    def set_sparse_attention_provider(self, provider: Optional[SparseAttentionProvider]):
        module_name = "_sparse_attention_provider"
        if provider is None:
            self._modules.pop(module_name, None)
            return self
        if not isinstance(provider, SparseAttentionProvider):
            raise TypeError(f"provider must be SparseAttentionProvider or None, got {type(provider).__name__}.")
        self.add_module(module_name, provider)
        return self

    def get_sparse_attention_provider(self) -> Optional[SparseAttentionProvider]:
        return self._modules.get("_sparse_attention_provider")

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        return self.patch_embedding(x)

    def unpatchify(self, x: torch.Tensor, grid_size: Tuple[int, int, int]) -> torch.Tensor:
        return rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0], h=grid_size[1], w=grid_size[2],
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2],
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor, **kwargs) -> torch.Tensor:
        x = _to_dtype_device_if_needed(x, self.patch_embedding.weight.dtype, self.patch_embedding.weight.device)
        timestep = timestep.to(dtype=torch.float32, device=self.time_embedding[0].weight.device)
        context = _to_dtype_device_if_needed(context, self.text_embedding[0].weight.dtype, self.text_embedding[0].weight.device)
        time_features = sinusoidal_embedding_1d(self.freq_dim, timestep).to(
            dtype=self.time_embedding[0].weight.dtype, device=self.time_embedding[0].weight.device
        )
        t = self.time_embedding(time_features)
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        x = self.patchify(x)
        f, h, w = x.shape[2:]
        freqs = torch.cat(
            [
                self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(f * h * w, 1, -1).to(x.device)
        if x.device.type in ("musa", "npu"):
            freqs = freqs.to(torch.complex64)

        for block in self.blocks:
            x = block(x, context, t_mod, freqs)

        x = self.head(x, t)
        return self.unpatchify(x, (f, h, w))
