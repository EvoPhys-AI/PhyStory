"""Framewise Bidirectional FlowDelta (P4-D) linear attention for PhyStory (23 layers).

Implements exact inference semantics matching published PhyStory-Base-5B and
PhyStory-Streaming-5B checkpoints:
  - 19 parameter tensors per block (16 BF16 + 3 FP32: A_log, dt_bias, o_norm.weight)
  - 4-tap depthwise TemporalKeyConv on K
  - ReLU + per-head L2 Q/K normalization (eps=1e-6) + complex RoPE
  - Degree-4 Remez P4-D Euler-lift ODE matrix transform
  - Bidirectional framewise delta recurrence with FP32 master state
  - Step-0 terminal state caching for target-only denoising on Steps 1..N-1
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from phystory.config import DEFAULT_P4_COEFFICIENTS, FlowDeltaConfig
from .layout import HybridAttentionMetadata
from .short_conv import TemporalKeyConv


def _require_finite(name: str, tensor: torch.Tensor) -> None:
    if tensor.device.type == "meta":
        return
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{name} contains NaN or Inf.")


def complex_rope_tables(freqs: torch.Tensor, *, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert complex64 `[S, 1, D/2]` RoPE frequencies into real `(cos, sin)` `[S, D]` tables."""
    if freqs.ndim != 3 or freqs.shape[1] != 1:
        raise ValueError(f"Expected freqs shape (S, 1, D/2), got {tuple(freqs.shape)}.")
    if freqs.dtype is not torch.complex64:
        raise TypeError(f"RoPE frequencies must be complex64, got {freqs.dtype}.")
    if freqs.shape[-1] * 2 != head_dim:
        raise ValueError(f"RoPE frequency width {freqs.shape[-1]} does not match head_dim={head_dim}.")
    half = freqs[:, 0]
    cosine = half.real.float().repeat_interleave(2, dim=-1)
    sine_half = half.imag.float()
    sine = torch.stack((-sine_half, sine_half), dim=-1).reshape(freqs.shape[0], head_dim)
    return cosine.contiguous(), sine.contiguous()


def polynomial_transform(
    correction: torch.Tensor,
    additive: torch.Tensor,
    decay: torch.Tensor,
    degree: int = 12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """High-order Taylor reference for the continuous-time Euler-lift ODE operator."""
    dtype = torch.float64 if correction.dtype == torch.float64 else torch.float32
    c, a, g = correction.to(dtype), additive.to(dtype), decay.to(dtype)
    identity = torch.eye(c.shape[-1], device=c.device, dtype=dtype)
    n = c * g[..., None, :] + torch.diag_embed(g - 1.0)
    power = identity.expand_as(c)
    delta = torch.zeros_like(c)
    integral = torch.zeros_like(c)
    for order in range(degree + 1):
        if order > 0:
            delta = delta + power / math.factorial(order)
        if order < degree:
            integral = integral + power / math.factorial(order + 1)
            power = n if order == 0 else power @ n
    return delta, a + (integral - identity) @ a


def p4_transform(
    correction: torch.Tensor,
    additive: torch.Tensor,
    decay: torch.Tensor,
    coefficients: tuple[float, float, float, float] = DEFAULT_P4_COEFFICIENTS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validated degree-4 Remez P4-D polynomial approximation of the joint Euler-lift ODE."""
    dtype = torch.float64 if correction.dtype == torch.float64 else torch.float32
    c, a, g = correction.to(dtype), additive.to(dtype), decay.to(dtype)
    a1, a2, a3, a4 = coefficients
    n = c * g[..., None, :] + torch.diag_embed(g - 1.0)
    squared = n @ n
    right = a3 * n + a4 * squared
    delta_phi = a1 * n + a2 * squared + squared @ right
    return n + n @ delta_phi, a + delta_phi @ a


def prepare_flowdelta_qkv(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    frames: int,
    spatial: int,
    *,
    low_precision: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 ReLU(raw * w) -> per-head L2 norm (eps=1e-6) -> complex RoPE."""
    batch, tokens, _, heads, dim = qkv.shape

    def _norm_rotate(raw: torch.Tensor, weight: torch.Tensor, scale: float) -> torch.Tensor:
        x = F.relu(raw.float() * weight.float().reshape(heads, dim))
        x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6) * scale
        pair = x.reshape(batch, tokens, heads, dim // 2, 2).flip(-1).reshape_as(x)
        x = x * cos[None, :, None] + pair * sin[None, :, None]
        x = x.permute(0, 2, 1, 3).reshape(batch * heads, frames, spatial, dim).contiguous()
        return x.bfloat16() if low_precision else x

    q = _norm_rotate(qkv[:, :, 0], qw, dim ** -0.5)
    k = _norm_rotate(qkv[:, :, 1], kw, spatial ** -0.5)
    v = qkv[:, :, 2].permute(0, 2, 1, 3).reshape(batch * heads, frames, spatial, dim).contiguous()
    return q, k, (v.bfloat16() if low_precision else v.float())


def framewise_scan_reference(
    correction: torch.Tensor,
    additive: torch.Tensor,
    gates: torch.Tensor,
    initial: torch.Tensor,
    *,
    low_precision: bool,
    forward_only: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Framewise bidirectional delta recurrence with FP32 master state."""
    frames = int(correction.shape[1])
    state = initial.float()
    fwd_list = []

    for f in range(frames):
        decayed = state * gates[:, f, :, None]
        if low_precision:
            c_f = correction[:, f].to(torch.bfloat16)
            a_f = additive[:, f].float()
            delta = (c_f @ decayed.to(torch.bfloat16)).float()
            state = decayed + delta + a_f
            fwd_list.append(state.to(torch.bfloat16))
        else:
            c_f = correction[:, f].float()
            a_f = additive[:, f].float()
            state = decayed + (c_f @ decayed) + a_f
            fwd_list.append(state)

    final = state
    mf = torch.stack(fwd_list, dim=1)
    if forward_only:
        return mf, None, final

    rev_state = torch.zeros_like(initial, dtype=torch.float32)
    rev_list = [rev_state.to(torch.bfloat16) if low_precision else rev_state]
    for f in range(frames - 1, 0, -1):
        decayed = rev_state * gates[:, f, :, None]
        if low_precision:
            c_f = correction[:, f].to(torch.bfloat16)
            a_f = additive[:, f].float()
            delta = (c_f @ decayed.to(torch.bfloat16)).float()
            rev_state = decayed + delta + a_f
            rev_list.append(rev_state.to(torch.bfloat16))
        else:
            c_f = correction[:, f].float()
            a_f = additive[:, f].float()
            rev_state = decayed + (c_f @ decayed) + a_f
            rev_list.append(rev_state)

    mr = torch.stack(rev_list[::-1], dim=1)
    return mf, mr, final


def flowdelta_core_forward(
    qkv: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    frames: int,
    spatial: int,
    *,
    initial: Optional[torch.Tensor] = None,
    target: bool = False,
    state_only: bool = False,
    forward_only: bool = False,
    coefficients: tuple[float, float, float, float] = DEFAULT_P4_COEFFICIENTS,
):
    """Execute one FlowDelta segment with automatic CUDA / MUSA / PyTorch dispatch."""
    batch, tokens, _, heads, dim = qkv.shape
    low = not target

    # Dispatch to Moore Threads MUSA MP31 TileLang kernels when running on MTT S5000
    if (
        qkv.device.type == "musa"
        and dim == 128
        and os.environ.get("PHYSTORY_DISABLE_MUSA_KERNELS", "0") != "1"
    ):
        try:
            from phystory.kernels.musa.flowdelta_musa import flowdelta_core_musa

            return flowdelta_core_musa(
                qkv,
                beta,
                decay,
                qw,
                kw,
                cos,
                sin,
                frames,
                spatial,
                initial=initial,
                target=target,
                state_only=state_only,
                forward_only=forward_only,
                coefficients=coefficients,
            )
        except Exception:
            pass

    q, k, v = prepare_flowdelta_qkv(qkv, qw, kw, cos, sin, frames, spatial, low_precision=low)
    coeff = beta.reshape(batch * heads, frames, spatial, 1).to(k.dtype)
    correction = -(k.transpose(-1, -2) @ (coeff * k))
    additive = k.transpose(-1, -2) @ (coeff * v)

    gates = decay.reshape(batch * heads, frames, dim).float().contiguous()
    state = (
        torch.zeros(batch * heads, dim, dim, device=qkv.device, dtype=torch.float32)
        if initial is None
        else initial.transpose(-1, -2).reshape(batch * heads, dim, dim).float().contiguous()
    )

    # Dispatch to forward-only CUDA P4-D kernel on Hopper/Blackwell when available
    used_cuda_p4 = False
    if (
        qkv.device.type == "cuda"
        and correction.dtype == torch.bfloat16
        and dim == 128
        and os.environ.get("PHYSTORY_DISABLE_CUDA_KERNELS", "0") != "1"
    ):
        try:
            from phystory.kernels.cuda.flowdelta_ops import p4_transform_cuda

            c_eff, a_eff = p4_transform_cuda(correction, additive, gates)
            used_cuda_p4 = True
        except Exception:
            used_cuda_p4 = False

    if not used_cuda_p4:
        c_eff, a_eff = p4_transform(correction, additive, gates, coefficients=coefficients)

    correction = c_eff.to(correction.dtype)
    additive = a_eff.to(additive.dtype)
    unit_gates = torch.ones_like(gates)

    mf, mr, last = framewise_scan_reference(
        correction,
        additive,
        unit_gates,
        state,
        low_precision=low,
        forward_only=forward_only,
    )
    final = last.reshape(batch, heads, dim, dim).transpose(-1, -2).contiguous()
    if state_only:
        return None, final

    def _read(history: torch.Tensor) -> torch.Tensor:
        val = q @ history.to(q.dtype)
        return val.reshape(batch, heads, tokens, dim).permute(0, 2, 1, 3).contiguous()

    nf = _read(mf).to(torch.bfloat16)
    if forward_only:
        return nf.float(), final
    nr = _read(mr).to(torch.bfloat16)
    return nf.float() + nr.float(), final


class HeadRMSNormFP32(nn.Module):
    """Per-head FP32 RMSNorm (eps=1e-5) with shared `[128]` gamma across heads."""

    def __init__(self, head_dim: int = 128, device=None):
        super().__init__()
        self.head_dim = int(head_dim)
        self.weight = nn.Parameter(torch.ones(self.head_dim, device=device, dtype=torch.float32))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.dtype is not torch.float32 or value.shape[-1] != self.head_dim:
            raise TypeError(f"HeadRMSNormFP32 requires FP32 [..., {self.head_dim}] input.")
        if self.weight.dtype is not torch.float32:
            raise TypeError("HeadRMSNormFP32 gamma must remain FP32.")
        second_moment = value.square().mean(-1, keepdim=True)
        return value * torch.rsqrt(second_moment + 1e-5) * self.weight


class ProjectionGroup(nn.Module):
    """Preserves exact `base_attention.{q,k,v,o,norm_q,norm_k}` state_dict namespace."""

    def __init__(self, base_attention: nn.Module) -> None:
        super().__init__()
        self.dim = int(base_attention.dim)
        self.num_heads = int(base_attention.num_heads)
        self.head_dim = int(base_attention.head_dim)
        self.q = base_attention.q
        self.k = base_attention.k
        self.v = base_attention.v
        self.o = base_attention.o
        self.norm_q = base_attention.norm_q
        self.norm_k = base_attention.norm_k

    def project_qkv_raw(self, x: torch.Tensor):
        return self.q(x), self.k(x), self.v(x), self.norm_q.weight, self.norm_k.weight

    def project_output(self, x: torch.Tensor) -> torch.Tensor:
        return self.o(x)


class FlowDeltaAttention(nn.Module):
    """23-layer Framewise Bidirectional FlowDelta (P4-D) inference module."""

    requires_hybrid_metadata = True

    def __init__(self, base_attention: nn.Module, config: FlowDeltaConfig = FlowDeltaConfig()):
        super().__init__()
        if (base_attention.dim, base_attention.num_heads, base_attention.head_dim) != (
            config.dim,
            config.num_heads,
            config.head_dim,
        ):
            raise ValueError("Base attention dimensions must match FlowDeltaConfig.")
        self.config = config
        self.use_k_short_conv = bool(config.use_k_short_conv)
        self.dim = int(config.dim)
        self.num_heads = int(config.num_heads)
        self.head_dim = int(config.head_dim)
        self.base_attention = ProjectionGroup(base_attention)

        device = base_attention.q.weight.device
        dtype = base_attention.q.weight.dtype
        if self.use_k_short_conv:
            self.conv_k = TemporalKeyConv(self.dim, device=device, dtype=dtype)
        self.beta_proj = nn.Linear(self.dim, self.num_heads, bias=False, device=device, dtype=dtype)
        self.gate_proj = nn.Sequential(
            nn.Linear(self.dim, config.gate_rank, bias=False, device=device, dtype=dtype),
            nn.Linear(config.gate_rank, self.dim, bias=False, device=device, dtype=dtype),
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_heads, device=device, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.full((self.num_heads, self.head_dim), -5.0, device=device, dtype=torch.float32))
        self.output_gate = nn.Linear(self.dim, self.dim, bias=True, device=device, dtype=dtype)
        self.o_norm = HeadRMSNormFP32(self.head_dim, device=device)

    @property
    def q(self):
        return self.base_attention.q

    @property
    def k(self):
        return self.base_attention.k

    @property
    def v(self):
        return self.base_attention.v

    @property
    def o(self):
        return self.base_attention.o

    @property
    def norm_q(self):
        return self.base_attention.norm_q

    @property
    def norm_k(self):
        return self.base_attention.norm_k

    @staticmethod
    def _sample_frequencies(freqs: torch.Tensor, sample_index: int) -> torch.Tensor:
        if freqs.ndim == 3:
            return freqs
        if freqs.ndim == 4:
            return freqs[sample_index]
        raise ValueError(f"Unsupported RoPE frequency shape: {tuple(freqs.shape)}.")

    def _compute_gates(
        self,
        hidden: torch.Tensor,
        *,
        frames: int,
        spatial_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, tokens, channels = hidden.shape
        if tokens != frames * spatial_tokens or channels != self.dim:
            raise ValueError("FlowDelta gate input does not match frame grid.")
        beta = self.beta_proj(hidden).sigmoid()
        beta = beta.reshape(batch, frames, spatial_tokens, self.num_heads).permute(0, 3, 1, 2).contiguous()
        pooled = hidden.reshape(batch, frames, spatial_tokens, channels).mean(dim=2)
        projected = self.gate_proj(pooled).float().reshape(batch, frames, self.num_heads, self.head_dim)
        logits = projected + self.dt_bias.float().view(1, 1, self.num_heads, self.head_dim)
        decay = torch.exp(-self.A_log.float().exp().view(1, 1, self.num_heads, 1) * F.softplus(logits))
        decay = decay.permute(0, 2, 1, 3).contiguous()
        return beta, decay

    def _project_qkv(self, x: torch.Tensor):
        batch, seq_len, _ = x.shape
        q, k, v, qw, kw = self.base_attention.project_qkv_raw(x)
        qkv = torch.stack(
            [t.reshape(batch, seq_len, self.num_heads, self.head_dim) for t in (q, k, v)],
            dim=2,
        ).contiguous()
        return qkv, qw, kw

    def _readout(
        self,
        numerator: torch.Tensor,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        *,
        memory_token_count: int = 0,
        target_only: bool = False,
    ) -> torch.Tensor:
        if target_only and memory_token_count > 0:
            numerator = numerator[:, memory_token_count:].contiguous()
            x = x[:, memory_token_count:].contiguous()
            mask = None if mask is None else mask[:, memory_token_count:]
        normalized = self.o_norm(numerator)
        output_gate = self.output_gate(x)
        gated = normalized.reshape_as(x) * F.silu(output_gate.float())
        projected = self.base_attention.project_output(gated.to(x.dtype))
        if mask is not None:
            projected = projected.masked_fill(~mask.unsqueeze(-1), 0)
        return projected

    def _segment(
        self,
        qkv: torch.Tensor,
        beta: torch.Tensor,
        decay: torch.Tensor,
        qw: torch.Tensor,
        kw: torch.Tensor,
        freqs: torch.Tensor,
        frames: int,
        spatial: int,
        *,
        initial_kv: Optional[torch.Tensor],
        return_state: bool,
        target_segment: bool = False,
        state_only: bool = False,
        forward_only: bool = False,
    ):
        cos, sin = complex_rope_tables(freqs, head_dim=self.head_dim)
        output, final = flowdelta_core_forward(
            qkv,
            beta,
            decay,
            qw,
            kw,
            cos,
            sin,
            frames,
            spatial,
            initial=initial_kv,
            target=target_segment,
            state_only=state_only,
            forward_only=forward_only,
            coefficients=self.config.coefficients,
        )
        return output, (final if return_state or state_only else None)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        metadata: Optional[HybridAttentionMetadata] = None,
        *,
        token_valid_mask: Optional[torch.Tensor] = None,
        memory_token_count: Optional[int] = None,
        sparse_attention_provider=None,
        sparse_attention_runtime=None,
        block_idx=None,
        target_only: bool = False,
        memory_cache_entry=None,
    ) -> torch.Tensor:
        del sparse_attention_provider, sparse_attention_runtime, block_idx
        if metadata is None or memory_token_count != metadata.context_tokens:
            raise ValueError("FlowDeltaAttention requires explicit HybridAttentionMetadata and matching memory_token_count.")
        metadata.validate(x, freqs)

        batch, _, _ = x.shape
        cf, ch, cw = metadata.context_grid
        tf, th, tw = metadata.target_grid
        cs, ts = ch * cw, th * tw
        ct = cf * cs

        qkv, qw, kw = self._project_qkv(x)
        orders = []
        for sample in range(batch):
            order = torch.argsort(metadata.context_recurrence_frame_positions[sample])
            orders.append(order[metadata.context_valid_frame_mask[sample, order]])
        orders_tuple = tuple(orders)

        cb, cd = self._compute_gates(x[:, :ct], frames=cf, spatial_tokens=cs)
        tb, td = self._compute_gates(x[:, ct:], frames=tf, spatial_tokens=ts)

        if self.use_k_short_conv:
            memory_qkv, target_qkv = self.conv_k(
                qkv,
                cf,
                cs,
                causal=self.config.k_short_conv_memory_causal,
                target_frames=tf,
                target_spatial=ts,
                orders=orders_tuple,
                return_parts=True,
            )
        else:
            memory_qkv, target_qkv = qkv[:, :ct], qkv[:, ct:]

        outputs = []
        state_only = bool(target_only)
        for sample in range(batch):
            sf = self._sample_frequencies(freqs, sample)
            order = orders_tuple[sample]
            valid = int(order.numel())
            if valid < 1:
                raise ValueError("FlowDeltaAttention requires at least one valid context frame.")

            cq = memory_qkv[sample : sample + 1].reshape(1, cf, cs, 3, self.num_heads, self.head_dim)[:, order]
            cq = cq.reshape(1, valid * cs, 3, self.num_heads, self.head_dim).contiguous()
            cfre = sf[:ct].reshape(cf, cs, 1, self.head_dim // 2)[order].reshape(valid * cs, 1, self.head_dim // 2)
            beta_m = cb[sample : sample + 1, :, order]
            decay_m = cd[sample : sample + 1, :, order]

            co, kv = self._segment(
                cq,
                beta_m,
                decay_m,
                qw,
                kw,
                cfre,
                valid,
                cs,
                initial_kv=None,
                return_state=True,
                target_segment=False,
                state_only=state_only,
            )
            if memory_cache_entry is not None:
                memory_cache_entry.capture_state(kv)

            to, _ = self._segment(
                target_qkv[sample : sample + 1].contiguous(),
                tb[sample : sample + 1],
                td[sample : sample + 1],
                qw,
                kw,
                sf[ct:],
                tf,
                ts,
                initial_kv=kv,
                return_state=False,
                target_segment=True,
            )
            if state_only:
                outputs.append(to)
            else:
                indices = (order[:, None] * cs + torch.arange(cs, device=x.device)[None]).reshape(-1)
                physical = co.new_zeros(ct, self.num_heads, self.head_dim).index_copy(0, indices, co[0])
                outputs.append(torch.cat((physical, to[0]), dim=0).unsqueeze(0))

        numerator = torch.cat(outputs, dim=0)
        mask = token_valid_mask if token_valid_mask is not None else metadata.token_valid_mask
        if state_only:
            return self._readout(numerator, x[:, ct:].contiguous(), mask[:, ct:], memory_token_count=0, target_only=False)
        return self._readout(numerator, x, mask, memory_token_count=ct, target_only=target_only)

    @torch.no_grad()
    def forward_cached_target(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        mask: Optional[torch.Tensor],
        cached_state: torch.Tensor,
        target_grid: tuple[int, int, int],
    ) -> torch.Tensor:
        """Target-only cached forward pass (Steps 1..N-1) reusing Step-0 FP32 terminal memory state."""
        frames, height, width = target_grid
        spatial = height * width
        qkv, qw, kw = self._project_qkv(x)
        beta, decay = self._compute_gates(x, frames=frames, spatial_tokens=spatial)
        if self.use_k_short_conv:
            qkv = self.conv_k(
                qkv,
                0,
                spatial,
                causal=self.config.k_short_conv_memory_causal,
                target_frames=frames,
                target_spatial=spatial,
                return_parts=False,
            )
        sf = self._sample_frequencies(freqs, 0)
        numerator, _ = self._segment(
            qkv,
            beta,
            decay,
            qw,
            kw,
            sf,
            frames,
            spatial,
            initial_kv=cached_state,
            return_state=False,
            target_segment=True,
        )
        return self._readout(numerator, x, mask, memory_token_count=0, target_only=False)


def install_flowdelta_attention(dit: nn.Module, config: FlowDeltaConfig = FlowDeltaConfig()) -> list[int]:
    """Install FlowDeltaAttention on the 23 linear-attention layers, leaving sparse layers intact."""
    if len(dit.blocks) != config.num_layers:
        raise ValueError(f"Expected {config.num_layers} DiT blocks, got {len(dit.blocks)}.")
    selected = list(config.flowdelta_layers)
    for idx in selected:
        block = dit.blocks[idx]
        block.self_attn = FlowDeltaAttention(block.self_attn, config)
        block._flowdelta_enabled = True
    dit._flowdelta_config = config
    return selected


def audit_flowdelta_parameters(module: FlowDeltaAttention) -> dict[str, int]:
    """Verify exact 19-tensor mixed-precision parameter contract (16 BF16 + 3 FP32)."""
    params = dict(module.named_parameters())
    expected_count = 18 + int(module.config.use_k_short_conv)
    if len(params) != expected_count:
        raise ValueError(f"FlowDeltaAttention requires {expected_count} parameter tensors, found {len(params)}.")
    fp32_names = {"A_log", "dt_bias", "o_norm.weight"}
    for name, param in params.items():
        expected_dtype = torch.float32 if name in fp32_names else torch.bfloat16
        if param.dtype != expected_dtype:
            raise TypeError(f"FlowDelta parameter {name} must be {expected_dtype}, got {param.dtype}.")
    return {"fp32_tensors": 3, "bf16_tensors": expected_count - 3}
