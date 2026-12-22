"""Compact tokenwise conditioning for inference without altering Wan parameter layouts."""
import os

import torch


_CUDA_CONDITIONING_ENABLED = False


def enable_cuda_conditioning():
    """Enable the forward-only BF16 CUDA two-group conditioning kernel."""
    global _CUDA_CONDITIONING_ENABLED
    _CUDA_CONDITIONING_ENABLED = True


def memory_optimization_enabled(name):
    return os.environ.get(name, "1").lower() in ("1", "true", "yes", "on")


def two_group_modulate(x, shift, scale, split):
    if _CUDA_CONDITIONING_ENABLED and x.device.type == "cuda":
        from .wan_conditioning_cuda import cuda_two_group_modulate
        return cuda_two_group_modulate(x, shift, scale, split)
    first = torch.arange(x.shape[1], device=x.device)[None, :, None] < split
    selected_scale = torch.where(first, scale[:, :1], scale[:, 1:2])
    selected_shift = torch.where(first, shift[:, :1], shift[:, 1:2])
    return x * (1 + selected_scale) + selected_shift


def two_group_gate(x, gate, residual, split):
    if _CUDA_CONDITIONING_ENABLED and x.device.type == "cuda":
        from .wan_conditioning_cuda import cuda_two_group_gate
        return cuda_two_group_gate(x, gate, residual, split)
    first = torch.arange(x.shape[1], device=x.device)[None, :, None] < split
    selected_gate = torch.where(first, gate[:, :1], gate[:, 1:2])
    return x + selected_gate * residual


def multi_group_modulate(x, shift, scale, group_spec):
    """Compact (1 + W)-row tokenwise modulation without expanding to full sequence length."""
    prefix_tokens, tgt_spatial = int(group_spec[0]), int(group_spec[1])
    head_len = prefix_tokens + tgt_spatial
    n_rows = shift.shape[1]
    w_slots = n_rows - 1
    expected_tail = w_slots * tgt_spatial
    if head_len < 0 or x.shape[1] != head_len + expected_tail:
        raise ValueError(
            f"multi_group_modulate length mismatch: x={x.shape[1]} vs head={head_len} + {w_slots}*{tgt_spatial}"
        )
    out_head = x[:, :head_len] * (1 + scale[:, :1]) + shift[:, :1]
    if w_slots == 0:
        return out_head
    bsz, _, dim = x.shape
    x_tail = x[:, head_len:].view(bsz, w_slots, tgt_spatial, dim)
    out_tail = x_tail * (1 + scale[:, 1:n_rows, None, :]) + shift[:, 1:n_rows, None, :]
    return torch.cat((out_head, out_tail.reshape(bsz, expected_tail, dim)), dim=1)


def multi_group_gate(x, gate, residual, group_spec):
    """Compact (1 + W)-row gated residual matching `multi_group_modulate` layout."""
    prefix_tokens, tgt_spatial = int(group_spec[0]), int(group_spec[1])
    head_len = prefix_tokens + tgt_spatial
    n_rows = gate.shape[1]
    w_slots = n_rows - 1
    expected_tail = w_slots * tgt_spatial
    if head_len < 0 or x.shape[1] != head_len + expected_tail:
        raise ValueError(
            f"multi_group_gate length mismatch: x={x.shape[1]} vs head={head_len} + {w_slots}*{tgt_spatial}"
        )
    out_head = x[:, :head_len] + gate[:, :1] * residual[:, :head_len]
    if w_slots == 0:
        return out_head
    bsz, _, dim = x.shape
    x_tail = x[:, head_len:].view(bsz, w_slots, tgt_spatial, dim)
    r_tail = residual[:, head_len:].view(bsz, w_slots, tgt_spatial, dim)
    out_tail = x_tail + gate[:, 1:n_rows, None, :] * r_tail
    return torch.cat((out_head, out_tail.reshape(bsz, expected_tail, dim)), dim=1)
