"""Attention feature blending for character presets.

Pure PyTorch implementation. No ComfyUI dependency.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


Group = tuple[torch.Tensor, torch.Tensor | None, float, torch.Tensor | None]


def prepare_groups(
    groups: Sequence[Group], hw: tuple[int, int], device: torch.device, dtype: torch.dtype
) -> tuple[Group, ...]:
    prepared = []
    for indices, bias, strength, mask in groups:
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("feature strength must be finite and non-negative")
        if strength == 0 or indices.numel() == 0:
            continue
        if mask is not None:
            mask = F.interpolate(mask[None, None], size=hw, mode="area")
            if not mask.any():
                continue
            mask = mask.to(device=device, dtype=torch.float32).view(1, 1, -1, 1)
        if bias is not None:
            bias = bias.to(device=device, dtype=dtype).view(1, 1, 1, -1)
        prepared.append((indices.to(device=device), bias, strength, mask))
    return tuple(prepared)


def blend_prepared(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lam: torch.Tensor, groups: Sequence[Group]
) -> torch.Tensor:
    """Read each feature's K/V independently. Only damp gain where features overlap."""
    if not groups:
        return torch.zeros_like(q)

    lam = lam.reshape(1, -1, 1, 1).to(q.dtype)
    result = None
    count = 0
    total = 0.0
    for indices, bias, strength, mask in groups:
        read = F.scaled_dot_product_attention(
            q, k.index_select(2, indices), v.index_select(2, indices), attn_mask=bias
        )
        if len(groups) == 1 and mask is None and strength == 1.0:
            return read * lam
        gain = strength if mask is None else strength * mask
        total = total + gain
        count = count + (1 if mask is None else (mask > 0).to(torch.int32))
        scaled = read.float() * gain
        result = scaled if result is None else result + scaled

    if isinstance(total, torch.Tensor):
        denom = torch.where(count > 1, total.clamp_min(1), 1.0)
    else:
        denom = max(1.0, total) if count > 1 else 1.0
    return ((result / denom) * lam.float()).to(q.dtype)


def blend_groups(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lam: torch.Tensor,
    groups: Sequence[Group], hw: tuple[int, int],
) -> torch.Tensor:
    if q.shape[2] != hw[0] * hw[1]:
        raise ValueError("query token count must match the target grid")
    return blend_prepared(q, k, v, lam, prepare_groups(groups, hw, q.device, q.dtype))
