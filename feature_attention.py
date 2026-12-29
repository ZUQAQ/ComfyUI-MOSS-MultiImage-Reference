"""Attention feature blending for character presets.

Pure PyTorch implementation. No ComfyUI dependency.
"""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
import math
from typing import Any, Iterator, Sequence

import torch
import torch.nn.functional as F


Group = tuple[torch.Tensor, torch.Tensor | None, float, torch.Tensor | None]

_SAGE_ATTN_CTX: contextvars.ContextVar[tuple[Any, bool] | None] = contextvars.ContextVar(
    "moss_sage_attn", default=None
)


@contextmanager
def use_sage_attention(sageattn_fn: Any, *, supports_mask: bool = False) -> Iterator[None]:
    """Temporarily route compatible SDPA calls in ``blend_prepared`` through SageAttention 2."""
    token = _SAGE_ATTN_CTX.set((sageattn_fn, bool(supports_mask)))
    try:
        yield
    finally:
        _SAGE_ATTN_CTX.reset(token)


def _sdpa_read(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    sage_entry = _SAGE_ATTN_CTX.get()
    if (
        sage_entry is not None
        and q.device.type == "cuda"
        and q.dtype in (torch.float16, torch.bfloat16)
    ):
        sage_fn, supports_mask = sage_entry
        if bias is None or supports_mask:
            try:
                kwargs: dict[str, Any] = {"is_causal": False, "tensor_layout": "HND"}
                if bias is not None:
                    kwargs["attn_mask"] = bias
                return sage_fn(q, k, v, **kwargs)
            except Exception:
                pass
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)


def prepare_groups(
    groups: Sequence[Group],
    hw: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
    *,
    names: Sequence[str] | None = None,
) -> tuple[Group, ...]:
    from .regional_isolation import sharpen_token_character_masks

    staged = []
    staged_names: list[str] = []
    for idx, (indices, bias, strength, mask) in enumerate(groups):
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
        staged.append([indices.to(device=device), bias, strength, mask])
        staged_names.append(names[idx] if names is not None and idx < len(names) else "")

    if names is not None and len(staged) >= 2:
        sharpened = sharpen_token_character_masks(
            [(staged_names[i], staged[i][3]) for i in range(len(staged))]
        )
        prepared = []
        for i, item in enumerate(staged):
            m = sharpened[i]
            if item[3] is not None and (m is None or not bool((m > 0).any())):
                continue
            prepared.append((item[0], item[1], item[2], m))
        return tuple(prepared)

    return tuple((item[0], item[1], item[2], item[3]) for item in staged)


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
        read = _sdpa_read(
            q, k.index_select(2, indices), v.index_select(2, indices), bias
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
