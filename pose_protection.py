# pose_protection.py
from __future__ import annotations

import torch
import torch.nn.functional as F

from .feature_annotations import Control


def protect_controls(controls, protected):
    """Remove protected pixels from the spatial reference controls."""
    if protected is None:
        return tuple(controls)
    locked = protected > 0
    result = []
    for control in controls:
        mask = control.mask
        if mask is None or control.strength <= 0:
            result.append(control)
            continue
        if mask.shape != locked.shape:
            raise ValueError("动作保护层与特征蒙版尺寸不同，请重新保存作用域。")
        effective = mask.masked_fill(locked.to(device=mask.device), 0)
        if effective.any():
            result.append(Control(control.name, control.strength, effective))
        else:
            result.append(Control(control.name, 0.0, None))
    return tuple(result)


def align_protection(protected, width, height):
    source = (protected > 0).float().cpu()[None, None]
    return (F.interpolate(source, size=(height, width), mode="nearest-exact") > 0.5).movedim(1, -1)


def retain_protected_pixels(draft, result, blend, locked=None):
    draft = draft.to(result)
    weight = blend.to(result)
    mixed = torch.lerp(draft, result, weight)
    preserve = weight == 0
    if locked is not None:
        preserve = preserve | locked.to(device=result.device)
    return torch.where(preserve, draft, mixed)

