from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch


def _clean_name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("name must not be empty")
    return cleaned


def _check_finite_scalar(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _prepare_image(image: torch.Tensor) -> torch.Tensor:
    if not isinstance(image, torch.Tensor):
        raise TypeError("image must be a torch.Tensor")
    if image.dim() != 4:
        raise ValueError("image must be [1,H,W,C]")
    if image.shape[0] != 1:
        raise ValueError("image batch size must be 1")
    channels = image.shape[-1]
    if channels not in (3, 4):
        raise ValueError("image must have 3 (RGB) or 4 (RGBA) channels")

    img = image.detach().to("cpu", dtype=torch.float32).clone()
    if channels == 4:
        img = img[..., :3]
    if not torch.isfinite(img).all():
        raise ValueError("image contains non-finite values")
    if img.min() < 0.0 or img.max() > 1.0:
        raise ValueError("image values must be in [0,1]")
    return img.contiguous()


def _prepare_mask(mask: Optional[torch.Tensor], target_hw: Tuple[int, int], invert: bool) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor):
        raise TypeError("mask must be a torch.Tensor")
    if mask.dim() == 3:
        if mask.shape[0] != 1:
            raise ValueError("mask batch size must be 1")
        mask = mask[0]
    elif mask.dim() != 2:
        raise ValueError("mask must be [1,H,W] or [H,W]")

    m = mask.detach().to("cpu", dtype=torch.float32).clone()
    if not torch.isfinite(m).all():
        raise ValueError("mask contains non-finite values")
    if m.min() < 0.0 or m.max() > 1.0:
        raise ValueError("mask values must be in [0,1]")

    h, w = target_hw
    if m.shape != (h, w):
        m = torch.nn.functional.interpolate(
            m.unsqueeze(0).unsqueeze(0),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

    if invert:
        m = 1.0 - m
    return m.contiguous()


@dataclass(frozen=True)
class Source:
    image: torch.Tensor
    mask: Optional[torch.Tensor]
    name: str
    weight: float
    crop: bool


@dataclass(frozen=True)
class Control:
    name: str
    strength: float
    mask: Optional[torch.Tensor]


class MossCharacterSource:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "name": ("STRING", {"default": "face"}),
                "weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "crop": ("BOOLEAN", {"default": False}),
                "invert_mask": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "mask": ("MASK",),
                "previous": ("MOSS_CHARACTER_SOURCES",),
            },
        }

    RETURN_TYPES = ("MOSS_CHARACTER_SOURCES",)
    FUNCTION = "add"
    CATEGORY = "MOSS Character"

    def add(self, image, name, weight, crop, invert_mask, mask=None, previous=None):
        cleaned = _clean_name(name)
        w = _check_finite_scalar(weight, "weight")
        if w < 0.0 or w > 2.0:
            raise ValueError("weight must be in [0,2]")

        img = _prepare_image(image)
        h, wd = img.shape[1], img.shape[2]
        m = _prepare_mask(mask, (h, wd), bool(invert_mask))

        source = Source(image=img, mask=m, name=cleaned, weight=w, crop=bool(crop))

        if previous is None:
            items = ()
        else:
            if not isinstance(previous, tuple):
                raise TypeError("previous must be a tuple of Source")
            for item in previous:
                if not isinstance(item, Source):
                    raise TypeError("previous must contain Source items")
            items = previous

        return (items + (source,),)


class MossCharacterControl:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "face"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
            },
            "optional": {
                "mask": ("MASK",),
                "previous": ("MOSS_CHARACTER_CONTROLS",),
            },
        }

    RETURN_TYPES = ("MOSS_CHARACTER_CONTROLS",)
    FUNCTION = "add"
    CATEGORY = "MOSS Character"

    def add(self, name, strength, mask=None, previous=None):
        cleaned = _clean_name(name)
        s = _check_finite_scalar(strength, "strength")
        if s < 0.0 or s > 2.0:
            raise ValueError("strength must be in [0,2]")

        if mask is None:
            m = None
        else:
            if not isinstance(mask, torch.Tensor):
                raise TypeError("mask must be a torch.Tensor")
            if mask.dim() == 3:
                if mask.shape[0] != 1:
                    raise ValueError("mask batch size must be 1")
                mask = mask[0]
            elif mask.dim() != 2:
                raise ValueError("mask must be [1,H,W] or [H,W]")
            m = mask.detach().to("cpu", dtype=torch.float32).clone()
            if not torch.isfinite(m).all():
                raise ValueError("mask contains non-finite values")
            if m.min() < 0.0 or m.max() > 1.0:
                raise ValueError("mask values must be in [0,1]")
            m = m.contiguous()

        control = Control(name=cleaned, strength=s, mask=m)

        if previous is None:
            items = ()
        else:
            if not isinstance(previous, tuple):
                raise TypeError("previous must be a tuple of Control")
            for item in previous:
                if not isinstance(item, Control):
                    raise TypeError("previous must contain Control items")
            items = previous

        result = []
        replaced = False
        for item in items:
            if item.name == cleaned:
                if not replaced:
                    result.append(control)
                    replaced = True
            else:
                result.append(item)
        if not replaced:
            result.append(control)

        return (tuple(result),)
