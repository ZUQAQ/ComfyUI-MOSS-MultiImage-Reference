# reference_layers.py
"""Independent helpers for reference layer masks (base64 PNG grayscale)."""

from __future__ import annotations

import base64
import binascii
import io
from typing import Tuple

import numpy as np
from PIL import Image

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MAX_DIM = 8192
_MAX_PIXELS = 32_000_000


def parse_layer_fields(raw_card, features, max_chars):
    layers = raw_card.get("layers")
    raw_features = raw_card.get("features", ())
    names = {feature["name"] for feature in features}
    subtract_requested = any(feature.get("subtract") for feature in raw_features)
    if (layers is not None or subtract_requested) and len(names) != len(features):
        raise ValueError("独立图层的特征名称必须唯一。")
    if layers is not None:
        if not isinstance(layers, dict) or layers.keys() - names:
            raise ValueError("独立蒙版必须对应参考图中的特征名称。")
        if any(not isinstance(value, str) or len(value) > max_chars for value in layers.values()):
            raise ValueError("图层蒙版格式无效或超过大小上限。")
        layers = {name: value for name, value in layers.items() if value}

    if raw_features:
        for raw, feature in zip(raw_features, features, strict=True):
            if "subtract" not in raw:
                continue
            value = raw["subtract"]
            if (not isinstance(value, list) or any(not isinstance(name, str) for name in value)
                    or len(set(value)) != len(value) or set(value) - (names - {feature["name"]})):
                raise ValueError(f"「{feature['name']}」的扣除设置包含重复、自身或不存在的图层。")
            if value:
                feature["subtract"] = list(value)
    return layers, features


def _png_dimensions(raw: bytes, name: str) -> Tuple[int, int]:
    if len(raw) < 24 or raw[:8] != _PNG_SIGNATURE:
        raise ValueError(f"layer {name!r}: decoded data is not a PNG")
    if raw[12:16] != b"IHDR":
        raise ValueError(f"layer {name!r}: PNG missing IHDR chunk")
    width = int.from_bytes(raw[16:20], "big")
    height = int.from_bytes(raw[20:24], "big")
    if width <= 0 or height <= 0:
        raise ValueError(f"layer {name!r}: invalid PNG dimensions {width}x{height}")
    if width > _MAX_DIM or height > _MAX_DIM:
        raise ValueError(f"layer {name!r}: PNG dimensions {width}x{height} exceed max {_MAX_DIM}")
    if width * height > _MAX_PIXELS:
        raise ValueError(f"layer {name!r}: PNG pixel count {width * height} exceeds max {_MAX_PIXELS}")
    return width, height


def decode_layer(
    raw: str,
    height: int,
    width: int,
    max_chars: int,
    resize: bool = True,
) -> np.ndarray:
    """Decode a base64 PNG mask into a binary uint8 array of shape (height, width)."""
    if not isinstance(height, int) or isinstance(height, bool) or height <= 0:
        raise ValueError(f"height must be a positive int, got {height!r}")
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError(f"width must be a positive int, got {width!r}")
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
        raise ValueError(f"max_chars must be a positive int, got {max_chars!r}")
    if not isinstance(raw, str):
        raise ValueError(f"encoded mask must be a base64 string, got {type(raw).__name__}")
    if len(raw) > max_chars:
        raise ValueError(f"encoded mask length {len(raw)} exceeds max_chars {max_chars}")

    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("图层不是有效的 Base64 PNG。") from exc
    _png_dimensions(data, "<layer>")

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            if img.format != "PNG":
                raise ValueError(f"decoded image format is {img.format!r}, expected PNG")
            arr = np.asarray(img.convert("L"), dtype=np.uint8)
    except ValueError:
        raise
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"failed to decode PNG mask: {exc}") from exc

    if arr.ndim != 2:
        raise ValueError(f"decoded mask must be 2D grayscale, got shape {arr.shape}")

    binary = (arr >= 128).astype(np.uint8)
    if binary.shape != (height, width):
        if not resize:
            raise ValueError(
                f"decoded mask shape {binary.shape} does not match expected {(height, width)}"
            )
        pil_bin = Image.fromarray(binary * 255, mode="L")
        pil_bin = pil_bin.resize((width, height), resample=Image.NEAREST)
        binary = (np.asarray(pil_bin, dtype=np.uint8) >= 128).astype(np.uint8)
    return binary


def encode_layer(mask: np.ndarray) -> str:
    """Encode a binary mask as a bare base64 PNG string."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("mask must not be empty")
    binary = (arr != 0).astype(np.uint8) * 255
    img = Image.fromarray(binary, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def effective_mask(feature, raw_masks, height, width):
    """Subtract the raw operand masks without changing any saved layer."""
    name = feature["name"]
    operands = feature.get("subtract", ())
    if feature["mode"] == "whole":
        if not operands:
            return None
        base = np.ones((height, width), dtype=bool)
    else:
        original = raw_masks.get(name)
        base = (np.zeros((height, width), dtype=bool) if original is None else original.astype(bool))
    for operand in operands:
        raw = raw_masks.get(operand)
        if raw is None or not raw.any():
            raise ValueError(f"「{name}」要扣除的「{operand}」没有有效的原始蒙版。")
        base &= ~raw.astype(bool)
    return base

