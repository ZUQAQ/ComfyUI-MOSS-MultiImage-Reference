"""Spatial layout JSON, depth-map synthesis, and depth-driven occlusion for MOSS.

Bridges painted scope masks + per-layer depth (0.0 = far background .. 1.0 = near foreground)
to:
1. MOSS-Image's native centered-coordinate Layout JSON protocol (``abs_centralized``, ``yxyx``)
   so the Qwen3.5 text encoder & DiT directly understand 2D placement and front/back depth.
2. Grayscale RGB ``depth_map`` tensors (near=white, far=black) compatible with ComfyUI's
   native ``MOSSImageControl`` node.
3. Foreground occlusion masks so repainting a lower-depth background behind an unrepainted
   higher-depth foreground layer (e.g. a character) hard-locks foreground pixels.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F

DEFAULT_DEPTH = 0.5
_CHARACTER_HINTS = frozenset({"角色", "主体", "人物", "脸", "面部", "character", "person", "subject", "face"})


def clamp_depth(value: Any, default: float = DEFAULT_DEPTH) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    v = float(value)
    if not math.isfinite(v):
        return default
    return max(0.0, min(1.0, v))


def depth_plane_label(depth: float) -> str:
    d = clamp_depth(depth)
    if d >= 0.68:
        return "foreground"
    if d <= 0.32:
        return "background"
    return "midground"


def is_character_feature(name: str) -> bool:
    clean = str(name or "").strip().casefold()
    tail = clean.split("·")[-1].strip() if "·" in clean else clean
    return clean in _CHARACTER_HINTS or tail in _CHARACTER_HINTS


def _position_hint(cx: float, cy: float) -> str:
    horiz = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
    vert = "top" if cy < 0.34 else ("bottom" if cy > 0.66 else "middle")
    if horiz == "center" and vert == "middle":
        return "center"
    if vert == "middle":
        return horiz
    if horiz == "center":
        return vert
    return f"{vert}-{horiz}"


def mask_bbox_info(mask: torch.Tensor, width: int, height: int, threshold: float = 0.05) -> dict[str, Any] | None:
    """Compute tight pixel bbox and MOSS abs_centralized yxyx coordinates for a 2D mask."""
    if mask is None or mask.ndim != 2:
        return None
    mh, mw = int(mask.shape[0]), int(mask.shape[1])
    if mh <= 0 or mw <= 0:
        return None
    active = mask.detach().cpu().float() > threshold
    ys, xs = torch.where(active)
    if ys.numel() == 0:
        return None
    ny0 = float(ys.min().item()) / mh
    ny1 = float(ys.max().item() + 1) / mh
    nx0 = float(xs.min().item()) / mw
    nx1 = float(xs.max().item() + 1) / mw

    y0 = max(0, min(height - 1, math.floor(ny0 * height)))
    y1 = max(y0 + 1, min(height, math.ceil(ny1 * height)))
    x0 = max(0, min(width - 1, math.floor(nx0 * width)))
    x1 = max(x0 + 1, min(width, math.ceil(nx1 * width)))

    half_h = height // 2
    half_w = width // 2
    bbox_yxyx = [y0 - half_h, x0 - half_w, y1 - half_h, x1 - half_w]
    cx = (nx0 + nx1) * 0.5
    cy = (ny0 + ny1) * 0.5
    return {
        "bbox": bbox_yxyx,
        "norm_box": (ny0, nx0, ny1, nx1),
        "position": _position_hint(cx, cy),
        "area_ratio": float(active.float().mean().item()),
    }


def _boxes_interact(a: tuple[float, float, float, float], b: tuple[float, float, float, float], margin: float = 0.08) -> bool:
    ay0, ax0, ay1, ax1 = a
    by0, bx0, by1, bx1 = b
    return not (ax1 + margin < bx0 or bx1 + margin < ax0 or ay1 + margin < by0 or by1 + margin < ay0)


def detect_depth_relations(
    bboxes: Mapping[str, dict[str, Any]],
    depths: Mapping[str, float],
    min_gap: float = 0.08,
) -> list[tuple[str, str]]:
    """Return (foreground_name, background_name) pairs where layers have clear depth separation."""
    names = list(bboxes.keys())
    relations: list[tuple[str, str]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            da = clamp_depth(depths.get(a, DEFAULT_DEPTH))
            db = clamp_depth(depths.get(b, DEFAULT_DEPTH))
            if abs(da - db) < min_gap:
                continue
            if not _boxes_interact(bboxes[a]["norm_box"], bboxes[b]["norm_box"]):
                continue
            fg, bg = (a, b) if da > db else (b, a)
            relations.append((fg, bg))
    return relations


def build_moss_layout_prompt(
    base_prompt: str,
    masks: Mapping[str, torch.Tensor],
    depths: Mapping[str, float] | None,
    width: int,
    height: int,
    *,
    feature_prompts: Mapping[str, str] | None = None,
    suppressed: set[str] | frozenset[str] | None = None,
    extra_captions: Mapping[str, str] | None = None,
) -> str:
    """Build MOSS-Image's native Layout JSON prompt from painted scopes and layer depths.

    Falls back to ``base_prompt`` unchanged when no valid mask bounding boxes exist.
    """
    if not masks:
        return base_prompt

    depth_map = depths or {}
    f_prompts = feature_prompts or {}
    extra = extra_captions or {}
    suppressed_set = set(suppressed or ())

    entries: list[tuple[float, str, dict[str, Any]]] = []
    bboxes: dict[str, dict[str, Any]] = {}
    for name, mask in masks.items():
        info = mask_bbox_info(mask, width, height)
        if info is None:
            continue
        d = clamp_depth(depth_map.get(name, DEFAULT_DEPTH))
        entries.append((d, name, info))
        bboxes[name] = info

    if not entries:
        return base_prompt

    # Sort back-to-front (background first, foreground last).
    entries.sort(key=lambda row: (row[0], -row[2]["area_ratio"], row[1]))
    relations = detect_depth_relations(bboxes, depth_map)

    summary_parts = [base_prompt.strip()] if base_prompt and base_prompt.strip() else []
    if relations:
        rel_text = "; ".join(f"{fg} in front of {bg}" for fg, bg in relations[:6])
        summary_parts.append(f"Spatial depth order: {rel_text}")
    summary_caption = ". ".join(p.rstrip(".。") for p in summary_parts if p)

    items: list[dict[str, Any]] = []
    for depth_val, name, info in entries:
        plane = depth_plane_label(depth_val)
        parts = [f"{plane} ({info['position']})"]
        if name in extra and extra[name].strip():
            parts.append(extra[name].strip())
        elif name not in suppressed_set and f_prompts.get(name, "").strip():
            parts.append(f"{name}: {f_prompts[name].strip()}")
        else:
            parts.append(name)
        items.append({
            "label": "character" if is_character_feature(name) else "object",
            "caption": ", ".join(parts),
            "bbox": info["bbox"],
        })

    layout = {
        "summary": {"caption": summary_caption},
        "items": items,
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


def render_depth_map(
    masks: Mapping[str, torch.Tensor],
    depths: Mapping[str, float] | None,
    width: int,
    height: int,
    *,
    background_depth: float = 0.0,
) -> torch.Tensor:
    """Synthesize a [1, H, W, 3] grayscale depth map (near=1.0 white, far=0.0 black)."""
    depth_map = depths or {}
    canvas = torch.full((height, width), clamp_depth(background_depth, 0.0), dtype=torch.float32)
    ordered = sorted(
        masks.items(),
        key=lambda item: (clamp_depth(depth_map.get(item[0], DEFAULT_DEPTH)), item[0]),
    )
    for name, mask in ordered:
        if mask is None or mask.ndim != 2:
            continue
        m = mask.detach().cpu().float().clamp(0.0, 1.0)
        if tuple(m.shape) != (height, width):
            m = F.interpolate(m[None, None], size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        d = clamp_depth(depth_map.get(name, DEFAULT_DEPTH))
        canvas = canvas * (1.0 - m) + d * m
    return canvas.clamp(0.0, 1.0)[None, ..., None].repeat(1, 1, 1, 3).contiguous()


def foreground_occlusion_mask(
    active_depths: Mapping[str, float],
    inactive_masks: Mapping[str, torch.Tensor],
    inactive_depths: Mapping[str, float],
    *,
    min_gap: float = 0.01,
) -> torch.Tensor | None:
    """Build a foreground protection mask from inactive painted layers closer than active layers.

    For example, if ``角色`` (depth=0.9) is painted and unchecked for repaint while
    ``背景`` (depth=0.15) is active for repaint, ``角色`` automatically shields its
    pixels from being overwritten by the background repaint.
    """
    if not active_depths or not inactive_masks:
        return None
    min_active = min(clamp_depth(v) for v in active_depths.values())
    guard: torch.Tensor | None = None
    for name, mask in inactive_masks.items():
        if mask is None or mask.ndim != 2 or not bool((mask > 0).any()):
            continue
        d = clamp_depth(inactive_depths.get(name, DEFAULT_DEPTH))
        if d <= min_active + min_gap:
            continue
        binary = (mask.detach().cpu().float() > 0.05).float()
        if guard is None:
            guard = binary
        else:
            if tuple(binary.shape) != tuple(guard.shape):
                binary = (
                    F.interpolate(binary[None, None], size=tuple(guard.shape), mode="nearest-exact")[0, 0] > 0.5
                ).float()
            guard = torch.maximum(guard, binary)
    return guard
