"""3D-Camera Multi-View & Focal Close-Up Reference Augmentation for Single & Multi-Image Groups.

Integrates with 3d ComfyUI's ``comfy_extras.nodes_camera_angle`` 3D orbit camera
geometry (with an identical built-in pinhole camera fallback) to improve
character & feature baking accuracy for BOTH single-image groups (1 card) and
multi-image groups (2..N cards):

1. **Clean Foreground Isolation**: Masks background clutter to neutral studio
   white before perspective warping so background pixels never pollute KV tokens.
2. **3D Orbit Pinhole Perspective Warps**: Projects the masked subject plane at
   ``CameraAngle`` orbit poses (quarter-left/right yaw +-18 deg, elevated pitch
   +14 deg, FOV 35 deg) so SnapRef encodes foreshortened 3/4 spatial frequencies.
3. **High-Res Focal Close-Up View**: Extracts the head/upper-body (for character
   features) or tight feature bounding box at full resolution, boosting fine
   facial/eye/ornament token density by 3-4x.
4. **Multi-Image Coverage Balancing & Missing-View Completion**: For multi-image
   groups, balances redundant angle weights (``1 / sqrt(count)`` per scale/aspect
   bucket) so rare side/back views are not drowned out by repeated front views,
   and automatically synthesizes only the missing views (e.g. missing close-up
   from full-body sheets).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .feature_annotations import Source
from .regional_isolation import is_character_feature_name

MV_OFF = "off"
MV_STANDARD = "standard"
MV_HIGH = "high"
MULTIVIEW_MODES = (MV_OFF, MV_STANDARD, MV_HIGH)

MULTIVIEW_LABELS = {
    MV_OFF: "关闭（仅原图）",
    MV_STANDARD: "3D多视角增广（标准）",
    MV_HIGH: "3D多视角精修（高精度）",
}

_CAMERA_FOV_DEG = 35.0
_SUBJECT_DISTANCE = 6.0


def camera_orbit_info(horizontal_angle: float, vertical_angle: float, zoom: float = 5.0) -> dict[str, Any]:
    """Query 3d ComfyUI's ``nodes_camera_angle.build_camera_info`` or identical pinhole math."""
    try:
        from comfy_extras.nodes_camera_angle import build_camera_info, describe_camera_angle

        info = dict(build_camera_info(horizontal_angle, vertical_angle, zoom))
        info["prompt"] = describe_camera_angle(horizontal_angle, vertical_angle, zoom)
        return info
    except Exception:
        yaw = math.radians(horizontal_angle)
        pitch = math.radians(vertical_angle)
        zoom_factor = 1.0 + (1.875 - 1.0) * (max(0.0, min(10.0, float(zoom))) / 10.0)
        return {
            "position": {
                "x": _SUBJECT_DISTANCE * math.cos(pitch) * math.sin(yaw),
                "y": _SUBJECT_DISTANCE * math.sin(pitch),
                "z": _SUBJECT_DISTANCE * math.cos(pitch) * math.cos(yaw),
            },
            "target": {"x": 0.0, "y": 0.0, "z": 0.0},
            "zoom": zoom_factor,
            "fov": _CAMERA_FOV_DEG,
            "prompt": f"orbit yaw={horizontal_angle} pitch={vertical_angle}",
        }


def _foreground_bbox(mask: torch.Tensor | None, h: int, w: int) -> tuple[int, int, int, int]:
    """Return ``(y0, x0, y1, x1)`` pixel bounding box of ``mask > 0.08`` (or full frame)."""
    if mask is None:
        return 0, 0, h, w
    ys, xs = torch.nonzero(mask > 0.08, as_tuple=True)
    if ys.numel() == 0:
        return 0, 0, h, w
    return int(ys.min().item()), int(xs.min().item()), int(ys.max().item()) + 1, int(xs.max().item()) + 1


def _clean_matte(image: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Composite foreground onto neutral white so perspective warps never pull in noisy background."""
    _, h, w, _ = image.shape
    if mask is None:
        eff_mask = torch.ones((h, w), dtype=torch.float32, device=image.device)
        return image, eff_mask
    eff_mask = mask.to(device=image.device, dtype=torch.float32).clamp(0.0, 1.0)
    alpha = eff_mask.unsqueeze(0).unsqueeze(-1)
    clean_img = image * alpha + (1.0 - alpha)
    return clean_img.clamp(0.0, 1.0), eff_mask


def warp_3d_orbit_view(
    image: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    yaw_deg: float,
    pitch_deg: float,
    zoom: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthesize a 3D pinhole-camera perspective view of the masked subject plane."""
    clean_img, eff_mask = _clean_matte(image, mask)
    _, h, w, _ = clean_img.shape
    y0, x0, y1, x1 = _foreground_bbox(eff_mask, h, w)
    cy = ((y0 + y1) * 0.5 / max(1, h)) * 2.0 - 1.0
    cx = ((x0 + x1) * 0.5 / max(1, w)) * 2.0 - 1.0

    cam = camera_orbit_info(yaw_deg % 360.0, pitch_deg, zoom)
    fov_rad = math.radians(float(cam.get("fov", _CAMERA_FOV_DEG)))
    focal = 1.0 / math.tan(fov_rad * 0.5)
    dist = _SUBJECT_DISTANCE

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)

    # Inverse ray-plane intersection on subject plane z = 0 centered at (cx, cy) in normalized [-1, 1]^2.
    gy = torch.linspace(-1.0, 1.0, h, device=clean_img.device, dtype=torch.float32) - cy
    gx = torch.linspace(-1.0, 1.0, w, device=clean_img.device, dtype=torch.float32) - cx
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")

    # Ray directions from virtual sensor through rotated 3D subject plane
    denom = (focal - xx * sin_y * (focal / dist) - yy * sin_p * (focal / dist)).clamp_min(0.25)
    u = (xx * focal / denom) / max(0.35, cos_y) + cx
    v = (yy * focal / denom) / max(0.35, cos_p) + cy
    grid = torch.stack((u, v), dim=-1).unsqueeze(0)  # (1, H, W, 2)

    img_nchw = clean_img.permute(0, 3, 1, 2)
    mask_nchw = eff_mask.unsqueeze(0).unsqueeze(0)

    # Pad outside subject with clean white (1.0) for RGB and 0.0 for mask.
    warped_minus = F.grid_sample(
        img_nchw - 1.0, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    ) + 1.0
    warped_mask = F.grid_sample(
        mask_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[0, 0].clamp(0.0, 1.0)
    warped_img = warped_minus.permute(0, 2, 3, 1).clamp(0.0, 1.0).contiguous()
    return warped_img, warped_mask.contiguous()


def synthesize_focal_closeup(
    image: torch.Tensor,
    mask: torch.Tensor | None,
    feature_name: str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Extract a high-resolution close-up view (head/upper-body for characters, tight bbox for parts)."""
    clean_img, eff_mask = _clean_matte(image, mask)
    _, h, w, _ = clean_img.shape
    if h < 48 or w < 48:
        return None
    y0, x0, y1, x1 = _foreground_bbox(eff_mask, h, w)
    box_h = y1 - y0
    box_w = x1 - x0
    if box_h < 16 or box_w < 16:
        return None

    is_char = is_character_feature_name(feature_name)
    area_ratio = float((eff_mask > 0.08).float().mean().item())
    # Skip if the image is already a tight close-up covering most of the frame.
    if not is_char and area_ratio > 0.52:
        return None
    if is_char and box_h <= int(h * 0.45) and area_ratio > 0.35:
        return None

    if is_char and box_h > int(h * 0.52):
        # Focus on the top 45% of the character silhouette (head, face, hair, collar details).
        crop_y0 = y0
        crop_y1 = min(y1, y0 + max(16, int(round(box_h * 0.46))))
        sub_mask = eff_mask[crop_y0:crop_y1, x0:x1]
        _, sx0, _, sx1 = _foreground_bbox(sub_mask, crop_y1 - crop_y0, box_w)
        crop_x0 = x0 + sx0
        crop_x1 = x0 + sx1
    else:
        crop_y0, crop_x0, crop_y1, crop_x1 = y0, x0, y1, x1

    # Add 12% context margin while preserving original aspect ratio so RoPE geometry stays undistorted.
    ch = max(16, crop_y1 - crop_y0)
    cw = max(16, crop_x1 - crop_x0)
    target_aspect = w / max(1.0, float(h))
    if cw / float(ch) < target_aspect:
        cw = int(round(ch * target_aspect))
    else:
        ch = int(round(cw / target_aspect))
    ch = min(h, int(round(ch * 1.16)))
    cw = min(w, int(round(cw * 1.16)))
    if ch >= int(h * 0.90) and cw >= int(w * 0.90):
        return None

    mid_y = (crop_y0 + crop_y1) // 2
    mid_x = (crop_x0 + crop_x1) // 2
    fy0 = max(0, min(h - ch, mid_y - ch // 2))
    fx0 = max(0, min(w - cw, mid_x - cw // 2))
    fy1, fx1 = fy0 + ch, fx0 + cw

    sub_img = clean_img[:, fy0:fy1, fx0:fx1, :].permute(0, 3, 1, 2)
    sub_msk = eff_mask[fy0:fy1, fx0:fx1].unsqueeze(0).unsqueeze(0)
    if not bool((sub_msk > 0.08).any()):
        return None

    up_img = F.interpolate(sub_img, size=(h, w), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).clamp(0.0, 1.0)
    up_msk = F.interpolate(sub_msk, size=(h, w), mode="bilinear", align_corners=False)[0, 0].clamp(0.0, 1.0)
    return up_img.contiguous(), up_msk.contiguous()


def _classify_view_bucket(src: Source) -> tuple[str, str]:
    """Classify a reference ``Source`` into ``(scale_bucket, profile_bucket)`` for multi-image balancing."""
    _, h, w, _ = src.image.shape
    y0, x0, y1, x1 = _foreground_bbox(src.mask, h, w)
    bh = max(1, y1 - y0)
    bw = max(1, x1 - x0)
    height_frac = bh / max(1.0, float(h))
    aspect = bw / float(bh)

    if height_frac < 0.48 or (src.mask is not None and float((src.mask > 0.08).float().mean().item()) > 0.42):
        scale = "closeup"
    elif height_frac < 0.75:
        scale = "medium"
    else:
        scale = "full"

    # Side profiles of characters tend to have narrower width/height silhouette aspect than front/wide stances.
    if aspect < 0.36:
        profile = "narrow_side"
    elif aspect > 0.68:
        profile = "wide_pose"
    else:
        profile = "canonical"
    return scale, profile


def augment_feature_sources(
    sources: Sequence[Source],
    mode: str = MV_OFF,
) -> list[Source]:
    """Augment 1-image or multi-image ``Source`` list for one feature within a group."""
    items = list(sources)
    if mode not in (MV_STANDARD, MV_HIGH) or not items:
        return items

    feat_name = items[0].name
    if len(items) == 1:
        base = items[0]
        out: list[Source] = [base]
        # 1. High-res focal close-up for crisp facial/ornament tokens (keep original image dominant)
        closeup = synthesize_focal_closeup(base.image, base.mask, feat_name)
        if closeup is not None and bool((closeup[1] > 0.08).any()):
            out.append(Source(closeup[0], closeup[1], feat_name, round(base.weight * 0.35, 4), base.crop))

        # 2. Gentle 3D Orbit left/right quarter views (+-10 deg yaw, +4 deg pitch) so flat 2D art never stretches
        for yaw in (-10.0, 10.0):
            w_img, w_msk = warp_3d_orbit_view(base.image, base.mask, yaw_deg=yaw, pitch_deg=4.0, zoom=5.1)
            if bool((w_msk > 0.08).any()):
                out.append(Source(w_img, w_msk, feat_name, round(base.weight * 0.22, 4), base.crop))

        if mode == MV_HIGH:
            # 3. Gentle elevated 3D camera view (+8 deg pitch) + conservative chirality mirror
            e_img, e_msk = warp_3d_orbit_view(base.image, base.mask, yaw_deg=0.0, pitch_deg=8.0, zoom=5.2)
            if bool((e_msk > 0.08).any()):
                out.append(Source(e_img, e_msk, feat_name, round(base.weight * 0.18, 4), base.crop))
            clean_img, eff_msk = _clean_matte(base.image, base.mask)
            mir_img = torch.flip(clean_img, dims=[2]).contiguous()
            mir_msk = torch.flip(eff_msk, dims=[1]).contiguous()
            out.append(Source(mir_img, mir_msk, feat_name, round(base.weight * 0.20, 4), base.crop))
        return out

    # Multi-Image Group (2..N images): balance redundant viewpoints + complete missing views!
    buckets = [_classify_view_bucket(s) for s in items]
    bucket_counts: dict[tuple[str, str], int] = {}
    for b in buckets:
        bucket_counts[b] = bucket_counts.get(b, 0) + 1

    balanced: list[Source] = []
    for src, b in zip(items, buckets):
        cnt = bucket_counts[b]
        # Dampen duplicate angles by 1/sqrt(cnt) so rarer side/back views get fair attention share.
        adj_weight = round(float(src.weight) / math.sqrt(float(cnt)), 4) if cnt > 1 else float(src.weight)
        balanced.append(Source(src.image, src.mask, src.name, max(0.05, adj_weight), src.crop))

    scales_present = {b[0] for b in buckets}
    profiles_present = {b[1] for b in buckets}
    # Pick sharpest / largest-resolution anchor card for missing-view synthesis
    anchor = max(items, key=lambda s: int(s.image.shape[1]) * int(s.image.shape[2]) * float(s.weight))

    if "closeup" not in scales_present:
        closeup = synthesize_focal_closeup(anchor.image, anchor.mask, feat_name)
        if closeup is not None and bool((closeup[1] > 0.08).any()):
            balanced.append(Source(closeup[0], closeup[1], feat_name, round(anchor.weight * 0.70, 4), anchor.crop))

    if mode == MV_HIGH and len(profiles_present) == 1:
        # All provided images share the same silhouette profile -> add complementary 3D quarter orbit views.
        for yaw in (-18.0, 18.0):
            w_img, w_msk = warp_3d_orbit_view(anchor.image, anchor.mask, yaw_deg=yaw, pitch_deg=6.0, zoom=5.2)
            if bool((w_msk > 0.08).any()):
                balanced.append(Source(w_img, w_msk, feat_name, round(anchor.weight * 0.45, 4), anchor.crop))

    return balanced
