# feature_scope.py
from __future__ import annotations

import base64
import binascii
import io as _io
import json
import math

import numpy as np
import torch
from PIL import Image, ImageFilter

from comfy_api.latest import io

from .feature_annotations import Control
from .scope_image_library import read_scope_image, resolve_scope_image
from .model_bridge import file_revision
from .pose_sketch_node import MossPoseSketchType
from .project_mode import SUBJECT
from .scope_policy import KEEP_UNPAINTED, LEGACY_MODE, LOCAL_MODE, ONLY_DRAWN, TEXT_MODE, match_scope_names, uses_layout
from .spatial_layout import DEFAULT_DEPTH, foreground_occlusion_mask

MossScope = io.Custom("MOSS_FEATURE_SCOPE")

_MAX_ENCODED_BYTES = 3 * 1024 * 1024
_ASPECT_TOLERANCE = 0.01


class ScopeSelection(dict):
    def __init__(self, masks, layout=None, denoise=0.55, layer_weights=None, claimed=(), only_drawn=False,
                 pose_protected=None, layer_noise=None, layer_depth=None):
        super().__init__(masks)
        self.layout = layout
        self.denoise = denoise
        self.layer_weights = layer_weights
        self.claimed = frozenset(claimed)
        self.only_drawn = only_drawn
        self.pose_protected = pose_protected
        self.layer_noise = dict(layer_noise) if layer_noise else None
        self.layer_depth = dict(layer_depth) if layer_depth else None
        self.subject = None


def select_subject_scope(scope, original):
    if scope is None:
        return None
    if getattr(scope, "subject", None) is not None:
        return scope.subject
    for name in dict.fromkeys((SUBJECT, original)):
        if name in scope:
            weights = scope.layer_weights or {}
            noises = getattr(scope, "layer_noise", None)
            if noises is not None:
                noises = {SUBJECT: float(noises.get(name, 0.0))}
            depths = getattr(scope, "layer_depth", None)
            if depths is not None:
                depths = {SUBJECT: float(depths.get(name, DEFAULT_DEPTH))}
            return ScopeSelection({SUBJECT: scope[name]}, scope.layout, scope.denoise,
                                  {SUBJECT: weights.get(name, 1.0)}, (SUBJECT,), True, scope.pose_protected,
                                  layer_noise=noises, layer_depth=depths)
    return None


def compatible_scope(scope, sources):
    if scope is None:
        return None, ()
    available = {source.name for source in sources}
    matched = match_scope_names(scope, available)
    skipped = tuple(name for name in scope if name not in matched)
    if not matched:
        return None, skipped
    claimed = match_scope_names(getattr(scope, "claimed", ()), available)
    weights = getattr(scope, "layer_weights", None)
    if weights is not None:
        weights = {name: weights[original] for original, name in matched.items() if original in weights}
    noises = getattr(scope, "layer_noise", None)
    if noises is not None:
        noises = {name: noises[original] for original, name in matched.items() if original in noises}
    depths = getattr(scope, "layer_depth", None)
    if depths is not None:
        depths = {name: depths[original] for original, name in matched.items() if original in depths}
    return ScopeSelection({name: scope[original] for original, name in matched.items()},
                          getattr(scope, "layout", None), getattr(scope, "denoise", 0.55), weights, claimed.values(),
                          getattr(scope, "only_drawn", False), getattr(scope, "pose_protected", None),
                          layer_noise=noises, layer_depth=depths), skipped


def _read_protection(guard, width, height):
    if guard is None:
        return None
    if not isinstance(guard, dict) or not isinstance(guard.get("enabled", True), bool):
        raise ValueError("动作保护层数据无效，请重新保存作用域。")
    png = guard.get("png", "")
    if not isinstance(png, str):
        raise ValueError("动作保护层蒙版无效。")
    return _decode_scope_png(png, width, height, 0) if png and guard.get("enabled", True) else None


def same_aspect(width, height, target_width, target_height):
    return abs(width * target_height / (height * target_width) - 1) < _ASPECT_TOLERANCE


def _decode_scope_png(encoded: str, width: int, height: int, feather: float) -> torch.Tensor:
    if not encoded:
        raise ValueError("请打开「绘制作用域」，绘制并保存蒙版。")
    if len(encoded) > _MAX_ENCODED_BYTES:
        raise ValueError("作用域 PNG 超过 3 MiB，请缩小画布后重新保存。")
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(_io.BytesIO(raw)) as image:
            if image.format != "PNG":
                raise ValueError("作用域数据必须为 PNG。")
            if image.size != (width, height):
                raise ValueError("画布尺寸已更改，请重新打开绘图窗口并保存蒙版。")
            if image.mode not in {"L", "RGBA"}:
                raise ValueError("作用域 PNG 必须带透明通道或为灰度图。")
            alpha = image.getchannel("A") if image.mode == "RGBA" else image.copy()
            if not alpha.getbbox():
                raise ValueError("作用域为空，请绘制并保存蒙版。")
            if feather:
                alpha = alpha.filter(ImageFilter.GaussianBlur(feather))
            if not alpha.getbbox():
                raise ValueError("羽化后作用域为空，请减少羽化或扩大绘制范围。")
            return torch.from_numpy(np.array(alpha, dtype=np.float32) / 255.0)
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取作用域蒙版，请重新绘制并保存。") from exc


def apply_scope(controls, sources, scope, width, height):
    if scope is None:
        return tuple(controls)
    names = {source.name for source in sources}
    result = {control.name: control for control in controls}
    for feature, mask in scope.items():
        if feature not in names:
            raise ValueError(f"预设中没有特征「{feature}」。可用特征：{'、'.join(sorted(names))}。")
        mask_height, mask_width = mask.shape
        if not same_aspect(mask_width, mask_height, width, height):
            raise ValueError("作用域画布和生图尺寸的宽高比不同，请调整画布尺寸并重新保存。")
        current = result.get(feature)
        result[feature] = Control(feature, current.strength if current is not None else 1.0, mask)
    return tuple(result.values())


class MossFeatureScope(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MossFeatureScope",
            display_name="MOSS 特征作用域",
            category="MOSS/高级与兼容",
            inputs=[
                io.String.Input("feature", default="帽子", display_name="特征名称"),
                io.Int.Input("canvas_width", default=384, min=64, max=1024, display_name="画布宽度"),
                io.Int.Input("canvas_height", default=512, min=64, max=1024),
                io.Float.Input("feather", default=0.0, min=0.0, max=32.0, step=1.0, display_name="羽化（像素）"),
                io.String.Input("scope_png", default="", advanced=True),
                io.String.Input("layout_file", default="", optional=True, advanced=True),
                io.Float.Input("layout_denoise", default=0.55, min=0.1, max=1.0, step=0.05,
                               optional=True, display_name="局部重绘强度"),
                io.String.Input("scope_layers", default="", optional=True, advanced=True),
                io.Combo.Input("layout_mode", [LEGACY_MODE, TEXT_MODE, LOCAL_MODE], default=LEGACY_MODE,
                               optional=True, display_name="底图用途"),
                io.Combo.Input("unpainted_mode", [LEGACY_MODE, ONLY_DRAWN, KEEP_UNPAINTED], default=LEGACY_MODE,
                               optional=True, display_name="未绘制特征"),
                io.String.Input("pose_protection", default="", optional=True, advanced=True),
                io.Image.Input("layout_image", optional=True, lazy=True, display_name="连线构图底图"),
                MossPoseSketchType.Input("pose_sketch", optional=True, lazy=True, display_name="骨架编辑数据"),
                io.String.Input("subject_scope", default="", optional=True, advanced=True),
            ],
            outputs=[
                MossScope.Output(display_name="特征作用域"),
            ],
        )

    @classmethod
    def check_lazy_status(cls, layout_mode=LEGACY_MODE, layout_image=..., scope_layers="", subject_scope="", **kwargs):
        if scope_layers == "[]" and not subject_scope:
            return []
        return ["layout_image"] if layout_mode != TEXT_MODE and layout_image is None else []

    @classmethod
    def fingerprint_inputs(cls, layout_file="", layout_mode=LEGACY_MODE, layout_image=...,
                           scope_layers="", subject_scope="", **kwargs):
        if scope_layers == "[]" and not subject_scope:
            return None
        if layout_image is not ... or not layout_file or not uses_layout(layout_mode, layout_file):
            return None
        return file_revision(resolve_scope_image(layout_file))

    @classmethod
    def execute(
        cls,
        feature: str,
        canvas_width: int,
        canvas_height: int,
        feather: float,
        scope_png: str,
        layout_file: str = "",
        layout_denoise: float = 0.55,
        scope_layers: str = "",
        layout_mode: str = LEGACY_MODE,
        unpainted_mode: str = LEGACY_MODE,
        pose_protection: str = "",
        layout_image=None,
        pose_sketch=None,
        subject_scope="",
    ) -> io.NodeOutput:
        if not (scope_layers or subject_scope) and not feature.strip():
            raise ValueError("请输入预设中的特征名称，例如「帽子」。")
        if not (64 <= canvas_width <= 1024 and 64 <= canvas_height <= 1024):
            raise ValueError("画布宽高需要在 64 到 1024 像素之间。")
        if not 0 <= feather <= 32:
            raise ValueError("羽化需要在 0 到 32 像素之间。")
        only_drawn = unpainted_mode == ONLY_DRAWN
        layer_weights = None
        layer_noise = None
        layer_depth = None
        inactive_masks = {}
        inactive_depths = {}
        claimed = set()
        if scope_layers:
            try:
                entries = json.loads(scope_layers)
            except json.JSONDecodeError as exc:
                raise ValueError("作用域图层数据无效，请重新保存。") from exc
            if not isinstance(entries, list) or len(entries) > 8:
                raise ValueError("最多保存 8 个作用域图层。")
            masks = {}
            layer_weights = {} if any(isinstance(row, dict) and ("strength" in row or "enabled" in row) for row in entries) else None
            layer_noise = {}
            layer_depth = {}
            seen = set()
            for row in entries:
                if not isinstance(row, dict):
                    raise ValueError("作用域图层格式无效。")
                name, png = row.get("name"), row.get("png")
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40 or not isinstance(png, str):
                    raise ValueError("作用域图层名称或蒙版无效。")
                name = name.strip()
                if name in seen:
                    raise ValueError(f"重复的作用域图层「{name}」。")
                seen.add(name)
                enabled = row.get("enabled", True)
                gain = row.get("strength", 1.0)
                noise = row.get("noise", 0.0)
                depth = row.get("depth", DEFAULT_DEPTH)
                if (not isinstance(enabled, bool) or not isinstance(gain, (int, float)) or isinstance(gain, bool)
                        or not math.isfinite(gain) or not 0 <= gain <= 2):
                    raise ValueError(f"「{name}」的参与状态或强度无效（允许 0–2）。")
                if (not isinstance(noise, (int, float)) or isinstance(noise, bool)
                        or not math.isfinite(noise) or not 0 <= noise <= 1):
                    raise ValueError(f"「{name}」的噪声无效（允许 0–1）。")
                if (not isinstance(depth, (int, float)) or isinstance(depth, bool)
                        or not math.isfinite(depth) or not 0 <= depth <= 1):
                    raise ValueError(f"「{name}」的深度无效（允许 0–1，0=远景，1=近景）。")
                if png or not enabled or gain == 0:
                    claimed.add(name)
                if png and enabled and gain > 0:
                    masks[name] = _decode_scope_png(png, canvas_width, canvas_height, feather)
                    if layer_weights is not None:
                        layer_weights[name] = float(gain)
                    if layer_noise is not None:
                        layer_noise[name] = float(noise)
                    if layer_depth is not None:
                        layer_depth[name] = float(depth)
                elif png and (not enabled or gain == 0):
                    # Keep unrepainted higher-depth layers so they can shield foreground pixels.
                    inactive_masks[name] = _decode_scope_png(png, canvas_width, canvas_height, 0)
                    inactive_depths[name] = float(depth)
        elif scope_png or not subject_scope:
            masks = {feature.strip(): _decode_scope_png(scope_png, canvas_width, canvas_height, feather)}
        else:
            masks = {}
        if not masks and not subject_scope:
            return io.NodeOutput(ScopeSelection({}))
        bind_draft = uses_layout(layout_mode, bool(layout_file) or layout_image is not None)
        layout = None
        protected = None
        if bind_draft:
            layout = layout_image
            if layout is None:
                image = read_scope_image(layout_file)
                layout = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0)[None]
            if (layout.ndim != 4 or layout.shape[0] != 1 or layout.shape[-1] < 3 or
                    (not subject_scope and not same_aspect(layout.shape[2], layout.shape[1], canvas_width, canvas_height))):
                raise ValueError("底图须为单帧 RGB 图片，且与作用域画布使用相同宽高比。")
            if pose_protection:
                try:
                    guard = json.loads(pose_protection)
                except json.JSONDecodeError as exc:
                    raise ValueError("动作保护层数据无效，请重新保存作用域。") from exc
                protected = _read_protection(guard, canvas_width, canvas_height)
            if inactive_masks and layer_depth:
                fg_guard = foreground_occlusion_mask(layer_depth, inactive_masks, inactive_depths)
                if fg_guard is not None:
                    protected = fg_guard if protected is None else torch.maximum(protected, fg_guard)
        if not 0.1 <= layout_denoise <= 1:
            raise ValueError("局部重绘强度需要在 0.1 到 1 之间。")
        if only_drawn and layer_weights is None:
            layer_weights = dict.fromkeys(masks, 1.0)
        result = ScopeSelection(masks, layout, layout_denoise, layer_weights, claimed, only_drawn, protected,
                                layer_noise=layer_noise, layer_depth=layer_depth)
        if subject_scope:
            try:
                row = json.loads(subject_scope)
                gain = row["strength"]
                if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not 0 < gain <= 2:
                    raise ValueError
                png = row["png"]
                sw, sh = row["width"], row["height"]
                if (not isinstance(png, str) or type(sw) is not int or type(sh) is not int
                        or not (64 <= sw <= 1024 and 64 <= sh <= 1024)):
                    raise ValueError
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError("主体权重数据无效，请重新绘制并保存。") from exc
            subject_mask = _decode_scope_png(png, sw, sh, feather)
            subject_guard = _read_protection(row.get("guard"), sw, sh) if bind_draft else None
            result.subject = ScopeSelection({SUBJECT: subject_mask}, layout, layout_denoise,
                                            {SUBJECT: gain}, (SUBJECT,), True, subject_guard)
        return io.NodeOutput(result)
