"""One optional input for unified feature weights/enables, target feature scopes, and hand-drawn pose."""
from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
import io as _io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from comfy_api.latest import io
from PIL import Image

from .feature_scope import ScopeSelection
from .model_bridge import file_revision
from .pose_sketch_render import draw_pose, parse_pose
from .preset_manager import MossPresetConfigType
from .regional_isolation import ISOLATION_AUTO, ISOLATION_MODES, partition_overlapping_character_masks
from .spatial_layout import DEFAULT_DEPTH, clamp_depth, render_depth_map

MossGenerationControlType = io.Custom("MOSS_GENERATION_CONTROL")
NO_POSE_LORA = "未选择"
DEFAULT_POSE_LORA = "moss_image_sft_pose_control_lora.safetensors"
SEMANTIC_MODES = ["手动", "MOSS 智能调权（实验）"]


_MAX_SCOPES_BYTES = 12 * 1024 * 1024
_MAX_MASK_BYTES = 3 * 1024 * 1024


def _parse_boxes(raw):
    try:
        rows = json.loads(raw) if len(raw) <= _MAX_SCOPES_BYTES else None
    except json.JSONDecodeError as exc:
        raise ValueError("作用域数据无效，请重新绘制并保存涂选。") from exc
    if not isinstance(rows, dict) or len(rows) > 8:
        raise ValueError("最多保存 8 个特征作用域。")
    for name, value in rows.items():
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40:
            raise ValueError("作用域名称无效。")
        if isinstance(value, str):
            if not value or len(value) > _MAX_MASK_BYTES:
                raise ValueError(f"「{name}」的作用域蒙版为空或过大，请重新涂抹并保存。")
            try:
                base64.b64decode(value, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"「{name}」的作用域蒙版数据损坏，请重新涂抹并保存。") from exc
            continue
        if not isinstance(value, list) or len(value) != 4:
            raise ValueError("作用域名称或涂抹蒙版无效。")
        rect = value
        if any(type(item) not in (int, float) or not 0 <= item <= 1 for item in rect):
            raise ValueError(f"「{name}」的作用域超出画布。")
        if rect[0] >= rect[2] or rect[1] >= rect[3]:
            raise ValueError(f"请重新绘制「{name}」的作用域。")
    return rows


def parse_feature_controls(raw: str | None) -> dict[str, dict[str, Any]]:
    """Parse unified per-feature enable + weight settings from Generation Control."""
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("特征启用与权重数据无效，请重新调整。") from exc
    if not isinstance(data, dict):
        raise ValueError("特征启用与权重数据必须是对象。")
    parsed: dict[str, dict[str, Any]] = {}
    for raw_name, entry in data.items():
        if not isinstance(raw_name, str) or not 1 <= len(raw_name.strip()) <= 40:
            raise ValueError("特征权重名称无效。")
        name = raw_name.strip()
        if isinstance(entry, (int, float)) and not isinstance(entry, bool):
            val = float(entry)
            if not math.isfinite(val) or not 0.0 <= val <= 2.0:
                raise ValueError(f"「{name}」的权重必须在 0–2 之间。")
            parsed[name] = {"enabled": val > 0.0, "strength": val}
        elif isinstance(entry, dict):
            enabled = entry.get("enabled", True)
            strength = entry.get("strength", 1.0)
            if not isinstance(enabled, bool):
                raise ValueError(f"「{name}」的启用状态无效。")
            if isinstance(strength, bool) or not isinstance(strength, (int, float)):
                raise ValueError(f"「{name}」的权重必须是数字。")
            val = float(strength)
            if not math.isfinite(val) or not 0.0 <= val <= 2.0:
                raise ValueError(f"「{name}」的权重必须在 0–2 之间。")
            parsed[name] = {"enabled": enabled, "strength": val}
        else:
            raise ValueError(f"「{name}」的控制格式无效。")
    return parsed


def _mask_from_png(encoded, name, width, height):
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(_io.BytesIO(raw)) as image:
            if image.format != "PNG":
                raise ValueError(f"「{name}」的作用域蒙版必须为 PNG 图片。")
            if image.width > 4096 or image.height > 4096:
                raise ValueError(f"「{name}」的作用域蒙版尺寸过大，请缩小涂抹画布。")
            if image.mode not in {"L", "RGBA"}:
                raise ValueError(f"「{name}」的作用域蒙版必须带透明通道或为灰度图。")
            alpha = image.getchannel("A") if image.mode == "RGBA" else image.copy()
            if not alpha.getbbox():
                raise ValueError(f"「{name}」的涂选为空，请清除该特征或重新涂抹。")
            if alpha.size != (width, height):
                alpha = alpha.resize((width, height), Image.Resampling.LANCZOS)
            return torch.from_numpy(np.array(alpha, dtype=np.float32) / 255.0)
    except ValueError:
        raise
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"「{name}」的作用域蒙版无法读取，请重新涂抹并保存。") from exc


def parse_layer_depths(raw: str | None) -> dict[str, float]:
    """Parse per-feature scope depth map (0.0 = far background .. 1.0 = near foreground)."""
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("作用域深度数据无效，请重新保存。") from exc
    if not isinstance(data, dict):
        raise ValueError("作用域深度数据必须是对象。")
    parsed: dict[str, float] = {}
    for raw_name, value in data.items():
        if not isinstance(raw_name, str) or not 1 <= len(raw_name.strip()) <= 40:
            raise ValueError("深度图层名称无效。")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"「{raw_name}」的深度值必须是 0–1 之间的数字。")
        v = float(value)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"「{raw_name}」的深度值必须在 0–1 之间（0=远景，1=近景）。")
        parsed[raw_name.strip()] = v
    return parsed


@dataclass(frozen=True)
class GenerationControl:
    boxes: dict
    joints: dict | None
    pose_lora: str
    pose_strength: float
    feature_controls: dict[str, dict[str, Any]] | None = None
    semantic_weight_mode: str | None = None
    layer_depths: dict[str, float] | None = None
    spatial_layout: bool = True
    regional_isolation: str = ISOLATION_AUTO

    def scope(self, width, height):
        if not self.boxes:
            return None
        divisor = math.gcd(width, height)
        reduced_w, reduced_h = width // divisor, height // divisor
        scale = min(divisor, max(1, 1024 // max(reduced_w, reduced_h)))
        w, h = reduced_w * scale, reduced_h * scale
        masks = {}
        depths = {}
        for name, value in self.boxes.items():
            # Respect explicit disable in unified feature controls when scope box exists.
            if self.feature_controls and name in self.feature_controls:
                cfg = self.feature_controls[name]
                if not cfg.get("enabled", True) or float(cfg.get("strength", 1.0)) <= 0.0:
                    continue
            if isinstance(value, str):
                masks[name] = _mask_from_png(value, name, w, h)
            else:
                left, top, right, bottom = value
                mask = torch.zeros((h, w), dtype=torch.float32)
                mask[int(top * h):math.ceil(bottom * h), int(left * w):math.ceil(right * w)] = 1
                masks[name] = mask
            depths[name] = clamp_depth((self.layer_depths or {}).get(name, DEFAULT_DEPTH))
        if not masks:
            return None
        if len(masks) >= 2:
            masks = partition_overlapping_character_masks(masks, depths)
        return ScopeSelection(masks, layer_depth=depths)

    def depth_map(self, width: int = 384, height: int = 576) -> torch.Tensor:
        scoped = self.scope(width, height)
        if not scoped:
            return torch.zeros((1, height, width, 3), dtype=torch.float32)
        return render_depth_map(scoped, scoped.layer_depth, width, height)

    def resolved_strengths(self, feature_names, defaults: dict[str, float] | None = None) -> dict[str, float] | None:
        """Return unified {feature_name: effective_strength} when feature_controls are configured."""
        if not self.feature_controls:
            return None
        base = defaults or {}
        out: dict[str, float] = {}
        for name in dict.fromkeys(feature_names):
            if name in self.feature_controls:
                entry = self.feature_controls[name]
                out[name] = float(entry["strength"]) if entry.get("enabled", True) else 0.0
            else:
                out[name] = float(base.get(name, 1.0))
        return out

    def pose_image(self, width, height):
        scale = min(1, 1024 / max(width, height))
        image = draw_pose(self.joints, max(64, round(width * scale)), max(64, round(height * scale)))
        return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)[None]


class MossGenerationControl(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        import folder_paths

        loras = folder_paths.get_filename_list("loras")
        default = next((name for name in loras if name.replace("\\", "/").split("/")[-1] == DEFAULT_POSE_LORA),
                       NO_POSE_LORA)
        return io.Schema(
            node_id="MossGenerationControl",
            display_name="生成控制",
            category="MOSS/核心",
            description="统一管理特征启用与权重、涂抹特征作用域与火柴人骨架。只在生图阶段使用。",
            inputs=[
                io.Combo.Input("pose_lora", [NO_POSE_LORA, *loras], default=default, display_name="MOSS 姿态 LoRA"),
                io.Float.Input("pose_strength", default=1.0, min=0.05, max=2.0, step=0.05, display_name="姿态 LoRA 强度"),
                io.String.Input("boxes_json", default="{}", advanced=True),
                io.String.Input("skeleton_json", default="", advanced=True),
                io.String.Input("feature_controls_json", default="{}", optional=True, advanced=True),
                io.Combo.Input("semantic_weight_mode", SEMANTIC_MODES, default=SEMANTIC_MODES[0],
                               optional=True, display_name="特征权重模式"),
                MossPresetConfigType.Input("preset_config", optional=True, display_name="预设配置"),
                io.String.Input("layer_depths_json", default="{}", optional=True, advanced=True),
                io.Boolean.Input("spatial_layout", default=True, optional=True, display_name="MOSS 空间布局引导"),
                io.Combo.Input("regional_isolation", ISOLATION_MODES, default=ISOLATION_AUTO, optional=True,
                               display_name="多角色自注意力防串色"),
            ],
            outputs=[
                MossGenerationControlType.Output(display_name="生成控制"),
                io.Image.Output(display_name="深度图"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, pose_lora=NO_POSE_LORA, skeleton_json="", feature_controls_json="{}",
                           semantic_weight_mode="手动", preset_config=None, layer_depths_json="{}",
                           spatial_layout=True, regional_isolation=ISOLATION_AUTO, **kwargs):
        lora_rev = None
        if skeleton_json and pose_lora != NO_POSE_LORA:
            import folder_paths

            path = folder_paths.get_full_path("loras", pose_lora)
            lora_rev = file_revision(Path(path)) if path else None
        preset_rev = getattr(preset_config, "revisions", None)
        return (
            lora_rev, feature_controls_json, semantic_weight_mode, preset_rev,
            layer_depths_json, spatial_layout, regional_isolation,
        )

    @classmethod
    def execute(cls, pose_lora, pose_strength, boxes_json, skeleton_json,
                feature_controls_json="{}", semantic_weight_mode="手动", preset_config=None,
                layer_depths_json="{}", spatial_layout=True, regional_isolation=ISOLATION_AUTO):
        boxes = _parse_boxes(boxes_json)
        joints = parse_pose(skeleton_json) if skeleton_json else None
        if joints:
            import folder_paths

            if pose_lora == NO_POSE_LORA or not folder_paths.get_full_path("loras", pose_lora):
                raise ValueError("已绘制骨架，请在「生成控制」中选择 MOSS 姿态 LoRA。")
        feature_controls = parse_feature_controls(feature_controls_json)
        layer_depths = parse_layer_depths(layer_depths_json)
        if preset_config is not None:
            # Fill defaults from preset_config for any feature not yet explicitly overridden.
            merged = dict(feature_controls)
            for item in preset_config.items:
                alias = str(item["alias"])
                if alias not in merged:
                    merged[alias] = {
                        "enabled": bool(item.get("enabled", True)),
                        "strength": float(item.get("weight", 1.0)),
                    }
            feature_controls = merged
        control = GenerationControl(
            boxes,
            joints,
            pose_lora,
            pose_strength,
            feature_controls=feature_controls or None,
            semantic_weight_mode=semantic_weight_mode,
            layer_depths=layer_depths or None,
            spatial_layout=bool(spatial_layout),
            regional_isolation=str(regional_isolation or ISOLATION_AUTO),
        )
        return io.NodeOutput(control, control.depth_map(384, 576))
