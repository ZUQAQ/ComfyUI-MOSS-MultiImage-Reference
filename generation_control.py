"""One optional input for target feature boxes and a hand-drawn pose."""
import base64
import binascii
from dataclasses import dataclass
import io as _io
import json
import math
from pathlib import Path

import numpy as np
import torch
from comfy_api.latest import io
from PIL import Image

from .feature_scope import ScopeSelection
from .model_bridge import file_revision
from .pose_sketch_render import draw_pose, parse_pose

MossGenerationControlType = io.Custom("MOSS_GENERATION_CONTROL")
NO_POSE_LORA = "未选择"
DEFAULT_POSE_LORA = "moss_image_sft_pose_control_lora.safetensors"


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
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in rect):
            raise ValueError(f"「{name}」的作用域超出画布。")
        if rect[0] >= rect[2] or rect[1] >= rect[3]:
            raise ValueError(f"请重新绘制「{name}」的作用域。")
    return rows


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


@dataclass(frozen=True)
class GenerationControl:
    boxes: dict
    joints: dict | None
    pose_lora: str
    pose_strength: float

    def scope(self, width, height):
        if not self.boxes:
            return None
        divisor = math.gcd(width, height)
        reduced_w, reduced_h = width // divisor, height // divisor
        scale = min(divisor, max(1, 1024 // max(reduced_w, reduced_h)))
        w, h = reduced_w * scale, reduced_h * scale
        masks = {}
        for name, value in self.boxes.items():
            if isinstance(value, str):
                masks[name] = _mask_from_png(value, name, w, h)
                continue
            left, top, right, bottom = value
            mask = torch.zeros((h, w), dtype=torch.float32)
            mask[int(top * h):math.ceil(bottom * h), int(left * w):math.ceil(right * w)] = 1
            masks[name] = mask
        return ScopeSelection(masks)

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
            category="MOSS Character",
            description="在同一画幅涂抹特征作用域和火柴人骨架。只在生图阶段使用。",
            inputs=[
                io.Combo.Input("pose_lora", [NO_POSE_LORA, *loras], default=default, display_name="MOSS 姿态 LoRA"),
                io.Float.Input("pose_strength", default=1.0, min=0.05, max=2.0, step=0.05, display_name="姿态 LoRA 强度"),
                io.String.Input("boxes_json", default="{}", advanced=True),
                io.String.Input("skeleton_json", default="", advanced=True),
            ],
            outputs=[MossGenerationControlType.Output(display_name="生成控制")],
        )

    @classmethod
    def fingerprint_inputs(cls, pose_lora=NO_POSE_LORA, skeleton_json="", **kwargs):
        if not skeleton_json or pose_lora == NO_POSE_LORA:
            return None
        import folder_paths

        path = folder_paths.get_full_path("loras", pose_lora)
        return file_revision(Path(path)) if path else None

    @classmethod
    def execute(cls, pose_lora, pose_strength, boxes_json, skeleton_json):
        boxes = _parse_boxes(boxes_json)
        joints = parse_pose(skeleton_json) if skeleton_json else None
        if joints:
            import folder_paths

            if pose_lora == NO_POSE_LORA or not folder_paths.get_full_path("loras", pose_lora):
                raise ValueError("已绘制骨架，请在「生成控制」中选择 MOSS 姿态 LoRA。")
        return io.NodeOutput(GenerationControl(boxes, joints, pose_lora, pose_strength))
