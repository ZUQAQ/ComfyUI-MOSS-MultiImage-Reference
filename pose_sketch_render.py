"""pose_sketch_render.py

Parse a minimal OpenPose-like joint JSON and render a control-map style
pose sketch using Pillow. No ComfyUI imports are used.
"""

from __future__ import annotations

import json
import math
from typing import Dict, Tuple

from PIL import Image, ImageDraw

Point = Tuple[float, float]
Joints = Dict[str, Point]

# Standard OpenPose edge ordering and RGB colors.
EDGES = (
    ("neck", "rs", (255, 0, 0)),
    ("neck", "ls", (255, 85, 0)),
    ("rs", "re", (255, 170, 0)),
    ("re", "rw", (255, 255, 0)),
    ("ls", "le", (170, 255, 0)),
    ("le", "lw", (85, 255, 0)),
    ("neck", "rh", (0, 255, 0)),
    ("rh", "rk", (0, 255, 85)),
    ("rk", "ra", (0, 255, 170)),
    ("neck", "lh", (0, 255, 255)),
    ("lh", "lk", (0, 170, 255)),
    ("lk", "la", (0, 85, 255)),
    ("neck", "nose", (0, 0, 255)),
)

VALID_KEYS = frozenset(
    {
        "nose",
        "neck",
        "rs",
        "re",
        "rw",
        "ls",
        "le",
        "lw",
        "rh",
        "rk",
        "ra",
        "lh",
        "lk",
        "la",
    }
)

MAX_RAW_BYTES = 8 * 1024
MIN_JOINTS = 3
MIN_EDGES = 2


def _reject_bool(value: object, label: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{label}不能是布尔值")


def _parse_point(value: object, key: str) -> Point:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"关节点“{key}”的坐标必须是包含两个数字的数组")

    coords = []
    for index, component in enumerate(value):
        _reject_bool(component, f"关节点“{key}”第{index + 1}个坐标")
        if not isinstance(component, (int, float)):
            raise ValueError(f"关节点“{key}”的坐标必须是数字")
        number = float(component)
        if not math.isfinite(number):
            raise ValueError(f"关节点“{key}”的坐标必须是有限数值")
        if number < 0.0 or number > 1.0:
            raise ValueError(f"关节点“{key}”的坐标必须在0到1之间")
        coords.append(number)

    return coords[0], coords[1]


def parse_pose(raw: str) -> Joints:
    """Parse and validate normalized pose JSON.

    The input must be a UTF-8 JSON object with a top-level ``joints`` object.
    Only the standard defined joint keys are allowed. Coordinates must be
    finite normalized values in [0, 1]. At least three joints and at least two
    valid nonzero-length edges are required.
    """
    if not isinstance(raw, str):
        raise ValueError("姿态数据必须是字符串")

    encoded = raw.encode("utf-8", errors="strict")
    if len(encoded) > MAX_RAW_BYTES:
        raise ValueError("姿态数据超过8KiB大小限制")

    if not raw.strip():
        raise ValueError("姿态数据不能为空")

    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("姿态JSON格式无效") from exc

    if not isinstance(document, dict):
        raise ValueError("姿态JSON顶层必须是对象")

    extra_top = set(document) - {"joints"}
    if extra_top:
        raise ValueError("姿态JSON包含未定义的顶层字段")

    if "joints" not in document:
        raise ValueError("姿态JSON缺少joints字段")

    raw_joints = document["joints"]
    if not isinstance(raw_joints, dict):
        raise ValueError("joints字段必须是对象")

    unknown = [key for key in raw_joints if key not in VALID_KEYS]
    if unknown:
        raise ValueError("joints包含未定义的关节点名称")

    joints: Joints = {}
    for key, value in raw_joints.items():
        joints[key] = _parse_point(value, key)

    if len(joints) < MIN_JOINTS:
        raise ValueError(f"有效关节点数量不足，至少需要{MIN_JOINTS}个")

    valid_edges = 0
    for first, second, _color in EDGES:
        if first not in joints or second not in joints:
            continue
        x1, y1 = joints[first]
        x2, y2 = joints[second]
        if math.hypot(x2 - x1, y2 - y1) > 1e-9:
            valid_edges += 1

    if valid_edges < MIN_EDGES:
        raise ValueError(f"有效非零长度骨段数量不足，至少需要{MIN_EDGES}条")

    return joints


def _validate_dimensions(width: int, height: int) -> Tuple[int, int]:
    if isinstance(width, bool) or not isinstance(width, int):
        raise ValueError("图像宽度必须是整数")
    if isinstance(height, bool) or not isinstance(height, int):
        raise ValueError("图像高度必须是整数")
    if width < 64 or width > 2048:
        raise ValueError("图像宽度必须在64到2048之间")
    if height < 64 or height > 2048:
        raise ValueError("图像高度必须在64到2048之间")
    return width, height


def _draw_segment(
    image: Image.Image,
    start: Point,
    end: Point,
    color: Tuple[int, int, int],
    line_width: int,
    bulb_radius: int,
) -> None:
    draw = ImageDraw.Draw(image)
    x1, y1, x2, y2 = start[0], start[1], end[0], end[1]

    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 1e-9:
        return

    # Round endpoints keep short segments visible in the control map.
    draw.line(
        [(x1, y1), (x2, y2)],
        fill=color,
        width=max(1, int(line_width)),
    )

    if bulb_radius > 0:
        r = float(bulb_radius)
        for px, py in ((x1, y1), (x2, y2)):
            draw.ellipse(
                [px - r, py - r, px + r, py + r],
                fill=color,
            )


def draw_pose(joints: Joints, width: int, height: int) -> Image.Image:
    """Render normalized joints as an RGB black-background pose control map."""
    width, height = _validate_dimensions(width, height)

    if not isinstance(joints, dict):
        raise ValueError("关节点数据必须是字典")

    clean_joints: Joints = {}
    for key, value in joints.items():
        if key not in VALID_KEYS:
            raise ValueError("关节点数据包含未定义的关节点名称")
        clean_joints[key] = _parse_point(value, key)

    image = Image.new("RGB", (width, height), (0, 0, 0))

    # 6 px at a 512 px reference dimension, scaled by the smaller image side.
    scale = min(width, height) / 512.0
    line_width = max(2, int(round(6.0 * scale)))
    bulb_radius = max(1, int(round(3.0 * scale)))

    for first, second, color in EDGES:
        if first not in clean_joints or second not in clean_joints:
            continue

        first_point = clean_joints[first]
        second_point = clean_joints[second]

        # Coordinates are normalized in [0, 1]. Map to pixel centers across the
        # exact requested output dimensions.
        start = (
            first_point[0] * (width - 1),
            first_point[1] * (height - 1),
        )
        end = (
            second_point[0] * (width - 1),
            second_point[1] * (height - 1),
        )

        _draw_segment(
            image,
            start,
            end,
            color,
            line_width=line_width,
            bulb_radius=bulb_radius,
        )

    return image


__all__ = ["EDGES", "parse_pose", "draw_pose"]
