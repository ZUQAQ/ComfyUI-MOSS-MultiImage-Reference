# scope_prompt_layers.py
"""Local ComfyUI route: generate per-feature prompt mask layers from a single input image."""

from __future__ import annotations

import base64
import io
import re
from typing import Any, Dict

import numpy as np
from PIL import Image

from . import auto_parts_model as parser
from .preprocess import _inference
from .scope_image_library import read_scope_image
from .scope_draft import (
    _LABELS,
    _hat_region,
    _match_feature,
    _resolve_feature,
)

MAX_PROMPT_LEN = 4000
WORK_MAX_SIDE = 1024
MIN_COVERAGE = 0.0015
MAX_COVERAGE = 0.80
ROLE_MAX_COVERAGE = 0.98

def _resize_work(im: Image.Image) -> Image.Image:
    w, h = im.size
    side = max(w, h)
    if side <= WORK_MAX_SIDE:
        return im
    scale = WORK_MAX_SIDE / float(side)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return im.resize((nw, nh), Image.BILINEAR)


def _parse_prompt(prompt: str) -> list[str]:
    if not prompt.strip() or len(prompt) > MAX_PROMPT_LEN:
        raise ValueError("请输入 1 到 4000 字的作用域提示词。")
    return [name for name in _LABELS if _match_feature(prompt, name)]


def _encode_layer(mask: np.ndarray) -> str:
    h, w = mask.shape
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = 255
    rgba[..., 2] = 255
    rgba[..., 3] = np.where(mask, 255, 0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _retry_hat(work, labels, directory, prompt):
    face = np.isin(labels, parser.FACE_LABELS)
    h, w = labels.shape
    away = re.search(r"桌上|桌面|桌子上|拿着|手持|holding|on the table", prompt, re.I)
    if away:
        ys = np.where(face)[0]
        top = int(np.median(ys)) if ys.size else h // 3
        box = (0, top, w, h)
    elif face.any():
        ys, xs = np.where(face)
        face_h = max(int(np.ptp(ys)), 16)
        face_w = max(int(np.ptp(xs)), 16)
        box = (max(0, xs.min() - face_w), max(0, ys.min() - face_h * 2),
               min(w, xs.max() + face_w), min(h, ys.max() + face_h // 3))
    else:
        raise ValueError("底图里没有可靠的帽子候选，请手绘。")
    x0, y0, x1, y1 = map(int, box)
    if x1 - x0 < 40 or y1 - y0 < 40:
        raise ValueError("帽子候选区域太小，请放大底图或手绘。")
    with _inference:
        crop_labels = parser.predict_labels(work.crop((x0,y0,x1,y1)), directory, "fine")
    stitched = np.zeros_like(labels, dtype=bool)
    stitched[y0:y1, x0:x1] = np.isin(crop_labels, _LABELS["帽子"])
    return _hat_region(stitched, labels, prompt)


def _coverage_ok(name: str, cov: float) -> bool:
    if cov < MIN_COVERAGE:
        return False
    limit = ROLE_MAX_COVERAGE if name == "角色" else MAX_COVERAGE
    return cov <= limit


def generate_prompt_layers(data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("参数格式错误：需要字典。")

    rel_file = data.get("file")
    if not isinstance(rel_file, str) or not rel_file.strip():
        raise ValueError("缺少输入图片路径 file。")
    prompt = data.get("prompt", "")
    if not isinstance(prompt, str):
        raise ValueError("prompt 必须为字符串。")

    allowed_raw = data.get("allowed")
    allowed = None
    if allowed_raw is not None:
        if not isinstance(allowed_raw, (list, tuple, set)):
            raise ValueError("allowed 必须为名称列表。")
        if len(allowed_raw) > 64 or any(not isinstance(name, str) for name in allowed_raw):
            raise ValueError("预设特征列表无效。")
        allowed = set(allowed_raw)

    matched = _parse_prompt(prompt)
    if not matched:
        raise ValueError(
            "提示词中未识别到受支持的特征，请使用以下名称之一："
            + "、".join(sorted(_LABELS.keys()))
        )

    targets: list[str] = []
    errors: Dict[str, str] = {}
    for name in matched:
        if allowed is not None and name not in allowed:
            errors[name] = f"“{name}”不在当前预设允许列表中，已跳过。"
            continue
        try:
            resolved = _resolve_feature(prompt, name)
        except ValueError as exc:
            errors[name] = f"“{name}”不可用：{exc}"
            continue
        if resolved not in targets:
            targets.append(resolved)

    if not targets:
        return {"layers": {}, "errors": errors, "targets": []}

    work = _resize_work(read_scope_image(rel_file))

    directory = parser.model_dir()
    if not directory:
        raise ValueError("自动绘制需要本地 SegFormer ATR 解析模型。")
    with _inference:
        labels = parser.predict_labels(work, directory, "fine")

    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 2:
        raise ValueError("分割结果维度异常。")
    total = float(labels_arr.size)

    layers: Dict[str, str] = {}
    for name in targets:
        try:
            label_id = _LABELS.get(name)
            if label_id is None:
                raise ValueError(f"未知特征标签：{name}")
            mask = np.isin(labels_arr, label_id)
            if name == "帽子":
                try:
                    mask = _hat_region(mask, labels_arr, prompt)
                except ValueError:
                    mask = _retry_hat(work, labels_arr, directory, prompt)
            if mask.shape != labels_arr.shape:
                raise ValueError("掩码尺寸与分割结果不一致。")
            cov = float(mask.sum()) / total
            if not _coverage_ok(name, cov):
                limit = ROLE_MAX_COVERAGE if name == "角色" else MAX_COVERAGE
                raise ValueError(
                    f"覆盖率 {cov * 100:.2f}% 超出允许范围 "
                    f"({MIN_COVERAGE * 100:.2f}%–{limit * 100:.0f}%)。"
                )
            layers[name] = _encode_layer(mask)
        except ValueError as exc:
            errors[name] = f"“{name}”生成失败：{exc}"

    return {"layers": layers, "errors": errors, "targets": targets}


