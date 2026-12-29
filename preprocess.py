"""One recognition pass. The client schedules at most one retry per failed name."""
import base64
import io
import os
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

from . import auto_parts_model as clothes, auto_parts_multi as multi
from .auto_parts import segment_parts
from .reference_cards import _input_path, MAX_PAINT_CHARS
from ._snapref.core import imaging as IM
from .reference_layers import decode_layer, encode_layer, parse_layer_fields

_inference = Lock()
FACE = {"眼睛": (4, 5), "嘴唇": (11, 12), "眉毛": (6, 7), "鼻子": (2,),
        "脸": (1, 2, 4, 5, 6, 7, 10, 11, 12), "头发": (13,)}
ALIASES = {"鞋子": "鞋", "面部": "脸", "发型": "头发", "衣服": "服装"}
FEATURE_CLASSES = ("角色", "脸", "头发", "服装", "帽子", "眼睛", "嘴唇", "眉毛", "鼻子", "配饰", "鞋")


def face_dir():
    root = multi._parts_root() / "face_parsing"
    if all((root / f).is_file() for f in ("config.json", "model.safetensors", "preprocessor_config.json")):
        return root


def choose(backend, names, retry, fallback):
    if backend in ("", "auto"):
        if multi.available("grounding_dino"):
            backend = "grounding_dino"
        elif multi.available("florence2"):
            backend = "florence2"
        elif clothes.available():
            backend = "clothes"
        else:
            backend = "rules"
    if retry and fallback:
        if backend != "florence2" and multi.available("florence2"):
            return "florence2"
        if backend != "grounding_dino" and multi.available("grounding_dino"):
            return "grounding_dino"
        name = names[0]
        if name in FACE and backend != "face" and (name not in ("脸", "头发") or backend == "clothes" or not clothes.available()) and face_dir():
            return "face"
        if clothes.available() and backend != "clothes" and name in ("脸", "头发", "服装", "角色", "配饰", "鞋", "帽子"):
            return "clothes"
        if name in ("脸", "头发", "服装", "角色") and backend != "rules":
            return "rules"
    return backend


def predict(image, names, backend, quality, descriptions=None):
    if backend == "rules":
        candidates = segment_parts(np.asarray(image), names, quality)
        # A full-frame foreground confuses the silhouette heuristic. Never let
        # a face rectangle over the lower torso lock out the second pass.
        for name, mask in list(candidates.items()):
            if name not in ("脸", "头发") or not mask.any():
                continue
            ys, xs = np.nonzero(mask)
            if name == "脸" and ys.mean() > mask.shape[0] * .62 and ys.max() >= mask.shape[0] * .98:
                del candidates[name]
            if name == "头发" and np.ptp(ys) > mask.shape[0] * .96 and np.ptp(xs) > mask.shape[1] * .96:
                del candidates[name]
        return candidates
    if backend == "face":
        path = face_dir()
        if not path:
            raise ValueError("未安装面部解析模型")
        labels = clothes.predict_labels(image, str(path), quality)
        return {n: np.isin(labels, FACE[n]) for n in names if n in FACE}
    if not multi.available(backend):
        raise ValueError(multi.unavailable_hint(backend))
    if backend == "clothes":
        return clothes.segment(image, names, quality=quality)
    if descriptions:
        return multi.segment_backend(np.asarray(image), names, backend, quality, fill=False, descriptions=descriptions)[0]
    return multi.segment_backend(np.asarray(image), names, backend, quality, fill=False)[0]


def decode(raw, size):
    if not raw:
        return np.zeros(size[::-1], dtype=np.uint8)
    if not isinstance(raw, str) or len(raw) > MAX_PAINT_CHARS:
        raise ValueError("遮罩数据异常或过大")
    data = base64.b64decode(raw.split(",")[-1], validate=True)
    with Image.open(io.BytesIO(data)) as mask:
        if mask.format != "PNG" or mask.size != size:
            raise ValueError("已有遮罩尺寸不匹配，请确认参考图")
        return np.array(mask.convert("L"), copy=True)


def merge(image, indices, order, requested, parts, classes=None):
    _, (w, h, *box) = IM.fit_ref(image)
    classes = classes or {}
    valid, errors = [], {}
    for name in requested:
        label = order.index(name) + 1
        old = indices == label
        mask = parts.get(name)
        reason = "未检测到该部位"
        added = np.zeros_like(old)
        if mask is not None and np.any(mask):
            mask = Image.fromarray(np.asarray(mask, dtype=np.uint8))
            mask = np.asarray(mask.resize(image.size, Image.Resampling.NEAREST)) > 0
            category = classes.get(name) or ALIASES.get(name, name)
            if mask.mean() > .98 and category not in ("角色", "场景", "画风"):
                reason = "选区几乎覆盖整图"
            else:
                added = mask & (indices == 0)
                reason = "与已有遮罩重叠"
        combined = old | added
        if not combined.any():
            errors[name] = reason
            continue
        coverage = IM.fit_mask(combined.astype(np.uint8) * 255, (w, h), tuple(box))
        if not IM.token_mask_from_pixels(coverage, thr=.5).any():
            errors[name] = "选区太小，请放大或手绘"
            continue
        indices[added] = label
        valid.append(name)
    return valid, errors


def _parse_classes(data, order):
    raw = data.get("classes")
    if raw is None:
        return {}
    if not isinstance(raw, dict) or any(not isinstance(name, str) or not name.strip() for name in raw):
        raise ValueError("特征类别映射格式不正确")
    if not set(raw) <= set(order):
        raise ValueError("特征类别映射包含未定义的特征")
    result = {}
    for name, value in raw.items():
        if not isinstance(value, str):
            raise ValueError(f"特征「{name}」的类别必须是文字")
        category = ALIASES.get(value.strip(), value.strip())
        if not category:
            continue
        if category not in FEATURE_CLASSES:
            raise ValueError(f"未知的特征类别：{value}")
        result[name] = category
    return result


def _parse_descriptions(data, order):
    raw = data.get("descriptions")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("特征描述映射格式不正确")
    result = {}
    allowed = set(order)
    for name, value in raw.items():
        if name not in allowed or not isinstance(value, str):
            continue
        cleaned = value.strip()[:160]
        if cleaned:
            result[name] = cleaned
    return result


def _recognize_discover_features(data):
    from .vlm_mask_painter import discover_group_features, discover_per_image_features

    raw_files = data.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("当前分组没有可分析的参考图片。")
    clean_files = [str(f).strip() for f in raw_files if str(f or "").strip()][:12]
    if not clean_files:
        raise ValueError("当前分组没有有效的参考图片路径。")
    max_features = max(1, min(8, int(data.get("max_features") or 8)))
    per_image_mode = bool(data.get("per_image"))
    paths = [(rel, _input_path(rel)) for rel in clean_files]
    with _inference:
        loaded = []
        for rel, p in paths:
            with Image.open(p) as src:
                loaded.append((rel, ImageOps.exif_transpose(src).convert("RGB").copy()))
        if per_image_mode:
            result = discover_per_image_features(loaded, max_features=max_features)
        else:
            result = discover_group_features([img for _, img in loaded], max_features=max_features)
    return {"ok": True, **result}


def _recognize_segment_points(data):
    relative = str(data.get("file") or "").strip()
    if not relative:
        raise ValueError("缺少参考图片路径。")
    raw_points = data.get("points")
    raw_labels = data.get("labels")
    if not isinstance(raw_points, list) or not isinstance(raw_labels, list) or not raw_points or len(raw_points) != len(raw_labels):
        raise ValueError("请提供有效的点选坐标与正负标签。")
    if len(raw_points) > 64:
        raise ValueError("单次点选提示不能超过 64 个点。")
    points = [(int(round(float(p[0]))), int(round(float(p[1])))) for p in raw_points]
    labels = [1 if int(lbl) > 0 else 0 for lbl in raw_labels]
    if not multi.available("sam2"):
        raise ValueError("未安装 SAM2.1 模型，请将 sam2.1_base_plus 或 sam2.1_tiny 放入 models/moss_parts/。")
    path = _input_path(relative)
    with _inference, Image.open(path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        mask = multi.sam2_points(arr, points, labels)
    buf = io.BytesIO()
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(buf, format="PNG")
    return {"ok": True, "size": [int(arr.shape[1]), int(arr.shape[0])], "mask": base64.b64encode(buf.getvalue()).decode("ascii")}


def recognize(data):
    if not isinstance(data, dict):
        raise ValueError("请求格式不正确")
    action = str(data.get("action") or "").strip()
    if action == "discover_features":
        return _recognize_discover_features(data)
    if action == "segment_points":
        return _recognize_segment_points(data)
    names, order = data.get("features"), data.get("order")
    for items in (names, order):
        if (not isinstance(items, list) or not 1 <= len(items) <= 8 or
                any(not isinstance(n, str) or not n.strip() for n in items) or len(set(items)) != len(items)):
            raise ValueError("每张图需要 1–8 个不重复的特征名")
    retry = data.get("retry") is True
    if not set(names) <= set(order) or (retry and len(names) != 1):
        raise ValueError("补识别必须只指定一个已选特征")
    quality = "fine" if retry else data.get("quality", "standard")
    limit = data.get("resolution", 0)
    if quality not in ("fast", "standard", "fine") or limit not in (0, 512, 768, 1024, 1536):
        raise ValueError("识别精度或分辨率无效")
    classes = _parse_classes(data, order)
    descriptions = _parse_descriptions(data, order)
    keys = [classes.get(n) or ALIASES.get(n, n) for n in names]
    use_vlm = data.get("use_vlm", True) is not False
    backend = choose(data.get("backend"), keys, retry, data.get("fallback") is True)
    path = _input_path(str(data.get("file", "")))
    with _inference, Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
        # Open-vocabulary universal models (GroundingDINO / Florence-2) directly understand custom feature names.
        if backend in ("grounding_dino", "florence2"):
            parts_by_name = _predict_at_resolution(image, names, backend, quality, limit, descriptions=descriptions)
        else:
            parts_raw = _predict_at_resolution(image, keys, backend, quality, limit)
            parts_by_name = {n: parts_raw.get(k) for n, k in zip(names, keys)}
        vlm_source = ""
        if use_vlm:
            if os.environ.get("MOSS_VLM_ALL", "").strip().lower() in ("1", "true", "yes", "on"):
                vlm_targets = list(names)
            else:
                vlm_targets = [
                    n for n, k in zip(names, keys)
                    if parts_by_name.get(n) is None or not np.any(parts_by_name.get(n)) or k not in FEATURE_CLASSES
                ]
            if vlm_targets:
                try:
                    from .vlm_mask_painter import predict_vlm_masks
                    vlm_kwargs = {"base_parts": parts_by_name}
                    if descriptions:
                        vlm_kwargs["descriptions"] = descriptions
                    vlm_masks, vlm_source = predict_vlm_masks(image, vlm_targets, classes, **vlm_kwargs)
                    for n, mask in vlm_masks.items():
                        if mask is not None and np.any(mask):
                            parts_by_name[n] = mask
                except Exception:
                    vlm_source = ""

        if data.get("independent") is True:
            fields = [{"name": name, "mode": "paint"} for name in order]
            layers, _ = parse_layer_fields({"layers": data.get("layers")}, fields, MAX_PAINT_CHARS)
            if layers is None:
                indices = decode(data.get("paint"), image.size)
                layers = {}
                for label, name in enumerate(order, 1):
                    pixels = indices == label
                    if pixels.any():
                        layers[name] = encode_layer(pixels)
            valid, errors = [], {}
            for name in names:
                raw = layers.get(name)
                current = (decode_layer(raw, image.height, image.width, MAX_PAINT_CHARS).astype(np.uint8)
                           if raw else np.zeros((image.height, image.width), dtype=np.uint8))
                good, issues = merge(image, current, [name], [name], {name: parts_by_name.get(name)}, classes)
                if good:
                    layers[name] = encode_layer(current != 0)
                    valid.extend(good)
                errors.update(issues)
            return dict(
                valid=valid, errors=errors, layers=layers, backend=backend,
                quality=quality, vlm_used=bool(vlm_source), vlm_source=vlm_source,
            )
        indices = decode(data.get("paint"), image.size)
        valid, errors = merge(image, indices, order, names, parts_by_name, classes)
        result = dict(
            valid=valid, errors=errors, backend=backend, quality=quality,
            vlm_used=bool(vlm_source), vlm_source=vlm_source,
        )
        if valid:
            buf = io.BytesIO()
            Image.fromarray(indices).save(buf, format="PNG")
            result["paint"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return result


def _predict_at_resolution(image, keys, backend, quality, limit, descriptions=None):
    work = image.copy()
    if limit:
        work.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    if descriptions:
        return predict(work, keys, backend, quality, descriptions=descriptions)
    return predict(work, keys, backend, quality)
