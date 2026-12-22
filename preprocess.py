"""One recognition pass. The client schedules at most one retry per failed name."""
import base64
import io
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
    available = clothes.available()
    if backend in ("", "auto"):
        backend = "clothes" if available else "rules"
    if retry and fallback:
        name = names[0]
        if name in FACE and backend != "face" and (name not in ("脸", "头发") or backend == "clothes" or not available) and face_dir():
            return "face"
        if available and backend != "clothes" and name in ("脸", "头发", "服装", "角色", "配饰", "鞋", "帽子"):
            return "clothes"
        if name in ("脸", "头发", "服装", "角色") and backend != "rules":
            return "rules"
    return backend


def predict(image, names, backend, quality):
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


def recognize(data):
    if not isinstance(data, dict):
        raise ValueError("请求格式不正确")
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
    keys = [classes.get(n) or ALIASES.get(n, n) for n in names]
    backend = choose(data.get("backend"), keys, retry, data.get("fallback") is True)
    path = _input_path(str(data.get("file", "")))
    with _inference, Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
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
            parts = _predict_at_resolution(image, keys, backend, quality, limit)
            valid, errors = [], {}
            for name, key in zip(names, keys):
                raw = layers.get(name)
                current = (decode_layer(raw, image.height, image.width, MAX_PAINT_CHARS).astype(np.uint8)
                           if raw else np.zeros((image.height, image.width), dtype=np.uint8))
                good, issues = merge(image, current, [name], [name], {name: parts.get(key)}, classes)
                if good:
                    layers[name] = encode_layer(current != 0)
                    valid.extend(good)
                errors.update(issues)
            return dict(valid=valid, errors=errors, layers=layers, backend=backend, quality=quality)
        indices = decode(data.get("paint"), image.size)
        parts = _predict_at_resolution(image, keys, backend, quality, limit)
        valid, errors = merge(image, indices, order, names, {n: parts.get(k) for n, k in zip(names, keys)}, classes)
        result = dict(valid=valid, errors=errors, backend=backend, quality=quality)
        if valid:
            buf = io.BytesIO()
            Image.fromarray(indices).save(buf, format="PNG")
            result["paint"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return result


def _predict_at_resolution(image, keys, backend, quality, limit):
    work = image.copy()
    if limit:
        work.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    return predict(work, keys, backend, quality)
