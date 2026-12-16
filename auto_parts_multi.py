"""模型档分割后端（衣服解析 / 前景抠图 / SAM2 精修）。

每个后端都在模型目录下独立存在，缺失时由 ``available()`` 报告，调用方回退到规则档。
本模块只做推理与后处理，不做文件 IO 以外的副作用；模型对象按后端 id 缓存在进程内。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .auto_parts import _clean, _largest_blob, segment_parts
from .auto_parts_model import available as clothes_available, model_dir, segment as _clothes_segment


def _parts_root() -> Path:
    directory = model_dir()
    if directory:
        return Path(directory).parent
    import folder_paths
    try:
        roots = folder_paths.get_folder_paths("moss_parts")
    except KeyError:
        roots = []
    return Path(roots[0]) if roots else Path(folder_paths.models_dir) / "moss_parts"


def _has_weights(sub: str, names: tuple[str, ...]) -> bool:
    d = _parts_root() / sub
    return all((d / name).is_file() for name in names)


BACKENDS: tuple[dict[str, Any], ...] = (
    {
        "id": "clothes",
        "label": "衣服解析 SegFormer",
        "features": ("脸", "头发", "服装", "角色", "帽子", "配饰", "鞋"),
        "detail": "18 类人体解析，CPU 0.6 秒/张",
        "download": "huggingface-cli download mattmdjaga/segformer_b2_clothes --local-dir models/moss_parts/segformer_b2_clothes --include \"*.json\" \"*.model\" \"*.safetensors\"",
        "sub": "segformer_b2_clothes",
        "files": ("config.json", "model.safetensors"),
    },
    {
        "id": "birefnet",
        "label": "前景抠图 BiRefNet-lite",
        "features": ("角色", "头发", "服装", "脸"),
        "detail": "发丝级主体蒙版，CPU 1.5-3 秒/张",
        "download": "huggingface-cli download ZhengPeng7/BiRefNet_lite --local-dir models/moss_parts/birefnet_lite --include \"*.json\" \"*.py\" \"*.safetensors\" \"*.txt\"",
        "sub": "birefnet_lite",
        "files": ("config.json", "model.safetensors", "birefnet.py"),
    },
    {
        "id": "sam2",
        "label": "SAM2 框选精修",
        "features": ("脸", "头发", "服装", "角色"),
        "detail": "用规则结果做框提示，CPU 1.5 秒/张",
        "download": "huggingface-cli download facebook/sam2.1-hiera-tiny --local-dir models/moss_parts/sam2.1_tiny --include \"*.json\" \"*.safetensors\"",
        "sub": "sam2.1_tiny",
        "files": ("config.json", "model.safetensors", "preprocessor_config.json"),
    },
    {
        "id": "schp",
        "label": "SCHP LIP 人像解析",
        "features": ("服装", "头发", "脸"),
        "detail": "LIP 20 类，需要自带代码与权重，当前未接入",
        "download": "（未接入：需要在 models/moss_parts/schp 放入 config/model.pth 并补 adapter）",
        "sub": "schp",
        "files": ("model.pth",),
    },
)


def available(backend_id: str) -> bool:
    for item in BACKENDS:
        if item["id"] != backend_id:
            continue
        if backend_id == "clothes":
            return clothes_available()
        if backend_id == "schp":
            return False
        return _has_weights(item["sub"], item["files"])
    return False


def unavailable_hint(backend_id: str) -> str:
    """给前端/接口回复的一句人话解释。"""
    for item in backends_report():
        if item["id"] == backend_id:
            return f"「{item['label']}」未安装或不可用：{item['detail']}"
    return f"不支持的识别后端：{backend_id}"


def backends_report() -> list[dict[str, Any]]:
    out = []
    for item in BACKENDS:
        ok = available(item["id"])
        out.append(
            {
                "id": item["id"],
                "label": item["label"],
                "available": ok,
                "detail": item["detail"],
                "features": list(item["features"]),
                "dir": str(_parts_root() / item["sub"]),
                "download": item["download"],
            }
        )
    return out


_CACHE: dict[str, Any] = {}
_LOCK = threading.Lock()


def _load_birefnet() -> Any:
    from transformers import AutoModelForImageSegmentation

    with _LOCK:
        if "birefnet" not in _CACHE:
            model = AutoModelForImageSegmentation.from_pretrained(str(_parts_root() / "birefnet_lite"), trust_remote_code=True)
            model.eval()
            _CACHE["birefnet"] = model
    return _CACHE["birefnet"]


def birefnet_matte(image: np.ndarray) -> np.ndarray:
    """返回与原图同尺寸的 bool 主体蒙版。"""
    import torchvision.transforms as T

    model = _load_birefnet()
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    w, h = pil.size
    transform = T.Compose(
        [
            T.Resize((1024, 1024)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tensor = transform(pil).unsqueeze(0)
    with torch.no_grad():
        preds = model(tensor)
    if isinstance(preds, (list, tuple)):
        preds = preds[-1]
    matte = torch.sigmoid(preds)[0][0].detach().cpu().numpy()
    out = Image.fromarray((matte * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    return np.asarray(out) > 127


def _load_sam2() -> Any:
    from transformers import Sam2Processor, Sam2Model

    with _LOCK:
        if "sam2" not in _CACHE:
            root = str(_parts_root() / "sam2.1_tiny")
            processor = Sam2Processor.from_pretrained(root)
            model = Sam2Model.from_pretrained(root)
            model.eval()
            _CACHE["sam2"] = (processor, model)
    return _CACHE["sam2"]


def sam2_boxes(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[np.ndarray]:
    """用框提示一次性拿到多块蒙版，返回与原图同尺寸的 bool 列表。"""
    if not boxes:
        return []
    processor, model = _load_sam2()
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    w, h = pil.size
    inputs = processor(images=pil, input_boxes=[[list(box) for box in boxes]], return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, multimask_output=False)
    logits = outputs.pred_masks[0]  # (N, 1, h, w)
    if logits.ndim == 4 and logits.shape[0] != len(boxes):
        logits = logits.reshape(len(boxes), -1, *logits.shape[-2:])
    resized = torch.nn.functional.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
    masks_np = (resized > 0).cpu().numpy()
    out = [masks_np[i][0] if masks_np[i].ndim == 3 else masks_np[i] for i in range(masks_np.shape[0])]
    return [np.asarray(m, dtype=bool) for m in out]


def _box_of(mask: np.ndarray, pad: float = 0.03) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        h, w = mask.shape
        return (0, 0, w - 1, h - 1)
    h, w = mask.shape
    px = int(round((xs.max() - xs.min()) * pad)) + 2
    py = int(round((ys.max() - ys.min()) * pad)) + 2
    return (max(0, int(xs.min()) - px), max(0, int(ys.min()) - py), min(w - 1, int(xs.max()) + px), min(h - 1, int(ys.max()) + py))


def _clothes_parts(arr: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    """衣服解析后端要求 PIL 输入；统一在这里转换。"""
    pil = Image.fromarray(np.asarray(arr, dtype=np.uint8))
    return _clothes_segment(pil, names)


def _fill_missing(arr: np.ndarray, parts: dict[str, np.ndarray], names: list[str], base_quality: str) -> dict[str, np.ndarray]:
    """用衣服解析/规则把当前后端不支持的类别补齐，尽量做到「选了什么就有什什么」。"""
    missing = [n for n in names if n not in parts]
    if not missing:
        return parts
    clothes_names = [n for n in missing if n in ("脸", "头发", "服装", "帽子", "配饰", "鞋")]
    if clothes_names and clothes_available():
        try:
            for key, mask in _clothes_parts(arr, clothes_names).items():
                if key not in parts and np.asarray(mask).any():
                    parts[key] = np.asarray(mask, dtype=bool)
        except (ImportError, RuntimeError, OSError, ValueError):
            pass
    if "角色" in names and "角色" not in parts:
        union = np.zeros(arr.shape[:2], dtype=bool)
        for mask in parts.values():
            union |= np.asarray(mask, dtype=bool)
        if union.any():
            parts["角色"] = _clean(_largest_blob(union, 0.002), 5, 2)
    for name in [n for n in names if n not in parts]:
        try:
            mask = _rules(arr, name)
            if np.asarray(mask).any():
                parts[name] = mask
        except (ImportError, RuntimeError, OSError, ValueError):
            continue
    return parts


def segment_backend(
    image: np.ndarray,
    names: tuple[str, ...] | list[str],
    backend: str,
    base_quality: str = "fine", *, fill: bool = True,
) -> tuple[dict[str, np.ndarray], list[str], str]:
    """按后端产出零件；失败时抛异常，由调用方回退。返回 (parts, uncovered, used_backend)。"""
    arr = np.asarray(image, dtype=np.uint8)
    if not arr.shape[:2] == (arr.shape[0], arr.shape[1]):
        arr = arr[..., :3]
    names = [n for n in names if n]
    if backend == "clothes":
        supported = [n for n in names if n in ("脸", "头发", "服装", "帽子", "配饰", "鞋")]
        parts = _clothes_parts(arr, supported) if supported else {}
        if "角色" in names:
            parts["角色"] = _clean(_largest_blob(_rules(arr, "角色"), 0.002), 7, 2)
        if fill:
            parts = _fill_missing(arr, parts, names, base_quality)
        uncovered = [n for n in names if n not in parts]
        return parts, uncovered, "clothes"

    if backend == "birefnet":
        matte = _clean(birefnet_matte(arr), 3, 1)
        seeds = segment_parts(arr, tuple(n for n in names if n in ("脸", "头发", "服装")), base_quality)
        parts: dict[str, np.ndarray] = {}
        for name in names:
            if name == "角色":
                parts["角色"] = matte
            elif name in seeds:
                merged = (seeds[name] & matte) | (matte & _near(seeds[name]))
                parts[name] = _clean(merged, 3, 1)
        if fill:
            parts = _fill_missing(arr, parts, names, base_quality)
        uncovered = [n for n in names if n not in parts]
        return parts, uncovered, "birefnet"

    if backend == "sam2":
        seeds = segment_parts(arr, tuple(n for n in names if n in ("脸", "头发", "服装", "角色")), base_quality)
        order = [n for n in names if n in seeds]
        if not order:
            return {}, list(names), "sam2"
        boxes = [_box_of(seeds[n]) for n in order]
        masks = sam2_boxes(arr, boxes)
        parts = {}
        matte = None
        for name, mask in zip(order, masks):
            mask = _clean(mask, 3, 1)
            if name != "角色" and matte is None:
                matte = _clean(_rules(arr, "角色"), 5, 2)
            parts[name] = mask & matte if (matte is not None and name != "角色") else mask
        if fill:
            parts = _fill_missing(arr, parts, names, base_quality)
        uncovered = [n for n in names if n not in parts]
        return parts, uncovered, "sam2"

    raise RuntimeError(f"不支持的识别后端：{backend}")


def _rules(image: np.ndarray, name: str) -> np.ndarray:
    """规则档结果作为种子；失败时返回空蒙版。"""
    try:
        return segment_parts(image, (name,), "fine").get(name, np.zeros(image.shape[:2], dtype=bool))
    except Exception:  # noqa: BLE001
        return np.zeros(image.shape[:2], dtype=bool)


def _near(mask: np.ndarray) -> np.ndarray:
    """把蒙版向外扩 2 像素，补上主体边缘的缝隙。"""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out
