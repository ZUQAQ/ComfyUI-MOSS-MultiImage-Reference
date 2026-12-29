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


def _sam2_dir() -> Path | None:
    """Prefer higher-accuracy sam2.1_base_plus when installed, falling back to sam2.1_tiny."""
    root = _parts_root()
    for sub in ("sam2.1_base_plus", "sam2.1_tiny"):
        cand = root / sub
        if all((cand / f).is_file() for f in ("config.json", "model.safetensors", "preprocessor_config.json")):
            return cand
    return None


_ZH_TO_EN_PHRASES: dict[str, str] = {
    "角色": "anime character",
    "主体": "anime character",
    "人物": "person",
    "脸": "face",
    "面部": "face",
    "头发": "hair",
    "发型": "hair",
    "服装": "clothes",
    "衣服": "clothes",
    "外套": "jacket",
    "上衣": "shirt",
    "裙子": "skirt",
    "连衣裙": "dress",
    "裤子": "pants",
    "帽子": "hat",
    "贝雷帽": "beret",
    "配饰": "accessory",
    "眼镜": "glasses",
    "围巾": "scarf",
    "领带": "necktie",
    "蝴蝶结": "bow ribbon",
    "发饰": "hairpin",
    "耳环": "earrings",
    "项链": "necklace",
    "手套": "gloves",
    "鞋": "shoes",
    "鞋子": "shoes",
    "靴子": "boots",
    "袜子": "socks",
    "包": "bag",
    "书包": "backpack",
    "背包": "backpack",
    "披风": "cape",
    "翅膀": "wings",
    "武器": "weapon",
    "剑": "sword",
    "长剑": "sword",
    "眼睛": "eyes",
    "嘴唇": "lips",
    "眉毛": "eyebrows",
    "鼻子": "nose",
    "耳朵": "ears",
    "尾巴": "tail",
}


def feature_to_grounding_phrase(name: str) -> str:
    """Convert a Chinese or custom feature name into a clean open-vocabulary visual phrase."""
    clean = str(name or "").strip()
    if not clean:
        return ""
    if clean in _ZH_TO_EN_PHRASES:
        return _ZH_TO_EN_PHRASES[clean]
    # Support qualified names like "小樱/帽子" or "角色·长剑"
    for sep in ("/", "·", ":"):
        if sep in clean:
            tail = clean.rsplit(sep, 1)[-1].strip()
            if tail in _ZH_TO_EN_PHRASES:
                return _ZH_TO_EN_PHRASES[tail]
    for zh, en in _ZH_TO_EN_PHRASES.items():
        if len(zh) >= 2 and zh in clean:
            return en
    return clean


BACKENDS: tuple[dict[str, Any], ...] = (
    {
        "id": "grounding_dino",
        "label": "GroundingDINO + SAM2.1（精准检测）",
        "features": ("任意自定义特征", "角色", "脸", "头发", "服装", "帽子", "配饰", "鞋", "武器"),
        "detail": "开放词汇精准出框 + SAM2.1 像素级轮廓精修，0.5–1 秒/张",
        "download": "huggingface-cli download IDEA-Research/grounding-dino-base --local-dir models/moss_parts/grounding_dino_base --include \"*.json\" \"*.safetensors\" \"*.txt\"",
        "sub": "grounding_dino_base",
        "files": ("config.json", "model.safetensors"),
    },
    {
        "id": "florence2",
        "label": "Florence-2 + SAM2.1（全能视觉定位）",
        "features": ("任意自定义特征", "角色", "脸", "头发", "服装", "帽子", "配饰", "鞋", "武器"),
        "detail": "微软全能视觉定位 + SAM2.1 像素级轮廓精修，擅长复杂描述与细节饰品",
        "download": "huggingface-cli download microsoft/Florence-2-large --local-dir models/moss_parts/florence2_large --include \"*.json\" \"*.py\" \"*.safetensors\" \"*.txt\"",
        "sub": "florence2_large",
        "files": ("config.json", "model.safetensors"),
    },
    {
        "id": "sam2",
        "label": "SAM2.1 像素精修底座",
        "features": ("像素轮廓精修",),
        "detail": "优先使用 sam2.1_base_plus，自动兼容已有 sam2.1_tiny",
        "download": "huggingface-cli download facebook/sam2.1-hiera-base-plus --local-dir models/moss_parts/sam2.1_base_plus --include \"*.json\" \"*.safetensors\"",
        "sub": "sam2.1_base_plus",
        "files": ("config.json", "model.safetensors", "preprocessor_config.json"),
    },
)


def available(backend_id: str) -> bool:
    if backend_id == "sam2":
        return _sam2_dir() is not None
    if backend_id == "clothes":
        return clothes_available()
    if backend_id == "birefnet":
        return _has_weights("birefnet_lite", ("config.json", "model.safetensors", "birefnet.py"))
    for item in BACKENDS:
        if item["id"] == backend_id:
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
    from transformers import Sam2Model, Sam2Processor

    with _LOCK:
        if "sam2" not in _CACHE:
            sam_dir = _sam2_dir()
            if sam_dir is None:
                raise RuntimeError("未安装 SAM2.1 模型（sam2.1_base_plus 或 sam2.1_tiny）。")
            root = str(sam_dir)
            processor = Sam2Processor.from_pretrained(root, local_files_only=True)
            model = Sam2Model.from_pretrained(root, local_files_only=True)
            model.eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            _CACHE["sam2"] = (processor, model)
    return _CACHE["sam2"]


def _sam2_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except Exception:
        return "cpu"


def _load_grounding_dino() -> Any:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    with _LOCK:
        if "grounding_dino" not in _CACHE:
            root = str(_parts_root() / "grounding_dino_base")
            processor = AutoProcessor.from_pretrained(root, local_files_only=True)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(root, local_files_only=True)
            model.eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            _CACHE["grounding_dino"] = (processor, model, device)
    return _CACHE["grounding_dino"]


def _load_florence2() -> Any:
    from transformers import AutoModelForCausalLM, AutoProcessor

    with _LOCK:
        if "florence2" not in _CACHE:
            root = str(_parts_root() / "florence2_large")
            processor = AutoProcessor.from_pretrained(root, trust_remote_code=True, local_files_only=True)
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                root, trust_remote_code=True, local_files_only=True, torch_dtype=dtype
            )
            model.eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            _CACHE["florence2"] = (processor, model, device, dtype)
    return _CACHE["florence2"]


def _box_fallback_mask(h: int, w: int, box: tuple[int, int, int, int]) -> np.ndarray:
    from PIL import ImageDraw

    x1, y1, x2, y2 = box
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    rad = max(4, int(min(max(1, x2 - x1), max(1, y2 - y1)) * 0.14))
    draw.rounded_rectangle([x1, y1, x2, y2], radius=rad, fill=255)
    return np.asarray(canvas, dtype=np.uint8) > 127


def sam2_points(
    image: np.ndarray,
    points: list[tuple[int, int]],
    labels: list[int],
    box: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Interactive SAM2.1 segmentation from positive (1) and negative (0) click points."""
    if not points or len(points) != len(labels):
        raise ValueError("请至少提供一个有效的正/负提示点。")
    processor, model = _load_sam2()
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    w, h = pil.size
    clamped_pts = [
        [max(0, min(w - 1, int(round(px)))), max(0, min(h - 1, int(round(py))))]
        for px, py in points
    ]
    clean_labels = [1 if int(lbl) > 0 else 0 for lbl in labels]
    kwargs: dict[str, Any] = {
        "images": pil,
        "input_points": [[clamped_pts]],
        "input_labels": [[clean_labels]],
        "return_tensors": "pt",
    }
    if box is not None:
        x1, y1, x2, y2 = box
        kwargs["input_boxes"] = [[[
            max(0, min(w - 2, int(round(x1)))),
            max(0, min(h - 2, int(round(y1)))),
            max(1, min(w - 1, int(round(x2)))),
            max(1, min(h - 1, int(round(y2)))),
        ]]]
    inputs = processor(**kwargs)
    dev = _sam2_device(model)
    inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, multimask_output=False)
    logits = outputs.pred_masks[0]
    while logits.ndim > 4:
        logits = logits[0]
    while logits.ndim < 4:
        logits = logits.unsqueeze(0)
    logits = logits[:1, :1]
    resized = torch.nn.functional.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
    mask = (resized[0, 0] > 0).cpu().numpy()
    return _clean(np.asarray(mask, dtype=bool), 3, 1)


def _should_crop_refine(h: int, w: int, box: tuple[int, int, int, int]) -> bool:
    """Return True when high-res Crop-and-Refine will improve small-object mask edges."""
    if max(h, w) < 512:
        return False
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    area_ratio = (bw * bh) / float(max(1, h * w))
    return area_ratio < 0.22 and bw < int(w * 0.60) and bh < int(h * 0.60)


def _sam2_crop_refine_box(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Crop a 25%-padded high-res ROI around a small target, run SAM2 on the crop, and paste back."""
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = max(24, int(round(bw * 0.25)))
    pad_y = max(24, int(round(bh * 0.25)))
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    if (cx2 - cx1) < 16 or (cy2 - cy1) < 16:
        return None
    crop = arr[cy1:cy2, cx1:cx2]
    local_box = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
    masks = sam2_boxes(crop, [local_box])
    if not masks:
        return None
    cm = np.asarray(masks[0], dtype=bool)
    if cm.shape != (cy2 - cy1, cx2 - cx1) or not cm.any():
        return None
    full = np.zeros((h, w), dtype=bool)
    full[cy1:cy2, cx1:cx2] = _clean(cm, 3, 1)
    return full


def _boxes_to_masks(arr: np.ndarray, named_boxes: list[tuple[str, tuple[int, int, int, int]]]) -> dict[str, np.ndarray]:
    if not named_boxes:
        return {}
    h, w = arr.shape[:2]
    clamped = []
    for name, (x1, y1, x2, y2) in named_boxes:
        cx1 = max(0, min(w - 2, int(round(x1))))
        cy1 = max(0, min(h - 2, int(round(y1))))
        cx2 = max(cx1 + 1, min(w - 1, int(round(x2))))
        cy2 = max(cy1 + 1, min(h - 1, int(round(y2))))
        clamped.append((name, (cx1, cy1, cx2, cy2)))

    parts: dict[str, np.ndarray] = {}
    if available("sam2"):
        small_items = [(n, b) for n, b in clamped if _should_crop_refine(h, w, b)]
        full_items = [(n, b) for n, b in clamped if not _should_crop_refine(h, w, b)]
        for name, box in small_items:
            refined = _sam2_crop_refine_box(arr, box)
            if refined is not None and refined.any():
                parts[name] = parts[name] | refined if name in parts else refined
            else:
                full_items.append((name, box))
        if full_items:
            masks = sam2_boxes(arr, [b for _, b in full_items])
            for (name, _), mask in zip(full_items, masks):
                cleaned = _clean(np.asarray(mask, dtype=bool), 3, 1)
                if cleaned.any():
                    parts[name] = parts[name] | cleaned if name in parts else cleaned
    for name, box in clamped:
        if name not in parts:
            parts[name] = _box_fallback_mask(h, w, box)
    return parts


def grounding_dino_boxes(
    image: np.ndarray,
    names: list[str],
    threshold: float = 0.26,
    descriptions: dict[str, str] | None = None,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Run GroundingDINO zero-shot detection for requested feature names."""
    processor, model, device = _load_grounding_dino()
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    desc_map = descriptions or {}
    phrases = []
    for n in names:
        custom_desc = str(desc_map.get(n) or "").strip()
        p = custom_desc or feature_to_grounding_phrase(n)
        if p:
            phrases.append((n, p))
    if not phrases:
        return []
    prompt = " . ".join(dict.fromkeys(p for _, p in phrases)) + " ."
    inputs = processor(images=pil, text=prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([[pil.height, pil.width]], device=device)
    post = getattr(processor, "post_process_grounded_object_detection", None)
    if post is None:
        return []
    try:
        res = post(outputs, inputs.input_ids, threshold=threshold, text_threshold=threshold, target_sizes=target_sizes)[0]
    except TypeError:
        res = post(outputs, inputs.input_ids, box_threshold=threshold, text_threshold=threshold, target_sizes=target_sizes)[0]

    labels = res.get("text_labels") or res.get("labels") or []
    boxes = res.get("boxes")
    scores = res.get("scores")
    if boxes is None or len(labels) == 0:
        return []

    best_per_name: dict[str, tuple[float, tuple[int, int, int, int]]] = {}
    for idx, raw_lbl in enumerate(labels):
        lbl = str(raw_lbl).strip().lower()
        orig_name = _match_label_to_feature(lbl, phrases)
        if not orig_name:
            continue
        score = float(scores[idx].item()) if scores is not None else 1.0
        box_t = boxes[idx].detach().cpu().tolist()
        box = (int(round(box_t[0])), int(round(box_t[1])), int(round(box_t[2])), int(round(box_t[3])))
        prev = best_per_name.get(orig_name)
        if prev is None or score > prev[0]:
            best_per_name[orig_name] = (score, box)
    scored = [(n, sc, b) for n, (sc, b) in best_per_name.items()]
    return _dedupe_overlapping_feature_boxes(scored, iou_thr=0.72)


def _match_label_to_feature(lbl: str, phrases: list[tuple[str, str]]) -> str | None:
    """Match a detector label to a single best feature name using whole-word boundaries.

    Prevents substring collisions like 'hair' matching 'hairpin' or one box fanning out to 3 features.
    """
    import re

    clean_lbl = re.sub(r"\s+", " ", (lbl or "").strip().lower())
    if not clean_lbl:
        return None
    lbl_words = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", clean_lbl))
    if not lbl_words:
        return None

    best_name: str | None = None
    best_rank: tuple[int, int, int] = (-1, -1, -1)
    for orig_name, phrase in phrases:
        for raw_sub in phrase.lower().split(","):
            sub = re.sub(r"\s+", " ", raw_sub.strip())
            if not sub:
                continue
            sub_words = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", sub))
            if not sub_words:
                continue
            if clean_lbl == sub or lbl_words == sub_words:
                rank = (3, len(sub_words), len(sub))
            elif sub_words <= lbl_words:
                rank = (2, len(sub_words), len(sub))
            elif lbl_words <= sub_words and len(lbl_words) >= 1 and len(lbl_words) * 2 >= len(sub_words):
                rank = (1, len(lbl_words), -len(sub_words))
            else:
                continue
            if rank > best_rank:
                best_rank = rank
                best_name = orig_name
    return best_name


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _dedupe_overlapping_feature_boxes(
    scored: list[tuple[str, float, tuple[int, int, int, int]]],
    *,
    iou_thr: float = 0.72,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Drop duplicate feature names whose boxes point to essentially the same region (IoU >= iou_thr)."""
    kept: list[tuple[str, float, tuple[int, int, int, int]]] = []
    for name, score, box in sorted(scored, key=lambda x: (-x[1], x[0])):
        if any(other_name != name and _box_iou(box, other_box) >= iou_thr for other_name, _, other_box in kept):
            continue
        kept.append((name, score, box))
    return [(n, b) for n, _, b in kept]


def florence2_boxes(
    image: np.ndarray,
    names: list[str],
    descriptions: dict[str, str] | None = None,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Run Florence-2 phrase grounding for requested feature names."""
    processor, model, device, dtype = _load_florence2()
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    desc_map = descriptions or {}
    phrases = []
    for n in names:
        custom_desc = str(desc_map.get(n) or "").strip()
        p = custom_desc or feature_to_grounding_phrase(n)
        if p:
            phrases.append((n, p))
    if not phrases:
        return []
    task = "<CAPTION_TO_PHRASE_GROUNDING>"
    text_input = ", ".join(dict.fromkeys(p for _, p in phrases))
    inputs = processor(text=task + text_input, images=pil, return_tensors="pt")
    inputs = {k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)) for k, v in inputs.items()}
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=512,
            num_beams=3,
            do_sample=False,
        )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(generated_text, task=task, image_size=(pil.width, pil.height))
    block = parsed.get(task) or {}
    bboxes = block.get("bboxes") or []
    labels = block.get("labels") or []

    matched: list[tuple[str, float, tuple[int, int, int, int]]] = []
    for idx, (box_raw, raw_lbl) in enumerate(zip(bboxes, labels)):
        lbl = str(raw_lbl).strip().lower()
        orig_name = _match_label_to_feature(lbl, phrases)
        if not orig_name:
            continue
        box = (int(round(box_raw[0])), int(round(box_raw[1])), int(round(box_raw[2])), int(round(box_raw[3])))
        matched.append((orig_name, 1.0 - idx * 0.001, box))
    return _dedupe_overlapping_feature_boxes(matched, iou_thr=0.72)


def sam2_boxes(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[np.ndarray]:
    """用框提示一次性拿到多块蒙版，返回与原图同尺寸的 bool 列表。"""
    if not boxes:
        return []
    processor, model = _load_sam2()
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    w, h = pil.size
    inputs = processor(images=pil, input_boxes=[[list(box) for box in boxes]], return_tensors="pt")
    dev = _sam2_device(model)
    inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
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
    descriptions: dict[str, str] | None = None,
) -> tuple[dict[str, np.ndarray], list[str], str]:
    """按后端产出零件；失败时抛异常，由调用方回退。返回 (parts, uncovered, used_backend)。"""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] == 4:
            arr = arr[..., :3]
        elif arr.shape[2] != 3:
            raise ValueError("识别图像必须是 RGB、RGBA 或灰度图。")
    else:
        raise ValueError("识别图像必须是 HxW、HxWx3 或 HxWx4 数组。")
    names = [n for n in names if n]
    if backend == "grounding_dino":
        threshold = 0.20 if base_quality == "fine" else 0.26
        boxes = (
            grounding_dino_boxes(arr, names, threshold=threshold, descriptions=descriptions)
            if descriptions else grounding_dino_boxes(arr, names, threshold=threshold)
        )
        parts = _boxes_to_masks(arr, boxes)
        uncovered = [n for n in names if n not in parts]
        return parts, uncovered, "grounding_dino"

    if backend == "florence2":
        boxes = (
            florence2_boxes(arr, names, descriptions=descriptions)
            if descriptions else florence2_boxes(arr, names)
        )
        parts = _boxes_to_masks(arr, boxes)
        uncovered = [n for n in names if n not in parts]
        return parts, uncovered, "florence2"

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
