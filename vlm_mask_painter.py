"""VLM-assisted learning-feature mask painter for MossReferenceCards / Studio.

Reuses the connected multimodal text encoder (e.g. MOSS's ``qwen3.5_9b`` VLM via
``clip.tokenize(..., images=...)`` + ``clip.generate(...)``) or an optional external
OpenAI-compatible VLM API to localize arbitrary learning features (including custom
items like weapons, bows, capes, accessories not covered by SegFormer's 18 classes),
and refines each predicted bounding box into a clean pixel mask via SAM2 / existing
part masks / rounded foreground fallback.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any
import urllib.request
import weakref

import numpy as np
from PIL import Image, ImageDraw
import torch

from .instruction_planner import (
    _SafeApiRedirectHandler,
    _clamp_box,
    _decode_generated_tokens,
    _encode_pil_jpeg_b64,
    _extract_json_object,
    _validate_external_api_url,
    resolve_external_api_key,
)
from .model_backends import detect_clip_vlm

log = logging.getLogger("moss_character_preset")

_CLIP_LOCK = threading.Lock()
_CLIP_REFS: list[weakref.ref] = []
_EXTERNAL_API_HINT: dict[str, str] = {"base_url": "", "model": "", "session_id": "default"}

VLM_MASK_SYSTEM_PROMPT = (
    "You are a precise visual grounding assistant for anime character feature extraction. "
    "Carefully examine the image and locate EVERY visible instance of each requested feature. "
    "Give one tight bounding box per instance (for example both shoes or both earrings); "
    "do not merge separate instances into one box. "
    "If a feature is a character or a full outfit, include its full extent; "
    "for a small accessory, draw a tight box around only that accessory. "
    "Do not include neighboring hair, skin, background, or the whole character when a sub-part is requested. "
    "Return ONLY a valid JSON object with no extra text:\n"
    '{"boxes": [{"name": "exact requested feature name", "box_yxyx": [ymin, xmin, ymax, xmax]}]}\n'
    "box_yxyx MUST be normalized floats in [0.0, 1.0] in the order ymin, xmin, ymax, xmax. "
    "Only include features actually visible in the image (up to 4 boxes per feature)."
)


def _env_int(name: str, default: int, *, lo: int = 256, hi: int = 2048) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, value))


def _vlm_provider() -> str:
    """Choose which VLM backend to try first: auto | clip | external."""
    raw = os.environ.get("MOSS_VLM_PROVIDER", "auto").strip().lower()
    aliases = {"local": "clip", "builtin": "clip", "api": "external"}
    raw = aliases.get(raw, raw)
    return raw if raw in ("auto", "clip", "external") else "auto"


def register_runtime_clip(clip: Any) -> bool:
    """Remember a live VLM-capable ComfyUI CLIP via weakref (zero extra VRAM retention)."""
    if not detect_clip_vlm(clip):
        return False
    try:
        ref = weakref.ref(clip)
    except TypeError:
        return False
    with _CLIP_LOCK:
        alive = [r for r in _CLIP_REFS if r() is not None and r() is not clip]
        alive.insert(0, ref)
        _CLIP_REFS[:] = alive[:4]
    return True


def remember_external_vlm_endpoint(base_url: str, model: str, session_id: str = "default") -> None:
    """Remember the latest external VLM API endpoint configured in MossInstructionEdit."""
    url = (base_url or "").strip()
    mdl = (model or "").strip()
    if url and mdl:
        with _CLIP_LOCK:
            _EXTERNAL_API_HINT["base_url"] = url
            _EXTERNAL_API_HINT["model"] = mdl
            _EXTERNAL_API_HINT["session_id"] = (session_id or "default").strip() or "default"


def get_runtime_vlm_clip() -> Any | None:
    """Return a currently live VLM-capable CLIP from weakref cache or ComfyUI loaded models."""
    with _CLIP_LOCK:
        alive = []
        found = None
        for r in _CLIP_REFS:
            obj = r()
            if obj is not None:
                alive.append(r)
                if found is None and detect_clip_vlm(obj):
                    found = obj
        _CLIP_REFS[:] = alive
        if found is not None:
            return found

    try:
        import comfy.model_management as mm

        for loaded in getattr(mm, "current_loaded_models", ()) or ():
            for attr in ("model", "real_model"):
                candidate = getattr(loaded, attr, None)
                if candidate is not None and detect_clip_vlm(candidate):
                    return candidate
    except Exception:
        pass
    return None


def _resolve_external_endpoint() -> tuple[str, str, str]:
    env_url = os.environ.get("MOSS_VLM_API_URL", "").strip()
    env_model = os.environ.get("MOSS_VLM_API_MODEL", "").strip()
    if env_url and env_model:
        return env_url, env_model, "default"
    with _CLIP_LOCK:
        return (
            _EXTERNAL_API_HINT.get("base_url", ""),
            _EXTERNAL_API_HINT.get("model", ""),
            _EXTERNAL_API_HINT.get("session_id", "default"),
        )


def vlm_painter_status() -> dict[str, Any]:
    """Report whether VLM-assisted mask localization is currently ready."""
    provider = _vlm_provider()
    url, model, _ = _resolve_external_endpoint()
    has_external = bool(url and model)
    clip = get_runtime_vlm_clip()
    if provider == "external" and has_external:
        return {"available": True, "source": "external_api", "prefer": provider, "label": f"外部 VLM ({model})"}
    if provider == "clip":
        if clip is not None:
            return {"available": True, "source": "clip_vlm", "prefer": provider, "label": "内置文本编码器 VLM"}
        return {"available": False, "source": "none", "prefer": provider, "label": "待加载文本编码器 VLM"}
    if clip is not None:
        return {"available": True, "source": "clip_vlm", "prefer": provider, "label": "内置文本编码器 VLM"}
    if has_external:
        return {"available": True, "source": "external_api", "prefer": provider, "label": f"外部 VLM ({model})"}
    return {"available": False, "source": "none", "prefer": provider, "label": "待加载文本编码器或外部 VLM"}


def _parse_boxes_response(text: str, names: list[str]) -> dict[str, list[list[float]]]:
    parsed = _extract_json_object(text)
    if not parsed:
        return {}
    raw_boxes = parsed.get("boxes")
    if isinstance(raw_boxes, dict):
        items = [{"name": k, "box_yxyx": v} for k, v in raw_boxes.items()]
    elif isinstance(raw_boxes, list):
        items = [x for x in raw_boxes if isinstance(x, dict)]
    else:
        items = []

    by_lower = {n.casefold(): n for n in names}
    try:
        from .auto_parts_multi import feature_to_grounding_phrase
    except Exception:
        feature_to_grounding_phrase = lambda value: value
    out: dict[str, list[list[float]]] = {}
    seen: dict[str, set[tuple[float, ...]]] = {}

    def match_name(raw: str) -> str | None:
        matched = by_lower.get(raw)
        if matched is not None:
            return matched
        for candidate in names:
            low = candidate.casefold()
            if raw in low or low in raw:
                return candidate
        for candidate in names:
            try:
                phrase = str(feature_to_grounding_phrase(candidate) or "").casefold()
            except Exception:
                phrase = ""
            if phrase and (raw == phrase or raw in phrase or phrase in raw):
                return candidate
        return None

    for entry in items:
        raw_name = str(entry.get("name") or entry.get("label") or "").strip()
        if not raw_name:
            continue
        matched = match_name(raw_name.casefold())
        if matched is None:
            continue
        box = _clamp_box(entry.get("box_yxyx") or entry.get("box") or entry.get("bbox"))
        if box is None:
            continue
        key = tuple(round(float(v), 4) for v in box)
        seen_for_name = seen.setdefault(matched, set())
        if key in seen_for_name or len(out.get(matched, ())) >= 4:
            continue
        seen_for_name.add(key)
        out.setdefault(matched, []).append(box)
    return out


def _format_vlm_specs(
    names: list[str],
    classes: dict[str, str] | None = None,
    descriptions: dict[str, str] | None = None,
) -> list[str]:
    cls_map = classes or {}
    desc_map = descriptions or {}
    specs = []
    for n in names:
        meta = []
        if cls_map.get(n):
            meta.append(f"category: {cls_map[n]}")
        if desc_map.get(n):
            meta.append(f"visual description: {desc_map[n]}")
        specs.append(f"{n} ({'; '.join(meta)})" if meta else n)
    return specs


def _locate_with_clip_vlm(
    clip: Any,
    image: Image.Image,
    names: list[str],
    classes: dict[str, str],
    descriptions: dict[str, str] | None = None,
) -> dict[str, list[list[float]]]:
    img = image.convert("RGB")
    side = _env_int("MOSS_VLM_IMAGE_SIZE", 512)
    if max(img.size) > side:
        img = img.copy()
        img.thumbnail((side, side), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0)

    specs = _format_vlm_specs(names, classes, descriptions)
    prompt = "Locate every visible instance of these features and return tight JSON boxes: " + ", ".join(specs)
    try:
        tokens = clip.tokenize(prompt, images=[tensor], system_prompt=VLM_MASK_SYSTEM_PROMPT, thinking=False)
    except TypeError:
        tokens = clip.tokenize(prompt, images=[tensor])
    generated = clip.generate(tokens, do_sample=False, max_length=512, temperature=0.1, seed=42, mtp=True)
    text = _decode_generated_tokens(clip, generated)
    return _parse_boxes_response(text, names)


def _locate_with_external_api(
    image: Image.Image,
    names: list[str],
    classes: dict[str, str],
    base_url: str,
    model_name: str,
    session_id: str,
    timeout: float = 35.0,
    descriptions: dict[str, str] | None = None,
) -> dict[str, list[list[float]]]:
    raw_url = base_url.rstrip("/")
    url = _validate_external_api_url(raw_url if raw_url.endswith("/chat/completions") else f"{raw_url}/chat/completions")
    b64 = _encode_pil_jpeg_b64(image, max_side=_env_int("MOSS_VLM_API_IMAGE_SIZE", 896))
    specs = _format_vlm_specs(names, classes, descriptions)
    user_msg = "Locate every visible instance of these features and return tight JSON boxes: " + ", ".join(specs)
    payload = {
        "model": model_name,
        "temperature": 0.1,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": VLM_MASK_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_msg},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    api_key = resolve_external_api_key("", session_id=session_id)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    if getattr(urllib.request.urlopen, "__module__", "") == "urllib.request":
        opener = urllib.request.build_opener(_SafeApiRedirectHandler())
        resp_ctx = opener.open(req, timeout=timeout)
    else:
        resp_ctx = urllib.request.urlopen(req, timeout=timeout)
    with resp_ctx as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choices = body.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        raw_content = (choices[0].get("message") or {}).get("content", "")
        if isinstance(raw_content, list):
            content = "\n".join(str(p.get("text", "")) for p in raw_content if isinstance(p, dict))
        else:
            content = str(raw_content or "")
    return _parse_boxes_response(content, names)


def _box_to_bool_mask(width: int, height: int, box_yxyx: list[float]) -> np.ndarray:
    y1, x1, y2, x2 = box_yxyx
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    px1 = max(0, min(width - 2, int(round(x1 * width))))
    py1 = max(0, min(height - 2, int(round(y1 * height))))
    px2 = max(px1 + 1, min(width - 1, int(round(x2 * width))))
    py2 = max(py1 + 1, min(height - 1, int(round(y2 * height))))
    radius = max(4, int(min(px2 - px1, py2 - py1) * 0.14))
    draw.rounded_rectangle([px1, py1, px2, py2], radius=radius, fill=255)
    return np.asarray(canvas, dtype=np.uint8) > 127


def _box_list(raw: Any) -> list[list[float]]:
    """Accept either one yxyx box or a list of boxes for a feature (backward compatible)."""
    if not isinstance(raw, (list, tuple)) or not raw:
        return []
    if len(raw) == 4 and all(not isinstance(v, (list, tuple)) for v in raw):
        return [list(raw)]
    return [list(box) for box in raw if isinstance(box, (list, tuple)) and len(box) == 4]


def _refine_boxes_to_masks(
    image: Image.Image,
    boxes: dict[str, Any],
    base_parts: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    if not boxes:
        return {}
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    refined: dict[str, np.ndarray] = {}

    # 1. Best pixel accuracy: refine all VLM boxes in one batched SAM2 pass when installed.
    try:
        from . import auto_parts_multi as apm

        if apm.available("sam2"):
            small_items: list[tuple[str, tuple[int, int, int, int]]] = []
            ordered: list[str] = []
            xyxy_list: list[tuple[int, int, int, int]] = []
            for name, raw_boxes in boxes.items():
                for box in _box_list(raw_boxes):
                    y1, x1, y2, x2 = box
                    px1 = max(0, min(w - 2, int(round(x1 * w))))
                    py1 = max(0, min(h - 2, int(round(y1 * h))))
                    px2 = max(px1 + 1, min(w - 1, int(round(x2 * w))))
                    py2 = max(py1 + 1, min(h - 1, int(round(y2 * h))))
                    px_box = (px1, py1, px2, py2)
                    if apm._should_crop_refine(h, w, px_box):
                        small_items.append((name, px_box))
                    else:
                        ordered.append(name)
                        xyxy_list.append(px_box)
            for name, px_box in small_items:
                crop_m = apm._sam2_crop_refine_box(rgb, px_box)
                if crop_m is not None and crop_m.any():
                    refined[name] = (refined[name] | crop_m) if name in refined else crop_m
                else:
                    ordered.append(name)
                    xyxy_list.append(px_box)
            sam_masks = apm.sam2_boxes(rgb, xyxy_list) if xyxy_list else []
            for name, m in zip(ordered, sam_masks):
                arr = np.asarray(m, dtype=bool)
                if arr.any():
                    refined[name] = (refined[name] | arr) if name in refined else arr
    except Exception as exc:
        log.warning("[MOSS VLM Mask] SAM2 refinement skipped: %s", exc)

    # 2. Fallback for any remaining box: intersect with SegFormer/rule mask if present, else rounded box mask.
    existing = base_parts or {}
    for name, raw_boxes in boxes.items():
        if name in refined:
            continue
        base_m = existing.get(name)
        bm = None
        if base_m is not None and np.any(base_m):
            bm = np.asarray(base_m, dtype=bool)
            if bm.shape != (h, w):
                bm = np.asarray(
                    Image.fromarray(bm.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)
                ) > 127
        accumulated = None
        for box in _box_list(raw_boxes):
            box_mask = _box_to_bool_mask(w, h, box)
            candidate = box_mask
            if bm is not None:
                inter = bm & box_mask
                candidate = inter if int(inter.sum()) >= 25 else box_mask
            accumulated = candidate if accumulated is None else (accumulated | candidate)
        if accumulated is not None:
            refined[name] = accumulated
    return refined


def predict_vlm_masks(
    image: Image.Image,
    names: list[str],
    classes: dict[str, str] | None = None,
    *,
    descriptions: dict[str, str] | None = None,
    base_parts: dict[str, np.ndarray] | None = None,
    clip: Any = None,
) -> tuple[dict[str, np.ndarray], str]:
    """Locate requested features with VLM and refine them into boolean pixel masks.

    Returns ``(masks_by_name, source_used)`` where ``source_used`` is
    ``"clip_vlm"``, ``"external_api"``, or ``""`` when no VLM is currently available.
    """
    clean_names = [str(n).strip() for n in (names or ()) if str(n).strip()]
    if not clean_names:
        return {}, ""
    cls_map = dict(classes or {})

    active_clip = clip if detect_clip_vlm(clip) else get_runtime_vlm_clip()
    provider = _vlm_provider()
    order = {
        "clip": ("clip",),
        "external": ("external", "clip"),
        "auto": ("clip", "external"),
    }[provider]
    boxes: dict[str, Any] = {}
    source = ""
    for backend in order:
        if backend == "clip":
            if active_clip is None:
                continue
            try:
                candidate = _locate_with_clip_vlm(active_clip, image, clean_names, cls_map, descriptions=descriptions)
            except Exception as exc:
                log.warning("[MOSS VLM Mask] built-in VLM CLIP localization failed: %s", exc)
                candidate = {}
            if candidate:
                boxes, source = candidate, "clip_vlm"
                break
            continue

        url, model_name, sid = _resolve_external_endpoint()
        if not (url and model_name):
            continue
        try:
            candidate = _locate_with_external_api(image, clean_names, cls_map, url, model_name, sid, descriptions=descriptions)
        except Exception as exc:
            log.warning("[MOSS VLM Mask] external VLM API localization failed: %s", exc)
            candidate = {}
        if candidate:
            boxes, source = candidate, "external_api"
            break

    if not boxes:
        return {}, ""
    return _refine_boxes_to_masks(image, boxes, base_parts=base_parts), source


# ---------------------------------------------------------------------------
# Smart group feature discovery (识别总特征)
# ---------------------------------------------------------------------------

_DISCOVER_VALID_CATEGORIES = frozenset({"脸", "头发", "服装", "帽子", "配饰", "鞋", "背景", "角色"})

_DISCOVER_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    ("脸", "脸", "anime face"),
    ("头发", "头发", "anime hair"),
    ("服装", "服装", "clothing, dress, jacket"),
    ("帽子", "帽子", "hat, hood"),
    ("鞋", "鞋", "shoes, boots"),
    ("发饰", "配饰", "hairpin, ribbon, bow ornament"),
    ("配饰", "配饰", "necklace, earrings, brooch, belt"),
    ("尾巴", "配饰", "animal tail"),
    ("动物耳朵", "配饰", "animal ears, cat ears, fox ears"),
    ("武器", "配饰", "sword, staff, weapon"),
    ("翅膀", "配饰", "wings"),
    ("披风", "服装", "cape, cloak, scarf"),
    ("眼镜", "配饰", "eyeglasses"),
    ("背包", "配饰", "backpack, bag"),
)

_VLM_DISCOVER_SYSTEM_PROMPT = (
    "You are an anime character design analyst for a character-consistency LoRA/KV tool. "
    "Examine ONLY THIS SINGLE reference image and identify the key reusable visual features clearly visible in this specific view. "
    "CRITICAL: Only include 脸 if the character's actual face (eyes/nose/mouth) is clearly visible in this image. "
    "Do NOT include 脸 for back-view or rear-angle images where only the back of the head, hair, or a hat/hood is visible! "
    "Use standard Chinese names when applicable: 脸, 头发, 服装, 帽子, 鞋, 配饰, 发饰, 尾巴, 动物耳朵, 武器, 翅膀, 披风, 眼镜, 背包; "
    "you may also add concise Chinese names (2-6 chars) for highly distinctive items (e.g. 兜帽, 领结, 手套, 腰带). "
    "Only include features clearly visible in this image (1 to 8 features total). "
    "Return ONLY valid JSON with no extra text:\n"
    '{"features": [{"name": "特征名", "category": "脸|头发|服装|帽子|配饰|鞋|背景|角色", '
    '"description": "concise English visual description", "confidence": 0.92, "recommended": true}]}'
)


def _sample_images(images: list[Image.Image], limit: int = 4) -> list[Image.Image]:
    if len(images) <= limit:
        return list(images)
    indices = sorted({int(round(i * (len(images) - 1) / (limit - 1))) for i in range(limit)})
    return [images[idx] for idx in indices]


def _parse_discovered_features_json(text: str) -> list[dict[str, Any]]:
    raw = _extract_json_object(text)
    if not isinstance(raw, dict):
        return []
    items = raw.get("features")
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()[:24]
        if not name or name in seen:
            continue
        seen.add(name)
        cat = str(item.get("category") or "").strip()
        if cat not in _DISCOVER_VALID_CATEGORIES:
            cat = name if name in _DISCOVER_VALID_CATEGORIES else ""
        desc = str(item.get("description") or "").strip()[:160]
        try:
            conf = float(item.get("confidence", 0.85))
        except (TypeError, ValueError):
            conf = 0.85
        conf = max(0.05, min(0.99, conf))
        rec = bool(item.get("recommended", conf >= 0.65))
        out.append({
            "name": name,
            "category": cat,
            "description": desc,
            "confidence": round(conf, 3),
            "recommended": rec,
        })
    return out


def _discover_with_clip_vlm(clip: Any, image: Image.Image) -> list[dict[str, Any]]:
    max_side = _env_int("MOSS_VLM_MAX_SIDE", 768, lo=384, hi=1536)
    img = image.convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(64, int(img.width * scale)), max(64, int(img.height * scale))), Image.Resampling.LANCZOS)
    img_tensor = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).unsqueeze(0)
    prompt = (
        f"<|im_start|>system\n{_VLM_DISCOVER_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\n"
        "List all salient reusable visual features visible on this character in JSON.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    tokens = clip.tokenize(prompt, images=[img_tensor])
    gen = clip.generate(tokens, do_sample=False, max_length=512, temperature=0.0)
    text = _decode_generated_tokens(clip, gen)
    return _parse_discovered_features_json(text)


def _discover_with_external_api(
    image: Image.Image,
    base_url: str,
    model_name: str,
    session_id: str,
) -> list[dict[str, Any]]:
    url = _validate_external_api_url(f"{base_url.rstrip('/')}/chat/completions")
    api_key = resolve_external_api_key("", session_id=session_id)
    img_b64 = _encode_pil_jpeg_b64(image, max_side=_env_int("MOSS_VLM_MAX_SIDE", 768, lo=384, hi=1536))
    payload = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": _VLM_DISCOVER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": "List all salient reusable visual features visible on this character in JSON."},
                ],
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    opener = urllib.request.build_opener(_SafeApiRedirectHandler())
    with opener.open(req, timeout=45.0) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    return _parse_discovered_features_json(str(content or ""))


def _merge_discovered_lists(
    per_image: list[list[dict[str, Any]]],
    *,
    max_features: int = 8,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    hits: dict[str, int] = {}
    for items in per_image:
        for item in items:
            name = item["name"]
            hits[name] = hits.get(name, 0) + 1
            prev = merged.get(name)
            if prev is None:
                merged[name] = dict(item)
            else:
                prev["confidence"] = max(prev["confidence"], item["confidence"])
                if len(item.get("description", "")) > len(prev.get("description", "")):
                    prev["description"] = item["description"]
                if not prev.get("category") and item.get("category"):
                    prev["category"] = item["category"]
                prev["recommended"] = bool(prev["recommended"] or item["recommended"])

    result = []
    for name, item in merged.items():
        n_hits = hits.get(name, 1)
        boosted = min(0.99, item["confidence"] + 0.03 * max(0, n_hits - 1))
        item["confidence"] = round(boosted, 3)
        item["views_detected"] = n_hits
        result.append(item)

    core_order = {"脸": 0, "头发": 1, "服装": 2}
    result.sort(key=lambda x: (
        0 if x["recommended"] else 1,
        core_order.get(x["name"], 99),
        -x["confidence"],
        x["name"],
    ))
    rec_count = 0
    for item in result:
        if item["recommended"]:
            if rec_count < max_features:
                rec_count += 1
            else:
                item["recommended"] = False
    return result


_SENSITIVE_ENSEMBLE_FEATURES = frozenset({"脸", "武器", "翅膀", "眼镜", "背包"})


def _verify_face_with_face_parsing(image: Image.Image) -> bool | None:
    """Use local SegFormer face_parsing model (if installed) to verify whether real eyes/mouth/nose are visible.

    Returns True (face confirmed), False (no facial features -> back view/hood), or None (model unavailable).
    """
    try:
        from . import auto_parts_model as clothes, auto_parts_multi as apm

        root = apm._parts_root() / "face_parsing"
        if not all((root / f).is_file() for f in ("config.json", "model.safetensors", "preprocessor_config.json")):
            return None
        labels = clothes.predict_labels(image.convert("RGB"), str(root), "fast")
        eye_px = int(np.isin(labels, (4, 5)).sum())
        landmark_px = int(np.isin(labels, (2, 4, 5, 6, 7, 10, 11, 12)).sum())
        skin_px = int((labels == 1).sum())
        return bool(eye_px >= 8 or (landmark_px >= 20 and skin_px >= 40))
    except Exception as exc:
        log.warning("[MOSS Discover] face_parsing verification failed: %s", exc)
        return None


def _fuse_model_votes(
    model_results: list[tuple[str, str, list[dict[str, Any]]]],
    *,
    max_features: int = 8,
    face_verified: bool | None = None,
) -> tuple[list[dict[str, Any]], str, str]:
    """Fuse feature discoveries from 1+ models via consensus voting & false-positive filtering."""
    if not model_results:
        return [], "fallback", "基础推荐"
    if len(model_results) == 1 and face_verified is None:
        bid, blabel, items = model_results[0]
        return _merge_discovered_lists([items], max_features=max_features), bid, blabel

    vlm_ran = any(bid in ("vlm_clip", "vlm_external") for bid, _, _ in model_results)
    vlm_names = {
        item["name"]
        for bid, _, items in model_results
        if bid in ("vlm_clip", "vlm_external")
        for item in items
    }
    detector_count = sum(1 for bid, _, _ in model_results if bid in ("grounding_dino", "florence2"))

    merged: dict[str, dict[str, Any]] = {}
    votes: dict[str, list[str]] = {}
    desc_priority: dict[str, int] = {}

    for bid, _blabel, items in model_results:
        is_vlm = bid in ("vlm_clip", "vlm_external")
        prio = 3 if is_vlm else (2 if bid == "florence2" else 1)
        for item in items:
            name = item["name"]
            votes.setdefault(name, [])
            if bid not in votes[name]:
                votes[name].append(bid)
            prev = merged.get(name)
            if prev is None:
                merged[name] = dict(item)
                desc_priority[name] = prio if item.get("description") else 0
            else:
                prev["confidence"] = max(prev["confidence"], item["confidence"])
                if not prev.get("category") and item.get("category"):
                    prev["category"] = item["category"]
                if item.get("description") and (
                    prio > desc_priority.get(name, 0)
                    or (prio == desc_priority.get(name, 0) and len(item["description"]) > len(prev.get("description", "")))
                ):
                    prev["description"] = item["description"]
                    desc_priority[name] = prio
                prev["recommended"] = bool(prev["recommended"] or item["recommended"])

    # If face_parsing confirmed a real visible face (eyes/nose/mouth), ensure 脸 is included even when
    # a hood/hat surrounds the face.
    if face_verified is True:
        votes.setdefault("脸", [])
        if "face_parsing" not in votes["脸"]:
            votes["脸"].append("face_parsing")
        if "脸" not in merged:
            merged["脸"] = {
                "name": "脸",
                "category": "脸",
                "description": "anime face",
                "confidence": 0.90,
                "recommended": True,
            }
        else:
            merged["脸"]["confidence"] = max(merged["脸"]["confidence"], 0.90)
            merged["脸"]["recommended"] = True

    filtered: list[dict[str, Any]] = []
    for name, item in merged.items():
        voters = votes.get(name, [])
        n_votes = len(voters)
        if name == "脸":
            if face_verified is False:
                # Authoritative pixel-level check: no eyes/nose/mouth visible (back view / hood only).
                continue
            if face_verified is None:
                # Fallback when face_parsing is not installed
                if vlm_ran and "脸" not in vlm_names:
                    continue
                if not vlm_ran and detector_count >= 2 and n_votes < 2:
                    continue
        elif not vlm_ran and detector_count >= 2 and name in _SENSITIVE_ENSEMBLE_FEATURES and n_votes < 2:
            continue
        boosted = min(0.99, item["confidence"] + 0.08 * max(0, n_votes - 1))
        item["confidence"] = round(boosted, 3)
        item["sources"] = voters
        item["views_detected"] = 1
        item["recommended"] = bool(n_votes >= 2 or item["recommended"])
        filtered.append(item)

    core_order = {"脸": 0, "头发": 1, "服装": 2}
    filtered.sort(key=lambda x: (
        0 if len(x.get("sources", ())) >= 2 else 1,
        0 if x["recommended"] else 1,
        core_order.get(x["name"], 99),
        -x["confidence"],
        x["name"],
    ))
    rec_count = 0
    for item in filtered:
        if item["recommended"]:
            if rec_count < max_features:
                rec_count += 1
            else:
                item["recommended"] = False

    short_names = {
        "vlm_clip": "内置 VLM",
        "vlm_external": "外部 VLM",
        "grounding_dino": "GroundingDINO",
        "florence2": "Florence-2",
    }
    label_parts = [short_names.get(bid, blabel) for bid, blabel, _ in model_results]
    if face_verified is not None:
        label_parts.append("FaceParsing")
    if len(label_parts) == 1:
        bid, blabel, _ = model_results[0]
        return filtered, bid, blabel
    return filtered, "ensemble", f"混合识别（{' + '.join(label_parts)}）"


def _discover_single_image(
    image: Image.Image,
    *,
    max_features: int = 8,
    active_clip: Any = None,
    external_endpoint: tuple[str, str, str] = ("", "", "default"),
    provider: str = "auto",
) -> tuple[list[dict[str, Any]], str, str]:
    """Discover visible features & visual descriptions for a single image using all available models."""
    limit = max(1, min(8, int(max_features)))
    order = {"clip": ("clip",), "external": ("external", "clip"), "auto": ("clip", "external")}[provider]
    model_results: list[tuple[str, str, list[dict[str, Any]]]] = []

    # 1. VLM (built-in CLIP VLM or external API)
    for backend in order:
        if backend == "clip" and active_clip is not None:
            try:
                found = _discover_with_clip_vlm(active_clip, image)
                if found:
                    model_results.append(("vlm_clip", "内置 VLM 视觉分析", found))
                    break
            except Exception as exc:
                log.warning("[MOSS Discover] built-in VLM failed on image: %s", exc)
        elif backend == "external":
            url, model_name, sid = external_endpoint
            if url and model_name:
                try:
                    found = _discover_with_external_api(image, url, model_name, sid)
                    if found:
                        model_results.append(("vlm_external", f"外部 VLM ({model_name})", found))
                        break
                except Exception as exc:
                    log.warning("[MOSS Discover] external VLM failed on image: %s", exc)

    # 2. Local open-vocabulary detectors (run ALL available: GroundingDINO + Florence-2 for cross-voting!)
    from . import auto_parts_multi as apm

    cand_names = [n for n, _, _ in _DISCOVER_CANDIDATES]
    cand_cats = {n: c for n, c, _ in _DISCOVER_CANDIDATES}
    cand_descs = {n: d for n, _, d in _DISCOVER_CANDIDATES}
    arr = None

    for probe_id, probe_label, probe_fn in (
        ("grounding_dino", "GroundingDINO 视觉探测", apm.grounding_dino_boxes),
        ("florence2", "Florence-2 视觉探测", apm.florence2_boxes),
    ):
        if not apm.available(probe_id):
            continue
        if arr is None:
            arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        h, w = arr.shape[:2]
        area_total = float(max(1, h * w))
        try:
            if probe_id == "grounding_dino":
                boxes = probe_fn(arr, cand_names, threshold=0.28, descriptions=cand_descs)
            else:
                boxes = probe_fn(arr, cand_names, descriptions=cand_descs)
        except TypeError:
            boxes = probe_fn(arr, cand_names)
        except Exception as exc:
            log.warning("[MOSS Discover] %s failed on image: %s", probe_id, exc)
            boxes = []
        hit_items = []
        for name, box in boxes or ():
            x0, y0, x1, y1 = box
            box_area = max(0, x1 - x0) * max(0, y1 - y0)
            ratio = box_area / area_total
            if ratio < 0.0015:
                continue
            conf = min(0.95, 0.72 + min(0.2, ratio * 0.6))
            hit_items.append({
                "name": name,
                "category": cand_cats.get(name, ""),
                "description": cand_descs.get(name, ""),
                "confidence": round(conf, 3),
                "recommended": True,
            })
        if hit_items:
            model_results.append((probe_id, probe_label, hit_items))

    if model_results:
        face_verified = _verify_face_with_face_parsing(image)
        return _fuse_model_votes(model_results, max_features=limit, face_verified=face_verified)

    fallback_features = [
        {"name": "脸", "category": "脸", "description": "human face with eyes and mouth", "confidence": 0.9, "recommended": True, "views_detected": 1},
        {"name": "头发", "category": "头发", "description": "hair", "confidence": 0.9, "recommended": True, "views_detected": 1},
        {"name": "服装", "category": "服装", "description": "outfit, clothing", "confidence": 0.9, "recommended": True, "views_detected": 1},
    ]
    return fallback_features, "fallback", "基础推荐（当前未检测到已加载 VLM / GroundingDINO / Florence-2）"


def discover_per_image_features(
    items: list[tuple[str, Image.Image]],
    *,
    max_features: int = 8,
    clip: Any = None,
) -> dict[str, Any]:
    """Analyze EVERY image individually and return per-image discovered features + descriptions."""
    if not items:
        raise ValueError("没有可分析的参考图。")
    limit = max(1, min(8, int(max_features)))
    active_clip = clip if (clip is not None and detect_clip_vlm(clip)) else get_runtime_vlm_clip()
    provider = _vlm_provider()
    ext_ep = _resolve_external_endpoint()

    per_image: list[dict[str, Any]] = []
    all_batches: list[list[dict[str, Any]]] = []
    used_backend = "fallback"
    used_label = "基础推荐"

    for file_key, img in items:
        feats, bid, blabel = _discover_single_image(
            img,
            max_features=limit,
            active_clip=active_clip,
            external_endpoint=ext_ep,
            provider=provider,
        )
        per_image.append({
            "file": file_key,
            "backend": bid,
            "features": feats,
        })
        if feats:
            all_batches.append(feats)
        if bid != "fallback" or used_backend == "fallback":
            used_backend = bid
            used_label = blabel

    return {
        "backend": used_backend,
        "backend_label": used_label,
        "sampled_count": len(items),
        "per_image": per_image,
        "features": _merge_discovered_lists(all_batches, max_features=limit) if all_batches else [],
    }


def discover_group_features(
    images: list[Image.Image],
    *,
    max_features: int = 8,
    clip: Any = None,
) -> dict[str, Any]:
    """Analyze a group's reference images and propose salient reusable features."""
    if not images:
        raise ValueError("当前分组没有可分析的参考图。")
    sampled = _sample_images(images, limit=4)
    limit = max(1, min(8, int(max_features)))

    # Tier 1: Built-in CLIP VLM or external VLM API
    active_clip = clip if (clip is not None and detect_clip_vlm(clip)) else get_runtime_vlm_clip()
    provider = _vlm_provider()
    order = {"clip": ("clip",), "external": ("external", "clip"), "auto": ("clip", "external")}[provider]

    for backend in order:
        if backend == "clip" and active_clip is not None:
            batches = []
            for img in sampled:
                try:
                    found = _discover_with_clip_vlm(active_clip, img)
                    if found:
                        batches.append(found)
                except Exception as exc:
                    log.warning("[MOSS Discover] built-in VLM failed: %s", exc)
            if batches:
                return {
                    "backend": "vlm_clip",
                    "backend_label": "内置 VLM 视觉分析",
                    "sampled_count": len(sampled),
                    "features": _merge_discovered_lists(batches, max_features=limit),
                }
        elif backend == "external":
            url, model_name, sid = _resolve_external_endpoint()
            if url and model_name:
                batches = []
                for img in sampled:
                    try:
                        found = _discover_with_external_api(img, url, model_name, sid)
                        if found:
                            batches.append(found)
                    except Exception as exc:
                        log.warning("[MOSS Discover] external VLM failed: %s", exc)
                if batches:
                    return {
                        "backend": "vlm_external",
                        "backend_label": f"外部 VLM ({model_name})",
                        "sampled_count": len(sampled),
                        "features": _merge_discovered_lists(batches, max_features=limit),
                    }

    # Tier 2: Local GroundingDINO / Florence-2 open-vocabulary probe
    from . import auto_parts_multi as apm

    cand_names = [n for n, _, _ in _DISCOVER_CANDIDATES]
    cand_cats = {n: c for n, c, _ in _DISCOVER_CANDIDATES}
    cand_descs = {n: d for n, _, d in _DISCOVER_CANDIDATES}

    for probe_id, probe_label, probe_fn in (
        ("grounding_dino", "GroundingDINO 视觉探测", apm.grounding_dino_boxes),
        ("florence2", "Florence-2 视觉探测", apm.florence2_boxes),
    ):
        if not apm.available(probe_id):
            continue
        batches = []
        for img in sampled:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
            h, w = arr.shape[:2]
            area_total = float(max(1, h * w))
            try:
                boxes = probe_fn(arr, cand_names, descriptions=cand_descs)
            except TypeError:
                boxes = probe_fn(arr, cand_names)
            except Exception as exc:
                log.warning("[MOSS Discover] %s failed: %s", probe_id, exc)
                boxes = []
            hit_items = []
            for name, box in boxes or ():
                x0, y0, x1, y1 = box
                box_area = max(0, x1 - x0) * max(0, y1 - y0)
                ratio = box_area / area_total
                if ratio < 0.0015:
                    continue
                conf = min(0.95, 0.72 + min(0.2, ratio * 0.6))
                hit_items.append({
                    "name": name,
                    "category": cand_cats.get(name, ""),
                    "description": cand_descs.get(name, ""),
                    "confidence": round(conf, 3),
                    "recommended": True,
                })
            if hit_items:
                batches.append(hit_items)
        if batches:
            return {
                "backend": probe_id,
                "backend_label": probe_label,
                "sampled_count": len(sampled),
                "features": _merge_discovered_lists(batches, max_features=limit),
            }

    # Tier 3: Safe baseline candidates for manual selection
    fallback_features = [
        {"name": "脸", "category": "脸", "description": "anime face, head", "confidence": 0.9, "recommended": True, "views_detected": len(sampled)},
        {"name": "头发", "category": "头发", "description": "hair", "confidence": 0.9, "recommended": True, "views_detected": len(sampled)},
        {"name": "服装", "category": "服装", "description": "outfit, clothing", "confidence": 0.9, "recommended": True, "views_detected": len(sampled)},
        {"name": "帽子", "category": "帽子", "description": "hat, hood", "confidence": 0.5, "recommended": False, "views_detected": 0},
        {"name": "配饰", "category": "配饰", "description": "accessory, hairpin, ribbon", "confidence": 0.5, "recommended": False, "views_detected": 0},
        {"name": "鞋", "category": "鞋", "description": "shoes, boots", "confidence": 0.5, "recommended": False, "views_detected": 0},
        {"name": "尾巴", "category": "配饰", "description": "animal tail", "confidence": 0.4, "recommended": False, "views_detected": 0},
        {"name": "武器", "category": "配饰", "description": "weapon, prop", "confidence": 0.4, "recommended": False, "views_detected": 0},
    ]
    return {
        "backend": "fallback",
        "backend_label": "基础推荐（当前未检测到已加载 VLM / GroundingDINO / Florence-2）",
        "sampled_count": len(sampled),
        "features": fallback_features,
    }
