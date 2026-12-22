"""Reference cards backend for ComfyUI.

Public API:
    parse_cards(raw: str) -> dict[int, dict]
    file_revisions(cards: dict[int, dict]) -> tuple
    collect_card_sources(cards, images, masks) -> tuple[Source, ...]
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .feature_annotations import MossCharacterSource, Source
from .model_bridge import file_revision
from .reference_slots import _slice_batch
from .reference_layers import parse_layer_fields, decode_layer, effective_mask

MAX_SLOTS = 32
MAX_TRAITS = 8
MIN_TRAITS = 1
WEIGHT_MIN = 0.0
WEIGHT_MAX = 2.0
MASK_MODES = ("auto", "whole", "roi", "file")
FEATURE_MODES = ("paint", "whole", "auto")
MAX_PAINT_CHARS = 12_000_000


# ---------------------------------------------------------------------------
# helpers (pure python, no Comfy imports)
# ---------------------------------------------------------------------------

def _fail(msg: str) -> None:
    raise ValueError(msg)


def _as_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    _fail(f"{field} must be a bool, got {type(value).__name__}")


def _as_finite_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        _fail(f"{field} must be finite, got {value!r}")
    return f


def _as_str(value: Any, field: str) -> str:
    if not isinstance(value, str):
        _fail(f"{field} must be a string, got {type(value).__name__}")
    return value


def _parse_roi(raw: Any, field: str) -> Optional[List[float]]:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        _fail(f"{field} must be null or a list of 4 numbers")
    vals = [_as_finite_float(v, f"{field}[{i}]") for i, v in enumerate(raw)]
    for i, v in enumerate(vals):
        if v < 0.0 or v > 1.0:
            _fail(f"{field}[{i}] must be within [0, 1], got {v}")
    x0, y0, x1, y1 = vals
    if x1 < x0:
        _fail(f"{field} x1 must be >= x0")
    if y1 < y0:
        _fail(f"{field} y1 must be >= y0")
    if (x1 - x0) <= 0.0 or (y1 - y0) <= 0.0:
        _fail(f"{field} must have positive width and height")
    return vals


def _parse_trait(raw: Any, slot: int, idx: int) -> Dict[str, Any]:
    field = f"cards[{slot}].traits[{idx}]"
    if not isinstance(raw, dict):
        _fail(f"{field} must be an object")
    name = _as_str(raw.get("name", ""), f"{field}.name").strip()
    if not name:
        _fail(f"{field}.name cannot be empty")
    weight = _as_finite_float(raw.get("weight", 1.0), f"{field}.weight")
    if weight < WEIGHT_MIN or weight > WEIGHT_MAX:
        _fail(f"{field}.weight must be within [{WEIGHT_MIN}, {WEIGHT_MAX}], got {weight}")
    crop = _as_bool(raw.get("crop", False), f"{field}.crop")
    mask_mode = _as_str(raw.get("mask_mode", "auto"), f"{field}.mask_mode")
    if mask_mode not in MASK_MODES:
        _fail(f"{field}.mask_mode must be one of {MASK_MODES}, got {mask_mode!r}")
    mask_file = _as_str(raw.get("mask_file", ""), f"{field}.mask_file")
    roi = _parse_roi(raw.get("roi", None), f"{field}.roi")
    return {
        "name": name,
        "weight": weight,
        "crop": crop,
        "mask_mode": mask_mode,
        "mask_file": mask_file,
        "roi": roi,
    }


def _parse_feature(raw: Any, slot: int, idx: int) -> Dict[str, Any]:
    field = f"cards[{slot}].features[{idx}]"
    if not isinstance(raw, dict):
        _fail(f"{field} must be an object")
    name = _as_str(raw.get("name", ""), f"{field}.name").strip()
    if not name:
        _fail(f"{field}.name cannot be empty")
    weight = _as_finite_float(raw.get("weight", 1.0), f"{field}.weight")
    if weight < WEIGHT_MIN or weight > WEIGHT_MAX:
        _fail(f"{field}.weight must be within [{WEIGHT_MIN}, {WEIGHT_MAX}], got {weight}")
    color = _as_str(raw.get("color", ""), f"{field}.color").strip()
    if color and not color.startswith("#"):
        _fail(f"{field}.color must look like #rrggbb")
    mode = _as_str(raw.get("mode", "paint"), f"{field}.mode")
    if mode not in FEATURE_MODES:
        _fail(f"{field}.mode must be one of {FEATURE_MODES}, got {mode!r}")
    category = _as_str(raw.get("category", ""), f"{field}.category").strip()
    if len(category) > 32:
        _fail(f"{field}.category must be at most 32 characters")
    return {"name": name, "weight": weight, "color": color, "mode": mode, "category": category}


def feature_categories(cards: Dict[int, Dict[str, Any]]) -> Dict[str, str]:
    """Map enabled feature display names to their optional recognition class."""
    result: Dict[str, str] = {}
    for card in cards.values():
        for feature in card.get("features") or ():
            category = feature.get("category", "")
            if category and feature.get("weight", 0) > 0:
                result.setdefault(feature["name"], category)
    return result


def _paint_indices(raw: str) -> Any:
    """Decode the painted mask image; pixel value k means feature k (0 = background)."""
    import numpy as np
    from PIL import Image

    text = raw.strip()
    if text.startswith("data:"):
        text = text.split(",", 1)[-1]
    data = base64.b64decode(text, validate=False)
    image = Image.open(io.BytesIO(data)).convert("L")
    return np.asarray(image)


def paint_masks(raw: str, height: int, width: int, count: int) -> List[Any]:
    import numpy as np
    from PIL import Image

    indices = _paint_indices(raw)
    if indices.shape != (height, width):
        indices = np.asarray(Image.fromarray(indices).resize((width, height), Image.Resampling.NEAREST))
    return [np.equal(indices, index + 1) for index in range(count)]


def _parse_card(raw: Any, seen_slots: set) -> Tuple[int, Dict[str, Any]]:
    if not isinstance(raw, dict):
        _fail("each card must be an object")
    slot_raw = raw.get("slot", None)
    if isinstance(slot_raw, bool) or not isinstance(slot_raw, int):
        _fail(f"card slot must be an int, got {type(slot_raw).__name__}")
    slot = int(slot_raw)
    if slot < 0 or slot >= MAX_SLOTS:
        _fail(f"card slot must be within [0, {MAX_SLOTS - 1}], got {slot}")
    if slot in seen_slots:
        _fail(f"duplicate card slot {slot}")
    seen_slots.add(slot)

    file = _as_str(raw.get("file", ""), f"cards[{slot}].file")
    enabled = _as_bool(raw.get("enabled", True), f"cards[{slot}].enabled")
    group = _as_str(raw.get("group", ""), f"cards[{slot}].group").strip()
    if len(group) > 32:
        _fail(f"参考图 {slot + 1} 的分组名称不能超过 32 个字符。")
    token_budget = raw.get("token_budget", 0)
    token_budget = int(token_budget) if isinstance(token_budget, (int, float)) and not isinstance(token_budget, bool) else 0
    selection = raw.get("subject_selection")
    subject_fields = {}
    if selection is not None:
        if not isinstance(selection, dict) or set(selection) not in ({"box"}, {"mask"}):
            _fail(f"参考图 {slot + 1} 的主体选区无效。")
        if "box" in selection:
            box = _parse_roi(selection["box"], f"cards[{slot}].subject_selection.box")
            if box is None:
                _fail(f"参考图 {slot + 1} 的主体选区为空。")
            subject_fields["subject_selection"] = {"box": box}
        else:
            mask = _as_str(selection["mask"], f"cards[{slot}].subject_selection.mask")
            if not mask or len(mask) > MAX_PAINT_CHARS:
                _fail(f"参考图 {slot + 1} 的主体蒙版为空或过大。")
            subject_fields["subject_selection"] = {"mask": mask}

    features_raw = raw.get("features", None)
    if features_raw is not None:
        if not isinstance(features_raw, (list, tuple)):
            _fail(f"cards[{slot}].features must be a list")
        if len(features_raw) > MAX_TRAITS:
            _fail(f"cards[{slot}].features must have at most {MAX_TRAITS} entries, got {len(features_raw)}")
        features = [_parse_feature(item, slot, i) for i, item in enumerate(features_raw)]
        paint = _as_str(raw.get("paint", ""), f"cards[{slot}].paint")
        if len(paint) > MAX_PAINT_CHARS:
            _fail(f"cards[{slot}].paint is too large")
        layers, features = parse_layer_fields(raw, features, MAX_PAINT_CHARS)
        return slot, {
            "slot": slot,
            "file": file,
            "enabled": enabled,
            "group": group,
            "features": features,
            "paint": paint,
            **({"layers": layers} if layers is not None else {}),
            "token_budget": token_budget,
            "traits": [],
            **subject_fields,
        }

    traits_raw = raw.get("traits", None)
    if not isinstance(traits_raw, (list, tuple)):
        _fail(f"cards[{slot}].traits must be a list")
    if len(traits_raw) < MIN_TRAITS or len(traits_raw) > MAX_TRAITS:
        _fail(
            f"cards[{slot}].traits must have between {MIN_TRAITS} and "
            f"{MAX_TRAITS} entries, got {len(traits_raw)}"
        )
    traits = [_parse_trait(t, slot, i) for i, t in enumerate(traits_raw)]

    return slot, {
        "slot": slot,
        "file": file,
        "enabled": enabled,
        "group": group,
        "features": [],
        "paint": "",
        "token_budget": token_budget,
        "traits": traits,
        **subject_fields,
    }


def parse_cards(raw: str) -> Dict[int, Dict[str, Any]]:
    """Parse and validate the reference-cards JSON payload.

    Returns a dict keyed by slot. Raises ValueError on any validation error.
    """
    if raw is None:
        _fail("cards payload is None")
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    if not isinstance(raw, str):
        _fail(f"cards payload must be a string, got {type(raw).__name__}")
    text = raw.strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        _fail(f"cards payload is not valid JSON: {exc}")
    if not isinstance(data, list):
        _fail("cards payload must be a JSON array")
    seen: set = set()
    cards: Dict[int, Dict[str, Any]] = {}
    for entry in data:
        slot, card = _parse_card(entry, seen)
        cards[slot] = card
    return cards


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def _input_path(relative: str) -> Path:
    import folder_paths

    root = Path(folder_paths.get_input_directory()).resolve()
    name = Path(relative)
    if name.drive or name.is_absolute() or name.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"请选择 ComfyUI 输入目录中的图片：{relative}")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"找不到参考图片，或路径超出 ComfyUI 输入目录：{relative}")
    return path


def file_revisions(cards: dict[int, dict]) -> tuple:
    paths = set()
    for card in cards.values():
        if not card["enabled"]:
            continue
        if card["file"]:
            paths.add(card["file"])
        for trait in card["traits"]:
            if trait["weight"] and trait["mask_mode"] == "file" and trait["mask_file"]:
                paths.add(trait["mask_file"])
    return tuple((path, file_revision(_input_path(path))) for path in sorted(paths))


def _roi_mask(height: int, width: int, roi: list[float]) -> torch.Tensor:
    x0, y0, x1, y1 = roi
    left, right = math.floor(x0 * width), math.ceil(x1 * width)
    top, bottom = math.floor(y0 * height), math.ceil(y1 * height)
    mask = torch.zeros((height, width), dtype=torch.float32)
    mask[top:bottom, left:right] = 1.0
    return mask


def _subject_mask(selection, height, width, slot):
    if "box" in selection:
        return _roi_mask(height, width, selection["box"])
    pixels = decode_layer(selection["mask"], height, width, MAX_PAINT_CHARS)
    if not pixels.any():
        _fail(f"参考图 {slot + 1} 的主体蒙版为空，请重新框选或识别。")
    return torch.from_numpy(pixels.astype("float32"))


def collect_card_sources(cards: dict[int, dict], images=None, masks=None, *, subject_only=False) -> tuple[Source, ...]:
    from nodes import LoadImage, LoadImageMask
    from .project_mode import SUBJECT

    source_node = MossCharacterSource()
    sources = []
    if subject_only:
        linked_slots = {int(key[6:]) for key in images or {} if key.startswith("image_") and key[6:].isdigit()}
        cards = {**{slot: {"enabled": True, "file": "", "traits": ()} for slot in linked_slots}, **cards}
    for slot, card in sorted(cards.items()):
        features = [item for item in card.get("features") or () if item["weight"] > 0]
        traits = [trait for trait in card["traits"] if trait["weight"] > 0]
        if not card["enabled"] or not (subject_only or features or traits):
            continue
        image = (images or {}).get(f"image_{slot}")
        if image is None and card["file"]:
            image, _ = LoadImage().load_image(str(_input_path(card["file"])))
        if image is None:
            continue
        if not torch.is_tensor(image) or image.ndim != 4 or image.shape[0] == 0:
            raise ValueError(f"参考图 {slot + 1} 需要 IMAGE 数据。")
        if subject_only:
            mask = (masks or {}).get(f"mask_{slot}")
            selection = card.get("subject_selection")
            picked = _subject_mask(selection, *map(int, image.shape[1:3]), slot) if selection else None
            for index, frame in enumerate(image):
                if picked is not None:
                    neutral = torch.where(picked.to(frame.device)[..., None] > 0, frame, 1.0)
                    sources.extend(source_node.add(neutral[None], SUBJECT, 1.0, True, False, mask=picked)[0])
                else:
                    batch_mask = _slice_batch(mask, index, len(image), f"参考图 {slot + 1} 的主体遮罩")
                    sources.extend(source_node.add(frame[None], SUBJECT, 1.0, False, False, mask=batch_mask)[0])
            continue
        if features:
            height, width = map(int, image.shape[1:3])
            names = {item["name"] for item in features if item["mode"] != "whole"}
            names.update(name for item in features for name in item.get("subtract", ()))
            layers = card.get("layers")
            if layers is not None:
                raw_masks = {name: decode_layer(layers[name], height, width, MAX_PAINT_CHARS)
                             for name in names if layers.get(name)}
            elif names and card.get("paint"):
                painted = paint_masks(card["paint"], height, width, len(card["features"]))
                raw_masks = {item["name"]: pixels for item, pixels in zip(card["features"], painted)
                             if item["name"] in names}
            else:
                raw_masks = {}
            for feature in features:
                pixels = effective_mask(feature, raw_masks, height, width)
                if pixels is None:
                    mask = None
                elif not pixels.any():
                    raise ValueError(f"参考图 {slot + 1} 的「{feature['name']}」没有有效选区，请检查图层和扣除设置。")
                else:
                    mask = torch.from_numpy(pixels.astype("float32"))
                for frame in image:
                    sources.extend(source_node.add(frame[None], feature["name"], feature["weight"],
                                                   False, False, mask=mask)[0])
            continue
        for trait in traits:
            selection = trait["mask_mode"]
            mask = None
            if selection == "auto":
                mask = (masks or {}).get(f"mask_{slot}")
            elif selection == "roi":
                if trait["roi"] is None:
                    raise ValueError(f"请先为参考图 {slot + 1} 的「{trait['name']}」画选区。")
                mask = _roi_mask(*image.shape[1:3], trait["roi"])
            elif selection == "file":
                if not trait["mask_file"]:
                    raise ValueError(f"请先为参考图 {slot + 1} 的「{trait['name']}」选择遮罩文件。")
                mask, = LoadImageMask().load_image_mask(str(_input_path(trait["mask_file"])), "red")
            for index, frame in enumerate(image):
                batch_mask = _slice_batch(mask, index, len(image), f"参考图 {slot + 1} 的遮罩")
                sources.extend(source_node.add(frame[None], trait["name"], trait["weight"],
                                               trait["crop"], False, mask=batch_mask)[0])
    return tuple(sources)
