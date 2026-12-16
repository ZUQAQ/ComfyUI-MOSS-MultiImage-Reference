import json
import re
import math
import torch

from .feature_annotations import Control, MossCharacterSource, MossCharacterControl


_SLOT_KEYS = {"name", "weight", "crop", "invert_mask", "mask"}
_CONTROL_KEYS = {"strength", "mask"}
_IMAGE_RE = re.compile(r"^image_(\d+)$")
_MASK_RE = re.compile(r"^mask_(\d+)$")
_TARGET_RE = re.compile(r"^target_(\d+)$")


def _parse_json(settings):
    if settings is None:
        return {}
    if isinstance(settings, str):
        text = settings.strip()
        if not text:
            return {}
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid settings JSON: {exc}") from exc
    else:
        value = settings
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("settings must be a JSON object")
    return value


def _clean_dict(mapping):
    if not mapping:
        return {}
    return {k: v for k, v in mapping.items() if v is not None}


def _index_map(mapping, pattern, label):
    result = {}
    for key in _clean_dict(mapping):
        match = pattern.fullmatch(key)
        if not match:
            raise ValueError(f"unknown {label} key: {key!r}")
        result[match.group(1)] = key
    return result


def _as_bool(value, field):
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field} must be a boolean")


def _as_number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(float(value)):
        raise ValueError(f"{field} must be finite")
    return float(value)


def _as_name(value, field):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _slice_batch(value, index, length, label):
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise ValueError(f"{label} must be a tensor")
    if value.ndim == 2:
        return value
    if value.ndim != 3:
        raise ValueError(f"{label} must be [H,W] or [B,H,W]")
    if value.shape[0] == 1:
        return value[0:1]
    if value.shape[0] == length:
        return value[index:index + 1]
    raise ValueError(
        f"{label} batch length {value.shape[0]} incompatible with image batch {length}"
    )


def _resolve_mask(mask_value, mask_index, masks, field):
    if mask_value is None:
        return None
    if not isinstance(mask_value, str):
        raise ValueError(f"{field} must be a string or null")
    match = _MASK_RE.fullmatch(mask_value)
    if not match:
        raise ValueError(f"{field} must reference a mask_N key, got {mask_value!r}")
    number = match.group(1)
    if number not in mask_index:
        raise ValueError(f"{field} references unconnected mask {mask_value!r}")
    return masks[mask_index[number]]


def _normalize_entries(value, field):
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        if not value:
            raise ValueError(f"{field} must not be an empty list")
        for item in value:
            if not isinstance(item, dict):
                raise ValueError(f"{field} entries must be objects")
        return value
    raise ValueError(f"{field} must be an object or list of objects")


def _build_source_entry(entry, field, default_name, default_mask):
    unknown = set(entry) - _SLOT_KEYS
    if unknown:
        raise ValueError(f"{field} has unknown fields: {sorted(unknown)}")
    name = _as_name(entry.get("name", default_name), f"{field}.name")
    weight = _as_number(entry.get("weight", 1), f"{field}.weight")
    crop = _as_bool(entry.get("crop", False), f"{field}.crop")
    invert_mask = _as_bool(entry.get("invert_mask", False), f"{field}.invert_mask")
    mask_value = entry["mask"] if "mask" in entry else default_mask
    return name, weight, crop, invert_mask, mask_value


def collect_slots(images, masks, settings):
    images = _clean_dict(images)
    masks = _clean_dict(masks)
    config = _parse_json(settings)

    image_index = _index_map(images, _IMAGE_RE, "image")
    mask_index = _index_map(masks, _MASK_RE, "mask")

    for key in config:
        if not _IMAGE_RE.fullmatch(key):
            raise ValueError(f"invalid image slot in settings: {key!r}")

    builder = MossCharacterSource()
    results = []

    for number in sorted(image_index, key=int):
        image_key = image_index[number]
        image_tensor = images[image_key]
        if not torch.is_tensor(image_tensor) or image_tensor.ndim != 4:
            raise ValueError(f"{image_key} must be an IMAGE tensor [B,H,W,C]")
        batch_len = image_tensor.shape[0]
        if batch_len < 1:
            raise ValueError(f"{image_key} has empty batch")

        default_mask_key = mask_index.get(number)
        default_mask = default_mask_key
        default_name = "角色"

        if image_key in config:
            entries = _normalize_entries(config[image_key], image_key)
        else:
            entries = [{}]

        for entry_index, entry in enumerate(entries):
            field = f"{image_key}[{entry_index}]"
            name, weight, crop, invert_mask, mask_value = _build_source_entry(
                entry, field, default_name, default_mask
            )
            mask_tensor = _resolve_mask(mask_value, mask_index, masks, f"{field}.mask")

            for i in range(batch_len):
                image_slice = image_tensor[i:i + 1]
                mask_slice = _slice_batch(mask_tensor, i, batch_len, f"{field}.mask")
                results.append(
                    builder.add(
                        image_slice,
                        name,
                        weight,
                        crop,
                        invert_mask,
                        mask=mask_slice,
                    )[0][0]
                )

    return tuple(results)


def apply_preset_strengths(settings: str, preset: str, sources, controls: tuple[Control, ...]):
    by_preset = _parse_json(settings)
    current = by_preset.get(preset, {})
    if not isinstance(current, dict):
        raise ValueError("预设强度设置必须按预设名和特征名分组。")
    merged = {control.name: control for control in controls}
    for name in dict.fromkeys(source.name for source in sources):
        if name not in current:
            continue
        strength = _as_number(current[name], f"{name} strength")
        if not 0 <= strength <= 2:
            raise ValueError(f"特征「{name}」的强度必须在 0–2 之间。")
        old = merged.get(name)
        merged[name] = Control(name, strength, old.mask if old is not None else None)
    return tuple(merged.values())


def collect_controls(settings, masks):
    masks = _clean_dict(masks)
    config = _parse_json(settings)
    mask_index = _index_map(masks, _TARGET_RE, "target mask")

    builder = MossCharacterControl()
    results = []

    for feature, value in config.items():
        field = f"controls[{feature!r}]"
        if isinstance(value, dict):
            unknown = set(value) - _CONTROL_KEYS
            if unknown:
                raise ValueError(f"{field} has unknown fields: {sorted(unknown)}")
            strength = _as_number(value.get("strength", 1), f"{field}.strength")
            mask_value = value.get("mask")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field} must be a number or object")
        else:
            strength = _as_number(value, f"{field}.strength")
            mask_value = None

        if mask_value is not None:
            if not isinstance(mask_value, str):
                raise ValueError(f"{field}.mask must be a string or null")
            match = _TARGET_RE.fullmatch(mask_value)
            if not match:
                raise ValueError(
                    f"{field}.mask must reference a target_N key, got {mask_value!r}"
                )
            number = match.group(1)
            if number not in mask_index:
                raise ValueError(f"{field}.mask references unconnected mask {mask_value!r}")
            mask_tensor = masks[mask_index[number]]
            mask_arg = _slice_batch(mask_tensor, 0, 1, f"{field}.mask")
        else:
            mask_arg = None

        results.append(builder.add(feature, strength, mask=mask_arg)[0][0])

    return tuple(results)
