from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import RLock

from .unified_presets import NEW_PRESET

FEATURE_PROMPTS_FILE = "feature_prompts.json"
MAX_PROMPT_CHARS = 2000
_PROMPTS_LOCK = RLock()


def _prompts_path(directory: Path) -> Path:
    return Path(directory) / FEATURE_PROMPTS_FILE


def _read_map(directory: Path) -> dict:
    path = _prompts_path(directory)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_map(directory: Path, data: dict) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = _prompts_path(directory)
    fd, tmp_name = tempfile.mkstemp(prefix=".feature_prompts.", suffix=".tmp", dir=str(directory))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def normalize_prompts(prompts) -> dict[str, str]:
    if not isinstance(prompts, dict):
        raise ValueError("特征提示词必须是按特征名分组的对象。")
    result: dict[str, str] = {}
    for raw_name, raw_text in prompts.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("特征提示词的名称必须是非空文字。")
        if not isinstance(raw_text, str):
            raise ValueError(f"特征「{raw_name}」的提示词必须是文字。")
        text = raw_text.strip()
        if not text:
            continue
        if len(text) > MAX_PROMPT_CHARS:
            raise ValueError(f"特征「{raw_name}」的提示词过长（最多 {MAX_PROMPT_CHARS} 个字符）。")
        result[raw_name.strip()] = text
    return result


def load_preset_prompts(directory: Path, preset: str) -> dict[str, str]:
    if not preset:
        return {}
    with _PROMPTS_LOCK:
        entry = _read_map(directory).get(preset)
    if not isinstance(entry, dict):
        return {}
    return {
        name.strip(): text.strip()
        for name, text in entry.items()
        if isinstance(name, str) and name.strip() and isinstance(text, str) and text.strip()
    }


def save_preset_prompts(directory: Path, preset: str, prompts) -> dict[str, str]:
    preset = str(preset or "").strip()
    if not preset or preset == NEW_PRESET:
        raise ValueError("请先选择已有预设。")
    if not preset.endswith(".safetensors"):
        raise ValueError("请选择已有的角色预设。")
    cleaned = normalize_prompts(prompts)
    with _PROMPTS_LOCK:
        data = _read_map(directory)
        if cleaned:
            data[preset] = cleaned
        else:
            data.pop(preset, None)
        _write_map(directory, data)
    return cleaned


def fill_preset_prompts(directory: Path, preset: str, prompts) -> dict[str, str]:
    """Fill missing feature descriptions without replacing user-edited text."""
    with _PROMPTS_LOCK:
        current = load_preset_prompts(directory, preset)
        extra = {name: text for name, text in normalize_prompts(prompts).items() if name not in current}
        if extra:
            save_preset_prompts(directory, preset, {**current, **extra})
        return extra


def rename_preset_prompts(directory: Path, old: str, new: str) -> None:
    if not old or not new or old == new:
        return
    with _PROMPTS_LOCK:
        data = _read_map(directory)
        if old in data:
            data[new] = data.pop(old)
            _write_map(directory, data)


def delete_preset_prompts(directory: Path, preset: str) -> None:
    with _PROMPTS_LOCK:
        data = _read_map(directory)
        if preset in data:
            data.pop(preset, None)
            _write_map(directory, data)


def parse_inline_prompts(raw, preset: str) -> dict[str, str] | None:
    """Return prompts stored in the node's hidden widget, or None when it has no entry."""
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"特征提示词数据不是有效的 JSON：{exc}") from exc
    else:
        value = raw
    if not isinstance(value, dict):
        raise ValueError("特征提示词数据必须是按预设名分组的对象。")
    if preset not in value or value[preset] is None:
        return None
    return normalize_prompts(value[preset])


def resolve_prompts(directory: Path, preset: str, inline_raw) -> dict[str, str]:
    inline = parse_inline_prompts(inline_raw, preset)
    if inline is not None:
        return inline
    return load_preset_prompts(directory, preset)


def merge_positive_prompt(base: str, prompts: dict[str, str], sources, controls) -> str:
    parts: list[str] = []
    text = base.strip() if isinstance(base, str) else ""
    if text:
        parts.append(text)
    strengths = {control.name: control.strength for control in controls}
    seen: set[str] = set()
    for source in sources:
        name = source.name
        if name in seen:
            continue
        seen.add(name)
        if strengths.get(name, 1.0) <= 0:
            continue
        extra = prompts.get(name, "")
        if isinstance(extra, str) and extra.strip():
            parts.append(extra.strip())
    return ", ".join(parts)
