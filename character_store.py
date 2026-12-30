"""Character folder storage, per-feature KV files, and JSON preset configurations.

Directory layout inside ``models/moss_character_presets/``:
    characters/
        <character_name>/
            character.json                  # character metadata & per-feature prompts
            features/
                <feature_name>.safetensors  # single-feature KV (schema v1 or v2)
    shared_features/
        prompts.json                        # shared feature prompts
        <feature_name>.safetensors          # shared single-feature KV
    presets/
        <config_name>.json                  # pure JSON preset config (NO KV weights)
    *.safetensors                           # legacy monolithic presets (read-only compatible)
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import RLock
from typing import Any

import torch

from .feature_prompts import load_preset_prompts
from .kv_distill import (
    DISTILL_LABELS,
    backup_path,
    delete_feature_backup,
    distill_feature_file,
    has_backup,
    restore_feature_backup,
)
from .model_bridge import check_identity, file_revision
from .preset_io import CharacterPreset, CompositeDiskKV, FeatureSource, load_preset, save_preset
from .preset_summary import summarize_preset

PRESET_CONFIG_SCHEMA = "moss-preset-config/1"
FEATURE_GROUPS_FILE = "feature_groups.json"
FEATURE_GROUPS_SCHEMA = "moss-feature-groups/1"
CHARACTER_META_SCHEMA = "moss-character/1"

CHARACTERS_DIR = "characters"
SHARED_FEATURES_DIR = "shared_features"
PRESETS_DIR = "presets"
FEATURES_SUBDIR = "features"
CHARACTER_META_FILE = "character.json"
SHARED_PROMPTS_FILE = "prompts.json"

_STORE_LOCK = RLock()
_FORBIDDEN_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_COMPAT_CORE_KEYS = ("checkpoint_sha256", "adapter_sha256", "inference_dtype")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_name(raw: Any, label: str = "名称", *, max_len: int = 64) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{label}必须是文字。")
    name = raw.strip()
    if not name:
        raise ValueError(f"{label}不能为空。")
    if len(name) > max_len:
        raise ValueError(f"{label}不能超过 {max_len} 个字符。")
    if name in (".", "..") or name.endswith(".") or _FORBIDDEN_CHARS.search(name):
        raise ValueError(f"{label}包含非法字符：{name!r}")
    if name.split(".")[0].upper() in _WINDOWS_RESERVED:
        raise ValueError(f"{label}不能使用系统保留名：{name!r}")
    return name


def _safe_child(root: Path, *parts: str) -> Path:
    root_res = root.resolve()
    target = (root_res.joinpath(*parts)).resolve()
    if not target.is_relative_to(root_res):
        raise ValueError("路径超出预设目录范围。")
    return target


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def character_dir(preset_dir: Path, character: str) -> Path:
    cname = validate_name(character, "角色名称")
    return _safe_child(Path(preset_dir) / CHARACTERS_DIR, cname)


def feature_file_path(preset_dir: Path, character: str, feature: str) -> Path:
    fname = validate_name(feature, "特征名称")
    if character:
        cdir = character_dir(preset_dir, character)
        return _safe_child(cdir / FEATURES_SUBDIR, f"{fname}.safetensors")
    return _safe_child(Path(preset_dir) / SHARED_FEATURES_DIR, f"{fname}.safetensors")


def preset_config_path(preset_dir: Path, name: str) -> Path:
    pname = validate_name(name, "预设配置名称")
    return _safe_child(Path(preset_dir) / PRESETS_DIR, f"{pname}.json")


def _read_character_meta(cdir: Path) -> dict[str, Any]:
    meta = _read_json(cdir / CHARACTER_META_FILE, {})
    if not isinstance(meta, dict):
        meta = {}
    prompts = meta.get("prompts") if isinstance(meta.get("prompts"), dict) else {}
    return {
        "schema": CHARACTER_META_SCHEMA,
        "name": str(meta.get("name") or cdir.name),
        "notes": str(meta.get("notes") or ""),
        "prompts": {
            str(k).strip(): str(v).strip()
            for k, v in prompts.items()
            if isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip()
        },
        "created_at": str(meta.get("created_at") or _now_iso()),
        "updated_at": str(meta.get("updated_at") or _now_iso()),
    }


def _read_shared_prompts(preset_dir: Path) -> dict[str, str]:
    raw = _read_json(Path(preset_dir) / SHARED_FEATURES_DIR / SHARED_PROMPTS_FILE, {})
    if not isinstance(raw, dict):
        return {}
    return {
        str(k).strip(): str(v).strip()
        for k, v in raw.items()
        if isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip()
    }


def _save_feature_prompt(preset_dir: Path, character: str, feature: str, prompt: str) -> None:
    text = (prompt or "").strip()
    if character:
        cdir = character_dir(preset_dir, character)
        meta = _read_character_meta(cdir)
        if text:
            meta["prompts"][feature] = text
        else:
            meta["prompts"].pop(feature, None)
        meta["updated_at"] = _now_iso()
        _write_json_atomic(cdir / CHARACTER_META_FILE, meta)
    else:
        prompts = _read_shared_prompts(preset_dir)
        if text:
            prompts[feature] = text
        else:
            prompts.pop(feature, None)
        _write_json_atomic(Path(preset_dir) / SHARED_FEATURES_DIR / SHARED_PROMPTS_FILE, prompts)


def create_character(preset_dir: Path, name: str, notes: str = "") -> dict[str, Any]:
    cname = validate_name(name, "角色名称")
    with _STORE_LOCK:
        cdir = character_dir(preset_dir, cname)
        (cdir / FEATURES_SUBDIR).mkdir(parents=True, exist_ok=True)
        meta = _read_character_meta(cdir)
        meta["name"] = cname
        if notes:
            meta["notes"] = str(notes).strip()
        meta["updated_at"] = _now_iso()
        _write_json_atomic(cdir / CHARACTER_META_FILE, meta)
        return meta


def rename_character(preset_dir: Path, old_name: str, new_name: str) -> dict[str, Any]:
    old_c = validate_name(old_name, "原角色名称")
    new_c = validate_name(new_name, "新角色名称")
    with _STORE_LOCK:
        old_dir = character_dir(preset_dir, old_c)
        new_dir = character_dir(preset_dir, new_c)
        if not old_dir.is_dir():
            raise FileNotFoundError(f"角色「{old_c}」不存在。")
        if old_dir == new_dir:
            return _read_character_meta(old_dir)
        if new_dir.exists():
            raise FileExistsError(f"角色「{new_c}」已存在。")
        old_dir.rename(new_dir)
        meta = _read_character_meta(new_dir)
        meta["name"] = new_c
        meta["updated_at"] = _now_iso()
        _write_json_atomic(new_dir / CHARACTER_META_FILE, meta)
        # Update references inside preset config JSONs so existing configs keep working.
        pdir = Path(preset_dir) / PRESETS_DIR
        if pdir.is_dir():
            for cfg_file in sorted(pdir.glob("*.json")):
                raw = _read_json(cfg_file, None)
                if not isinstance(raw, dict) or raw.get("schema") != PRESET_CONFIG_SCHEMA:
                    continue
                changed = False
                for item in raw.get("items") or ():
                    if isinstance(item, dict) and item.get("character") == old_c:
                        item["character"] = new_c
                        changed = True
                if isinstance(raw.get("characters"), list):
                    updated_chars = [new_c if c == old_c else c for c in raw["characters"]]
                    if updated_chars != raw["characters"]:
                        raw["characters"] = list(dict.fromkeys(updated_chars))
                        changed = True
                if changed:
                    raw["updated_at"] = _now_iso()
                    _write_json_atomic(cfg_file, raw)
        # Migrate feature group memberships when renaming a character.
        gstore = _read_feature_groups_store(preset_dir)
        g_changed = False
        old_prefix = f"{old_c}/"
        for g in gstore["groups"]:
            updated = [f"{new_c}/{m[len(old_prefix):]}" if m.startswith(old_prefix) else m for m in g["members"]]
            if updated != g["members"]:
                g["members"] = list(dict.fromkeys(updated))
                g_changed = True
        if g_changed:
            _write_feature_groups_store(preset_dir, gstore)
        return meta


def delete_character(preset_dir: Path, name: str) -> dict[str, Any]:
    cname = validate_name(name, "角色名称")
    with _STORE_LOCK:
        cdir = character_dir(preset_dir, cname)
        if not cdir.is_dir():
            raise FileNotFoundError(f"角色「{cname}」不存在。")
        shutil.rmtree(cdir)
        gstore = _read_feature_groups_store(preset_dir)
        prefix = f"{cname}/"
        g_changed = False
        for g in gstore["groups"]:
            kept = [m for m in g["members"] if not m.startswith(prefix)]
            if len(kept) != len(g["members"]):
                g["members"] = kept
                g_changed = True
        if g_changed:
            _write_feature_groups_store(preset_dir, gstore)
        return {"deleted": cname}


def inspect_feature_file(
    path: Path,
    *,
    character: str,
    feature: str,
    prompt: str = "",
) -> dict[str, Any]:
    summary = summarize_preset(path)
    bak = backup_path(path)
    compression = summary.get("compression", "none")
    return {
        "id": f"{character}/{feature}" if character else f"@shared/{feature}",
        "character": character,
        "feature": feature,
        "file": path.name,
        "tokens": summary["tokens"],
        "original_tokens": summary.get("original_tokens", summary["tokens"]),
        "sources": summary["sources"],
        "storage_bytes": summary["storage_bytes"],
        "kv_bytes": summary["kv_bytes"],
        "compression": compression,
        "compression_label": DISTILL_LABELS.get(compression, compression),
        "has_backup": bak.is_file(),
        "backup_bytes": bak.stat().st_size if bak.is_file() else 0,
        "checkpoint_name": summary.get("checkpoint_name", ""),
        "adapter_name": summary.get("adapter_name", ""),
        "inference_dtype": summary.get("inference_dtype", ""),
        "compatibility": summary.get("compatibility", {}),
        "prompt": prompt,
    }


def _feature_key(character: str, feature: str) -> str:
    return f"{character}/{feature}" if character else f"@shared/{feature}"


def _normalize_preview_ref(ref: Any) -> str:
    text = str(ref or "").strip().replace("\\", "/")
    if not text or "\x00" in text or ".." in text.split("/"):
        return ""
    if ":" in text:
        kind, _, rel = text.partition(":")
        if kind not in ("input", "output") or not rel.strip():
            return ""
        return f"{kind}:{rel.strip().lstrip('/')}"
    return f"input:{text.lstrip('/')}"


def _feature_groups_path(preset_dir: Path) -> Path:
    return Path(preset_dir) / FEATURE_GROUPS_FILE


def _read_feature_groups_store(preset_dir: Path) -> dict[str, Any]:
    raw = _read_json(_feature_groups_path(preset_dir), None)
    groups: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    if isinstance(raw, dict):
        for entry in raw.get("groups") or ():
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            if not name or name in by_name:
                continue
            previews: list[str] = []
            for p in entry.get("previews") or ():
                norm = _normalize_preview_ref(p)
                if norm and norm not in previews:
                    previews.append(norm)
            members: list[str] = []
            for m in entry.get("members") or ():
                key = str(m or "").strip()
                if key and key not in members:
                    members.append(key)
            active = entry.get("active_preview", 0)
            try:
                active_idx = int(active)
            except (TypeError, ValueError):
                active_idx = 0
            active_idx = (active_idx % len(previews)) if previews else 0
            rec = {
                "name": name,
                "previews": previews,
                "active_preview": active_idx,
                "members": members,
            }
            by_name[name] = rec
            groups.append(rec)

    # Migrate legacy 1-to-1 `assignments` seamlessly into many-to-many `members`.
    if isinstance(raw, dict) and isinstance(raw.get("assignments"), dict):
        for k, v in raw["assignments"].items():
            key = str(k or "").strip()
            gname = str(v or "").strip()
            if not key or not gname:
                continue
            target = by_name.get(gname)
            if target is None:
                target = {"name": gname, "previews": [], "active_preview": 0, "members": []}
                by_name[gname] = target
                groups.append(target)
            if key not in target["members"]:
                target["members"].append(key)

    return {
        "schema": FEATURE_GROUPS_SCHEMA,
        "groups": groups,
    }


def _write_feature_groups_store(preset_dir: Path, store: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "schema": FEATURE_GROUPS_SCHEMA,
        "groups": list(store.get("groups") or ()),
        "updated_at": _now_iso(),
    }
    _write_json_atomic(_feature_groups_path(preset_dir), payload)
    return payload


def _groups_for_feature_key(store: dict[str, Any], fkey: str) -> list[str]:
    return [g["name"] for g in store.get("groups") or () if fkey in (g.get("members") or ())]


def list_feature_groups(preset_dir: Path) -> dict[str, Any]:
    return _read_feature_groups_store(preset_dir)


def create_feature_group(
    preset_dir: Path,
    name: str,
    *,
    previews: list[str] | tuple[str, ...] | None = None,
    allow_existing: bool = False,
) -> dict[str, Any]:
    gname = validate_name(name, "特征分组名称")
    with _STORE_LOCK:
        store = _read_feature_groups_store(preset_dir)
        existing = next((g for g in store["groups"] if g["name"] == gname), None)
        if existing is not None:
            if not allow_existing:
                raise FileExistsError(f"特征分组「{gname}」已存在。")
            target = existing
        else:
            target = {"name": gname, "previews": [], "active_preview": 0, "members": []}
            store["groups"].append(target)
        for p in previews or ():
            norm = _normalize_preview_ref(p)
            if norm and norm not in target["previews"]:
                target["previews"].append(norm)
        _write_feature_groups_store(preset_dir, store)
        return dict(target)


def rename_feature_group(preset_dir: Path, old_name: str, new_name: str) -> dict[str, Any]:
    old_g = validate_name(old_name, "原分组名称")
    new_g = validate_name(new_name, "新分组名称")
    with _STORE_LOCK:
        store = _read_feature_groups_store(preset_dir)
        target = next((g for g in store["groups"] if g["name"] == old_g), None)
        if target is None:
            raise FileNotFoundError(f"特征分组「{old_g}」不存在。")
        if old_g == new_g:
            return dict(target)
        if any(g["name"] == new_g for g in store["groups"]):
            raise FileExistsError(f"特征分组「{new_g}」已存在。")
        target["name"] = new_g
        _write_feature_groups_store(preset_dir, store)
        return dict(target)


def delete_feature_group(preset_dir: Path, name: str) -> dict[str, Any]:
    gname = validate_name(name, "特征分组名称")
    with _STORE_LOCK:
        store = _read_feature_groups_store(preset_dir)
        target = next((g for g in store["groups"] if g["name"] == gname), None)
        if target is None:
            raise FileNotFoundError(f"特征分组「{gname}」不存在。")
        unassigned = len(target.get("members") or ())
        store["groups"] = [g for g in store["groups"] if g["name"] != gname]
        _write_feature_groups_store(preset_dir, store)
        return {"deleted": gname, "unassigned_features": unassigned}


def add_features_to_group(
    preset_dir: Path,
    group_name: str,
    feature_ids: list[str] | tuple[str, ...],
    *,
    previews: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Add one or more reusable feature IDs to a group (features can belong to multiple groups)."""
    gname = validate_name(group_name, "特征分组名称")
    with _STORE_LOCK:
        store = _read_feature_groups_store(preset_dir)
        target = next((g for g in store["groups"] if g["name"] == gname), None)
        if target is None:
            target = {"name": gname, "previews": [], "active_preview": 0, "members": []}
            store["groups"].append(target)
        added = 0
        for raw_id in feature_ids or ():
            fid = str(raw_id or "").strip()
            if fid and fid not in target["members"]:
                target["members"].append(fid)
                added += 1
        for p in previews or ():
            norm = _normalize_preview_ref(p)
            if norm and norm not in target["previews"]:
                target["previews"].append(norm)
        _write_feature_groups_store(preset_dir, store)
        return {"group": dict(target), "added": added}


def remove_feature_from_group(
    preset_dir: Path,
    group_name: str,
    character: str,
    feature: str,
) -> dict[str, Any]:
    """Remove a feature reference from one group without deleting the underlying .safetensors file."""
    gname = validate_name(group_name, "特征分组名称")
    fname = validate_name(feature, "特征名称")
    cname = validate_name(character, "角色名称") if character else ""
    fkey = _feature_key(cname, fname)
    with _STORE_LOCK:
        store = _read_feature_groups_store(preset_dir)
        target = next((g for g in store["groups"] if g["name"] == gname), None)
        if target is None:
            raise FileNotFoundError(f"特征分组「{gname}」不存在。")
        before = len(target["members"])
        target["members"] = [m for m in target["members"] if m != fkey]
        _write_feature_groups_store(preset_dir, store)
        return {"group": gname, "feature_id": fkey, "removed": len(target["members"]) < before}


def assign_feature_group(
    preset_dir: Path,
    character: str,
    feature: str,
    group_name: str,
    *,
    previews: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Add a feature into ``group_name`` (or remove from all groups when ``group_name`` is empty)."""
    fname = validate_name(feature, "特征名称")
    cname = validate_name(character, "角色名称") if character else ""
    clean_group = str(group_name or "").strip()
    fkey = _feature_key(cname, fname)
    if not clean_group:
        with _STORE_LOCK:
            store = _read_feature_groups_store(preset_dir)
            for g in store["groups"]:
                g["members"] = [m for m in g["members"] if m != fkey]
            _write_feature_groups_store(preset_dir, store)
        return {"feature_id": fkey, "group": ""}
    res = add_features_to_group(preset_dir, clean_group, [fkey], previews=previews)
    return {"feature_id": fkey, "group": res["group"]["name"]}


def update_group_preview(
    preset_dir: Path,
    name: str,
    *,
    action: str = "cycle",
    delta: int = 1,
    index: int | None = None,
    preview_ref: str = "",
) -> dict[str, Any]:
    gname = validate_name(name, "特征分组名称")
    with _STORE_LOCK:
        store = _read_feature_groups_store(preset_dir)
        target = next((g for g in store["groups"] if g["name"] == gname), None)
        if target is None:
            raise FileNotFoundError(f"特征分组「{gname}」不存在。")
        previews: list[str] = list(target["previews"])
        active = int(target.get("active_preview", 0))
        if action == "add":
            norm = _normalize_preview_ref(preview_ref)
            if not norm:
                raise ValueError("预览图路径无效。")
            if norm not in previews:
                previews.append(norm)
            active = previews.index(norm)
        elif action == "remove":
            if previews:
                current = active % len(previews)
                if preview_ref:
                    norm = _normalize_preview_ref(preview_ref)
                    if not norm or norm not in previews:
                        raise ValueError("要移除的预览图不存在。")
                    rm_idx = previews.index(norm)
                elif index is not None:
                    rm_idx = int(index) % len(previews)
                else:
                    rm_idx = current
                previews.pop(rm_idx)
                if not previews:
                    active = 0
                elif rm_idx < current:
                    active = current - 1
                elif rm_idx == current:
                    active = min(rm_idx, len(previews) - 1)
                else:
                    active = current
        elif action == "set":
            if previews and index is not None:
                active = int(index) % len(previews)
        elif action == "cycle":
            if previews:
                step = int(delta) if delta else 1
                active = (active + step) % len(previews)
        else:
            raise ValueError(f"不支持的预览图操作：{action}")
        target["previews"] = previews
        target["active_preview"] = active if previews else 0
        _write_feature_groups_store(preset_dir, store)
        return dict(target)


def save_feature_preset(
    preset_dir: Path,
    character: str,
    feature: str,
    feature_preset: CharacterPreset,
    *,
    prompt: str | None = None,
    group: str | None = None,
    previews: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Save a single feature KV to its dedicated .safetensors file."""
    fname = validate_name(feature, "特征名称")
    cname = validate_name(character, "角色名称") if character else ""
    with _STORE_LOCK:
        if cname:
            create_character(preset_dir, cname)
        target = feature_file_path(preset_dir, cname, fname)
        target.parent.mkdir(parents=True, exist_ok=True)
        save_preset(target, feature_preset)
        # Fresh extraction invalidates any older distillation backup.
        bak = backup_path(target)
        if bak.is_file():
            try:
                bak.unlink()
            except OSError:
                pass
        if prompt is not None:
            _save_feature_prompt(preset_dir, cname, fname, prompt)
        if group is not None and str(group).strip():
            assign_feature_group(preset_dir, cname, fname, str(group).strip(), previews=previews)
        fg_list = _groups_for_feature_key(_read_feature_groups_store(preset_dir), _feature_key(cname, fname))
        current_prompt = (
            _read_character_meta(character_dir(preset_dir, cname))["prompts"].get(fname, "")
            if cname
            else _read_shared_prompts(preset_dir).get(fname, "")
        )
        info = inspect_feature_file(target, character=cname, feature=fname, prompt=current_prompt)
        info["groups"] = fg_list
        info["group"] = fg_list[0] if fg_list else ""
        return info


def rename_feature_file(
    preset_dir: Path,
    character: str,
    old_feature: str,
    new_feature: str,
) -> dict[str, Any]:
    """Rename a stored single-feature file, its backup, prompt, and preset config refs."""
    old_f = validate_name(old_feature, "原特征名称")
    new_f = validate_name(new_feature, "新特征名称")
    cname = validate_name(character, "角色名称") if character else ""
    if old_f == new_f:
        target = feature_file_path(preset_dir, cname, old_f)
        if not target.is_file():
            raise FileNotFoundError(f"特征文件不存在：{old_f}")
        return {"character": cname, "old_feature": old_f, "feature": new_f}

    with _STORE_LOCK:
        src = feature_file_path(preset_dir, cname, old_f)
        dst = feature_file_path(preset_dir, cname, new_f)
        if not src.is_file():
            raise FileNotFoundError(f"特征文件不存在：{old_f}")
        if dst.exists():
            raise FileExistsError(f"特征「{new_f}」已存在。")
        src.rename(dst)
        src_bak = backup_path(src)
        if src_bak.is_file():
            src_bak.rename(backup_path(dst))

        # Migrate prompt metadata
        if cname:
            cdir = character_dir(preset_dir, cname)
            meta = _read_character_meta(cdir)
            prompts = dict(meta.get("prompts") or {})
            if old_f in prompts:
                prompts[new_f] = prompts.pop(old_f)
                meta["prompts"] = prompts
                meta["updated_at"] = _now_iso()
                _write_json_atomic(cdir / CHARACTER_META_FILE, meta)
        else:
            prompts = _read_shared_prompts(preset_dir)
            if old_f in prompts:
                prompts[new_f] = prompts.pop(old_f)
                _write_json_atomic(Path(preset_dir) / SHARED_FEATURES_DIR / SHARED_PROMPTS_FILE, prompts)

        # Update preset configs referencing this feature
        pdir = Path(preset_dir) / PRESETS_DIR
        if pdir.is_dir():
            for cfg_file in sorted(pdir.glob("*.json")):
                raw = _read_json(cfg_file, None)
                if not isinstance(raw, dict):
                    continue
                changed = False
                for item in raw.get("items") or ():
                    if (
                        isinstance(item, dict)
                        and str(item.get("character") or "") == cname
                        and item.get("feature") == old_f
                    ):
                        item["feature"] = new_f
                        if item.get("alias") == old_f:
                            item["alias"] = new_f
                        changed = True
                if changed:
                    raw["updated_at"] = _now_iso()
                    _write_json_atomic(cfg_file, raw)
        # Migrate feature group memberships if present.
        gstore = _read_feature_groups_store(preset_dir)
        old_key = _feature_key(cname, old_f)
        new_key = _feature_key(cname, new_f)
        g_changed = False
        for g in gstore["groups"]:
            if old_key in g["members"]:
                g["members"] = list(dict.fromkeys(new_key if m == old_key else m for m in g["members"]))
                g_changed = True
        if g_changed:
            _write_feature_groups_store(preset_dir, gstore)
        return {"character": cname, "old_feature": old_f, "feature": new_f}


def set_feature_prompt(
    preset_dir: Path,
    character: str,
    feature: str,
    prompt: str,
) -> dict[str, Any]:
    """Update the stored appearance description/prompt for one feature file."""
    fname = validate_name(feature, "特征名称")
    cname = validate_name(character, "角色名称") if character else ""
    text = str(prompt or "").strip()
    if len(text) > 1000:
        raise ValueError("特征描述不能超过 1000 个字符。")
    with _STORE_LOCK:
        target = feature_file_path(preset_dir, cname, fname)
        if not target.is_file():
            raise FileNotFoundError(f"特征文件不存在：{fname}")
        _save_feature_prompt(preset_dir, cname, fname, text)
        info = inspect_feature_file(target, character=cname, feature=fname, prompt=text)
        gstore = _read_feature_groups_store(preset_dir)
        fg_list = _groups_for_feature_key(gstore, _feature_key(cname, fname))
        info["groups"] = fg_list
        info["group"] = fg_list[0] if fg_list else ""
        return info


def delete_feature_file(preset_dir: Path, character: str, feature: str) -> dict[str, Any]:
    fname = validate_name(feature, "特征名称")
    cname = validate_name(character, "角色名称") if character else ""
    with _STORE_LOCK:
        target = feature_file_path(preset_dir, cname, fname)
        if not target.is_file():
            raise FileNotFoundError(f"特征文件不存在：{fname}")
        target.unlink()
        bak = backup_path(target)
        if bak.is_file():
            bak.unlink()
        _save_feature_prompt(preset_dir, cname, fname, "")
        gstore = _read_feature_groups_store(preset_dir)
        fkey = _feature_key(cname, fname)
        g_changed = False
        for g in gstore["groups"]:
            if fkey in g["members"]:
                g["members"] = [m for m in g["members"] if m != fkey]
                g_changed = True
        if g_changed:
            _write_feature_groups_store(preset_dir, gstore)
        return {"deleted": fname, "character": cname}


def distill_stored_feature(
    preset_dir: Path,
    character: str,
    feature: str,
    action: str,
    *,
    mode: str = "fp8_e4m3",
    keep_backup: bool = True,
) -> dict[str, Any]:
    """Run distill / restore / delete_backup on one stored feature file."""
    fname = validate_name(feature, "特征名称")
    cname = validate_name(character, "角色名称") if character else ""
    with _STORE_LOCK:
        target = feature_file_path(preset_dir, cname, fname)
        if action == "distill":
            report = distill_feature_file(target, mode, keep_backup=keep_backup)
        elif action == "restore":
            report = restore_feature_backup(target)
        elif action == "delete_backup":
            report = delete_feature_backup(target)
        else:
            raise ValueError(f"不支持的特征操作：{action}")
        prompt = (
            _read_character_meta(character_dir(preset_dir, cname))["prompts"].get(fname, "")
            if cname
            else _read_shared_prompts(preset_dir).get(fname, "")
        )
        return {
            "report": report,
            "feature": inspect_feature_file(target, character=cname, feature=fname, prompt=prompt),
        }


def _normalize_config_item(raw: Any, idx: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"配置第 {idx + 1} 项必须是对象。")
    char_raw = str(raw.get("character") or "").strip()
    character = validate_name(char_raw, "角色名称") if char_raw else ""
    feature = validate_name(str(raw.get("feature") or ""), "特征名称")
    alias_raw = str(raw.get("alias") or "").strip() or feature
    alias = validate_name(alias_raw, "组合特征别名", max_len=40)
    enabled = bool(raw.get("enabled", True))
    weight_raw = raw.get("weight", 1.0)
    if isinstance(weight_raw, bool) or not isinstance(weight_raw, (int, float)) or not math.isfinite(float(weight_raw)):
        raise ValueError(f"特征「{alias}」的默认权重无效。")
    weight = max(0.0, min(2.0, float(weight_raw)))
    prompt = str(raw.get("prompt") or "").strip()
    return {
        "character": character,
        "feature": feature,
        "alias": alias,
        "enabled": enabled,
        "weight": round(weight, 3),
        "prompt": prompt,
    }


def normalize_preset_config(name: str, data: dict[str, Any]) -> dict[str, Any]:
    pname = validate_name(name, "预设配置名称")
    if not isinstance(data, dict):
        raise ValueError("预设配置数据无效。")
    raw_items = data.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("预设配置缺少 items 列表。")
    items: list[dict[str, Any]] = []
    seen_aliases: set[str] = set()
    for idx, raw in enumerate(raw_items):
        item = _normalize_config_item(raw, idx)
        if item["alias"] in seen_aliases:
            raise ValueError(f"组合配置中存在重复的特征别名「{item['alias']}」，请为同名特征设置不同别名。")
        seen_aliases.add(item["alias"])
        items.append(item)

    explicit_chars = []
    for raw_c in data.get("characters") or ():
        if isinstance(raw_c, str) and raw_c.strip():
            explicit_chars.append(validate_name(raw_c, "角色名称"))
    item_chars = [item["character"] for item in items if item["character"]]
    characters = list(dict.fromkeys([*explicit_chars, *item_chars]))
    return {
        "schema": PRESET_CONFIG_SCHEMA,
        "name": pname,
        "characters": characters,
        "items": items,
        "notes": str(data.get("notes") or "").strip(),
        "updated_at": _now_iso(),
    }


def save_preset_config(preset_dir: Path, name: str, data: dict[str, Any]) -> dict[str, Any]:
    normalized = normalize_preset_config(name, data)
    with _STORE_LOCK:
        target = preset_config_path(preset_dir, normalized["name"])
        _write_json_atomic(target, normalized)
    return normalized


def load_preset_config(preset_dir: Path, name: str) -> dict[str, Any]:
    pname = validate_name(name, "预设配置名称")
    target = preset_config_path(preset_dir, pname)
    if not target.is_file():
        raise FileNotFoundError(f"预设配置「{pname}」不存在。")
    raw = _read_json(target, None)
    if not isinstance(raw, dict) or raw.get("schema") != PRESET_CONFIG_SCHEMA:
        raise ValueError(f"预设配置「{pname}」格式无效。")
    return normalize_preset_config(pname, raw)


def delete_preset_config(preset_dir: Path, name: str) -> dict[str, Any]:
    pname = validate_name(name, "预设配置名称")
    with _STORE_LOCK:
        target = preset_config_path(preset_dir, pname)
        if not target.is_file():
            raise FileNotFoundError(f"预设配置「{pname}」不存在。")
        target.unlink()
        return {"deleted": pname}


def evaluate_config_summary(preset_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Compute disk usage, token count, and cross-feature compatibility report."""
    total_storage = 0
    total_kv_bytes = 0
    total_tokens = 0
    issues: list[str] = []
    ref_compat: dict[str, str] | None = None
    ref_label = ""
    enriched_items: list[dict[str, Any]] = []

    for item in config.get("items") or ():
        char = item.get("character", "")
        feat = item.get("feature", "")
        alias = item.get("alias", feat)
        try:
            path = feature_file_path(preset_dir, char, feat)
            if not path.is_file():
                issues.append(f"缺少特征文件：{char + '/' if char else ''}{feat}")
                enriched_items.append({**item, "missing": True})
                continue
            prompt = item.get("prompt") or (
                _read_character_meta(character_dir(preset_dir, char))["prompts"].get(feat, "")
                if char else _read_shared_prompts(preset_dir).get(feat, "")
            )
            info = inspect_feature_file(path, character=char, feature=feat, prompt=prompt)
            total_storage += info["storage_bytes"]
            total_kv_bytes += info["kv_bytes"]
            total_tokens += info["tokens"]
            compat = info.get("compatibility") or {}
            if ref_compat is None:
                ref_compat = compat
                ref_label = alias
            else:
                for key in _COMPAT_CORE_KEYS:
                    if compat.get(key) != ref_compat.get(key):
                        issues.append(
                            f"特征「{alias}」与「{ref_label}」的适配底模/适配器不一致"
                            f"（{info.get('checkpoint_name') or '未知'} vs {ref_compat.get('checkpoint_name') or '未知'}）"
                        )
                        break
            enriched_items.append({**item, "missing": False, "info": info})
        except (ValueError, OSError) as exc:
            issues.append(f"特征「{alias}」读取失败：{exc}")
            enriched_items.append({**item, "missing": True, "error": str(exc)})

    return {
        **config,
        "items": enriched_items,
        "total_storage_bytes": total_storage,
        "total_kv_bytes": total_kv_bytes,
        "total_tokens": total_tokens,
        "checkpoint_name": (ref_compat or {}).get("checkpoint_name", ""),
        "adapter_name": (ref_compat or {}).get("adapter_name", ""),
        "inference_dtype": (ref_compat or {}).get("inference_dtype", ""),
        "compatibility_ok": len(issues) == 0,
        "compatibility_issues": issues,
    }


def list_library(preset_dir: Path) -> dict[str, Any]:
    """Return full library view: characters, per-feature files, feature groups, preset configs, legacy presets."""
    root = Path(preset_dir)
    gstore = _read_feature_groups_store(root)
    characters: list[dict[str, Any]] = []
    chars_root = root / CHARACTERS_DIR
    if chars_root.is_dir():
        for cdir in sorted(p for p in chars_root.iterdir() if p.is_dir()):
            meta = _read_character_meta(cdir)
            feats: list[dict[str, Any]] = []
            fdir = cdir / FEATURES_SUBDIR
            if fdir.is_dir():
                for fp in sorted(fdir.glob("*.safetensors")):
                    if not fp.is_file():
                        continue
                    fname = fp.stem
                    fkey = _feature_key(cdir.name, fname)
                    f_groups = _groups_for_feature_key(gstore, fkey)
                    try:
                        info = inspect_feature_file(
                            fp, character=cdir.name, feature=fname, prompt=meta["prompts"].get(fname, "")
                        )
                        info["groups"] = f_groups
                        info["group"] = f_groups[0] if f_groups else ""
                        feats.append(info)
                    except (ValueError, OSError) as exc:
                        feats.append({"character": cdir.name, "feature": fname, "groups": f_groups, "group": f_groups[0] if f_groups else "", "error": str(exc)})
            characters.append({
                "name": cdir.name,
                "notes": meta["notes"],
                "features": feats,
                "total_storage_bytes": sum(f.get("storage_bytes", 0) for f in feats),
            })

    shared_features: list[dict[str, Any]] = []
    shared_root = root / SHARED_FEATURES_DIR
    shared_prompts = _read_shared_prompts(root)
    if shared_root.is_dir():
        for fp in sorted(shared_root.glob("*.safetensors")):
            if not fp.is_file():
                continue
            fname = fp.stem
            fkey = _feature_key("", fname)
            f_groups = _groups_for_feature_key(gstore, fkey)
            try:
                info = inspect_feature_file(fp, character="", feature=fname, prompt=shared_prompts.get(fname, ""))
                info["groups"] = f_groups
                info["group"] = f_groups[0] if f_groups else ""
                shared_features.append(info)
            except (ValueError, OSError) as exc:
                shared_features.append({"character": "", "feature": fname, "groups": f_groups, "group": f_groups[0] if f_groups else "", "error": str(exc)})

    preset_configs: list[dict[str, Any]] = []
    pdir = root / PRESETS_DIR
    if pdir.is_dir():
        for cfg_file in sorted(pdir.glob("*.json")):
            if not cfg_file.is_file():
                continue
            try:
                cfg = load_preset_config(root, cfg_file.stem)
                preset_configs.append(evaluate_config_summary(root, cfg))
            except (ValueError, OSError):
                continue

    legacy_presets: list[dict[str, Any]] = []
    if root.is_dir():
        for lp in sorted(root.glob("*.safetensors")):
            if not lp.is_file():
                continue
            try:
                info = summarize_preset(lp)
                legacy_presets.append({"name": lp.name, **info})
            except (ValueError, OSError):
                continue

    return {
        "characters": characters,
        "shared_features": shared_features,
        "feature_groups": gstore["groups"],
        "preset_configs": preset_configs,
        "legacy_presets": legacy_presets,
    }


def split_legacy_preset(
    preset_dir: Path,
    legacy_name: str,
    *,
    character_name: str = "",
    preset_config_name: str = "",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Split a legacy monolithic .safetensors preset into per-feature files + a JSON config.

    The original legacy .safetensors file is never modified or deleted.
    """
    root = Path(preset_dir)
    if Path(legacy_name).name != legacy_name or not legacy_name.endswith(".safetensors"):
        raise ValueError("请选择有效的旧版 .safetensors 预设文件。")
    source_path = _safe_child(root, legacy_name)
    if not source_path.is_file():
        raise FileNotFoundError(f"旧版预设不存在：{legacy_name}")

    stem = source_path.stem
    cname = validate_name(character_name or stem, "角色名称")
    pname = validate_name(preset_config_name or stem, "预设配置名称")

    with _STORE_LOCK:
        loaded = load_preset(source_path, lazy=False)
        legacy_prompts = load_preset_prompts(root, legacy_name)
        kv = loaded.kv
        assert isinstance(kv, torch.Tensor)
        token_counts = loaded.token_counts

        grouped: dict[str, list[FeatureSource]] = {}
        for src in loaded.sources:
            grouped.setdefault(src.name, []).append(src)

        # Validate all target paths before creating files so a conflict can't leave a partial split.
        planned: list[tuple[str, str, list[FeatureSource]]] = []
        for feat_name, feat_sources in grouped.items():
            safe_feat = validate_name(feat_name, "特征名称")
            target = feature_file_path(root, cname, safe_feat)
            if target.exists() and not overwrite:
                raise FileExistsError(f"角色「{cname}」已存在特征「{safe_feat}」，请勾选覆盖或更换角色名。")
            planned.append((feat_name, safe_feat, feat_sources))

        create_character(root, cname, notes=f"由旧预设 {legacy_name} 拆分生成")
        created_features: list[dict[str, Any]] = []
        config_items: list[dict[str, Any]] = []

        for feat_name, safe_feat, feat_sources in planned:
            keep = torch.cat([s.indices for s in feat_sources]).unique(sorted=True)
            sliced_kv = kv.index_select(3, keep).contiguous()
            sliced_counts = token_counts.index_select(0, keep).contiguous() if token_counts is not None else None
            remapped_sources = tuple(
                replace(s, name=safe_feat, indices=torch.searchsorted(keep, s.indices))
                for s in feat_sources
            )
            single_preset = CharacterPreset(
                kv=sliced_kv,
                sources=remapped_sources,
                compatibility=dict(loaded.compatibility),
                token_counts=sliced_counts,
            )
            prompt = legacy_prompts.get(feat_name, "")
            info = save_feature_preset(root, cname, safe_feat, single_preset, prompt=prompt)
            created_features.append(info)
            config_items.append({
                "character": cname,
                "feature": safe_feat,
                "alias": safe_feat,
                "enabled": True,
                "weight": 1.0,
                "prompt": "",
            })

        cfg = save_preset_config(
            root,
            pname,
            {
                "characters": [cname],
                "items": config_items,
                "notes": f"由旧预设 {legacy_name} 自动拆分组合",
            },
        )
        return {
            "character": cname,
            "preset_config": evaluate_config_summary(root, cfg),
            "features": created_features,
        }


def assemble_preset_config(
    preset_dir: Path,
    config_name: str,
    *,
    lazy: bool = True,
    expected_identity: dict[str, str] | None = None,
    active_aliases: set[str] | None = None,
    config_override: dict[str, Any] | None = None,
) -> tuple[CharacterPreset, tuple[Any, ...], dict[str, str], dict[str, float]]:
    """Assemble a JSON preset config into a runtime CharacterPreset backed by CompositeDiskKV.

    Returns ``(preset, revision_key, prompts_map, default_strengths)``.
    """
    root = Path(preset_dir)
    if config_override is not None:
        config = normalize_preset_config(config_name, config_override)
        cfg_path = preset_config_path(root, config_name) if config_name else None
        revisions: list[Any] = [
            "inline_draft",
            config_name,
            tuple((i["character"], i["feature"], i["alias"], i["enabled"], i["weight"], i["prompt"]) for i in config["items"]),
        ]
        if cfg_path is not None and cfg_path.is_file():
            revisions.append((str(cfg_path.resolve()), file_revision(cfg_path)))
    else:
        config = load_preset_config(root, config_name)
        revisions = [str(preset_config_path(root, config_name)), file_revision(preset_config_path(root, config_name))]
    items = config["items"]
    if not items:
        raise ValueError(f"预设配置「{config_name}」没有组合任何特征。")

    parts: list[Any] = []
    all_sources: list[FeatureSource] = []
    prompts: dict[str, str] = {}
    default_strengths: dict[str, float] = {}
    counts_parts: list[torch.Tensor | None] = []
    ref_compat: dict[str, str] | None = None
    offset = 0

    for item in items:
        alias = item["alias"]
        if active_aliases is not None and alias not in active_aliases:
            continue
        char = item["character"]
        feat = item["feature"]
        path = feature_file_path(root, char, feat)
        if not path.is_file():
            raise FileNotFoundError(
                f"预设配置「{config_name}」引用的特征文件缺失：{char + '/' if char else ''}{feat}"
            )
        revisions.append((str(path.resolve()), file_revision(path)))
        meta_path = (
            character_dir(root, char) / CHARACTER_META_FILE
            if char else root / SHARED_FEATURES_DIR / SHARED_PROMPTS_FILE
        )
        revisions.append((str(meta_path.resolve()), file_revision(meta_path) if meta_path.is_file() else None))
        loaded = load_preset(path, lazy=lazy)
        if expected_identity is not None:
            check_identity(loaded, expected_identity)
        if ref_compat is None:
            ref_compat = dict(loaded.compatibility)
        else:
            for key in _COMPAT_CORE_KEYS:
                if loaded.compatibility.get(key) != ref_compat.get(key):
                    raise ValueError(
                        f"预设配置「{config_name}」中的特征「{alias}」与其他特征的底模/适配器不一致，"
                        "无法在同一次生图中混用。请在「预设管理」中检查兼容状态。"
                    )

        part_r = int(loaded.kv.shape[3])
        parts.append(loaded.kv)
        counts_parts.append(loaded.token_counts)
        for src in loaded.sources:
            all_sources.append(replace(src, name=alias, indices=src.indices + offset))
        offset += part_r

        stored_prompt = (
            _read_character_meta(character_dir(root, char))["prompts"].get(feat, "")
            if char else _read_shared_prompts(root).get(feat, "")
        )
        effective_prompt = item["prompt"] or stored_prompt
        if effective_prompt:
            prompts[alias] = effective_prompt
        default_strengths[alias] = float(item["weight"]) if item["enabled"] else 0.0

    if not parts:
        raise ValueError(f"预设配置「{config_name}」中没有启用的特征。")

    token_counts: torch.Tensor | None = None
    if any(c is not None for c in counts_parts):
        merged_counts = [
            c.to(torch.float32) if c is not None else torch.ones(int(p.shape[3]), dtype=torch.float32)
            for p, c in zip(parts, counts_parts)
        ]
        token_counts = torch.cat(merged_counts, dim=0)

    if lazy:
        kv_store: Any = parts[0] if len(parts) == 1 else CompositeDiskKV(parts)
    else:
        kv_store = parts[0] if len(parts) == 1 else torch.cat(parts, dim=3)

    preset = CharacterPreset(
        kv=kv_store,
        sources=tuple(all_sources),
        compatibility=ref_compat or {},
        token_counts=token_counts,
    )
    return preset, tuple(revisions), prompts, default_strengths
