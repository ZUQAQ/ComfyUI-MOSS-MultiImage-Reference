from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import re
from threading import RLock

import torch

from .feature_prepare import PreparedImage, prepare_sources
from .model_bridge import bake_prepared, check_identity, file_revision
from .preset_io import CharacterPreset, load_preset, save_preset


NEW_PRESET = "新建预设"
_UPDATE_LOCK = RLock()


def preset_path(folder: Path, preset: str, name: str) -> Path:
    if preset == NEW_PRESET:
        name = name.strip()
        if not re.fullmatch(r"[\w-][\w .-]{0,79}", name) or name.endswith("."):
            raise ValueError("新预设名称应为 1–80 个文字、数字、空格、下划线、短横线或点。")
        return folder / f"{name}.safetensors"
    if Path(preset).name != preset or not preset.endswith(".safetensors"):
        raise ValueError("请选择已有的角色预设。")
    return folder / preset


def _source_ids(prepared: tuple[PreparedImage, ...]):
    for image in prepared:
        pixels = image.pixels.numpy()
        digest = hashlib.sha256()
        digest.update(str(pixels.shape).encode("ascii"))
        digest.update(memoryview(pixels))
        for name, weight, indices in image.selections:
            item = digest.copy()
            item.update(name.encode("utf-8"))
            item.update(b"\0")
            item.update(memoryview(indices.numpy()))
            yield item.hexdigest(), image, name, weight, indices


def plan_append(previous: CharacterPreset | None, prepared: tuple[PreparedImage, ...]):
    old_sources = previous.sources if previous is not None else ()
    old_ids = {source.source_id for source in old_sources if source.source_id is not None}
    groups = {}
    weights = {}
    for source_id, image, name, weight, indices in _source_ids(prepared):
        weights[source_id] = weight
        if source_id not in old_ids:
            pixel_tensor, selections = groups.setdefault(id(image), (image.pixels, {}))
            selections[source_id] = (name, weight, indices)
    updated = tuple(
        replace(source, weight=weights[source.source_id])
        if source.source_id in weights and weights[source.source_id] != source.weight else source
        for source in old_sources
    )
    pending = tuple(PreparedImage(pixels, tuple(selections.values())) for pixels, selections in groups.values())
    pending_ids = tuple(source_id for _, selections in groups.values() for source_id in selections)
    changed = any(new is not old for new, old in zip(updated, old_sources))
    return pending, pending_ids, updated, changed


def update_preset(path: Path, create: bool, model, vae, verified_model, sources,
                  token_budget: int | None = None, per_image: int | None = None, *, persist: bool = True,
                  lazy_kv: bool = False, low_vram_model: bool = False):
    """Preserve old K/V and indices. Encode only newly selected source regions."""
    dm, adapter, identity = verified_model
    with _UPDATE_LOCK:
        revision = file_revision(path) if path.is_file() else None
        if revision is None and not create:
            raise FileNotFoundError(f"预设 {path.name} 已不存在，请刷新后重新选择。")
        if create and not sources:
            raise ValueError("新建预设至少要连接一张参考图。")
        previous = load_preset(path, lazy=lazy_kv) if revision is not None else None
        if previous is not None:
            check_identity(previous, identity)
        prepared = prepare_sources(sources) if any(source.weight > 0 for source in sources) else ()
        pending, pending_ids, kept, changed = plan_append(previous, prepared)
        if create and previous is not None and (pending or changed):
            raise FileExistsError(f"{path.name} 已存在。选中这个已有预设以继续预热，或换一个新名字。")
        if previous is not None and not pending and not changed:
            return previous, (path.resolve(), adapter.token, revision)
        if previous is None and not pending:
            raise ValueError("新建预设至少需要一个有效参考选区。")
        if previous is not None and getattr(previous.kv, "is_disk_backed", False) and (
                pending or (persist and changed)):
            previous = load_preset(path)

        count = previous.kv.shape[3] if previous is not None else 0
        if pending and per_image:
            for index, image in enumerate(pending, start=1):
                used = torch.cat([item[2] for item in image.selections]).unique().numel()
                if used > per_image:
                    raise ValueError(
                        f"第 {index} 张参考图需要 {used} tokens，超过「Token/张」上限 {per_image}。"
                        "把上限调大，或缩小遮罩、减少同图特征。"
                    )
        if pending:
            budget = per_image * len(pending) if per_image else (token_budget - count)
            if low_vram_model:
                new = bake_prepared(model, vae, pending, budget, (dm, adapter, identity), low_vram_model=True)
            else:
                new = bake_prepared(model, vae, pending, budget, (dm, adapter, identity))
            appended = tuple(
                replace(source, indices=source.indices + count, source_id=source_id)
                for source, source_id in zip(new.sources, pending_ids, strict=True)
            )
            kv = torch.cat((previous.kv, new.kv), dim=3) if previous is not None else new.kv
            result = CharacterPreset(kv, kept + appended, identity)
        else:
            result = CharacterPreset(previous.kv, kept, identity)

        current = file_revision(path) if path.is_file() else None
        if current != revision:
            raise RuntimeError("预热期间预设文件发生变更，已保留磁盘上的版本，请重试。")
        if not persist:
            # Never reuse cached attention for a different temporary mix.
            return result, (path.resolve(), adapter.token, object())
        path.parent.mkdir(parents=True, exist_ok=True)
        save_preset(path, result)
        return result, (path.resolve(), adapter.token, file_revision(path))

def rename_preset(directory: Path, old: str, name: str) -> str:
    if old == NEW_PRESET or "/" in old or "\\" in old or ":" in old:
        raise ValueError("请选择已有角色。")
    source = preset_path(directory, old, "")
    dest = preset_path(directory, NEW_PRESET, name)
    with _UPDATE_LOCK:
        if source.is_symlink() or not source.is_file():
            raise ValueError("找不到角色文件。")
        if source == dest:
            return old
        # Link creation fails atomically on a name collision, including on POSIX.
        dest.hardlink_to(source)
        try:
            source.unlink()
        except OSError:
            dest.unlink()
            raise
        return dest.name
