# scope_image_library.py
"""Scope image library helpers for ComfyUI input/output roots."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

_ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_ALLOWED_KINDS = {"input", "output"}
_MAX_LIST_ITEMS = 150


def _get_roots() -> dict[str, Path]:
    import folder_paths  # imported lazily per requirement

    input_dir = folder_paths.get_input_directory()
    output_dir = folder_paths.get_output_directory()
    return {
        "input": Path(input_dir).resolve(),
        "output": Path(output_dir).resolve(),
    }


def _is_within(root: Path, candidate: Path) -> bool:
    try:
        return candidate.is_relative_to(root)
    except (ValueError, OSError):
        return False


def _validate_relative_part(part: str) -> None:
    if "\x00" in part:
        raise ValueError("路径非法：包含空字节")
    if ":" in part:
        raise ValueError("路径非法：包含非法冒号")
    if part in ("", ".", ".."):
        raise ValueError("路径非法：包含非法路径片段")


def _split_key(key: Any) -> tuple[str, str]:
    if not isinstance(key, str):
        raise ValueError("路径非法：必须为字符串")
    if not key:
        raise ValueError("路径非法：不能为空")
    if "\x00" in key:
        raise ValueError("路径非法：包含空字节")

    if ":" in key:
        kind, sep, rel = key.partition(":")
        if not sep or kind not in _ALLOWED_KINDS:
            raise ValueError("路径类型非法：仅支持 input 或 output")
        if not rel:
            raise ValueError("路径非法：缺少相对路径")
        return kind, rel

    # 旧式裸路径默认视为 input
    return "input", key


def _normalize_relative(rel: str) -> str:
    if rel.startswith(("/", "\\")):
        raise ValueError("路径非法：不允许绝对路径")
    if os.path.isabs(rel):
        raise ValueError("路径非法：不允许绝对路径")
    if len(rel) >= 2 and rel[1] == ":":
        raise ValueError("路径非法：不允许盘符路径")

    normalized = rel.replace("\\", "/")
    parts = normalized.split("/")
    for part in parts:
        _validate_relative_part(part)
    return "/".join(parts)


def resolve_scope_image(key: str) -> Path:
    """Resolve a scoped image key to a validated Path inside input/output root."""
    kind, rel = _split_key(key)
    rel_norm = _normalize_relative(rel)

    roots = _get_roots()
    root = roots[kind]

    candidate = (root / rel_norm).resolve()
    if not _is_within(root, candidate):
        raise ValueError("路径非法：超出允许的目录范围")
    if not candidate.exists() or not candidate.is_file():
        raise ValueError("路径非法：目标不是常规文件")
    if candidate.suffix.lower() not in _ALLOWED_EXTS:
        raise ValueError("文件类型非法：仅支持 png/jpg/jpeg/webp")
    return candidate


def list_scope_images(kind: str, query: str = "") -> list[dict[str, Any]]:
    """List images under the given root kind, newest first, max 150 items."""
    if kind not in _ALLOWED_KINDS:
        raise ValueError("路径类型非法：仅支持 input 或 output")

    roots = _get_roots()
    root = roots[kind]

    results: list[dict[str, Any]] = []
    query = query.strip().casefold()[:160]

    try:
        walker = os.walk(root, followlinks=False)
        for dirpath, dirnames, filenames in walker:
            dir_path = Path(dirpath)
            try:
                dir_resolved = dir_path.resolve()
            except (OSError, RuntimeError):
                dirnames[:] = []
                continue

            if not _is_within(root, dir_resolved):
                dirnames[:] = []
                continue

            # 过滤指向根目录之外的符号链接目录
            kept_dirs: list[str] = []
            for d in dirnames:
                child = dir_path / d
                try:
                    if child.is_symlink():
                        child_resolved = child.resolve()
                        if not _is_within(root, child_resolved):
                            continue
                    kept_dirs.append(d)
                except (OSError, RuntimeError):
                    continue
            dirnames[:] = kept_dirs

            for name in filenames:
                if Path(name).suffix.lower() not in _ALLOWED_EXTS:
                    continue
                file_path = dir_path / name
                try:
                    resolved = file_path.resolve()
                    if not _is_within(root, resolved) or not resolved.is_file():
                        continue
                    stat = resolved.stat()
                except (OSError, ValueError, RuntimeError):
                    # 瞬时消失或不可访问的文件直接跳过
                    continue

                rel_path = resolved.relative_to(root).as_posix()
                if query and query not in rel_path.casefold():
                    continue
                subfolder = str(Path(rel_path).parent.as_posix())
                if subfolder == ".":
                    subfolder = ""

                results.append(
                    {
                        "key": f"{kind}:{rel_path}",
                        "filename": resolved.name,
                        "subfolder": subfolder,
                        "type": kind,
                        "mtime": float(stat.st_mtime),
                    }
                )
    except (OSError, RuntimeError):
        return []

    results.sort(key=lambda item: item["mtime"], reverse=True)
    return results[:_MAX_LIST_ITEMS]



def read_scope_image(key: str) -> Image.Image:
    path = resolve_scope_image(key)
    try:
        with Image.open(path) as image:
            if image.width * image.height > 32_000_000 or getattr(image, "n_frames", 1) != 1:
                raise ValueError("请选择 3200 万像素以内的单帧底图。")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取底图，请重新选择图片。") from exc
