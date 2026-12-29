"""Developer hot-reload helpers for ComfyUI-MossCharacterPreset.

Allows iterating on Python logic, CSS, and JS without restarting ComfyUI:
- ``collect_dev_mtimes`` scans plugin ``.css`` / ``.js`` / ``.py`` mtimes.
- ``reload_moss_modules`` reloads already-imported MOSS submodules in
  topological dependency order and patches already-registered node classes in
  place so ComfyUI executes the newly edited code on the next run.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

# Leaf-to-topological reload order so downstream modules see fresh imports.
RELOAD_ORDER: tuple[str, ...] = (
    "project_mode",
    "moss_refs",
    "feature_annotations",
    "feature_prompts",
    "reference_slots",
    "reference_appearance",
    "reference_layers",
    "scope_conflicts",
    "regional_isolation",
    "scope_policy",
    "spatial_layout",
    "semantic_weights",
    "pose_protection",
    "pose_sketch_render",
    "workflow_stage",
    "kv_distill",
    "preset_summary",
    "preset_io",
    "base_layer_offload",
    "blackwell_accel",
    "feature_attention",
    "auto_parts",
    "auto_parts_model",
    "auto_parts_multi",
    "scope_image_library",
    "scope_prompt_layers",
    "_snapref.core.lora",
    "_snapref.core.adapter",
    "_snapref.core.runtime",
    "model_backends",
    "model_bridge",
    "feature_prepare",
    "character_store",
    "instruction_context",
    "multiview_augment",
    "reference_cards",
    "vlm_mask_painter",
    "preprocess",
    "unified_presets",
    "feature_scope",
    "scope_draft",
    "generation_control",
    "preset_manager",
    "edit_engine",
    "repaint_studio",
    "instruction_planner",
    "instruction_edit",
    "unified_node",
    "reference_node",
    "pose_sketch_node",
    "hint_node",
    "module_control",
    "workflow_switch",
    "nodes",
    "preset_routes",
)

_SKIP_ATTRS = frozenset({
    "__dict__",
    "__weakref__",
    "__module__",
    "__doc__",
    "__annotations__",
    "__qualname__",
    "__firstlineno__",
    "__static_attributes__",
})


def plugin_root() -> Path:
    return Path(__file__).resolve().parent


def collect_dev_mtimes(root: Path | None = None) -> dict[str, float]:
    """Return latest modification timestamps for css, js, and py plugin files."""
    base = Path(root) if root is not None else plugin_root()
    mtimes = {"css": 0.0, "js": 0.0, "py": 0.0}

    web_dir = base / "web"
    if web_dir.is_dir():
        for entry in web_dir.rglob("*"):
            if not entry.is_file():
                continue
            ext = entry.suffix.lower()
            if ext == ".css":
                mtimes["css"] = max(mtimes["css"], entry.stat().st_mtime)
            elif ext in (".js", ".mjs"):
                mtimes["js"] = max(mtimes["js"], entry.stat().st_mtime)

    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [
            d for d in dirnames
            if d not in (".git", "__pycache__", "tests", "web", "workflows", "docs", "scripts", "node_modules")
        ]
        for fname in filenames:
            if not fname.endswith(".py"):
                continue
            try:
                mt = os.stat(os.path.join(dirpath, fname)).st_mtime
            except OSError:
                continue
            if mt > mtimes["py"]:
                mtimes["py"] = mt

    mtimes["latest"] = max(mtimes["css"], mtimes["js"], mtimes["py"])
    return mtimes


def patch_node_class(old_cls: type, new_cls: type) -> bool:
    """Copy updated methods/attributes from ``new_cls`` onto ``old_cls`` in place."""
    if old_cls is new_cls:
        return False
    patched = False
    for attr_name, raw_val in new_cls.__dict__.items():
        if attr_name in _SKIP_ATTRS:
            continue
        try:
            setattr(old_cls, attr_name, raw_val)
            patched = True
        except (AttributeError, TypeError):
            continue
    return patched


def reload_moss_modules(
    package_name: str | None = None,
    node_mappings: dict[str, type] | None = None,
) -> dict[str, Any]:
    """Hot-reload loaded MOSS Python submodules and patch registered node classes."""
    pkg = package_name or __package__ or ""
    reloaded: list[str] = []
    errors: list[dict[str, str]] = []
    reloaded_modules: dict[str, Any] = {}

    importlib.invalidate_caches()
    for rel in RELOAD_ORDER:
        full_name = f"{pkg}.{rel}" if pkg else rel
        mod = sys.modules.get(full_name)
        if mod is None:
            continue
        try:
            src_file = getattr(mod, "__file__", None)
            if src_file and src_file.endswith(".py"):
                try:
                    pyc = importlib.util.cache_from_source(src_file)
                    if pyc and os.path.exists(pyc):
                        os.remove(pyc)
                except OSError:
                    pass
            fresh = importlib.reload(mod)
            reloaded.append(rel)
            reloaded_modules[full_name] = fresh
        except Exception as exc:
            errors.append({"module": rel, "error": f"{type(exc).__name__}: {exc}"})

    # Patch already-registered node classes in place so ComfyUI executes fresh code.
    mappings_to_patch: list[dict[str, type]] = []
    if node_mappings is not None:
        mappings_to_patch.append(node_mappings)
    else:
        pkg_mod = sys.modules.get(pkg)
        pkg_map = getattr(pkg_mod, "NODE_CLASS_MAPPINGS", None) if pkg_mod is not None else None
        if isinstance(pkg_map, dict):
            mappings_to_patch.append(pkg_map)
        comfy_nodes = sys.modules.get("nodes")
        comfy_map = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", None) if comfy_nodes is not None else None
        if isinstance(comfy_map, dict) and comfy_map is not pkg_map:
            mappings_to_patch.append(comfy_map)

    patched_nodes: list[str] = []
    seen_ids: set[int] = set()
    for mapping in mappings_to_patch:
        for node_key, old_cls in list(mapping.items()):
            if not isinstance(old_cls, type) or id(old_cls) in seen_ids:
                continue
            mod_name = getattr(old_cls, "__module__", "")
            fresh_mod = reloaded_modules.get(mod_name)
            if fresh_mod is None:
                continue
            new_cls = getattr(fresh_mod, old_cls.__name__, None)
            if isinstance(new_cls, type) and patch_node_class(old_cls, new_cls):
                seen_ids.add(id(old_cls))
                patched_nodes.append(str(node_key))

    return {
        "ok": len(errors) == 0,
        "reloaded": reloaded,
        "patched_nodes": patched_nodes,
        "errors": errors,
        "mtimes": collect_dev_mtimes(),
    }
