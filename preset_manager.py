"""MOSS 预设管理节点：管理角色、单特征文件、特征蒸馏与组合配置文件。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comfy_api.latest import io

from .character_store import (
    CHARACTER_META_FILE,
    SHARED_FEATURES_DIR,
    SHARED_PROMPTS_FILE,
    assemble_preset_config,
    character_dir,
    evaluate_config_summary,
    feature_file_path,
    load_preset_config,
    preset_config_path,
)
from .model_bridge import file_revision
from .nodes import _directories

MossPresetConfigType = io.Custom("MOSS_PRESET_CONFIG")


@dataclass(frozen=True)
class PresetBundle:
    """Runtime preset configuration handle passed to Generation Control / Generator / Repaint."""

    name: str
    preset_dir: Path
    characters: tuple[str, ...]
    items: tuple[dict[str, Any], ...]
    revisions: tuple[Any, ...]

    def feature_names(self) -> tuple[str, ...]:
        return tuple(str(item["alias"]) for item in self.items)

    def default_strengths(self) -> dict[str, float]:
        return {
            str(item["alias"]): (float(item.get("weight", 1.0)) if item.get("enabled", True) else 0.0)
            for item in self.items
        }

    def assemble(
        self,
        *,
        lazy: bool = True,
        expected_identity: dict[str, str] | None = None,
        active_aliases: set[str] | None = None,
    ):
        return assemble_preset_config(
            self.preset_dir,
            self.name,
            lazy=lazy,
            expected_identity=expected_identity,
            active_aliases=active_aliases,
        )


def is_preset_bundle(obj: Any) -> bool:
    """Return True for PresetBundle instances even across hot-reload class regeneration."""
    return obj is not None and (
        isinstance(obj, PresetBundle)
        or (type(obj).__name__ == "PresetBundle" and callable(getattr(obj, "assemble", None)))
    )


def _config_revisions(preset_dir: Path, config_name: str, items: list[dict[str, Any]]) -> tuple[Any, ...]:
    cfg_path = preset_config_path(preset_dir, config_name)
    revs: list[Any] = [(str(cfg_path.resolve()), file_revision(cfg_path))]
    seen_meta: set[str] = set()
    for item in items:
        char = item.get("character", "")
        fpath = feature_file_path(preset_dir, char, item.get("feature", ""))
        revs.append((str(fpath.resolve()), file_revision(fpath) if fpath.is_file() else None))
        meta_path = (
            character_dir(preset_dir, char) / CHARACTER_META_FILE
            if char else Path(preset_dir) / SHARED_FEATURES_DIR / SHARED_PROMPTS_FILE
        )
        mkey = str(meta_path.resolve())
        if mkey not in seen_meta:
            seen_meta.add(mkey)
            revs.append((mkey, file_revision(meta_path) if meta_path.is_file() else None))
    return tuple(revs)


class MossPresetManager(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MossPresetManager",
            display_name="MOSS 预设管理",
            category="MOSS/核心",
            description=(
                "角色与特征库管理：每个特征单独保存文件，展示适配底模与占用大小，支持逐特征蒸馏压缩与旧预设拆分；"
                "预设为纯配置文件，用于自由组合角色与特征并输出给生成控制、生图和重绘节点。"
            ),
            inputs=[
                io.String.Input("preset_config", default="", display_name="预设配置"),
                io.String.Input("config_json", default="", optional=True, advanced=True),
            ],
            outputs=[
                MossPresetConfigType.Output(display_name="预设配置"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, preset_config="", config_json="", **kwargs):
        name = str(preset_config or "").strip()
        if not name:
            return ("", config_json)
        try:
            preset_dir, _ = _directories()
            cfg = load_preset_config(preset_dir, name)
            return name, _config_revisions(preset_dir, name, cfg["items"])
        except (ValueError, OSError):
            return float("nan")

    @classmethod
    def execute(cls, preset_config: str = "", config_json: str = "") -> io.NodeOutput:
        name = str(preset_config or "").strip()
        if not name:
            # Return None when no preset config is selected yet so connected workflows can still
            # bake a brand-new character ("创建角色") or run preset-free instruction/semantic edits.
            return io.NodeOutput(None)
        preset_dir, _ = _directories()
        cfg = load_preset_config(preset_dir, name)
        summary = evaluate_config_summary(preset_dir, cfg)
        if not cfg["items"]:
            raise ValueError(f"预设配置「{name}」还没有添加任何特征。请在预设管理节点勾选要组合的特征。")
        if not summary["compatibility_ok"]:
            raise ValueError("预设配置校验未通过：" + "；".join(summary["compatibility_issues"]))
        revisions = _config_revisions(preset_dir, name, cfg["items"])
        bundle = PresetBundle(
            name=name,
            preset_dir=preset_dir,
            characters=tuple(cfg["characters"]),
            items=tuple(cfg["items"]),
            revisions=revisions,
        )
        return io.NodeOutput(bundle)
