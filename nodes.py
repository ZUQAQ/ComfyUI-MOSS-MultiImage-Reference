from __future__ import annotations

from pathlib import Path
import re

import torch

from ._snapref.core import runtime as RT
from .feature_annotations import Source
from .feature_prepare import prepare_sources
from .model_bridge import PresetReader, bake, check_identity, compile_groups, file_revision, model_identity, validate_controls
from .preset_io import load_preset, save_preset


def _directories():
    import folder_paths

    root = Path(folder_paths.models_dir)
    try:
        adapter_paths = folder_paths.get_folder_paths("snapref_moss")
    except KeyError:
        adapter_paths = []
    fallback = root / "snapref_moss"
    paths = [Path(path) for path in adapter_paths] + [fallback]
    adapter = next((path for path in paths if any(path.glob("*.safetensors"))), paths[0])
    try:
        preset_paths = folder_paths.get_folder_paths("moss_character_presets")
    except KeyError:
        preset_paths = []
    if preset_paths:
        presets = Path(preset_paths[0])
    else:
        local = root / "moss_character_presets"
        shared = adapter.parent / "moss_character_presets"
        presets = local if local.is_dir() and any(local.glob("*.safetensors")) else shared
    return presets, adapter


def _choices(folder: Path):
    options = sorted(p.name for p in folder.glob("*.safetensors") if p.is_file())
    return options or ["(no .safetensors files installed)"]


def _existing(folder: Path, name: str) -> Path:
    if Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError(f"Select a .safetensors file from {folder}.")
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist. Add the file and refresh the ComfyUI nodes.")
    return path


class PreviewFeatureTokens:
    CATEGORY = "MOSS Character"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("overlay", "selected_pixels", "summary")
    FUNCTION = "preview"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sources": ("MOSS_CHARACTER_SOURCES",),
            "source_index": ("INT", {"default": 1, "min": 1}),
        }}

    def preview(self, sources: tuple[Source, ...], source_index: int):
        if not 1 <= source_index <= len(sources):
            raise ValueError(f"Choose a source index from 1 to {len(sources)}.")
        original = sources[source_index - 1]
        source = Source(original.image, original.mask, original.name, 1.0, original.crop)
        image, = prepare_sources((source,))
        name, _, indices = image.selections[0]
        height, width = image.pixels.shape[1:3]
        grid = torch.zeros((height // 16) * (width // 16))
        grid[indices] = 1.0
        mask = grid.view(1, height // 16, width // 16).repeat_interleave(16, 1).repeat_interleave(16, 2)
        tint = image.pixels.new_tensor([0.1, 1.0, 0.5])
        overlay = image.pixels.lerp(tint, mask[..., None] * 0.5)
        return overlay, mask, f"{name}: {indices.numel()} / {grid.numel()} tokens"


class BakeCharacterPreset:
    CATEGORY = "MOSS Character"
    RETURN_TYPES = ()
    FUNCTION = "bake"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        _, adapter_dir = _directories()
        return {"required": {
            "model": ("MODEL",),
            "vae": ("VAE",),
            "sources": ("MOSS_CHARACTER_SOURCES",),
            "adapter": (_choices(adapter_dir),),
            "name": ("STRING", {"default": "Mira"}),
            "token_budget": ("INT", {"default": 8192, "min": 1, "max": 65536}),
            "overwrite": ("BOOLEAN", {"default": False}),
        }}

    @classmethod
    def IS_CHANGED(cls, adapter, **kwargs):
        try:
            _, adapter_dir = _directories()
            return file_revision(_existing(adapter_dir, adapter))
        except (ValueError, OSError):
            return float("nan")

    def bake(self, model, vae, sources, adapter, name, token_budget, overwrite):
        name = name.strip() if isinstance(name, str) else ""
        if not re.fullmatch(r"[\w-][\w .-]{0,79}", name) or name.endswith("."):
            raise ValueError("Use a preset name of 1–80 letters, numbers, spaces, dots, underscores or hyphens.")
        preset_dir, adapter_dir = _directories()
        target = preset_dir / f"{name}.safetensors"
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target.name} already exists. Choose a new name or enable overwrite.")
        encoded = bake(model, vae, _existing(adapter_dir, adapter), sources, int(token_budget))
        preset_dir.mkdir(exist_ok=True, parents=True)
        save_preset(target, encoded)
        names = ", ".join(dict.fromkeys(src.name for src in encoded.sources))
        message = f"{target.name} · {encoded.kv.shape[3]} tokens · {names}"
        print(f"[MOSS Character] Saved {target} ({message})")
        return {"ui": {"text": [message]}}


class LoadCharacterPreset:
    CATEGORY = "MOSS Character"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "features")
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        preset_dir, adapter_dir = _directories()
        return {"required": {
            "model": ("MODEL",),
            "preset": (_choices(preset_dir),),
            "adapter": (_choices(adapter_dir),),
            "mode": (["grouped", "joint"],),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            "fidelity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
        }, "optional": {"controls": ("MOSS_CHARACTER_CONTROLS",)}}

    @classmethod
    def IS_CHANGED(cls, preset, adapter, **kwargs):
        try:
            preset_dir, adapter_dir = _directories()
            return (file_revision(_existing(preset_dir, preset)), file_revision(_existing(adapter_dir, adapter)))
        except (ValueError, OSError):
            return float("nan")

    def apply(self, model, preset, adapter, mode, strength, fidelity, controls=None):
        validate_controls(strength, fidelity)
        preset_dir, adapter_dir = _directories()
        path = _existing(preset_dir, preset)
        revision = file_revision(path)
        stored = load_preset(path)
        if revision != file_revision(path):
            raise RuntimeError("The preset changed during loading. Retry after it finishes saving.")
        names = ", ".join(dict.fromkeys(src.name for src in stored.sources))
        if strength == 0:
            return model, names
        groups = compile_groups(stored, controls or (), mode)
        if not groups:
            return model, names
        _, loaded_adapter, identity = model_identity(model, _existing(adapter_dir, adapter))
        check_identity(stored, identity)
        RT.hook_memory_release()
        reader = PresetReader(model, loaded_adapter, stored, (path.resolve(), loaded_adapter.token, revision),
                              groups, strength, fidelity)
        return reader.patch(model), names
