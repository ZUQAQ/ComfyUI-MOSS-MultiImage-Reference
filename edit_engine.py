"""Shared image-editing execution core for MossRepaintStudio and MossInstructionEdit.

Unifies:
- Base image loading (from connected IMAGE tensor or scope image library file)
- Output saving with ComfyUI output-folder convention
- Local masked inpaint & global img2img execution
- MOSS SnapRef KV injection / conflict suppression / feature recall
- Graceful fallback for non-MOSS ComfyUI diffusion models via ``model_backends``
- 8 GB staged VRAM release (CLIP -> VAE -> Base Model streaming -> Tiled VAE)
"""
from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ._snapref.core import runtime as RT
from .base_layer_offload import (
    decode_vae_low_vram,
    layer_streaming_context,
    release_stage_vram,
    vram_novram_guard,
)
from .feature_annotations import Control
from .feature_prompts import load_preset_prompts, merge_positive_prompt
from .feature_scope import ScopeSelection
from .model_backends import resolve_backend
from .model_bridge import (
    KV_AUTO,
    KV_STREAM,
    MEMORY_8G_LAYER,
    MEMORY_AUTO,
    MEMORY_BOTH,
    MEMORY_LOW_RAM,
    MEMORY_LOW_VRAM,
    PresetReader,
    check_identity,
    compile_groups,
    file_revision,
    model_identity,
    validate_controls,
)
from .nodes import _choices, _directories, _existing
from .pose_protection import align_protection, protect_controls, retain_protected_pixels
from .preset_io import load_preset
from .preset_manager import PresetBundle, is_preset_bundle
from .regional_isolation import ISOLATION_AUTO, RegionalSelfAttnIsolation
from .scope_draft import apply_layer_noise, draft_latent
from .scope_image_library import resolve_scope_image
from .scope_policy import select_scoped_controls
from .spatial_layout import DEFAULT_DEPTH, build_moss_layout_prompt
from .unified_presets import NEW_PRESET

DEFAULT_EDIT_NEGATIVE = (
    "low quality, blurry, deformed, extra limbs, extra people, cropped figure, text, watermark"
)
_SUPPRESSED_MIN_NOISE = 0.65


def load_base_image(
    *,
    base_image: torch.Tensor | None = None,
    base_file: str = "",
) -> tuple[torch.Tensor, Image.Image, str]:
    """Load base image as (BHWC float32 [0,1] tensor, RGB PIL Image, display label)."""
    if base_image is not None and torch.is_tensor(base_image) and base_image.numel() > 0:
        img = base_image.detach().cpu().float()
        if img.ndim == 3:
            img = img.unsqueeze(0)
        img = img[:1, ..., :3].clamp(0.0, 1.0)
        arr = (img[0].numpy() * 255.0).round().astype(np.uint8)
        return img, Image.fromarray(arr, mode="RGB"), "connected_image"

    if base_file:
        path = resolve_scope_image(base_file)
        with Image.open(path) as opened:
            pil = opened.convert("RGB")
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0)
        return tensor, pil, str(base_file)

    raise ValueError("请先提供底图：可连入上游图片，或在节点内选择/上传底图。")


def _sanitize_filename_prefix(filename_prefix: str, default_prefix: str) -> str:
    raw = (filename_prefix or default_prefix).strip() or default_prefix
    # Security best practice (FILES-001): block null bytes, drive specifiers, and parent traversal in output prefix.
    if "\x00" in raw or ":" in raw:
        raise ValueError("输出文件名前缀包含非法字符。")
    norm = raw.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise ValueError("输出文件名前缀不允许包含上级目录跳转（..）。")
    return "/".join(parts) or default_prefix


def save_edit_output(
    result: torch.Tensor,
    filename_prefix: str,
    width: int,
    height: int,
    *,
    default_prefix: str = "MOSS-Unified/edit",
) -> dict[str, Any]:
    """Save edited image tensor to ComfyUI output directory and return UI metadata."""
    import folder_paths

    output_dir = folder_paths.get_output_directory()
    prefix = _sanitize_filename_prefix(filename_prefix, default_prefix)
    full_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
        prefix, output_dir, width, height
    )
    out_root = Path(output_dir).resolve()
    full_resolved = Path(full_folder).resolve()
    if not full_resolved.is_relative_to(out_root):
        raise ValueError("输出路径超出允许的 ComfyUI 输出目录范围。")
    array = 255.0 * result.detach().cpu().numpy()[0]
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    filename = Path(filename.replace("%batch_num%", "0")).name
    saved_file = f"{filename}_{counter:05}_.png"
    os.makedirs(full_resolved, exist_ok=True)
    target_file = (full_resolved / saved_file).resolve()
    if not target_file.is_relative_to(out_root):
        raise ValueError("输出文件路径超出允许的 ComfyUI 输出目录范围。")
    image.save(str(target_file), compress_level=4)
    saved_path = f"{subfolder}/{saved_file}" if subfolder else saved_file
    logging.info("MOSS edit saved %s", saved_path)
    return {
        "filename": saved_file,
        "subfolder": subfolder,
        "type": "output",
        "ref": f"output:{saved_path}",
    }


def _load_preset_for_edit(
    *,
    preset_config: Any,
    preset: str,
    adapter_path,
    sample_model,
) -> tuple[Any, Any, dict[str, str], dict[str, float], Any]:
    """Load either a v2 PresetBundle or legacy .safetensors preset with revision & prompts."""
    preset_dir, _ = _directories()
    _dm, loaded_adapter, identity = model_identity(sample_model, adapter_path)
    if is_preset_bundle(preset_config):
        stored, cfg_rev, prompts_map, defaults = preset_config.assemble(lazy=True, expected_identity=identity)
        revision = (preset_config.name, loaded_adapter.token, cfg_rev)
        return stored, revision, prompts_map, defaults, loaded_adapter
    path = _existing(preset_dir, preset)
    stored = load_preset(path, lazy=True)
    check_identity(stored, identity)
    revision = (path.resolve(), loaded_adapter.token, file_revision(path))
    prompts_map = load_preset_prompts(preset_dir, preset)
    return stored, revision, prompts_map, {}, loaded_adapter


def run_unified_edit(
    *,
    model,
    clip,
    vae,
    base_tensor: torch.Tensor,
    prompt: str,
    negative_prompt: str = DEFAULT_EDIT_NEGATIVE,
    edit_scope: str = "local",
    masks: dict[str, torch.Tensor] | None = None,
    layer_depths: dict[str, float] | None = None,
    protected_mask: torch.Tensor | None = None,
    active_features: list[str] | None = None,
    invoked_features: list[str] | None = None,
    suppressed_features: list[str] | None = None,
    feature_weights: dict[str, float] | None = None,
    preset_config: Any = None,
    preset: str = "",
    adapter: str = "",
    lora=None,
    denoise: float = 0.72,
    width: int | None = None,
    height: int | None = None,
    seed: int = 42,
    steps: int = 16,
    cfg: float = 4.0,
    sampler: str = "euler",
    scheduler: str = "simple",
    skip_layer: bool = False,
    strength: float = 1.0,
    fidelity: float = 1.0,
    kv_mode: str = KV_AUTO,
    memory_mode: str = MEMORY_AUTO,
    spatial_layout: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Execute local masked or global instruction edit across MOSS or generic ComfyUI models."""
    import comfy.model_management as mm
    from nodes import CLIPTextEncode, VAEEncode, common_ksampler

    sample_model = lora if lora is not None else model
    backend = resolve_backend(sample_model)
    caps = backend.capabilities(sample_model)
    align = max(8, caps.latent_downsample)

    src_h, src_w = int(base_tensor.shape[1]), int(base_tensor.shape[2])
    out_w = int(width) if width and width > 0 else max(align, (src_w // align) * align)
    out_h = int(height) if height and height > 0 else max(align, (src_h // align) * align)

    ultra_low_vram = memory_mode == MEMORY_8G_LAYER
    low_vram = memory_mode in (MEMORY_LOW_VRAM, MEMORY_BOTH, MEMORY_8G_LAYER)
    low_ram = memory_mode in (MEMORY_LOW_RAM, MEMORY_BOTH, MEMORY_8G_LAYER)
    effective_kv_mode = KV_STREAM if (low_vram or low_ram) else kv_mode

    masks_dict = dict(masks or {})
    is_local = (edit_scope == "local") and bool(masks_dict)
    all_masks = list(masks_dict.values()) if is_local else []
    union_mask = torch.stack(all_masks, dim=0).amax(dim=0) if all_masks else None

    # Optional MOSS SnapRef KV reference loading (only when backend supports KV & preset provided).
    has_preset = is_preset_bundle(preset_config) or (bool(preset) and preset != NEW_PRESET)
    stored = None
    revision = None
    prompts_map: dict[str, str] = {}
    groups: tuple = ()
    group_names: tuple[str, ...] = ()
    regional_iso = None
    loaded_adapter = None
    layout_prompt_used: str | None = None
    positive_prompt = (prompt or "").strip()

    if caps.supports_kv_cache and has_preset:
        _, adapter_dir = _directories()
        effective_adapter = (adapter or "").strip()
        if not effective_adapter:
            avail_adapters = _choices(adapter_dir)
            effective_adapter = avail_adapters[0] if avail_adapters else ""
        if effective_adapter:
            validate_controls(strength, fidelity)
            adapter_path = _existing(adapter_dir, effective_adapter)
            stored, revision, prompts_map, defaults, loaded_adapter = _load_preset_for_edit(
                preset_config=preset_config,
                preset=preset,
                adapter_path=adapter_path,
                sample_model=sample_model,
            )
            source_names = tuple(dict.fromkeys(src.name for src in stored.sources))
            suppressed_set = set(suppressed_features or ())
            invoked_list = [f for f in (invoked_features or ()) if f in source_names and f not in suppressed_set]
            active_list = [f for f in (active_features or source_names) if f in source_names and f not in suppressed_set]

            active_weights: dict[str, float] = {}
            effective_masks: dict[str, torch.Tensor | None] = {}
            depths = dict(layer_depths or {})
            explicit_weights = dict(feature_weights or {})

            for feat in active_list:
                default_w = float(defaults.get(feat, 1.0))
                active_weights[feat] = float(explicit_weights.get(feat, default_w))
                effective_masks[feat] = masks_dict.get(feat) if is_local else None
            for feat in invoked_list:
                default_w = max(1.0, float(defaults.get(feat, 1.0)))
                active_weights[feat] = float(explicit_weights.get(feat, default_w))
                effective_masks[feat] = union_mask if is_local else None
                depths.setdefault(feat, 0.85)

            base_controls = [
                Control(name, active_weights.get(name, 0.0), effective_masks.get(name))
                for name in source_names
            ]
            scoped_weights = {
                name: w for name, w in active_weights.items() if effective_masks.get(name) is not None
            }
            if scoped_weights and is_local:
                controls = select_scoped_controls(
                    base_controls,
                    scoped_weights,
                    set(scoped_weights.keys()) | suppressed_set,
                    True,
                    {c.name: c.strength for c in base_controls},
                    None,
                    layer_depth=depths or None,
                )
            else:
                controls = tuple(base_controls)

            controls = protect_controls(controls, protected_mask)
            positive_prompt = merge_positive_prompt(positive_prompt, prompts_map, stored.sources, controls)
            if spatial_layout and is_local and masks_dict:
                layout_masks = dict(masks_dict)
                for feat in invoked_list:
                    if union_mask is not None:
                        layout_masks[feat] = union_mask
                layout_prompt_used = build_moss_layout_prompt(
                    positive_prompt,
                    layout_masks,
                    depths,
                    out_w,
                    out_h,
                    feature_prompts=prompts_map,
                    suppressed=suppressed_set,
                )
                positive_prompt = layout_prompt_used
            if active_weights:
                groups = compile_groups(stored, controls, "grouped")
                group_names = tuple(c.name for c in controls if c.strength > 0)
                regional_iso = RegionalSelfAttnIsolation.from_controls(
                    controls, out_h, out_w, mode=ISOLATION_AUTO
                )

    # Stage 1: Encode text prompt (then release CLIP in 8G mode).
    with vram_novram_guard(enabled=ultra_low_vram):
        encode = CLIPTextEncode()
        positive = encode.encode(clip, positive_prompt)[0]
        negative = encode.encode(clip, negative_prompt or DEFAULT_EDIT_NEGATIVE)[0]
    if ultra_low_vram:
        release_stage_vram(unload_models=True, collect_ram=True)

    # Stage 2: Encode base image + optional noise_mask (then release VAE in 8G mode).
    resized = base_tensor[..., :3].detach().cpu().float().clamp(0.0, 1.0)
    if (resized.shape[1], resized.shape[2]) != (out_h, out_w):
        resized = F.interpolate(
            resized.movedim(-1, 1), size=(out_h, out_w), mode="bilinear", align_corners=False
        ).movedim(1, -1)

    if is_local and all_masks:
        blend_2d = torch.stack([
            F.interpolate(
                m[None, None].float().cpu(), size=(out_h, out_w), mode="bilinear", align_corners=False
            )[0, 0]
            for m in all_masks
        ]).amax(dim=0).clamp(0.0, 1.0)
        latent = VAEEncode().encode(vae, resized)[0]
        latent["noise_mask"] = blend_2d[None]
        blend = blend_2d[None, ..., None]
        if suppressed_features:
            layer_noise = {name: max(float(denoise), _SUPPRESSED_MIN_NOISE) for name in suppressed_features if name in masks_dict}
            if layer_noise:
                latent = apply_layer_noise(latent, masks_dict, layer_noise, seed, out_w, out_h, protected_mask)
    else:
        latent = VAEEncode().encode(vae, resized)[0]
        blend = None

    if ultra_low_vram:
        release_stage_vram(unload_models=True, collect_ram=True)

    # Stage 3: Sample with optional MOSS SnapRef KV + 8G layer streaming.
    def _do_sample(active_model):
        run_model = active_model
        if skip_layer:
            try:
                from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
                run_model = SkipLayerGuidanceDiTSimple.execute(run_model, 0.0, 1.0, "", "22").result[0]
            except Exception:
                pass
        return common_ksampler(
            run_model, seed, steps, cfg, sampler, scheduler, positive, negative, latent, denoise=float(denoise)
        )[0]

    locked = align_protection(protected_mask, out_w, out_h) if protected_mask is not None else None
    try:
        with layer_streaming_context(sample_model, enabled=ultra_low_vram) as (streamed_model, _stream_stats):
            run_model = streamed_model
            if groups and stored is not None and loaded_adapter is not None and strength > 0:
                RT.hook_memory_release()
                reader = PresetReader(
                    run_model,
                    loaded_adapter,
                    stored,
                    revision,
                    groups,
                    strength,
                    fidelity,
                    kv_mode=effective_kv_mode,
                    stream_adapter=ultra_low_vram,
                    group_names=group_names or None,
                    regional_isolation=regional_iso,
                )
                run_model = reader.patch(run_model)
            sampled = _do_sample(run_model)

        if ultra_low_vram:
            release_stage_vram(unload_models=True, collect_ram=True)
            result = decode_vae_low_vram(vae, sampled)
        else:
            from nodes import VAEDecode
            result = VAEDecode().decode(vae, sampled)[0]

        if is_local and blend is not None:
            result = retain_protected_pixels(resized, result, blend, locked)
        elif locked is not None:
            full_blend = torch.ones((1, out_h, out_w, 1), dtype=result.dtype, device=result.device)
            result = retain_protected_pixels(resized, result, full_blend, locked)
    finally:
        if low_vram or low_ram:
            RT.STORE.release() if ultra_low_vram else RT.STORE.clear()
            mm.soft_empty_cache()
            if low_ram:
                gc.collect()
        elif ultra_low_vram:
            release_stage_vram(unload_models=False, collect_ram=True)

    meta = {
        "backend_id": caps.backend_id,
        "backend_name": caps.display_name,
        "edit_scope": "local" if is_local else "global",
        "width": out_w,
        "height": out_h,
        "positive_prompt": positive_prompt,
        "layout_prompt": layout_prompt_used,
    }
    return result, meta
