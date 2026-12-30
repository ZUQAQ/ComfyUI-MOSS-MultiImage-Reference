"""MOSS 重绘工作台：底图涂选重绘 + 路线 A 语义重绘 + 预设配置兼容。

后端复用 MossFeatureScope 的作用域与底图草稿逻辑，以及
MossCharacterPresetImage 的预设读取、采样与蒙版外像素保留逻辑。
"""
from __future__ import annotations

import gc
import json
import logging
import os
import re
from typing import Any

import numpy as np
from PIL import Image
import torch

from comfy_api.latest import io

from ._snapref.core import runtime as RT
from .base_layer_offload import (
    decode_vae_low_vram,
    layer_streaming_context,
    release_stage_vram,
    vram_novram_guard,
)
from .feature_annotations import Control
from .feature_prompts import load_preset_prompts, merge_positive_prompt
from .feature_scope import MossFeatureScope, ScopeSelection, same_aspect
from .regional_isolation import ISOLATION_AUTO, RegionalSelfAttnIsolation
from .model_bridge import (
    KV_AUTO,
    KV_MODES,
    KV_STREAM,
    MEMORY_8G_LAYER,
    MEMORY_AUTO,
    MEMORY_BOTH,
    MEMORY_LOW_RAM,
    MEMORY_LOW_VRAM,
    MEMORY_MODES,
    PresetReader,
    compile_groups,
    model_identity,
    validate_controls,
)
from .nodes import _choices, _directories, _existing
from .pose_protection import align_protection, protect_controls, retain_protected_pixels
from .preset_io import load_preset
from .preset_manager import MossPresetConfigType, PresetBundle, is_preset_bundle
from .preset_summary import summarize_preset
from .project_mode import EXPERIMENTAL_MODE
from .scope_draft import apply_layer_noise, draft_latent
from .scope_policy import LOCAL_MODE, ONLY_DRAWN, select_scoped_controls
from .semantic_weights import CLAUSE_SPLIT, FEATURE_ALIASES, _alias_pattern, _explicit_state
from .spatial_layout import DEFAULT_DEPTH, build_moss_layout_prompt
from .unified_node import MossCharacterPresetImage
from .unified_presets import NEW_PRESET

DEFAULT_PROMPT = "anime illustration, high quality, clean lines, detailed"
DEFAULT_NEGATIVE = "low quality, blurry, deformed, extra limbs, extra people, cropped figure, text, watermark"

SEMANTIC_REPAINT_AUTO = "自动语义调权"
SEMANTIC_REPAINT_MANUAL = "仅按图层权重"
SEMANTIC_REPAINT_MODES = [SEMANTIC_REPAINT_AUTO, SEMANTIC_REPAINT_MANUAL]
_SUPPRESSED_MIN_NOISE = 0.65


def _feature_aliases(name: str) -> list[str]:
    tail = name.split("·")[-1].strip() if "·" in name else name
    kind = next(
        (k for k, aliases in FEATURE_ALIASES.items()
         if name.casefold() in aliases or tail.casefold() in aliases),
        None,
    )
    return list(dict.fromkeys([*(FEATURE_ALIASES.get(kind, [])), name, tail]))


def _feature_semantic_state(clauses: list[str], name: str) -> str | None:
    aliases = _feature_aliases(name)
    state = _explicit_state(clauses, aliases)
    if state in ("absent", "replace"):
        return state
    pat = _alias_pattern(aliases)
    ba_replace = re.compile(
        pat + r"[^，。]{0,4}(?:换成|替换成|改成|改为|变为|换为)", re.I
    )
    en_replace = re.compile(
        r"\b(?:replace|change|swap|turn)\s+(?:the\s+|her\s+|his\s+)?" + pat + r"\b", re.I
    )
    ba_remove = re.compile(
        r"(?:(?:去掉|去除|移除|删除|不要|抹掉)[^，。\s]{0,3}" + pat
        + r"|" + pat + r"[^，。]{0,4}(?:去掉|去除|移除|删除|抹掉)"
        + r"|\b(?:remove|delete|erase|hide)\s+(?:the\s+|her\s+|his\s+)?" + pat + r"\b)",
        re.I,
    )
    if any(ba_replace.search(c) or en_replace.search(c) for c in clauses):
        return "replace"
    if any(ba_remove.search(c) for c in clauses):
        return "absent"
    return state


_BRACKET_FEATURE_RE = re.compile(r"[（(]\s*([^()（）]{1,48}?)\s*[)）]")


def parse_bracketed_features(
    semantic_prompt: str,
    available_features: list[str] | set[str] | tuple[str, ...] | None = None,
) -> tuple[str, list[str]]:
    """Extract ``(特征名)`` / ``（特征名）`` references from a semantic prompt.

    Matches against ``available_features`` (exact, case-insensitive, or suffix after
    ``/``/``:``/``·``). Matched tokens are stripped of their parentheses in the
    returned clean prompt so the text encoder reads natural prose, while
    unmatched parenthetical prose (e.g. ``(微笑)``) is left intact.
    """
    text = (semantic_prompt or "").strip()
    if not text or not available_features:
        return text, []
    avail = [str(f).strip() for f in available_features if str(f).strip()]
    if not avail:
        return text, []

    lookup: dict[str, str] = {}
    for feat in avail:
        lookup.setdefault(feat.casefold(), feat)
        for sep in ("/", ":", "·"):
            if sep in feat:
                tail = feat.rsplit(sep, 1)[-1].strip()
                if tail:
                    lookup.setdefault(tail.casefold(), feat)

    matched: list[str] = []

    def _replace(m: re.Match) -> str:
        raw = m.group(1).strip()
        canonical = lookup.get(raw.casefold())
        if canonical is None:
            return m.group(0)
        if canonical not in matched:
            matched.append(canonical)
        return raw

    cleaned = _BRACKET_FEATURE_RE.sub(_replace, text).strip()
    return cleaned, matched


def resolve_semantic_repaint_plan(
    selected_features: list[str],
    semantic_prompt: str,
    semantic_weight_mode: str = SEMANTIC_REPAINT_AUTO,
    available_features: list[str] | set[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Classify repaint features, parse ``(特征名)`` references, and auto-invoke features.

    1. ``(特征名)`` / ``（特征名）`` in the prompt explicitly injects that preset feature
       into the semantic repaint (works even without any painted selection mask).
    2. When the prompt explicitly excludes or replaces a painted feature (e.g.
       "把服装换成红色夹克" or "去掉帽子"), that feature's reference KV is
       suppressed (weight -> 0) while its painted mask stays active with boosted noise.
    3. When the prompt explicitly mentions another feature available in the preset,
       that feature is automatically added to ``invoked_kv``.
    """
    raw_text = (semantic_prompt or "").strip()
    clean_text, bracketed = parse_bracketed_features(raw_text, available_features)
    if not raw_text:
        return {
            "prompt": "",
            "clean_prompt": "",
            "bracketed_features": [],
            "active_kv": list(selected_features),
            "invoked_kv": [],
            "suppressed": [],
            "reasons": {},
        }
    if semantic_weight_mode != SEMANTIC_REPAINT_AUTO:
        selected_set = set(selected_features)
        invoked_manual = [f for f in bracketed if f not in selected_set]
        reasons_manual = {f: "括号指定特征" for f in bracketed}
        return {
            "prompt": clean_text,
            "clean_prompt": clean_text,
            "bracketed_features": bracketed,
            "active_kv": list(selected_features),
            "invoked_kv": invoked_manual,
            "suppressed": [],
            "reasons": reasons_manual,
        }

    clauses = [c.strip() for c in CLAUSE_SPLIT.split(clean_text) if c.strip()]
    active_kv: list[str] = []
    invoked_kv: list[str] = []
    suppressed: list[str] = []
    reasons: dict[str, str] = {}
    bracketed_set = set(bracketed)

    for name in selected_features:
        state = _feature_semantic_state(clauses, name)
        if state in ("absent", "replace"):
            suppressed.append(name)
            reasons[name] = "语义排除" if state == "absent" else "语义替换"
        else:
            active_kv.append(name)
            if name in bracketed_set:
                reasons[name] = "括号指定特征"
            else:
                reasons[name] = "语义调用参考" if state == "mention" else "保留参考"

    selected_set = set(selected_features)
    for feat in bracketed:
        if feat not in selected_set and feat not in invoked_kv:
            invoked_kv.append(feat)
            reasons[feat] = "括号指定特征"

    for feat in available_features or ():
        if feat in selected_set or feat in invoked_kv:
            continue
        state = _feature_semantic_state(clauses, feat)
        if state == "mention":
            invoked_kv.append(feat)
            reasons[feat] = "语义自动调用特征"

    return {
        "prompt": clean_text,
        "clean_prompt": clean_text,
        "bracketed_features": bracketed,
        "active_kv": active_kv,
        "invoked_kv": invoked_kv,
        "suppressed": suppressed,
        "reasons": reasons,
    }


def _run_semantic_inpaint(
    *,
    model,
    clip,
    vae,
    lora,
    adapter_path,
    stored,
    revision,
    prompts_map: dict[str, str],
    scope: ScopeSelection | None,
    plan: dict[str, Any],
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    sampler: str,
    scheduler: str,
    skip_layer: bool,
    strength: float,
    fidelity: float,
    kv_mode: str,
    memory_mode: str,
    spatial_layout: bool = True,
    base_image: torch.Tensor | None = None,
    direct_denoise: float = 0.65,
):
    """Run direct (maskless) or masked local semantic repaint with optional ``(特征名)`` KV."""
    import comfy.model_management as mm
    import torch.nn.functional as F
    from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
    from nodes import CLIPTextEncode, VAEDecode, VAEEncode, common_ksampler

    validate_controls(strength, fidelity)
    ultra_low_vram = memory_mode == MEMORY_8G_LAYER
    low_vram = memory_mode in (MEMORY_LOW_VRAM, MEMORY_BOTH, MEMORY_8G_LAYER)
    low_ram = memory_mode in (MEMORY_LOW_RAM, MEMORY_BOTH, MEMORY_8G_LAYER)
    effective_kv_mode = KV_STREAM if (low_vram or low_ram) else kv_mode
    sample_model = lora if lora is not None else model
    _dm, loaded_adapter, identity = model_identity(sample_model, adapter_path)

    active_set = set(plan["active_kv"])
    invoked_list = list(plan.get("invoked_kv") or ())
    suppressed_set = set(plan["suppressed"])
    source_names = tuple(dict.fromkeys(src.name for src in stored.sources))

    if scope is None:
        # Direct maskless semantic repaint: inject ONLY features explicitly requested in semantic prompt.
        active_weights = {feat: 1.0 for feat in invoked_list if feat in source_names}
        controls = tuple(
            Control(name, active_weights.get(name, 0.0), None)
            for name in source_names
        )
        positive_prompt = merge_positive_prompt(plan["prompt"], prompts_map, stored.sources, controls)
        layout_prompt = None
        groups = compile_groups(stored, controls, "grouped") if active_weights else ()

        with vram_novram_guard(enabled=ultra_low_vram):
            encode = CLIPTextEncode()
            positive = encode.encode(clip, positive_prompt)[0]
            negative = encode.encode(clip, DEFAULT_NEGATIVE)[0]
        if ultra_low_vram:
            release_stage_vram(unload_models=True, collect_ram=True)

        if base_image is None:
            raise ValueError("直接语义重绘需要提供底图。")
        resized = F.interpolate(
            base_image.permute(0, 3, 1, 2).float(),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1).clamp(0.0, 1.0).contiguous()
        latent = VAEEncode().encode(vae, resized)[0]
        if ultra_low_vram:
            release_stage_vram(unload_models=True, collect_ram=True)
        eff_denoise = max(0.15, min(1.0, float(direct_denoise)))

        try:
            with layer_streaming_context(sample_model, enabled=ultra_low_vram) as (run_model, _stats):
                if groups and strength > 0:
                    RT.hook_memory_release()
                    reader = PresetReader(
                        run_model, loaded_adapter, stored, revision, groups, strength, fidelity,
                        kv_mode=effective_kv_mode, stream_adapter=ultra_low_vram,
                    )
                    run_model = reader.patch(run_model)
                if skip_layer:
                    run_model = SkipLayerGuidanceDiTSimple.execute(run_model, 0.0, 1.0, "", "22").result[0]
                sampled, = common_ksampler(
                    run_model, seed, steps, cfg, sampler, scheduler, positive, negative, latent, denoise=eff_denoise
                )
            if ultra_low_vram:
                release_stage_vram(unload_models=True, collect_ram=True)
                result = decode_vae_low_vram(vae, sampled)
            else:
                result, = VAEDecode().decode(vae, sampled)
        finally:
            if low_vram or low_ram:
                RT.STORE.release() if ultra_low_vram else RT.STORE.clear()
                mm.soft_empty_cache()
                if low_ram:
                    gc.collect()
        return result, layout_prompt

    weights = scope.layer_weights or {}
    depths = dict(getattr(scope, "layer_depth", None) or {})
    all_masks = [scope[name] for name in scope]
    union_mask = torch.stack(all_masks, dim=0).amax(dim=0)

    # Build KV controls for non-suppressed active features plus any auto-invoked preset features.
    active_weights = {name: weights.get(name, 1.0) for name in scope if name in active_set}
    effective_masks = {name: scope[name] for name in scope if name in active_set}
    for feat in invoked_list:
        active_weights[feat] = 1.0
        effective_masks[feat] = union_mask
        depths.setdefault(feat, max((depths.get(n, DEFAULT_DEPTH) for n in scope), default=DEFAULT_DEPTH))

    base_controls = [
        Control(name, active_weights.get(name, 0.0), effective_masks.get(name))
        for name in source_names
    ]
    controls = select_scoped_controls(
        base_controls,
        active_weights,
        set(source_names),
        False,
        {c.name: c.strength for c in base_controls},
        None,
        layer_depth=depths or None,
    ) if active_weights else tuple(Control(name, 0.0, None) for name in source_names)

    protected = getattr(scope, "pose_protected", None)
    controls = protect_controls(controls, protected)

    positive_prompt = merge_positive_prompt(plan["prompt"], prompts_map, stored.sources, controls)
    layout_prompt = None
    if spatial_layout:
        layout_masks = {name: scope[name] for name in scope}
        for feat in invoked_list:
            layout_masks[feat] = union_mask
        layout_prompt = build_moss_layout_prompt(
            positive_prompt,
            layout_masks,
            depths,
            width,
            height,
            feature_prompts=prompts_map,
            suppressed=suppressed_set,
        )
        positive_prompt = layout_prompt

    groups = compile_groups(stored, controls, "grouped") if active_weights else ()
    ctrl_lookup = {c.name: c for c in controls}
    group_names = tuple(
        n for n in source_names
        if (ctrl_lookup[n].strength if n in ctrl_lookup else 1.0) > 0
    ) if active_weights else ()
    regional_iso = RegionalSelfAttnIsolation.from_controls(controls, height, width, mode=ISOLATION_AUTO)

    with vram_novram_guard(enabled=ultra_low_vram):
        encode = CLIPTextEncode()
        positive = encode.encode(clip, positive_prompt)[0]
        negative = encode.encode(clip, DEFAULT_NEGATIVE)[0]
    if ultra_low_vram:
        release_stage_vram(unload_models=True, collect_ram=True)

    draft_img, blend, latent = draft_latent(vae, scope.layout, all_masks, width, height)
    if ultra_low_vram:
        release_stage_vram(unload_models=True, collect_ram=True)
    locked = None
    if protected is not None:
        locked = align_protection(protected, width, height)
        blend = blend.masked_fill(locked, 0)
        latent["noise_mask"] = blend[..., 0].contiguous()

    effective_noise = dict(scope.layer_noise or {})
    for name in suppressed_set:
        effective_noise[name] = max(float(effective_noise.get(name, 0.0) or 0.0), _SUPPRESSED_MIN_NOISE)
    noise_masks = {name: scope[name] for name in scope if float(effective_noise.get(name, 0.0) or 0.0) > 0}
    if noise_masks:
        apply_layer_noise(latent, noise_masks, effective_noise, seed, width, height, protected=locked)

    try:
        with layer_streaming_context(sample_model, enabled=ultra_low_vram) as (run_model, _stats):
            if groups and strength > 0:
                RT.hook_memory_release()
                reader = PresetReader(
                    run_model, loaded_adapter, stored, revision, groups, strength, fidelity,
                    kv_mode=effective_kv_mode, stream_adapter=ultra_low_vram,
                    group_names=group_names, regional_isolation=regional_iso,
                )
                run_model = reader.patch(run_model)
            if skip_layer:
                run_model = SkipLayerGuidanceDiTSimple.execute(run_model, 0.0, 1.0, "", "22").result[0]
            sampled, = common_ksampler(
                run_model, seed, steps, cfg, sampler, scheduler, positive, negative, latent, denoise=scope.denoise
            )
        if ultra_low_vram:
            release_stage_vram(unload_models=True, collect_ram=True)
            result = decode_vae_low_vram(vae, sampled)
        else:
            result, = VAEDecode().decode(vae, sampled)
        result = retain_protected_pixels(draft_img, result, blend, locked)
    finally:
        if low_vram or low_ram:
            RT.STORE.release() if ultra_low_vram else RT.STORE.clear()
            mm.soft_empty_cache()
            if low_ram:
                gc.collect()
    return result, layout_prompt


class MossRepaintStudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        import comfy.samplers as samplers

        preset_dir, adapter_dir = _directories()
        available = [p.name for p in sorted(preset_dir.glob("*.safetensors")) if p.is_file()]
        adapters = _choices(adapter_dir)
        return io.Schema(
            node_id="MossRepaintStudio",
            display_name="MOSS 重绘工作台",
            category="MOSS/核心",
            description=(
                "在节点内直接显示底图，涂选或按提示词自动生成选区；"
                "支持无提示词特征重绘与路线 A 语义局部重绘，自动抑制与语义冲突的旧特征，蒙版外硬保留底图。"
            ),
            is_output_node=True,
            inputs=[
                io.Model.Input("model", display_name="MOSS-Image 模型"),
                io.Clip.Input("clip", display_name="MOSS 文本编码器"),
                io.Vae.Input("vae", display_name="FLUX.2 VAE"),
                io.Model.Input("lora", optional=True, display_name="LoRA"),
                io.Combo.Input("preset", [NEW_PRESET, *available], default=available[0] if available else NEW_PRESET,
                               display_name="角色预设"),
                io.Combo.Input("adapter", adapters or [""], default=adapters[0] if adapters else "",
                               display_name="SnapRef 适配器"),
                io.String.Input("base_file", default="", optional=True, advanced=True),
                io.Int.Input("canvas_width", default=384, min=64, max=1024, advanced=True),
                io.Int.Input("canvas_height", default=576, min=64, max=1024, advanced=True),
                io.Float.Input("feather", default=4.0, min=0.0, max=32.0, step=1.0, display_name="羽化（像素）"),
                io.String.Input("scope_layers", default="", optional=True, advanced=True),
                io.Float.Input("layout_denoise", default=0.75, min=0.1, max=1.0, step=0.05,
                               display_name="局部重绘强度"),
                io.Int.Input("width", default=384, min=16, max=8192, step=16, display_name="宽度"),
                io.Int.Input("height", default=576, min=16, max=8192, step=16, display_name="高度"),
                io.Int.Input("seed", default=32, min=0, max=0xffffffffffffffff, control_after_generate=True,
                             display_name="种子"),
                io.Int.Input("steps", default=14, min=1, max=100, display_name="采样步数"),
                io.Float.Input("cfg", default=4.0, min=0.0, max=30.0, step=0.1, display_name="CFG"),
                io.Combo.Input("sampler", list(samplers.KSampler.SAMPLERS), default="euler", advanced=True,
                               display_name="采样器"),
                io.Combo.Input("scheduler", list(samplers.KSampler.SCHEDULERS), default="simple", advanced=True,
                               display_name="调度器"),
                io.Boolean.Input("skip_layer", default=False, advanced=True, display_name="跳层引导"),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.05, display_name="参考强度"),
                io.Float.Input("fidelity", default=1.0, min=0.0, max=1.0, step=0.05, display_name="参考保真"),
                io.Int.Input("token_per_image", default=1024, min=64, max=8192, step=32, advanced=True,
                             display_name="Token/张"),
                io.Combo.Input("kv_mode", KV_MODES, default=KV_AUTO, optional=True, advanced=True,
                               display_name="预设显存模式"),
                io.Combo.Input("memory_mode", MEMORY_MODES, default=MEMORY_AUTO, optional=True,
                               display_name="内存/显存模式"),
                io.String.Input("filename_prefix", default="MOSS-Unified/repaint", optional=True, advanced=True,
                                display_name="输出文件名前缀"),
                io.String.Input("semantic_prompt", default="", multiline=True, optional=True,
                                display_name="语义重绘提示词"),
                io.Combo.Input("semantic_weight_mode", SEMANTIC_REPAINT_MODES, default=SEMANTIC_REPAINT_AUTO,
                               optional=True, display_name="语义权重策略"),
                MossPresetConfigType.Input("preset_config", optional=True, display_name="预设配置"),
                io.Boolean.Input("spatial_layout", default=True, optional=True, display_name="空间布局引导"),
            ],
            outputs=[io.Image.Output(display_name="重绘图片")],
        )

    @classmethod
    def fingerprint_inputs(cls, preset=None, adapter=None, base_file="", scope_layers="",
                           semantic_prompt="", semantic_weight_mode=SEMANTIC_REPAINT_AUTO,
                           preset_config=None, **kwargs):
        from .model_bridge import file_revision
        from .scope_image_library import resolve_scope_image

        try:
            preset_dir, adapter_dir = _directories()
            adapter_path = _existing(adapter_dir, adapter)
            adapter_rev = (str(adapter_path), file_revision(adapter_path) if adapter_path.is_file() else None)
            if is_preset_bundle(preset_config):
                preset_rev = (preset_config.name, preset_config.revisions)
            else:
                p = _existing(preset_dir, preset)
                preset_rev = (str(p), file_revision(p) if p.is_file() else None)
            base_rev = file_revision(resolve_scope_image(base_file)) if base_file else None
            return preset_rev, adapter_rev, base_file, base_rev, scope_layers, semantic_prompt, semantic_weight_mode
        except (AttributeError, TypeError, ValueError, OSError):
            return float("nan")

    @classmethod
    def execute(cls, model, clip, vae, preset, adapter, base_file="", canvas_width=384, canvas_height=576,
                feather=4.0, scope_layers="", layout_denoise=0.75, width=384, height=576, seed=32,
                steps=14, cfg=4.0, sampler="euler", scheduler="simple", skip_layer=False,
                strength=1.0, fidelity=1.0, token_per_image=1024, kv_mode=KV_AUTO,
                memory_mode=MEMORY_AUTO, filename_prefix="MOSS-Unified/repaint", lora=None,
                semantic_prompt="", semantic_weight_mode=SEMANTIC_REPAINT_AUTO,
                preset_config=None, spatial_layout=True) -> io.NodeOutput:
        using_config = is_preset_bundle(preset_config)
        if not using_config and (not preset or preset == NEW_PRESET):
            raise ValueError("请先连接「MOSS 预设管理」或选择已保存的角色预设。")
        if not base_file:
            raise ValueError("请先选择底图：可点「选择底图」使用历史出图或输入图片，也可上传底图。")

        preset_dir, adapter_dir = _directories()
        if using_config:
            available = set(preset_config.feature_names())
        else:
            path = _existing(preset_dir, preset)
            info = summarize_preset(path)
            available = {feature["name"] for feature in info.get("features", [])}

        try:
            entries = json.loads(scope_layers or "[]")
        except json.JSONDecodeError as exc:
            raise ValueError("重绘选区数据无效，请重新涂抹并保存。") from exc
        if not isinstance(entries, list):
            raise ValueError("重绘选区数据无效，请重新涂抹并保存。")
        selected = []
        for row in entries:
            if not isinstance(row, dict):
                raise ValueError("重绘选区数据无效，请重新涂抹并保存。")
            name = str(row.get("name", "")).strip()
            if row.get("png") and row.get("enabled", True) and float(row.get("strength", 1.0) or 0) > 0:
                if name not in available:
                    raise ValueError(f"预设中没有特征「{name}」。可用特征：{'、'.join(sorted(available))} 或直接涂抹角色区域。")
                selected.append(name)
        direct_semantic = not selected and bool((semantic_prompt or "").strip())
        if not selected and not direct_semantic:
            raise ValueError("请直接输入语义重绘提示词（可用 (特征名) 引入特征），或在画布上涂抹重绘区域。")
        if width < 16 or height < 16 or width % 16 or height % 16:
            raise ValueError("宽、高至少为 16，且必须为 16 的倍数。")

        scope = None
        base_img_tensor = None
        if selected:
            if not (64 <= canvas_width <= 1024 and 64 <= canvas_height <= 1024):
                raise ValueError("画布宽高需要在 64 到 1024 像素之间。")
            if not same_aspect(canvas_width, canvas_height, width, height):
                raise ValueError("画布宽高比与生图宽高比不一致。请把宽度/高度调回与底图相同比例，或重新载入底图同步画布尺寸。")
            scope_out = MossFeatureScope.execute(
                feature=selected[0], canvas_width=canvas_width, canvas_height=canvas_height,
                feather=feather, scope_png="", layout_file=base_file, layout_denoise=layout_denoise,
                scope_layers=scope_layers, layout_mode=LOCAL_MODE, unpainted_mode=ONLY_DRAWN,
                pose_protection="", layout_image=None, pose_sketch=None, subject_scope="",
            )
            scope = scope_out.result[0]
            if not scope:
                raise ValueError("请先在画布上涂抹要重绘的区域，至少启用一个特征图层。")
        else:
            from .scope_image_library import read_scope_image
            base_img_tensor = read_scope_image(base_file)

        plan = resolve_semantic_repaint_plan(
            selected, semantic_prompt, semantic_weight_mode, available_features=available
        )
        previous_ui: dict[str, Any] = {}
        layout_prompt_used: str | None = None

        if direct_semantic or plan["suppressed"] or plan.get("invoked_kv"):
            adapter_path = _existing(adapter_dir, adapter)
            sample_model = lora if lora is not None else model
            _dm, loaded_adapter, identity = model_identity(sample_model, adapter_path)
            if using_config:
                stored, cfg_rev, prompts_map, _defaults = preset_config.assemble(lazy=True, expected_identity=identity)
                revision = (preset_config.name, loaded_adapter.token, cfg_rev)
            else:
                path = _existing(preset_dir, preset)
                stored = load_preset(path, lazy=True)
                from .model_bridge import file_revision as _frev
                revision = (path.resolve(), loaded_adapter.token, _frev(path))
                prompts_map = load_preset_prompts(preset_dir, preset)
            result, layout_prompt_used = _run_semantic_inpaint(
                model=model, clip=clip, vae=vae, lora=lora, adapter_path=adapter_path,
                stored=stored, revision=revision, prompts_map=prompts_map, scope=scope, plan=plan,
                width=width, height=height, seed=seed, steps=steps, cfg=cfg, sampler=sampler,
                scheduler=scheduler, skip_layer=skip_layer, strength=strength, fidelity=fidelity,
                kv_mode=kv_mode, memory_mode=memory_mode, spatial_layout=bool(spatial_layout),
                base_image=base_img_tensor, direct_denoise=layout_denoise,
            )
        else:
            if plan["prompt"]:
                prompt = plan["prompt"]
                scope.use_spatial_layout = bool(spatial_layout)
            elif using_config:
                prompt = "" if any((item.get("prompt") or "").strip() for item in preset_config.items if item["alias"] in selected) else DEFAULT_PROMPT
                scope.use_spatial_layout = bool(spatial_layout) and len(selected) > 1
            else:
                prompts = load_preset_prompts(preset_dir, preset)
                prompt = "" if any(prompts.get(name, "").strip() for name in selected) else DEFAULT_PROMPT
                scope.use_spatial_layout = bool(spatial_layout) and len(selected) > 1

            generated = MossCharacterPresetImage.execute(
                model=model, clip=clip, vae=vae, preset=preset, new_name="", adapter=adapter,
                prompt=prompt, negative_prompt=DEFAULT_NEGATIVE, width=width, height=height, seed=seed,
                steps=steps, cfg=cfg, sampler=sampler, scheduler=scheduler, skip_layer=skip_layer,
                strength=strength, fidelity=fidelity, token_per_image=token_per_image,
                preset_strengths="{}", warmup=False, lora=lora, reference=None, temporary=False,
                feature_prompts="{}", semantic_weight_mode="手动", feature_scope=scope,
                project_mode=EXPERIMENTAL_MODE, pose_positive=None, pose_negative=None, pose_image=None,
                kv_mode=kv_mode, memory_mode=memory_mode, generation_control=None,
                preset_config=preset_config if using_config else None,
            )
            result = generated.result[0]
            previous_ui = getattr(generated, "ui", None) or {}
            if "moss_spatial_layout" in previous_ui:
                layout_prompt_used = previous_ui["moss_spatial_layout"][0]

        from .edit_engine import save_edit_output
        saved = save_edit_output(result, filename_prefix, width, height, default_prefix="MOSS-Unified/repaint")

        payload: dict[str, Any] = {
            "moss_repaint_image": [{"filename": saved["filename"], "subfolder": saved["subfolder"], "type": saved["type"]}],
            "moss_repaint_saved": [saved["ref"]],
            "moss_scoped_features": list(selected),
            "moss_scope_mode": [LOCAL_MODE],
        }
        if plan["prompt"]:
            payload["moss_semantic_repaint"] = [{
                "prompt": plan["prompt"],
                "active_kv": plan["active_kv"],
                "invoked_kv": plan.get("invoked_kv", []),
                "suppressed": plan["suppressed"],
                "reasons": plan["reasons"],
            }]
        if getattr(scope, "layer_depth", None):
            payload["moss_scope_depths"] = [dict(scope.layer_depth)]
        if layout_prompt_used:
            payload["moss_spatial_layout"] = [layout_prompt_used]
        for key in ("moss_scope_notice", "moss_scope_autofixed", "moss_memory_mode", "moss_kv_cache"):
            if key in previous_ui:
                payload[key] = previous_ui[key]
        logging.info("MOSS repaint saved %s", saved["ref"])
        return io.NodeOutput(result, ui=payload)
