from __future__ import annotations

import torch
import logging
import gc
from comfy_api.latest import io, ui

from ._snapref.core import runtime as RT
from .feature_annotations import Control
from .feature_scope import MossScope, apply_scope, compatible_scope, select_subject_scope
from .generation_control import MossGenerationControlType
from .preset_manager import MossPresetConfigType, PresetBundle, is_preset_bundle
from .character_store import create_character, save_feature_preset, save_preset_config, validate_name
from .scope_policy import KEEP_UNPAINTED, LOCAL_MODE, ONLY_DRAWN, TEXT_MODE, select_scoped_controls
from .regional_isolation import ISOLATION_AUTO, RegionalSelfAttnIsolation
from .spatial_layout import build_moss_layout_prompt
from .scope_draft import apply_layer_noise, draft_latent
from .pose_protection import align_protection, protect_controls, retain_protected_pixels
from .semantic_weights import recommend_weights
from .feature_prompts import apply_pose_guidance, fill_preset_prompts, load_preset_prompts, merge_positive_prompt, resolve_prompts
from .model_bridge import (KV_AUTO, KV_MODES, KV_RESIDENT, KV_STREAM, MEMORY_8G_LAYER, MEMORY_AUTO, MEMORY_BOTH,
                           MEMORY_LOW_RAM, MEMORY_LOW_VRAM, MEMORY_MODES, PresetReader, compile_groups,
                           file_revision, model_identity, validate_controls)
from .base_layer_offload import (decode_vae_low_vram, layer_streaming_context,
                                 release_stage_vram, vram_novram_guard)
from .blackwell_accel import rtx50_accel_context
from .moss_refs import MossRefs, read_payload
from .nodes import _choices, _directories, _existing
from .reference_cards import collect_card_sources, feature_categories, feature_descriptions, feature_groups, feature_previews, parse_cards
from .reference_appearance import describe_sources
from .reference_slots import apply_preset_strengths
from .scope_conflicts import restore_muted_scope_features, scope_repair_message
from .unified_presets import NEW_PRESET, preset_path, update_preset
from .workflow_stage import requested_stage_inputs, require_saved_preset
from .project_mode import EXPERIMENTAL_MODE, SIMPLE_MODE, SUBJECT, subject_preset


class MossCharacterPresetImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        import comfy.samplers as samplers

        preset_dir, adapter_dir = _directories()
        available = [p.name for p in sorted(preset_dir.glob("*.safetensors")) if p.is_file()]
        return io.Schema(
            node_id="MossCharacterPresetImage",
            display_name="MOSS 角色预设生图",
            category="MOSS/核心",
            description="先从参考图提取特征并保存预设，然后选择已保存的预设，连接作用域并生图。普通生图只读预设。",
            is_output_node=True,
            inputs=[
                io.Model.Input("model", display_name="MOSS-Image 模型"),
                io.Clip.Input("clip", display_name="MOSS 文本编码器"),
                io.Vae.Input("vae", display_name="FLUX.2 VAE"),
                io.Model.Input("lora", optional=True, display_name="LoRA"),
                MossRefs.Input("reference", lazy=True, optional=True, display_name="图片"),
                io.Combo.Input("preset", [NEW_PRESET, *available], display_name="角色预设"),
                io.String.Input("new_name", default="Mira", display_name="新建名称"),
                io.Combo.Input("adapter", _choices(adapter_dir), display_name="SnapRef 适配器"),
                io.String.Input("prompt", multiline=True, display_name="提示词"),
                io.String.Input("negative_prompt", multiline=True, default="", display_name="负面提示词"),
                io.Int.Input("width", default=832, min=16, max=8192, step=16, display_name="宽度"),
                io.Int.Input("height", default=1216, min=16, max=8192, step=16, display_name="高度"),
                io.Int.Input("seed", default=42, min=0, max=0xffffffffffffffff, control_after_generate=True,
                             display_name="种子"),
                io.Int.Input("steps", default=28, min=1, max=100, display_name="采样步数"),
                io.Float.Input("cfg", default=4.0, min=0.0, max=30.0, step=0.1, display_name="CFG"),
                io.Combo.Input("sampler", list(samplers.KSampler.SAMPLERS), default="euler", advanced=True,
                               display_name="采样器"),
                io.Combo.Input("scheduler", list(samplers.KSampler.SCHEDULERS), default="simple", advanced=True,
                               display_name="调度器"),
                io.Boolean.Input("skip_layer", default=True, advanced=True, display_name="跳层引导"),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.05, display_name="参考强度"),
                io.Float.Input("fidelity", default=1.0, min=0.0, max=1.0, step=0.05, display_name="参考保真"),
                io.Int.Input("token_per_image", default=512, min=64, max=8192, step=32,
                             advanced=True, display_name="Token/张"),
                io.String.Input("preset_strengths", default="{}", optional=True, advanced=True,
                                display_name="预设特征强度数据"),
                io.Boolean.Input("warmup", default=False, optional=True, advanced=True, display_name="提取并保存预设"),
                io.Boolean.Input("temporary", default=False, optional=True, display_name="临时使用参考图（不保存）"),
                io.String.Input("feature_prompts", default="{}", optional=True, advanced=True,
                                display_name="预设特征提示词数据"),
                io.Combo.Input("semantic_weight_mode", ["手动", "MOSS 智能调权（实验）"], default="手动",
                               optional=True, display_name="特征权重模式"),
                MossScope.Input("feature_scope", lazy=True, optional=True, display_name="特征作用域"),
                io.Combo.Input("project_mode", [EXPERIMENTAL_MODE, SIMPLE_MODE], default=EXPERIMENTAL_MODE,
                               optional=True, display_name="项目模式"),
                io.Conditioning.Input("pose_positive", optional=True, lazy=True, display_name="骨架正面条件"),
                io.Conditioning.Input("pose_negative", optional=True, lazy=True, display_name="骨架负面条件"),
                io.Image.Input("pose_image", optional=True, lazy=True, display_name="骨架图（自动读取预设外观）"),
                io.Combo.Input("kv_mode", KV_MODES, default=KV_AUTO, optional=True, advanced=True,
                               display_name="预设显存模式"),
                io.Combo.Input("memory_mode", MEMORY_MODES, default=MEMORY_AUTO, optional=True,
                               display_name="内存/显存模式"),
                MossGenerationControlType.Input("generation_control", optional=True, lazy=True, display_name="生成控制"),
                MossPresetConfigType.Input("preset_config", optional=True, lazy=True, display_name="预设配置"),
                io.String.Input("save_character", default="", optional=True, advanced=True, display_name="保存到角色目录"),
                io.Boolean.Input("rtx50_accel", default=False, optional=True, display_name="50系加速优化"),
            ],
            outputs=[io.Image.Output(display_name="图片")],
        )

    @classmethod
    def check_lazy_status(cls, preset=None, warmup=False, temporary=False,
                          reference=..., feature_scope=..., pose_positive=..., pose_negative=..., pose_image=...,
                          generation_control=..., preset_config=..., **kwargs):
        config_connected = preset_config is not ...
        needed = requested_stage_inputs(new_preset=(preset == NEW_PRESET and not config_connected), saving=warmup,
                                        temporary=temporary, reference=reference, feature_scope=feature_scope)
        if not warmup and preset_config is None:
            needed.append("preset_config")
        if not warmup and (preset != NEW_PRESET or config_connected):
            needed += [name for name, value in (("pose_positive", pose_positive), ("pose_negative", pose_negative),
                                                ("pose_image", pose_image), ("generation_control", generation_control))
                       if value is None]
        return needed

    @classmethod
    def fingerprint_inputs(cls, preset=None, new_name=None, adapter=None, reference=None, preset_config=None, **kwargs):
        preset_dir, adapter_dir = _directories()
        try:
            adapter_path = _existing(adapter_dir, adapter)
            adapter_rev = (str(adapter_path), file_revision(adapter_path) if adapter_path.is_file() else None)
            payload = reference if isinstance(reference, dict) else {}
            if is_preset_bundle(preset_config):
                return (preset_config.name, preset_config.revisions, adapter_rev), tuple(payload.get("revisions") or ())
            paths = [preset_path(preset_dir, preset, new_name), adapter_path]
            revisions = tuple((str(path), file_revision(path) if path.is_file() else None) for path in paths)
            prompts = load_preset_prompts(preset_dir, paths[0].name)
            return revisions, tuple(payload.get("revisions") or ()), tuple(sorted(prompts.items()))
        except (AttributeError, TypeError, ValueError, OSError):
            return float("nan")

    @classmethod
    def execute(cls, model, clip, vae, preset, new_name, adapter, prompt, negative_prompt,
                width, height, seed, steps, cfg, sampler, scheduler,
                skip_layer, strength, fidelity, token_per_image, preset_strengths="{}",
                warmup=False, lora=None, reference=None, temporary=False,
                feature_prompts="{}", semantic_weight_mode="手动", feature_scope=None,
                project_mode=EXPERIMENTAL_MODE, pose_positive=None, pose_negative=None, pose_image=None,
                kv_mode=KV_AUTO, memory_mode=MEMORY_AUTO, generation_control=None,
                preset_config=None, save_character="", rtx50_accel=False) -> io.NodeOutput:
        import comfy.model_management as mm
        from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
        from nodes import CLIPTextEncode, VAEDecode, common_ksampler

        using_config = is_preset_bundle(preset_config) and not warmup
        if not using_config:
            require_saved_preset(new_preset=preset == NEW_PRESET and not (warmup and save_character.strip()), saving=warmup)
        if not warmup:
            validate_controls(strength, fidelity)
            if width < 16 or height < 16 or width % 16 or height % 16:
                raise ValueError("宽、高至少为 16，且必须为 16 的倍数。")
        from .vlm_mask_painter import register_runtime_clip
        register_runtime_clip(clip)
        cards, images, masks = read_payload(reference if warmup or temporary else None)
        simple = project_mode == SIMPLE_MODE
        if simple and (warmup or temporary) and preset != NEW_PRESET and not save_character.strip():
            raise ValueError("请在简略模式下选择新建预设来提取主体，避免把主体写入已有的多特征预设。")
        sources = collect_card_sources(cards, images, masks, subject_only=simple) if cards or (simple and images) else ()
        categories = feature_categories(cards)
        manual_descriptions = feature_descriptions(cards) if cards else {}
        inherited_groups = feature_groups(cards) if cards else {}
        inherited_previews = feature_previews(cards) if cards else {}
        if (warmup or temporary) and not sources:
            raise ValueError("请先连接参考图，启用图片并选择要保存的特征。")
        preset_dir, adapter_dir = _directories()
        path = _existing(adapter_dir, adapter)
        ultra_low_vram = memory_mode == MEMORY_8G_LAYER
        low_vram = memory_mode in (MEMORY_LOW_VRAM, MEMORY_BOTH, MEMORY_8G_LAYER)
        low_ram = memory_mode in (MEMORY_LOW_RAM, MEMORY_BOTH, MEMORY_8G_LAYER)
        effective_kv_mode = KV_STREAM if (low_vram or low_ram) else kv_mode
        sample_model = lora if lora is not None else model
        dm, loaded_adapter, identity = model_identity(sample_model, path)

        config_prompts: dict[str, str] = {}
        config_default_strengths: dict[str, float] = {}
        if warmup and save_character.strip():
            # Save each extracted feature as its own .safetensors file inside characters/<save_character>/features/.
            # Bake ONE feature at a time so multi-view / high-precision augmentation never allocates a 10+ GB monolith!
            from dataclasses import replace as _replace
            import gc
            import comfy.model_management as mm
            import comfy.utils
            import folder_paths
            from comfy_execution.graph import ExecutionBlocker
            from .feature_prepare import auto_allocate_token_budget, prepare_sources
            from .model_bridge import bake_prepared
            from .preset_io import CharacterPreset

            char_name = validate_name(save_character.strip(), "角色名称")
            create_character(preset_dir, char_name)
            descriptions: dict[str, str] = {}
            try:
                descriptions = describe_sources(sources, folder_paths.models_dir, adapter_dir.parent, categories=categories)
            except (RuntimeError, OSError) as exc:
                logging.warning("MOSS saved character %s features without auto descriptions: %s", char_name, exc)

            sources_by_feat: dict[str, list[Any]] = {}
            for src in sources:
                sources_by_feat.setdefault(src.name, []).append(src)
            all_card_previews: list[str] = []
            for card in (cards or {}).values():
                if isinstance(card, dict) and card.get("enabled", True) and card.get("file"):
                    ref = f"input:{str(card['file']).strip()}"
                    if ref not in all_card_previews:
                        all_card_previews.append(ref)
            saved_items = []
            saved_feat_names: list[str] = []
            already_quantized: set[str] = set()
            auto_quant_limit = 4 * 1024 ** 3  # 4 GiB
            mv_modes = {
                str(c.get("multiview_mode") or "off")
                for c in (cards or {}).values()
                if isinstance(c, dict) and c.get("enabled", True)
            }
            any_mv = bool(mv_modes & {"standard", "high"})
            high_mv = "high" in mv_modes
            pbar = comfy.utils.ProgressBar(max(1, len(sources_by_feat)))
            total_saved_bytes = 0
            total_orig_bytes = 0
            for feat_name, raw_feat_sources in sources_by_feat.items():
                prepared_feat = prepare_sources(raw_feat_sources)
                # Keep per-feature CPU RAM allocation well under ~1.5 GB so 16GB RAM hosts never OOM
                # even when MOSS + Qwen3.5 are resident in system RAM.
                per_feat_cap = 2560 if any_mv else min(3072, max(token_per_image * 3, 2048))
                prepared_feat = auto_allocate_token_budget(prepared_feat, per_feat_cap)
                actual_tokens = sum(
                    int(torch.cat([idx for _, _, idx in p.selections]).unique().numel())
                    for p in prepared_feat
                )
                budget = max(actual_tokens, min(token_per_image * len(prepared_feat), per_feat_cap))
                baked_feat = bake_prepared(
                    sample_model, vae, prepared_feat, budget, (dm, loaded_adapter, identity),
                    low_vram_model=ultra_low_vram,
                )
                group_name = char_name
                raw_stored = feat_name if feat_name.startswith(group_name) else f"{group_name}{feat_name}"
                stored_feat_name = validate_name(raw_stored, "特征名称")
                remapped = tuple(_replace(s, name=stored_feat_name) for s in baked_feat.sources)
                single = CharacterPreset(baked_feat.kv, remapped, identity, token_counts=baked_feat.token_counts)
                del baked_feat, prepared_feat
                if high_mv and single.kv.shape[3] >= 64:
                    from .kv_distill import merge_redundant_tokens
                    single = merge_redundant_tokens(single, threshold=0.97)
                info = save_feature_preset(
                    preset_dir,
                    char_name,
                    stored_feat_name,
                    single,
                    prompt=manual_descriptions.get(feat_name) or descriptions.get(feat_name),
                    group=group_name,
                    previews=inherited_previews.get(feat_name) or all_card_previews or None,
                )
                # Free the BF16 KV tensor BEFORE loading/quantizing from disk to keep peak RAM minimal!
                del single
                gc.collect()
                mm.soft_empty_cache()

                feat_bytes = int(info.get("storage_bytes") or 0)
                total_orig_bytes += feat_bytes
                if any_mv or feat_bytes > auto_quant_limit:
                    from .character_store import distill_stored_feature
                    from .kv_distill import DISTILL_FP8
                    q_res = distill_stored_feature(
                        preset_dir, char_name, stored_feat_name, "distill",
                        mode=DISTILL_FP8, keep_backup=False,
                    )
                    feat_bytes = int(q_res.get("storage_bytes") or feat_bytes)
                    already_quantized.add(stored_feat_name)
                    gc.collect()
                total_saved_bytes += feat_bytes
                saved_feat_names.append(stored_feat_name)
                saved_items.append({
                    "character": char_name, "feature": stored_feat_name, "alias": stored_feat_name,
                    "enabled": True, "weight": 1.0, "prompt": "",
                })
                pbar.update(1)

            auto_quant_notice = ""
            if any_mv and already_quantized:
                auto_quant_notice = (
                    f"3D多视角已自动 FP8 量化：{total_orig_bytes / (1024 ** 3):.2f} GB → "
                    f"{total_saved_bytes / (1024 ** 3):.2f} GB"
                )
            elif total_saved_bytes > auto_quant_limit:
                from .character_store import distill_stored_feature, feature_file_path
                from .kv_distill import DISTILL_FP8
                after_bytes = 0
                for sfn in saved_feat_names:
                    if sfn in already_quantized:
                        fp_cur = feature_file_path(preset_dir, char_name, sfn)
                        after_bytes += fp_cur.stat().st_size if fp_cur.is_file() else 0
                        continue
                    q_res = distill_stored_feature(
                        preset_dir, char_name, sfn, "distill",
                        mode=DISTILL_FP8, keep_backup=False,
                    )
                    after_bytes += int(q_res.get("storage_bytes") or 0)
                    gc.collect()
                auto_quant_notice = (
                    f"超 4GB 已自动 FP8 量化：{total_saved_bytes / (1024 ** 3):.2f} GB → "
                    f"{after_bytes / (1024 ** 3):.2f} GB"
                )

            cfg_name = validate_name((new_name or "").strip() or char_name, "预设配置名称")
            save_preset_config(preset_dir, cfg_name, {"characters": [char_name], "items": saved_items})
            ui_payload = {
                "moss_saved_character": [char_name],
                "moss_saved_config": [cfg_name],
                "moss_saved_features": [len(saved_items)],
            }
            if auto_quant_notice:
                ui_payload["moss_auto_quantized"] = [auto_quant_notice]
            return io.NodeOutput(ExecutionBlocker(None), ui=ui_payload)

        if using_config:
            stored, cfg_rev, config_prompts, config_default_strengths = preset_config.assemble(
                lazy=True, expected_identity=identity
            )
            revision = (preset_config.name, loaded_adapter.token, cfg_rev)
            preset_key = preset_config.name
        else:
            target = preset_path(preset_dir, preset, new_name)
            preset_key = target.name
            stored, revision = update_preset(target, preset == NEW_PRESET, sample_model, vae,
                                             (dm, loaded_adapter, identity), sources, None, token_per_image,
                                             persist=warmup, lazy_kv=True, low_vram_model=ultra_low_vram)
            if warmup:
                import folder_paths
                from comfy_execution.graph import ExecutionBlocker
                info = {"moss_saved": [target.name]}
                existing = load_preset_prompts(preset_dir, target.name)
                pending = [source for source in sources if source.name not in existing]
                if pending:
                    try:
                        descriptions = describe_sources(
                            pending, folder_paths.models_dir, adapter_dir.parent, categories=categories
                        )
                        added = fill_preset_prompts(preset_dir, target.name, descriptions)
                        if added:
                            info["moss_appearance_saved"] = [added]
                        elif not descriptions:
                            info["moss_appearance_notice"] = ["参考图中未识别到可靠的外观标签。"]
                    except (RuntimeError, OSError) as exc:
                        logging.warning("MOSS saved %s without reference descriptions: %s", target.name, exc)
                        info["moss_appearance_notice"] = [str(exc)]
                return io.NodeOutput(ExecutionBlocker(None), ui=info)
        if generation_control is not None:
            scoped = generation_control.scope(width, height)
            if scoped is not None:
                if feature_scope is not None:
                    raise ValueError("请在「生成控制」与旧版「特征作用域」之间选择一个作用域来源。")
                feature_scope = scoped
            if generation_control.joints:
                if any(value is not None for value in (pose_image, pose_positive, pose_negative)):
                    raise ValueError("请在「生成控制」与旧版骨架连线之间选择一个骨架来源。")
                from nodes import LoraLoaderModelOnly

                pose_image = generation_control.pose_image(width, height)
                sample_model, = LoraLoaderModelOnly().load_lora_model_only(
                    sample_model, generation_control.pose_lora, generation_control.pose_strength)
        supplied_conditions = pose_positive is not None or pose_negative is not None
        direct_pose = pose_image is not None or supplied_conditions
        if pose_image is not None and supplied_conditions:
            raise ValueError("请在「骨架图」和已编码的骨架条件之间选择一种接法。")
        if supplied_conditions and (pose_positive is None or pose_negative is None):
            raise ValueError("同次采样需要同时连接骨架正面和负面条件。")
        skipped_scope = ()
        if simple:
            try:
                stored, original = subject_preset(stored)
            except ValueError as exc:
                if using_config:
                    raise ValueError(
                        "当前生图节点处于「简易模式」（仅支持单主体预设），而预设管理中组合的是自定义/多角色特征；"
                        "请将生图节点顶部模式切换为「实验模式」后再运行。"
                    ) from exc
                raise
            requested_scope = feature_scope
            feature_scope = select_subject_scope(feature_scope, original)
            if requested_scope and feature_scope is None:
                skipped_scope = tuple(requested_scope)
        elif getattr(feature_scope, "subject", None) is not None and not feature_scope:
            feature_scope = None
            skipped_scope = (SUBJECT,)
        else:
            feature_scope, skipped_scope = compatible_scope(feature_scope, stored.sources)
        source_names = tuple(dict.fromkeys(source.name for source in stored.sources))
        gc_strengths = (
            generation_control.resolved_strengths(source_names, config_default_strengths)
            if generation_control is not None and hasattr(generation_control, "resolved_strengths")
            else None
        )
        if simple:
            controls = [Control(SUBJECT, 1.0, None)]
        elif gc_strengths is not None:
            controls = [Control(name, gc_strengths[name], None) for name in source_names]
        elif using_config:
            controls = [Control(name, float(config_default_strengths.get(name, 1.0)), None) for name in source_names]
        else:
            controls = apply_preset_strengths(preset_strengths or "{}", preset_key, stored.sources, ())
        gc_semantic = getattr(generation_control, "semantic_weight_mode", None) if generation_control is not None else None
        effective_semantic_mode = (
            gc_semantic
            if gc_semantic == "MOSS 智能调权（实验）" or (gc_semantic and getattr(generation_control, "feature_controls", None))
            else semantic_weight_mode
        )
        manual_strengths = {control.name: control.strength for control in controls}
        controls = apply_scope(controls, stored.sources, feature_scope, width, height)
        draft = getattr(feature_scope, "layout", None)
        if direct_pose and draft is not None:
            raise ValueError("请把作用域切到「仅蒙版（文生图）」后，再使用骨架条件。")
        scope_autofixed = ()
        if feature_scope:
            manual_strengths, controls, scope_autofixed = restore_muted_scope_features(
                feature_scope, manual_strengths, controls)
        if draft is not None:
            if strength <= 0:
                raise ValueError("局部重绘未启动：生图节点的「参考强度」为 0。请把「参考强度」调到 1.0 左右，"
                                 "或在作用域节点里移除局部重绘底图。")
        semantic_report = None
        if not simple and effective_semantic_mode == "MOSS 智能调权（实验）":
            base = {control.name: control for control in controls}
            semantic_report = recommend_weights(clip, prompt, (source.name for source in stored.sources))
            controls = []
            for name, judgment in semantic_report.items():
                previous = base.get(name)
                weight = (previous.strength if previous else 1.0) * judgment["coefficient"]
                judgment["weight"] = round(weight, 4)
                controls.append(Control(name, weight, previous.mask if previous else None))
        only_drawn = bool(getattr(feature_scope, "only_drawn", False))
        weights = getattr(feature_scope, "layer_weights", None)
        keep_unpainted = draft is None and not only_drawn
        if weights is not None:
            known = {control.name: control for control in controls}
            names = dict.fromkeys(source.name for source in stored.sources)
            default_gain = 1.0 if keep_unpainted else 0.0
            controls = select_scoped_controls(
                [known.get(name, Control(name, default_gain, None)) for name in names],
                weights, feature_scope.claimed, keep_unpainted, manual_strengths, semantic_report,
                layer_depth=getattr(feature_scope, "layer_depth", None),
            )
        protected = getattr(feature_scope, "pose_protected", None)
        controls = protect_controls(controls, protected)
        scoped_controls = [control for control in controls
                           if feature_scope and control.name in feature_scope and control.mask is not None
                           and control.strength > 0 and strength > 0]
        active_masks = [control.mask for control in scoped_controls]
        if (draft is not None or only_drawn) and not scoped_controls:
            if strength <= 0:
                raise ValueError("生图节点的总参考强度为 0，请先恢复参考强度。")
            for name in feature_scope:
                judgment = (semantic_report or {}).get(name)
                if judgment and judgment.get("reason") in {"明确排除", "明确替换"}:
                    raise ValueError(f"提示词{judgment['reason']}「{name}」，但作用域里启用了这个图层。"
                                     f"请删除提示词中对「{name}」的否定描述，或在作用域里关闭该图层。")
            if protected is not None:
                raise ValueError("动作保护层覆盖了全部有效重绘区域。请留出要改动的部位。")
            raise ValueError("当前没有能参与重绘的图层。请确认作用域图层已启用且强度大于 0，并检查生图节点的特征权重。")
        positive_prompt = prompt
        feature_prompt_map: dict[str, str] = {}
        if not simple:
            if using_config:
                feature_prompt_map = dict(config_prompts)
                inline = resolve_prompts(preset_dir, preset_key, feature_prompts)
                feature_prompt_map.update(inline)
            else:
                feature_prompt_map = resolve_prompts(preset_dir, preset_key, feature_prompts)
            positive_prompt = merge_positive_prompt(prompt, feature_prompt_map, stored.sources, controls)
        spatial_layout_prompt = None
        use_spatial_layout = bool(
            getattr(generation_control, "spatial_layout", False)
            or getattr(feature_scope, "use_spatial_layout", False)
        )
        if use_spatial_layout and scoped_controls:
            scope_masks = {c.name: c.mask for c in scoped_controls if c.mask is not None}
            spatial_layout_prompt = build_moss_layout_prompt(
                positive_prompt,
                scope_masks,
                getattr(feature_scope, "layer_depth", None),
                width,
                height,
                feature_prompts=feature_prompt_map,
            )
            positive_prompt = spatial_layout_prompt
        groups = compile_groups(stored, controls, "grouped")
        by_name_order = list(dict.fromkeys(src.name for src in stored.sources))
        ctrl_lookup = {c.name: c for c in controls}
        group_names = tuple(
            n for n in by_name_order
            if (ctrl_lookup[n].strength if n in ctrl_lookup else 1.0) > 0
        )
        iso_mode = getattr(generation_control, "regional_isolation", None) or ISOLATION_AUTO
        regional_iso = (
            RegionalSelfAttnIsolation.from_controls(controls, height, width, mode=iso_mode)
            if feature_scope
            else None
        )
        appearance_prompt = None
        with vram_novram_guard(enabled=ultra_low_vram):
            if pose_image is not None:
                from comfy_extras.nodes_moss_image import TextEncodeMOSSImageEdit
                from comfy.utils import common_upscale

                saved_appearance = dict(config_prompts) if using_config else load_preset_prompts(preset_dir, preset_key)
                saved_appearance.update(resolve_prompts(preset_dir, preset_key, feature_prompts))
                if simple and original in saved_appearance:
                    saved_appearance[SUBJECT] = saved_appearance[original]
                appearance_prompt = merge_positive_prompt(prompt.strip() or "single character, follow the skeleton pose",
                                                          saved_appearance, stored.sources, controls)
                appearance_prompt, pose_negative = apply_pose_guidance(appearance_prompt, negative_prompt)
                scaled = common_upscale(pose_image.movedim(-1, 1), width, height, "nearest-exact", "disabled")
                images = {"image_0": scaled.movedim(1, -1)}
                positive = TextEncodeMOSSImageEdit.execute(clip, appearance_prompt, "ai-toolkit", images, vae).result[0]
                negative = TextEncodeMOSSImageEdit.execute(clip, pose_negative, "ai-toolkit", images, vae).result[0]
            elif direct_pose:
                positive, negative = pose_positive, pose_negative
            else:
                encode = CLIPTextEncode()
                positive = encode.encode(clip, positive_prompt)[0]
                negative = encode.encode(clip, negative_prompt)[0]
        if ultra_low_vram:
            # Unload Qwen3.5 9B text encoder before loading VAE or MOSS blocks on 8 GB GPUs.
            release_stage_vram(unload_models=True, collect_ram=True)
        locked = None
        if draft is None:
            empty = torch.zeros((1, dm.latent_channels, height // 16, width // 16),
                                device=mm.intermediate_device())
            latent, denoise, blend = {"samples": empty}, 1.0, None
        else:
            draft, blend, latent = draft_latent(vae, draft, active_masks, width, height)
            if ultra_low_vram:
                release_stage_vram(unload_models=True, collect_ram=True)
            if protected is not None:
                locked = align_protection(protected, width, height)
                blend = blend.masked_fill(locked, 0)
                latent["noise_mask"] = blend[..., 0].contiguous()
            layer_noise = getattr(feature_scope, "layer_noise", None)
            if layer_noise:
                noise_masks = {control.name: control.mask for control in scoped_controls
                               if control.mask is not None and float(layer_noise.get(control.name, 0.0) or 0.0) > 0}
                if noise_masks:
                    apply_layer_noise(latent, noise_masks, layer_noise, seed, width, height, protected=locked)
            denoise = feature_scope.denoise
        reader = None
        base_stream_stats = {"enabled": False, "strategy": "disabled", "layers_streamed": 0, "max_resident_layers": 0}
        try:
            with layer_streaming_context(sample_model, enabled=ultra_low_vram) as (run_model, base_stream_stats):
                if groups and strength > 0:
                    RT.hook_memory_release()
                    reader = PresetReader(run_model, loaded_adapter, stored, revision, groups, strength,
                                          fidelity, allow_native_reference=direct_pose, kv_mode=effective_kv_mode,
                                          stream_adapter=ultra_low_vram, group_names=group_names,
                                          regional_isolation=regional_iso)
                    run_model = reader.patch(run_model)
                if skip_layer:
                    run_model = SkipLayerGuidanceDiTSimple.execute(run_model, 0.0, 1.0, "", "22").result[0]
                with rtx50_accel_context(run_model, enabled=bool(rtx50_accel)) as (run_model, accel_info):
                    sampled, = common_ksampler(run_model, seed, steps, cfg, sampler, scheduler,
                                               positive, negative, latent, denoise=denoise)
            if ultra_low_vram:
                # Evict MOSS blocks + SnapRef adapter before FLUX.2 VAE decode on 8 GB GPUs.
                release_stage_vram(unload_models=True, collect_ram=True)
                result = decode_vae_low_vram(vae, sampled)
            else:
                result, = VAEDecode().decode(vae, sampled)
            if blend is not None:
                result = retain_protected_pixels(draft, result, blend, locked)
        finally:
            if low_vram or low_ram:
                RT.STORE.release() if ultra_low_vram else RT.STORE.clear()
                mm.soft_empty_cache()
                if low_ram:
                    gc.collect()
        preview = ui.PreviewImage(result)
        if (semantic_report is not None or feature_scope or simple or skipped_scope or direct_pose or reader
                or memory_mode != MEMORY_AUTO or rtx50_accel):
            payload = preview.as_dict()
            payload["moss_project_mode"] = [project_mode]
            if rtx50_accel:
                payload["moss_rtx50_accel"] = [accel_info]
            if reader:
                payload["moss_kv_cache"] = [{"mode": KV_STREAM if reader.streaming_active else KV_RESIDENT,
                                             "total_bytes": reader.kv_total_bytes,
                                             "layer_bytes": reader.kv_layer_bytes}]
                payload["moss_memory_mode"] = [{"mode": memory_mode, "low_vram": low_vram,
                                               "low_ram": low_ram,
                                               "base_layer_stream": ultra_low_vram,
                                               "stream_strategy": base_stream_stats["strategy"],
                                               "adapter_stream": ultra_low_vram,
                                               "tiled_vae": ultra_low_vram,
                                               "disk_backed": bool(getattr(stored.kv, "is_disk_backed", False))}]
            elif memory_mode != MEMORY_AUTO:
                payload["moss_memory_mode"] = [{"mode": memory_mode, "low_vram": low_vram,
                                               "low_ram": low_ram,
                                               "base_layer_stream": ultra_low_vram,
                                               "stream_strategy": base_stream_stats["strategy"],
                                               "adapter_stream": ultra_low_vram,
                                               "tiled_vae": ultra_low_vram,
                                               "disk_backed": bool(getattr(stored.kv, "is_disk_backed", False))}]
            if direct_pose:
                payload["moss_direct_pose"] = [True]
            if appearance_prompt is not None:
                payload["moss_appearance_prompt"] = [appearance_prompt]
            if semantic_report is not None:
                payload["moss_semantic_weights"] = [semantic_report]
            if feature_scope:
                payload["moss_scope_mode"] = [LOCAL_MODE if draft is not None else TEXT_MODE]
                payload["moss_unpainted_mode"] = [KEEP_UNPAINTED if keep_unpainted else ONLY_DRAWN]
                payload["moss_scoped_features"] = [control.name for control in scoped_controls]
                payload["moss_scope_strengths"] = [{control.name: control.strength for control in scoped_controls}]
                if getattr(feature_scope, "layer_depth", None):
                    payload["moss_scope_depths"] = [dict(feature_scope.layer_depth)]
            if spatial_layout_prompt is not None:
                payload["moss_spatial_layout"] = [spatial_layout_prompt]
            if locked is not None:
                payload["moss_pose_locked_pixels"] = [int(locked.sum())]
            notices = []
            if skipped_scope:
                skipped = "、".join(skipped_scope)
                notices.append(f"已跳过当前预设不使用的作用域：{skipped}。")
                if feature_scope is None:
                    notices.append("没有匹配的作用域，本次按提示词和当前预设整图生成。")
            if scope_autofixed:
                notices.append(scope_repair_message(scope_autofixed))
                payload["moss_scope_autofixed"] = [{"preset": preset_key,
                                                    "features": list(scope_autofixed)}]
            if notices:
                payload["moss_scope_notice"] = ["".join(notices)]
            return io.NodeOutput(result, ui=payload)
        return io.NodeOutput(result, ui=preview)
