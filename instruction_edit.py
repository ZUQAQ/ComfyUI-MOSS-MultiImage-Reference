"""MOSS 指令改图节点（MossInstructionEdit）：多轮对话改图 + 自动语义蒙版 + @特征引入。

支持：
- 直接复用生图文本编码器（如 Qwen3.5-9B / Qwen3-VL 的 clip.generate）看图理解指令；
- 可选接入外部 OpenAI 兼容 API（支持云端 VLM API 与本地 Ollama / LM Studio）；
- 离线规则 + SegFormer/SAM2 兜底；
- 复用公共编辑内核 edit_engine.py，同时兼容 MOSS-Image（含 @特征 KV 注入）与其他 ComfyUI 底模。
"""
from __future__ import annotations

import json
import logging
from typing import Any

import torch
from comfy_api.latest import io

from .edit_engine import load_base_image, run_unified_edit, save_edit_output
from .instruction_context import append_session_turn, load_session_context
from .instruction_planner import (
    PLANNER_AUTO,
    PLANNER_MODES,
    build_masks_from_plan,
    build_protected_mask_from_locks,
    plan_instruction_edit,
)
from .model_bridge import (
    MEMORY_8G_LAYER,
    MEMORY_AUTO,
    MEMORY_BOTH,
    MEMORY_LOW_RAM,
    MEMORY_MODES,
    file_revision,
)
from .nodes import _choices, _directories
from .preset_manager import MossPresetConfigType, PresetBundle, is_preset_bundle
from .scope_image_library import resolve_scope_image

log = logging.getLogger("moss_character_preset")


def _parse_history(raw: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(raw or "[]")
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
    except json.JSONDecodeError:
        pass
    return []


class MossInstructionEdit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        import comfy.samplers

        _, adapter_dir = _directories()
        adapters = _choices(adapter_dir)
        adapter_choices = adapters or [""]
        return io.Schema(
            node_id="MossInstructionEdit",
            display_name="MOSS 指令改图",
            category="MOSS/核心",
            description=(
                "对话式自然语言改图：默认直接调用生图文本编码器（如 Qwen3.5-9B）看图理解语义指令，"
                "也支持配置外部 OpenAI 兼容 API Key；支持 (特征名) 引入特征（可选 :权重 / @景深）、"
                "(-特征名) 抑制、[锁:部位]、[幅度:0.x] 与 /局部 /全局 控制。"
            ),
            is_output_node=True,
            inputs=[
                io.Model.Input("model", display_name="图像底模"),
                io.Clip.Input("clip", display_name="文本编码器"),
                io.Vae.Input("vae", display_name="VAE"),
                io.String.Input("instruction", default="", multiline=True, display_name="改图指令"),
                io.Combo.Input("planner_mode", PLANNER_MODES, default=PLANNER_AUTO, display_name="语义理解引擎"),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True, display_name="种子"),
                io.Int.Input("steps", default=16, min=1, max=100, display_name="采样步数"),
                io.Float.Input("cfg", default=4.0, min=1.0, max=20.0, step=0.5, display_name="CFG"),
                io.Combo.Input("sampler", list(comfy.samplers.KSampler.SAMPLERS), default="euler", display_name="采样器"),
                io.Combo.Input("scheduler", list(comfy.samplers.KSampler.SCHEDULERS), default="simple", display_name="调度器"),
                io.Combo.Input("memory_mode", MEMORY_MODES, default=MEMORY_AUTO, display_name="内存/显存模式"),
                io.Image.Input("image", optional=True, display_name="底图（可选连线）"),
                MossPresetConfigType.Input("preset_config", optional=True, display_name="预设配置（支持 (特征名)）"),
                io.Model.Input("lora", optional=True, display_name="LoRA（可选）"),
                io.String.Input("base_file", default="", optional=True, display_name="底图文件"),
                io.String.Input("history_json", default="[]", optional=True, display_name="对话历史"),
                io.String.Input("api_base_url", default="", optional=True, display_name="外部 API Base URL"),
                io.String.Input("api_key", default="", optional=True, display_name="外部 API Key"),
                io.String.Input("api_model", default="", optional=True, display_name="外部 API 模型名"),
                io.Combo.Input("adapter", adapter_choices, default=adapter_choices[0], optional=True, display_name="SnapRef 适配器"),
                io.Float.Input("denoise_override", default=0.0, min=0.0, max=1.0, step=0.05, optional=True, display_name="手动重绘强度（0=自动）"),
                io.Float.Input("feather", default=6.0, min=0.0, max=32.0, step=1.0, optional=True, display_name="蒙版羽化"),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.05, optional=True, display_name="特征参考强度"),
                io.Float.Input("fidelity", default=1.0, min=0.0, max=1.0, step=0.05, optional=True, display_name="特征保真"),
                io.String.Input("filename_prefix", default="MOSS-Unified/instruction_edit", optional=True, display_name="输出文件名前缀"),
                io.String.Input("session_id", default="default", optional=True, display_name="对话会话 ID"),
            ],
            outputs=[
                io.Image.Output(display_name="编辑后图片"),
                io.Mask.Output(display_name="自动选区蒙版"),
                io.String.Output(display_name="编辑计划 JSON"),
            ],
        )

    @classmethod
    def fingerprint_inputs(
        cls,
        instruction="",
        planner_mode=PLANNER_AUTO,
        base_file="",
        history_json="[]",
        api_base_url="",
        api_model="",
        preset_config=None,
        session_id="default",
        **_,
    ):
        try:
            preset_rev = (preset_config.name, preset_config.revisions) if is_preset_bundle(preset_config) else None
            base_rev = file_revision(resolve_scope_image(base_file)) if base_file else None
            return instruction, planner_mode, base_file, base_rev, history_json, api_base_url, api_model, preset_rev, session_id
        except Exception:
            return float("nan")

    @classmethod
    def execute(
        cls,
        model,
        clip,
        vae,
        instruction="",
        planner_mode=PLANNER_AUTO,
        seed=42,
        steps=16,
        cfg=4.0,
        sampler="euler",
        scheduler="simple",
        memory_mode=MEMORY_AUTO,
        image=None,
        preset_config=None,
        lora=None,
        base_file="",
        history_json="[]",
        api_base_url="",
        api_key="",
        api_model="",
        adapter="",
        denoise_override=0.0,
        feather=6.0,
        strength=1.0,
        fidelity=1.0,
        filename_prefix="MOSS-Unified/instruction_edit",
        session_id="default",
    ) -> io.NodeOutput:
        from .vlm_mask_painter import register_runtime_clip, remember_external_vlm_endpoint

        sid = (session_id or "default").strip() or "default"
        register_runtime_clip(clip)
        if (api_base_url or "").strip() and (api_model or "").strip():
            remember_external_vlm_endpoint(api_base_url, api_model, sid)

        base_tensor, pil_image, base_label = load_base_image(base_image=image, base_file=base_file)
        available = list(preset_config.feature_names()) if is_preset_bundle(preset_config) else []
        low_ram = memory_mode in (MEMORY_LOW_RAM, MEMORY_BOTH, MEMORY_8G_LAYER)
        history, context_source = load_session_context(
            sid,
            inline_history=_parse_history(history_json),
            low_ram=low_ram,
        )

        plan = plan_instruction_edit(
            instruction=instruction,
            base_tensor=base_tensor,
            pil_image=pil_image,
            clip=clip,
            available_features=available,
            planner_mode=planner_mode,
            api_base_url=api_base_url,
            api_key=api_key,
            api_model=api_model,
            session_id=sid,
            history=history,
            seed=seed,
        )

        masks, depths, union_mask = build_masks_from_plan(plan, pil_image, feather=float(feather or 0.0))
        for feat_name, depth_val in (plan.feature_depths or {}).items():
            depths[feat_name] = float(depth_val)
        protected_mask = build_protected_mask_from_locks(
            plan.lock_targets,
            pil_image,
            feather=min(4.0, float(feather or 0.0)),
        )
        effective_scope = "local" if (plan.scope == "local" and masks) else "global"
        effective_denoise = float(denoise_override) if float(denoise_override or 0.0) > 0.0 else float(plan.denoise)
        safe_fidelity = max(0.0, min(1.0, float(fidelity if fidelity is not None else 1.0)))

        result, meta = run_unified_edit(
            model=model,
            clip=clip,
            vae=vae,
            base_tensor=base_tensor,
            prompt=plan.positive_prompt,
            edit_scope=effective_scope,
            masks=masks,
            layer_depths=depths,
            active_features=plan.keep_features or available,
            invoked_features=plan.invoke_features,
            suppressed_features=plan.suppress_features,
            feature_weights=plan.feature_weights or None,
            protected_mask=protected_mask,
            preset_config=preset_config,
            adapter=adapter,
            lora=lora,
            denoise=effective_denoise,
            seed=seed,
            steps=steps,
            cfg=cfg,
            sampler=sampler,
            scheduler=scheduler,
            strength=strength,
            fidelity=safe_fidelity,
            memory_mode=memory_mode,
            spatial_layout=bool(effective_scope == "local"),
        )

        saved = save_edit_output(
            result,
            filename_prefix,
            meta["width"],
            meta["height"],
            default_prefix="MOSS-Unified/instruction_edit",
        )

        if union_mask is not None:
            mask_out = union_mask.unsqueeze(0).float().clamp(0.0, 1.0)
        else:
            mask_out = torch.ones((1, meta["height"], meta["width"]), dtype=torch.float32)

        plan_dict = plan.to_dict()
        plan_dict["effective_scope"] = effective_scope
        plan_dict["effective_denoise"] = round(effective_denoise, 3)
        plan_dict["backend_id"] = meta["backend_id"]
        plan_dict["base_label"] = base_label
        plan_dict["context_source"] = context_source
        plan_dict["context_turns"] = len(history)
        plan_dict["session_id"] = sid

        append_session_turn(
            sid,
            {
                "instruction": instruction,
                "summary": plan.summary,
                "effective_scope": effective_scope,
                "targets": plan.targets,
                "invoke_features": plan.invoke_features,
                "suppress_features": plan.suppress_features,
                "output_ref": saved["ref"],
                "planner_used": plan.planner_used,
            },
            low_ram=low_ram,
        )

        plan_json = json.dumps(plan_dict, ensure_ascii=False, indent=2)

        payload: dict[str, Any] = {
            "moss_instruction_image": [{"filename": saved["filename"], "subfolder": saved["subfolder"], "type": saved["type"]}],
            "moss_instruction_saved": [saved["ref"]],
            "moss_instruction_plan": [plan_dict],
        }
        return io.NodeOutput(result, mask_out, plan_json, ui=payload)
