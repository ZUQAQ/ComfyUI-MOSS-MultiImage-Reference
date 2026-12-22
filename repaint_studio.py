"""MOSS 重绘工作台：节点内显示底图、涂选重绘区域与特征，无提示词直接局部重绘。

后端复用 MossFeatureScope 的作用域与底图草稿逻辑，以及
MossCharacterPresetImage 的预设读取、采样与蒙版外像素保留逻辑。
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np
from PIL import Image

from comfy_api.latest import io

from .feature_prompts import load_preset_prompts
from .feature_scope import MossFeatureScope
from .model_bridge import KV_AUTO, KV_MODES, MEMORY_AUTO, MEMORY_MODES
from .nodes import _choices, _directories, _existing
from .preset_summary import summarize_preset
from .project_mode import EXPERIMENTAL_MODE
from .scope_policy import LOCAL_MODE, ONLY_DRAWN
from .unified_node import MossCharacterPresetImage
from .unified_presets import NEW_PRESET

DEFAULT_PROMPT = "anime illustration, high quality, clean lines, detailed"
DEFAULT_NEGATIVE = "low quality, blurry, deformed, extra limbs, extra people, cropped figure, text, watermark"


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
            category="MOSS Character",
            description=("在节点内直接显示底图，像 PS 一样涂选、擦除或套索圈出重绘区域；"
                         "按预设特征分配选区，不需要提示词，保留预设选择和生图参数，直接局部重绘。"),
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
            ],
            outputs=[io.Image.Output(display_name="重绘图片")],
        )

    @classmethod
    def fingerprint_inputs(cls, preset=None, adapter=None, base_file="", scope_layers="", **kwargs):
        from .model_bridge import file_revision
        from .scope_image_library import resolve_scope_image

        try:
            preset_dir, adapter_dir = _directories()
            paths = [_existing(preset_dir, preset), _existing(adapter_dir, adapter)]
            revisions = tuple((str(path), file_revision(path) if path.is_file() else None) for path in paths)
            base_rev = file_revision(resolve_scope_image(base_file)) if base_file else None
            return revisions, base_file, base_rev, scope_layers
        except (AttributeError, TypeError, ValueError, OSError):
            return float("nan")

    @classmethod
    def execute(cls, model, clip, vae, preset, adapter, base_file="", canvas_width=384, canvas_height=576,
                feather=4.0, scope_layers="", layout_denoise=0.75, width=384, height=576, seed=32,
                steps=14, cfg=4.0, sampler="euler", scheduler="simple", skip_layer=False,
                strength=1.0, fidelity=1.0, token_per_image=1024, kv_mode=KV_AUTO,
                memory_mode=MEMORY_AUTO, filename_prefix="MOSS-Unified/repaint", lora=None) -> io.NodeOutput:
        if not preset or preset == NEW_PRESET:
            raise ValueError("请先选择已保存的角色预设。")
        if not base_file:
            raise ValueError("请先选择底图：可点「选图」使用历史出图或输入图片，也可上传底图。")
        preset_dir, _ = _directories()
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
            if (row.get("png") and row.get("enabled", True) and float(row.get("strength", 1.0) or 0) > 0):
                if name not in available:
                    raise ValueError(f"预设中没有特征「{name}」。可用特征：{'、'.join(sorted(available))} 或直接涂抹角色区域。")
                selected.append(name)
        if not selected:
            raise ValueError("请先在画布上涂抹要重绘的区域，至少启用一个特征图层。")
        if width < 16 or height < 16 or width % 16 or height % 16:
            raise ValueError("宽、高至少为 16，且必须为 16 的倍数。")
        if not (64 <= canvas_width <= 1024 and 64 <= canvas_height <= 1024):
            raise ValueError("画布宽高需要在 64 到 1024 像素之间。")
        from .feature_scope import same_aspect
        if not same_aspect(canvas_width, canvas_height, width, height):
            raise ValueError("画布宽高比与生图宽高比不一致。请把宽度/高度调回与底图相同比例，或重新载入底图同步画布尺寸。")

        scope_out = MossFeatureScope.execute(
            feature=selected[0], canvas_width=canvas_width, canvas_height=canvas_height,
            feather=feather, scope_png="", layout_file=base_file, layout_denoise=layout_denoise,
            scope_layers=scope_layers, layout_mode=LOCAL_MODE, unpainted_mode=ONLY_DRAWN,
            pose_protection="", layout_image=None, pose_sketch=None, subject_scope="")
        scope = scope_out.result[0]
        if not scope:
            raise ValueError("请先在画布上涂抹要重绘的区域，至少启用一个特征图层。")

        prompts = load_preset_prompts(preset_dir, preset)
        prompt = "" if any(prompts.get(name, "").strip() for name in selected) else DEFAULT_PROMPT
        generated = MossCharacterPresetImage.execute(
            model=model, clip=clip, vae=vae, preset=preset, new_name="", adapter=adapter,
            prompt=prompt, negative_prompt=DEFAULT_NEGATIVE, width=width, height=height, seed=seed,
            steps=steps, cfg=cfg, sampler=sampler, scheduler=scheduler, skip_layer=skip_layer,
            strength=strength, fidelity=fidelity, token_per_image=token_per_image,
            preset_strengths="{}", warmup=False, lora=lora, reference=None, temporary=False,
            feature_prompts="{}", semantic_weight_mode="手动", feature_scope=scope,
            project_mode=EXPERIMENTAL_MODE, pose_positive=None, pose_negative=None, pose_image=None,
            kv_mode=kv_mode, memory_mode=memory_mode, generation_control=None)
        result = generated.result[0]

        import folder_paths
        output_dir = folder_paths.get_output_directory()
        prefix = (filename_prefix or "MOSS-Unified/repaint").strip() or "MOSS-Unified/repaint"
        full_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, output_dir, width, height)
        array = 255.0 * result.detach().cpu().numpy()[0]
        image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
        filename = filename.replace("%batch_num%", "0")
        saved_file = f"{filename}_{counter:05}_.png"
        os.makedirs(full_folder, exist_ok=True)
        image.save(os.path.join(full_folder, saved_file), compress_level=4)
        saved_path = f"{subfolder}/{saved_file}" if subfolder else saved_file

        previous_ui = getattr(generated, "ui", None) or {}
        payload = {
            "moss_repaint_image": [{"filename": saved_file, "subfolder": subfolder, "type": "output"}],
            "moss_repaint_saved": [f"output:{saved_path}"],
            "moss_scoped_features": list(selected),
            "moss_scope_mode": [LOCAL_MODE],
        }
        for key in ("moss_scope_notice", "moss_scope_autofixed", "moss_memory_mode", "moss_kv_cache"):
            if key in previous_ui:
                payload[key] = previous_ui[key]
        logging.info("MOSS repaint saved %s", saved_path)
        return io.NodeOutput(result, ui=payload)
