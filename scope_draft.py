"""Local draft segmentation and aligned latent preparation for feature scopes."""
from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from scipy import ndimage
from comfy_api.latest import io

from . import auto_parts_model as parser
from .feature_scope import ScopeSelection, MossScope, same_aspect
from .semantic_weights import _explicit_state, CLAUSE_SPLIT

_FEATURE_SYNONYMS = {
    "帽子": ["帽", "hat", "cap", "beanie", "beret"],
    "服装": ["服装", "衣服", "外套", "裙子", "clothes", "outfit", "jacket", "dress"],
    "头发": ["头发", "发型", "刘海", "马尾", "金发", "hair", "hairstyle", "bangs", "ponytail"],
    "角色": ["角色主体", "人物主体", "整个人物", "whole character", "full person"],
    "脸": ["脸部", "面部", "五官", "脸", "face"],
}
_LABELS = {
    "帽子": parser.EXTRA_LABELS["帽子"], "服装": parser.CLOTHES_LABELS, "头发": parser.HAIR_LABELS,
    "角色": parser.SUBJECT_LABELS, "脸": parser.FACE_LABELS,
}

def _match_feature(text: str, feature: str) -> bool:
    """中文子串匹配或英文词边界匹配。"""
    if not text:
        return False
    for kw in _FEATURE_SYNONYMS.get(feature, []):
        if re.search(r"[\u4e00-\u9fff]", kw):
            if kw in text:
                return True
        else:
            if re.search(r"\b" + re.escape(kw) + r"\b", text, flags=re.IGNORECASE):
                return True
    return False


def _resolve_feature(prompt, feature):
    clauses = [clause for clause in CLAUSE_SPLIT.split(prompt) if clause.strip()]
    possible = []
    for name, aliases in _FEATURE_SYNONYMS.items():
        state = _explicit_state(clauses, aliases + (["帽子"] if name == "帽子" else []))
        if name == "帽子":
            separate = re.search(r"(?:拿着|手持|桌上|桌子上|holding|on the table)", prompt, re.I)
            if not separate and re.search(r"(?:没有戴|没戴|不戴|未戴|无)[^，。]{0,4}帽|\\b(?:without|no|not wearing)\\s+(?:(?:a|the|any)\\s+)?(?:hat|cap|beret)\\b", prompt, re.I):
                state = "absent"
        if state in ("absent", "replace"):
            if feature == name:
                raise ValueError(f"提示词排除了预设特征「{name}」。")
            continue
        if _match_feature(prompt, name):
            possible.append(name)
    if feature != "自动":
        return feature
    if len(possible) != 1:
        detail = "、".join(possible) or "无"
        raise ValueError(f"无法从提示词选出一个目标（候选：{detail}）。请手动选择帽子、服装或头发。")
    return possible[0]


def _hat_region(mask, labels, prompt):
    components, count = ndimage.label(mask)
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    sizes[0] = 0
    largest = sizes.max()
    if largest < max(20, mask.size * 0.0015):
        raise ValueError("没有在底图中可靠定位到帽子，请查看底图或改用手绘。")
    if (sizes >= largest * 0.25).sum() > 1:
        raise ValueError("底图里存在多个帽子候选区域，请用手绘选定目标。")
    mask = components == sizes.argmax()
    face = np.isin(labels, parser.FACE_LABELS)
    if face.any():
        fy, fx = np.where(face)
        my, mx = np.where(mask)
        span = max(fy.max() - fy.min(), 12)
        near_head = (np.median(my) < fy.min() + span * 0.35
                     and fx.min() - span <= np.median(mx) <= fx.max() + span)
        separate = re.search(r"拿着|手持|桌上|桌子上|holding|on the table", prompt, re.I)
        worn = re.search(r"戴[着一上了这那]{0,2}[^，。]{0,4}帽|wearing[^,.]{0,20}(?:hat|cap|beret)", prompt, re.I)
        if (separate and near_head) or (worn and not separate and not near_head):
            raise ValueError("识别到的帽子位置与提示词不符，请用手绘选定正确位置。")
    return mask


class MossAutoFeatureScope(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MossAutoFeatureScope", display_name="MOSS 自动特征作用域",
            description="从底图定位提示词中的特征，输出局部重绘作用域和可预览的蒙版。",
            category="MOSS Character",
            inputs=[
                io.Image.Input("draft", display_name="构图底图"),
                io.String.Input("prompt", default="", multiline=True, display_name="提示词"),
                io.Combo.Input("feature", ["自动", *_LABELS], default="自动", display_name="目标特征"),
                io.Int.Input("feather", default=4, min=0, max=32, display_name="羽化（像素）"),
                io.Float.Input("denoise", default=0.55, min=0.1, max=1.0, step=0.05, display_name="局部重绘强度"),
            ],
            outputs=[MossScope.Output(display_name="特征作用域"), io.Mask.Output(display_name="蒙版预览")],
        )

    @classmethod
    def execute(cls, draft, prompt, feature, feather, denoise):
        if draft.ndim != 4 or draft.shape[0] != 1 or draft.shape[-1] < 3:
            raise ValueError("自动作用域需要单张 RGB 构图底图。")
        target = _resolve_feature(prompt, feature)
        directory = parser.model_dir()
        if not directory:
            raise ValueError("自动作用域需要本地衣服解析模型（SegFormer ATR）。")
        pixels = draft[0, ..., :3].detach().cpu().float().clamp(0, 1)
        image = Image.fromarray((pixels.numpy() * 255).round().astype(np.uint8))
        labels = parser.predict_labels(image, directory, "fine")
        raw = np.isin(labels, _LABELS[target])
        if target == "帽子":
            raw = _hat_region(raw, labels, prompt)
        if not 0.0015 <= raw.mean() <= 0.8:
            raise ValueError(f"无法在底图里可靠定位「{target}」，请改用手绘作用域。")
        paint = Image.fromarray(raw.astype(np.uint8) * 255)
        if feather:
            paint = paint.filter(ImageFilter.GaussianBlur(feather))
        mask = torch.from_numpy(np.array(paint, dtype=np.float32) / 255.0)
        if not mask.any():
            raise ValueError("羽化后作用域为空，请减少羽化。")
        return io.NodeOutput(ScopeSelection({target: mask}, draft, denoise), mask[None])


def draft_latent(vae, draft, masks, width, height):
    from nodes import VAEEncode

    if not same_aspect(draft.shape[2], draft.shape[1], width, height):
        raise ValueError("构图底图和生图尺寸的宽高比不同，请对齐尺寸后重试。")
    image = draft[..., :3].detach().cpu().float().clamp(0, 1)
    size = (height, width)
    if image.shape[1:3] != size:
        image = F.interpolate(image.movedim(-1, 1), size=size, mode="bilinear", align_corners=False).movedim(1, -1)
    blend = torch.stack([F.interpolate(mask[None, None].float().cpu(), size=size,
                                       mode="bilinear", align_corners=False)[0, 0]
                         for mask in masks]).amax(dim=0)[None].clamp(0, 1)
    latent = VAEEncode().encode(vae, image)[0]
    latent["noise_mask"] = blend
    return image, blend[..., None], latent


def apply_layer_noise(latent, masks, layer_noise, seed, width, height, protected=None):
    """Adjust the starting latent of masked features toward pure sampler noise.

    ``layer_noise`` maps a feature name to its 0..1 noise amount. 0 leaves the
    encoded draft latent untouched, while 1 replaces the masked area's starting
    latent signal with the exact noise tensor the sampler will seed for this
    run, so the feature can be generated independently of the draft pixels.
    """
    if not layer_noise or not masks or not any(float(value or 0) > 0 for value in layer_noise.values()):
        return latent
    import torch
    from comfy.sample import prepare_noise

    samples = latent["samples"]
    size = tuple(samples.shape[-2:])
    mix = None
    for name, mask in masks.items():
        noise_amount = max(0.0, min(1.0, float(layer_noise.get(name, 0.0) or 0.0)))
        if noise_amount <= 0:
            continue
        weight = (F.interpolate(mask[None, None].float().cpu(), size=size,
                                mode="bilinear", align_corners=False)[0, 0]
                  .clamp(0, 1) * noise_amount)
        mix = weight if mix is None else torch.maximum(mix, weight)
    if mix is None:
        return latent
    if protected is not None:
        locked = protected.detach().float().cpu().clamp(0, 1)
        if locked.ndim == 4 and locked.shape[-1] == 1:
            locked = locked[..., 0]
        elif locked.ndim == 4 and locked.shape[1] == 1:
            locked = locked[:, 0]
        if locked.ndim == 2:
            locked = locked[None]
        locked = (F.interpolate(locked[None], size=size, mode="nearest-exact")[0, 0] > 0.5).float()
        mix = mix * (1.0 - locked)
    noise = prepare_noise(samples, seed, latent.get("batch_index"))
    noise = noise.to(device=samples.device, dtype=samples.dtype)
    mix = mix.to(device=samples.device, dtype=samples.dtype)
    latent["samples"] = samples * (1.0 - mix) + noise * mix
    return latent
