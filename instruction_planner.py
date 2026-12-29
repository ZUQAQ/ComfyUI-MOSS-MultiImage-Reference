"""Conversational instruction planner and target mask builder for MossInstructionEdit.

Three-tier semantic brain:
1. Built-in VLM text encoder (``clip.tokenize(..., images=...)`` + ``clip.generate(...)``):
   Directly reuses MOSS's ``qwen3.5_9b`` (or other VLM-capable CLIP) with zero extra
   models and zero extra VRAM reloads.
2. External OpenAI-compatible VLM API (optional ``api_base_url`` + ``api_key`` + ``api_model``):
   Works with both cloud VLM APIs (Gemini/OpenAI/Qwen-VL/DeepSeek) and local Ollama/LM Studio.
3. Offline rule fallback:
   Uses ``@feature`` parsing, ``resolve_semantic_repaint_plan``, and SegFormer/BiRefNet
   when neither VLM CLIP nor external API is available.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import ipaddress
import json
import logging
import os
import re
import threading
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch

from .model_backends import detect_clip_vlm
from .repaint_studio import resolve_semantic_repaint_plan

log = logging.getLogger("moss_character_preset")

PLANNER_AUTO = "自动（优先内置编码器）"
PLANNER_CLIP_VLM = "内置文本编码器 VLM"
PLANNER_EXTERNAL_API = "外部 API (OpenAI 兼容)"
PLANNER_RULES = "离线规则兜底"
PLANNER_MODES = [PLANNER_AUTO, PLANNER_CLIP_VLM, PLANNER_EXTERNAL_API, PLANNER_RULES]

_GLOBAL_EDIT_RE = re.compile(
    r"整体|全图|画风|风格|色调|光线|光影|打光|滤镜|夜景|黄昏|傍晚|赛博|油画|水彩|胶片|黑白|镜头|景别|拉远|拉近|"
    r"\b(?:style|lighting|cinematic|cyberpunk|watercolor|oil painting|global|overall|camera|zoom)\b",
    re.I,
)
_BACKGROUND_RE = re.compile(r"背景|场景|环境|室外|室内|街头|海边|森林|雪地|咖啡馆|\b(?:background|scene|setting)\b", re.I)
_AT_MENTION_RE = re.compile(r"@([^\s，,。.;；!！?？@]+)")

_PART_SYNONYMS: dict[str, tuple[str, ...]] = {
    "脸": ("脸", "面部", "五官", "表情", "微笑", "眼睛", "嘴", "face", "expression", "smile"),
    "头发": ("头发", "发型", "刘海", "马尾", "长发", "短发", "hair", "hairstyle", "bangs"),
    "服装": ("服装", "衣服", "外套", "夹克", "裙子", "上衣", "裤子", "连衣裙", "outfit", "clothes", "jacket", "dress", "coat"),
    "帽子": ("帽子", "贝雷帽", "鸭舌帽", "草帽", "hat", "cap", "beret"),
    "鞋": ("鞋", "靴子", "高跟鞋", "运动鞋", "shoes", "boots"),
    "配饰": ("眼镜", "墨镜", "围巾", "包", "背包", "手提包", "项链", "耳环", "glasses", "scarf", "bag", "necklace"),
    "角色": ("人物", "角色", "主体", "全身", "person", "character", "subject"),
}

PLANNER_SYSTEM_PROMPT = (
    "You are an expert image-editing planner for a diffusion model. "
    "Look at the image, read the user's editing instruction (and optional conversation history and available character features), "
    "and output ONLY a valid JSON object with no extra text:\n"
    "{\n"
    '  "scope": "local" or "global",\n'
    '  "targets": [\n'
    '    {"label": "object or part name", "feature": "matching preset feature or empty", '
    '"action": "replace|remove|add|modify", "box_yxyx": [y1, x1, y2, x2], "depth": 0.5}\n'
    "  ],\n"
    '  "keep_features": ["features to preserve"],\n'
    '  "suppress_features": ["existing preset features replaced or removed"],\n'
    '  "invoke_features": ["preset features to introduce"],\n'
    '  "positive_prompt": "concise, vivid visual description of the edited result for the image generator",\n'
    '  "denoise": 0.72,\n'
    '  "summary": "简短中文总结你将如何修改这张图"\n'
    "}\n"
    "Coordinates in box_yxyx MUST be normalized floats in [0.0, 1.0] as [ymin, xmin, ymax, xmax]. "
    "Use scope='local' whenever modifying specific objects/parts/background; use scope='global' only for full-image style, lighting, or camera changes."
)


@dataclass
class EditPlan:
    scope: str = "local"
    targets: list[dict[str, Any]] = field(default_factory=list)
    keep_features: list[str] = field(default_factory=list)
    suppress_features: list[str] = field(default_factory=list)
    invoke_features: list[str] = field(default_factory=list)
    feature_weights: dict[str, float] = field(default_factory=dict)
    feature_depths: dict[str, float] = field(default_factory=dict)
    lock_targets: list[str] = field(default_factory=list)
    positive_prompt: str = ""
    denoise: float = 0.72
    summary: str = ""
    planner_used: str = "rules_fallback"
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "targets": list(self.targets),
            "keep_features": list(self.keep_features),
            "suppress_features": list(self.suppress_features),
            "invoke_features": list(self.invoke_features),
            "feature_weights": {k: round(float(v), 3) for k, v in self.feature_weights.items()},
            "feature_depths": {k: round(float(v), 2) for k, v in self.feature_depths.items()},
            "lock_targets": list(self.lock_targets),
            "positive_prompt": self.positive_prompt,
            "denoise": round(float(self.denoise), 3),
            "summary": self.summary,
            "planner_used": self.planner_used,
        }


_BRACKET_CTRL_RE = re.compile(r"[（(]\s*([^()（）]{1,64}?)\s*[)）]")
_LOCK_CTRL_RE = re.compile(r"[\[【]\s*(?:锁|保|锁定|保护|lock)\s*[:：]\s*([^\]】]{1,48}?)\s*[\]】]", re.I)
_DENOISE_CTRL_RE = re.compile(r"[\[【]\s*(?:幅度|强度|重绘幅度|denoise)\s*[:：]\s*([0-9]+(?:\.[0-9]+)?)\s*[\]】]", re.I)
_SCOPE_CTRL_RE = re.compile(r"(?:^|\s)/(局部|全局|local|global)(?=\s|$|[，,。.;；!！?？])", re.I)
_DEPTH_KEYWORDS = {
    "前景": 0.85, "近景": 0.85, "fg": 0.85, "foreground": 0.85,
    "中景": 0.50, "mg": 0.50, "midground": 0.50,
    "远景": 0.20, "背景": 0.15, "bg": 0.20, "background": 0.20,
}


def _match_feature_name(token: str, avail: list[str]) -> str | None:
    t = (token or "").strip()
    if not t:
        return None
    hit = next((f for f in avail if f == t or f.casefold() == t.casefold()), None)
    if hit is not None:
        return hit
    return next(
        (f for f in avail if f.split("/")[-1].split("·")[-1].split(":")[-1].strip().casefold() == t.casefold()),
        None,
    )


def parse_instruction_controls(
    instruction: str,
    available_features: list[str] | tuple[str, ...] | set[str],
) -> dict[str, Any]:
    """Parse unified parenthesized feature refs and inline control directives.

    Supported inline rules (weight is optional and defaults to 1.0):
    - ``(特征名)`` / ``（特征名）``: invoke feature with default weight 1.0
    - ``(特征名:1.2)``: invoke feature with explicit weight (0.0..2.0)
    - ``(特征名@前景)`` / ``(特征名:1.2@远景)``: optional depth placement
    - ``(-特征名)``: force suppress feature (weight 0.0)
    - ``@特征名``: legacy-compatible feature invoke (default weight 1.0)
    - ``[锁:部位]`` / ``[保:部位]``: hard pixel protection target
    - ``[幅度:0.6]`` / ``[强度:0.6]``: single-turn denoise override
    - ``/局部`` or ``/全局``: explicit edit scope override
    Unmatched parenthetical prose (e.g. ``(微笑)``) is preserved verbatim.
    """
    avail = list(dict.fromkeys(str(f) for f in (available_features or ()) if str(f).strip()))
    text = str(instruction or "")
    invoke: list[str] = []
    suppress: list[str] = []
    weights: dict[str, float] = {}
    depths: dict[str, float] = {}
    locks: list[str] = []
    scope_override: str | None = None
    denoise_override: float | None = None

    # 1. Explicit /局部 or /全局
    def _repl_scope(m: re.Match) -> str:
        nonlocal scope_override
        val = m.group(1).lower()
        scope_override = "global" if val in ("全局", "global") else "local"
        return " "

    text = _SCOPE_CTRL_RE.sub(_repl_scope, text)

    # 2. [幅度:0.65] / [强度:0.8]
    def _repl_denoise(m: re.Match) -> str:
        nonlocal denoise_override
        try:
            denoise_override = max(0.15, min(1.0, float(m.group(1))))
        except ValueError:
            pass
        return " "

    text = _DENOISE_CTRL_RE.sub(_repl_denoise, text)

    # 3. [锁:脸] / [保:背景]
    def _repl_lock(m: re.Match) -> str:
        raw_items = re.split(r"[、,，/\s]+", m.group(1).strip())
        for item in raw_items:
            cleaned = item.strip()
            if not cleaned:
                continue
            matched = _match_feature_name(cleaned, avail)
            entry = matched or cleaned
            if entry not in locks:
                locks.append(entry)
        return " "

    text = _LOCK_CTRL_RE.sub(_repl_lock, text)

    # 4. (特征名), (特征名:1.2), (特征名@前景), (-特征名)
    def _repl_paren(m: re.Match) -> str:
        inner = m.group(1).strip()
        if not inner:
            return m.group(0)
        is_neg = inner.startswith("-") or inner.startswith("－")
        body = inner[1:].strip() if is_neg else inner

        depth_val: float | None = None
        if "@" in body:
            body, d_raw = body.rsplit("@", 1)
            body = body.strip()
            d_key = d_raw.strip().lower()
            if d_key in _DEPTH_KEYWORDS:
                depth_val = _DEPTH_KEYWORDS[d_key]
            else:
                try:
                    depth_val = max(0.0, min(1.0, float(d_key)))
                except ValueError:
                    depth_val = None

        weight_val: float | None = None
        w_match = re.match(r"^(.+?)\s*[:：]\s*([0-9]+(?:\.[0-9]+)?)$", body)
        if w_match:
            body = w_match.group(1).strip()
            try:
                weight_val = max(0.0, min(2.0, float(w_match.group(2))))
            except ValueError:
                weight_val = None

        matched = _match_feature_name(body, avail)
        if matched is None:
            # Ordinary parenthetical prose, keep untouched.
            return m.group(0)

        if is_neg or (weight_val is not None and weight_val <= 0.0):
            if matched not in suppress:
                suppress.append(matched)
            weights[matched] = 0.0
            return ""

        if matched not in invoke:
            invoke.append(matched)
        # Weight is optional and defaults to 1.0 when omitted.
        weights[matched] = 1.0 if weight_val is None else weight_val
        if depth_val is not None:
            depths[matched] = depth_val
        return body

    text = _BRACKET_CTRL_RE.sub(_repl_paren, text)

    # 5. Backward-compatible @特征名 mentions (default weight 1.0)
    for raw in _AT_MENTION_RE.findall(text):
        matched = _match_feature_name(raw, avail)
        if matched is not None and matched not in suppress:
            if matched not in invoke:
                invoke.append(matched)
            weights.setdefault(matched, 1.0)
    text = _AT_MENTION_RE.sub(lambda m: m.group(1), text)

    cleaned = " ".join(text.split()).strip()
    return {
        "cleaned": cleaned,
        "invoke": invoke,
        "suppress": suppress,
        "weights": weights,
        "depths": depths,
        "locks": locks,
        "scope_override": scope_override,
        "denoise_override": denoise_override,
    }


def extract_at_features(instruction: str, available_features: list[str] | tuple[str, ...] | set[str]) -> tuple[list[str], str]:
    """Extract ``(feature)`` / ``（feature）`` / ``@feature`` mentions against available preset features.

    Returns ``(matched_features, cleaned_instruction)``.
    """
    parsed = parse_instruction_controls(instruction, available_features)
    return parsed["invoke"], parsed["cleaned"]


def _extract_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _clamp_box(box: Any) -> list[float] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        y1, x1, y2, x2 = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    # Handle 0..1000 integer boxes occasionally emitted by Qwen-VL models.
    if max(abs(y1), abs(x1), abs(y2), abs(x2)) > 1.5:
        y1, x1, y2, x2 = y1 / 1000.0, x1 / 1000.0, y2 / 1000.0, x2 / 1000.0
    y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
    x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
    if (y2 - y1) < 0.01 or (x2 - x1) < 0.01:
        return None
    return [round(y1, 4), round(x1, 4), round(y2, 4), round(x2, 4)]


def _normalize_plan(
    data: dict[str, Any],
    *,
    fallback_prompt: str,
    available_features: list[str],
    at_features: list[str],
    planner_used: str,
    raw_text: str = "",
) -> EditPlan:
    scope = str(data.get("scope", "local")).strip().lower()
    if scope not in ("local", "global"):
        scope = "local"

    targets: list[dict[str, Any]] = []
    for raw_t in data.get("targets") or []:
        if not isinstance(raw_t, dict):
            continue
        label = str(raw_t.get("label", "")).strip()
        feature = str(raw_t.get("feature", "")).strip()
        action = str(raw_t.get("action", "modify")).strip().lower()
        if action not in ("replace", "remove", "add", "modify"):
            action = "modify"
        box = _clamp_box(raw_t.get("box_yxyx") or raw_t.get("box") or raw_t.get("bbox"))
        try:
            depth = max(0.0, min(1.0, float(raw_t.get("depth", 0.5))))
        except (TypeError, ValueError):
            depth = 0.5
        if label or feature or box:
            targets.append({
                "label": label or feature or "目标区域",
                "feature": feature,
                "action": action,
                "box_yxyx": box,
                "depth": round(depth, 2),
            })

    avail_set = set(available_features)
    keep = [str(x) for x in (data.get("keep_features") or []) if str(x) in avail_set]
    suppress = [str(x) for x in (data.get("suppress_features") or []) if str(x) in avail_set]
    invoke = [str(x) for x in (data.get("invoke_features") or []) if str(x) in avail_set]
    for feat in at_features:
        if feat in avail_set and feat not in invoke:
            invoke.append(feat)
    suppress = [f for f in suppress if f not in invoke]

    pos = str(data.get("positive_prompt") or "").strip() or fallback_prompt
    try:
        denoise = max(0.15, min(1.0, float(data.get("denoise", 0.72))))
    except (TypeError, ValueError):
        denoise = 0.72
    summary = str(data.get("summary") or "").strip() or f"{'全局' if scope == 'global' else '局部'}改图：{pos[:60]}"
    return EditPlan(
        scope=scope,
        targets=targets,
        keep_features=keep,
        suppress_features=suppress,
        invoke_features=invoke,
        positive_prompt=pos,
        denoise=denoise,
        summary=summary,
        planner_used=planner_used,
        raw_text=raw_text,
    )


def _build_user_message(instruction: str, available_features: list[str], history: list[dict[str, Any]] | None) -> str:
    from .instruction_context import format_context_for_prompt

    parts = []
    ctx = format_context_for_prompt(history or [])
    if ctx:
        parts.append(ctx)
    if available_features:
        parts.append("Available preset features: " + ", ".join(available_features))
    parts.append("Current user instruction: " + instruction)
    parts.append("Resolve any follow-up references (e.g. '刚才/上一步/再调深一点') against Conversation context and return ONLY the JSON EditPlan.")
    return "\n\n".join(parts)


def _decode_generated_tokens(clip: Any, generated: Any) -> str:
    if isinstance(generated, str):
        return generated
    if isinstance(generated, dict):
        for key in ("text", "output", "response"):
            if isinstance(generated.get(key), str):
                return generated[key]
        generated = generated.get("tokens") or generated.get("ids") or generated
    if torch.is_tensor(generated):
        token_ids = generated.detach().cpu().flatten().tolist()
    elif isinstance(generated, (list, tuple)):
        if generated and isinstance(generated[0], (list, tuple)):
            token_ids = [int(x) for x in generated[0]]
        else:
            token_ids = [int(x) for x in generated]
    else:
        return str(generated or "")

    tokenizer = getattr(clip, "tokenizer", None)
    if tokenizer is not None:
        if callable(getattr(tokenizer, "untokenize", None)):
            try:
                return str(tokenizer.untokenize(token_ids))
            except Exception:
                pass
        for attr in ("qwen35_9b", "qwen3vl_8b", "qwen3vl_4b", "qwen3_2b"):
            sub = getattr(tokenizer, attr, None)
            inner = getattr(sub, "tokenizer", sub)
            if inner is not None and callable(getattr(inner, "decode", None)):
                try:
                    return str(inner.decode(token_ids, skip_special_tokens=True))
                except Exception:
                    pass
        if callable(getattr(tokenizer, "decode", None)):
            try:
                return str(tokenizer.decode(token_ids, skip_special_tokens=True))
            except Exception:
                pass
    return ""


def _plan_with_clip_vlm(
    *,
    clip: Any,
    base_tensor: torch.Tensor,
    instruction: str,
    available_features: list[str],
    at_features: list[str],
    history: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> EditPlan:
    if not detect_clip_vlm(clip):
        raise RuntimeError("当前文本编码器不支持多模态看图生成（无 clip.generate）。")

    user_msg = _build_user_message(instruction, available_features, history)
    # Downscale image to <= 512px for fast visual prefill on 8G GPUs.
    img = base_tensor[:1, ..., :3].detach().cpu().float().clamp(0.0, 1.0)
    h, w = int(img.shape[1]), int(img.shape[2])
    if max(h, w) > 512:
        scale = 512.0 / max(h, w)
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        img = torch.nn.functional.interpolate(
            img.movedim(-1, 1), size=(nh, nw), mode="bilinear", align_corners=False
        ).movedim(1, -1)

    try:
        tokens = clip.tokenize(
            user_msg,
            images=[img],
            system_prompt=PLANNER_SYSTEM_PROMPT,
            thinking=False,
        )
    except TypeError:
        tokens = clip.tokenize(user_msg, images=[img])

    generated = clip.generate(
        tokens,
        do_sample=False,
        max_length=384,
        temperature=0.1,
        seed=int(seed),
        mtp=True,
    )
    text = _decode_generated_tokens(clip, generated)
    parsed = _extract_json_object(text)
    if not parsed:
        raise ValueError(f"内置 VLM 未返回有效 JSON 编辑计划：{text[:160]}")
    return _normalize_plan(
        parsed,
        fallback_prompt=instruction,
        available_features=available_features,
        at_features=at_features,
        planner_used="clip_vlm",
        raw_text=text,
    )


_RUNTIME_KEY_LOCK = threading.Lock()
_RUNTIME_API_KEYS: dict[str, str] = {}
_MAX_RUNTIME_KEYS = 32
_BLOCKED_HOSTNAMES = frozenset({"metadata.google.internal", "metadata", "instance-data"})


def set_runtime_api_key(session_id: str, api_key: str) -> bool:
    """Store or clear an external VLM API key in process memory only (never serialized to disk/PNG)."""
    sid = (session_id or "default").strip()[:64] or "default"
    cleaned = (api_key or "").strip()
    with _RUNTIME_KEY_LOCK:
        if not cleaned:
            _RUNTIME_API_KEYS.pop(sid, None)
            return False
        _RUNTIME_API_KEYS[sid] = cleaned
        while len(_RUNTIME_API_KEYS) > _MAX_RUNTIME_KEYS:
            _RUNTIME_API_KEYS.pop(next(iter(_RUNTIME_API_KEYS)))
        return True


def has_runtime_api_key(session_id: str = "default") -> bool:
    sid = (session_id or "default").strip()[:64] or "default"
    with _RUNTIME_KEY_LOCK:
        if _RUNTIME_API_KEYS.get(sid):
            return True
    return bool(os.environ.get("MOSS_VLM_API_KEY", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip())


def resolve_external_api_key(explicit_key: str = "", session_id: str = "default") -> str:
    """Resolve external VLM API key from explicit input, process-memory store, or environment variables."""
    direct = (explicit_key or "").strip()
    if direct and direct not in ("$ENV", "__SESSION__"):
        return direct
    sid = (session_id or "default").strip()[:64] or "default"
    with _RUNTIME_KEY_LOCK:
        mem_key = _RUNTIME_API_KEYS.get(sid, "")
    if mem_key:
        return mem_key
    return (
        os.environ.get("MOSS_VLM_API_KEY", "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )


def _validate_external_api_url(raw_url: str) -> str:
    """Validate outbound VLM endpoint URL to prevent file:// local file read and cloud-metadata SSRF."""
    parsed = urllib.parse.urlparse((raw_url or "").strip())
    # Security best practice (SSRF-001): restrict outbound urllib schemes strictly to http/https
    # because urllib.request.urlopen allows file:// and ftp:// by default.
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("外部 API URL 非法：仅允许 http:// 或 https:// 协议且必须包含有效主机名。")
    if parsed.username or parsed.password:
        raise ValueError("外部 API URL 不允许内嵌账号密码，请通过 API Key 字段或环境变量传入凭证。")

    host = parsed.hostname.strip().lower()
    if host in _BLOCKED_HOSTNAMES:
        raise ValueError("外部 API URL 被拒绝：禁止访问云实例元数据主机。")

    block_private = os.environ.get("MOSS_BLOCK_PRIVATE_API_URLS", "").strip() in ("1", "true", "yes")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None:
        # Always block link-local / cloud metadata ranges (e.g. 169.254.169.254, fe80::/10) and Alibaba metadata IP.
        if ip.is_link_local or str(ip) == "100.100.100.200":
            raise ValueError("外部 API URL 被拒绝：禁止访问链路本地或云元数据地址。")
        if block_private and (ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_multicast):
            raise ValueError("当前服务端已启用私网隔离，禁止访问本地或内网 API 地址。")
    elif block_private and host in ("localhost", "localhost.localdomain"):
        raise ValueError("当前服务端已启用私网隔离，禁止访问 localhost。")

    return parsed.geturl()


class _SafeApiRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect target so an HTTP endpoint cannot redirect to file:// or metadata IPs."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_external_api_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _safe_url_label(raw_url: str) -> str:
    parsed = urllib.parse.urlparse(raw_url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def _encode_pil_jpeg_b64(pil_image: Image.Image, max_side: int = 768) -> str:
    img = pil_image.convert("RGB")
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=86)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _plan_with_external_api(
    *,
    pil_image: Image.Image,
    instruction: str,
    available_features: list[str],
    at_features: list[str],
    api_base_url: str,
    api_key: str,
    api_model: str,
    session_id: str = "default",
    history: list[dict[str, Any]] | None = None,
    timeout: float = 45.0,
) -> EditPlan:
    base = (api_base_url or "").strip().rstrip("/")
    model_name = (api_model or "").strip()
    if not base or not model_name:
        raise ValueError("使用外部 API 规划器时，请填写 API Base URL 和模型名称（例如 gpt-4o-mini / qwen2.5-vl / gemini-2.5-flash）。")

    raw_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    url = _validate_external_api_url(raw_url)
    b64 = _encode_pil_jpeg_b64(pil_image)
    user_msg = _build_user_message(instruction, available_features, history)
    payload = {
        "model": model_name,
        "temperature": 0.1,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_msg},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    effective_key = resolve_external_api_key(api_key, session_id=session_id)
    if effective_key:
        headers["Authorization"] = f"Bearer {effective_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    safe_label = _safe_url_label(url)
    try:
        # Use custom opener when urlopen is unpatched; keep urllib.request.urlopen path compatible with unit-test mocks.
        if getattr(urllib.request.urlopen, "__module__", "") == "urllib.request":
            opener = urllib.request.build_opener(_SafeApiRedirectHandler())
            resp_ctx = opener.open(req, timeout=timeout)
        else:
            resp_ctx = urllib.request.urlopen(req, timeout=timeout)
        with resp_ctx as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:200]
        raise RuntimeError(f"外部 API 请求失败 (HTTP {exc.code}): {detail}") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"无法连接外部 API ({safe_label}): {type(exc).__name__}") from exc

    choices = body.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        raw_content = msg.get("content", "")
        if isinstance(raw_content, list):
            content = "\n".join(str(p.get("text", "")) for p in raw_content if isinstance(p, dict))
        else:
            content = str(raw_content or "")
    parsed = _extract_json_object(content)
    if not parsed:
        raise ValueError(f"外部 API 未返回有效 JSON 编辑计划：{content[:160]}")
    return _normalize_plan(
        parsed,
        fallback_prompt=instruction,
        available_features=available_features,
        at_features=at_features,
        planner_used="external_api",
        raw_text=content,
    )


_FOLLOWUP_RE = re.compile(r"刚才|上一步|上一轮|再|更|继续|它|那个|这件|那件|\b(?:again|more|darker|lighter|previous|that one|it)\b", re.I)


def _plan_with_rules(
    *,
    instruction: str,
    available_features: list[str],
    at_features: list[str],
    history: list[dict[str, Any]] | None = None,
) -> EditPlan:
    text = (instruction or "").strip()
    targets: list[dict[str, Any]] = []

    if _BACKGROUND_RE.search(text):
        targets.append({"label": "背景", "feature": "", "action": "replace", "box_yxyx": None, "depth": 0.15})

    for part, keywords in _PART_SYNONYMS.items():
        if any(kw.casefold() in text.casefold() for kw in keywords):
            matched_feat = next(
                (f for f in available_features if part in f or f.split("/")[-1].strip() == part),
                "",
            )
            targets.append({"label": part, "feature": matched_feat, "action": "modify", "box_yxyx": None, "depth": 0.7})

    # If this is a follow-up turn without an explicit target name, inherit the previous turn's target.
    if not targets and history and _FOLLOWUP_RE.search(text):
        prev = history[-1]
        for raw_t in prev.get("targets") or []:
            lbl = str(raw_t).split(":")[-1].strip()
            if lbl:
                matched_feat = next((f for f in available_features if lbl in f or f.split("/")[-1].strip() == lbl), "")
                targets.append({"label": lbl, "feature": matched_feat, "action": "modify", "box_yxyx": None, "depth": 0.7})

    is_global = bool(_GLOBAL_EDIT_RE.search(text)) and not targets
    scope = "global" if is_global else ("local" if targets else "global")

    sem = resolve_semantic_repaint_plan(
        selected_features=[t["feature"] for t in targets if t["feature"]] or list(available_features),
        semantic_prompt=text,
        available_features=available_features,
    )
    invoked = list(dict.fromkeys([*at_features, *(sem.get("invoked_kv") or [])]))
    suppressed = [f for f in (sem.get("suppressed") or []) if f not in invoked]
    keep = [f for f in available_features if f not in suppressed]
    denoise = 0.52 if scope == "global" else (0.78 if suppressed else 0.68)
    summary = (
        f"离线规则规划（{'全局' if scope == 'global' else '局部'}）："
        + ("、".join(t["label"] for t in targets) if targets else "整图微调")
    )
    return EditPlan(
        scope=scope,
        targets=targets,
        keep_features=keep,
        suppress_features=suppressed,
        invoke_features=invoked,
        positive_prompt=text,
        denoise=denoise,
        summary=summary,
        planner_used="rules_fallback",
    )


def _apply_inline_controls(plan: EditPlan, ctrl: dict[str, Any]) -> EditPlan:
    if ctrl["scope_override"] in ("local", "global"):
        plan.scope = ctrl["scope_override"]
    if ctrl["denoise_override"] is not None:
        plan.denoise = float(ctrl["denoise_override"])

    for feat in ctrl["invoke"]:
        if feat not in plan.invoke_features:
            plan.invoke_features.append(feat)
    for feat in ctrl["suppress"]:
        if feat not in plan.suppress_features:
            plan.suppress_features.append(feat)
        if feat in plan.invoke_features:
            plan.invoke_features.remove(feat)
        if feat in plan.keep_features:
            plan.keep_features.remove(feat)

    plan.feature_weights = dict(ctrl["weights"])
    plan.feature_depths = dict(ctrl["depths"])
    plan.lock_targets = list(ctrl["locks"])
    for t in plan.targets:
        feat = t.get("feature") or ""
        if feat in plan.feature_depths:
            t["depth"] = plan.feature_depths[feat]
    return plan


def plan_instruction_edit(
    *,
    instruction: str,
    base_tensor: torch.Tensor,
    pil_image: Image.Image,
    clip: Any = None,
    available_features: list[str] | tuple[str, ...] = (),
    planner_mode: str = PLANNER_AUTO,
    api_base_url: str = "",
    api_key: str = "",
    api_model: str = "",
    session_id: str = "default",
    history: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> EditPlan:
    """Plan an image edit from natural language using the selected semantic brain."""
    avail = list(dict.fromkeys(str(f) for f in (available_features or ()) if str(f).strip()))
    ctrl = parse_instruction_controls(instruction, avail)
    at_features = ctrl["invoke"]
    cleaned = ctrl["cleaned"]
    if not cleaned and not at_features and not ctrl["suppress"]:
        raise ValueError("请输入改图指令，例如「把外套换成红色皮衣，戴上(小樱/帽子)」。")
    effective_text = cleaned or (" ".join(at_features) if at_features else instruction.strip())

    plan: EditPlan | None = None
    if planner_mode == PLANNER_EXTERNAL_API:
        plan = _plan_with_external_api(
            pil_image=pil_image,
            instruction=effective_text,
            available_features=avail,
            at_features=at_features,
            api_base_url=api_base_url,
            api_key=api_key,
            api_model=api_model,
            session_id=session_id,
            history=history,
        )
    elif planner_mode == PLANNER_CLIP_VLM:
        plan = _plan_with_clip_vlm(
            clip=clip,
            base_tensor=base_tensor,
            instruction=effective_text,
            available_features=avail,
            at_features=at_features,
            history=history,
            seed=seed,
        )
    elif planner_mode == PLANNER_RULES:
        plan = _plan_with_rules(instruction=effective_text, available_features=avail, at_features=at_features, history=history)
    else:
        # PLANNER_AUTO: prefer external API if explicitly configured, else built-in VLM CLIP, else rules.
        if (api_base_url or "").strip() and (api_model or "").strip():
            # Validate URL scheme upfront so invalid/dangerous schemes (e.g. file://) are rejected explicitly.
            _validate_external_api_url(
                (api_base_url.strip().rstrip("/"))
                if api_base_url.strip().rstrip("/").endswith("/chat/completions")
                else f"{api_base_url.strip().rstrip('/')}/chat/completions"
            )
            try:
                plan = _plan_with_external_api(
                    pil_image=pil_image,
                    instruction=effective_text,
                    available_features=avail,
                    at_features=at_features,
                    api_base_url=api_base_url,
                    api_key=api_key,
                    api_model=api_model,
                    session_id=session_id,
                    history=history,
                )
            except Exception as exc:
                log.warning("[MOSS InstructionEdit] external API planner failed, falling back: %s", exc)

        if plan is None and detect_clip_vlm(clip):
            try:
                plan = _plan_with_clip_vlm(
                    clip=clip,
                    base_tensor=base_tensor,
                    instruction=effective_text,
                    available_features=avail,
                    at_features=at_features,
                    history=history,
                    seed=seed,
                )
            except Exception as exc:
                log.warning("[MOSS InstructionEdit] built-in VLM CLIP planner failed, falling back to rules: %s", exc)

        if plan is None:
            plan = _plan_with_rules(instruction=effective_text, available_features=avail, at_features=at_features, history=history)

    return _apply_inline_controls(plan, ctrl)


def _feather_mask(mask_np: np.ndarray, feather: float) -> torch.Tensor:
    arr = np.clip(mask_np.astype(np.float32), 0.0, 1.0)
    if feather and feather > 0:
        img = Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="L")
        img = img.filter(ImageFilter.GaussianBlur(radius=float(feather)))
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)


def _box_to_soft_mask(width: int, height: int, box_yxyx: list[float], feather: float) -> torch.Tensor:
    y1, x1, y2, x2 = box_yxyx
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    px1, py1 = int(round(x1 * width)), int(round(y1 * height))
    px2, py2 = int(round(x2 * width)), int(round(y2 * height))
    radius = max(4, int(min(px2 - px1, py2 - py1) * 0.14))
    draw.rounded_rectangle([px1, py1, px2, py2], radius=radius, fill=255)
    return _feather_mask(np.asarray(canvas, dtype=np.float32) / 255.0, max(feather, 6.0))


def _refine_box_with_sam2(pil_image: Image.Image, box_yxyx: list[float]) -> np.ndarray | None:
    try:
        from . import auto_parts_multi as apm
        if not apm.available("sam2"):
            return None
        rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        y1, x1, y2, x2 = box_yxyx
        px1 = max(0, min(w - 2, int(round(x1 * w))))
        py1 = max(0, min(h - 2, int(round(y1 * h))))
        px2 = max(px1 + 1, min(w - 1, int(round(x2 * w))))
        py2 = max(py1 + 1, min(h - 1, int(round(y2 * h))))
        masks = apm.sam2_boxes(rgb, [(px1, py1, px2, py2)])
        if masks and np.asarray(masks[0]).any():
            return np.asarray(masks[0], dtype=np.float32)
    except Exception:
        return None
    return None


def _segment_known_part(pil_image: Image.Image, label: str) -> np.ndarray | None:
    target_part: str | None = None
    is_bg = label in ("背景", "background")
    if not is_bg:
        for part, kws in _PART_SYNONYMS.items():
            if label == part or any(kw.casefold() in label.casefold() for kw in kws):
                target_part = part
                break
        if target_part is None:
            return None

    try:
        from . import auto_parts_model as parser
        if parser.available():
            if is_bg:
                segs = parser.segment(pil_image, names=("角色",), quality="standard")
                subj = segs.get("角色")
                if subj is not None and subj.any():
                    return (~subj.astype(bool)).astype(np.float32)
            elif target_part is not None:
                segs = parser.segment(pil_image, names=(target_part,), quality="standard")
                m = segs.get(target_part)
                if m is not None and m.any():
                    return m.astype(np.float32)
    except Exception:
        pass

    # Fallback to lightweight rule-based segmentation when SegFormer weights are not installed.
    try:
        from .auto_parts import PART_NAMES, segment_parts
        rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
        if is_bg:
            segs = segment_parts(rgb, ("角色",), "fine")
            subj = segs.get("角色")
            if subj is not None and np.asarray(subj).any():
                return (~np.asarray(subj, dtype=bool)).astype(np.float32)
        elif target_part in PART_NAMES:
            segs = segment_parts(rgb, (target_part,), "fine")
            m = segs.get(target_part)
            if m is not None and np.asarray(m).any():
                return np.asarray(m, dtype=np.float32)
    except Exception:
        return None
    return None


def build_masks_from_plan(
    plan: EditPlan,
    pil_image: Image.Image,
    *,
    feather: float = 6.0,
) -> tuple[dict[str, torch.Tensor], dict[str, float], torch.Tensor | None]:
    """Convert an ``EditPlan`` into per-target pixel masks and depth map metadata."""
    if plan.scope == "global" or not plan.targets:
        return {}, {}, None

    w, h = pil_image.size
    masks: dict[str, torch.Tensor] = {}
    depths: dict[str, float] = {}

    for idx, target in enumerate(plan.targets):
        key = target.get("feature") or target.get("label") or f"target_{idx}"
        box = target.get("box_yxyx")
        mask_tensor: torch.Tensor | None = None

        if box:
            refined = _refine_box_with_sam2(pil_image, box)
            if refined is not None and refined.any():
                mask_tensor = _feather_mask(refined, feather)
            else:
                part_mask = _segment_known_part(pil_image, target.get("label", ""))
                if part_mask is not None and part_mask.any():
                    box_mask = _box_to_soft_mask(w, h, box, 0.0).numpy() > 0.5
                    inter = part_mask * box_mask.astype(np.float32)
                    mask_tensor = _feather_mask(inter if inter.sum() > 25 else part_mask, feather)
                else:
                    mask_tensor = _box_to_soft_mask(w, h, box, feather)
        else:
            part_mask = _segment_known_part(pil_image, target.get("label", ""))
            if part_mask is not None and part_mask.any():
                mask_tensor = _feather_mask(part_mask, feather)

        if mask_tensor is not None and bool(mask_tensor.any()):
            masks[key] = mask_tensor
            depths[key] = float(target.get("depth", 0.5))

    union = torch.stack(list(masks.values()), dim=0).amax(dim=0) if masks else None
    return masks, depths, union


def build_protected_mask_from_locks(
    lock_targets: list[str] | tuple[str, ...],
    pil_image: Image.Image,
    *,
    feather: float = 4.0,
) -> torch.Tensor | None:
    """Segment explicit `[锁:部位]` targets into a combined pixel protection mask."""
    if not lock_targets:
        return None
    parts: list[torch.Tensor] = []
    for target in lock_targets:
        label = str(target or "").strip()
        if not label:
            continue
        seg = _segment_known_part(pil_image, label)
        if seg is not None and seg.any():
            parts.append(_feather_mask(seg, feather))
    if not parts:
        return None
    return torch.stack(parts, dim=0).amax(dim=0).clamp(0.0, 1.0)

