"""RTX 50-series (Blackwell) & SageAttention 2 acceleration helpers.

Zero extra models required. When ``rtx50_accel`` is enabled:
1. Enables CUDA TF32 / reduced-precision BF16 & FP16 Tensor Core reduction flags
   for the duration of sampling (restored cleanly on exit).
2. If ``sageattention`` (SageAttention 2) is installed in the active Python
   environment, routes both ComfyUI's base model attention (via
   ``transformer_options["optimized_attention_override"]``) and MOSS SnapRef's
   ``feature_attention.blend_prepared`` through SageAttention 2 with automatic
   fallback to PyTorch SDPA on unsupported shapes/masks.
3. If ``sageattention`` is not yet installed, gracefully falls back to
   Blackwell TF32 + PyTorch SDPA without raising an error.
"""
from __future__ import annotations

from contextlib import contextmanager
import inspect
import logging
from typing import Any, Iterator

import torch

from . import feature_attention


def detect_sage_attention() -> dict[str, Any]:
    """Detect SageAttention 2 availability and CUDA compute capability."""
    info: dict[str, Any] = {
        "sage2": False,
        "sage2_mask": False,
        "sage2_fn": None,
        "sm": None,
    }
    if torch.cuda.is_available():
        try:
            info["sm"] = tuple(torch.cuda.get_device_capability(0))
        except Exception:
            info["sm"] = None
    try:
        from sageattention import sageattn

        info["sage2"] = True
        info["sage2_fn"] = sageattn
        try:
            info["sage2_mask"] = "attn_mask" in inspect.signature(sageattn).parameters
        except (TypeError, ValueError):
            info["sage2_mask"] = False
    except Exception:
        pass
    return info


def _build_comfy_sage_override(sageattn_fn: Any):
    """Build a ComfyUI ``optimized_attention_override`` callback backed by SageAttention 2."""
    comfy_attention_sage = None
    try:
        from comfy.ldm.modules import attention as comfy_attn

        if getattr(comfy_attn, "SAGE_ATTENTION_IS_AVAILABLE", False):
            comfy_attention_sage = getattr(comfy_attn, "attention_sage", None)
    except Exception:
        comfy_attention_sage = None

    def _override(original_func, *args, **kwargs):
        if comfy_attention_sage is not None:
            try:
                return comfy_attention_sage(*args, **kwargs)
            except Exception as exc:
                logging.debug("MOSS 50系加速回退原生注意力: %s", exc)
                return original_func(*args, **kwargs)
        # Fallback direct sageattn call when ComfyUI's attention_sage wasn't initialized at startup.
        try:
            if len(args) >= 4:
                q, k, v, heads = args[0], args[1], args[2], args[3]
            else:
                return original_func(*args, **kwargs)
            mask = args[4] if len(args) > 4 else kwargs.get("mask")
            skip_reshape = bool(kwargs.get("skip_reshape", False))
            skip_output_reshape = bool(kwargs.get("skip_output_reshape", False))
            if (
                not torch.is_tensor(q)
                or q.device.type != "cuda"
                or q.dtype not in (torch.float16, torch.bfloat16)
                or mask is not None
            ):
                return original_func(*args, **kwargs)
            if skip_reshape:
                out = sageattn_fn(q, k, v, is_causal=False, tensor_layout="HND", sm_scale=kwargs.get("scale"))
                if not skip_output_reshape:
                    b, h, l, d = out.shape
                    out = out.transpose(1, 2).reshape(b, l, h * d)
                return out
            b, l, dim = q.shape
            head_dim = dim // int(heads)
            q_h = q.view(b, l, int(heads), head_dim)
            k_h = k.view(b, -1, int(heads), head_dim)
            v_h = v.view(b, -1, int(heads), head_dim)
            out = sageattn_fn(q_h, k_h, v_h, is_causal=False, tensor_layout="NHD", sm_scale=kwargs.get("scale"))
            if skip_output_reshape:
                return out.transpose(1, 2)
            return out.reshape(b, l, dim)
        except Exception as exc:
            logging.debug("MOSS 50系加速直连 SageAttention 2 回退: %s", exc)
            return original_func(*args, **kwargs)

    return _override


@contextmanager
def _cuda_fast_math_guard(enabled: bool) -> Iterator[None]:
    if not enabled or not torch.cuda.is_available():
        yield
        return
    saved: list[tuple[Any, str, Any]] = []
    targets = [
        (torch.backends.cuda.matmul, "allow_tf32", True),
        (torch.backends.cudnn, "allow_tf32", True),
        (torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True),
        (torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True),
    ]
    for obj, attr, val in targets:
        if hasattr(obj, attr):
            try:
                saved.append((obj, attr, getattr(obj, attr)))
                setattr(obj, attr, val)
            except Exception:
                pass
    try:
        yield
    finally:
        for obj, attr, old_val in reversed(saved):
            try:
                setattr(obj, attr, old_val)
            except Exception:
                pass


@contextmanager
def rtx50_accel_context(
    model_patcher: Any,
    *,
    enabled: bool = False,
) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Activate RTX 50-series (Blackwell) + SageAttention 2 optimizations for sampling."""
    if not enabled:
        yield model_patcher, {"enabled": False, "backend": "default", "sage2_available": False}
        return

    detected = detect_sage_attention()
    sage_fn = detected["sage2_fn"]
    sage_available = bool(detected["sage2"] and sage_fn is not None)
    accel_info: dict[str, Any] = {
        "enabled": True,
        "backend": "sageattention2" if sage_available else "blackwell_tf32_sdpa",
        "sage2_available": sage_available,
        "sm": list(detected["sm"]) if detected["sm"] else None,
    }

    patched_model = model_patcher
    if sage_available and model_patcher is not None:
        if hasattr(model_patcher, "clone"):
            patched_model = model_patcher.clone()
        model_opts = getattr(patched_model, "model_options", None)
        if isinstance(model_opts, dict):
            topts = dict(model_opts.get("transformer_options") or {})
            topts["optimized_attention_override"] = _build_comfy_sage_override(sage_fn)
            model_opts["transformer_options"] = topts
        logging.info("MOSS 50系加速优化已启用：SageAttention 2 + Blackwell Tensor Core 优化。")
    else:
        logging.info(
            "MOSS 50系加速优化已启用：Blackwell TF32/SDPA 优化（未检测到 sageattention 包，已自动安全回退；安装 sageattention 后可解锁完整 SageAttention 2 加速）。"
        )

    with _cuda_fast_math_guard(True):
        if sage_available:
            with feature_attention.use_sage_attention(sage_fn, supports_mask=bool(detected["sage2_mask"])):
                yield patched_model, accel_info
        else:
            yield patched_model, accel_info
