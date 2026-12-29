"""Pluggable base-model backend registry for MOSS and future DiT/diffusion models.

Decouples model architecture detection, KV geometry, VAE alignment checks, and
VLM-capable CLIP detection from higher-level preset, repaint, and instruction
editing nodes. Existing MOSS-Image workflows stay 100% default and unchanged,
while other ComfyUI diffusion models (e.g., FLUX / Qwen-Image / SD3.5 / Anima)
can plug in via ``register_backend`` or fall back cleanly to ``GenericDiffusionBackend``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelCapabilities:
    backend_id: str
    display_name: str
    supports_kv_cache: bool
    supports_native_edit: bool
    latent_downsample: int = 16
    kv_layers: int | None = None
    kv_dim: int | None = None


def _unwrap_dm(model: Any) -> Any:
    inner = getattr(model, "model", model)
    return getattr(inner, "diffusion_model", inner)


def _has_vision_capability(obj: Any) -> bool:
    if obj is None:
        return False
    t = getattr(obj, "transformer", obj)
    inner = getattr(t, "model", t)
    for target in (obj, t, inner):
        if any(
            hasattr(target, attr)
            for attr in ("visual", "vision_tower", "vision_model", "multi_modal_projector", "get_vision_tower")
        ):
            return True
    cls_name = type(t).__name__.lower()
    return any(tag in cls_name for tag in ("vl", "vision", "qwen35", "qwen3_5", "multimodal"))


def detect_clip_vlm(clip: Any) -> bool:
    """Return True if the connected ComfyUI CLIP supports multimodal ``generate()``."""
    if clip is None:
        return False
    if not callable(getattr(clip, "generate", None)):
        return False
    if not callable(getattr(clip, "tokenize", None)):
        return False
    # Check underlying cond_stage_model for actual multimodal vision capability when present,
    # so text-only encoders exposing a generic generate() stub do not falsely pass VLM detection.
    cond_stage = getattr(clip, "cond_stage_model", None)
    if cond_stage is None:
        return True
    if _has_vision_capability(cond_stage):
        return True
    checked_submodels = 0
    for attr in dict.fromkeys(("qwen35_9b", "qwen3vl_8b", "qwen3vl_4b", "qwen3_2b", *dir(cond_stage))):
        if attr.startswith("_"):
            continue
        sub = getattr(cond_stage, attr, None)
        if sub is None or callable(sub) or isinstance(sub, (str, int, float, bool, tuple, list, dict, set)):
            continue
        checked_submodels += 1
        if _has_vision_capability(sub):
            return True
    return checked_submodels == 0


class BaseModelBackend:
    """Interface for a diffusion base model backend."""

    backend_id: str = "base"
    display_name: str = "Base Model"

    def matches(self, model: Any) -> bool:
        raise NotImplementedError

    def capabilities(self, model: Any) -> ModelCapabilities:
        raise NotImplementedError

    def describe_model(self, model: Any) -> dict[str, Any]:
        caps = self.capabilities(model)
        dm = _unwrap_dm(model)
        return {
            "backend_id": caps.backend_id,
            "display_name": caps.display_name,
            "model_class": type(dm).__name__,
            "supports_kv_cache": caps.supports_kv_cache,
            "supports_native_edit": caps.supports_native_edit,
            "latent_downsample": caps.latent_downsample,
            "kv_layers": caps.kv_layers,
            "kv_dim": caps.kv_dim,
        }


class MossImageBackend(BaseModelBackend):
    """Native MOSS-Image backend (SnapRef KV cache + spatial layout + 8G streaming)."""

    backend_id = "moss_image"
    display_name = "MOSS-Image"

    def matches(self, model: Any) -> bool:
        dm = _unwrap_dm(model)
        if dm is None:
            return False
        t = type(dm)
        return (
            t.__name__ == "MOSSImage"
            or str(getattr(t, "__module__", "")).startswith("comfy.ldm.moss_image")
            or (hasattr(dm, "preprocess_refs") and hasattr(dm, "layers"))
        )

    def capabilities(self, model: Any) -> ModelCapabilities:
        dm = _unwrap_dm(model)
        layers = len(getattr(dm, "layers", ())) or 42
        dim = getattr(getattr(dm, "video_embedder", None), "out_features", None) or 3072
        return ModelCapabilities(
            backend_id=self.backend_id,
            display_name=self.display_name,
            supports_kv_cache=True,
            supports_native_edit=hasattr(dm, "preprocess_refs"),
            latent_downsample=16,
            kv_layers=int(layers),
            kv_dim=int(dim),
        )


class GenericDiffusionBackend(BaseModelBackend):
    """Fallback backend enabling instruction & masked editing on non-MOSS ComfyUI models."""

    backend_id = "generic_diffusion"
    display_name = "Generic ComfyUI Diffusion"

    def matches(self, model: Any) -> bool:
        return model is not None

    def capabilities(self, model: Any) -> ModelCapabilities:
        dm = _unwrap_dm(model)
        name = type(dm).__name__.lower() if dm is not None else ""
        # Flux/SD3/Qwen-Image typically use 8x or 16x latent downsampling.
        downsample = 16 if ("flux2" in name or "moss" in name) else 8
        layers = None
        for attr in ("layers", "double_blocks", "joint_blocks", "transformer_blocks"):
            seq = getattr(dm, attr, None)
            if seq is not None:
                try:
                    layers = len(seq)
                    break
                except TypeError:
                    pass
        return ModelCapabilities(
            backend_id=self.backend_id,
            display_name=f"{type(dm).__name__} (Generic)" if dm is not None else self.display_name,
            supports_kv_cache=False,
            supports_native_edit=hasattr(dm, "preprocess_refs"),
            latent_downsample=downsample,
            kv_layers=layers,
            kv_dim=None,
        )


_BACKENDS: list[BaseModelBackend] = [
    MossImageBackend(),
    GenericDiffusionBackend(),
]


def register_backend(backend: BaseModelBackend, *, prepend: bool = True) -> None:
    """Register a custom base-model backend (checked before GenericDiffusionBackend)."""
    global _BACKENDS
    _BACKENDS = [b for b in _BACKENDS if b.backend_id != backend.backend_id]
    if prepend:
        _BACKENDS.insert(0, backend)
    else:
        # Insert right before the catch-all GenericDiffusionBackend.
        idx = max(0, len(_BACKENDS) - 1)
        _BACKENDS.insert(idx, backend)


def list_backends() -> list[dict[str, str]]:
    return [{"backend_id": b.backend_id, "display_name": b.display_name} for b in _BACKENDS]


def resolve_backend(model: Any) -> BaseModelBackend:
    """Return the first registered backend matching ``model``."""
    for backend in _BACKENDS:
        try:
            if backend.matches(model):
                return backend
        except Exception:
            continue
    return _BACKENDS[-1]
