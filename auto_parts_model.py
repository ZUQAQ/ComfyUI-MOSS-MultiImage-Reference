"""Model-based part masks for the reference-image auto buttons.

Optional path: when the SegFormer clothes parser weights are present under
``models/moss_parts/segformer_b2_clothes`` (or ``$MOSS_PARTS_MODEL_DIR``), the
``/moss_character/segment`` endpoint can answer ``quality="model"`` with real
semantic segmentation. If the weights are missing the caller falls back to the
rule tiers in :mod:`auto_parts`, so the plugin still works offline.

Weights: mattmdjaga/segformer_b2_clothes (ATR labels, license "other").
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from .auto_parts import PART_NAMES, _clean

MODEL_DIR_ENV = "MOSS_PARTS_MODEL_DIR"
MODEL_REPO_ID = "mattmdjaga/segformer_b2_clothes"

# ATR label ids: 1 hat, 2 hair, 3 sunglasses, 4 upper-clothes, 5 skirt, 6 pants,
# 7 dress, 8 belt, 9-10 shoes, 11 face, 16 bag, 17 scarf.
FACE_LABELS = (11,)
HAIR_LABELS = (2,)
CLOTHES_LABELS = (4, 5, 6, 7)
SUBJECT_LABELS = tuple(range(1, 18))
EXTRA_LABELS = {
    "帽子": (1,),
    "配饰": (3, 8, 16, 17),
    "鞋": (9, 10),
}


def model_dir() -> str | None:
    """Return the weights directory when it looks complete."""
    candidates = [os.environ.get(MODEL_DIR_ENV, "")]
    try:
        import folder_paths  # type: ignore

        try:
            roots = list(folder_paths.get_folder_paths("moss_parts"))
        except KeyError:
            roots = []
        for root in roots:
            candidates.append(os.path.join(root, "segformer_b2_clothes"))
        for key in ("diffusion_models", "checkpoints", "loras"):
            try:
                for p in folder_paths.get_folder_paths(key):
                    candidates.append(os.path.join(os.path.dirname(p), "moss_parts", "segformer_b2_clothes"))
            except KeyError:
                pass
        models_root = folder_paths.models_dir
        candidates.append(os.path.join(models_root, "moss_parts", "segformer_b2_clothes"))
    except Exception:  # pragma: no cover - outside ComfyUI
        pass
    for candidate in candidates:
        if not candidate:
            continue
        weights = os.path.join(candidate, "model.safetensors")
        config = os.path.join(candidate, "config.json")
        if os.path.isfile(weights) and os.path.isfile(config):
            return candidate
    return None


def available() -> bool:
    if model_dir() is None:
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=2)
def _load(directory: str):
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    processor = SegformerImageProcessor.from_pretrained(directory, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(directory, local_files_only=True)
    model.eval()
    # Keep the GPU for sampling: the parser runs on CPU in a few hundred ms.
    model.to("cpu")
    return processor, model


def predict_labels(image, directory, quality=None):
    processor, model = _load(directory)
    import torch
    import torch.nn.functional as functional

    width, height = image.size
    size = {"fast": 320, "standard": 512, "fine": 768}.get(quality)
    options = {"size": {"height": size, "width": size}} if size else {}
    inputs = processor(images=image.convert("RGB"), return_tensors="pt", **options)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = functional.interpolate(
        outputs.logits,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return logits.argmax(dim=1)[0].numpy().astype(np.int32)


def segment(image, names=None, quality=None):
    directory = model_dir()
    if directory is None:
        raise RuntimeError("没有找到衣服解析权重")
    prediction = predict_labels(image, directory, quality)

    parts = {
        "脸": np.isin(prediction, FACE_LABELS),
        "头发": np.isin(prediction, HAIR_LABELS),
        "服装": np.isin(prediction, CLOTHES_LABELS),
        "角色": np.isin(prediction, SUBJECT_LABELS),
    }
    for name, labels in EXTRA_LABELS.items():
        parts[name] = np.isin(prediction, labels)
    result = {}
    for name in tuple(names) if names else PART_NAMES:
        mask = parts.get(name)
        if mask is None:
            continue
        result[name] = _clean(mask, 3, 1)
    return result
