"""Read visible anime appearance tags from the source images used for baking."""
from __future__ import annotations

import csv
from collections import defaultdict
from functools import lru_cache
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image

MODEL_NAME = "wd-v1-4-moat-tagger-v2"
_APPEARANCE = re.compile(
    r"^(?:(?:black|white|gray|grey|silver|blonde|brown|red|orange|yellow|gold|green|blue|purple|pink|aqua|multicolored)"
    r"_(?:hair|eyes|coat|jacket|shirt|shorts|skirt|gloves|stockings|thighhighs|helmet|hat|boots|headwear)"
    r"|long_hair|very_long_hair|short_hair|messy_hair|bangs|blunt_bangs|braid|braided_hair|ponytail|twintails"
    r"|hair_ornament|helmet|hat|jacket|coat|long_coat|long_sleeves"
    r"|shorts|belt|garter_straps|thighhighs|gloves|armor|headgear|collar|cape|corset|breastplate)$"
)
_HEAD_TAGS = re.compile(r"(?:helmet|hat|headgear|headwear)$")


def _assets(models_root, shared_models):
    import folder_paths

    try:
        configured = folder_paths.get_folder_paths("wd14_tagger")
    except KeyError:
        configured = []
    roots = [Path(path) for path in configured]
    roots += [Path(models_root) / "wd14_tagger", Path(shared_models) / "wd14_tagger"]
    for root in dict.fromkeys(roots):
        model, tags = root / f"{MODEL_NAME}.onnx", root / f"{MODEL_NAME}.csv"
        if model.is_file() and tags.is_file():
            return model, tags
    raise RuntimeError("找不到本地 WD14 外观识别模型及标签表。")


@lru_cache(maxsize=1)
def _load(model, tags):
    try:
        import onnxruntime
    except ImportError as exc:
        raise RuntimeError("缺少 onnxruntime，无法自动识别参考外观。") from exc
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    session = onnxruntime.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    with tags.open(encoding="utf-8-sig", newline="") as handle:
        names = [row["name"] if row["category"] == "0" else "" for row in csv.DictReader(handle)]
    return session, names


def _pixels(source, size, head_detail=False):
    rgb = source.image[0].numpy()
    if source.mask is not None:
        mask = source.mask.numpy()
        ys, xs = np.nonzero(mask > 0.25)
        if not len(xs):
            return None
        roi = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        alpha = mask[roi][..., None]
        rgb = rgb[roi] * alpha + (1.0 - alpha)
    if head_detail:
        rgb = rgb[:max(1, round(rgb.shape[0] * 0.42))]
    image = Image.fromarray(np.rint(rgb * 255).astype("uint8"))
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    square = Image.new("RGB", (size, size), (255, 255, 255))
    square.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return np.ascontiguousarray(np.asarray(square, dtype=np.float32)[None, :, :, ::-1])


def select_tags(names, scores, threshold=0.35):
    if len(names) != len(scores):
        raise RuntimeError("WD14 模型与标签表版本不一致。")
    selected = [(name, float(score)) for name, score in zip(names, scores)
                if score >= threshold and _APPEARANCE.fullmatch(name)]
    return dict(sorted(selected, key=lambda item: item[1], reverse=True)[:18])


def describe_sources(sources, models_root, shared_models):
    session, names = _load(*_assets(models_root, shared_models))
    inp, = session.get_inputs()
    if len(inp.shape) != 4 or inp.shape[-1] != 3 or not isinstance(inp.shape[1], int):
        raise RuntimeError("WD14 模型图像格式不受支持。")
    evidence = defaultdict(list)
    for source in sources:
        if source.weight <= 0:
            continue
        pixels = _pixels(source, inp.shape[1])
        if pixels is None:
            continue
        scores = session.run(None, {inp.name: pixels})[0][0]
        tags = select_tags(names, scores)
        if source.name in {"主体", "角色"}:
            head = _pixels(source, inp.shape[1], head_detail=True)
            head_scores = session.run(None, {inp.name: head})[0][0]
            head_tags = select_tags(names, head_scores, threshold=0.45)
            for tag, score in head_tags.items():
                if _HEAD_TAGS.search(tag):
                    tags[tag] = max(score, tags.get(tag, 0))
        evidence[source.name].append(tags)
    descriptions = {}
    for name, frames in evidence.items():
        all_tags = {tag for frame in frames for tag in frame}
        generic = {tag.split("_")[-1] for tag in all_tags if "_" in tag}
        if "long_hair" in all_tags:
            all_tags.discard("very_long_hair")
        all_tags.difference_update(generic & {"thighhighs", "gloves", "bangs", "coat", "jacket", "headwear"})
        ranked = sorted(all_tags, key=lambda tag: (-sum(frame.get(tag, 0) for frame in frames), tag))
        if ranked:
            descriptions[name] = ", ".join(tag.replace("_", " ") for tag in ranked[:12])
    return descriptions
