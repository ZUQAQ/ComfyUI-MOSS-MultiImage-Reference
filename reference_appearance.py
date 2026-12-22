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
_COLORS = r"(?:black|white|gray|grey|silver|blonde|brown|red|orange|yellow|gold|green|blue|purple|pink|aqua|multicolored)"
_COLORED_TAG = re.compile(
    rf"^{_COLORS}_(hair|eyes|coat|jacket|shirt|shorts|skirt|gloves|stockings|thighhighs|helmet|hat|boots|headwear)$"
)
_GENERIC_TAGS = {"thighhighs", "gloves", "bangs", "coat", "jacket", "headwear", "shirt", "shorts", "skirt", "helmet", "hat", "boots", "stockings"}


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


def _tag_group(tag):
    """Return a semantic group so near-duplicate tags collapse to one phrase."""
    colored = _COLORED_TAG.match(tag)
    if colored:
        return "color:" + colored.group(1)
    if tag in ("long_hair", "very_long_hair"):
        return "hair_length"
    if tag in ("braid", "braided_hair"):
        return "braid"
    if tag in ("bangs", "blunt_bangs"):
        return "bangs"
    if tag in ("helmet", "hat", "headgear", "headwear"):
        return "headwear"
    return tag


def dedupe_tags(frames):
    """Merge per-image appearance tags, preferring tags repeated across images."""
    frames = [frame for frame in frames if frame]
    if not frames:
        return []
    tag_sum = defaultdict(float)
    tag_count = defaultdict(int)
    group_sum = defaultdict(float)
    group_count = defaultdict(int)
    group_tags = defaultdict(set)
    for frame in frames:
        frame_groups = {}
        for tag, score in frame.items():
            tag_sum[tag] += score
            tag_count[tag] += 1
            group = _tag_group(tag)
            group_tags[group].add(tag)
            frame_groups[group] = max(frame_groups.get(group, 0.0), score)
        for group, score in frame_groups.items():
            group_sum[group] += score
            group_count[group] += 1
    chosen = {}
    covered = set()
    for group, tags in group_tags.items():
        representative = max(
            tags,
            key=lambda tag: (tag_count[tag], tag_sum[tag], len(tag), tag),
        )
        chosen[group] = representative
        colored = _COLORED_TAG.match(representative)
        if colored:
            covered.add(colored.group(1))
        if representative == "long_coat":
            covered.add("coat")
    representatives = []
    for group, tag in chosen.items():
        if tag in _GENERIC_TAGS and tag in covered:
            continue
        representatives.append((group, tag))
    representatives.sort(key=lambda item: (-group_sum[item[0]], -group_count[item[0]], item[1]))
    return [tag for group, tag in representatives]


def describe_sources(sources, models_root, shared_models, categories=None):
    session, names = _load(*_assets(models_root, shared_models))
    categories = categories or {}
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
        category = categories.get(source.name) or source.name
        if category in {"主体", "角色"}:
            head = _pixels(source, inp.shape[1], head_detail=True)
            head_scores = session.run(None, {inp.name: head})[0][0]
            head_tags = select_tags(names, head_scores, threshold=0.45)
            for tag, score in head_tags.items():
                if _HEAD_TAGS.search(tag):
                    tags[tag] = max(score, tags.get(tag, 0))
        evidence[source.name].append(tags)
    descriptions = {}
    for name, frames in evidence.items():
        ranked = dedupe_tags(frames)
        if ranked:
            descriptions[name] = ", ".join(tag.replace("_", " ") for tag in ranked[:12])
    return descriptions
