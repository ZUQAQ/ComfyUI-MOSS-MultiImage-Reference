"""「MOSS 参考图」节点：独立维护参考图片卡片，把图片、遮罩与特征配置交给生图节点。"""

from __future__ import annotations

import torch
from comfy_api.latest import io

from .moss_refs import MossRefs, build_payload
from .reference_cards import file_revisions, parse_cards


def _grow(name, prefix, type_cls, minimum=0):
    return io.Autogrow.Input(name, optional=True, template=io.Autogrow.TemplatePrefix(
        input=type_cls.Input(prefix.rstrip("_"), optional=True), prefix=prefix, min=minimum, max=32
    ))


def _first_image(images, cards):
    for key in sorted(images or {}):
        value = images[key]
        if torch.is_tensor(value) and value.ndim == 4 and value.shape[0]:
            return value[:1]
    for card in sorted(cards.values(), key=lambda item: item["slot"]):
        if not card["enabled"] or not card["file"]:
            continue
        try:
            from nodes import LoadImage
            from .reference_cards import _input_path
            image, _ = LoadImage().load_image(str(_input_path(card["file"])))
            return image[:1]
        except (ValueError, OSError, RuntimeError):
            continue
    return None


class MossReferenceCards(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MossReferenceCards",
            display_name="MOSS 参考图",
            category="MOSS Character",
            description="参考图片位随连线扩展。选图、框选、写特征后把参考图数据交给 MOSS 角色预设生图节点。",
            inputs=[
                _grow("images", "image_", io.Image),
                _grow("source_masks", "mask_", io.Mask),
                io.String.Input("reference_cards", default="[]", optional=True, advanced=True,
                                display_name="参考图卡片数据"),
            ],
            outputs=[
                MossRefs.Output(id="reference", display_name="参考图数据"),
                io.Image.Output(id="preview", display_name="预览"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, reference_cards="[]", **kwargs):
        try:
            return file_revisions(parse_cards(reference_cards or "[]"))
        except (AttributeError, TypeError, ValueError, OSError):
            return float("nan")

    @classmethod
    def execute(cls, reference_cards="[]", images=None, source_masks=None) -> io.NodeOutput:
        cards = parse_cards(reference_cards or "[]")
        payload = build_payload(cards, images, source_masks)
        preview = _first_image(images, cards)
        if preview is None:
            preview = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        return io.NodeOutput(payload, preview)
