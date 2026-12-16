"""参考图数据的自定义 IO 类型：从「MOSS 参考图」节点流向「MOSS 角色预设生图」节点。"""

from __future__ import annotations

import json
from typing import Any

from comfy_api.latest import io

from .reference_cards import file_revisions, parse_cards

# 自定义 socket 类型名，节点间只能用它连接。
MossRefs = io.Custom("MOSS_REFS")


def build_payload(cards: dict[int, dict], images: dict[str, Any] | None = None,
                  masks: dict[str, Any] | None = None) -> dict[str, Any]:
    """把卡片定义与接线数据打包成一个可序列化的字典。"""
    try:
        revisions = list(file_revisions(cards))
    except (ValueError, OSError):
        revisions = []
    return {
        "cards": [cards[slot] for slot in sorted(cards)],
        "images": dict(images or {}),
        "masks": dict(masks or {}),
        "revisions": revisions,
    }


def read_payload(value: Any) -> tuple[dict[int, dict], dict[str, Any], dict[str, Any]]:
    """解析自定义输入；不是 MOSS 参考图数据时给出明确错误。"""
    if value is None:
        return {}, {}, {}
    if not isinstance(value, dict):
        raise ValueError("「图片」输入需要连接 MOSS 参考图节点的参考图数据。")
    raw = value.get("cards") or []
    if not isinstance(raw, list):
        raise ValueError("参考图数据里的 cards 必须是列表。")
    cards = parse_cards(json.dumps(raw))
    return cards, dict(value.get("images") or {}), dict(value.get("masks") or {})
