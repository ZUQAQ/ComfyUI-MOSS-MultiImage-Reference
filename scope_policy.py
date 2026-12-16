# scope_policy.py
from __future__ import annotations

from .feature_annotations import Control

LEGACY_MODE = "随工作流（兼容）"
TEXT_MODE = "仅蒙版（文生图）"
LOCAL_MODE = "底图局部重绘"
ONLY_DRAWN = "只用已绘制特征"
KEEP_UNPAINTED = "保留未绘制特征"

_EXCLUDED_REASONS = ("明确排除", "明确替换")


def match_scope_names(painted, available):
    available = set(available)
    painted = tuple(painted)
    matched = {name: name for name in painted if name in available}
    for original, alias in (("主体", "角色"), ("角色", "主体")):
        if original in painted and original not in matched and alias in available and alias not in matched.values():
            matched[original] = alias
    return matched


def uses_layout(mode: str, layout_file) -> bool:
    if mode == LEGACY_MODE:
        return bool(layout_file)
    if mode == TEXT_MODE:
        return False
    if mode == LOCAL_MODE:
        if not layout_file:
            raise ValueError(
                "「底图局部重绘」需要底图。请选择图片，或切换到「仅蒙版（文生图）」。"
            )
        return True
    raise ValueError(f"不支持的模式：{mode!r}")


def select_scoped_controls(
    controls: list[Control],
    weights: dict | None,
    claimed: set,
    keep_unpainted: bool,
    manual_strengths: dict,
    semantic_report: dict | None,
) -> tuple[Control, ...]:
    """Reserve active regions for their own visual reference, blending at feathered edges."""
    if weights is None:
        return tuple(controls)

    report = semantic_report or {}
    by_name = {control.name: control for control in controls}
    candidates = [
        (by_name[name], gain) for name, gain in weights.items()
        if manual_strengths.get(name, 1.0) > 0 and
        report.get(name, {}).get("reason") not in _EXCLUDED_REASONS
    ]
    candidates.sort(key=lambda entry: float(entry[0].mask.sum()))
    coverage = None
    scoped = {}
    for control, gain in candidates:
        mask = control.mask
        effective = mask if coverage is None else mask * (1.0 - coverage)
        if effective.any():
            scoped[control.name] = Control(control.name, gain, effective)
        coverage = mask if coverage is None else coverage.maximum(mask)

    result = []
    for name, control in by_name.items():
        judgment = report.get(name)
        if name in scoped:
            effective = scoped[name]
            if judgment is not None:
                judgment.update(weight=effective.strength, reason="作用域图层强度")
        elif not keep_unpainted or name in claimed:
            effective = Control(name, 0.0, None)
            if judgment is not None and judgment["weight"] > 0:
                judgment.update(weight=0.0, reason="未启用作用域图层")
        elif coverage is not None and control.strength > 0:
            outside = 1.0 - coverage
            effective = Control(name, control.strength, outside)
        else:
            effective = control
        result.append(effective)
    return tuple(result)

