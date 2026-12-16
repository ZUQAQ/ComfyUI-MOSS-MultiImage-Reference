from __future__ import annotations

from .feature_annotations import Control


def restore_muted_scope_features(scope_names, manual_strengths, controls, default=1.0):
    """An enabled scope layer is an explicit request to redraw that feature.

    Stale hidden ``preset_strengths`` zeros (for example copied from an older
    workflow) should not block it. Restore those features to the neutral weight
    and let the scope layer's own strength drive the gain.
    """
    names = list(scope_names or ())
    if not names:
        return manual_strengths, controls, ()
    manual = dict(manual_strengths)
    restored = []
    for name in names:
        if manual.get(name) == 0:
            manual[name] = default
            restored.append(name)
    if not restored:
        return manual_strengths, controls, ()
    restored_set = set(restored)
    updated = tuple(
        Control(control.name, default if control.name in restored_set and control.strength == 0 else control.strength,
                control.mask)
        for control in controls
    )
    return manual, updated, tuple(restored)


def scope_repair_message(restored):
    names = list(restored or ())
    if not names:
        return ""
    return "已自动恢复为 0 的特征强度：" + "、".join(names) + "（按作用域图层强度生效）"
