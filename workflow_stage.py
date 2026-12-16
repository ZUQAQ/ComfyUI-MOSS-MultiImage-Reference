# workflow_stage.py
"""Workflow stage rules for the unified node.

Two stages are codified:
  * saving: only the reference image may be requested (never feature_scope).
  * generating: feature_scope is requested when unresolved; reference is
    requested only when temporary and unresolved.

Input values use a three-state convention:
  * Ellipsis (...) -> optional input is disconnected.
  * None           -> input is connected but lazily unresolved.
  * anything else  -> input is connected and resolved.
"""

from typing import Any, List

__all__ = ["requested_stage_inputs", "require_saved_preset"]

_SAVED_PRESET_ERROR = (
    "请先在「创建角色」里点击「提取并保存预设」，再选择已保存的预设生图。"
)


def requested_stage_inputs(
    *,
    new_preset: bool,
    saving: bool,
    temporary: bool,
    reference: Any = ...,
    feature_scope: Any = ...,
) -> List[str]:
    """Return the input names that must be connected for the current stage.

    Args:
        new_preset: True when generating from a new, unsaved preset.
        saving: True when the node is in the saving stage.
        temporary: True when the reference image is temporary.
        reference: Reference image input; Ellipsis means disconnected,
            None means connected but unresolved.
        feature_scope: Feature scope input; same three-state convention.

    Returns:
        A list of input names to request, in a stable order.
    """
    requested: List[str] = []

    if saving:
        # Saving only ever needs the reference image; never the scope.
        if reference is None:
            requested.append("reference")
        return requested

    if new_preset:
        # Validation rejects this case later; request nothing here.
        return requested

    if feature_scope is None:
        requested.append("feature_scope")

    if temporary and reference is None:
        requested.append("reference")

    return requested


def require_saved_preset(*, new_preset: bool, saving: bool) -> None:
    """Reject generating from a new, unsaved preset.

    Raises:
        ValueError: With an actionable Chinese message when ``new_preset`` is
            True and the node is not in the saving stage.
    """
    if new_preset and not saving:
        raise ValueError(_SAVED_PRESET_ERROR)

