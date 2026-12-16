from importlib.util import find_spec

from .feature_annotations import MossCharacterControl, MossCharacterSource
from .hint_node import MossPartsHint
from .nodes import BakeCharacterPreset, LoadCharacterPreset, PreviewFeatureTokens

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "MossCharacterSource": MossCharacterSource,
    "MossCharacterControl": MossCharacterControl,
    "MossCharacterBake": BakeCharacterPreset,
    "MossCharacterLoad": LoadCharacterPreset,
    "MossCharacterPreview": PreviewFeatureTokens,
    "MossPartsHint": MossPartsHint,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MossCharacterSource": "Add MOSS Character Feature",
    "MossCharacterControl": "Control MOSS Character Feature",
    "MossCharacterBake": "Bake MOSS Character Preset",
    "MossCharacterLoad": "Load MOSS Character Preset",
    "MossCharacterPreview": "Preview MOSS Feature Tokens",
    "MossPartsHint": "MOSS 提示",
    "MossReferenceCards": "MOSS 参考图",
    "MossCharacterPresetImage": "MOSS 角色预设生图",
}
if find_spec("comfy_api") is not None:
    from .feature_scope import MossFeatureScope
    from .scope_draft import MossAutoFeatureScope
    from .pose_sketch_node import MossPoseSketch
    from .preset_routes import register_preset_routes
    from .reference_node import MossReferenceCards
    from .unified_node import MossCharacterPresetImage

    NODE_CLASS_MAPPINGS["MossReferenceCards"] = MossReferenceCards
    NODE_CLASS_MAPPINGS["MossCharacterPresetImage"] = MossCharacterPresetImage
    NODE_CLASS_MAPPINGS["MossFeatureScope"] = MossFeatureScope
    NODE_CLASS_MAPPINGS["MossAutoFeatureScope"] = MossAutoFeatureScope
    NODE_CLASS_MAPPINGS["MossPoseSketch"] = MossPoseSketch
    register_preset_routes()
