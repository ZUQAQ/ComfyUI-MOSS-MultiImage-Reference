from importlib.util import find_spec

__version__ = "2.0.0"

from .feature_annotations import MossCharacterControl, MossCharacterSource
from .hint_node import MossPartsHint
from .module_control import MossModuleControl
from .workflow_switch import MossWorkflowSwitch
from .nodes import BakeCharacterPreset, LoadCharacterPreset, PreviewFeatureTokens

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "MossCharacterSource": MossCharacterSource,
    "MossCharacterControl": MossCharacterControl,
    "MossCharacterBake": BakeCharacterPreset,
    "MossCharacterLoad": LoadCharacterPreset,
    "MossCharacterPreview": PreviewFeatureTokens,
    "MossPartsHint": MossPartsHint,
    "MossWorkflowSwitch": MossWorkflowSwitch,
    "MossModuleControl": MossModuleControl,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MossCharacterSource": "Add MOSS Character Feature",
    "MossCharacterControl": "Control MOSS Character Feature",
    "MossCharacterBake": "Bake MOSS Character Preset",
    "MossCharacterLoad": "Load MOSS Character Preset",
    "MossCharacterPreview": "Preview MOSS Feature Tokens",
    "MossPartsHint": "MOSS 提示",
    "MossWorkflowSwitch": "MOSS 工作区开关（生图 / 重绘）",
    "MossModuleControl": "MOSS 模块中控",
    "MossReferenceCards": "MOSS 参考图",
    "MossCharacterPresetImage": "MOSS 角色预设生图",
    "MossPresetManager": "MOSS 预设管理",
    "MossInstructionEdit": "MOSS 指令改图",
}
if find_spec("comfy_api") is not None:
    from .feature_scope import MossFeatureScope
    from .generation_control import MossGenerationControl
    from .instruction_edit import MossInstructionEdit
    from .scope_draft import MossAutoFeatureScope
    from .pose_sketch_node import MossPoseSketch
    from .preset_manager import MossPresetManager
    from .preset_routes import register_preset_routes
    from .reference_node import MossReferenceCards
    from .repaint_studio import MossRepaintStudio
    from .unified_node import MossCharacterPresetImage

    NODE_CLASS_MAPPINGS["MossReferenceCards"] = MossReferenceCards
    NODE_CLASS_MAPPINGS["MossCharacterPresetImage"] = MossCharacterPresetImage
    NODE_CLASS_MAPPINGS["MossFeatureScope"] = MossFeatureScope
    NODE_CLASS_MAPPINGS["MossRepaintStudio"] = MossRepaintStudio
    NODE_CLASS_MAPPINGS["MossGenerationControl"] = MossGenerationControl
    NODE_CLASS_MAPPINGS["MossAutoFeatureScope"] = MossAutoFeatureScope
    NODE_CLASS_MAPPINGS["MossPoseSketch"] = MossPoseSketch
    NODE_CLASS_MAPPINGS["MossPresetManager"] = MossPresetManager
    NODE_CLASS_MAPPINGS["MossInstructionEdit"] = MossInstructionEdit
    register_preset_routes()
