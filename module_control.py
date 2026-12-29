"""Store the frontend module mute settings in a ComfyUI workflow."""


class MossModuleControl:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"module_states": ("STRING", {"default": "{}"})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    CATEGORY = "MOSS/核心"
    DESCRIPTION = "在同一工作流内独立启用或静音各模块。"

    def run(self, module_states="{}"):
        return ()
