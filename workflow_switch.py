"""工作流大区开关：在「生图」与「重绘」之间切换。

纯 UI 控制节点，参与工作流保存/加载，不产出图像数据。实际显示、
静音非活动节点与隐藏连线由 web/workflow_switch.js 完成。
"""
from __future__ import annotations


class MossWorkflowSwitch:
    """工作区切换：生图（训练/生成）或重绘（底图+手绘作用域）。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "region": (["生图", "重绘"], {"default": "生图"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "run"
    CATEGORY = "MOSS/高级与兼容"

    def run(self, region="生图"):
        return {}


NODE_CLASS_MAPPINGS = {"MossWorkflowSwitch": MossWorkflowSwitch}
NODE_DISPLAY_NAME_MAPPINGS = {"MossWorkflowSwitch": "MOSS 工作区开关（生图 / 重绘）"}
