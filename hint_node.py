"""独立的提示节点：显示可选部位识别模型（SegFormer）的安装状态与下载命令。

提示原本挂在「MOSS 参考图」的卡片里，单独成节点后布局更干净，也不占用卡片面板的高度。
"""
from __future__ import annotations


class MossPartsHint:
    """纯 UI 节点，不需要任何输入，也不产出数据。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    CATEGORY = "MOSS/高级与兼容"

    def run(self):
        return {}


NODE_CLASS_MAPPINGS = {"MossPartsHint": MossPartsHint}
NODE_DISPLAY_NAME_MAPPINGS = {"MossPartsHint": "MOSS 提示"}
