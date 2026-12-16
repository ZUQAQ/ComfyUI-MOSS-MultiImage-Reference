"""ComfyUI output node for the same normalized skeleton edited in feature scopes."""
from __future__ import annotations

import numpy as np
import torch
from comfy_api.latest import io

from .pose_sketch_render import draw_pose, parse_pose

MossPoseSketchType = io.Custom("MOSS_POSE_SKETCH")


class MossPoseSketch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MossPoseSketch",
            display_name="MOSS 骨架草图",
            category="MOSS Character",
            description="输出在「绘制作用域」窗口画好的彩色骨架图，供姿势构图阶段使用。",
            inputs=[
                io.Int.Input("width", default=384, min=64, max=2048, display_name="骨架宽度"),
                io.Int.Input("height", default=512, min=64, max=2048, display_name="骨架高度"),
                io.String.Input("skeleton_json", default="", advanced=True),
            ],
            outputs=[
                io.Image.Output(display_name="骨架图"),
                MossPoseSketchType.Output(display_name="骨架编辑数据"),
            ],
        )

    @classmethod
    def execute(cls, width, height, skeleton_json):
        joints = parse_pose(skeleton_json)
        pixels = np.array(draw_pose(joints, width, height), dtype=np.float32) / 255.0
        return io.NodeOutput(torch.from_numpy(pixels)[None], {"joints": joints})
