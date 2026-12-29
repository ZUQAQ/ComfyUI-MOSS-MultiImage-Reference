from __future__ import annotations

import base64
import io
import json
import unittest

from PIL import Image
import torch

from test_features import _import

sl = _import("spatial_layout")
policy = _import("scope_policy")
fs = _import("feature_scope")
gc = _import("generation_control")
repaint = _import("repaint_studio")
Control = _import("feature_annotations").Control


def _png_rect(w: int, h: int, x0: int, y0: int, x1: int, y1: int) -> str:
    img = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    for y in range(y0, y1):
        for x in range(x0, x1):
            img.putpixel((x, y), (255, 255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class SpatialDepthTests(unittest.TestCase):
    def test_moss_layout_json_coordinates_depth_order_and_relations(self):
        bg = torch.ones((64, 64), dtype=torch.float32)
        char = torch.zeros((64, 64), dtype=torch.float32)
        char[16:48, 0:32] = 1.0  # left-center half

        raw = sl.build_moss_layout_prompt(
            "cherry blossom street",
            {"角色": char, "背景": bg},
            {"角色": 0.85, "背景": 0.15},
            width=64,
            height=64,
            feature_prompts={"角色": "blonde hair, purple eyes", "背景": "pink petals"},
        )
        data = json.loads(raw)
        self.assertEqual(data["bbox_coord_space"], "abs_centralized")
        self.assertEqual(data["bbox_format"], "yxyx")
        self.assertIn("角色 in front of 背景", data["summary"]["caption"])
        # Back-to-front order: 背景 first, 角色 second.
        self.assertEqual(len(data["items"]), 2)
        self.assertEqual(data["items"][0]["label"], "object")
        self.assertIn("background", data["items"][0]["caption"])
        self.assertEqual(data["items"][1]["label"], "character")
        self.assertIn("foreground", data["items"][1]["caption"])
        self.assertIn("blonde hair", data["items"][1]["caption"])
        # y0=16-32=-16, x0=0-32=-32, y1=48-32=16, x1=32-32=0
        self.assertEqual(data["items"][1]["bbox"], [-16, -32, 16, 0])

    def test_render_depth_map_respects_front_over_back(self):
        bg = torch.ones((32, 32), dtype=torch.float32)
        fg = torch.zeros((32, 32), dtype=torch.float32)
        fg[8:24, 8:24] = 1.0
        dm = sl.render_depth_map({"背景": bg, "角色": fg}, {"背景": 0.2, "角色": 0.9}, 32, 32)
        self.assertEqual(tuple(dm.shape), (1, 32, 32, 3))
        self.assertAlmostEqual(float(dm[0, 2, 2, 0]), 0.2, places=4)
        self.assertAlmostEqual(float(dm[0, 16, 16, 0]), 0.9, places=4)

    def test_depth_overrides_area_priority_in_scope_policy(self):
        # Foreground mask is LARGER than background mask, yet must still occlude background!
        fg_mask = torch.ones((4, 4), dtype=torch.float32)
        bg_mask = torch.zeros((4, 4), dtype=torch.float32)
        bg_mask[0:2, 0:2] = 1.0
        fg_ctrl, bg_ctrl = policy.select_scoped_controls(
            [Control("角色", 1.0, fg_mask), Control("背景", 1.0, bg_mask)],
            {"角色": 1.0, "背景": 1.0},
            {"角色", "背景"},
            False,
            {"角色": 1.0, "背景": 1.0},
            None,
            layer_depth={"角色": 0.9, "背景": 0.1},
        )
        torch.testing.assert_close(fg_ctrl.mask, fg_mask)
        # Background fully occluded by higher-depth foreground -> strength drops to 0.
        self.assertEqual(bg_ctrl.strength, 0.0)

    def test_inactive_higher_depth_layer_auto_protects_foreground(self):
        layers = json.dumps([
            {"name": "角色", "png": _png_rect(64, 64, 16, 16, 48, 48), "enabled": False, "strength": 1.0, "depth": 0.9},
            {"name": "背景", "png": _png_rect(64, 64, 0, 0, 64, 64), "enabled": True, "strength": 1.0, "depth": 0.15},
        ])
        draft = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        out = fs.MossFeatureScope.execute(
            feature="背景", canvas_width=64, canvas_height=64, feather=0.0, scope_png="",
            layout_file="", layout_denoise=0.75, scope_layers=layers,
            layout_mode=policy.LOCAL_MODE, unpainted_mode=policy.ONLY_DRAWN,
            pose_protection="", layout_image=draft, pose_sketch=None, subject_scope="",
        )
        scope = out.result[0]
        self.assertIsNotNone(scope.pose_protected)
        self.assertGreater(float(scope.pose_protected[32, 32]), 0.5)
        self.assertEqual(float(scope.pose_protected[2, 2]), 0.0)

    def test_semantic_repaint_auto_invokes_mentioned_preset_feature(self):
        plan = repaint.resolve_semantic_repaint_plan(
            selected_features=["角色", "服装"],
            semantic_prompt="把服装换成红色夹克，戴上帽子",
            semantic_weight_mode=repaint.SEMANTIC_REPAINT_AUTO,
            available_features=["角色", "服装", "帽子"],
        )
        self.assertEqual(plan["active_kv"], ["角色"])
        self.assertEqual(plan["suppressed"], ["服装"])
        self.assertEqual(plan["invoked_kv"], ["帽子"])
        self.assertEqual(plan["reasons"]["帽子"], "语义自动调用特征")

    def test_generation_control_outputs_depth_map_and_layer_depths(self):
        boxes = json.dumps({"角色": [0.2, 0.2, 0.8, 0.8], "背景": [0.0, 0.0, 1.0, 1.0]})
        depths = json.dumps({"角色": 0.85, "背景": 0.15})
        out = gc.MossGenerationControl.execute(
            pose_lora=gc.NO_POSE_LORA, pose_strength=1.0, boxes_json=boxes, skeleton_json="",
            feature_controls_json="{}", semantic_weight_mode="手动", preset_config=None,
            layer_depths_json=depths, spatial_layout=True,
        )
        ctrl, depth_img = out.result
        self.assertEqual(tuple(depth_img.shape), (1, 576, 384, 3))
        self.assertAlmostEqual(float(depth_img[0, 5, 5, 0]), 0.15, places=3)
        self.assertAlmostEqual(float(depth_img[0, 288, 192, 0]), 0.85, places=3)
        scope = ctrl.scope(384, 576)
        self.assertEqual(scope.layer_depth, {"角色": 0.85, "背景": 0.15})


if __name__ == "__main__":
    unittest.main()
