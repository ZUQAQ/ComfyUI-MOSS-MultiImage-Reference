from __future__ import annotations

import json
from pathlib import Path
import unittest

from test_features import _import

gc_mod = _import("generation_control")
repaint = _import("repaint_studio")
pm = _import("preset_manager")


class GenerationControlWeightsTests(unittest.TestCase):
    def test_unified_feature_controls_parse_and_resolve(self):
        raw = json.dumps({
            "角色": {"enabled": True, "strength": 1.25},
            "帽子": {"enabled": False, "strength": 1.0},
            "服装": 0.75,
        })
        parsed = gc_mod.parse_feature_controls(raw)
        self.assertEqual(parsed["角色"], {"enabled": True, "strength": 1.25})
        self.assertEqual(parsed["帽子"], {"enabled": False, "strength": 1.0})
        self.assertEqual(parsed["服装"], {"enabled": True, "strength": 0.75})

        ctrl = gc_mod.GenerationControl(
            boxes={"角色": [0.1, 0.1, 0.9, 0.9], "帽子": [0.2, 0.0, 0.8, 0.3]},
            joints=None,
            pose_lora=gc_mod.NO_POSE_LORA,
            pose_strength=1.0,
            feature_controls=parsed,
            semantic_weight_mode="手动",
        )
        strengths = ctrl.resolved_strengths(("角色", "帽子", "服装", "头发"))
        self.assertEqual(strengths, {"角色": 1.25, "帽子": 0.0, "服装": 0.75, "头发": 1.0})

        # Disabled feature ("帽子") must be omitted from active scope masks.
        scope = ctrl.scope(384, 576)
        self.assertIn("角色", scope)
        self.assertNotIn("帽子", scope)

    def test_preset_config_fills_default_feature_controls(self):
        bundle = pm.PresetBundle(
            name="测试配置",
            preset_dir=Path("."),
            characters=("诺姆",),
            items=(
                {"character": "诺姆", "feature": "角色", "alias": "角色", "enabled": True, "weight": 1.1},
                {"character": "诺姆", "feature": "帽子", "alias": "帽子", "enabled": False, "weight": 1.0},
            ),
            revisions=(),
        )
        out = gc_mod.MossGenerationControl.execute(
            pose_lora=gc_mod.NO_POSE_LORA,
            pose_strength=1.0,
            boxes_json="{}",
            skeleton_json="",
            feature_controls_json=json.dumps({"角色": {"enabled": True, "strength": 1.4}}),
            semantic_weight_mode="手动",
            preset_config=bundle,
        )
        ctrl = out.result[0]
        self.assertEqual(ctrl.resolved_strengths(("角色", "帽子")), {"角色": 1.4, "帽子": 0.0})


class SemanticRepaintPlanTests(unittest.TestCase):
    def test_empty_prompt_keeps_all_features_active(self):
        plan = repaint.resolve_semantic_repaint_plan(["角色", "服装"], "", repaint.SEMANTIC_REPAINT_AUTO)
        self.assertEqual(plan["active_kv"], ["角色", "服装"])
        self.assertEqual(plan["suppressed"], [])

    def test_replace_outfit_suppresses_old_outfit_keeps_character(self):
        plan = repaint.resolve_semantic_repaint_plan(
            ["角色", "服装"],
            "把服装换成红色夹克，保持微笑",
            repaint.SEMANTIC_REPAINT_AUTO,
        )
        self.assertEqual(plan["active_kv"], ["角色"])
        self.assertEqual(plan["suppressed"], ["服装"])
        self.assertEqual(plan["reasons"]["服装"], "语义替换")

    def test_remove_hat_works_with_aliased_character_feature_names(self):
        plan = repaint.resolve_semantic_repaint_plan(
            ["诺姆·角色", "诺姆·帽子"],
            "去掉帽子，微风吹动头发",
            repaint.SEMANTIC_REPAINT_AUTO,
        )
        self.assertEqual(plan["active_kv"], ["诺姆·角色"])
        self.assertEqual(plan["suppressed"], ["诺姆·帽子"])
        self.assertEqual(plan["reasons"]["诺姆·帽子"], "语义排除")

        en_plan = repaint.resolve_semantic_repaint_plan(
            ["角色", "服装"],
            "replace the outfit with a red jacket",
            repaint.SEMANTIC_REPAINT_AUTO,
        )
        self.assertEqual(en_plan["active_kv"], ["角色"])
        self.assertEqual(en_plan["suppressed"], ["服装"])

    def test_manual_mode_never_suppresses_painted_features(self):
        plan = repaint.resolve_semantic_repaint_plan(
            ["角色", "服装"],
            "把服装换成红色夹克",
            repaint.SEMANTIC_REPAINT_MANUAL,
        )
        self.assertEqual(plan["active_kv"], ["角色", "服装"])
        self.assertEqual(plan["suppressed"], [])

    def test_direct_maskless_semantic_repaint_parses_parenthesized_features(self):
        clean, matched = repaint.parse_bracketed_features(
            "让(可莉)穿上（服装）站在海边（微笑）",
            ["可莉", "千夏", "服装", "场景"],
        )
        self.assertEqual(matched, ["可莉", "服装"])
        # Matched feature names lose parens; normal prose parens like （微笑） remain intact.
        self.assertEqual(clean, "让可莉穿上服装站在海边（微笑）")

        plan = repaint.resolve_semantic_repaint_plan(
            [],  # No painted selection mask!
            "让(可莉)穿上（服装）站在海边",
            repaint.SEMANTIC_REPAINT_AUTO,
            available_features=["可莉", "千夏", "服装", "场景"],
        )
        self.assertEqual(plan["active_kv"], [])
        self.assertEqual(plan["bracketed_features"], ["可莉", "服装"])
        self.assertEqual(plan["invoked_kv"], ["可莉", "服装"])
        self.assertEqual(plan["reasons"]["可莉"], "括号指定特征")
        self.assertEqual(plan["reasons"]["服装"], "括号指定特征")
        self.assertEqual(plan["clean_prompt"], "让可莉穿上服装站在海边")


if __name__ == "__main__":
    unittest.main()
