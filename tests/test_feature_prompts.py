from __future__ import annotations

import json
import tempfile
import unittest
from types import SimpleNamespace

from test_features import _import

fp = _import("feature_prompts")


class FeaturePromptTests(unittest.TestCase):
    def test_normalize_cleans_and_rejects(self):
        self.assertEqual(
            fp.normalize_prompts({" 帽子 ": " blue cap ", "围巾": "   "}),
            {"帽子": "blue cap"},
        )
        for bad in (None, [], "x"):
            with self.assertRaises(ValueError):
                fp.normalize_prompts(bad)
        with self.assertRaises(ValueError):
            fp.normalize_prompts({"": "x"})
        with self.assertRaises(ValueError):
            fp.normalize_prompts({"帽子": 123})
        with self.assertRaises(ValueError):
            fp.normalize_prompts({"帽子": "x" * (fp.MAX_PROMPT_CHARS + 1)})

    def test_sidecar_roundtrip_rename_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp.save_preset_prompts(tmp, "甲.safetensors", {"帽子": "blue cap", "围巾": ""})
            self.assertEqual(fp.load_preset_prompts(tmp, "甲.safetensors"), {"帽子": "blue cap"})
            self.assertEqual(fp.load_preset_prompts(tmp, "乙.safetensors"), {})
            fp.rename_preset_prompts(tmp, "甲.safetensors", "乙.safetensors")
            self.assertEqual(fp.load_preset_prompts(tmp, "甲.safetensors"), {})
            self.assertEqual(fp.load_preset_prompts(tmp, "乙.safetensors"), {"帽子": "blue cap"})
            fp.save_preset_prompts(tmp, "乙.safetensors", {})
            self.assertEqual(fp.load_preset_prompts(tmp, "乙.safetensors"), {})
            fp.save_preset_prompts(tmp, "丙.safetensors", {"脸": "smiling"})
            fp.delete_preset_prompts(tmp, "丙.safetensors")
            self.assertEqual(fp.load_preset_prompts(tmp, "丙.safetensors"), {})
            with self.assertRaises(ValueError):
                fp.save_preset_prompts(tmp, fp.NEW_PRESET, {"帽子": "x"})

    def test_inline_overrides_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp.save_preset_prompts(tmp, "甲.safetensors", {"帽子": "server cap"})
            self.assertEqual(fp.resolve_prompts(tmp, "甲.safetensors", None), {"帽子": "server cap"})
            self.assertEqual(fp.resolve_prompts(tmp, "甲.safetensors", "{}"), {"帽子": "server cap"})
            inline = json.dumps({"甲.safetensors": {"帽子": "node cap"}}, ensure_ascii=False)
            self.assertEqual(fp.resolve_prompts(tmp, "甲.safetensors", inline), {"帽子": "node cap"})
            self.assertIsNone(fp.parse_inline_prompts("{}", "甲.safetensors"))
            with self.assertRaises(ValueError):
                fp.parse_inline_prompts("not-json", "甲.safetensors")
            with self.assertRaises(ValueError):
                fp.parse_inline_prompts(json.dumps({"甲.safetensors": []}), "甲.safetensors")

    def test_merge_positive_prompt_follows_sources_and_skips_disabled(self):
        sources = [
            SimpleNamespace(name="帽子"),
            SimpleNamespace(name="服装"),
            SimpleNamespace(name="帽子"),
            SimpleNamespace(name="脸"),
        ]
        controls = [
            SimpleNamespace(name="帽子", strength=1.2),
            SimpleNamespace(name="服装", strength=0.0),
            SimpleNamespace(name="脸", strength=1.0),
        ]
        prompts = {"帽子": "blue cap", "服装": "red coat", "脸": "smile", "其他": "ignored"}
        self.assertEqual(
            fp.merge_positive_prompt("  base prompt  ", prompts, sources, controls),
            "base prompt, blue cap, smile",
        )
        self.assertEqual(fp.merge_positive_prompt("", prompts, sources, controls), "blue cap, smile")
        self.assertEqual(fp.merge_positive_prompt("base", {}, sources, controls), "base")

    def test_pose_guidance_keeps_user_prompts_and_avoids_duplicates(self):
        positive, negative = fp.apply_pose_guidance("girl on a bridge", "bad anatomy")
        self.assertIn("girl on a bridge", positive)
        self.assertIn("Follow the pose and joint positions shown in the skeleton.", positive)
        self.assertIn("bad anatomy", negative)
        self.assertIn("extra people", negative)
        self.assertIn("extra limbs", negative)
        self.assertIn("cropped figure", negative)

        again_positive, again_negative = fp.apply_pose_guidance(positive, negative)
        self.assertEqual(again_positive, positive)
        self.assertEqual(again_negative, negative)
        self.assertEqual(fp.apply_pose_guidance("", ""), (
            "Follow the pose and joint positions shown in the skeleton.",
            "extra people, extra limbs, cropped figure",
        ))


if __name__ == "__main__":
    unittest.main()
