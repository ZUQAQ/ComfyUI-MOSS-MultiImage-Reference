from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_features import _import

pio = _import("preset_io")
store = _import("character_store")
fp = _import("feature_prompts")
distill = _import("kv_distill")
pm = _import("preset_manager")


def _compat(ckpt: str = "a", name: str = "moss_sft_int8.safetensors") -> dict[str, str]:
    return {
        "checkpoint_sha256": ckpt * 64,
        "adapter_sha256": "b" * 64,
        "inference_dtype": "torch.bfloat16",
        "checkpoint_name": name,
        "adapter_name": "snapref_moss_v1_pre1.safetensors",
    }


def _feature_preset(name: str, tokens: int, ckpt: str = "a", ckpt_name: str = "moss_sft_int8.safetensors"):
    kv = torch.randn((1, 42, 2, tokens, 3072), dtype=torch.bfloat16)
    src = pio.FeatureSource(name, torch.arange(tokens, dtype=torch.int64), 1.0)
    return pio.CharacterPreset(kv, (src,), _compat(ckpt, ckpt_name))


class CharacterStoreTests(unittest.TestCase):
    def test_validate_name_rejects_traversal_and_reserved(self):
        for bad in ("", "   ", "..", "a/b", "a\\b", "CON", "aux.txt", "bad:name", "trail."):
            with self.assertRaises(ValueError):
                store.validate_name(bad)
        self.assertEqual(store.validate_name(" 诺姆-1 "), "诺姆-1")

    def test_split_legacy_preset_and_assemble_composite_disk_kv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kv = torch.randn((1, 42, 2, 7, 3072), dtype=torch.bfloat16)
            legacy = pio.CharacterPreset(
                kv,
                (
                    pio.FeatureSource("角色", torch.tensor([0, 1, 2, 3]), 1.0),
                    pio.FeatureSource("帽子", torch.tensor([4, 5, 6]), 1.2),
                ),
                _compat(),
            )
            legacy_path = root / "诺姆.safetensors"
            pio.save_preset(legacy_path, legacy)
            fp.save_preset_prompts(root, "诺姆.safetensors", {"角色": "blonde hair, purple eyes", "帽子": "white beret"})

            res = store.split_legacy_preset(root, "诺姆.safetensors")
            self.assertEqual(res["character"], "诺姆")
            self.assertEqual(len(res["features"]), 2)
            # Legacy file remains untouched on disk.
            self.assertTrue(legacy_path.is_file())
            self.assertTrue(store.feature_file_path(root, "诺姆", "角色").is_file())
            self.assertTrue(store.feature_file_path(root, "诺姆", "帽子").is_file())
            self.assertTrue(store.preset_config_path(root, "诺姆").is_file())

            # Re-assemble via CompositeDiskKV and verify bit-exact match per layer.
            assembled, _rev, prompts, defaults = store.assemble_preset_config(root, "诺姆", lazy=True)
            self.assertIsInstance(assembled.kv, pio.CompositeDiskKV)
            self.assertEqual(assembled.kv.shape, (1, 42, 2, 7, 3072))
            self.assertEqual(prompts["角色"], "blonde hair, purple eyes")
            self.assertEqual(prompts["帽子"], "white beret")
            self.assertEqual(defaults, {"角色": 1.0, "帽子": 1.0})
            with assembled.kv.open_session():
                for layer in (0, 21, 41):
                    torch.testing.assert_close(assembled.kv[:, layer], kv[:, layer], rtol=0, atol=0)

    def test_split_legacy_preset_checks_all_targets_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = pio.CharacterPreset(
                torch.randn((1, 42, 2, 7, 3072), dtype=torch.bfloat16),
                (
                    pio.FeatureSource("角色", torch.tensor([0, 1, 2, 3]), 1.0),
                    pio.FeatureSource("帽子", torch.tensor([4, 5, 6]), 1.0),
                ),
                _compat(),
            )
            pio.save_preset(root / "诺姆.safetensors", legacy)
            store.save_feature_preset(root, "目标", "帽子", _feature_preset("帽子", 3))

            with self.assertRaises(FileExistsError):
                store.split_legacy_preset(root, "诺姆.safetensors", character_name="目标")
            self.assertFalse(store.feature_file_path(root, "目标", "角色").exists())
            self.assertFalse(store.preset_config_path(root, "诺姆").exists())

    def test_cross_character_composition_and_distill_mixed_precision_assembly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_face = _feature_preset("脸", 4)
            p_outfit = _feature_preset("服装", 5)
            store.save_feature_preset(root, "诺姆", "脸", p_face, prompt="purple eyes")
            store.save_feature_preset(root, "小樱", "服装", p_outfit, prompt="sailor uniform")
            # Distill ONLY one of the two features; config should seamlessly mix compressed + uncompressed.
            store.distill_stored_feature(root, "小樱", "服装", "distill", mode=distill.DISTILL_FP8, keep_backup=True)

            cfg = store.save_preset_config(
                root,
                "跨角色混搭",
                {
                    "items": [
                        {"character": "诺姆", "feature": "脸", "alias": "脸"},
                        {"character": "小樱", "feature": "服装", "alias": "小樱·服装"},
                    ]
                },
            )
            self.assertEqual(cfg["characters"], ["诺姆", "小樱"])

            assembled, _rev, prompts, _defaults = store.assemble_preset_config(root, "跨角色混搭", lazy=True)
            self.assertEqual(assembled.kv.shape, (1, 42, 2, 9, 3072))
            self.assertEqual({s.name for s in assembled.sources}, {"脸", "小樱·服装"})
            self.assertEqual(prompts["小樱·服装"], "sailor uniform")
            with assembled.kv.open_session():
                layer0 = assembled.kv[:, 0]
                self.assertEqual(tuple(layer0.shape), (1, 2, 9, 3072))
                torch.testing.assert_close(layer0[:, :, :4, :], p_face.kv[:, 0], rtol=0, atol=0)

    def test_incompatible_checkpoints_are_flagged_and_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store.save_feature_preset(root, "角色A", "角色", _feature_preset("角色", 3, ckpt="a", ckpt_name="moss_A.safetensors"))
            store.save_feature_preset(root, "角色B", "帽子", _feature_preset("帽子", 2, ckpt="c", ckpt_name="moss_C.safetensors"))
            cfg = store.save_preset_config(
                root,
                "错误混搭",
                {
                    "items": [
                        {"character": "角色A", "feature": "角色", "alias": "角色"},
                        {"character": "角色B", "feature": "帽子", "alias": "帽子"},
                    ]
                },
            )
            summary = store.evaluate_config_summary(root, cfg)
            self.assertFalse(summary["compatibility_ok"])
            self.assertTrue(summary["compatibility_issues"])
            with self.assertRaises(ValueError):
                store.assemble_preset_config(root, "错误混搭", lazy=True)

    def test_character_rename_updates_preset_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store.save_feature_preset(root, "旧名", "角色", _feature_preset("角色", 3))
            store.save_preset_config(root, "日常", {"items": [{"character": "旧名", "feature": "角色", "alias": "角色"}]})

            store.rename_character(root, "旧名", "新名")
            cfg = store.load_preset_config(root, "日常")
            self.assertEqual(cfg["characters"], ["新名"])
            self.assertEqual(cfg["items"][0]["character"], "新名")

    def test_preset_manager_node_and_fingerprint_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store.save_feature_preset(root, "诺姆", "角色", _feature_preset("角色", 6))
            store.save_preset_config(root, "默认配置", {"items": [{"character": "诺姆", "feature": "角色", "alias": "角色"}]})

            with patch.object(pm, "_directories", return_value=(root, root)):
                fp1 = pm.MossPresetManager.fingerprint_inputs(preset_config="默认配置")
                out = pm.MossPresetManager.execute(preset_config="默认配置")
                bundle = out.result[0]
                self.assertIsInstance(bundle, pm.PresetBundle)
                self.assertEqual(bundle.feature_names(), ("角色",))

                # Distilling the single feature file must change the fingerprint!
                store.distill_stored_feature(root, "诺姆", "角色", "distill", mode=distill.DISTILL_FP8, keep_backup=False)
                fp2 = pm.MossPresetManager.fingerprint_inputs(preset_config="默认配置")
                self.assertNotEqual(fp1, fp2)

                # Editing the feature description (prompt) must also invalidate the fingerprint!
                store.set_feature_prompt(root, "诺姆", "角色", "silver hair girl")
                fp3 = pm.MossPresetManager.fingerprint_inputs(preset_config="默认配置")
                self.assertNotEqual(fp2, fp3)

                # Unsaved config_json draft adding a second feature must be executed directly!
                store.save_feature_preset(root, "诺姆", "高精度", _feature_preset("高精度", 5))
                import json as _json
                draft = _json.dumps({
                    "name": "默认配置",
                    "characters": ["诺姆"],
                    "items": [
                        {"character": "诺姆", "feature": "角色", "alias": "角色", "enabled": True, "weight": 1.0},
                        {"character": "诺姆", "feature": "高精度", "alias": "高精度", "enabled": True, "weight": 1.0},
                    ],
                })
                out_draft = pm.MossPresetManager.execute(preset_config="默认配置", config_json=draft)
                bundle_draft = out_draft.result[0]
                self.assertEqual(bundle_draft.feature_names(), ("角色", "高精度"))
                assembled, _, _, _ = bundle_draft.assemble(lazy=True)
                self.assertEqual(assembled.kv.shape[3], 11)

    def test_rename_feature_file_updates_backup_prompts_and_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store.save_feature_preset(root, "txt", "ly", _feature_preset("ly", 4), prompt="blue coat")
            store.distill_stored_feature(root, "txt", "ly", "distill", mode=distill.DISTILL_FP8, keep_backup=True)
            store.save_preset_config(root, "主配置", {"items": [{"character": "txt", "feature": "ly", "alias": "ly"}]})

            res = store.rename_feature_file(root, "txt", "ly", "流萤")
            self.assertEqual(res["feature"], "流萤")
            self.assertFalse(store.feature_file_path(root, "txt", "ly").exists())
            self.assertTrue(store.feature_file_path(root, "txt", "流萤").is_file())
            self.assertTrue(distill.backup_path(store.feature_file_path(root, "txt", "流萤")).is_file())
            cfg = store.load_preset_config(root, "主配置")
            self.assertEqual(cfg["items"][0]["feature"], "流萤")
            self.assertEqual(cfg["items"][0]["alias"], "流萤")

    def test_feature_groups_inherit_reference_card_group_and_switch_previews(self):
        rc = _import("reference_cards")
        cards = {
            0: {
                "slot": 0, "file": "sakura_1.png", "enabled": True, "group": "日常装",
                "features": [{"name": "头发", "weight": 1.0, "color": "", "mode": "paint", "category": ""}],
            },
            1: {
                "slot": 1, "file": "sakura_2.png", "enabled": True, "group": "日常装",
                "features": [{"name": "头发", "weight": 1.0, "color": "", "mode": "paint", "category": ""},
                             {"name": "服装", "weight": 1.0, "color": "", "mode": "paint", "category": ""}],
            },
        }
        inherited_groups = rc.feature_groups(cards)
        inherited_previews = rc.feature_previews(cards)
        self.assertEqual(inherited_groups, {"头发": "日常装", "服装": "日常装"})
        self.assertEqual(inherited_previews["头发"], ["input:sakura_1.png", "input:sakura_2.png"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store.save_feature_preset(
                root, "小樱", "头发", _feature_preset("头发", 4),
                group=inherited_groups["头发"], previews=inherited_previews["头发"],
            )
            store.save_feature_preset(
                root, "小樱", "服装", _feature_preset("服装", 4),
                group=inherited_groups["服装"], previews=inherited_previews["服装"],
            )
            store.create_feature_group(root, "战斗服")

            lib = store.list_library(root)
            fg_by_name = {g["name"]: g for g in lib["feature_groups"]}
            self.assertIn("日常装", fg_by_name)
            self.assertIn("战斗服", fg_by_name)
            self.assertEqual(fg_by_name["日常装"]["previews"], ["input:sakura_1.png", "input:sakura_2.png"])
            self.assertEqual(fg_by_name["日常装"]["active_preview"], 0)

            # Cycle preview forward and backward
            g1 = store.update_group_preview(root, "日常装", action="cycle", delta=1)
            self.assertEqual(g1["active_preview"], 1)
            g2 = store.update_group_preview(root, "日常装", action="cycle", delta=1)
            self.assertEqual(g2["active_preview"], 0)

            # Reuse the same feature across multiple groups and remove from one group without deleting file
            store.add_features_to_group(root, "战斗服", ["小樱/头发"])
            lib_reuse = store.list_library(root)
            feats_reuse = {f["feature"]: f for f in lib_reuse["characters"][0]["features"]}
            self.assertEqual(feats_reuse["头发"]["groups"], ["日常装", "战斗服"])

            rm_res = store.remove_feature_from_group(root, "战斗服", "小樱", "头发")
            self.assertTrue(rm_res["removed"])
            lib_after_rm = store.list_library(root)
            feats_after_rm = {f["feature"]: f for f in lib_after_rm["characters"][0]["features"]}
            self.assertEqual(feats_after_rm["头发"]["groups"], ["日常装"])

            # Rename feature migrates group membership; rename group updates group name
            store.rename_feature_file(root, "小樱", "头发", "金发")
            store.rename_feature_group(root, "日常装", "校园日常")
            lib2 = store.list_library(root)
            feats = {f["feature"]: f for f in lib2["characters"][0]["features"]}
            self.assertEqual(feats["金发"]["group"], "校园日常")
            self.assertEqual(feats["服装"]["group"], "校园日常")

            # Deleting group unassigns features without deleting .safetensors files
            res = store.delete_feature_group(root, "校园日常")
            self.assertEqual(res["unassigned_features"], 2)
            self.assertTrue(store.feature_file_path(root, "小樱", "金发").is_file())

    def test_update_group_preview_removes_requested_ref_and_keeps_active_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store.create_feature_group(
                root, "多角度", previews=["input:a.png", "input:b.png", "input:c.png"]
            )
            res = store.update_group_preview(
                root, "多角度", action="remove", preview_ref="input:b.png"
            )
            self.assertEqual(res["previews"], ["input:a.png", "input:c.png"])
            self.assertEqual(res["active_preview"], 0)

            res = store.update_group_preview(
                root, "多角度", action="remove", preview_ref="input:a.png"
            )
            self.assertEqual(res["previews"], ["input:c.png"])
            self.assertEqual(res["active_preview"], 0)
            with self.assertRaises(ValueError):
                store.update_group_preview(
                    root, "多角度", action="remove", preview_ref="input:missing.png"
                )

    def test_set_feature_prompt_and_reference_card_descriptions(self):
        import json

        RC = _import("reference_cards")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = _feature_preset("发饰", tokens=4)
            store.save_feature_preset(root, "小樱", "发饰", p, prompt="initial")

            updated = store.set_feature_prompt(root, "小樱", "发饰", "red twin ribbons")
            self.assertEqual(updated["prompt"], "red twin ribbons")
            lib = store.list_library(root)
            char_entry = next(c for c in lib["characters"] if c["name"] == "小樱")
            feat_entry = next(f for f in char_entry["features"] if f["feature"] == "发饰")
            self.assertEqual(feat_entry["prompt"], "red twin ribbons")

            # Empty prompt clears stored prompt
            cleared = store.set_feature_prompt(root, "小樱", "发饰", "   ")
            self.assertEqual(cleared["prompt"], "")

            # Over-length prompt rejected
            with self.assertRaises(ValueError):
                store.set_feature_prompt(root, "小樱", "发饰", "a" * 1001)

            # Missing feature raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                store.set_feature_prompt(root, "小樱", "不存在", "desc")

        # Reference cards parse & collect per-feature descriptions
        raw_cards = json.dumps([
            {
                "slot": 0,
                "file": "a.png",
                "enabled": True,
                "features": [
                    {"name": "发饰", "weight": 1.0, "mode": "paint", "description": "  red star hairpin  "},
                    {"name": "脸", "weight": 1.0, "mode": "paint"},
                ],
            }
        ])
        cards = RC.parse_cards(raw_cards)
        self.assertEqual(cards[0]["features"][0]["description"], "red star hairpin")
        self.assertEqual(RC.feature_descriptions(cards), {"发饰": "red star hairpin"})

    def test_auto_allocate_token_budget_proportionally_caps_views(self):
        FPREP = _import("feature_prepare")
        dummy = torch.zeros((1, 16, 16, 3), dtype=torch.float32)
        p1 = FPREP.PreparedImage(dummy, (("服装", 1.0, torch.arange(0, 6000, dtype=torch.long)),))
        p2 = FPREP.PreparedImage(dummy, (("服装", 1.0, torch.arange(0, 3787, dtype=torch.long)),))
        allocated = FPREP.auto_allocate_token_budget((p1, p2), 4096)
        total = sum(int(p.selections[0][2].numel()) for p in allocated)
        self.assertLessEqual(total, 4096)
        self.assertGreater(total, 4000)
        # Larger view keeps proportionally more tokens than smaller view
        self.assertGreater(int(allocated[0].selections[0][2].numel()), int(allocated[1].selections[0][2].numel()))


if __name__ == "__main__":
    unittest.main()
