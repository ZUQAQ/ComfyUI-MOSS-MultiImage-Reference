import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_features import _import

slots = _import("reference_slots")
presets = _import("unified_presets")
pio = _import("preset_io")
prepare = _import("feature_prepare")
cards_ui = _import("reference_cards")
summary = _import("preset_summary")


class UnifiedPresetTests(unittest.TestCase):
    def setUp(self):
        self.first = torch.zeros((1, 32, 32, 3))
        self.second = torch.ones_like(self.first)
        self.identity = {"checkpoint_sha256": "test", "inference_dtype": "torch.bfloat16"}
        self.model = (None, SimpleNamespace(token="test"), self.identity)

    def _fake_bake(self, model, vae, prepared, budget, verified):
        token = 0
        sources = []
        for image in prepared:
            for name, weight, indices in image.selections:
                sources.append(pio.FeatureSource(name, indices + token, weight))
            token += image.pixels.shape[1] * image.pixels.shape[2] // 256
        self.assertLessEqual(token, budget)
        value = float(prepared[0].pixels.mean())
        kv = torch.full((1, 42, 2, token, 3072), value, dtype=torch.bfloat16)
        return pio.CharacterPreset(kv, tuple(sources), self.identity)

    def test_expands_by_numeric_slot_and_pairs_masks(self):
        image_batch = torch.cat((self.first, self.second))
        mask = torch.zeros(2, 32, 32)
        mask[0, :, :16] = 1
        mask[1, :, 16:] = 1
        result = slots.collect_slots(
            {"image_11": image_batch, "image_2": self.first}, {"mask_11": mask},
            '{"image_11":{"name":"头发"}}',
        )
        self.assertEqual([item.name for item in result], ["角色", "头发", "头发"])
        torch.testing.assert_close(result[1].mask, mask[0])
        torch.testing.assert_close(result[2].mask, mask[1])
        ctl, = slots.collect_controls('{"头发":{"strength":0.5,"mask":"target_0"}}', {"target_0": mask[0]})
        torch.testing.assert_close(ctl.mask, mask[0])

    def test_crop_retains_compact_feature_split_across_tokens(self):
        image = torch.zeros((1, 160, 160, 3))
        mask = torch.zeros(160, 160)
        mask[45:71, 100:126] = 1
        sources = slots.collect_slots({"image_0": image}, {"mask_0": mask},
                                     '{"image_0":{"name":"发夹","crop":true}}')
        result, = prepare.prepare_sources(sources)
        self.assertGreater(result.selections[0][2].numel(), 0)

    def test_card_keeps_two_separate_traits_and_masks(self):
        config = cards_ui.parse_cards(json.dumps([
            {"slot": 4, "traits": [
                {"name": "脸", "weight": 1.1, "mask_mode": "roi", "roi": [0, .25, .5, .75]},
                {"name": "发型", "weight": .7, "mask_mode": "auto", "crop": True},
            ]},
            {"slot": 5, "enabled": False, "file": "missing.png", "traits": [{"name": "服装"}]},
        ]))
        module = SimpleNamespace(LoadImage=object, LoadImageMask=object)
        hair_mask = torch.zeros((1, 32, 32))
        hair_mask[:, :12] = 1
        with patch.dict("sys.modules", {"nodes": module}):
            face, hair = cards_ui.collect_card_sources(config, {"image_4": self.first}, {"mask_4": hair_mask})
        self.assertEqual((face.name, hair.name, face.weight, hair.weight), ("脸", "发型", 1.1, .7))
        self.assertEqual(int(face.mask.sum()), 16 * 16)
        torch.testing.assert_close(hair.mask, hair_mask[0])
        self.assertTrue(hair.crop)

    def test_uploaded_paths_are_limited_to_comfy_input(self):
        with tempfile.TemporaryDirectory() as root:
            input_dir = Path(root) / "input"
            input_dir.mkdir()
            (Path(root) / "private.png").touch()
            (input_dir / "sample.png").touch()
            with patch.dict("sys.modules", {"folder_paths": SimpleNamespace(get_input_directory=lambda: input_dir)}):
                self.assertEqual(cards_ui._input_path("sample.png"), input_dir.resolve() / "sample.png")
                with self.assertRaises(ValueError):
                    cards_ui._input_path("../private.png")

    def test_preset_summary_reads_only_header(self):
        kv = torch.zeros((1, 42, 2, 3, 3072), dtype=torch.bfloat16)
        preset = pio.CharacterPreset(kv, (
            pio.FeatureSource("脸", torch.tensor([0]), 1.0),
            pio.FeatureSource("发型", torch.tensor([1]), 1.0),
            pio.FeatureSource("脸", torch.tensor([2]), 0.5),
        ), self.identity)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Mira.safetensors"
            pio.save_preset(path, preset)
            real_open = summary.safe_open

            class HeaderOnly:
                def __enter__(self):
                    self.handle = real_open(str(path), framework="pt", device="cpu")
                    opened = self.handle.__enter__()
                    return SimpleNamespace(metadata=opened.metadata, get_slice=opened.get_slice,
                                           keys=opened.keys)

                def __exit__(self, *args):
                    return self.handle.__exit__(*args)

            with patch.object(summary, "safe_open", return_value=HeaderOnly()):
                info = summary.summarize_preset(path)
            self.assertEqual(info["tokens"], 3)
            self.assertEqual(info["kv_bytes"], kv.numel() * kv.element_size())
            self.assertEqual(info["features"], [{"name": "脸", "sources": 2}, {"name": "发型", "sources": 1}])

    def test_strength_controls_are_per_preset_and_keep_the_target_mask(self):
        mask = torch.ones(1, 32, 32)
        manual = slots.collect_controls('{"脸":{"strength":1.5,"mask":"target_0"}}', {"target_0": mask})
        source = pio.FeatureSource("脸", torch.tensor([0]), 1.0)
        options = '{"甲.safetensors":{"脸":0,"已删除特征":1},"乙.safetensors":{"脸":0.8}}'
        first, = slots.apply_preset_strengths(options, "甲.safetensors", (source,), manual)
        second, = slots.apply_preset_strengths(options, "乙.safetensors", (source,), manual)
        self.assertEqual(first.strength, 0)
        self.assertEqual(second.strength, 0.8)
        self.assertIs(first.mask, manual[0].mask)
        self.assertEqual(slots.apply_preset_strengths(options, "丙.safetensors", (source,), manual), manual)

    def test_create_append_and_retry_preserve_previous_kv(self):
        existing, extra = slots.collect_slots({"image_0": self.first, "image_1": self.second}, None, "{}")
        with tempfile.TemporaryDirectory() as folder, patch.object(
            presets, "bake_prepared", side_effect=self._fake_bake
        ) as bake_call:
            path = Path(folder) / "Mira.safetensors"

            def update(create, sources):
                return presets.update_preset(path, create, None, None, self.model, sources, 100)[0]

            original = update(True, (existing,))
            self.assertEqual(original.kv.shape[3], 4)
            self.assertIsNotNone(original.sources[0].source_id)
            update(True, (existing,))
            self.assertEqual(bake_call.call_count, 1)
            with self.assertRaises(FileExistsError):
                update(True, (extra,))

            merged = update(False, (existing, extra))
            self.assertEqual(bake_call.call_count, 2)
            self.assertEqual(len(merged.sources), 2)
            self.assertEqual(merged.sources[1].indices.tolist(), [4, 5, 6, 7])
            torch.testing.assert_close(merged.kv[..., :4, :], original.kv)
            torch.testing.assert_close(merged.kv[..., 4:, :], torch.ones_like(original.kv))
            update(False, (existing, extra))
            update(False, ())
            self.assertEqual(bake_call.call_count, 2)

            changed_weight, = slots.collect_slots(
                {"image_0": self.first}, None, '{"image_0":{"weight":0.25}}'
            )
            edited = update(False, (changed_weight,))
            self.assertEqual(edited.sources[0].weight, 0.25)
            self.assertEqual(bake_call.call_count, 2)

    def test_temporary_and_rename(self):
        first, second = slots.collect_slots({"image_0": self.first, "image_1": self.second}, None, "{}")
        with tempfile.TemporaryDirectory() as folder, patch.object(
            presets, "bake_prepared", side_effect=self._fake_bake
        ):
            path = Path(folder) / "Mira.safetensors"
            presets.update_preset(path, True, None, None, self.model, (first,), 100)
            before = path.read_bytes()
            mixed, _ = presets.update_preset(path, False, None, None, self.model, (second,), 100, persist=False)
            self.assertEqual(len(mixed.sources), 2)
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(ValueError):
                presets.rename_preset(path.parent, path.name, "../escape")
            other = path.with_name("other.safetensors")
            other.touch()
            with self.assertRaises(FileExistsError):
                presets.rename_preset(path.parent, path.name, "other")
            name = presets.rename_preset(path.parent, path.name, "小雨")
            self.assertFalse(path.exists())
            self.assertEqual(path.with_name(name).read_bytes(), before)

    def test_identity_mismatch_hints_and_metadata_ignored_on_match(self):
        bridge = _import("model_bridge")
        kv = torch.zeros((1, 42, 2, 1, 3072), dtype=torch.bfloat16)
        src = (pio.FeatureSource("角色", torch.tensor([0]), 1.0),)

        # Old preset without checkpoint_name still passes when hash matches
        old_preset = pio.CharacterPreset(kv, src, {
            "checkpoint_sha256": "aaa",
            "adapter_sha256": "bbb",
            "inference_dtype": "torch.bfloat16",
        })
        bridge.check_identity(old_preset, {
            "checkpoint_sha256": "aaa",
            "adapter_sha256": "bbb",
            "inference_dtype": "torch.bfloat16",
            "checkpoint_name": "new_model.safetensors",
            "adapter_name": "snapref.safetensors",
        })

        # Old preset with mismatched checkpoint mentions current model & missing original name
        with self.assertRaises(ValueError) as ctx:
            bridge.check_identity(old_preset, {
                "checkpoint_sha256": "zzz",
                "adapter_sha256": "bbb",
                "inference_dtype": "torch.bfloat16",
                "checkpoint_name": "MiaoMiao.safetensors",
            })
        self.assertIn("当前底模与角色预设不匹配", str(ctx.exception))
        self.assertIn("MiaoMiao.safetensors", str(ctx.exception))
        self.assertIn("创建角色", str(ctx.exception))

        # New preset with checkpoint_name shows both old and current model names
        new_preset = pio.CharacterPreset(kv, src, {
            "checkpoint_sha256": "aaa",
            "adapter_sha256": "bbb",
            "inference_dtype": "torch.bfloat16",
            "checkpoint_name": "MOSS_base.safetensors",
            "adapter_name": "snapref.safetensors",
        })
        with self.assertRaises(ValueError) as ctx2:
            bridge.check_identity(new_preset, {
                "checkpoint_sha256": "zzz",
                "adapter_sha256": "bbb",
                "inference_dtype": "torch.bfloat16",
                "checkpoint_name": "MiaoMiao.safetensors",
                "adapter_name": "snapref.safetensors",
            })
        self.assertIn("MOSS_base.safetensors", str(ctx2.exception))
        self.assertIn("MiaoMiao.safetensors", str(ctx2.exception))

        # summarize_preset exposes checkpoint_name / adapter_name
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "NewRole.safetensors"
            pio.save_preset(path, new_preset)
            info = summary.summarize_preset(path)
            self.assertEqual(info["checkpoint_name"], "MOSS_base.safetensors")
            self.assertEqual(info["adapter_name"], "snapref.safetensors")
