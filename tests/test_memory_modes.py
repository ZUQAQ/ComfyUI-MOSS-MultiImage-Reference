import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from test_features import _import

pio = _import("preset_io")
presets = _import("unified_presets")
slots = _import("reference_slots")


class LazyPresetTests(unittest.TestCase):
    def setUp(self):
        self.kv = torch.randn((1, 42, 2, 3, 3072), dtype=torch.bfloat16)
        self.identity = {
            "checkpoint_sha256": "0" * 64,
            "adapter_sha256": "1" * 64,
            "inference_dtype": "torch.bfloat16",
        }
        self.preset = pio.CharacterPreset(
            self.kv,
            (pio.FeatureSource("脸", torch.tensor([0, 2]), 1.0),),
            self.identity,
        )

    def test_lazy_load_matches_tensor_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lazy.safetensors"
            pio.save_preset(path, self.preset)
            loaded = pio.load_preset(path, lazy=True)
            self.assertIsInstance(loaded.kv, pio.DiskKV)
            self.assertEqual(loaded.kv.shape, tuple(self.kv.shape))
            self.assertEqual(loaded.kv.dtype, torch.bfloat16)
            self.assertEqual(loaded.kv.element_size(), 2)
            for layer in (0, 17, -1):
                torch.testing.assert_close(loaded.kv[:, layer], self.kv[:, layer], rtol=0, atol=0)
            self.assertEqual(tuple(loaded.kv.index_select(3, torch.tensor([0, 2])).shape), (1, 42, 2, 2, 3072))
            full = loaded.kv.to(device="cpu", dtype=self.kv.dtype, copy=True)
            torch.testing.assert_close(full, self.kv, rtol=0, atol=0)

    def test_normal_generation_can_keep_preset_disk_backed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lazy.safetensors"
            pio.save_preset(path, self.preset)
            stored, _ = presets.update_preset(
                path, False, None, None,
                (None, SimpleNamespace(token="test"), self.identity), (), lazy_kv=True,
            )
            self.assertIsInstance(stored.kv, pio.DiskKV)
            self.assertEqual([source.name for source in stored.sources], ["脸"])

    def test_append_materializes_disk_backed_previous_kv_before_saving(self):
        first = torch.zeros((1, 32, 32, 3))
        source, = slots.collect_slots({"image_0": first}, None, "{}")
        new_preset = pio.CharacterPreset(
            torch.ones((1, 42, 2, 1, 3072), dtype=torch.bfloat16),
            (pio.FeatureSource("服装", torch.tensor([0]), 1.0),),
            self.identity,
        )
        model = (None, SimpleNamespace(token="test"), self.identity)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            presets, "bake_prepared", return_value=new_preset
        ):
            path = Path(tmp) / "lazy.safetensors"
            pio.save_preset(path, self.preset)
            updated, _ = presets.update_preset(
                path, False, None, None, model, (source,), 100, persist=True, lazy_kv=True,
            )
            self.assertIsInstance(updated.kv, torch.Tensor)
            self.assertEqual(updated.kv.shape[3], 4)
            reloaded = pio.load_preset(path)
            self.assertEqual(reloaded.kv.shape[3], 4)
            torch.testing.assert_close(reloaded.kv[..., :3, :], self.kv, rtol=0, atol=0)
            torch.testing.assert_close(reloaded.kv[..., 3:, :], torch.ones_like(self.kv[..., :1, :]), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
