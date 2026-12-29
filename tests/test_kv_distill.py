from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from test_features import _import

pio = _import("preset_io")
distill = _import("kv_distill")
bridge = _import("model_bridge")
summary = _import("preset_summary")


def _make_preset(tokens: int = 8, *, duplicate_tail: bool = False, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    kv = torch.randn((1, 42, 2, tokens, 3072), dtype=torch.bfloat16, generator=gen)
    if duplicate_tail and tokens >= 4:
        # Make second half near-identical copies of first half to exercise conservative merge.
        half = tokens // 2
        kv[:, :, :, half:, :] = kv[:, :, :, :half, :] + 1e-4 * torch.randn(
            (1, 42, 2, tokens - half, 3072), dtype=torch.bfloat16, generator=gen
        )
    compat = {
        "checkpoint_sha256": "a" * 64,
        "adapter_sha256": "b" * 64,
        "inference_dtype": "torch.bfloat16",
        "checkpoint_name": "moss_image_sft_int8.safetensors",
        "adapter_name": "snapref_moss_v1_pre1.safetensors",
    }
    src = pio.FeatureSource("角色", torch.arange(tokens, dtype=torch.int64), 1.0)
    return pio.CharacterPreset(kv, (src,), compat)


class KVDistillTests(unittest.TestCase):
    def test_hadamard_is_orthogonal_self_inverse(self):
        h = distill.hadamard_matrix(128)
        eye = torch.eye(128, dtype=torch.float32)
        torch.testing.assert_close(h @ h.T, eye, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(h, h.T, rtol=0, atol=0)

    def test_fp8_distill_roundtrip_lazy_and_eager_near_lossless(self):
        preset = _make_preset(tokens=16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "char.safetensors"
            pio.save_preset(path, preset)
            orig_size = path.stat().st_size

            report = distill.distill_feature_file(path, distill.DISTILL_FP8, keep_backup=True)
            self.assertEqual(report["mode"], distill.DISTILL_FP8)
            self.assertTrue(report["has_backup"])
            self.assertLess(report["storage_bytes"], orig_size * 0.6)

            info = summary.summarize_preset(path)
            self.assertEqual(info["compression"], distill.DISTILL_FP8)
            self.assertEqual(info["tokens"], 16)
            self.assertEqual(info["checkpoint_name"], "moss_image_sft_int8.safetensors")

            eager = pio.load_preset(path, lazy=False)
            lazy = pio.load_preset(path, lazy=True)
            self.assertIsInstance(lazy.kv, pio.CompressedDiskKV)
            with lazy.kv.open_session():
                for layer in (0, 10, 41):
                    torch.testing.assert_close(lazy.kv[:, layer], eager.kv[:, layer], rtol=0, atol=0)

            cos = F.cosine_similarity(
                preset.kv.float().flatten(), eager.kv.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.998)

    def test_hadamard_int4_distill_roundtrip_high_compression_and_fidelity(self):
        preset = _make_preset(tokens=16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hair.safetensors"
            pio.save_preset(path, preset)
            orig_size = path.stat().st_size

            report = distill.distill_feature_file(path, distill.DISTILL_HADAMARD_INT4, keep_backup=False)
            self.assertFalse(report["has_backup"])
            self.assertLess(report["storage_bytes"], orig_size * 0.36)

            eager = pio.load_preset(path, lazy=False)
            lazy = pio.load_preset(path, lazy=True)
            with lazy.kv.open_session():
                for layer in (0, 1, 2, 20, 39, 40, 41):
                    torch.testing.assert_close(lazy.kv[:, layer], eager.kv[:, layer], rtol=0, atol=0)

            cos = F.cosine_similarity(
                preset.kv.float().flatten(), eager.kv.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.99)

    def test_prune_int4_merges_duplicates_and_preserves_attention_mass(self):
        preset = _make_preset(tokens=40, duplicate_tail=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outfit.safetensors"
            pio.save_preset(path, preset)

            report = distill.distill_feature_file(path, distill.DISTILL_PRUNE_INT4, keep_backup=False)
            self.assertEqual(report["original_tokens"], 40)
            self.assertLessEqual(report["tokens"], 22)

            loaded = pio.load_preset(path, lazy=False)
            self.assertIsNotNone(loaded.token_counts)
            self.assertAlmostEqual(float(loaded.token_counts.sum().item()), 40.0, places=3)

            # Verify compile_groups reflects uneven token_counts via log-mass bias.
            loaded_uneven = pio.CharacterPreset(
                loaded.kv,
                loaded.sources,
                loaded.compatibility,
                token_counts=torch.cat([
                    torch.tensor([4.0], dtype=torch.float32),
                    torch.ones(loaded.kv.shape[3] - 1, dtype=torch.float32),
                ]),
            )
            groups = bridge.compile_groups(loaded_uneven, (), "grouped")
            indices, bias, _strength, _mask = groups[0]
            self.assertEqual(indices.numel(), loaded.kv.shape[3])
            self.assertIsNotNone(bias)
            self.assertAlmostEqual(float(bias[0].item()), 0.0, places=5)
            self.assertAlmostEqual(float(bias[1].item()), math.log(1.0 / 4.0), places=4)

    def test_backup_restore_and_cleanup_reversibility(self):
        preset = _make_preset(tokens=6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hat.safetensors"
            pio.save_preset(path, preset)
            original_bytes = path.read_bytes()

            distill.distill_feature_file(path, distill.DISTILL_FP8, keep_backup=True)
            self.assertTrue(distill.has_backup(path))
            # Switching compression mode re-distills from the pristine .orig backup cleanly.
            r2 = distill.distill_feature_file(path, distill.DISTILL_HADAMARD_INT4, keep_backup=True)
            self.assertEqual(r2["mode"], distill.DISTILL_HADAMARD_INT4)
            self.assertTrue(distill.has_backup(path))

            # Restore recovers bit-exact original file.
            restored = distill.restore_feature_backup(path)
            self.assertTrue(restored["restored"])
            self.assertFalse(distill.has_backup(path))
            self.assertEqual(path.read_bytes(), original_bytes)

            # Delete backup removes .orig while keeping compressed file usable.
            distill.distill_feature_file(path, distill.DISTILL_FP8, keep_backup=True)
            cleaned = distill.delete_feature_backup(path)
            self.assertTrue(cleaned["deleted_backup"])
            self.assertGreater(cleaned["freed_bytes"], 0)
            self.assertFalse(distill.has_backup(path))
            self.assertEqual(pio.load_preset(path, lazy=True).kv.shape[3], 6)


if __name__ == "__main__":
    unittest.main()
