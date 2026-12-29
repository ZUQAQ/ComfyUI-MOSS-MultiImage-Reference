# tests/test_features.py
from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F


def _configure_comfy_cpu_if_needed():
    """Allow importing comfy.model_management on CPU-only CI/cloud runners."""
    if torch.cuda.is_available():
        return
    try:
        from comfy.cli_args import args as comfy_args
        comfy_args.cpu = True
    except Exception:
        pass


def _load_project():
    _configure_comfy_cpu_if_needed()
    root = Path(__file__).resolve().parent.parent
    name = "moss_character_test_plugin"
    if name in sys.modules:
        return sys.modules[name]
    init = root / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        name, init, submodule_search_locations=[str(root)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PROJECT = _load_project()


def _import(rel: str):
    return importlib.import_module(f"{PROJECT.__name__}.{rel}")


fa = _import("feature_attention")
fp = _import("feature_prepare")
pio = _import("preset_io")
mb = _import("model_bridge")
ann = _import("feature_annotations")


def _sdpa(q, k, v, bias=None):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)


class BlendPreparedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.hw = (2, 2)
        self.n = self.hw[0] * self.hw[1]
        self.q = torch.randn(1, 2, self.n, 8)
        self.k = torch.randn(1, 2, 6, 8)
        self.v = torch.randn(1, 2, 6, 8)
        self.lam = torch.rand(1, 2, 1, 1)

    def test_zero_strength_group_does_not_change_unmasked_boost(self):
        idx_a = torch.tensor([0, 1])
        idx_b = torch.tensor([2, 3])
        base = fa.blend_prepared(
            self.q, self.k, self.v, self.lam,
            fa.prepare_groups([(idx_a, None, 2.0, None)], self.hw, self.q.device, self.q.dtype),
        )
        with_zero = fa.blend_prepared(
            self.q, self.k, self.v, self.lam,
            fa.prepare_groups(
                [(idx_a, None, 2.0, None), (idx_b, None, 0.0, None)],
                self.hw, self.q.device, self.q.dtype,
            ),
        )
        self.assertTrue(torch.allclose(base, with_zero, atol=1e-6))

    def test_masked_fractional_overlap_sums_real_gains(self):
        idx_a = torch.tensor([0, 1])
        idx_b = torch.tensor([1, 2])
        mask_a = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
        mask_b = torch.tensor([[0.0, 0.5], [0.0, 0.0]])
        groups = fa.prepare_groups(
            [(idx_a, None, 1.0, mask_a), (idx_b, None, 1.0, mask_b)],
            self.hw, self.q.device, self.q.dtype,
        )
        out = fa.blend_prepared(self.q, self.k, self.v, self.lam, groups)

        read_a = _sdpa(self.q, self.k.index_select(2, idx_a), self.v.index_select(2, idx_a))
        read_b = _sdpa(self.q, self.k.index_select(2, idx_b), self.v.index_select(2, idx_b))
        gain_a = mask_a.view(1, 1, self.n, 1)
        gain_b = mask_b.view(1, 1, self.n, 1)
        total = gain_a + gain_b
        count = (gain_a > 0).to(torch.int32) + (gain_b > 0).to(torch.int32)
        denom = torch.where(count > 1, total.clamp_min(1), torch.ones_like(total))
        expected = ((read_a.float() * gain_a + read_b.float() * gain_b) / denom) * self.lam.float()
        self.assertTrue(torch.allclose(out, expected.to(out.dtype), atol=1e-6))

        # isolated position (only A): gain 1.0 -> equals read_a
        self.assertTrue(torch.allclose(out[0, :, 0], (read_a * self.lam)[0, :, 0], atol=1e-6))
        # overlap position (A=1.0, B=0.5): sum of real gains = 1.5
        overlap = (read_a.float() * 1.0 + read_b.float() * 0.5) / 1.5
        self.assertTrue(torch.allclose(out[0, :, 1], (overlap * self.lam.float())[0, :, 1], atol=1e-6))

    def test_independent_group_normalization_vs_joint(self):
        idx_a = torch.tensor([0, 1])
        idx_b = torch.tensor([2, 3])
        groups = fa.prepare_groups(
            [(idx_a, None, 1.0, None), (idx_b, None, 1.0, None)],
            self.hw, self.q.device, self.q.dtype,
        )
        out = fa.blend_prepared(self.q, self.k, self.v, self.lam, groups)
        read_a = _sdpa(self.q, self.k.index_select(2, idx_a), self.v.index_select(2, idx_a))
        read_b = _sdpa(self.q, self.k.index_select(2, idx_b), self.v.index_select(2, idx_b))
        expected = ((read_a.float() + read_b.float()) / 2.0) * self.lam.float()
        self.assertTrue(torch.allclose(out, expected.to(out.dtype), atol=1e-6))

        joint_idx = torch.tensor([0, 1, 2, 3])
        joint = fa.blend_prepared(
            self.q, self.k, self.v, self.lam,
            fa.prepare_groups([(joint_idx, None, 1.0, None)], self.hw, self.q.device, self.q.dtype),
        )
        self.assertFalse(torch.allclose(out, joint, atol=1e-4))

    def test_single_group_equals_direct_sdpa(self):
        idx = torch.tensor([0, 2, 4])
        out = fa.blend_prepared(
            self.q, self.k, self.v, self.lam,
            fa.prepare_groups([(idx, None, 1.0, None)], self.hw, self.q.device, self.q.dtype),
        )
        direct = _sdpa(self.q, self.k.index_select(2, idx), self.v.index_select(2, idx)) * self.lam
        self.assertTrue(torch.allclose(out, direct, atol=1e-6))

    def test_empty_groups_returns_zeros(self):
        out = fa.blend_prepared(self.q, self.k, self.v, self.lam, ())
        self.assertTrue(torch.equal(out, torch.zeros_like(self.q)))

    def test_negative_or_nonfinite_strength_rejected(self):
        idx = torch.tensor([0])
        for bad in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                fa.prepare_groups([(idx, None, bad, None)], self.hw, self.q.device, self.q.dtype)

    def test_empty_mask_dropped(self):
        idx = torch.tensor([0, 1])
        empty = torch.zeros(2, 2)
        groups = fa.prepare_groups([(idx, None, 1.0, empty)], self.hw, self.q.device, self.q.dtype)
        self.assertEqual(groups, ())

    def test_token_count_mismatch_raises(self):
        idx = torch.tensor([0])
        with self.assertRaises(ValueError):
            fa.blend_groups(self.q, self.k, self.v, self.lam, [(idx, None, 1.0, None)], (3, 3))


class PrepareSourcesTests(unittest.TestCase):
    def _image(self, h=32, w=32, seed=0):
        g = torch.Generator().manual_seed(seed)
        return torch.rand(1, h, w, 3, generator=g)

    def _mask(self, h=32, w=32, box=None):
        m = torch.zeros(h, w)
        if box is None:
            box = (0, 0, h // 2, w // 2)
        y0, x0, y1, x1 = box
        m[y0:y1, x0:x1] = 1.0
        return m

    def test_duplicate_preparation_shares_pixels_but_indices_differ(self):
        img = self._image()
        mask_a = self._mask(box=(0, 0, 16, 16))
        mask_b = self._mask(box=(16, 16, 32, 32))
        src_a = ann.Source(image=img, mask=mask_a, name="a", weight=1.0, crop=False)
        src_b = ann.Source(image=img, mask=mask_b, name="b", weight=1.0, crop=False)
        prepared = fp.prepare_sources((src_a, src_b))
        self.assertEqual(len(prepared), 1)
        item = prepared[0]
        self.assertEqual(len(item.selections), 2)
        names = [s[0] for s in item.selections]
        self.assertEqual(names, ["a", "b"])
        idx_a = item.selections[0][2]
        idx_b = item.selections[1][2]
        self.assertFalse(torch.equal(idx_a, idx_b))
        self.assertEqual(item.pixels.shape[0], 1)
        self.assertEqual(item.pixels.shape[-1], 3)

    def test_mask_empty_meaningful_error(self):
        img = self._image()
        empty = torch.zeros(32, 32)
        src = ann.Source(image=img, mask=empty, name="empty", weight=1.0, crop=False)
        with self.assertRaises(ValueError) as ctx:
            fp.prepare_sources((src,))
        self.assertIn("empty", str(ctx.exception).lower())

    def test_all_zero_weight_rejected(self):
        img = self._image()
        src = ann.Source(image=img, mask=None, name="z", weight=0.0, crop=False)
        with self.assertRaises(ValueError):
            fp.prepare_sources((src,))

    def test_crop_without_foreground_raises(self):
        img = self._image()
        empty = torch.zeros(32, 32)
        src = ann.Source(image=img, mask=empty, name="c", weight=1.0, crop=True)
        with self.assertRaises(ValueError):
            fp.prepare_sources((src,))


class PresetIOTests(unittest.TestCase):
    def _preset(self, r=4, dtype=torch.float32, sources=None):
        kv = torch.randn(1, 42, 2, r, 3072, dtype=dtype)
        if sources is None:
            sources = (
                pio.FeatureSource("face", torch.tensor([0, 2]), 1.0),
                pio.FeatureSource("hair", torch.tensor([1, 3]), 0.5),
            )
        return pio.CharacterPreset(kv=kv, sources=sources, compatibility={"inference_dtype": "torch.float32"})

    def test_round_trip(self):
        preset = self._preset()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "p.safetensors"
            pio.save_preset(path, preset)
            loaded = pio.load_preset(path)
        self.assertTrue(torch.equal(loaded.kv, preset.kv))
        self.assertEqual(len(loaded.sources), 2)
        self.assertEqual(loaded.sources[0].name, "face")
        self.assertTrue(torch.equal(loaded.sources[0].indices, preset.sources[0].indices))
        self.assertAlmostEqual(loaded.sources[1].weight, 0.5)
        self.assertEqual(loaded.compatibility, preset.compatibility)

    def test_malformed_schema_rejected(self):
        preset = self._preset()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "p.safetensors"
            pio.save_preset(path, preset)
            from safetensors.torch import load_file, save_file
            tensors = load_file(str(path))
            save_file(tensors, str(path), metadata={"schema": "wrong/9", "manifest": "{}"})
            with self.assertRaises(ValueError):
                pio.load_preset(path)

    def test_shared_index_tensor_accepted_on_write(self):
        shared = torch.tensor([0, 1])
        preset = self._preset(sources=(
            pio.FeatureSource("a", shared, 1.0),
            pio.FeatureSource("b", shared, 1.0),
        ))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "p.safetensors"
            pio.save_preset(path, preset)
            loaded = pio.load_preset(path)
        self.assertTrue(torch.equal(loaded.sources[0].indices, shared))
        self.assertTrue(torch.equal(loaded.sources[1].indices, shared))

    def test_invalid_indices_rejected(self):
        bad = self._preset(sources=(pio.FeatureSource("x", torch.tensor([2, 1]), 1.0),))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                pio.save_preset(Path(td) / "p.safetensors", bad)

    def test_zero_weight_rejected(self):
        bad = self._preset(sources=(pio.FeatureSource("x", torch.tensor([0]), 0.0),))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                pio.save_preset(Path(td) / "p.safetensors", bad)


class _Ctl:
    def __init__(self, name, strength, mask=None):
        self.name = name
        self.strength = strength
        self.mask = mask


class CompileGroupsTests(unittest.TestCase):
    def _preset(self):
        return pio.CharacterPreset(
            kv=torch.zeros(1, 42, 2, 8, 3072),
            sources=(
                pio.FeatureSource("face", torch.tensor([0, 1, 2]), 1.0),
                pio.FeatureSource("face", torch.tensor([3]), 1.0),
                pio.FeatureSource("hair", torch.tensor([4, 5]), 1.0),
            ),
            compatibility={"inference_dtype": "torch.float32"},
        )

    def test_per_source_equal_prior_despite_token_count(self):
        preset = self._preset()
        groups = mb.compile_groups(preset, (), "grouped")
        self.assertEqual(len(groups), 2)
        face_idx, face_bias, face_strength, _ = groups[0]
        self.assertEqual(face_strength, 1.0)
        self.assertTrue(torch.equal(face_idx, torch.tensor([0, 1, 2, 3])))
        self.assertIsNotNone(face_bias)
        prior = torch.softmax(face_bias.flatten(), dim=0)
        torch.testing.assert_close(prior[:3].sum(), torch.tensor(0.5))
        torch.testing.assert_close(prior[3], torch.tensor(0.5))
        hair_idx, hair_bias, _, _ = groups[1]
        self.assertTrue(torch.equal(hair_idx, torch.tensor([4, 5])))
        self.assertIsNone(hair_bias)

    def test_disabled_group_ignored(self):
        preset = self._preset()
        groups = mb.compile_groups(preset, (_Ctl("face", 0.0),), "grouped")
        names = [g[0] for g in groups]
        self.assertEqual(len(groups), 1)
        self.assertTrue(torch.equal(names[0], torch.tensor([4, 5])))

    def test_unknown_control_raises(self):
        preset = self._preset()
        with self.assertRaises(ValueError) as ctx:
            mb.compile_groups(preset, (_Ctl("nope", 1.0),), "grouped")
        self.assertIn("nope", str(ctx.exception))

    def test_joint_mode_rejects_controls(self):
        preset = self._preset()
        with self.assertRaises(ValueError):
            mb.compile_groups(preset, (_Ctl("face", 1.0),), "joint")

    def test_joint_mode_unions_indices(self):
        preset = self._preset()
        groups = mb.compile_groups(preset, (), "joint")
        self.assertEqual(len(groups), 1)
        self.assertTrue(torch.equal(groups[0][0], torch.tensor([0, 1, 2, 3, 4, 5])))


class ControlChainTests(unittest.TestCase):
    def test_named_control_from_source_nodes_chain(self):
        node = ann.MossCharacterControl()
        (chain,) = node.add("face", 1.0)
        (chain,) = node.add("hair", 0.5, previous=chain)
        (chain,) = node.add("face", 1.5, previous=chain)
        names = [c.name for c in chain]
        self.assertEqual(names, ["face", "hair"])
        self.assertEqual(chain[0].strength, 1.5)
        self.assertEqual(chain[1].strength, 0.5)

    def test_four_plus_chain(self):
        node = ann.MossCharacterControl()
        chain = None
        for i in range(5):
            (chain,) = node.add(f"n{i}", 1.0, previous=chain)
        self.assertEqual(len(chain), 5)
        self.assertEqual([c.name for c in chain], [f"n{i}" for i in range(5)])

    def test_source_chain_accumulates(self):
        node = ann.MossCharacterSource()
        img = torch.rand(1, 8, 8, 3)
        chain = None
        for i in range(4):
            (chain,) = node.add(img, f"s{i}", 1.0, False, False, previous=chain)
        self.assertEqual(len(chain), 4)

    def test_control_strength_out_of_range(self):
        node = ann.MossCharacterControl()
        with self.assertRaises(ValueError):
            node.add("x", 2.5)


class CudaParityTests(unittest.TestCase):
    def test_blend_matches_cpu_when_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        torch.manual_seed(0)
        hw = (2, 2)
        n = 4
        q = torch.randn(1, 2, n, 8)
        k = torch.randn(1, 2, 6, 8)
        v = torch.randn(1, 2, 6, 8)
        lam = torch.rand(1, 2, 1, 1)
        idx = torch.tensor([0, 1])
        groups = [(idx, None, 1.0, None)]
        cpu = fa.blend_groups(q, k, v, lam, groups, hw)
        dev = torch.device("cuda")
        gpu = fa.blend_groups(q.to(dev), k.to(dev), v.to(dev), lam.to(dev), groups, hw)
        self.assertTrue(torch.allclose(cpu, gpu.cpu(), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
