from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_features import _import

accel = _import("blackwell_accel")
fa = _import("feature_attention")


class _DummyPatcher:
    def __init__(self):
        self.model_options = {"transformer_options": {}}
        self.cloned = False

    def clone(self):
        copy = _DummyPatcher()
        copy.model_options = {
            "transformer_options": dict(self.model_options.get("transformer_options") or {})
        }
        copy.cloned = True
        return copy


class BlackwellAccelTests(unittest.TestCase):
    def test_disabled_context_is_noop(self):
        patcher = _DummyPatcher()
        with accel.rtx50_accel_context(patcher, enabled=False) as (out, info):
            self.assertIs(out, patcher)
            self.assertFalse(info["enabled"])
            self.assertEqual(info["backend"], "default")
            self.assertNotIn("optimized_attention_override", out.model_options["transformer_options"])

    def test_enabled_without_sage_falls_back_cleanly(self):
        patcher = _DummyPatcher()
        with patch.object(
            accel,
            "detect_sage_attention",
            return_value={"sage2": False, "sage2_mask": False, "sage2_fn": None, "sm": (12, 0)},
        ):
            with accel.rtx50_accel_context(patcher, enabled=True) as (out, info):
                self.assertTrue(info["enabled"])
                self.assertFalse(info["sage2_available"])
                self.assertEqual(info["backend"], "blackwell_tf32_sdpa")
                self.assertEqual(info["sm"], [12, 0])
                self.assertNotIn("optimized_attention_override", out.model_options["transformer_options"])

    def test_enabled_with_sage2_patches_cloned_model_and_restores_context(self):
        patcher = _DummyPatcher()
        calls = []

        def fake_sage(q, k, v, **kwargs):
            calls.append((q.shape, kwargs))
            return torch.zeros_like(q)

        with patch.object(
            accel,
            "detect_sage_attention",
            return_value={"sage2": True, "sage2_mask": True, "sage2_fn": fake_sage, "sm": (12, 0)},
        ):
            with accel.rtx50_accel_context(patcher, enabled=True) as (out, info):
                self.assertTrue(info["enabled"])
                self.assertTrue(info["sage2_available"])
                self.assertEqual(info["backend"], "sageattention2")
                self.assertTrue(out.cloned)
                # Original patcher must remain untouched
                self.assertNotIn("optimized_attention_override", patcher.model_options["transformer_options"])
                self.assertIn("optimized_attention_override", out.model_options["transformer_options"])
                # ContextVar is active inside the context
                self.assertIsNotNone(fa._SAGE_ATTN_CTX.get())
            # ContextVar cleanly reset on exit
            self.assertIsNone(fa._SAGE_ATTN_CTX.get())

    def test_feature_attention_blend_stays_safe_with_sage_context_on_cpu(self):
        q = torch.randn(1, 2, 4, 8)
        k = torch.randn(1, 2, 6, 8)
        v = torch.randn(1, 2, 6, 8)
        lam = torch.ones(1, 2, 1, 1)
        groups = fa.prepare_groups([(torch.tensor([0, 1, 2]), None, 1.0, None)], (2, 2), q.device, q.dtype)
        expected = fa.blend_prepared(q, k, v, lam, groups)
        called = []
        with fa.use_sage_attention(lambda *a, **kw: called.append(True), supports_mask=True):
            actual = fa.blend_prepared(q, k, v, lam, groups)
        # On CPU, sageattn is skipped and SDPA produces identical output.
        self.assertEqual(called, [])
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
