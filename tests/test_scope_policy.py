import unittest

import torch

from test_features import _import

policy = _import("scope_policy")
Control = _import("feature_annotations").Control


class ScopePolicyTests(unittest.TestCase):
    def test_switched_preset_keeps_matching_roles_and_skips_accessories(self):
        self.assertEqual(policy.match_scope_names(("角色", "帽子"), ("主体",)), {"角色": "主体"})
        self.assertEqual(policy.match_scope_names(("角色", "主体"), ("主体",)), {"主体": "主体"})
        self.assertEqual(policy.match_scope_names(("帽子",), ("角色",)), {})

    def setUp(self):
        self.hat = torch.tensor([[1.0, 0.5], [0.0, 0.0]])
        self.controls = [Control("角色", 1.0, None), Control("帽子", 0.5, self.hat)]
        self.claimed = {"帽子"}
        self.weights = {"帽子": 1.5}

    def test_only_local_mode_needs_to_read_the_draft(self):
        self.assertFalse(policy.uses_layout(policy.TEXT_MODE, "output:stale.png"))
        self.assertFalse(policy.uses_layout(policy.LEGACY_MODE, ""))
        self.assertTrue(policy.uses_layout(policy.LEGACY_MODE, "output:cap.png"))
        self.assertTrue(policy.uses_layout(policy.LOCAL_MODE, "output:cap.png"))
        with self.assertRaisesRegex(ValueError, "需要底图"):
            policy.uses_layout(policy.LOCAL_MODE, "")

    def test_text_mode_preserves_the_character_outside_the_hat(self):
        role, hat = policy.select_scoped_controls(
            self.controls, self.weights, self.claimed, True, {}, None)
        self.assertEqual((role.strength, hat.strength), (1.0, 1.5))
        torch.testing.assert_close(role.mask, 1 - self.hat)
        torch.testing.assert_close(hat.mask, self.hat)

    def test_local_mode_disables_unpainted_features(self):
        role, hat = policy.select_scoped_controls(
            self.controls, self.weights, self.claimed, False, {}, None)
        self.assertEqual((role.strength, hat.strength), (0.0, 1.5))
        self.assertIsNone(role.mask)

    def test_text_mode_disables_an_explicitly_disabled_layer(self):
        role, hat = policy.select_scoped_controls(
            self.controls, self.weights, {"帽子", "角色"}, True, {}, None)
        self.assertEqual(role.strength, 0.0)
        self.assertEqual(hat.strength, 1.5)

    def test_explicit_negation_is_preserved_in_text_mode(self):
        report = {"帽子": {"weight": 0.0, "reason": "明确排除"}}
        role, hat = policy.select_scoped_controls(
            self.controls, self.weights, self.claimed, True, {}, report)
        self.assertIsNone(role.mask)
        self.assertEqual(1.0, role.strength)
        self.assertEqual(0.0, hat.strength)
        self.assertEqual({"weight": 0.0, "reason": "明确排除"}, report["帽子"])

    def test_smaller_region_remains_complete_in_overlap(self):
        role_mask = torch.ones_like(self.hat)
        role, hat = policy.select_scoped_controls(
            [Control("角色", 1.0, role_mask), self.controls[1]],
            {"角色": 1.0, "帽子": 1.5}, {"角色", "帽子"}, True, {}, None)
        torch.testing.assert_close(hat.mask, self.hat)
        torch.testing.assert_close(role.mask, 1 - self.hat)
