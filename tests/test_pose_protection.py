import unittest

import torch

from test_features import _import

protection = _import("pose_protection")
Control = _import("feature_annotations").Control


class PoseProtectionTests(unittest.TestCase):
    def test_scope_does_not_inject_inside_guard(self):
        original = torch.ones(2, 2)
        guard = torch.tensor([[1.0, 0.0], [0.2, 0.0]])
        result, = protection.protect_controls([Control("角色", 1.25, original)], guard)
        self.assertEqual(result.strength, 1.25)
        torch.testing.assert_close(result.mask, torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
        self.assertTrue(original.all())

    def test_fully_protected_layer_is_disabled(self):
        ones = torch.ones(2, 2)
        result, = protection.protect_controls([Control("帽子", 1.5, ones)], ones)
        self.assertEqual(result.strength, 0.0)
        self.assertIsNone(result.mask)

    def test_protected_and_unpainted_pixels_match_the_draft_exactly(self):
        guard = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        locked = protection.align_protection(guard, 4, 4)
        draft = torch.zeros((1, 4, 4, 3))
        candidate = torch.ones_like(draft)
        alpha = torch.ones((1, 4, 4, 1))
        alpha[:, 2:, :2] = 0
        output = protection.retain_protected_pixels(draft, candidate, alpha, locked)
        self.assertEqual(int(locked.sum()), 4)
        torch.testing.assert_close(output[:, :, :2], draft[:, :, :2])
        torch.testing.assert_close(output[:, :, 2:], candidate[:, :, 2:])
