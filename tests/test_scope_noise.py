import unittest

import torch

from test_features import _import

scope_draft = _import("scope_draft")
feature_scope = _import("feature_scope")


class ScopeNoiseTests(unittest.TestCase):
    def test_selection_keeps_per_feature_noise(self):
        selection = feature_scope.ScopeSelection(
            {"角色": torch.ones(4, 4)}, layer_noise={"角色": 0.5}
        )
        self.assertEqual(selection.layer_noise, {"角色": 0.5})

    def test_zero_noise_keeps_draft_latent(self):
        samples = torch.zeros((1, 2, 4, 5))
        latent = {"samples": samples}
        scope_draft.apply_layer_noise(
            latent, {"角色": torch.ones(8, 10)}, {"角色": 0.0}, 42, 10, 8
        )
        torch.testing.assert_close(latent["samples"], samples)

    def test_full_noise_generates_inside_mask_without_touching_outside(self):
        samples = torch.zeros((1, 2, 4, 5))
        latent = {"samples": samples}
        mask = torch.zeros((8, 10))
        mask[:, :5] = 1.0
        scope_draft.apply_layer_noise(
            latent, {"角色": mask}, {"角色": 1.0}, 42, 10, 8
        )
        self.assertGreater(float(latent["samples"][..., :2].abs().sum()), 0.0)
        self.assertEqual(float(latent["samples"][..., 3:].abs().sum()), 0.0)

    def test_protected_area_ignores_noise(self):
        samples = torch.zeros((1, 2, 4, 5))
        latent = {"samples": samples}
        mask = torch.ones((8, 10))
        guard = torch.zeros((1, 8, 10, 1))
        guard[..., :4, :, 0] = 1.0
        scope_draft.apply_layer_noise(
            latent, {"角色": mask}, {"角色": 1.0}, 42, 10, 8, protected=guard
        )
        self.assertEqual(float(latent["samples"][:, :, :2, :].abs().sum()), 0.0)
        self.assertGreater(float(latent["samples"][:, :, 2:, :].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
