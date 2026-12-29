from __future__ import annotations

import unittest

import torch

from test_features import _import

iso = _import("regional_isolation")
policy = _import("scope_policy")
fa = _import("feature_attention")
mb = _import("model_bridge")
Control = _import("feature_annotations").Control


class RegionalIsolationTests(unittest.TestCase):
    def test_character_vs_subpart_classification(self):
        for char_name in ("可莉", "千夏", "nm", "ly", "角色", "主体", "小樱·角色"):
            self.assertTrue(iso.is_character_feature_name(char_name), msg=char_name)
        for part_name in ("服装", "帽子", "头发", "脸", "场景", "背景", "小樱/服装", "诺姆·帽子", "outfit"):
            self.assertFalse(iso.is_character_feature_name(part_name), msg=part_name)

    def test_equal_depth_overlapping_characters_partition_along_voronoi_midline(self):
        # Left character [0..20] and right character [12..32] overlap across columns [12..20] at equal depth!
        m_left = torch.zeros((24, 32), dtype=torch.float32)
        m_right = torch.zeros((24, 32), dtype=torch.float32)
        m_left[:, :20] = 0.85
        m_right[:, 12:] = 0.85

        part = iso.partition_overlapping_character_masks(
            {"可莉": m_left, "千夏": m_right},
            {"可莉": 0.75, "千夏": 0.75},
        )
        # Strict exclusivity: zero pixels where both characters remain > 0!
        overlap = ((part["可莉"] > 0) & (part["千夏"] > 0)).sum().item()
        self.assertEqual(overlap, 0)
        # Voronoi split sits symmetrically near the middle of [12..20] (around x=16):
        self.assertTrue(bool((part["可莉"][:, 13] > 0.5).all()))
        self.assertTrue(bool((part["千夏"][:, 18] > 0.5).all()))

    def test_foreground_depth_strictly_occludes_background_character_overlap(self):
        m_front = torch.zeros((20, 20), dtype=torch.float32)
        m_back = torch.ones((20, 20), dtype=torch.float32)
        m_front[4:16, 4:16] = 0.9

        part = iso.partition_overlapping_character_masks(
            {"近景角色": m_front, "远景角色": m_back},
            {"近景角色": 0.85, "远景角色": 0.30},
        )
        self.assertEqual(float(part["远景角色"][6:14, 6:14].max().item()), 0.0)
        self.assertAlmostEqual(float(part["近景角色"][6:14, 6:14].min().item()), 0.9, places=5)

    def test_token_grid_sharpening_eliminates_seam_blending_between_characters(self):
        # 32x32 image -> 2x2 token grid where middle column produces fractional area average on both characters
        m_a = torch.zeros((32, 32), dtype=torch.float32)
        m_b = torch.zeros((32, 32), dtype=torch.float32)
        m_a[:, :18] = 1.0
        m_b[:, 18:] = 1.0
        groups = [
            (torch.tensor([0, 1]), None, 1.0, m_a),
            (torch.tensor([2, 3]), None, 1.0, m_b),
        ]
        prepared = fa.prepare_groups(
            groups, (2, 2), torch.device("cpu"), torch.float32, names=["可莉", "千夏"]
        )
        self.assertEqual(len(prepared), 2)
        tok_a = prepared[0][3].reshape(-1)
        tok_b = prepared[1][3].reshape(-1)
        # Every token belongs exclusively to at most one character!
        self.assertEqual(int(((tok_a > 0) & (tok_b > 0)).sum().item()), 0)

    def test_regional_self_attention_bias_blocks_cross_character_only_on_early_steps(self):
        # 32x64 image -> 2x4 = 8 image tokens + 3 text tokens = 11 sequence tokens
        m_a = torch.zeros((32, 64), dtype=torch.float32)
        m_b = torch.zeros((32, 64), dtype=torch.float32)
        m_a[:, :16] = 1.0   # left col 0
        m_b[:, 48:] = 1.0   # right col 3 (cols 1-2 are pure background)
        controls = [Control("可莉", 1.0, m_a), Control("千夏", 1.0, m_b), Control("服装", 1.0, m_a)]

        engine = iso.RegionalSelfAttnIsolation.from_controls(controls, 32, 64, mode=iso.ISOLATION_AUTO)
        self.assertIsNotNone(engine)
        self.assertTrue(engine.enabled)
        self.assertTrue(engine.is_active_step(torch.tensor([0.85])))
        self.assertFalse(engine.is_active_step(torch.tensor([0.20])))

        bias = engine.build_step_mask(
            hw=8, total_q=11, total_k=11, base_mask=None, device=torch.device("cpu"), dtype=torch.float32
        )
        self.assertEqual(tuple(bias.shape), (1, 1, 11, 11))
        mat = bias[0, 0]
        # Token 0 (可莉, row0 col0) <-> Token 3 (千夏, row0 col3) must receive gentle negative bias (not hard cut)!
        self.assertLess(float(mat[0, 3].item()), -1.0)
        self.assertGreater(float(mat[0, 3].item()), -4.0)
        self.assertLess(float(mat[3, 0].item()), -1.0)
        # Intra-character Token 0 <-> Token 4 (row1 col0, both 可莉) must stay 0.0!
        self.assertEqual(float(mat[0, 4].item()), 0.0)
        # Character <-> Background (Token 0 <-> Token 2) must stay 0.0!
        self.assertEqual(float(mat[0, 2].item()), 0.0)
        # Image <-> Text (Token 0 <-> Token 9) and Text <-> Image must stay 0.0!
        self.assertEqual(float(mat[0, 9].item()), 0.0)
        self.assertEqual(float(mat[9, 3].item()), 0.0)

    def test_touching_characters_keep_neutral_seam_and_no_feather_inflation(self):
        # Directly touching characters: cols [0..1] = Char A, cols [2..3] = Char B on 2x4 token grid.
        m_a = torch.zeros((32, 64), dtype=torch.float32)
        m_b = torch.zeros((32, 64), dtype=torch.float32)
        m_a[:, :32] = 1.0
        m_b[:, 32:] = 1.0
        controls = [Control("可莉", 1.0, m_a), Control("千夏", 1.0, m_b)]
        engine = iso.RegionalSelfAttnIsolation.from_controls(controls, 32, 64, mode=iso.ISOLATION_STRONG)
        self.assertIsNotNone(engine)
        # Seam columns (col 1 & col 2) must be neutralized (-1), while outer cores (col 0 vs col 3) remain isolated.
        grid = engine.region_ids.view(2, 4)
        self.assertEqual(int(grid[0, 1].item()), -1)
        self.assertEqual(int(grid[0, 2].item()), -1)
        self.assertNotEqual(int(grid[0, 0].item()), int(grid[0, 3].item()))

        # Soft feather overlap must NOT inflate weak 0.25 feathering up to 1.0.
        soft_a = torch.full((16, 16), 0.25, dtype=torch.float32)
        soft_b = torch.full((16, 16), 0.20, dtype=torch.float32)
        part = iso.partition_overlapping_character_masks({"可莉": soft_a, "千夏": soft_b})
        self.assertLessEqual(float(part["可莉"].max().item()), 0.26)


if __name__ == "__main__":
    unittest.main()
