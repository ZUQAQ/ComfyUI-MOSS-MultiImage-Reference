from __future__ import annotations

import base64
import io
import json
import unittest

import numpy as np
from PIL import Image
import torch

from test_features import _import

mv = _import("multiview_augment")
cards_mod = _import("reference_cards")
Source = _import("feature_annotations").Source


def _mask_png_b64(mask_np: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray((mask_np * 255).astype(np.uint8), mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fullbody_source(name: str = "可莉", weight: float = 1.0) -> Source:
    img = torch.full((1, 128, 96, 3), 0.25, dtype=torch.float32)
    img[:, 12:116, 28:68, 0] = 0.9  # distinct character silhouette
    msk = torch.zeros((128, 96), dtype=torch.float32)
    msk[12:116, 28:68] = 1.0
    return Source(img, msk, name, weight, False)


def _closeup_source(name: str = "可莉", weight: float = 1.0) -> Source:
    img = torch.full((1, 128, 96, 3), 0.4, dtype=torch.float32)
    msk = torch.zeros((128, 96), dtype=torch.float32)
    msk[10:56, 12:84] = 1.0  # head close-up (<48% height)
    return Source(img, msk, name, weight, False)


class MultiviewAugmentTests(unittest.TestCase):
    def test_single_image_standard_and_high_synthesize_orbit_and_closeup_views(self):
        src = _fullbody_source("可莉", 1.0)
        off_out = mv.augment_feature_sources([src], mode=mv.MV_OFF)
        self.assertEqual(len(off_out), 1)

        std_out = mv.augment_feature_sources([src], mode=mv.MV_STANDARD)
        # Canonical + focal close-up + left/right 3D orbit views = 4 views
        self.assertEqual(len(std_out), 4)
        self.assertEqual(std_out[0].weight, 1.0)
        for idx, item in enumerate(std_out):
            self.assertEqual(tuple(item.image.shape), (1, 128, 96, 3))
            self.assertEqual(tuple(item.mask.shape), (128, 96))
            self.assertTrue(bool((item.mask > 0.1).any()))
            if idx > 0:
                # Augmented views clean-matte background outside mask to studio white (1.0), not noisy 0.25!
                outside = item.mask < 0.01
                if bool(outside.any()):
                    self.assertGreater(float(item.image[0][outside].mean().item()), 0.95)

        high_out = mv.augment_feature_sources([src], mode=mv.MV_HIGH)
        # Standard (4) + elevated 3D view + balanced mirror = 6 views
        self.assertEqual(len(high_out), 6)

    def test_multi_image_group_balances_redundant_angles_and_completes_missing_closeup(self):
        front_1 = _fullbody_source("千夏", 1.0)
        front_2 = _fullbody_source("千夏", 1.0)
        # Narrow side profile
        side_img = torch.full((1, 128, 96, 3), 0.3, dtype=torch.float32)
        side_msk = torch.zeros((128, 96), dtype=torch.float32)
        side_msk[12:116, 38:58] = 1.0  # narrow width/height < 0.36
        side = Source(side_img, side_msk, "千夏", 1.0, False)

        out = mv.augment_feature_sources([front_1, front_2, side], mode=mv.MV_STANDARD)
        # 3 originals + 1 synthesized missing close-up = 4 sources
        self.assertEqual(len(out), 4)
        # Duplicate front views dampened by 1/sqrt(2) ~= 0.7071 while rare side view keeps full 1.0!
        self.assertAlmostEqual(out[0].weight, 0.7071, places=3)
        self.assertAlmostEqual(out[1].weight, 0.7071, places=3)
        self.assertAlmostEqual(out[2].weight, 1.0, places=3)

        # If a close-up is ALREADY provided in the group, no duplicate close-up is synthesized!
        with_close = mv.augment_feature_sources([front_1, side, _closeup_source("千夏", 1.0)], mode=mv.MV_STANDARD)
        self.assertEqual(len(with_close), 3)

    def test_reference_cards_group_multiview_end_to_end_single_and_multi(self):
        msk_np = np.zeros((128, 96), dtype=np.uint8)
        msk_np[12:116, 28:68] = 1
        layer_b64 = _mask_png_b64(msk_np)

        # Single-card group with multiview_mode="standard"
        payload_single = json.dumps([
            {
                "slot": 0,
                "file": "",
                "enabled": True,
                "group": "主角组",
                "multiview_mode": "standard",
                "features": [{"name": "可莉", "weight": 1.0, "color": "#e2504f", "mode": "paint"}],
                "layers": {"可莉": layer_b64},
            }
        ])
        parsed_single = cards_mod.parse_cards(payload_single)
        self.assertEqual(parsed_single[0]["multiview_mode"], "standard")
        img_0 = torch.full((1, 128, 96, 3), 0.5, dtype=torch.float32)
        sources_single = cards_mod.collect_card_sources(parsed_single, images={"image_0": img_0})
        self.assertEqual(len(sources_single), 4)

        # Multi-card group (2 cards in same group)
        payload_multi = json.dumps([
            {
                "slot": 0,
                "file": "",
                "enabled": True,
                "group": "双图组",
                "multiview_mode": "standard",
                "features": [{"name": "可莉", "weight": 1.0, "color": "#e2504f", "mode": "paint"}],
                "layers": {"可莉": layer_b64},
            },
            {
                "slot": 1,
                "file": "",
                "enabled": True,
                "group": "双图组",
                "multiview_mode": "standard",
                "features": [{"name": "可莉", "weight": 1.0, "color": "#e2504f", "mode": "paint"}],
                "layers": {"可莉": layer_b64},
            },
        ])
        parsed_multi = cards_mod.parse_cards(payload_multi)
        sources_multi = cards_mod.collect_card_sources(
            parsed_multi, images={"image_0": img_0, "image_1": img_0.clone()}
        )
        # 2 balanced originals + 1 synthesized missing close-up = 3 sources
        self.assertEqual(len(sources_multi), 3)


if __name__ == "__main__":
    unittest.main()
