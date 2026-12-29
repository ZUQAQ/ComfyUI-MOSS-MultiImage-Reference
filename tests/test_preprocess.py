import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from test_features import _import

studio = _import("preprocess")
cards = _import("reference_cards")


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (96, 96))
        self.paint = np.zeros((96, 96), np.uint8)
        self.paint[:32, :] = 1
        self.paint[90, 90] = 3
        self.order = ["脸", "头发", "服装"]

    def merge(self, parts):
        return studio.merge(self.image, self.paint, self.order, list(parts), parts)

    def test_merge_preserves_existing_including_brush(self):
        old = self.paint.copy()
        valid, errors = self.merge({"头发": np.indices(old.shape)[1] < 95})
        self.assertEqual(valid, [])  # almost the entire frame is invalid
        self.assertIn("头发", errors)
        valid, errors = self.merge({"头发": np.indices(old.shape)[1] < 91})
        self.assertEqual(valid, ["头发"])
        self.assertFalse(errors)
        np.testing.assert_array_equal(old[old > 0], self.paint[old > 0])
        self.assertEqual(self.paint[55, 20], 2)

    def test_missing_empty_overlap_and_subtoken_are_not_accepted(self):
        for part in (None, np.zeros_like(self.paint), self.paint == 1, np.eye(96)):
            old = self.paint.copy()
            valid, errors = self.merge({"头发": part})
            self.assertFalse(valid)
            self.assertIn("头发", errors)
            np.testing.assert_array_equal(old, self.paint)

    def test_invalid_retry_rejected_before_inference(self):
        with self.assertRaises(ValueError):
            studio.recognize(dict(features=self.order[:2], order=self.order, retry=True))

    def test_single_retry_uses_fine_and_original_label(self):
        with patch.object(studio, "_input_path", return_value="input"), patch.object(
            studio.Image, "open", return_value=self.image
        ), patch.object(studio, "predict", return_value={"服装": np.indices(self.paint.shape)[0] > 40}) as predict:
            result = studio.recognize(dict(file="image.png", order=self.order, features=["服装"],
                                           backend="rules", quality="fast", retry=True, fallback=False))
        self.assertEqual(predict.call_args.args[1:], (["服装"], "rules", "fine"))
        mask = studio.decode(result["paint"], (96,96))
        self.assertEqual(mask[60,30], 3)

    def test_no_opencv(self):
        with patch.dict(sys.modules, {"cv2": None}):
            for quality in ("fast", "standard", "fine"):
                parts = studio.predict(Image.new("RGB", (540, 600)), self.order, "rules", quality)
                self.assertEqual(parts["脸"].shape, (600,540))


    def test_reject_torso_face_and_full_span_hair_from_rules(self):
        y, x = np.indices(self.paint.shape)
        parts = {"脸": (y > 48) & (x > 20) & (x < 70), "头发": x == y}
        with patch.object(studio, "segment_parts", return_value=parts):
            self.assertEqual(studio.predict(self.image, list(parts), "rules", "standard"), {})

    def test_custom_feature_uses_class_for_recognition_and_full_frame(self):
        full = np.ones_like(self.paint, dtype=bool)
        with patch.object(studio, "_input_path", return_value="input"), patch.object(
            studio.Image, "open", return_value=self.image
        ), patch.object(studio, "predict", return_value={"角色": full}) as predict:
            result = studio.recognize(dict(
                file="image.png", order=["诺姆"], features=["诺姆"],
                backend="rules", classes={"诺姆": "角色"},
            ))
        self.assertEqual(predict.call_args.args[1], ["角色"])
        self.assertEqual(result["valid"], ["诺姆"])
        self.assertEqual(result["errors"], {})

    def test_classes_are_validated_and_used_as_keys(self):
        with patch.object(studio, "_input_path", return_value="input"), patch.object(
            studio.Image, "open", return_value=self.image
        ), patch.object(studio, "predict", return_value={"服装": np.indices(self.paint.shape)[0] > 40}) as predict:
            result = studio.recognize(dict(
                file="image.png", order=["诺姆"], features=["诺姆"],
                backend="rules", classes={"诺姆": "服装"},
            ))
        self.assertEqual(predict.call_args.args[1], ["服装"])
        self.assertEqual(result["valid"], ["诺姆"])
        with self.assertRaises(ValueError):
            studio.recognize(dict(file="x", order=["脸"], features=["脸"], classes={"脸": "未知"}))

    def test_card_category_round_trip(self):
        parsed = cards.parse_cards(json.dumps([{
            "slot": 0, "file": "a.png",
            "features": [{"name": "诺姆", "weight": 1, "category": "角色"}],
        }]))
        self.assertEqual(parsed[0]["features"][0]["category"], "角色")
        self.assertEqual(cards.feature_categories(parsed), {"诺姆": "角色"})

    def test_disabled_card_categories_do_not_override_enabled_card(self):
        parsed = cards.parse_cards(json.dumps([
            {"slot": 0, "file": "a.png", "enabled": False,
             "features": [{"name": "诺姆", "weight": 1, "category": "服装"}]},
            {"slot": 1, "file": "b.png", "enabled": True,
             "features": [{"name": "诺姆", "weight": 1, "category": "角色"}]},
        ]))
        self.assertEqual(cards.feature_categories(parsed), {"诺姆": "角色"})

    def test_card_group_round_trip(self):
        parsed = cards.parse_cards(json.dumps([
            {"slot": 0, "file": "a.png", "group": "  主角组  ", "features": [{"name": "脸", "weight": 1}]},
            {"slot": 1, "file": "b.png", "features": [{"name": "脸", "weight": 1}]},
        ]))
        self.assertEqual(parsed[0]["group"], "主角组")
        self.assertEqual(parsed[1]["group"], "")
        with self.assertRaises(ValueError):
            cards.parse_cards(json.dumps([{
                "slot": 0, "file": "a.png", "group": "x" * 33,
                "features": [{"name": "脸", "weight": 1}],
            }]))
