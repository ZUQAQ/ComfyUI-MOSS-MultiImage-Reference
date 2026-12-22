import unittest

from test_features import _import

appearance = _import("reference_appearance")


class ReferenceAppearanceTests(unittest.TestCase):
    def test_keeps_visible_appearance_and_ignores_reference_pose_and_scene(self):
        names = ["purple_eyes", "helmet", "sitting", "white_background", "hand_up", "blue_coat", "white_gloves"]
        scores = [0.92, 0.55, 0.99, 0.80, 0.81, 0.37, 0.91]
        self.assertEqual(
            list(appearance.select_tags(names, scores)),
            ["purple_eyes", "white_gloves", "helmet", "blue_coat"],
        )

    def test_multi_image_prompt_deduplicates_synonyms_and_variants(self):
        frames = [
            {"blonde_hair": 0.9, "yellow_hair": 0.6, "white_thighhighs": 0.9, "thighhighs": 0.7,
             "braid": 0.8, "braided_hair": 0.5, "hat": 0.7, "helmet": 0.4},
            {"blonde_hair": 0.8, "yellow_hair": 0.4, "white_thighhighs": 0.8, "thighhighs": 0.6,
             "braid": 0.7, "braided_hair": 0.3, "hat": 0.5, "helmet": 0.3},
        ]
        tags = appearance.dedupe_tags(frames)
        self.assertEqual(sum(tag.endswith("_hair") and tag.split("_")[0] in {"blonde", "yellow"} for tag in tags), 1)
        self.assertEqual(sum(tag in {"braid", "braided_hair"} for tag in tags), 1)
        self.assertIn("white_thighhighs", tags)
        self.assertNotIn("thighhighs", tags)
        self.assertEqual(len({"hat", "helmet", "headgear", "headwear"} & set(tags)), 1)
