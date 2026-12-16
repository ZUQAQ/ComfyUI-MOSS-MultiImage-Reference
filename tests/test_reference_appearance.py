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

