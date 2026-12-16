import json
import unittest

from test_features import _import

render = _import("pose_sketch_render")


class PoseSketchRenderTests(unittest.TestCase):
    def test_renders_only_bones_at_the_requested_size(self):
        pose = render.parse_pose(json.dumps({"joints": {
            "nose": [0.5, 0.1], "neck": [0.5, 0.3], "rs": [0.35, 0.3],
        }}))
        image = render.draw_pose(pose, 352, 512)
        self.assertEqual(image.size, (352, 512))
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.getpixel((0, 0)), (0, 0, 0))
        self.assertNotEqual(image.getpixel((175, 102)), (0, 0, 0))

    def test_overlapping_points_cannot_count_as_bones(self):
        raw = json.dumps({"joints": {
            "nose": [0.5, 0.3], "neck": [0.5, 0.3], "rs": [0.5, 0.3],
        }})
        with self.assertRaisesRegex(ValueError, "非零长度骨段"):
            render.parse_pose(raw)

