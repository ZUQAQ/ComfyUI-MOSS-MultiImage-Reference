import base64
import io
import json
import unittest

from PIL import Image

from test_features import _import

gc = _import("generation_control")


def make_mask_png():
    image = Image.new("RGBA", (64, 64), (255, 255, 255, 0))
    for y in range(16, 48):
        for x in range(16, 48):
            image.putpixel((x, y), (255, 255, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class GenerationControlScopeTests(unittest.TestCase):
    def test_legacy_rectangles_still_make_masks(self):
        parsed = gc._parse_boxes(json.dumps({"服装": [0.25, 0.25, 0.75, 0.75]}))
        control = gc.GenerationControl(parsed, None, gc.NO_POSE_LORA, 1.0)
        masks = control.scope(64, 64)
        mask = masks["服装"]
        self.assertEqual(tuple(mask.shape), (64, 64))
        self.assertGreater(float(mask[32, 32]), 0.99)
        self.assertEqual(float(mask[0, 0]), 0.0)

    def test_brushed_png_mask_is_loaded(self):
        encoded = make_mask_png()
        parsed = gc._parse_boxes(json.dumps({"服装": encoded}))
        control = gc.GenerationControl(parsed, None, gc.NO_POSE_LORA, 1.0)
        mask = control.scope(64, 64)["服装"]
        self.assertEqual(tuple(mask.shape), (64, 64))
        self.assertGreater(float(mask[32, 32]), 0.99)
        self.assertEqual(float(mask[4, 4]), 0.0)

    def test_mask_resizes_to_scope_resolution(self):
        encoded = make_mask_png()
        parsed = gc._parse_boxes(json.dumps({"服装": encoded}))
        control = gc.GenerationControl(parsed, None, gc.NO_POSE_LORA, 1.0)
        mask = control.scope(128, 128)["服装"]
        self.assertEqual(tuple(mask.shape), (128, 128))
        self.assertGreater(float(mask[64, 64]), 0.99)

    def test_empty_mask_is_rejected_with_feature_name(self):
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        parsed = gc._parse_boxes(json.dumps({"帽子": base64.b64encode(buffer.getvalue()).decode("ascii")}))
        control = gc.GenerationControl(parsed, None, gc.NO_POSE_LORA, 1.0)
        with self.assertRaisesRegex(ValueError, "「帽子」"):
            control.scope(64, 64)

    def test_invalid_mask_payload_is_rejected(self):
        with self.assertRaises(ValueError):
            gc._parse_boxes(json.dumps({"服装": "not-a-png"}))


if __name__ == "__main__":
    unittest.main()
