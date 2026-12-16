import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from test_features import _import

cards = _import("reference_cards")
layers = _import("reference_layers")
preprocess = _import("preprocess")


class IndependentLayerTests(unittest.TestCase):
    def setUp(self):
        self.role = np.zeros((96, 96), dtype=bool)
        self.role[:80, :80] = True
        self.hat = np.zeros_like(self.role)
        self.hat[8:32, 10:70] = True
        self.features = [
            {"name": "角色", "mode": "paint", "weight": 1, "subtract": ["帽子"]},
            {"name": "帽子", "mode": "paint", "weight": 0},
        ]
        self.encoded = {"角色": layers.encode_layer(self.role), "帽子": layers.encode_layer(self.hat)}

    def test_roundtrip_and_subtraction_preserve_both_raw_layers(self):
        card = {"slot": 0, "features": self.features, "layers": self.encoded}
        parsed = cards.parse_cards(json.dumps([card]))[0]
        self.assertEqual(parsed["layers"], self.encoded)
        self.assertEqual(parsed["features"][0]["subtract"], ["帽子"])
        raw = {name: layers.decode_layer(png, 96, 96, 1_000_000)
               for name, png in parsed["layers"].items()}
        result = layers.effective_mask(parsed["features"][0], raw, 96, 96)
        np.testing.assert_array_equal(result, self.role & ~self.hat)
        np.testing.assert_array_equal(raw["角色"], self.role)
        np.testing.assert_array_equal(raw["帽子"], self.hat)

    def test_missing_operand_blocks_extraction(self):
        with self.assertRaisesRegex(ValueError, "帽子"):
            layers.effective_mask(self.features[0], {"角色": self.role}, 96, 96)

    def test_independent_recognition_keeps_existing_overlap(self):
        payload = dict(file="image.png", order=["角色", "帽子"], features=["帽子"],
                       layers={"角色": self.encoded["角色"]}, independent=True, backend="rules")
        real_open = Image.open
        with patch.object(preprocess, "_input_path", return_value="fixture"), patch.object(
            preprocess.Image, "open", wraps=Image.open
        ) as opening, patch.object(preprocess, "predict", return_value={"帽子": self.hat}):
            opening.side_effect = lambda path, *a, **kw: (
                Image.new("RGB", (96, 96)) if path == "fixture" else real_open(path, *a, **kw)
            )
            result = preprocess.recognize(payload)
        self.assertEqual(result["valid"], ["帽子"])
        self.assertEqual(result["layers"]["角色"], self.encoded["角色"])
        np.testing.assert_array_equal(layers.decode_layer(result["layers"]["帽子"], 96, 96, 1_000_000), self.hat)

