import unittest
import torch

from test_features import _import

runtime = _import("_snapref.core.runtime")


class LayerReferenceCacheTests(unittest.TestCase):
    def test_streamed_kv_matches_resident_for_selected_tokens_and_text_lengths(self):
        gen = torch.Generator().manual_seed(9)
        kv = torch.randn((1, 3, 2, 11, 32), generator=gen).to(torch.bfloat16)
        untouched = kv.clone()
        indices = torch.tensor([0, 3, 7, 10])
        heads = 2
        axes = (4, 4, 4, 4)
        resident = runtime.RefCache(kv.index_select(3, indices), (4,), heads, axes)
        streamed = runtime.LayerReferenceCache(kv, indices, heads, axes, torch.device("cpu"))
        for position in (0, 29, 75, 29, 0):
            resident.rotate_to(position)
            streamed.rotate_to(position)
            for layer in range(3):
                actual = streamed.keys_values(layer)
                expected = resident.keys_values(layer)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(kv, untouched, atol=0, rtol=0)

