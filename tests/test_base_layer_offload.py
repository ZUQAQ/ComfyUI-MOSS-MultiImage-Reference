from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from test_features import _import

offload = _import("base_layer_offload")
bridge = _import("model_bridge")
adapter_mod = _import("_snapref.core.adapter")
lora_mod = _import("_snapref.core.lora")


class _TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear(x) * 0.1


class _TinyDM(nn.Module):
    def __init__(self, n_layers: int = 4, dim: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([_TinyBlock(dim) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class BaseLayerOffloadTests(unittest.TestCase):
    def test_memory_8g_mode_registered(self):
        self.assertIn(bridge.MEMORY_8G_LAYER, bridge.MEMORY_MODES)

    def test_block_layer_streamer_keeps_only_one_layer_on_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        device = torch.device("cuda:0")
        torch.manual_seed(0)
        ref_dm = _TinyDM(n_layers=4, dim=16).to(device)
        x = torch.randn(1, 8, 16, device=device)
        with torch.no_grad():
            expected = ref_dm(x)

        dm = _TinyDM(n_layers=4, dim=16)
        dm.load_state_dict({k: v.cpu() for k, v in ref_dm.state_dict().items()})
        streamer = offload.BlockLayerStreamer(dm).install()
        try:
            with torch.no_grad():
                actual = dm(x)
            self.assertEqual(streamer.layers_streamed, 4)
            self.assertEqual(streamer.max_resident_layers, 1)
            # After forward, every block must be back on CPU.
            for layer in dm.layers:
                for p in layer.parameters():
                    self.assertEqual(p.device.type, "cpu")
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        finally:
            streamer.uninstall()

    def test_streaming_bank_parity_and_zero_persistent_vram(self):
        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        state = {}
        for i in range(2):
            for t in lora_mod.DRAW_TARGETS:
                state[f"layers.{i}.{t}.A"] = torch.randn(4, 16, dtype=torch.bfloat16)
                state[f"layers.{i}.{t}.B"] = torch.randn(16, 4, dtype=torch.bfloat16)
        resident = lora_mod.Bank(state, 2, lora_mod.DRAW_TARGETS, 1.0, device, torch.bfloat16)
        streaming = adapter_mod.StreamingBank(state, 2, lora_mod.DRAW_TARGETS, 1.0, device, torch.bfloat16)
        self.assertEqual(streaming.nbytes, 0)
        x = torch.randn(1, 4, 16, device=device, dtype=torch.bfloat16)
        for i in range(2):
            res_l = resident.layer(i)
            str_l = streaming.layer(i)
            for t in lora_mod.DRAW_TARGETS:
                torch.testing.assert_close(str_l[t].A, res_l[t].A, rtol=0, atol=0)
                torch.testing.assert_close(str_l[t].B, res_l[t].B, rtol=0, atol=0)
                torch.testing.assert_close(str_l[t](x), res_l[t](x), rtol=0, atol=0)

    def test_prepare_streaming_patcher_strategies_and_vram_state_restore(self):
        import comfy.model_management as mm

        class _FakeDynamic:
            def __init__(self, fail=False):
                self.fail = fail
                self.model = SimpleNamespace(diffusion_model=_TinyDM(2, 8))
                self.load_device = torch.device("cpu")
                self.offload_device = torch.device("cpu")

            def is_dynamic(self):
                return True

            def clone(self):
                return self

            def get_non_dynamic_delegate(self):
                if self.fail:
                    raise RuntimeError("unsupported")
                return SimpleNamespace(model=self.model, is_dynamic=lambda: False, load_device=torch.device("cpu"))

        _, strat_ok = offload.prepare_streaming_patcher(_FakeDynamic(fail=False))
        self.assertEqual(strat_ok, "non_dynamic_novram")
        _, strat_fb = offload.prepare_streaming_patcher(_FakeDynamic(fail=True))
        self.assertEqual(strat_fb, "dynamic_vbar_flush")

        before = mm.vram_state
        try:
            with offload.layer_streaming_context(_FakeDynamic(fail=False), enabled=True) as (_m, stats):
                self.assertEqual(mm.vram_state, mm.VRAMState.NO_VRAM)
                self.assertTrue(stats["enabled"])
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        self.assertEqual(mm.vram_state, before)

    def test_decode_vae_low_vram_prefers_tiled(self):
        called = {}

        class _FakeVAE:
            def decode_tiled(self, samples, tile_x=512, tile_y=512, overlap=64):
                called["args"] = (tuple(samples.shape), tile_x, tile_y, overlap)
                return torch.zeros((1, 64, 64, 3))

        out = offload.decode_vae_low_vram(_FakeVAE(), {"samples": torch.zeros((1, 16, 4, 4))})
        self.assertEqual(called["args"], ((1, 16, 4, 4), 512, 512, 64))
        self.assertEqual(tuple(out.shape), (1, 64, 64, 3))


if __name__ == "__main__":
    unittest.main()
