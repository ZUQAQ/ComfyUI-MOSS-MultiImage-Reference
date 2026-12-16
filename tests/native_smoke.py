import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
from unittest.mock import patch

import torch
import comfy.ops
from comfy.ldm.moss_image.model import MOSSImage
from safetensors.torch import save_file

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("moss_character_native", root / "__init__.py",
                                              submodule_search_locations=[str(root)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)

from moss_character_native._snapref.core import adapter as AD, compat, runtime as RT
from moss_character_native._snapref.core.lora import DRAW_TARGETS, READ_TARGETS
from moss_character_native.model_bridge import PresetReader, bake, bake_prepared, compile_groups
from moss_character_native.feature_annotations import Control, Source
from moss_character_native.feature_prepare import prepare_sources

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dim, heads, layers, rank = 64, 2, 2, 4
with torch.inference_mode(), tempfile.TemporaryDirectory() as tmp:
    dm = MOSSImage(dim=dim, ffn_dim=96, num_heads=heads, num_layers=layers,
                   text_dim=16, latent_channels=8, dtype=torch.float32,
                   device=device, operations=comfy.ops.manual_cast).eval()
    for name, param in dm.named_parameters():
        if param.ndim == 1 and "norm" in name:
            param.fill_(1.0)
        else:
            param.normal_(0.0, 0.12)
    adapter_state = {"lam": torch.full((layers, heads), 0.8), "role": torch.zeros(dim)}
    for layer, block in enumerate(dm.layers):
        for side, targets in (("read", READ_TARGETS), ("draw", DRAW_TARGETS)):
            for target in targets:
                op = block.proj[target]
                prefix = f"{side}.layers.{layer}.{target}"
                adapter_state[prefix + ".A"] = torch.randn(rank, op.in_features) * 0.02
                adapter_state[prefix + ".B"] = torch.randn(op.out_features, rank) * 0.02
    adapter_path = Path(tmp) / "adapter.safetensors"
    save_file(adapter_state, str(adapter_path), metadata={"snapref": json.dumps({
        "format": "snapref-moss/1", "wiring": "TA", "rank": rank, "alpha": rank,
        "layers": layers, "heads": heads, "dim": dim,
    })})
    adapter = AD.load(str(adapter_path))
    compat.check_model(dm, RT.model_token(dm))
    compat.check_adapter_fits(adapter, dm)
    RT.install(dm)
    fake_base = torch.nn.Module()
    fake_base.diffusion_model = dm
    fake_base.current_weight_patches_uuid = "stock"
    fake_base.get_dtype_inference = lambda: torch.float32
    fake_base.process_latent_in = lambda latent: latent
    checkpoint = Path(tmp) / "base.safetensors"
    checkpoint.write_bytes(b"native tiny model test")
    model = SimpleNamespace(model=fake_base, patches_uuid="stock", load_device=device,
                            cached_patcher_init=(None, (checkpoint,)), patches={})

    def encode_pixels(pixels):
        rgb = torch.nn.functional.avg_pool2d(pixels.permute(0, 3, 1, 2), 16)
        return rgb.repeat(1, 3, 1, 1)[:, :8]

    sources = tuple(Source(torch.rand(1, 32, 32, 3), None, "hair" if i % 2 else "face", 1.0, False)
                    for i in range(5))
    vae = SimpleNamespace(encode=encode_pixels)
    with patch("comfy.model_management.load_models_gpu"):
        stored = bake(model, vae, adapter_path, sources, 20)
    refs = [RT.Reference(encode_pixels(img.pixels)) for img in prepare_sources(sources)]
    original = RT.Reader(adapter, refs)
    cache = original.encode(dm, device, torch.float32)
    assert stored.kv.shape == (1, layers, 2, 20, dim)
    torch.testing.assert_close(stored.kv, cache.kv.cpu(), rtol=0, atol=0)
    joint = PresetReader(model, adapter, stored, ("test", adapter.token), compile_groups(stored, (), "joint"), 1.0, 1.0)
    ctl = (Control("hair", 0.0, None), Control("face", 1.0, torch.tensor([[1., 0.], [1., 0.]])))
    grouped = PresetReader(model, adapter, stored, ("test", adapter.token), compile_groups(stored, ctl, "grouped"), 1.0, 1.0)
    x = torch.randn(2, 8, 2, 2, device=device)
    t = torch.tensor([0.4, 0.4], device=device)
    ctx = torch.randn(2, 5, 16, device=device)
    baseline = dm(x, t, ctx)
    expected = dm(x, t, ctx, original.direct_options((0, 1)))
    observed = dm(x, t, ctx, joint.direct_options((0, 1)))
    torch.testing.assert_close(expected, observed, rtol=0, atol=0)
    limited = dm(x, t, ctx, grouped.direct_options((0, 1)))
    torch.testing.assert_close(limited[1], baseline[1], rtol=1e-5, atol=1e-6)
    assert (limited[0] - baseline[0]).abs().max().item() > 0.001
    assert (limited[0] - observed[0]).abs().max().item() > 0.001
    for length in (2, 7, 5):
        baseline_rotated = dm(x, t, ctx[:, :1].expand(-1, length, -1), joint.direct_options((0, 1)))
        assert torch.isfinite(baseline_rotated).all()
    print("Native Comfy MOSS smoke passed: 5 inputs, exact joint parity, grouped mask, CFG and RoPE lengths.")

    from PIL import Image
    from moss_character_native.preset_routes import reference_budget, segment_parts_report
    from moss_character_native.unified_node import MossCharacterPresetImage as Generator
    from moss_character_native.reference_node import MossReferenceCards as Cards
    from moss_character_native.unified_presets import NEW_PRESET

    assert not Generator.check_lazy_status(preset="test.safetensors")
    assert not Generator.check_lazy_status(preset=NEW_PRESET)
    assert Generator.check_lazy_status(preset="test.safetensors", reference=None, temporary=True) == ["reference"]
    assert Generator.define_schema().inputs[-1].id == "temporary"
    Image.new("RGB", (64, 64), (84, 130, 165)).save(Path(tmp) / "test.png")
    raw = json.dumps([dict(slot=0, file="test.png", features=[dict(name="角色", mode="whole")])])
    # Tiny attention model above uses two layers. Pad only the fixture for the
    # production file format so the real serializer and validation run unchanged.
    from dataclasses import replace
    def bake_fixture(*args):
        tiny = bake_prepared(*args)
        full = torch.zeros(1, 42, 2, tiny.kv.shape[3], 3072, dtype=tiny.kv.dtype)
        full[:, :layers, :, :, :dim] = tiny.kv
        return replace(tiny, kv=full)

    with patch("moss_character_native.unified_presets.bake_prepared", bake_fixture), patch("folder_paths.get_input_directory", return_value=tmp), patch(
        "moss_character_native.unified_node._directories", return_value=(Path(tmp), Path(tmp))
    ), patch("comfy.model_management.load_models_gpu"):
        assert segment_parts_report("test.png", "fast", ["脸"])["size"] == [64, 64]
        budget = reference_budget(raw)
        assert budget["required"] > 0
        payload = Cards.execute(reference_cards=raw).result[0]
        saved = Generator.execute(model, None, vae, NEW_PRESET, "UX", adapter_path.name, "", "",
                                  256, 256, 1, 4, 1, "euler", "simple", False, 1, 1, 8192,
                                  warmup=True, reference=payload)
        from comfy_execution.graph import ExecutionBlocker
        assert isinstance(saved.result[0], ExecutionBlocker)
        assert saved.ui["moss_saved"] == ["UX.safetensors"]
        assert (Path(tmp) / "UX.safetensors").is_file()
        print("UX smoke passed: lazy input, segmentation, token check, whole-image save, UI receipt.")
