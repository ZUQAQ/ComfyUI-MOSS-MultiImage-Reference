"""Unit tests for multi-base-model backend registry, instruction planner, and MossInstructionEdit."""
from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from test_features import _import

MB = _import("model_backends")
IP = _import("instruction_planner")
EE = _import("edit_engine")
IE = _import("instruction_edit")


class _FakeMossDM:
    def __init__(self):
        self.layers = [object() for _ in range(42)]
        self.video_embedder = type("VE", (), {"out_features": 3072})()

    def preprocess_refs(self, refs, transformer_options=None):
        return refs


class _FakeFluxDM:
    def __init__(self):
        self.double_blocks = [object() for _ in range(19)]


class _FakeModelPatcher:
    def __init__(self, dm):
        self.model = type("Inner", (), {"diffusion_model": dm})()


class _FakeVlmClip:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.tokenize_calls = []
        self.generate_calls = []

        class _SubTok:
            def decode(self, ids, skip_special_tokens=True):
                return response_text

        self.tokenizer = type("Tok", (), {"qwen35_9b": _SubTok()})()

    def tokenize(self, text, **kwargs):
        self.tokenize_calls.append((text, kwargs))
        return {"qwen35_9b": [[(1, 1.0)]]}

    def generate(self, tokens, **kwargs):
        self.generate_calls.append((tokens, kwargs))
        return torch.tensor([[10, 11, 12]])


class ModelBackendTests(unittest.TestCase):
    def test_resolves_moss_and_generic_backends(self):
        moss = _FakeModelPatcher(_FakeMossDM())
        flux = _FakeModelPatcher(_FakeFluxDM())

        b_moss = MB.resolve_backend(moss)
        self.assertEqual(b_moss.backend_id, "moss_image")
        caps_moss = b_moss.capabilities(moss)
        self.assertTrue(caps_moss.supports_kv_cache)
        self.assertEqual(caps_moss.kv_layers, 42)
        self.assertEqual(caps_moss.kv_dim, 3072)

        b_flux = MB.resolve_backend(flux)
        self.assertEqual(b_flux.backend_id, "generic_diffusion")
        caps_flux = b_flux.capabilities(flux)
        self.assertFalse(caps_flux.supports_kv_cache)
        self.assertEqual(caps_flux.kv_layers, 19)

    def test_detect_clip_vlm(self):
        self.assertTrue(MB.detect_clip_vlm(_FakeVlmClip("{}")))
        self.assertFalse(MB.detect_clip_vlm(object()))

        # Text-only encoder with generate() stub but no vision tower must return False.
        class _TextOnlySub:
            transformer = type("Qwen3TextOnly", (), {"model": type("M", (), {"lm_head": object()})()})()

        text_only_clip = type(
            "TextOnlyClip",
            (),
            {
                "tokenize": lambda self, t, **kw: {},
                "generate": lambda self, tok, **kw: [],
                "cond_stage_model": type("Cond", (), {"gemma_text": _TextOnlySub()})(),
            },
        )()
        self.assertFalse(MB.detect_clip_vlm(text_only_clip))

        # Multimodal cond_stage_model with .visual tower must return True.
        vlm_sub = type("VLMSub", (), {"transformer": type("VL", (), {"visual": object()})()})()
        real_vlm_clip = type(
            "RealVlmClip",
            (),
            {
                "tokenize": lambda self, t, **kw: {},
                "generate": lambda self, tok, **kw: [],
                "cond_stage_model": type("Cond", (), {"custom_vlm": vlm_sub})(),
            },
        )()
        self.assertTrue(MB.detect_clip_vlm(real_vlm_clip))


class InstructionPlannerTests(unittest.TestCase):
    def setUp(self):
        self.pil = Image.new("RGB", (256, 256), color=(120, 140, 160))
        self.tensor = torch.zeros((1, 256, 256, 3), dtype=torch.float32)

    def test_extract_at_features_matches_exact_and_suffix(self):
        matched, cleaned = IP.extract_at_features(
            "把外套换成红色皮衣，戴上 @帽子 和 @小樱/围巾",
            ["小樱/帽子", "小樱/围巾", "小樱/服装"],
        )
        self.assertEqual(matched, ["小樱/帽子", "小樱/围巾"])
        self.assertNotIn("@", cleaned)

    def test_parse_instruction_controls_optional_weight_defaults_and_inline_rules(self):
        avail = ["小樱/帽子", "小樱/围巾", "小樱/眼镜", "小樱/服装"]
        # Plain (特征名) defaults weight to 1.0; explicit :1.3@前景 sets weight + depth;
        # (-眼镜) suppresses; ordinary prose (微笑着看镜头) is untouched.
        ctrl = IP.parse_instruction_controls(
            "把外套换成红色皮衣(微笑着看镜头)，戴上(帽子)和(小樱/围巾:1.3@前景)，去掉(-眼镜) [锁:脸、头发] [幅度:0.55] /全局",
            avail,
        )
        self.assertEqual(ctrl["invoke"], ["小樱/帽子", "小樱/围巾"])
        self.assertEqual(ctrl["suppress"], ["小樱/眼镜"])
        self.assertAlmostEqual(ctrl["weights"]["小樱/帽子"], 1.0, places=3)
        self.assertAlmostEqual(ctrl["weights"]["小樱/围巾"], 1.3, places=3)
        self.assertAlmostEqual(ctrl["depths"]["小樱/围巾"], 0.85, places=3)
        self.assertEqual(ctrl["locks"], ["脸", "头发"])
        self.assertAlmostEqual(ctrl["denoise_override"], 0.55, places=3)
        self.assertEqual(ctrl["scope_override"], "global")
        self.assertIn("(微笑着看镜头)", ctrl["cleaned"])
        self.assertNotIn("[锁:", ctrl["cleaned"])
        self.assertNotIn("[幅度:", ctrl["cleaned"])
        self.assertNotIn("/全局", ctrl["cleaned"])

        # End-to-end plan application in rules mode
        plan = IP.plan_instruction_edit(
            instruction="戴上(帽子)和(围巾:1.25@远景)，去掉(-眼镜) [锁:脸] [幅度:0.6] /全局",
            base_tensor=self.tensor,
            pil_image=self.pil,
            clip=None,
            available_features=avail,
            planner_mode=IP.PLANNER_RULES,
        )
        self.assertEqual(plan.scope, "global")
        self.assertAlmostEqual(plan.denoise, 0.6, places=3)
        self.assertIn("小樱/帽子", plan.invoke_features)
        self.assertIn("小樱/围巾", plan.invoke_features)
        self.assertIn("小樱/眼镜", plan.suppress_features)
        self.assertAlmostEqual(plan.feature_weights["小樱/帽子"], 1.0, places=3)
        self.assertAlmostEqual(plan.feature_weights["小樱/围巾"], 1.25, places=3)
        self.assertAlmostEqual(plan.feature_depths["小樱/围巾"], 0.2, places=3)
        self.assertEqual(plan.lock_targets, ["脸"])

    def test_build_protected_mask_from_locks_unions_segmented_parts(self):
        import numpy as np

        m1 = np.zeros((64, 64), dtype=np.float32)
        m1[5:20, 5:20] = 1.0
        m2 = np.zeros((64, 64), dtype=np.float32)
        m2[30:50, 30:50] = 1.0
        img = Image.new("RGB", (64, 64))
        with patch.object(IP, "_segment_known_part", side_effect=[m1, m2]):
            prot = IP.build_protected_mask_from_locks(["脸", "头发"], img, feather=0.0)
        self.assertIsNotNone(prot)
        self.assertEqual(tuple(prot.shape), (64, 64))
        self.assertGreater(float(prot[10, 10]), 0.9)
        self.assertGreater(float(prot[40, 40]), 0.9)
        self.assertEqual(float(prot[0, 0]), 0.0)
        self.assertIsNone(IP.build_protected_mask_from_locks([], img))

    def test_builtin_clip_vlm_planner_parses_json_and_1000_scale_boxes(self):
        resp = json.dumps({
            "scope": "local",
            "targets": [
                {"label": "外套", "feature": "小樱/服装", "action": "replace", "box_yxyx": [300, 200, 800, 750], "depth": 0.7}
            ],
            "keep_features": ["小樱/脸部"],
            "suppress_features": ["小樱/服装"],
            "invoke_features": [],
            "positive_prompt": "wearing a red leather biker jacket, crisp texture",
            "denoise": 0.78,
            "summary": "将外套替换为红色皮衣并保留脸部",
        }, ensure_ascii=False)
        clip = _FakeVlmClip(f"```json\n{resp}\n```")
        plan = IP.plan_instruction_edit(
            instruction="把外套换成红色皮衣，戴上 @帽子",
            base_tensor=self.tensor,
            pil_image=self.pil,
            clip=clip,
            available_features=["小樱/脸部", "小樱/服装", "小樱/帽子"],
            planner_mode=IP.PLANNER_CLIP_VLM,
        )
        self.assertEqual(plan.planner_used, "clip_vlm")
        self.assertEqual(plan.scope, "local")
        self.assertEqual(plan.suppress_features, ["小樱/服装"])
        self.assertIn("小樱/帽子", plan.invoke_features)
        self.assertEqual(plan.targets[0]["box_yxyx"], [0.3, 0.2, 0.8, 0.75])
        self.assertEqual(len(clip.tokenize_calls), 1)
        self.assertEqual(len(clip.generate_calls), 1)

        masks, depths, union = IP.build_masks_from_plan(plan, self.pil, feather=4.0)
        self.assertIn("小樱/服装", masks)
        self.assertEqual(depths["小樱/服装"], 0.7)
        self.assertIsNotNone(union)
        self.assertEqual(tuple(union.shape), (256, 256))

    def test_external_openai_compatible_api_planner(self):
        fake_body = json.dumps({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "scope": "global",
                        "targets": [],
                        "keep_features": ["小樱/脸部"],
                        "suppress_features": [],
                        "invoke_features": [],
                        "positive_prompt": "warm sunset cyberpunk neon lighting",
                        "denoise": 0.45,
                        "summary": "整体切换为暖色黄昏赛博光影",
                    }, ensure_ascii=False)
                }
            }]
        }).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return fake_body

        captured = {}

        def _fake_urlopen(req, timeout=45.0):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            return _FakeResp()

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            plan = IP.plan_instruction_edit(
                instruction="整体改成黄昏赛博光影",
                base_tensor=self.tensor,
                pil_image=self.pil,
                clip=None,
                available_features=["小樱/脸部"],
                planner_mode=IP.PLANNER_EXTERNAL_API,
                api_base_url="https://api.example.com/v1",
                api_key="sk-test-key",
                api_model="gpt-4o-mini",
            )
        self.assertEqual(captured["url"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer sk-test-key")
        self.assertEqual(plan.planner_used, "external_api")
        self.assertEqual(plan.scope, "global")
        self.assertAlmostEqual(plan.denoise, 0.45, places=2)

    def test_execute_remembers_external_endpoint_with_session_id(self):
        vm = _import("vlm_mask_painter")
        calls = []
        with patch.object(vm, "register_runtime_clip"), patch.object(
            vm,
            "remember_external_vlm_endpoint",
            side_effect=lambda url, model, sid: calls.append((url, model, sid)),
        ), patch.object(IE, "load_base_image", side_effect=RuntimeError("stop after endpoint")):
            with self.assertRaisesRegex(RuntimeError, "stop after endpoint"):
                IE.MossInstructionEdit.execute(
                    None,
                    None,
                    None,
                    api_base_url="https://api.example.com/v1",
                    api_model="gpt-4o-mini",
                    session_id="S-1",
                )
        self.assertEqual(calls, [("https://api.example.com/v1", "gpt-4o-mini", "S-1")])

    def test_rules_fallback_and_node_schema(self):
        plan = IP.plan_instruction_edit(
            instruction="把服装换成白色连衣裙",
            base_tensor=self.tensor,
            pil_image=self.pil,
            clip=None,
            available_features=["脸部", "服装"],
            planner_mode=IP.PLANNER_RULES,
        )
        self.assertEqual(plan.planner_used, "rules_fallback")
        self.assertIn("服装", plan.suppress_features)

        t, pil, label = EE.load_base_image(base_image=self.tensor)
        self.assertEqual(label, "connected_image")
        self.assertEqual(pil.size, (256, 256))
        self.assertEqual(tuple(t.shape), (1, 256, 256, 3))

        schema = IE.MossInstructionEdit.define_schema()
        self.assertEqual(schema.node_id, "MossInstructionEdit")
        self.assertEqual(schema.category, "MOSS/核心")
        fid_inp = next(inp for inp in schema.inputs if inp.id == "fidelity")
        self.assertEqual(fid_inp.max, 1.0)

        # Empty snapref_moss adapter directory must not raise IndexError on startup.
        with patch.object(IE, "_choices", return_value=[]):
            empty_schema = IE.MossInstructionEdit.define_schema()
            adapter_inp = next(inp for inp in empty_schema.inputs if inp.id == "adapter")
            self.assertEqual(adapter_inp.default, "")

    def test_ssrf_url_validation_and_runtime_memory_api_key(self):
        import os

        for bad_url in (
            "file:///C:/Windows/win.ini",
            "ftp://example.com/v1",
            "http://169.254.169.254/latest/meta-data",
            "http://metadata.google.internal/computeMetadata/v1",
            "https://user:secret@api.example.com/v1",
        ):
            with self.assertRaises(ValueError):
                IP.plan_instruction_edit(
                    instruction="整体改成夜景",
                    base_tensor=self.tensor,
                    pil_image=self.pil,
                    planner_mode=IP.PLANNER_EXTERNAL_API,
                    api_base_url=bad_url,
                    api_model="gpt-4o-mini",
                )
            with self.assertRaises(ValueError):
                IP.plan_instruction_edit(
                    instruction="整体改成夜景",
                    base_tensor=self.tensor,
                    pil_image=self.pil,
                    planner_mode=IP.PLANNER_AUTO,
                    api_base_url=bad_url,
                    api_model="gpt-4o-mini",
                )

        # Redirect handler must also block cross-scheme redirect to file:// or link-local metadata.
        handler = IP._SafeApiRedirectHandler()
        req = IP.urllib.request.Request("https://api.example.com/v1/chat/completions", method="POST")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "file:///etc/passwd")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest")

        # Private/loopback isolation flag for cloud multi-tenant servers.
        with patch.dict(os.environ, {"MOSS_BLOCK_PRIVATE_API_URLS": "1"}):
            with self.assertRaises(ValueError):
                IP._validate_external_api_url("http://127.0.0.1:11434/v1/chat/completions")

        # Process-memory session API key & env var fallback.
        try:
            self.assertTrue(IP.set_runtime_api_key("sec_sess", "sk-ram-only"))
            self.assertTrue(IP.has_runtime_api_key("sec_sess"))
            self.assertEqual(IP.resolve_external_api_key("", session_id="sec_sess"), "sk-ram-only")
            self.assertFalse(IP.set_runtime_api_key("sec_sess", ""))
            with patch.dict(os.environ, {"MOSS_VLM_API_KEY": "sk-from-env"}):
                self.assertEqual(IP.resolve_external_api_key("", session_id="sec_sess"), "sk-from-env")
        finally:
            IP.set_runtime_api_key("sec_sess", "")

    def test_sam2_box_refinement_and_offline_part_fallback(self):
        import numpy as np

        APM = _import("auto_parts_multi")
        AP = _import("auto_parts")
        APM_MODEL = _import("auto_parts_model")

        fake_sam_mask = np.zeros((256, 256), dtype=bool)
        fake_sam_mask[40:120, 50:150] = True
        with patch.object(APM, "available", return_value=True), patch.object(
            APM, "sam2_boxes", return_value=[fake_sam_mask]
        ) as mock_sam2:
            out = IP._refine_box_with_sam2(self.pil, [0.15, 0.2, 0.5, 0.6])
            self.assertIsNotNone(out)
            self.assertEqual(mock_sam2.call_count, 1)
            self.assertGreater(float(out.sum()), 100.0)

        # When SegFormer is unavailable, _segment_known_part falls back to auto_parts.segment_parts.
        fake_rule_mask = np.zeros((256, 256), dtype=bool)
        fake_rule_mask[80:200, 60:180] = True
        with patch.object(APM_MODEL, "available", return_value=False), patch.object(
            AP, "segment_parts", return_value={"服装": fake_rule_mask}
        ):
            seg = IP._segment_known_part(self.pil, "外套")
            self.assertIsNotNone(seg)
            self.assertGreater(float(seg.sum()), 100.0)

    def test_run_unified_edit_with_kv_preset_kept_and_invoked_features_and_lock(self):
        import pathlib
        import sys
        import tempfile
        import types

        PIO = _import("preset_io")
        PM = _import("preset_manager")

        # Build a synthetic 2-feature CharacterPreset (kept face + invoked hat + suppressed outfit).
        compat = {
            "checkpoint_sha256": "cp",
            "adapter_sha256": "ad",
            "inference_dtype": "torch.float32",
        }
        kv = torch.zeros((1, 2, 2, 16, 64), dtype=torch.float32)
        sources = (
            PIO.FeatureSource("小樱/脸部", torch.arange(0, 6, dtype=torch.long), 1.0),
            PIO.FeatureSource("小樱/服装", torch.arange(6, 11, dtype=torch.long), 1.0),
            PIO.FeatureSource("小樱/帽子", torch.arange(11, 16, dtype=torch.long), 1.0),
        )
        fake_preset = PIO.CharacterPreset(kv=kv, sources=sources, compatibility=compat)
        fake_adapter = type("FakeAdapter", (), {"token": "tok1", "layers": 2, "dim": 64})()

        class _FakeBundle(PM.PresetBundle):
            def assemble(self, *, lazy=True, expected_identity=None, active_aliases=None):
                return fake_preset, ("rev",), {"小樱/帽子": "pink beret"}, {"小樱/脸部": 1.0, "小樱/帽子": 1.0}

        bundle = _FakeBundle(
            name="测试组合",
            preset_dir=pathlib.Path("."),
            characters=("小樱",),
            items=(
                {"character": "小樱", "feature": "脸部", "alias": "小樱/脸部", "enabled": True, "weight": 1.0},
                {"character": "小樱", "feature": "服装", "alias": "小樱/服装", "enabled": True, "weight": 1.0},
                {"character": "小樱", "feature": "帽子", "alias": "小樱/帽子", "enabled": True, "weight": 1.0},
            ),
            revisions=(),
        )

        # Base image is all 0.2; sampler decode produces all 0.9; locked region [0:16, 0:16] must stay 0.2!
        base = torch.full((1, 64, 64, 3), 0.2, dtype=torch.float32)
        edited_pixels = torch.full((1, 64, 64, 3), 0.9, dtype=torch.float32)
        edit_mask = torch.zeros((64, 64), dtype=torch.float32)
        edit_mask[0:48, 0:48] = 1.0
        lock_mask = torch.zeros((64, 64), dtype=torch.float32)
        lock_mask[0:16, 0:16] = 1.0

        fake_nodes_mod = types.ModuleType("nodes")
        fake_nodes_mod.CLIPTextEncode = lambda: type("E", (), {"encode": lambda self, c, t: ([[t]],)})()
        fake_nodes_mod.VAEEncode = lambda: type("VE", (), {"encode": lambda self, v, img: ({"samples": torch.zeros((1, 4, 8, 8))},)})()
        fake_nodes_mod.VAEDecode = lambda: type("VD", (), {"decode": lambda self, v, lat: (edited_pixels.clone(),)})()
        fake_nodes_mod.common_ksampler = lambda *a, **kw: ({"samples": torch.zeros((1, 4, 8, 8))},)

        patched_calls = []

        class _FakePresetReader:
            def __init__(self, model, adapter, preset, revision, groups, strength, fidelity, **kwargs):
                self.adapter = adapter
                self.groups = groups
                self.kwargs = kwargs

            def patch(self, m):
                patched_calls.append((self.adapter, len(self.groups), self.kwargs))
                return m

        moss_model = _FakeModelPatcher(_FakeMossDM())
        with tempfile.TemporaryDirectory() as td:
            fake_adapter_file = pathlib.Path(td) / "snapref_moss_v1_pre1.safetensors"
            fake_adapter_file.write_bytes(b"stub")
            with patch.dict(sys.modules, {"nodes": fake_nodes_mod}), patch.object(
                EE, "_directories", return_value=(pathlib.Path(td), pathlib.Path(td))
            ), patch.object(
                EE, "model_identity", return_value=(moss_model.model.diffusion_model, fake_adapter, compat)
            ), patch.object(
                EE, "PresetReader", _FakePresetReader
            ), patch.object(
                EE, "apply_layer_noise", side_effect=lambda latent, *a, **kw: latent
            ):
                res_local, meta_local = EE.run_unified_edit(
                    model=moss_model,
                    clip=object(),
                    vae=object(),
                    base_tensor=base,
                    prompt="wearing a red leather jacket",
                    edit_scope="local",
                    masks={"小樱/服装": edit_mask},
                    layer_depths={"小樱/服装": 0.7},
                    protected_mask=lock_mask,
                    active_features=["小樱/脸部"],
                    invoked_features=["小樱/帽子"],
                    suppressed_features=["小樱/服装"],
                    preset_config=bundle,
                    adapter="snapref_moss_v1_pre1.safetensors",
                )
                self.assertEqual(meta_local["edit_scope"], "local")
                self.assertEqual(len(patched_calls), 1)
                self.assertIs(patched_calls[0][0], fake_adapter)
                # Locked top-left [0:16, 0:16] must retain original 0.2; edited [24:40, 24:40] must be 0.9; outside [56:64, 56:64] must stay 0.2!
                self.assertAlmostEqual(float(res_local[0, 8, 8, 0]), 0.2, places=4)
                self.assertAlmostEqual(float(res_local[0, 32, 32, 0]), 0.9, places=4)
                self.assertAlmostEqual(float(res_local[0, 60, 60, 0]), 0.2, places=4)

                # Global edit with [锁:脸] must also retain locked pixels!
                res_global, meta_global = EE.run_unified_edit(
                    model=moss_model,
                    clip=object(),
                    vae=object(),
                    base_tensor=base,
                    prompt="cyberpunk neon lighting",
                    edit_scope="global",
                    protected_mask=lock_mask,
                    active_features=["小樱/脸部"],
                    preset_config=bundle,
                    adapter="snapref_moss_v1_pre1.safetensors",
                )
                self.assertEqual(meta_global["edit_scope"], "global")
                self.assertAlmostEqual(float(res_global[0, 8, 8, 0]), 0.2, places=4)
                self.assertAlmostEqual(float(res_global[0, 48, 48, 0]), 0.9, places=4)

        # Output filename_prefix traversal check.
        with self.assertRaises(ValueError):
            EE._sanitize_filename_prefix("../../outside/evil", "MOSS-Unified/edit")
        with self.assertRaises(ValueError):
            EE._sanitize_filename_prefix("C:/Windows/evil", "MOSS-Unified/edit")


class InstructionContextTests(unittest.TestCase):
    def test_disk_backed_context_and_low_ram_direct_disk_read(self):
        import os
        import tempfile

        IC = _import("instruction_context")
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"MOSS_INSTRUCTION_SESSION_DIR": td}):
                IC.evict_memory_cache()
                for i in range(7):
                    IC.append_session_turn(
                        "demo_chat",
                        {
                            "instruction": f"第{i + 1}轮把外套改色",
                            "summary": f"已完成第{i + 1}轮局部外套改色",
                            "effective_scope": "local",
                            "targets": [{"label": "服装", "action": "replace"}],
                            "invoke_features": ["小樱/帽子"] if i == 6 else [],
                        },
                        low_ram=False,
                    )
                # Force low-RAM path: evicts RAM cache and streams compact tail from disk.
                turns, src = IC.load_session_context("demo_chat", max_turns=6, low_ram=True)
                self.assertEqual(src, "disk")
                self.assertEqual(len(turns), 6)
                self.assertEqual(turns[-1]["instruction"], "第7轮把外套改色")
                self.assertEqual(turns[-1]["invoke"], ["小樱/帽子"])

                prompt_ctx = IC.format_context_for_prompt(turns, recent_verbatim=3)
                self.assertIn("Earlier edits digest:", prompt_ctx)
                self.assertIn("Turn 6", prompt_ctx)

                # Offline rule fallback inherits previous turn's target on follow-up instruction.
                plan = IP.plan_instruction_edit(
                    instruction="再把刚才那件调深一点",
                    base_tensor=torch.zeros((1, 64, 64, 3)),
                    pil_image=Image.new("RGB", (64, 64)),
                    clip=None,
                    available_features=["小樱/服装", "小樱/脸部"],
                    planner_mode=IP.PLANNER_RULES,
                    history=turns,
                )
                self.assertEqual(plan.scope, "local")
                self.assertEqual(plan.targets[0]["label"], "服装")

                IC.clear_session_context("demo_chat")
                empty_turns, _ = IC.load_session_context("demo_chat", low_ram=True)
                self.assertEqual(empty_turns, [])

    def test_sessions_dir_uses_presets_directory_and_csrf_origin_guard(self):
        import pathlib
        import tempfile

        IC = _import("instruction_context")
        PM = _import("preset_manager")
        PR = _import("preset_routes")
        NODES = _import("nodes")

        with tempfile.TemporaryDirectory() as td:
            preset_root = pathlib.Path(td) / "moss_character_presets"
            preset_root.mkdir(parents=True, exist_ok=True)
            with patch.dict("os.environ", {"MOSS_INSTRUCTION_SESSION_DIR": ""}), patch.object(
                NODES, "_directories", return_value=(preset_root, preset_root)
            ):
                sfile = IC.session_file_path("../escape/../chat_1")
                self.assertTrue(sfile.is_relative_to(preset_root.resolve()))
                self.assertEqual(sfile.parent, (preset_root / "instruction_sessions").resolve())

        # Empty MossPresetManager selection returns None instead of blocking first-time bake / preset-free edits.
        empty_out = PM.MossPresetManager.execute(preset_config="")
        self.assertIsNone(empty_out.result[0])

        # Same-origin CSRF protection blocks cross-origin browser POSTs while allowing same-host & Electron.
        fake_same = type("Req", (), {"headers": {"Origin": "http://127.0.0.1:8188"}, "host": "127.0.0.1:8188"})()
        fake_null = type("Req", (), {"headers": {"Origin": "null"}, "host": "127.0.0.1:8188"})()
        fake_cli = type("Req", (), {"headers": {}, "host": "127.0.0.1:8188"})()
        fake_evil = type("Req", (), {"headers": {"Origin": "https://attacker.example.com"}, "host": "127.0.0.1:8188"})()
        self.assertIsNone(PR._check_same_origin(fake_same))
        self.assertIsNone(PR._check_same_origin(fake_null))
        self.assertIsNone(PR._check_same_origin(fake_cli))
        blocked = PR._check_same_origin(fake_evil)
        self.assertIsNotNone(blocked)
        self.assertEqual(blocked.status, 403)


class VlmMaskPainterTests(unittest.TestCase):
    def test_vlm_mask_painter_locates_custom_feature_and_refines_with_sam2_or_box(self):
        import numpy as np

        VMP = _import("vlm_mask_painter")
        APM = _import("auto_parts_multi")
        pil = Image.new("RGB", (256, 256), color=(80, 90, 100))

        vlm_resp = json.dumps({
            "boxes": [
                {"name": "长剑", "box_yxyx": [200, 600, 900, 850]},
                {"name": "蝴蝶结", "box_yxyx": [0.08, 0.35, 0.25, 0.65]},
            ]
        }, ensure_ascii=False)
        clip = _FakeVlmClip(f"```json\n{vlm_resp}\n```")
        self.assertTrue(VMP.register_runtime_clip(clip))
        self.assertIs(VMP.get_runtime_vlm_clip(), clip)
        self.assertTrue(VMP.vlm_painter_status()["available"])

        # Fallback without SAM2 produces clean boolean masks inside VLM boxes
        with patch.object(APM, "available", return_value=False):
            masks, src = VMP.predict_vlm_masks(pil, ["长剑", "蝴蝶结"])
        self.assertEqual(src, "clip_vlm")
        self.assertIn("长剑", masks)
        self.assertIn("蝴蝶结", masks)
        self.assertTrue(bool(masks["长剑"][140, 185]))
        self.assertFalse(bool(masks["长剑"][10, 10]))
        self.assertTrue(bool(masks["蝴蝶结"][40, 128]))

        # With SAM2 installed, sam2_boxes refines all VLM boxes in one batched call
        sam_sword = np.zeros((256, 256), dtype=bool)
        sam_sword[60:220, 160:210] = True
        with patch.object(APM, "available", return_value=True), patch.object(
            APM, "sam2_boxes", return_value=[sam_sword]
        ) as mock_sam:
            masks_sam, src_sam = VMP.predict_vlm_masks(pil, ["长剑"])
        self.assertEqual(src_sam, "clip_vlm")
        self.assertEqual(mock_sam.call_count, 1)
        self.assertTrue(bool(masks_sam["长剑"][100, 180]))

    def test_vlm_parser_keeps_multiple_instances_and_merges_masks(self):
        import os

        VMP = _import("vlm_mask_painter")
        APM = _import("auto_parts_multi")
        pil = Image.new("RGB", (256, 256), color=(80, 90, 100))
        vlm_resp = json.dumps({
            "boxes": [
                {"name": "鞋子", "box_yxyx": [0.7, 0.1, 0.95, 0.3]},
                {"name": "鞋子", "box_yxyx": [0.7, 0.6, 0.95, 0.85]},
            ]
        }, ensure_ascii=False)
        clip = _FakeVlmClip(vlm_resp)
        VMP.register_runtime_clip(clip)
        with patch.dict(os.environ, {"MOSS_VLM_PROVIDER": "clip"}), patch.object(
            APM, "available", return_value=False
        ):
            masks, src = VMP.predict_vlm_masks(pil, ["鞋子"])
        self.assertEqual(src, "clip_vlm")
        self.assertTrue(bool(masks["鞋子"][210, 50]))
        self.assertTrue(bool(masks["鞋子"][210, 180]))

    def test_vlm_provider_can_prefer_external_qwen(self):
        import os

        VMP = _import("vlm_mask_painter")
        APM = _import("auto_parts_multi")
        pil = Image.new("RGB", (256, 256), color=(80, 90, 100))
        clip = _FakeVlmClip('{"boxes": []}')
        external = {"鞋子": [[0.7, 0.1, 0.95, 0.3]]}
        with patch.dict(os.environ, {
            "MOSS_VLM_PROVIDER": "external",
            "MOSS_VLM_API_URL": "https://api.example.com/v1",
            "MOSS_VLM_API_MODEL": "qwen3-vl",
        }), patch.object(APM, "available", return_value=False), patch.object(
            VMP, "_locate_with_clip_vlm", return_value={"鞋子": [[0.7, 0.1, 0.95, 0.3]]}
        ) as clip_call, patch.object(VMP, "_locate_with_external_api", return_value=external) as ext_call:
            masks, src = VMP.predict_vlm_masks(pil, ["鞋子"], clip=clip)
        self.assertEqual(src, "external_api")
        self.assertEqual(ext_call.call_count, 1)
        self.assertEqual(clip_call.call_count, 0)
        self.assertTrue(bool(masks["鞋子"][210, 50]))

    def test_preprocess_recognize_uses_vlm_for_custom_feature_by_default(self):
        import pathlib
        import tempfile
        import numpy as np

        PREP = _import("preprocess")
        VMP = _import("vlm_mask_painter")

        with tempfile.TemporaryDirectory() as td:
            img_path = pathlib.Path(td) / "ref.png"
            Image.new("RGB", (256, 256), color=(110, 120, 130)).save(img_path)
            fake_sword_mask = np.zeros((256, 256), dtype=bool)
            fake_sword_mask[40:200, 150:220] = True

            with patch.object(PREP, "_input_path", return_value=img_path), patch.object(
                PREP, "_predict_at_resolution", return_value={}
            ), patch.object(
                VMP, "predict_vlm_masks", return_value=({"长剑": fake_sword_mask}, "clip_vlm")
            ) as mock_vlm:
                res = PREP.recognize({
                    "file": "ref.png",
                    "order": ["长剑"],
                    "features": ["长剑"],
                    "independent": True,
                    "backend": "rules",
                    "quality": "standard",
                })
            self.assertEqual(mock_vlm.call_count, 1)
            self.assertTrue(res["vlm_used"])
            self.assertEqual(res["vlm_source"], "clip_vlm")
            self.assertIn("长剑", res["valid"])
            self.assertIn("长剑", res["layers"])

    def test_vlm_all_env_runs_vlm_even_when_base_mask_exists(self):
        import os
        import pathlib
        import tempfile

        import numpy as np

        PREP = _import("preprocess")
        VMP = _import("vlm_mask_painter")
        with tempfile.TemporaryDirectory() as td:
            img_path = pathlib.Path(td) / "ref.png"
            Image.new("RGB", (256, 256), color=(110, 120, 130)).save(img_path)
            base_mask = np.zeros((256, 256), dtype=bool)
            base_mask[0:60, 0:60] = True
            vlm_mask = np.zeros((256, 256), dtype=bool)
            vlm_mask[80:190, 40:160] = True
            with patch.dict(os.environ, {"MOSS_VLM_ALL": "1"}), patch.object(
                PREP, "_input_path", return_value=img_path
            ), patch.object(
                PREP, "_predict_at_resolution", return_value={"脸": base_mask}
            ), patch.object(
                VMP, "predict_vlm_masks", return_value=({"脸": vlm_mask}, "clip_vlm")
            ) as mock_vlm:
                res = PREP.recognize({
                    "file": "ref.png",
                    "order": ["脸"],
                    "features": ["脸"],
                    "independent": True,
                    "backend": "rules",
                    "quality": "standard",
                })
            self.assertEqual(mock_vlm.call_args.args[1], ["脸"])
            self.assertEqual(res["vlm_source"], "clip_vlm")
            self.assertIn("脸", res["valid"])

    def test_universal_grounding_dino_and_florence2_backends(self):
        import numpy as np

        APM = _import("auto_parts_multi")
        PREP = _import("preprocess")

        # Only universal models appear in BACKENDS report (no rules/clothes/birefnet/schp clutter)
        backend_ids = [b["id"] for b in APM.BACKENDS]
        self.assertEqual(backend_ids, ["grounding_dino", "florence2", "sam2"])

        # Chinese -> English open-vocabulary phrase mapping
        self.assertEqual(APM.feature_to_grounding_phrase("蝴蝶结"), "bow ribbon")
        self.assertEqual(APM.feature_to_grounding_phrase("小樱/帽子"), "hat")
        self.assertEqual(APM.feature_to_grounding_phrase("红长剑"), "sword")

        img = np.zeros((128, 128, 3), dtype=np.uint8)
        sam_mask = np.zeros((128, 128), dtype=bool)
        sam_mask[20:80, 30:90] = True

        with patch.object(APM, "grounding_dino_boxes", return_value=[("蝴蝶结", (30, 20, 90, 80))]), patch.object(
            APM, "available", side_effect=lambda bid: bid in ("grounding_dino", "sam2")
        ), patch.object(APM, "sam2_boxes", return_value=[sam_mask]):
            parts, uncovered, used = APM.segment_backend(img, ["蝴蝶结"], "grounding_dino")
            self.assertEqual(used, "grounding_dino")
            self.assertEqual(uncovered, [])
            self.assertIn("蝴蝶结", parts)
            self.assertTrue(bool(parts["蝴蝶结"][50, 60]))

        with patch.object(APM, "florence2_boxes", return_value=[("长剑", (10, 10, 50, 110))]), patch.object(
            APM, "available", side_effect=lambda bid: bid == "florence2"
        ):
            parts_f, uncovered_f, used_f = APM.segment_backend(img, ["长剑"], "florence2")
            self.assertEqual(used_f, "florence2")
            self.assertEqual(uncovered_f, [])
            self.assertTrue(bool(parts_f["长剑"][60, 30]))

        # preprocess.choose prefers grounding_dino -> florence2 in auto mode
        with patch.object(APM, "available", side_effect=lambda bid: bid == "grounding_dino"):
            self.assertEqual(PREP.choose("auto", ["蝴蝶结"], False, True), "grounding_dino")
        with patch.object(APM, "available", side_effect=lambda bid: bid == "florence2"):
            self.assertEqual(PREP.choose("auto", ["蝴蝶结"], False, True), "florence2")

    def test_segment_backend_normalizes_rgba_and_grayscale_inputs(self):
        import numpy as np

        APM = _import("auto_parts_multi")
        seen = []

        def fake_boxes(arr, names, threshold=0.26):
            seen.append(tuple(arr.shape))
            return [("蝴蝶结", (30, 20, 90, 80))]

        with patch.object(APM, "grounding_dino_boxes", side_effect=fake_boxes), patch.object(
            APM, "available", return_value=False
        ):
            parts, uncovered, _used = APM.segment_backend(
                np.zeros((128, 128, 4), dtype=np.uint8), ["蝴蝶结"], "grounding_dino"
            )
            self.assertEqual(seen[-1], (128, 128, 3))
            self.assertIn("蝴蝶结", parts)
            APM.segment_backend(
                np.zeros((128, 128, 1), dtype=np.uint8), ["蝴蝶结"], "grounding_dino"
            )
            self.assertEqual(seen[-1], (128, 128, 3))
            APM.segment_backend(
                np.zeros((128, 128), dtype=np.uint8), ["蝴蝶结"], "grounding_dino"
            )
            self.assertEqual(seen[-1], (128, 128, 3))
            with self.assertRaises(ValueError):
                APM.segment_backend(
                    np.zeros((128, 128, 2), dtype=np.uint8), ["蝴蝶结"], "grounding_dino"
                )

    def test_small_object_crop_refine_and_sam2_points_and_descriptions(self):
        import numpy as np

        APM = _import("auto_parts_multi")
        VMP = _import("vlm_mask_painter")
        PREP = _import("preprocess")

        # 1. Small-object high-res crop-and-refine predicate
        self.assertFalse(APM._should_crop_refine(256, 256, (10, 10, 40, 40)))
        self.assertTrue(APM._should_crop_refine(1024, 1024, (100, 100, 220, 220)))
        self.assertFalse(APM._should_crop_refine(1024, 1024, (50, 50, 800, 800)))

        # 2. _sam2_crop_refine_box crops padded ROI and pastes refined mask back at exact coords
        img_hi = np.zeros((1024, 1024, 3), dtype=np.uint8)
        crop_shapes = []

        def _fake_sam2_boxes(crop_img, boxes):
            crop_shapes.append((crop_img.shape[:2], boxes[0]))
            ch, cw = crop_img.shape[:2]
            m = np.zeros((ch, cw), dtype=bool)
            bx0, by0, bx1, by1 = boxes[0]
            m[by0:by1, bx0:bx1] = True
            return [m]

        with patch.object(APM, "sam2_boxes", side_effect=_fake_sam2_boxes):
            full_mask = APM._sam2_crop_refine_box(img_hi, (200, 300, 320, 420))
        self.assertEqual(full_mask.shape, (1024, 1024))
        self.assertTrue(bool(full_mask[350, 260]))
        self.assertFalse(bool(full_mask[50, 50]))
        # Crop must be much smaller than 1024x1024
        self.assertLess(crop_shapes[0][0][0], 300)
        self.assertLess(crop_shapes[0][0][1], 300)

        # 3. VLM spec formatting includes user description when provided
        spec_list = VMP._format_vlm_specs(["徽章", "脸"], None, {"徽章": "golden star pin"})
        self.assertTrue(any("徽章" in s and "golden star pin" in s for s in spec_list))
        self.assertIn("脸", spec_list)

        # 4. preprocess._parse_descriptions filters to order and clips to 160 chars
        parsed_desc = PREP._parse_descriptions(
            {"descriptions": {"徽章": "  " + "x" * 200, "未知": "ignored"}},
            ["徽章", "脸"],
        )
        self.assertEqual(list(parsed_desc.keys()), ["徽章"])
        self.assertEqual(len(parsed_desc["徽章"]), 160)

        # 5. sam2_points validates non-empty points and calls SAM2 predictor
        with self.assertRaises(ValueError):
            APM.sam2_points(np.zeros((64, 64, 3), dtype=np.uint8), [], [])

    def test_discover_group_features_tiers_and_merging(self):
        from PIL import Image

        APM = _import("auto_parts_multi")
        VMP = _import("vlm_mask_painter")
        imgs = [Image.new("RGB", (256, 256), (120, 140, 160)) for _ in range(6)]

        # Tier 1: Built-in VLM multi-view merge
        vlm_outputs = [
            [
                {"name": "脸", "category": "脸", "description": "green eyes", "confidence": 0.9, "recommended": True},
                {"name": "尾巴", "category": "配饰", "description": "tanuki tail", "confidence": 0.85, "recommended": True},
            ],
            [
                {"name": "尾巴", "category": "配饰", "description": "fluffy brown tanuki tail", "confidence": 0.88, "recommended": True},
                {"name": "服装", "category": "服装", "description": "green kimono", "confidence": 0.91, "recommended": True},
            ],
        ]
        with patch.object(VMP, "get_runtime_vlm_clip", return_value=object()), patch.object(
            VMP, "detect_clip_vlm", return_value=True
        ), patch.object(VMP, "_discover_with_clip_vlm", side_effect=vlm_outputs + [[], []]):
            res = VMP.discover_group_features(imgs, max_features=8)
        self.assertEqual(res["backend"], "vlm_clip")
        self.assertEqual(res["sampled_count"], 4)
        by_name = {f["name"]: f for f in res["features"]}
        self.assertIn("尾巴", by_name)
        self.assertEqual(by_name["尾巴"]["description"], "fluffy brown tanuki tail")
        self.assertEqual(by_name["尾巴"]["views_detected"], 2)

        # Tier 2: GroundingDINO probe when VLM unavailable
        with patch.object(VMP, "get_runtime_vlm_clip", return_value=None), patch.object(
            VMP, "_resolve_external_endpoint", return_value=("", "", "default")
        ), patch.object(APM, "available", side_effect=lambda bid: bid == "grounding_dino"), patch.object(
            APM, "grounding_dino_boxes", return_value=[("脸", (40, 20, 120, 100)), ("尾巴", (10, 120, 110, 220))]
        ):
            res2 = VMP.discover_group_features(imgs[:2], max_features=8)
        self.assertEqual(res2["backend"], "grounding_dino")
        names2 = [f["name"] for f in res2["features"]]
        self.assertEqual(names2, ["脸", "尾巴"])

        # Tier 3: Safe baseline fallback when no model is available
        with patch.object(VMP, "get_runtime_vlm_clip", return_value=None), patch.object(
            VMP, "_resolve_external_endpoint", return_value=("", "", "default")
        ), patch.object(APM, "available", return_value=False):
            res3 = VMP.discover_group_features(imgs[:1], max_features=8)
        self.assertEqual(res3["backend"], "fallback")
        rec_names = [f["name"] for f in res3["features"] if f["recommended"]]
        self.assertEqual(rec_names, ["脸", "头发", "服装"])

        # Per-image discovery analyzes each image separately with bespoke descriptions
        per_boxes = [
            [("脸", (40, 20, 120, 100)), ("服装", (30, 90, 180, 240))],
            [("尾巴", (10, 120, 110, 220)), ("帽子", (50, 10, 140, 80))],
        ]
        with patch.object(VMP, "get_runtime_vlm_clip", return_value=None), patch.object(
            VMP, "_resolve_external_endpoint", return_value=("", "", "default")
        ), patch.object(APM, "available", side_effect=lambda bid: bid == "grounding_dino"), patch.object(
            APM, "grounding_dino_boxes", side_effect=per_boxes
        ):
            res_per = VMP.discover_per_image_features([("front.png", imgs[0]), ("back.png", imgs[1])], max_features=8)
        self.assertEqual(len(res_per["per_image"]), 2)
        front_names = [f["name"] for f in res_per["per_image"][0]["features"]]
        back_names = [f["name"] for f in res_per["per_image"][1]["features"]]
        self.assertEqual(front_names, ["脸", "服装"])
        self.assertEqual(set(back_names), {"帽子", "尾巴"})
        self.assertTrue(all(f["description"] for f in res_per["per_image"][1]["features"]))

        # Multi-model ensemble (GroundingDINO + Florence-2) votes out single-model back-view false face
        with patch.object(VMP, "get_runtime_vlm_clip", return_value=None), patch.object(
            VMP, "_resolve_external_endpoint", return_value=("", "", "default")
        ), patch.object(APM, "available", side_effect=lambda bid: bid in ("grounding_dino", "florence2")), patch.object(
            APM, "grounding_dino_boxes", return_value=[("脸", (60, 20, 120, 80)), ("帽子", (50, 10, 140, 70)), ("尾巴", (10, 120, 110, 220))]
        ), patch.object(
            APM, "florence2_boxes", return_value=[("帽子", (50, 10, 140, 70)), ("尾巴", (10, 120, 110, 220)), ("服装", (30, 80, 180, 230))]
        ):
            res_ens = VMP.discover_per_image_features([("back_view.png", imgs[0])], max_features=8)
        self.assertEqual(res_ens["backend"], "ensemble")
        self.assertIn("GroundingDINO", res_ens["backend_label"])
        self.assertIn("Florence-2", res_ens["backend_label"])
        ens_names = [f["name"] for f in res_ens["per_image"][0]["features"]]
        self.assertNotIn("脸", ens_names)
        self.assertIn("帽子", ens_names)
        self.assertIn("尾巴", ens_names)

        # Whole-word label matching must NOT map 'hairpin' to '头发' ('hair')
        phrases = [("头发", "anime hair"), ("发饰", "hairpin, ribbon, bow ornament"), ("动物耳朵", "animal ears")]
        self.assertEqual(APM._match_label_to_feature("hairpin", phrases), "发饰")
        self.assertEqual(APM._match_label_to_feature("animal ears", phrases), "动物耳朵")
        self.assertEqual(APM._match_label_to_feature("anime hair", phrases), "头发")
        # Overlapping boxes for different feature names (IoU >= 0.72) must be deduplicated
        deduped = APM._dedupe_overlapping_feature_boxes([
            ("动物耳朵", 0.90, (100, 50, 140, 90)),
            ("发饰", 0.70, (101, 51, 139, 89)),
            ("服装", 0.85, (80, 120, 180, 240)),
        ])
        self.assertEqual([n for n, _ in deduped], ["动物耳朵", "服装"])


if __name__ == "__main__":
    unittest.main()
