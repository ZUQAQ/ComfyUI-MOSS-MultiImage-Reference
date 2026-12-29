from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import hashlib
import logging
import math
from pathlib import Path

import torch

from ._snapref.core import adapter as AD, compat, runtime as RT
from .base_layer_offload import layer_streaming_context, release_stage_vram
from .feature_attention import blend_prepared, prepare_groups
from .feature_prepare import prepare_sources
from .preset_io import CharacterPreset, FeatureSource


def file_revision(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=16)
def _file_digest(path: Path, revision: tuple[int, int, int]) -> str:
    with path.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if file_revision(path) != revision:
        raise RuntimeError(f"File changed while reading {path.name}. Retry after the write finishes.")
    return digest


def _fingerprint(path: Path) -> str:
    path = path.resolve(strict=True)
    return _file_digest(path, file_revision(path))


def model_identity(model, adapter_path: Path):
    """Identify the base model, adapter and inference precision.

    Model-weight LoRA patches are expected to be applied upstream (for example by a LoRA loader node),
    so they are deliberately not part of the compatibility signature.
    """
    # ComfyUI's native loader stores the source path for reconstructing its patcher.
    init = getattr(model, "cached_patcher_init", None)
    if not init or not init[1] or not isinstance(init[1][0], (str, Path)):
        raise ValueError("Load MOSS-Image with ComfyUI's native Load Diffusion Model node.")
    base = model.model
    dm = base.diffusion_model
    compat.check_model(dm, RT.model_token(dm))
    adapter = AD.load(str(adapter_path))
    compat.check_adapter_fits(adapter, dm)
    checkpoint_path = Path(init[1][0])
    identity = {
        "checkpoint_sha256": _fingerprint(checkpoint_path),
        "adapter_sha256": _fingerprint(adapter_path),
        "inference_dtype": str(base.get_dtype_inference()),
        "checkpoint_name": checkpoint_path.name,
        "adapter_name": adapter_path.name,
    }
    return dm, adapter, identity


_LEGACY_LORA_WARNED: set[str] = set()
_IDENTITY_METADATA_KEYS = frozenset({"checkpoint_name", "adapter_name", "model_lora"})


def _identity_mismatch_message(field: str, preset_compat: dict[str, str], identity: dict[str, str]) -> str:
    if field == "checkpoint_sha256":
        old_name = preset_compat.get("checkpoint_name", "")
        cur_name = identity.get("checkpoint_name", "")
        if old_name and cur_name:
            detail = f"（预设原底模：{old_name}，当前底模：{cur_name}）"
        elif old_name:
            detail = f"（预设原底模：{old_name}）"
        elif cur_name:
            detail = f"（当前底模：{cur_name}，该预设未记录原底模名）"
        else:
            detail = ""
        return (
            f"当前底模与角色预设不匹配{detail}。"
            "角色预设保存的是原底模的注意力 K/V 缓存，更换底模后无法直接复用；"
            "请切回原底模，或在当前底模下点击「创建角色」重新生成预设。"
        )
    if field == "adapter_sha256":
        old_name = preset_compat.get("adapter_name", "")
        cur_name = identity.get("adapter_name", "")
        if old_name and cur_name:
            detail = f"（预设原适配器：{old_name}，当前适配器：{cur_name}）"
        elif old_name:
            detail = f"（预设原适配器：{old_name}）"
        elif cur_name:
            detail = f"（当前适配器：{cur_name}）"
        else:
            detail = ""
        return f"当前 SnapRef 适配器与角色预设不匹配{detail}。请切回原适配器，或重新创建预设。"
    if field == "inference_dtype":
        old_val = preset_compat.get("inference_dtype", "未知")
        cur_val = identity.get("inference_dtype", "未知")
        return f"当前推理精度与角色预设不匹配（预设：{old_val}，当前：{cur_val}）。请切回原推理精度，或重新创建预设。"
    return f"角色预设与当前模型配置不匹配（{field}）。请切回原底模、适配器与推理精度，或重新创建预设。"


def check_identity(preset: CharacterPreset, identity: dict[str, str]):
    for field in sorted(identity):
        if field in _IDENTITY_METADATA_KEYS:
            continue
        if preset.compatibility.get(field) != identity.get(field):
            raise ValueError(_identity_mismatch_message(field, preset.compatibility, identity))
    legacy = preset.compatibility.get("model_lora")
    if legacy and legacy not in _LEGACY_LORA_WARNED:
        _LEGACY_LORA_WARNED.add(legacy)
        logging.warning(
            "Preset was baked with the in-node LoRA patch %s. LoRA is no longer part of the compatibility "
            "signature, so keep the upstream LoRA chain identical to reproduce that preset's look.", legacy)


def _image_layout(image):
    selections = image.selections
    keep = torch.cat([indices for _, _, indices in selections]).unique(sorted=True)
    return keep, selections


@torch.no_grad()
def bake(model, vae, adapter_path: Path, sources, token_budget: int) -> CharacterPreset:
    return bake_prepared(model, vae, prepare_sources(sources), token_budget, model_identity(model, adapter_path))


@torch.no_grad()
def bake_prepared(model, vae, prepared, token_budget: int, verified_model, *, low_vram_model: bool = False) -> CharacterPreset:
    import comfy.model_management as mm

    layouts = [_image_layout(image) for image in prepared]
    total = sum(keep.numel() for keep, _ in layouts)
    if total > token_budget:
        raise ValueError(
            f"参考图合计需要 {total} tokens，但「预设总 token 预算」只有 {token_budget}。"
            f"把该参数改成 {total} 以上（例如 {((total + 2047) // 2048) * 2048}），"
            "或减少参考图 / 缩小选区、改用局部特写遮罩后再试。"
        )
    dm, adapter, identity = verified_model
    dtype = model.model.get_dtype_inference()
    out = torch.empty((1, adapter.layers, 2, total, adapter.dim), dtype=dtype, device="cpu")
    RT.STORE.clear()
    RT.install(dm)
    outputs = []
    offset = 0
    if low_vram_model:
        # 8 GB stage isolation: encode all reference latents with VAE first, unload VAE,
        # then stream MOSS blocks + SnapRef adapter layer-by-layer.
        encoded_latents = []
        for image in prepared:
            latent = model.model.process_latent_in(vae.encode(image.pixels[..., :3])).detach().to("cpu")
            grid = (image.pixels.shape[1] // 16, image.pixels.shape[2] // 16)
            if latent.shape != (1, dm.latent_channels, *grid):
                raise ValueError("Connect the FLUX.2 VAE matched to MOSS-Image.")
            encoded_latents.append(latent)
        release_stage_vram(unload_models=True, collect_ram=True)
        with layer_streaming_context(model, enabled=True) as (streamed, _stats):
            dm_stream = streamed.model.diffusion_model
            RT.install(dm_stream)
            mm.load_models_gpu([streamed])
            for latent, (keep, selections) in zip(encoded_latents, layouts):
                end = offset + keep.numel()
                reader = RT.Reader(adapter, [RT.Reference(latent, keep)])
                cache = reader.encode(dm_stream, torch.device(streamed.load_device), dtype, stream_adapter=True)
                out[:, :, :, offset:end].copy_(cache.kv)
                del cache
                for name, weight, indices in selections:
                    outputs.append(FeatureSource(name, torch.searchsorted(keep, indices) + offset, weight))
                offset = end
                release_stage_vram(unload_models=False, collect_ram=True)
        release_stage_vram(unload_models=True, collect_ram=True)
        return CharacterPreset(out, tuple(outputs), identity)

    # The VAE can change which models are resident. Reload the MOSS model after each encode.
    for image, (keep, selections) in zip(prepared, layouts):
        latent = model.model.process_latent_in(vae.encode(image.pixels[..., :3]))
        grid = (image.pixels.shape[1] // 16, image.pixels.shape[2] // 16)
        if latent.shape != (1, dm.latent_channels, *grid):
            raise ValueError("Connect the FLUX.2 VAE matched to MOSS-Image.")
        mm.load_models_gpu([model])
        end = offset + keep.numel()
        reader = RT.Reader(adapter, [RT.Reference(latent, keep)])
        cache = reader.encode(dm, torch.device(model.load_device), dtype)
        out[:, :, :, offset:end].copy_(cache.kv)
        del cache
        for name, weight, indices in selections:
            outputs.append(FeatureSource(name, torch.searchsorted(keep, indices) + offset, weight))
        offset = end
    return CharacterPreset(out, tuple(outputs), identity)


def compile_groups(preset: CharacterPreset, controls, mode: str):
    by_name = defaultdict(list)
    for source in preset.sources:
        by_name[source.name].append(source)
    options = {control.name: control for control in controls}
    unknown = sorted(options.keys() - by_name.keys())
    if unknown:
        raise ValueError(f"Unknown feature names: {', '.join(unknown)}. Preset groups: {', '.join(by_name)}")
    if mode == "joint":
        if controls:
            raise ValueError("Joint comparison mode uses all sources together. Use grouped mode for controls.")
        indices = torch.cat([s.indices for s in preset.sources]).unique(sorted=True)
        return ((indices, None, 1.0, None),)

    token_counts = getattr(preset, "token_counts", None)
    groups = []
    for name, sources in by_name.items():
        control = options.get(name)
        strength, mask = (control.strength, control.mask) if control is not None else (1.0, None)
        if strength == 0:
            continue
        indices = torch.cat([source.indices for source in sources])
        # Normalize each source's prior by its token count. Duplicate locations share one entry.
        # Merged tokens carry their cluster multiplicity in token_counts so attention mass stays preserved.
        masses = []
        for source in sources:
            if token_counts is not None:
                counts = token_counts.index_select(0, source.indices).to(dtype=torch.float64).clamp_min(1e-6)
                masses.append(counts * (source.weight / float(counts.sum().item())))
            else:
                masses.append(
                    torch.full((source.indices.numel(),), source.weight / source.indices.numel(), dtype=torch.float64)
                )
        masses = torch.cat(masses)
        unique, positions = indices.unique(sorted=True, return_inverse=True)
        mass = torch.zeros(unique.numel(), dtype=masses.dtype).scatter_add_(0, positions, masses)
        bias = None if bool((mass == mass[0]).all()) else (mass / mass.max()).log().float()
        groups.append((unique, bias, strength, mask))
    return tuple(groups)


class _GroupRun(RT._Run):
    __slots__ = ("groups", "isolation", "_iso_step_active", "_step_mask_cache")

    def __init__(self, ops, cache, draw, lam, hw, uncond_scale, groups, isolation=None, timestep=None):
        super().__init__(ops, cache, draw, lam, None, hw[0] * hw[1], uncond_scale)
        self.groups = groups
        self.isolation = isolation
        self._iso_step_active = bool(isolation is not None and isolation.is_active_step(timestep))
        self._step_mask_cache = {}

    def read(self, q, k, v, layer):
        return blend_prepared(q, k, v, self.lam[layer], self.groups)

    def attn_mask_for(self, layer, q_len: int, k_len: int, base_mask, device, dtype):
        if not self._iso_step_active or self.isolation is None or not self.isolation.is_active_layer(layer):
            return base_mask
        cache_key = (q_len, k_len, id(base_mask), str(device), dtype)
        if cache_key not in self._step_mask_cache:
            self._step_mask_cache[cache_key] = self.isolation.build_step_mask(
                self.hw, q_len, k_len, base_mask=base_mask, device=device, dtype=dtype
            )
        return self._step_mask_cache[cache_key]


KV_AUTO = "自动"
KV_STREAM = "逐层加载（低显存）"
KV_RESIDENT = "显存常驻（较快）"
KV_MODES = [KV_AUTO, KV_STREAM, KV_RESIDENT]
KV_STREAM_THRESHOLD = 1024 ** 3
MEMORY_AUTO = "自动"
MEMORY_LOW_VRAM = "低显存"
MEMORY_LOW_RAM = "低内存"
MEMORY_BOTH = "低显存+低内存"
MEMORY_8G_LAYER = "8G 按层载入（底模逐层）"
MEMORY_MODES = [MEMORY_AUTO, MEMORY_LOW_VRAM, MEMORY_LOW_RAM, MEMORY_BOTH, MEMORY_8G_LAYER]


class PresetReader(RT.Reader):
    def __init__(self, model, adapter, preset, revision, groups, strength, fidelity,
                 allow_native_reference=False, kv_mode=KV_AUTO, stream_adapter=False,
                 group_names=None, regional_isolation=None):
        super().__init__(adapter, (), strength=strength, uncond_scale=1.0 - fidelity, base_model=model.model)
        self.preset = preset
        self.revision = revision
        self.groups = groups
        self.group_names = tuple(group_names) if group_names is not None else None
        self.regional_isolation = regional_isolation
        self.allow_native_reference = allow_native_reference
        self.stream_adapter = bool(stream_adapter)
        self.model_patches_uuid = model.patches_uuid
        self.visible_tokens = torch.cat([group[0] for group in groups]).unique(sorted=True)
        self.kv_layer_bytes = int(2 * self.visible_tokens.numel() * preset.kv.shape[-1] * preset.kv.element_size())
        self.kv_total_bytes = self.kv_layer_bytes * preset.kv.shape[1]
        self.stream_kv = kv_mode == KV_STREAM or (kv_mode == KV_AUTO and self.kv_total_bytes >= KV_STREAM_THRESHOLD)
        self.streaming_active = False
        self.groups = tuple(
            (torch.searchsorted(self.visible_tokens, indices), bias, gain, mask)
            for indices, bias, gain, mask in groups
        )
        self._prepared_key = None
        self._prepared_groups = ()

    @property
    def active(self) -> bool:
        return self.strength > 0

    def cache_for(self, dm, x, transformer_options=None):
        current = self._weights_uuid()
        if current is not None and current != self.model_patches_uuid:
            raise RuntimeError("Model weights changed after loading the character preset.")
        if str(x.dtype) != self.preset.compatibility["inference_dtype"]:
            raise RuntimeError("Sampling precision differs from the character preset. Bake it at this precision.")
        if self.adapter.token != self.revision[1]:
            raise RuntimeError("The adapter file changed after loading the character preset.")
        stored = self.preset.kv
        indices = None if self.visible_tokens.numel() == stored.shape[3] else self.visible_tokens
        heads = dm.layers[0].num_heads
        axes = tuple(getattr(dm, "rope_axes_dim", ()) or [stored.shape[-1] // heads // 4] * 4)
        self.streaming_active = self.stream_kv and x.device.type != "cpu"
        if self.streaming_active:
            RT.STORE.clear()
            return RT.LayerReferenceCache(stored, indices, heads, axes, x.device, x.dtype)
        key = (self.revision, tuple(self.visible_tokens.tolist()), RT.model_token(dm), str(x.device), x.dtype)
        cache = RT.STORE.get(key)
        if cache is None:
            RT.STORE.clear()
            if indices is not None:
                stored = stored.index_select(3, indices)
            # RefCache rotates its copy in place, including when running on CPU.
            kv = stored.to(device=x.device, dtype=x.dtype, copy=True)
            cache = RT.RefCache(kv, (kv.shape[3],), heads, axes)
            RT.STORE.put(key, cache)
        return cache

    def make_run(self, cache, draw, x, timestep=None):
        hw = tuple(x.shape[-2:])
        key = (hw, x.device, x.dtype)
        if self._prepared_key != key:
            self._prepared_groups = prepare_groups(
                self.groups, hw, x.device, x.dtype, names=self.group_names
            )
            self._prepared_key = key
        return _GroupRun(
            self._get_ops(), cache, draw, self._lam_on(x.device), hw,
            self.uncond_scale, self._prepared_groups,
            isolation=self.regional_isolation, timestep=timestep,
        )


def validate_controls(strength: float, fidelity: float):
    if not math.isfinite(strength) or not 0 <= strength <= 2:
        raise ValueError("Strength must be between 0 and 2.")
    if not math.isfinite(fidelity) or not 0 <= fidelity <= 1:
        raise ValueError("Fidelity must be between 0 and 1.")
