"""Offline near-lossless KV distillation / compression for MOSS feature files.

Supported modes:
- ``fp8_e4m3``: K per-channel + V per-head-group FP8 E4M3 (~2.0x smaller, virtually lossless)
- ``hadamard_int4``: Hybrid-precision Walsh-Hadamard rotation + group-128 asymmetric INT4
  with FP8 on sensitive first/last 2 layers (~3.4x smaller, near-lossless)
- ``prune_int4``: Conservative intra-feature redundant token merging (cos >= 0.96 with
  log-count attention mass compensation) + hadamard_int4 (~4x-6x on multi-image features)

Operational reversibility:
Mathematically, FP8/INT4 quantization and token merging are lossy and cannot
bit-exact reconstruct the original bf16 tensor. To make distillation safely
reversible in practice, ``distill_feature_file`` optionally keeps a backup copy
at ``<file>.orig`` so users can visually compare, re-distill from the pristine
original without compounding error, restore the original, or delete the backup
to reclaim disk space.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .preset_io import (
    CharacterPreset,
    FeatureSource,
    KV_KEY,
    KV_SHAPE_TAIL,
    SCHEMA,
    SCHEMA_COMPRESSED,
    SOURCE_KEY_PREFIX,
    TOKEN_COUNTS_KEY,
    load_preset,
)

DISTILL_NONE = "none"
DISTILL_FP8 = "fp8_e4m3"
DISTILL_HADAMARD_INT4 = "hadamard_int4"
DISTILL_PRUNE_INT4 = "prune_int4"
DISTILL_MODES = (DISTILL_FP8, DISTILL_HADAMARD_INT4, DISTILL_PRUNE_INT4)

DISTILL_LABELS = {
    DISTILL_NONE: "未压缩 (BF16)",
    DISTILL_FP8: "标准无损 · FP8 E4M3",
    DISTILL_HADAMARD_INT4: "高效无损 · Hadamard-INT4",
    DISTILL_PRUNE_INT4: "极限压缩 · 冗余合并+INT4",
}

_FP8_MAX = 448.0
_GROUP_SIZE = 128
_SENSITIVE_LAYERS = (0, 1, 40, 41)
_DEFAULT_MERGE_THRESHOLD = 0.96


def backup_path(path: str | Path) -> Path:
    target = Path(path)
    return target.with_name(target.name + ".orig")


def has_backup(path: str | Path) -> bool:
    return backup_path(path).is_file()


@lru_cache(maxsize=4)
def hadamard_matrix(size: int = _GROUP_SIZE) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard matrix (H @ H.T == I, H == H.T)."""
    if size <= 0 or (size & (size - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {size}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / (size ** 0.5)).contiguous()


def _quantize_fp8_layers(kv: torch.Tensor) -> dict[str, torch.Tensor]:
    """Quantize (1, L, 2, R, D) tensor to FP8 E4M3 with K per-channel & V per-group scales."""
    _, layers, _, tokens, dim = kv.shape
    groups = dim // _GROUP_SIZE

    k = kv[:, :, 0].float()  # (1, L, R, D)
    k_scale = k.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / _FP8_MAX  # (1, L, 1, D)
    k_q = (k / k_scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)

    v = kv[:, :, 1].float().view(1, layers, tokens, groups, _GROUP_SIZE)
    v_scale = v.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / _FP8_MAX  # (1, L, R, G, 1)
    v_q = (v / v_scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).view(1, layers, tokens, dim)

    return {
        "kv_k_fp8": k_q.contiguous(),
        "kv_k_scale": k_scale.to(torch.float16).contiguous(),
        "kv_v_fp8": v_q.contiguous(),
        "kv_v_scale": v_scale.squeeze(-1).to(torch.float16).contiguous(),
    }


def dequantize_fp8_layer(k_q: torch.Tensor, k_scale: torch.Tensor,
                         v_q: torch.Tensor, v_scale: torch.Tensor,
                         dtype: torch.dtype) -> torch.Tensor:
    """Dequantize one layer: k_q/v_q are (1, R, D) -> returns (1, 2, R, D) in dtype."""
    tokens, dim = k_q.shape[1], k_q.shape[2]
    groups = dim // _GROUP_SIZE
    k = k_q.float() * k_scale.float()
    v = (v_q.float().view(1, tokens, groups, _GROUP_SIZE) * v_scale.float().unsqueeze(-1)).view(1, tokens, dim)
    return torch.stack((k, v), dim=1).to(dtype=dtype)


def _quantize_hadamard_int4_layers(kv: torch.Tensor) -> dict[str, torch.Tensor]:
    """Quantize (1, L_mid, 2, R, D) via Walsh-Hadamard rotation + group-128 asymmetric INT4."""
    _, layers, _, tokens, dim = kv.shape
    groups = dim // _GROUP_SIZE
    h = hadamard_matrix(_GROUP_SIZE)

    x = kv.float().view(1, layers, 2, tokens, groups, _GROUP_SIZE)
    rot = torch.matmul(x, h)  # exact orthogonal rotation per 128-dim block
    lo = rot.amin(dim=-1, keepdim=True)
    hi = rot.amax(dim=-1, keepdim=True)
    scale = (hi - lo).clamp_min(1e-8) / 15.0
    q = torch.round((rot - lo) / scale).clamp(0.0, 15.0).to(torch.uint8)
    q = q.view(1, layers, 2, tokens, dim)
    packed = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)
    return {
        "kv_mid_q4": packed.contiguous(),
        "kv_mid_scale": scale.squeeze(-1).to(torch.float16).contiguous(),
        "kv_mid_zero": lo.squeeze(-1).to(torch.float16).contiguous(),
    }


_HADAMARD_DEVICE_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _hadamard_on(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (size, str(device), dtype)
    cached = _HADAMARD_DEVICE_CACHE.get(key)
    if cached is None:
        cached = hadamard_matrix(size).to(device=device, dtype=dtype).contiguous()
        _HADAMARD_DEVICE_CACHE[key] = cached
    return cached


def dequantize_hadamard_int4_layer(packed: torch.Tensor, scale: torch.Tensor,
                                   zero: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize one mid layer: packed (1, 2, R, D//2) -> (1, 2, R, D) in dtype."""
    tokens = packed.shape[2]
    dim = packed.shape[3] * 2
    groups = dim // _GROUP_SIZE
    compute_dtype = dtype if (packed.device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)) else torch.float32
    h = _hadamard_on(_GROUP_SIZE, packed.device, compute_dtype)

    lo_nib = packed & 0x0F
    hi_nib = (packed >> 4) & 0x0F
    unpacked = torch.stack((lo_nib, hi_nib), dim=-1).to(compute_dtype).view(1, 2, tokens, groups, _GROUP_SIZE)
    rot = unpacked * scale.to(compute_dtype).unsqueeze(-1) + zero.to(compute_dtype).unsqueeze(-1)
    restored = torch.matmul(rot, h).view(1, 2, tokens, dim)
    return restored if restored.dtype == dtype else restored.to(dtype=dtype)


def merge_redundant_tokens(
    preset: CharacterPreset,
    threshold: float = _DEFAULT_MERGE_THRESHOLD,
    min_tokens: int = 32,
) -> CharacterPreset:
    """Conservatively merge near-duplicate tokens within the same feature.

    Only merges tokens belonging to the exact same feature set whose normalized
    multi-layer K and V signatures both have cosine similarity >= ``threshold``
    (dual K/V gate to preserve fine details). Merged cluster sizes are recorded
    in ``token_counts`` so ``compile_groups`` compensates attention logits by
    ``log(count)``.
    """
    kv = preset.kv if isinstance(preset.kv, torch.Tensor) else preset.kv.to(device="cpu")
    r = int(kv.shape[3])
    if r < min_tokens or threshold >= 1.0:
        return preset

    base_counts = (
        preset.token_counts.float().clone()
        if preset.token_counts is not None
        else torch.ones(r, dtype=torch.float32)
    )

    # Partition tokens by the exact tuple of source indices referencing them so
    # merging never crosses feature/source ownership boundaries.
    owners: list[list[int]] = [[] for _ in range(r)]
    for src_idx, src in enumerate(preset.sources):
        for tok in src.indices.tolist():
            owners[tok].append(src_idx)

    buckets: dict[tuple[int, ...], list[int]] = {}
    for tok, src_list in enumerate(owners):
        buckets.setdefault(tuple(src_list), []).append(tok)

    # Separate K and V compact multi-layer signatures across 8 evenly spaced layers.
    sample_layers = sorted(set(int(round(i * (kv.shape[1] - 1) / 7)) for i in range(8)))
    sig_k_parts = []
    sig_v_parts = []
    for layer in sample_layers:
        slice_kv = kv[0, layer].float()  # (2, R, D)
        # Pool 3072 -> 192 (factor 16) for fast, stable cosine similarity.
        pooled = slice_kv.view(2, r, 192, 16).mean(dim=-1)
        sig_k_parts.append(pooled[0])
        sig_v_parts.append(pooled[1])
    sig_k = F.normalize(torch.cat(sig_k_parts, dim=-1), dim=-1)  # (R, 8*192)
    sig_v = F.normalize(torch.cat(sig_v_parts, dim=-1), dim=-1)  # (R, 8*192)

    clusters: list[list[int]] = []
    old_to_new = torch.empty(r, dtype=torch.int64)

    for _owner_key, bucket in buckets.items():
        if len(bucket) <= 1:
            for tok in bucket:
                old_to_new[tok] = len(clusters)
                clusters.append([tok])
            continue
        bucket_t = torch.tensor(bucket, dtype=torch.int64)
        bk = sig_k.index_select(0, bucket_t)
        bv = sig_v.index_select(0, bucket_t)
        assigned = [False] * len(bucket)
        # Greedy leader clustering with dual K/V cosine threshold.
        for i in range(len(bucket)):
            if assigned[i]:
                continue
            assigned[i] = True
            member_positions = [i]
            if i + 1 < len(bucket):
                sims_k = torch.mv(bk[i + 1:], bk[i])
                sims_v = torch.mv(bv[i + 1:], bv[i])
                matches = torch.nonzero((sims_k >= threshold) & (sims_v >= threshold), as_tuple=False).flatten().tolist()
                for offset in matches:
                    j = i + 1 + offset
                    if not assigned[j]:
                        assigned[j] = True
                        member_positions.append(j)
            cluster_id = len(clusters)
            members = [bucket[pos] for pos in member_positions]
            for tok in members:
                old_to_new[tok] = cluster_id
            clusters.append(members)

    new_r = len(clusters)
    if new_r == r:
        return preset

    # Vectorized weighted cluster accumulation via index_add_ (avoids per-cluster Python loops).
    new_counts = torch.zeros(new_r, dtype=torch.float32)
    new_counts.index_add_(0, old_to_new, base_counts)
    inv_counts = (base_counts / new_counts.index_select(0, old_to_new)).view(1, 1, 1, r, 1)
    weighted_kv = kv.float() * inv_counts
    accum = torch.zeros((1, kv.shape[1], 2, new_r, kv.shape[4]), dtype=torch.float32, device="cpu")
    accum.index_add_(3, old_to_new, weighted_kv)
    new_kv = accum.to(kv.dtype)

    new_sources = []
    for src in preset.sources:
        mapped = old_to_new.index_select(0, src.indices).unique(sorted=True)
        new_sources.append(replace(src, indices=mapped))

    return CharacterPreset(
        kv=new_kv,
        sources=tuple(new_sources),
        compatibility=dict(preset.compatibility),
        token_counts=new_counts,
    )


def save_compressed_preset(
    path: str | Path,
    preset: CharacterPreset,
    mode: str,
    *,
    original_tokens: int | None = None,
    original_bytes: int | None = None,
) -> dict[str, Any]:
    """Save a CharacterPreset in compressed schema v2 (.safetensors)."""
    if mode not in DISTILL_MODES:
        raise ValueError(f"Unsupported distill mode {mode!r}; expected one of {DISTILL_MODES}")

    working = preset
    orig_kv = working.kv if isinstance(working.kv, torch.Tensor) else working.kv.to(device="cpu")
    orig_r = original_tokens if original_tokens is not None else int(orig_kv.shape[3])
    orig_dtype_name = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}.get(orig_kv.dtype, "BF16")
    orig_kv_bytes = int(orig_kv.numel() * orig_kv.element_size())

    if mode == DISTILL_PRUNE_INT4:
        working = merge_redundant_tokens(CharacterPreset(orig_kv, working.sources, working.compatibility, working.token_counts))
        kv = working.kv
    else:
        kv = orig_kv

    tensors: dict[str, torch.Tensor] = {}
    sensitive = list(_SENSITIVE_LAYERS)
    if mode == DISTILL_FP8:
        tensors.update(_quantize_fp8_layers(kv))
        codec_meta = {
            "mode": mode,
            "dtype": orig_dtype_name,
            "group_size": _GROUP_SIZE,
            "tokens": int(kv.shape[3]),
            "original_tokens": int(orig_r),
            "original_kv_bytes": int(original_bytes if original_bytes is not None else orig_kv_bytes),
        }
    else:
        mid_layers = [i for i in range(KV_SHAPE_TAIL[0]) if i not in sensitive]
        hi_kv = kv.index_select(1, torch.tensor(sensitive, dtype=torch.int64))
        mid_kv = kv.index_select(1, torch.tensor(mid_layers, dtype=torch.int64))
        hi_tensors = _quantize_fp8_layers(hi_kv)
        tensors["kv_hi_k_fp8"] = hi_tensors["kv_k_fp8"]
        tensors["kv_hi_k_scale"] = hi_tensors["kv_k_scale"]
        tensors["kv_hi_v_fp8"] = hi_tensors["kv_v_fp8"]
        tensors["kv_hi_v_scale"] = hi_tensors["kv_v_scale"]
        tensors.update(_quantize_hadamard_int4_layers(mid_kv))
        codec_meta = {
            "mode": mode,
            "dtype": orig_dtype_name,
            "group_size": _GROUP_SIZE,
            "sensitive_layers": sensitive,
            "mid_layers": mid_layers,
            "tokens": int(kv.shape[3]),
            "original_tokens": int(orig_r),
            "original_kv_bytes": int(original_bytes if original_bytes is not None else orig_kv_bytes),
        }

    if working.token_counts is not None:
        tensors[TOKEN_COUNTS_KEY] = working.token_counts.to(torch.float32).contiguous()

    manifest_sources: list[dict[str, Any]] = []
    for i, src in enumerate(working.sources):
        tensors[f"{SOURCE_KEY_PREFIX}{i}"] = src.indices.to(torch.int64).clone()
        entry: dict[str, Any] = {"name": src.name, "weight": float(src.weight)}
        if src.source_id is not None:
            entry["id"] = src.source_id
        manifest_sources.append(entry)

    manifest = {
        "sources": manifest_sources,
        "compatibility": dict(working.compatibility),
        "compression": codec_meta,
    }
    metadata = {"schema": SCHEMA_COMPRESSED, "manifest": json.dumps(manifest, ensure_ascii=False)}

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = -1
    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        fd = -1
        save_file(tensors, tmp_name, metadata=metadata)
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass

    new_bytes = target.stat().st_size
    return {
        "mode": mode,
        "tokens": int(kv.shape[3]),
        "original_tokens": int(orig_r),
        "storage_bytes": int(new_bytes),
        "original_bytes": int(original_bytes if original_bytes is not None else orig_kv_bytes),
    }


def _file_schema(path: Path) -> tuple[str, dict[str, Any]]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        schema = meta.get("schema", "")
        manifest = json.loads(meta.get("manifest", "{}")) if meta.get("manifest") else {}
        return schema, manifest


def distill_feature_file(
    path: str | Path,
    mode: str = DISTILL_FP8,
    *,
    keep_backup: bool = True,
) -> dict[str, Any]:
    """Compress a single feature .safetensors file in place.

    If a pristine backup (``<file>.orig``) already exists, re-distills from that
    backup so changing modes never compounds quantization error.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"特征文件不存在：{target.name}")
    if mode not in DISTILL_MODES:
        raise ValueError(f"不支持的蒸馏模式：{mode}")

    bak = backup_path(target)
    if bak.is_file():
        source_path = bak
        original_bytes = bak.stat().st_size
    else:
        schema, manifest = _file_schema(target)
        source_path = target
        if schema == SCHEMA:
            original_bytes = target.stat().st_size
            if keep_backup:
                tmp_bak = target.with_name(f".{target.name}.bak.tmp")
                shutil.copy2(target, tmp_bak)
                os.replace(tmp_bak, bak)
        else:
            comp = manifest.get("compression") or {}
            original_bytes = int(comp.get("original_kv_bytes") or target.stat().st_size)

    preset = load_preset(source_path, lazy=False)
    orig_tokens = int(preset.kv.shape[3])
    report = save_compressed_preset(
        target,
        preset,
        mode,
        original_tokens=orig_tokens,
        original_bytes=original_bytes,
    )
    report["has_backup"] = bak.is_file()
    report["backup_bytes"] = bak.stat().st_size if bak.is_file() else 0
    report["ratio"] = round(report["original_bytes"] / max(1, report["storage_bytes"]), 2)
    return report


def restore_feature_backup(path: str | Path) -> dict[str, Any]:
    """Restore a distilled feature file from its ``.orig`` backup."""
    target = Path(path)
    bak = backup_path(target)
    if not bak.is_file():
        raise FileNotFoundError("该特征没有原始备份，无法还原。")
    os.replace(bak, target)
    return {
        "restored": True,
        "storage_bytes": target.stat().st_size,
        "has_backup": False,
    }


def delete_feature_backup(path: str | Path) -> dict[str, Any]:
    """Delete the ``.orig`` backup to reclaim disk space."""
    target = Path(path)
    bak = backup_path(target)
    freed = 0
    if bak.is_file():
        freed = bak.stat().st_size
        bak.unlink()
    return {
        "deleted_backup": freed > 0,
        "freed_bytes": freed,
        "has_backup": False,
    }
