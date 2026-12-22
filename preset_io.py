from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCHEMA = "moss-character-preset/1"
KV_KEY = "kv"
SOURCE_KEY_PREFIX = "source."
KV_SHAPE_TAIL = (42, 2, 3072)
KV_DIM = 5
KV_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DTYPE_BY_NAME = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class DiskKV:
    """A validated preset KV tensor read layer-by-layer from disk.

    Normal generation needs metadata and (optionally) one layer at a time, never
    the whole CPU tensor.  Keeping this wrapper avoids materializing the full
    preset in RAM merely to stream it to the GPU.
    """

    is_disk_backed = True

    def __init__(self, path: str | Path, shape: tuple[int, ...], dtype: torch.dtype):
        self.path = Path(path)
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = torch.device("cpu")

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def __getitem__(self, key: Any) -> torch.Tensor:
        if (isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None)
                and isinstance(key[1], int)):
            layer = key[1] if key[1] >= 0 else self.shape[1] + key[1]
            if not 0 <= layer < self.shape[1]:
                raise IndexError(f"kv layer {key[1]} out of range [0,{self.shape[1]})")
            with safe_open(str(self.path), framework="pt", device="cpu") as handle:
                return handle.get_slice(KV_KEY)[:, layer]
        raise TypeError("DiskKV only supports kv[:, layer] indexing")

    def _full(self) -> torch.Tensor:
        with safe_open(str(self.path), framework="pt", device="cpu") as handle:
            return handle.get_tensor(KV_KEY)

    def index_select(self, dim: int, indices: torch.Tensor) -> torch.Tensor:
        return self._full().index_select(dim, indices)

    def to(self, device: Any = None, dtype: torch.dtype | None = None,
           copy: bool = False) -> torch.Tensor:
        return self._full().to(device=device, dtype=dtype, copy=copy)


@dataclass(frozen=True)
class FeatureSource:
    name: str
    indices: torch.Tensor
    weight: float
    source_id: str | None = None


@dataclass(frozen=True)
class CharacterPreset:
    kv: torch.Tensor | DiskKV
    sources: tuple[FeatureSource, ...]
    compatibility: dict[str, str]


def _validate_kv(kv: Any) -> None:
    if not isinstance(kv, torch.Tensor):
        raise ValueError("kv must be a torch.Tensor")
    if kv.dim() != KV_DIM:
        raise ValueError(f"kv must have {KV_DIM} dims, got {kv.dim()}")
    if kv.dtype not in KV_DTYPES:
        raise ValueError(f"kv dtype must be bf16/fp16/fp32, got {kv.dtype}")
    if kv.device.type != "cpu":
        raise ValueError(f"kv must be on CPU, got device {kv.device}")
    shape = tuple(kv.shape)
    if shape[0] != 1:
        raise ValueError(f"kv dim0 must be 1, got {shape[0]}")
    if shape[1] != KV_SHAPE_TAIL[0] or shape[2] != KV_SHAPE_TAIL[1]:
        raise ValueError(f"kv shape must be (1,42,2,R,3072), got {shape}")
    if shape[4] != KV_SHAPE_TAIL[2]:
        raise ValueError(f"kv last dim must be {KV_SHAPE_TAIL[2]}, got {shape[4]}")
    if shape[3] <= 0:
        raise ValueError(f"kv R must be > 0, got {shape[3]}")


def _validate_indices(indices: Any, r: int) -> None:
    if not isinstance(indices, torch.Tensor):
        raise ValueError("source indices must be a torch.Tensor")
    if indices.device.type != "cpu":
        raise ValueError(f"source indices must be on CPU, got device {indices.device}")
    if indices.dtype != torch.int64:
        raise ValueError(f"source indices dtype must be int64, got {indices.dtype}")
    if indices.dim() != 1:
        raise ValueError(f"source indices must be 1-D, got {indices.dim()} dims")
    n = int(indices.numel())
    if n < 1:
        raise ValueError("source indices must contain at least one element")
    if n > 1:
        prev = indices[:-1]
        nxt = indices[1:]
        if not bool(torch.all(nxt > prev)):
            raise ValueError("source indices must be strictly ascending and unique")
    lo = int(indices.min().item())
    hi = int(indices.max().item())
    if lo < 0 or hi >= r:
        raise ValueError(f"source indices out of range [0,{r}), got [{lo},{hi}]")


def _validate_source(src: Any, r: int) -> None:
    if not isinstance(src, FeatureSource):
        raise ValueError("sources must contain FeatureSource instances")
    if not isinstance(src.name, str) or src.name == "":
        raise ValueError("source name must be a non-empty string")
    weight = src.weight
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError("source weight must be a real number")
    w = float(weight)
    if not math.isfinite(w):
        raise ValueError("source weight must be finite")
    if not (w > 0.0):
        raise ValueError("source weight must be > 0")
    if src.source_id is not None and (
        not isinstance(src.source_id, str) or len(src.source_id) != 64
        or any(ch not in "0123456789abcdef" for ch in src.source_id)
    ):
        raise ValueError("source id must be a SHA-256 hex digest")
    _validate_indices(src.indices, r)


def _validate_compatibility(compat: Any) -> dict[str, str]:
    if not isinstance(compat, dict):
        raise ValueError("compatibility must be a dict[str, str]")
    if len(compat) == 0:
        raise ValueError("compatibility must be non-empty")
    out: dict[str, str] = {}
    for k, v in compat.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError("compatibility keys and values must be strings")
        out[k] = v
    return out


def _validate_preset(preset: Any) -> tuple[torch.Tensor, tuple[FeatureSource, ...], dict[str, str]]:
    if not isinstance(preset, CharacterPreset):
        raise ValueError("preset must be a CharacterPreset")
    _validate_kv(preset.kv)
    r = int(preset.kv.shape[3])
    sources = preset.sources
    if not isinstance(sources, tuple):
        raise ValueError("sources must be a tuple")
    if len(sources) == 0:
        raise ValueError("sources must be non-empty")
    for src in sources:
        _validate_source(src, r)
    compat = _validate_compatibility(preset.compatibility)
    return preset.kv, sources, compat


def save_preset(path: str | Path, preset: CharacterPreset) -> None:
    kv, sources, compat = _validate_preset(preset)

    tensors: dict[str, torch.Tensor] = {KV_KEY: kv.contiguous()}
    manifest_sources: list[dict[str, Any]] = []
    for i, src in enumerate(sources):
        tensors[f"{SOURCE_KEY_PREFIX}{i}"] = src.indices.clone()
        entry = {"name": src.name, "weight": float(src.weight)}
        if src.source_id is not None:
            entry["id"] = src.source_id
        manifest_sources.append(entry)

    manifest = {"sources": manifest_sources, "compatibility": dict(compat)}
    metadata = {"schema": SCHEMA, "manifest": json.dumps(manifest, ensure_ascii=False)}

    target = Path(path)
    directory = target.parent
    fd = -1
    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(directory)
        )
        os.close(fd)
        fd = -1
        save_file(tensors, tmp_name, metadata=metadata)
        os.replace(tmp_name, target)
        tmp_name = None
    except OSError:
        raise
    except Exception as exc:
        raise OSError(f"failed to save preset to {target}: {exc}") from exc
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


def _parse_manifest(raw: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if not isinstance(raw, str):
        raise ValueError("metadata 'manifest' must be a string")
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"metadata 'manifest' is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    sources = manifest.get("sources")
    compat = manifest.get("compatibility")
    if not isinstance(sources, list):
        raise ValueError("manifest 'sources' must be a list")
    if not isinstance(compat, dict):
        raise ValueError("manifest 'compatibility' must be an object")
    return sources, compat


def load_preset(path: str | Path, *, lazy: bool = False) -> CharacterPreset:
    target = Path(path)
    try:
        with safe_open(str(target), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            schema = metadata.get("schema")
            if schema != SCHEMA:
                raise ValueError(
                    f"unsupported schema {schema!r}, expected {SCHEMA!r}"
                )
            manifest_sources, manifest_compat = _parse_manifest(metadata.get("manifest"))

            keys = set(f.keys())
            if KV_KEY not in keys:
                raise ValueError(f"missing required tensor {KV_KEY!r}")

            expected_source_keys = {f"{SOURCE_KEY_PREFIX}{i}" for i in range(len(manifest_sources))}
            actual_source_keys = {k for k in keys if k.startswith(SOURCE_KEY_PREFIX)}
            extra = keys - {KV_KEY} - expected_source_keys
            if extra:
                raise ValueError(f"unexpected extra tensors: {sorted(extra)}")
            missing = expected_source_keys - actual_source_keys
            if missing:
                raise ValueError(f"missing source tensors: {sorted(missing)}")

            kv_slice = f.get_slice(KV_KEY)
            kv_shape = tuple(kv_slice.get_shape())
            kv_dtype = kv_slice.get_dtype()
            if len(kv_shape) != KV_DIM:
                raise ValueError(f"kv must have {KV_DIM} dims, got {len(kv_shape)}")
            if kv_shape[0] != 1 or kv_shape[1] != KV_SHAPE_TAIL[0] or kv_shape[2] != KV_SHAPE_TAIL[1] or kv_shape[4] != KV_SHAPE_TAIL[2]:
                raise ValueError(f"kv shape must be (1,42,2,R,3072), got {kv_shape}")
            if kv_shape[3] <= 0:
                raise ValueError(f"kv R must be > 0, got {kv_shape[3]}")
            if kv_dtype not in ("BF16", "F16", "F32"):
                raise ValueError(f"kv dtype must be bf16/fp16/fp32, got {kv_dtype}")

            r = int(kv_shape[3])
            sources: list[FeatureSource] = []
            for i, entry in enumerate(manifest_sources):
                if not isinstance(entry, dict):
                    raise ValueError(f"manifest source {i} must be an object")
                name = entry.get("name")
                weight = entry.get("weight")
                if not isinstance(name, str) or name == "":
                    raise ValueError(f"manifest source {i} name must be a non-empty string")
                if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                    raise ValueError(f"manifest source {i} weight must be a number")
                w = float(weight)
                if not math.isfinite(w) or not (w > 0.0):
                    raise ValueError(f"manifest source {i} weight must be finite and > 0")

                idx_key = f"{SOURCE_KEY_PREFIX}{i}"
                idx_slice = f.get_slice(idx_key)
                idx_shape = tuple(idx_slice.get_shape())
                idx_dtype = idx_slice.get_dtype()
                if len(idx_shape) != 1:
                    raise ValueError(f"{idx_key} must be 1-D, got shape {idx_shape}")
                if idx_shape[0] < 1:
                    raise ValueError(f"{idx_key} must contain at least one element")
                if idx_dtype != "I64":
                    raise ValueError(f"{idx_key} dtype must be int64, got {idx_dtype}")

                indices = f.get_tensor(idx_key)
                source = FeatureSource(name=name, indices=indices, weight=w, source_id=entry.get("id"))
                _validate_source(source, r)
                sources.append(source)

            if len(sources) == 0:
                raise ValueError("manifest 'sources' must be non-empty")

            compat = _validate_compatibility(manifest_compat)

            if lazy:
                kv = DiskKV(target, kv_shape, _DTYPE_BY_NAME[kv_dtype])
            else:
                kv = f.get_tensor(KV_KEY)
                _validate_kv(kv)
                if tuple(kv.shape) != kv_shape:
                    raise ValueError(f"kv shape mismatch: header {kv_shape}, tensor {tuple(kv.shape)}")
    except ValueError:
        raise
    except OSError:
        raise
    except Exception as exc:
        raise OSError(f"failed to load preset from {target}: {exc}") from exc

    return CharacterPreset(kv=kv, sources=tuple(sources), compatibility=compat)
