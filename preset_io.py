from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCHEMA = "moss-character-preset/1"
SCHEMA_COMPRESSED = "moss-character-preset/2"
KV_KEY = "kv"
TOKEN_COUNTS_KEY = "token_counts"
SOURCE_KEY_PREFIX = "source."
KV_SHAPE_TAIL = (42, 2, 3072)
KV_DIM = 5
KV_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DTYPE_BY_NAME = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class DiskKV:
    """A validated preset KV tensor read layer-by-layer from disk.

    Normal generation needs metadata and (optionally) one layer at a time, never
    the whole CPU tensor. Keeping this wrapper avoids materializing the full
    preset in RAM merely to stream it to the GPU.
    """

    is_disk_backed = True

    def __init__(self, path: str | Path, shape: tuple[int, ...], dtype: torch.dtype):
        self.path = Path(path)
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = torch.device("cpu")
        self._handle: Any = None

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    @contextmanager
    def open_session(self) -> Iterator[None]:
        if self._handle is not None:
            yield
            return
        with safe_open(str(self.path), framework="pt", device="cpu") as handle:
            self._handle = handle
            try:
                yield
            finally:
                self._handle = None

    def __getitem__(self, key: Any) -> torch.Tensor:
        if (isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None)
                and isinstance(key[1], int)):
            layer = key[1] if key[1] >= 0 else self.shape[1] + key[1]
            if not 0 <= layer < self.shape[1]:
                raise IndexError(f"kv layer {key[1]} out of range [0,{self.shape[1]})")
            if self._handle is not None:
                return self._handle.get_slice(KV_KEY)[:, layer]
            with safe_open(str(self.path), framework="pt", device="cpu") as handle:
                return handle.get_slice(KV_KEY)[:, layer]
        raise TypeError("DiskKV only supports kv[:, layer] indexing")

    def _full(self) -> torch.Tensor:
        if self._handle is not None:
            return self._handle.get_tensor(KV_KEY)
        with safe_open(str(self.path), framework="pt", device="cpu") as handle:
            return handle.get_tensor(KV_KEY)

    def index_select(self, dim: int, indices: torch.Tensor) -> torch.Tensor:
        return self._full().index_select(dim, indices)

    def to(self, device: Any = None, dtype: torch.dtype | None = None,
           copy: bool = False) -> torch.Tensor:
        return self._full().to(device=device, dtype=dtype, copy=copy)


class CompressedDiskKV(DiskKV):
    """Layer-by-layer streaming reader for schema v2 compressed feature KV files.

    Inside ``open_session()`` (a single multi-step sampling run), decoded layers
    are cached in CPU RAM (pinned when CUDA is available) so steps 2..N reuse
    the decoded layer with zero disk I/O and zero repeated dequantization, and
    the cache is cleared immediately on session exit.
    """

    def __init__(self, path: str | Path, shape: tuple[int, ...], dtype: torch.dtype, compression: dict[str, Any]):
        super().__init__(path, shape, dtype)
        self.compression = dict(compression)
        self.mode = str(compression.get("mode", ""))
        self._sensitive = {int(layer): idx for idx, layer in enumerate(compression.get("sensitive_layers") or ())}
        self._mid = {int(layer): idx for idx, layer in enumerate(compression.get("mid_layers") or ())}
        self._layer_cache: dict[int, torch.Tensor] | None = None

    @contextmanager
    def open_session(self) -> Iterator[None]:
        if self._handle is not None:
            yield
            return
        with safe_open(str(self.path), framework="pt", device="cpu") as handle:
            self._handle = handle
            self._layer_cache = {}
            try:
                yield
            finally:
                self._layer_cache = None
                self._handle = None

    def _decode_layer(self, handle: Any, layer: int) -> torch.Tensor:
        from .kv_distill import dequantize_fp8_layer, dequantize_hadamard_int4_layer

        if self.mode == "fp8_e4m3":
            k_q = handle.get_slice("kv_k_fp8")[:, layer]
            k_s = handle.get_slice("kv_k_scale")[:, layer]
            v_q = handle.get_slice("kv_v_fp8")[:, layer]
            v_s = handle.get_slice("kv_v_scale")[:, layer]
            return dequantize_fp8_layer(k_q, k_s, v_q, v_s, self.dtype)
        if layer in self._sensitive:
            idx = self._sensitive[layer]
            k_q = handle.get_slice("kv_hi_k_fp8")[:, idx]
            k_s = handle.get_slice("kv_hi_k_scale")[:, idx]
            v_q = handle.get_slice("kv_hi_v_fp8")[:, idx]
            v_s = handle.get_slice("kv_hi_v_scale")[:, idx]
            return dequantize_fp8_layer(k_q, k_s, v_q, v_s, self.dtype)
        idx = self._mid[layer]
        packed = handle.get_slice("kv_mid_q4")[:, idx]
        scale = handle.get_slice("kv_mid_scale")[:, idx]
        zero = handle.get_slice("kv_mid_zero")[:, idx]
        return dequantize_hadamard_int4_layer(packed, scale, zero, self.dtype)

    def __getitem__(self, key: Any) -> torch.Tensor:
        if (isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None)
                and isinstance(key[1], int)):
            layer = key[1] if key[1] >= 0 else self.shape[1] + key[1]
            if not 0 <= layer < self.shape[1]:
                raise IndexError(f"kv layer {key[1]} out of range [0,{self.shape[1]})")
            if self._handle is not None:
                if self._layer_cache is not None and layer in self._layer_cache:
                    return self._layer_cache[layer]
                decoded = self._decode_layer(self._handle, layer)
                if self._layer_cache is not None:
                    if torch.cuda.is_available() and decoded.device.type == "cpu":
                        try:
                            decoded = decoded.pin_memory()
                        except Exception:
                            pass
                    self._layer_cache[layer] = decoded
                return decoded
            with safe_open(str(self.path), framework="pt", device="cpu") as handle:
                return self._decode_layer(handle, layer)
        raise TypeError("CompressedDiskKV only supports kv[:, layer] indexing")

    def _full(self) -> torch.Tensor:
        out = torch.empty(self.shape, dtype=self.dtype, device="cpu")
        with self.open_session():
            for layer in range(self.shape[1]):
                out[:, layer].copy_(self._decode_layer(self._handle, layer))
        return out


class CompositeDiskKV:
    """Virtual KV tensor concatenating multiple per-feature KV stores along dim=3.

    Supports both resident materialization and layer-by-layer streaming with
    pooled safetensors handles so multi-feature configs avoid per-layer open/close
    overhead on Windows.
    """

    is_disk_backed = True

    def __init__(self, parts: list[torch.Tensor | DiskKV]):
        if not parts:
            raise ValueError("CompositeDiskKV requires at least one feature KV")
        self.parts = tuple(parts)
        first = self.parts[0]
        total_r = sum(int(part.shape[3]) for part in self.parts)
        self.shape = (1, KV_SHAPE_TAIL[0], KV_SHAPE_TAIL[1], total_r, KV_SHAPE_TAIL[2])
        self.dtype = first.dtype
        self.device = torch.device("cpu")

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    @contextmanager
    def open_session(self) -> Iterator[None]:
        from contextlib import ExitStack

        with ExitStack() as stack:
            for part in self.parts:
                opener = getattr(part, "open_session", None)
                if callable(opener):
                    stack.enter_context(opener())
            yield

    def __getitem__(self, key: Any) -> torch.Tensor:
        if (isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None)
                and isinstance(key[1], int)):
            layer = key[1] if key[1] >= 0 else self.shape[1] + key[1]
            if not 0 <= layer < self.shape[1]:
                raise IndexError(f"kv layer {key[1]} out of range [0,{self.shape[1]})")
            slices = [part[:, layer].to(dtype=self.dtype) for part in self.parts]
            return slices[0] if len(slices) == 1 else torch.cat(slices, dim=2)
        raise TypeError("CompositeDiskKV only supports kv[:, layer] indexing")

    def _full(self) -> torch.Tensor:
        with self.open_session():
            tensors = [
                part.to(device="cpu", dtype=self.dtype) if not isinstance(part, torch.Tensor)
                else part.to(device="cpu", dtype=self.dtype)
                for part in self.parts
            ]
        return tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=3)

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
    kv: torch.Tensor | DiskKV | CompositeDiskKV
    sources: tuple[FeatureSource, ...]
    compatibility: dict[str, str]
    token_counts: torch.Tensor | None = None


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
    if preset.token_counts is not None:
        tensors[TOKEN_COUNTS_KEY] = preset.token_counts.to(torch.float32).contiguous()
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
    directory.mkdir(parents=True, exist_ok=True)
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
    manifest = _parse_manifest_dict(raw)
    sources = manifest.get("sources")
    compat = manifest.get("compatibility")
    if not isinstance(sources, list):
        raise ValueError("manifest 'sources' must be a list")
    if not isinstance(compat, dict):
        raise ValueError("manifest 'compatibility' must be an object")
    return sources, compat


def _parse_manifest_dict(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise ValueError("metadata 'manifest' must be a string")
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"metadata 'manifest' is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    return manifest


def _load_sources(f: Any, manifest_sources: list[dict[str, Any]], r: int) -> list[FeatureSource]:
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
    return sources


def _validate_compressed_keys(keys: set[str], expected_sources: set[str], compression: dict[str, Any]) -> tuple[int, torch.dtype]:
    mode = compression.get("mode")
    dtype_name = compression.get("dtype", "BF16")
    if dtype_name not in _DTYPE_BY_NAME:
        raise ValueError(f"unsupported compressed dtype {dtype_name!r}")
    if mode == "fp8_e4m3":
        required = {"kv_k_fp8", "kv_k_scale", "kv_v_fp8", "kv_v_scale"}
    elif mode in ("hadamard_int4", "prune_int4"):
        required = {
            "kv_hi_k_fp8", "kv_hi_k_scale", "kv_hi_v_fp8", "kv_hi_v_scale",
            "kv_mid_q4", "kv_mid_scale", "kv_mid_zero",
        }
    else:
        raise ValueError(f"unsupported compression mode {mode!r}")
    missing = (required | expected_sources) - keys
    if missing:
        raise ValueError(f"missing compressed preset tensors: {sorted(missing)}")
    extra = keys - required - expected_sources - {TOKEN_COUNTS_KEY}
    if extra:
        raise ValueError(f"unexpected extra tensors: {sorted(extra)}")
    tokens = int(compression.get("tokens") or 0)
    if tokens <= 0:
        raise ValueError(f"compressed kv R must be > 0, got {tokens}")
    return tokens, _DTYPE_BY_NAME[dtype_name]


def load_preset(path: str | Path, *, lazy: bool = False) -> CharacterPreset:
    target = Path(path)
    try:
        with safe_open(str(target), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            schema = metadata.get("schema")
            if schema not in (SCHEMA, SCHEMA_COMPRESSED):
                raise ValueError(
                    f"unsupported schema {schema!r}, expected {SCHEMA!r}"
                )
            manifest = _parse_manifest_dict(metadata.get("manifest"))
            manifest_sources, manifest_compat = _parse_manifest(metadata.get("manifest"))
            keys = set(f.keys())
            expected_source_keys = {f"{SOURCE_KEY_PREFIX}{i}" for i in range(len(manifest_sources))}
            actual_source_keys = {k for k in keys if k.startswith(SOURCE_KEY_PREFIX)}

            if schema == SCHEMA:
                if KV_KEY not in keys:
                    raise ValueError(f"missing required tensor {KV_KEY!r}")
                extra = keys - {KV_KEY, TOKEN_COUNTS_KEY} - expected_source_keys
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
                if (kv_shape[0] != 1 or kv_shape[1] != KV_SHAPE_TAIL[0]
                        or kv_shape[2] != KV_SHAPE_TAIL[1] or kv_shape[4] != KV_SHAPE_TAIL[2]):
                    raise ValueError(f"kv shape must be (1,42,2,R,3072), got {kv_shape}")
                if kv_shape[3] <= 0:
                    raise ValueError(f"kv R must be > 0, got {kv_shape[3]}")
                if kv_dtype not in ("BF16", "F16", "F32"):
                    raise ValueError(f"kv dtype must be bf16/fp16/fp32, got {kv_dtype}")

                r = int(kv_shape[3])
                sources = _load_sources(f, manifest_sources, r)
                compat = _validate_compatibility(manifest_compat)
                token_counts = f.get_tensor(TOKEN_COUNTS_KEY).to(torch.float32) if TOKEN_COUNTS_KEY in keys else None
                if token_counts is not None and tuple(token_counts.shape) != (r,):
                    raise ValueError(f"token_counts shape mismatch: expected ({r},), got {tuple(token_counts.shape)}")

                if lazy:
                    kv: torch.Tensor | DiskKV = DiskKV(target, kv_shape, _DTYPE_BY_NAME[kv_dtype])
                else:
                    kv = f.get_tensor(KV_KEY)
                    _validate_kv(kv)
                    if tuple(kv.shape) != kv_shape:
                        raise ValueError(f"kv shape mismatch: header {kv_shape}, tensor {tuple(kv.shape)}")
            else:
                compression = manifest.get("compression")
                if not isinstance(compression, dict):
                    raise ValueError("compressed preset missing 'compression' metadata")
                r, dtype = _validate_compressed_keys(keys, expected_source_keys, compression)
                kv_shape = (1, KV_SHAPE_TAIL[0], KV_SHAPE_TAIL[1], r, KV_SHAPE_TAIL[2])
                sources = _load_sources(f, manifest_sources, r)
                compat = _validate_compatibility(manifest_compat)
                token_counts = f.get_tensor(TOKEN_COUNTS_KEY).to(torch.float32) if TOKEN_COUNTS_KEY in keys else None
                if token_counts is not None and tuple(token_counts.shape) != (r,):
                    raise ValueError(f"token_counts shape mismatch: expected ({r},), got {tuple(token_counts.shape)}")
                disk_kv = CompressedDiskKV(target, kv_shape, dtype, compression)
                kv = disk_kv if lazy else disk_kv._full()
    except ValueError:
        raise
    except OSError:
        raise
    except Exception as exc:
        raise OSError(f"failed to load preset from {target}: {exc}") from exc

    return CharacterPreset(kv=kv, sources=tuple(sources), compatibility=compat, token_counts=token_counts)
