from __future__ import annotations

from pathlib import Path

from safetensors import safe_open

from .preset_io import (
    SCHEMA,
    SCHEMA_COMPRESSED,
    TOKEN_COUNTS_KEY,
    _parse_manifest,
    _parse_manifest_dict,
    _validate_compressed_keys,
)

_KV_KEY = "kv"
_SOURCE_KEY_PREFIX = "source."
_KV_DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2}


def summarize_preset(path: str | Path) -> dict:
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
            manifest_sources, _compat = _parse_manifest(metadata.get("manifest"))
            if not manifest_sources:
                raise ValueError("manifest has no sources")

            keys = set(f.keys())
            expected_source_keys = {
                f"{_SOURCE_KEY_PREFIX}{i}" for i in range(len(manifest_sources))
            }
            actual_source_keys = {k for k in keys if k.startswith(_SOURCE_KEY_PREFIX)}

            compression_mode = "none"
            original_tokens = None
            if schema == SCHEMA:
                if _KV_KEY not in keys:
                    raise ValueError(f"missing required tensor {_KV_KEY!r}")
                extra = keys - {_KV_KEY, TOKEN_COUNTS_KEY} - expected_source_keys
                if extra:
                    raise ValueError(f"unexpected extra tensors: {sorted(extra)}")
                missing = expected_source_keys - actual_source_keys
                if missing:
                    raise ValueError(f"missing source tensors: {sorted(missing)}")

                kv_slice = f.get_slice(_KV_KEY)
                kv_shape = tuple(kv_slice.get_shape())
                kv_dtype = kv_slice.get_dtype()
                if len(kv_shape) != 5:
                    raise ValueError(f"kv must have 5 dims, got {len(kv_shape)}")
                if (
                    kv_shape[0] != 1
                    or kv_shape[1] != 42
                    or kv_shape[2] != 2
                    or kv_shape[4] != 3072
                ):
                    raise ValueError(f"kv shape must be (1,42,2,R,3072), got {kv_shape}")
                if kv_shape[3] <= 0:
                    raise ValueError(f"kv R must be > 0, got {kv_shape[3]}")
                if kv_dtype not in _KV_DTYPE_BYTES:
                    raise ValueError(f"kv dtype must be bf16/fp16/fp32, got {kv_dtype}")

                r = int(kv_shape[3])
                kv_bytes = r * 42 * 2 * 3072 * _KV_DTYPE_BYTES[kv_dtype]
            else:
                compression = manifest.get("compression")
                if not isinstance(compression, dict):
                    raise ValueError("compressed preset missing 'compression' metadata")
                r, _dtype = _validate_compressed_keys(keys, expected_source_keys, compression)
                compression_mode = str(compression.get("mode", "unknown"))
                original_tokens = int(compression.get("original_tokens") or r)
                dtype_name = str(compression.get("dtype", "BF16"))
                kv_bytes = r * 42 * 2 * 3072 * _KV_DTYPE_BYTES.get(dtype_name, 2)

            for i, entry in enumerate(manifest_sources):
                if not isinstance(entry, dict):
                    raise ValueError(f"manifest source {i} must be an object")
                name = entry.get("name")
                if not isinstance(name, str) or name == "":
                    raise ValueError(
                        f"manifest source {i} name must be a non-empty string"
                    )
                idx_key = f"{_SOURCE_KEY_PREFIX}{i}"
                idx_slice = f.get_slice(idx_key)
                idx_shape = tuple(idx_slice.get_shape())
                if len(idx_shape) != 1:
                    raise ValueError(f"{idx_key} must be 1-D, got shape {idx_shape}")
                if not 1 <= idx_shape[0] <= r or idx_slice.get_dtype() != "I64":
                    raise ValueError(f"{idx_key} has invalid length or dtype")

        counts: dict[str, int] = {}
        for entry in manifest_sources:
            name = entry["name"]
            counts[name] = counts.get(name, 0) + 1

        features = [{"name": name, "sources": count} for name, count in counts.items()]

        storage_bytes = target.stat().st_size
    except ValueError:
        raise
    except OSError:
        raise
    except Exception as exc:
        raise OSError(f"failed to summarize preset: {exc}") from exc

    return {
        "tokens": r,
        "original_tokens": original_tokens if original_tokens is not None else r,
        "kv_bytes": kv_bytes,
        "storage_bytes": storage_bytes,
        "compression": compression_mode,
        "sources": len(manifest_sources),
        "features": features,
        "checkpoint_name": _compat.get("checkpoint_name", ""),
        "adapter_name": _compat.get("adapter_name", ""),
        "inference_dtype": _compat.get("inference_dtype", ""),
        "compatibility": dict(_compat),
    }
