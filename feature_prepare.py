from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image

from .feature_annotations import Source
from ._snapref.core import imaging as IM


@dataclass(frozen=True)
class PreparedImage:
    pixels: torch.Tensor  # [1, H, W, 3] float32 CPU
    selections: tuple[tuple[str, float, torch.Tensor], ...]  # (name, weight, indices CPU long 1D asc)


def _to_pil(image: torch.Tensor) -> Image.Image:
    arr = image.detach().to(torch.float32).cpu().numpy()
    if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[3] != 3:
        raise ValueError(f"source image must be [1,H,W,3], got {tuple(arr.shape)}")
    arr = np.clip(arr[0], 0.0, 1.0)
    arr = np.rint(arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _mask_to_numpy(mask: torch.Tensor) -> np.ndarray:
    arr = mask.detach().to(torch.float32).cpu().numpy()
    if arr.ndim != 2:
        raise ValueError(f"source mask must be [H,W], got {tuple(arr.shape)}")
    arr = np.clip(arr, 0.0, 1.0)
    return np.rint(arr * 255.0).astype(np.uint8)


def _bbox_from_mask(mask_u8: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    ys, xs = np.nonzero(mask_u8 >= 128)
    if ys.size == 0:
        return None
    y0 = int(ys.min())
    y1 = int(ys.max()) + 1
    x0 = int(xs.min())
    x1 = int(xs.max()) + 1
    return x0, y0, x1, y1


def _crop_with_context(
    pil: Image.Image,
    mask_u8: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[Image.Image, np.ndarray]:
    w, h = pil.size
    x0, y0, x1, y1 = bbox
    pad = max(8, int(round(max(x1 - x0, y1 - y0) * 0.15)))
    cx0 = max(0, x0 - pad)
    cy0 = max(0, y0 - pad)
    cx1 = min(w, x1 + pad)
    cy1 = min(h, y1 + pad)
    if cx1 <= cx0 or cy1 <= cy0:
        raise ValueError("empty crop region")
    cropped = pil.crop((cx0, cy0, cx1, cy1))
    cropped_mask = mask_u8[cy0:cy1, cx0:cx1]
    short_side = min(x1 - x0, y1 - y0)
    # Reserve at least one token across small features when the crop budget permits.
    scale = min(8.0, 24.0 / short_side, (IM.REF_MAX_PIXELS / (cropped.width * cropped.height)) ** 0.5)
    if scale > 1:
        size = (round(cropped.width * scale), round(cropped.height * scale))
        cropped = cropped.resize(size, Image.Resampling.LANCZOS)
        cropped_mask = np.asarray(Image.fromarray(cropped_mask).resize(size, Image.Resampling.NEAREST))
    return cropped, cropped_mask


def _hash_image(pil: Image.Image) -> str:
    h = hashlib.sha256()
    h.update(str(pil.size).encode("ascii"))
    h.update(pil.tobytes())
    return h.hexdigest()


def _prepare_one(
    src: Source,
    pil: Image.Image,
    mask_u8: Optional[np.ndarray],
) -> tuple[Image.Image, np.ndarray]:
    """Return the resized image and an aligned floating-point coverage mask."""
    if src.crop and mask_u8 is not None:
        bbox = _bbox_from_mask(mask_u8)
        if bbox is None:
            raise ValueError(
                f"source '{src.name}': crop requested but mask has no foreground"
            )
        pil, mask_u8 = _crop_with_context(pil, mask_u8, bbox)

    resized, geom = IM.fit_ref(pil)
    nw, nh, x0, y0, x1, y1 = geom
    box = (int(x0), int(y0), int(x1), int(y1))

    if mask_u8 is None:
        pixels = np.ones((resized.height, resized.width), dtype=np.float32)
    else:
        pixels = IM.fit_mask(mask_u8, size=(int(nw), int(nh)), box=box)

    return resized, pixels


def prepare_sources(sources: tuple[Source, ...]) -> tuple[PreparedImage, ...]:
    active = tuple(s for s in sources if float(s.weight) != 0.0)
    if not active:
        raise ValueError("prepare_sources: all sources have weight == 0; nothing to prepare")

    groups: dict[str, tuple[torch.Tensor, list]] = {}

    for src in active:
        pil = _to_pil(src.image)
        mask_u8 = _mask_to_numpy(src.mask) if src.mask is not None else None

        if mask_u8 is not None and mask_u8.shape != (pil.size[1], pil.size[0]):
            raise ValueError(
                f"source '{src.name}': mask shape {mask_u8.shape} does not match image "
                f"size {(pil.size[1], pil.size[0])}"
            )

        processed_pil, processed_mask = _prepare_one(src, pil, mask_u8)

        token_mask = IM.token_mask_from_pixels(processed_mask, thr=0.5)
        indices = np.flatnonzero(token_mask).astype(np.int64)
        if indices.size == 0 and src.crop and src.mask is not None:
            # A compact crop can straddle several token boundaries at once.
            # Keep the strongest overlapping cells, with a foreground floor.
            h, w = processed_mask.shape
            token = IM.TOKEN
            coverage = processed_mask.reshape(h // token, token, w // token, token).mean(axis=(1, 3))
            cutoff = max(0.10, float(coverage.max()) * 0.85)
            indices = np.flatnonzero(coverage >= cutoff).astype(np.int64)
        if indices.size == 0:
            raise ValueError(
                f"source '{src.name}': foreground covers fewer than one token after "
                f"resize; use a cropped close-up (crop=True) or a larger selection"
            )

        key = _hash_image(processed_pil)
        if key not in groups:
            pixels_np = IM.pixels(processed_pil)
            pixels_t = torch.from_numpy(np.ascontiguousarray(pixels_np)).to(torch.float32)
            if pixels_t.ndim != 3 or pixels_t.shape[2] != 3:
                raise ValueError(
                    f"source '{src.name}': unexpected pixels shape {tuple(pixels_t.shape)}"
                )
            pixels_t = pixels_t.unsqueeze(0).contiguous()
            groups[key] = (pixels_t, [])

        groups[key][1].append(
            (
                src.name,
                float(src.weight),
                torch.from_numpy(indices).to(torch.int64).contiguous(),
            )
        )

    return tuple(PreparedImage(pixels, tuple(selections)) for pixels, selections in groups.values())


def prepare_sources_with_budget(
    sources: Sequence[Source],
    max_tokens: int,
) -> tuple[PreparedImage, ...]:
    """Prepare sources while keeping contiguous 2D RoPE grids within ``max_tokens``.

    Instead of punching holes in flattened 1D token indices (which breaks 2D RoPE
    spatial coherence), scales down the source images/masks proportionally when
    total tokens exceed ``max_tokens`` so every view remains a clean, contiguous 2D grid.
    """
    src_tuple = tuple(sources)
    prepared = prepare_sources(src_tuple)
    if max_tokens <= 0:
        return prepared

    def _count(items: tuple[PreparedImage, ...]) -> int:
        return sum(int(torch.cat([idx for _, _, idx in p.selections]).unique().numel()) for p in items)

    total = _count(prepared)
    if total <= max_tokens:
        return prepared

    import math
    import torch.nn.functional as F

    cur_sources = src_tuple
    for _attempt in range(3):
        scale = math.sqrt((max_tokens * 0.92) / float(max(1, total)))
        scale = max(0.25, min(0.95, scale))
        scaled_list: list[Source] = []
        for s in cur_sources:
            _, h, w, _ = s.image.shape
            nh = max(32, int(round(h * scale)))
            nw = max(32, int(round(w * scale)))
            img_s = F.interpolate(
                s.image.permute(0, 3, 1, 2), size=(nh, nw), mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1).clamp(0.0, 1.0).contiguous()
            msk_s = None
            if s.mask is not None:
                msk_s = F.interpolate(
                    s.mask.unsqueeze(0).unsqueeze(0).float(), size=(nh, nw), mode="nearest"
                )[0, 0].contiguous()
            scaled_list.append(Source(img_s, msk_s, s.name, s.weight, s.crop))
        try:
            cand = prepare_sources(tuple(scaled_list))
        except ValueError:
            break
        prepared = cand
        cur_sources = tuple(scaled_list)
        total = _count(prepared)
        if total <= max_tokens:
            return prepared

    # Final safety guard if tiny crops still slightly exceed cap
    return auto_allocate_token_budget(prepared, max_tokens)


def auto_allocate_token_budget(
    prepared: tuple[PreparedImage, ...],
    max_tokens: int,
) -> tuple[PreparedImage, ...]:
    """Proportionally allocate ``max_tokens`` across ``prepared`` views when total exceeds budget.

    Each view keeps spatially uniform token coverage (preserving all angles/details) while
    guaranteeing ``sum(unique_tokens) <= max_tokens``.
    """
    if not prepared or max_tokens <= 0:
        return prepared
    per_view_unique = [
        torch.cat([idx for _, _, idx in p.selections]).unique(sorted=True)
        for p in prepared
    ]
    counts = [int(u.numel()) for u in per_view_unique]
    total = sum(counts)
    if total <= max_tokens:
        return prepared

    n = len(counts)
    floor_each = max(1, min(16, max_tokens // max(1, n)))
    alloc = [min(c, max(floor_each, int(round(c * (max_tokens / float(total)))))) for c in counts]
    while sum(alloc) > max_tokens:
        idx_max = max(range(n), key=lambda i: alloc[i])
        if alloc[idx_max] <= 1:
            break
        alloc[idx_max] -= 1

    out: list[PreparedImage] = []
    for p, uniq, keep_n in zip(prepared, per_view_unique, alloc):
        if keep_n >= int(uniq.numel()):
            out.append(p)
            continue
        pos = torch.linspace(0, int(uniq.numel()) - 1, steps=keep_n, dtype=torch.float64).round().to(torch.long)
        kept_set = uniq.index_select(0, pos.unique(sorted=True))
        new_sels = []
        for name, weight, idx in p.selections:
            mask = torch.isin(idx, kept_set)
            sub = idx[mask]
            if sub.numel() == 0:
                sub = kept_set[:1]
            new_sels.append((name, weight, sub.contiguous()))
        out.append(PreparedImage(pixels=p.pixels, selections=tuple(new_sels)))
    return tuple(out)
