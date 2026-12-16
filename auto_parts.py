"""Rough, dependency-light part segmentation for reference cards.

The result is a starting mask the user corrects by hand, not an accurate matte.
Everything is derived from the foreground silhouette plus colour, so it works
on anime renders with flat backgrounds and is intentionally conservative.
"""

import numpy as np

PART_NAMES = ("脸", "头发", "服装")
QUALITY_LEVELS = ("fast", "standard", "fine")
QUALITY_SCALE = {"fast": 512, "standard": 640, "fine": 1024}


def _to_rgb_array(image):
    array = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    return array.astype(np.uint8)


def _largest_blob(mask, min_fraction=0.0005):
    try:
        import cv2
    except ImportError:
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    if areas[best - 1] < mask.size * min_fraction:
        return mask
    return labels == best


def _multi_blob(mask, min_fraction=0.0005, keep_ratio=0.15):
    """Keep every blob that is a meaningful fraction of the biggest one.

    Long hair splits into several components around shoulders and arms; single
    blob selection would drop the braids, so keep the second-tier pieces too.
    """
    try:
        import cv2
    except ImportError:
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = float(areas.max())
    keep = [index + 1 for index, area in enumerate(areas)
            if area >= mask.size * min_fraction and area >= biggest * keep_ratio]
    if not keep:
        return mask
    return np.isin(labels, keep)


def _clean(mask, kernel=5, close=1):
    try:
        import cv2
    except ImportError:
        return mask
    mask = mask.astype(np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element, iterations=1)
    if close:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, element, iterations=close)
    return mask.astype(bool)


def _foreground(small):
    height, width = small.shape[:2]
    ring = np.concatenate([
        small[: max(1, height // 20)].reshape(-1, 3),
        small[-max(1, height // 20):].reshape(-1, 3),
        small[:, : max(1, width // 20)].reshape(-1, 3),
        small[:, -max(1, width // 20):].reshape(-1, 3),
    ])
    background = np.median(ring, axis=0)
    distance = np.abs(small.astype(np.int16) - background.astype(np.int16)).sum(axis=-1)
    near_white = small.min(axis=-1) > 238
    return ~((distance < 40) | near_white)


def _head_box(fg):
    """Head band from silhouette width: narrow at the head, wide at shoulders."""
    height, width = fg.shape
    rows = fg.sum(axis=1).astype(np.float32)
    threshold = max(2.0, width * 0.02)
    candidates = np.where(rows >= threshold)[0]
    top = int(candidates[0]) if len(candidates) else int(height * 0.08)
    probe = rows[top: min(height, top + max(4, int(height * 0.08)))]
    head_w = float(np.median(probe)) if len(probe) else width * 0.3
    head_w = max(head_w, width * 0.12)
    band = fg[top: min(height, top + max(6, int(head_w * 1.6)))]
    xs = np.where(band.any(axis=0))[0]
    cx = float(xs.mean()) if len(xs) else width * 0.5
    shoulder = int(min(height - 1, top + head_w * 1.7))
    for y in range(top + max(4, int(head_w * 0.5)), height):
        if rows[y] > head_w * 1.75:
            shoulder = y
            break
    head_h = max(8, int(min(head_w * 1.4, shoulder - top)))
    box = (
        int(max(0, cx - head_w * 0.62)),
        int(max(0, top)),
        int(min(width, cx + head_w * 0.62)),
        int(min(height, top + head_h)),
    )
    return box, int(cx), top, shoulder, head_w


def _upscale(mask, width, height):
    if mask.shape == (height, width):
        return mask.astype(bool)
    try:
        import cv2

        resized = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        return resized.astype(bool)
    except ImportError:  # pragma: no cover
        from PIL import Image

        return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((width, height), Image.NEAREST)) > 127


def _refine_part(small, mask, others, iterations):
    """Snap a rule-based mask to colour edges with GrabCut (no model needed)."""
    try:
        import cv2
    except ImportError:  # pragma: no cover
        return mask
    if not mask.any():
        return mask
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    pad = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.06) + 2
    x0 = max(0, xs.min() - pad)
    x1 = min(width, xs.max() + pad + 1)
    y0 = max(0, ys.min() - pad)
    y1 = min(height, ys.max() + pad + 1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return mask
    sub = np.ascontiguousarray(small[y0:y1, x0:x1])
    local = np.zeros((y1 - y0, x1 - x0), np.uint8)
    local[mask[y0:y1, x0:x1]] = cv2.GC_PR_FGD
    core = cv2.erode(mask[y0:y1, x0:x1].astype(np.uint8), np.ones((7, 7), np.uint8))
    local[core.astype(bool)] = cv2.GC_FGD
    for other in others:
        local[other[y0:y1, x0:x1]] = cv2.GC_BGD
    bgm = np.zeros((1, 65), np.float64)
    fgm = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(sub, cv2.COLOR_RGB2BGR), local, None, bgm, fgm, iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    inside = (local == cv2.GC_FGD) | (local == cv2.GC_PR_FGD)
    core_mask = cv2.erode(mask[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    inside = inside | core_mask
    if inside.sum() < mask.sum() * 0.4:
        return mask
    result = np.zeros_like(mask)
    result[y0:y1, x0:x1] = inside
    result = result | mask & _erode_bool(mask, 3)
    if result.sum() < mask.sum() * 0.65:
        return mask
    return result


def _erode_bool(mask, size):
    try:
        import cv2

        return cv2.erode(mask.astype(np.uint8), np.ones((max(1, size), max(1, size)), np.uint8)).astype(bool)
    except ImportError:  # pragma: no cover
        return mask


def _cluster_grow(small, parts, fg, windows):
    """Group pixels by colour and let each dominant cluster fill its part.

    Colour clustering recovers strands and accessory slivers that the hue rules
    miss (e.g. braids away from the head box, metal caps on boots) without
    touching the foreground silhouette.
    """
    import cv2

    height, width = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, labels, _ = cv2.kmeans(lab, 12, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(height, width)
    grown = {name: mask.copy() for name, mask in parts.items()}
    for cluster in range(12):
        selected = labels == cluster
        area = int(selected.sum())
        if area < 0.003 * height * width:
            continue
        selected = selected & fg
        if selected.sum() < area * 0.35:
            continue
        best, score = None, 0.0
        for name, mask in parts.items():
            fraction = float((selected & mask).sum()) / float(area)
            if fraction > score:
                best, score = name, fraction
        if best is None or score < 0.5:
            continue
        near = cv2.dilate(parts[best].astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
        grown[best] = grown[best] | (selected & near & windows.get(best, fg))
    cleaned = {}
    for name, mask in grown.items():
        cleaned[name] = _largest_blob(mask, 0.0008) if name != "头发" else mask
    return cleaned


def segment_parts(image, names=None, quality="fast"):
    """Return {part name: bool mask at source resolution} for the requested names.

    quality: "fast" keeps the colour rules only, "standard" snaps each mask to
    colour edges with 2 GrabCut passes, "fine" uses a larger working scale and
    4 passes. None of the tiers needs a downloaded model.
    """
    names = tuple(names) if names else PART_NAMES
    quality = str(quality or "fast").lower()
    if quality not in QUALITY_LEVELS:
        quality = "fast"
    rgb = _to_rgb_array(image)
    height, width = rgb.shape[:2]
    work = QUALITY_SCALE[quality]
    scale = min(1.0, work / max(height, width))
    small = rgb
    if scale < 1.0:
        try:
            import cv2

            small = cv2.resize(rgb, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
        except ImportError:
            from PIL import Image
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            small = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))
    sh, sw = small.shape[:2]

    try:
        import cv2

        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        hue, sat, val = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    except ImportError:  # pragma: no cover
        cv2 = None
        from PIL import Image
        hsv = np.asarray(Image.fromarray(small).convert("HSV"), dtype=np.int16)
        hue, sat, val = (hsv[..., 0].astype(np.int32) * 180 // 255), hsv[..., 1], hsv[..., 2]

    fg = _foreground(small)
    (x0, y0, x1, y1), cx, top, shoulder, head_w = _head_box(fg)

    skin = (((hue <= 25) | (hue >= 172)) & (sat >= 40) & (sat <= 165) & (val >= 120)) & fg
    # Face sits in the lower-middle of the head: hats, hair and ears must not
    # win the blob competition, so the search window is intentionally tight.
    face_window = np.zeros_like(fg)
    fx0 = int(x0 + (x1 - x0) * 0.23)
    fx1 = int(x1 - (x1 - x0) * 0.23)
    fy0 = int(y0 + (y1 - y0) * 0.42)
    face_window[fy0:y1, fx0:fx1] = True
    cand = skin & face_window
    face = np.zeros_like(fg)
    if cv2 is not None:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        if count > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = np.nonzero(areas >= max(1.0, float(areas.max()) * 0.15))[0] + 1
            face = np.isin(labels, keep)
        else:
            face = cand
    else:
        face = cand
    face = _clean(_largest_blob(face, 0.0008), 5, 1)
    ys, xs = np.nonzero(face)
    if ys.size:
        # 眉眼与脸颊常被眼睛分成几块，向下扩一点把下巴包进来。
        y2 = int(min(sh, ys.max() + (ys.max() - ys.min()) * 0.3))
        face = np.zeros_like(face)
        face[ys.min(): y2 + 1, xs.min(): xs.max() + 1] = True

    # Hair: everything above the shoulders around the head that is not face.
    hair_zone = np.zeros_like(fg)
    hair_zone[max(0, y0 - int(head_w * 0.35)): min(sh, shoulder + int(head_w * 0.25)), :] = True
    hair_band = np.zeros_like(fg)
    left = int(max(0, cx - head_w * 1.0))
    right = int(min(sw, cx + head_w * 1.0))
    hair_band[:, left:right] = True
    hair = fg & hair_zone & hair_band & ~face & (val >= 70) & ((hue <= 50) | (hue >= 170)) & ~((sat < 22) & (val > 165))
    hair = _clean(_largest_blob(hair, 0.0015), 9, 2)

    torso_zone = np.zeros_like(fg)
    torso_zone[min(sh - 1, shoulder): sh, :] = True
    torso_band = np.zeros_like(fg)
    torso_band[:, int(max(0, cx - head_w * 1.4)): int(min(sw, cx + head_w * 1.4))] = True
    clothes = fg & torso_zone & torso_band & ~skin & ~hair
    clothes = _clean(_largest_blob(clothes, 0.004), 9, 2)

    parts = {"脸": face, "头发": hair, "服装": clothes}
    parts["角色"] = _clean(_largest_blob(fg, 0.002), 7, 2)
    if quality != "fast":
        filled = parts["脸"] | parts["头发"] | parts["服装"]
        outside = ~(fg | filled)
        for name in ("脸", "服装"):
            others = [parts[other] for other in ("脸", "头发", "服装") if other != name] + [outside]
            parts[name] = _refine_part(small, parts[name], others, 2 if quality == "standard" else 4)
    result = {}
    for name in names:
        mask = parts.get(name)
        if mask is None:
            continue
        result[name] = _upscale(mask, width, height)
    return result


def index_map(parts, order):
    """Pack part masks into one uint8 index image (1-based feature order)."""
    shape = next(iter(parts.values())).shape
    packed = np.zeros(shape, dtype=np.uint8)
    for index, name in enumerate(order, start=1):
        mask = parts.get(name)
        if mask is not None and mask.any():
            packed[mask] = index
    return packed
