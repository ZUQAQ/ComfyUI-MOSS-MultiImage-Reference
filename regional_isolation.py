"""Multi-character Regional Self-Attention Isolation & Overlapping Scope Partitioning.

Solves two multi-character failure modes in MOSS-Image + SnapRef:
1. **Overlapping Character Scopes**: When two or more character scopes overlap
   (e.g. brush strokes crossing when characters stand side-by-side or hold hands),
   equal-depth overlaps are partitioned exclusively along the Voronoi
   distance-to-core boundary (strictly higher depth still occludes lower depth),
   and 16x16 token-grid masks enforce winner-take-all exclusivity across
   competing characters so two characters' KVs never mix 50/50 on seam tokens.
2. **Cross-Character Self-Attention Bleeding**: During early/mid composition
   steps of MOSS's 42-layer joint DiT self-attention, image tokens belonging to
   Character A receive an additive negative logit bias when attending to image
   tokens belonging to Character B (and vice versa), while intra-character,
   character<->background, and image<->text attention remain 100% unblocked.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

ISOLATION_AUTO = "自动（多角色防串色）"
ISOLATION_STRONG = "强力隔离（重叠严格分割）"
ISOLATION_OFF = "关闭"
ISOLATION_MODES = [ISOLATION_AUTO, ISOLATION_STRONG, ISOLATION_OFF]

_SUBPART_KEYWORDS = frozenset({
    "服装", "衣服", "上衣", "下装", "裤子", "裙子", "外套",
    "帽子", "头饰", "发饰", "配饰", "饰品", "眼镜", "手套",
    "鞋", "鞋子", "靴子", "袜子",
    "脸", "面部", "眼睛", "瞳色", "嘴唇", "眉毛", "鼻子",
    "头发", "发型",
    "场景", "背景", "环境", "画风", "风格", "光影", "道具", "武器",
    "outfit", "clothes", "clothing", "dress", "jacket", "shirt", "pants", "skirt",
    "hat", "headwear", "accessory", "accessories", "glasses", "gloves",
    "shoes", "boots",
    "face", "eyes", "lips", "eyebrows", "nose", "hair", "hairstyle",
    "scene", "background", "environment", "style", "prop", "weapon",
})


def is_character_feature_name(name: str) -> bool:
    """Return True if ``name`` represents a character/subject identity rather than a sub-part or scene."""
    cleaned = str(name or "").strip()
    if not cleaned:
        return False
    low = cleaned.casefold()
    if low in _SUBPART_KEYWORDS:
        return False
    # Check qualified names like "小樱/服装" or "诺姆·帽子": suffix determines part kind.
    for sep in ("/", ":", "·", "_"):
        if sep in low:
            tail = low.rsplit(sep, 1)[-1].strip()
            if tail in _SUBPART_KEYWORDS:
                return False
            if tail in ("角色", "主体", "character", "subject"):
                return True
    return True


def _interior_core_score(mask: torch.Tensor) -> torch.Tensor:
    """Multi-scale smooth distance-to-core field inside ``mask > 0.05`` (pure PyTorch, GPU/CPU)."""
    m = mask.float().clamp(0.0, 1.0)
    binary = (m > 0.05).float()
    x = (m * binary).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    h, w = int(m.shape[-2]), int(m.shape[-1])
    max_side = max(1, min(h, w))
    score = m.clone()
    for k in (3, 7, 15, 31, 63):
        if k > max_side:
            break
        pad = k // 2
        pooled = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), kernel_size=k, stride=1)
        score = score + pooled[0, 0]
    return score * binary


def partition_overlapping_character_masks(
    masks: dict[str, torch.Tensor],
    depths: dict[str, float] | None = None,
    *,
    depth_epsilon: float = 0.03,
) -> dict[str, torch.Tensor]:
    """Resolve pixel-level overlaps among 2+ distinct character masks without fractional blending.

    - Strictly higher depth (``Z_a - Z_b >= depth_epsilon``) wins the overlap outright (foreground occlusion).
    - Equal / near-equal depth splits contested pixels exclusively along the Voronoi midline
      of each character's interior distance-to-core field.
    - Sub-part/background masks (e.g. ``服装``, ``帽子``, ``场景``) are left untouched.
    """
    char_names = [
        name for name, m in masks.items()
        if m is not None and is_character_feature_name(name) and bool((m > 0.02).any())
    ]
    if len(char_names) < 2:
        return dict(masks)

    depth_map = depths or {}
    ref = masks[char_names[0]]
    h, w = int(ref.shape[-2]), int(ref.shape[-1])
    device = ref.device

    # Quantize depth into tiers of width depth_epsilon so near-equal depths compete fairly via Voronoi core score.
    raw_depths = [float(depth_map.get(name, 0.5)) for name in char_names]
    sorted_unique = sorted(raw_depths)
    tiers: list[int] = [0] * len(char_names)
    order_idx = sorted(range(len(char_names)), key=lambda idx: raw_depths[idx])
    cur_tier = 0
    anchor = raw_depths[order_idx[0]]
    for idx in order_idx:
        if raw_depths[idx] - anchor >= depth_epsilon:
            cur_tier += 1
            anchor = raw_depths[idx]
        tiers[idx] = cur_tier

    # Combined priority field: depth tier dominates (1000.0 per tier), Voronoi interior score breaks ties smoothly.
    scores = []
    active_flags = []
    for idx, name in enumerate(char_names):
        m = masks[name].to(device=device, dtype=torch.float32)
        if m.shape[-2:] != (h, w):
            m = F.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        active = m > 0.02
        core = _interior_core_score(m)
        priority = torch.where(
            active,
            torch.tensor(tiers[idx] * 1000.0, device=device, dtype=torch.float32) + core,
            torch.tensor(-1e9, device=device, dtype=torch.float32),
        )
        scores.append(priority)
        active_flags.append(active)

    stacked_scores = torch.stack(scores, dim=0)        # (K, H, W)
    stacked_active = torch.stack(active_flags, dim=0)  # (K, H, W)
    overlap_count = stacked_active.sum(dim=0)          # (H, W)
    if not bool((overlap_count > 1).any()):
        return dict(masks)

    winners = stacked_scores.argmax(dim=0)             # (H, W)
    contested = overlap_count > 1

    out = dict(masks)
    for idx, name in enumerate(char_names):
        orig = masks[name]
        m = orig.to(device=device, dtype=torch.float32)
        won = winners == idx
        # Preserve original soft weight `m` for the winning character (never inflate weak feathering to 1.0!)
        # and zero out the losing character in contested overlap.
        resolved = torch.where(
            contested,
            torch.where(won, m, torch.zeros_like(m)),
            m,
        )
        out[name] = resolved.to(device=orig.device, dtype=orig.dtype)
    return out


def sharpen_token_character_masks(
    entries: Sequence[tuple[str, torch.Tensor | None]],
) -> list[torch.Tensor | None]:
    """Enforce winner-take-all exclusivity on 16x16 token-grid masks across competing characters.

    Each non-None mask in ``entries`` has shape ``(1, 1, HW, 1)``. On any token where 2+
    character entries are > 0, only the highest-weight character keeps its original weight
    (without inflating weak feathering to 1.0) and losing characters are zeroed.
    """
    char_positions = [
        i for i, (name, mask) in enumerate(entries)
        if mask is not None and is_character_feature_name(name)
    ]
    result = [mask for _, mask in entries]
    if len(char_positions) < 2:
        return result

    char_masks = torch.stack([result[i].reshape(-1) for i in char_positions], dim=0)  # (K, HW)
    active = char_masks > 1e-3
    contested = active.sum(dim=0) > 1
    if not bool(contested.any()):
        return result

    winners = char_masks.argmax(dim=0)  # (HW,)
    for local_k, pos in enumerate(char_positions):
        m = result[pos].clone().reshape(-1)
        won = winners == local_k
        m = torch.where(
            contested,
            torch.where(won, m, torch.zeros_like(m)),
            m,
        )
        result[pos] = m.view_as(result[pos])
    return result


def _erode_inter_character_seams(region_grid: torch.Tensor) -> torch.Tensor:
    """Mark 1-token boundary seams directly touching a DIFFERENT character as neutral (-1).

    This guarantees a smooth composition/lighting buffer between adjacent characters in
    single-stream DiT self-attention so hard vertical cut seams cannot form.
    """
    if region_grid.ndim != 2 or region_grid.shape[0] < 2 or region_grid.shape[1] < 2:
        return region_grid
    g = region_grid
    seam = torch.zeros_like(g, dtype=torch.bool)
    # Check 4-connected neighbors: if both are valid characters (>=0) and different, mark seam.
    diff_h = (g[:, :-1] >= 0) & (g[:, 1:] >= 0) & (g[:, :-1] != g[:, 1:])
    seam[:, :-1] |= diff_h
    seam[:, 1:] |= diff_h
    diff_v = (g[:-1, :] >= 0) & (g[1:, :] >= 0) & (g[:-1, :] != g[1:, :])
    seam[:-1, :] |= diff_v
    seam[1:, :] |= diff_v
    return torch.where(seam, torch.full_like(g, -1), g)


class RegionalSelfAttnIsolation:
    """Builds gentle, step-gated additive attention bias for MOSS DiT joint self-attention.

    Sequence layout in MOSS-Image blocks:
      ``[image_tokens (0..HW-1), text_tokens (HW..HW+L_txt-1), optional_ref_tokens]``
    Only cross-character core ``image_a <-> image_b`` pairs receive a soft ``-neg_bias``
    during early/mid semantic formation layers, while a 1-token neutral seam buffer,
    early layout layers, and late detail layers remain unblocked for seamless fusion.
    """

    def __init__(
        self,
        region_ids: torch.Tensor,
        grid_hw: tuple[int, int],
        *,
        mode: str = ISOLATION_AUTO,
        total_layers: int = 42,
    ):
        self.region_ids = region_ids.detach().to(device="cpu", dtype=torch.int16).reshape(-1)
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.mode = mode
        if mode == ISOLATION_STRONG:
            # Stronger anti-bleed while still preserving global layout (first 2 layers),
            # late blending (last 12 layers + sigma < 0.45), and 1-token neutral seam.
            self.neg_bias = 3.2
            self.min_sigma = 0.45
            self.active_layers = (2, min(total_layers, 30))
        else:
            # Gentle semantic-only isolation: prevents hair/eye color drift without breaking
            # composition or creating boundary seams.
            self.neg_bias = 1.8
            self.min_sigma = 0.60
            self.active_layers = (4, min(total_layers, 24))
        self.num_characters = int(self.region_ids.max().item()) + 1 if self.region_ids.numel() else 0
        self._device_ids: dict[str, torch.Tensor] = {}

    @property
    def enabled(self) -> bool:
        return self.mode != ISOLATION_OFF and self.num_characters >= 2

    @classmethod
    def from_controls(
        cls,
        controls: Sequence,
        target_height: int,
        target_width: int,
        *,
        mode: str = ISOLATION_AUTO,
        patch_size: int = 16,
    ) -> "RegionalSelfAttnIsolation | None":
        if mode == ISOLATION_OFF:
            return None
        gh = max(1, int(target_height) // patch_size)
        gw = max(1, int(target_width) // patch_size)
        char_masks: list[torch.Tensor] = []
        for ctrl in controls:
            if ctrl.strength <= 0 or ctrl.mask is None:
                continue
            if not is_character_feature_name(ctrl.name):
                continue
            m = F.interpolate(ctrl.mask.float()[None, None], size=(gh, gw), mode="area")[0, 0]
            if bool((m > 0.45).any()):
                char_masks.append(m)
        if len(char_masks) < 2:
            return None
        stacked = torch.stack(char_masks, dim=0)  # (K, gh, gw)
        max_vals, argmax = stacked.max(dim=0)
        # Only core tokens (coverage > 0.45) participate in isolation; outer feathers stay neutral (-1).
        region_grid = torch.where(max_vals > 0.45, argmax.to(torch.int16), torch.full_like(argmax, -1, dtype=torch.int16))
        # Leave a 1-token neutral seam where two characters directly touch to prevent vertical cut lines.
        eroded = _erode_inter_character_seams(region_grid)
        present = torch.unique(eroded[eroded >= 0])
        if present.numel() < 2:
            return None
        return cls(eroded.reshape(-1), (gh, gw), mode=mode)

    def is_active_step(self, timestep: torch.Tensor | float | None) -> bool:
        if not self.enabled:
            return False
        if timestep is None:
            return True
        if torch.is_tensor(timestep):
            if timestep.numel() == 0:
                return True
            sigma = float(timestep.detach().flatten()[0].item())
        else:
            sigma = float(timestep)
        if sigma > 1.5:
            sigma = sigma / 1000.0
        return sigma >= self.min_sigma

    def is_active_layer(self, layer_idx: int) -> bool:
        lo, hi = self.active_layers
        return lo <= layer_idx < hi

    def _ids_on(self, hw: int, device: torch.device) -> torch.Tensor | None:
        if hw <= 0:
            return None
        key = f"{device}:{hw}"
        cached = self._device_ids.get(key)
        if cached is not None:
            return cached
        ids = self.region_ids
        if ids.numel() != hw:
            # Resample nearest if latent grid differs from initial target grid.
            gh_src, gw_src = self.grid_hw
            aspect = gw_src / max(1, gh_src)
            gh = max(1, round((hw / max(0.1, aspect)) ** 0.5))
            gw = max(1, hw // gh)
            if gh * gw != hw:
                return None
            grid = ids.view(1, 1, gh_src, gw_src).float()
            ids = F.interpolate(grid, size=(gh, gw), mode="nearest")[0, 0].to(torch.int16).reshape(-1)
        on_dev = ids.to(device=device)
        self._device_ids[key] = on_dev
        return on_dev

    def build_step_mask(
        self,
        hw: int,
        total_q: int,
        total_k: int,
        *,
        base_mask: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Build ``(B_or_1, 1, total_q, total_k)`` additive attention mask for one DiT step."""
        ids = self._ids_on(hw, device)
        if ids is None or total_q < hw or total_k < hw:
            return base_mask
        # Cross-character block: both tokens belong to valid character regions and region_p != region_q
        valid_p = (ids >= 0).unsqueeze(1)          # (HW, 1)
        valid_q = (ids >= 0).unsqueeze(0)          # (1, HW)
        diff_char = ids.unsqueeze(1) != ids.unsqueeze(0)
        cross_block = valid_p & valid_q & diff_char  # (HW, HW)
        if not bool(cross_block.any()):
            return base_mask

        mask_dtype = dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        full = torch.zeros((1, 1, total_q, total_k), device=device, dtype=mask_dtype)
        full[0, 0, :hw, :hw].masked_fill_(cross_block, -self.neg_bias)
        if base_mask is not None:
            full = full + base_mask.to(device=device, dtype=mask_dtype)
        return full
