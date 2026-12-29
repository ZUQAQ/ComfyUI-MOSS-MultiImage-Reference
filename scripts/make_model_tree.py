"""Render the model directory tree shown in README.md / MODELS.md.

Usage:
    python scripts/make_model_tree.py

Requires Pillow. Uses Windows Microsoft YaHei when available and falls back to
common CJK fonts, so the generated PNG renders Chinese text correctly.
"""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "models-tree.png"

WIDTH = 1800
ROW_H = 44
HEADER_H = 190
FOOTER_H = 150


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    # ``msyhbd.ttc`` renders some CJK glyphs clipped with some Pillow/Freetype
    # builds; the regular face plus a thin stroke is reliable for headings.
    candidates += [windir / "Fonts" / "msyh.ttc", windir / "Fonts" / "simhei.ttf"]
    candidates += [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


# (label, kind, note, children)
# kind: dir / required / optional / generated
TREE = (
    "ComfyUI/",
    "dir",
    "",
    (
        (
            "models/",
            "dir",
            "模型根目录（若用 extra_model_paths，映射到共享 models 下同名子目录）",
            (
                (
                    "diffusion_models/",
                    "dir",
                    "",
                    (
                        (
                            "moss_image_sft_int8_convrot.safetensors",
                            "required",
                            "必需 · 5.16 GB",
                            (),
                        ),
                    ),
                ),
                (
                    "text_encoders/",
                    "dir",
                    "",
                    (
                        (
                            "qwen3.5_9b_w4a8_gptq.safetensors",
                            "required",
                            "必需 · 7.00 GB",
                            (),
                        ),
                    ),
                ),
                (
                    "vae/",
                    "dir",
                    "",
                    (
                        (
                            "flux2-vae_small.safetensors",
                            "required",
                            "必需 · 238 MB",
                            (),
                        ),
                    ),
                ),
                (
                    "snapref_moss/",
                    "dir",
                    "",
                    (
                        (
                            "snapref_moss_v1_pre1.safetensors",
                            "required",
                            "必需 · 347 MB",
                            (),
                        ),
                    ),
                ),
                (
                    "loras/",
                    "dir",
                    "",
                    (
                        (
                            "moss_image_sft_pose_control_lora.safetensors",
                            "optional",
                            "可选 · 277 MB（骨架控制）",
                            (),
                        ),
                    ),
                ),
                (
                    "moss_parts/",
                    "dir",
                    "v2.0.0 全能识别与精修模型（按需安装）",
                    (
                        (
                            "grounding_dino_base/",
                            "dir",
                            "v2 推荐 · 开放词汇精准检测",
                            (
                                ("config.json / tokenizer / preprocessor_config.json", "optional", "", ()),
                                ("model.safetensors", "optional", "可选 · 894 MB（GroundingDINO-base）", ()),
                            ),
                        ),
                        (
                            "florence2_large/",
                            "dir",
                            "v2 推荐 · 微软全能视觉定位",
                            (
                                ("config.json / *.py / tokenizer / preprocessor_config.json", "optional", "", ()),
                                ("model.safetensors", "optional", "可选 · 1.54 GB（Florence-2-large）", ()),
                            ),
                        ),
                        (
                            "sam2.1_base_plus/",
                            "dir",
                            "v2 推荐 · 像素精修 & 点选抠图（兼容 sam2.1_tiny）",
                            (
                                ("config.json / preprocessor_config.json / processor_config.json", "optional", "", ()),
                                ("model.safetensors", "optional", "可选 · 324 MB（SAM2.1 Base+）", ()),
                            ),
                        ),
                        (
                            "face_parsing/",
                            "dir",
                            "v2 混合识别 · 五官像素核验（防背面误判脸）",
                            (
                                ("config.json / preprocessor_config.json", "optional", "", ()),
                                ("model.safetensors", "optional", "可选 · 323 MB（面部五官解析）", ()),
                            ),
                        ),
                        (
                            "segformer_b2_clothes/  &  birefnet_lite/",
                            "dir",
                            "可选兼容 · 服装解析 / 前景抠图（离线兜底）",
                            (),
                        ),
                    ),
                ),
                (
                    "wd14_tagger/",
                    "dir",
                    "",
                    (
                        ("wd-v1-4-moat-tagger-v2.onnx", "optional", "可选 · 311 MB（外观标签）", ()),
                        ("wd-v1-4-moat-tagger-v2.csv", "optional", "", ()),
                    ),
                ),
                (
                    "moss_character_presets/",
                    "generated",
                    "运行时自动生成（characters/ 独立特征 · presets/ 组合配置 · feature_groups.json）",
                    (),
                ),
            ),
        ),
    ),
)


def flatten(node, depth=0, rows=None, parent=None):
    if rows is None:
        rows = []
    label, kind, note, children = node
    entry = {
        "label": label,
        "kind": kind,
        "note": note,
        "depth": depth,
        "children": [],
        "parent": parent,
    }
    rows.append(entry)
    if parent is not None:
        parent["children"].append(entry)
    for child in children:
        flatten(child, depth + 1, rows, entry)
    return rows


def main() -> None:
    rows = flatten(TREE)
    height = HEADER_H + len(rows) * ROW_H + FOOTER_H
    img = Image.new("RGB", (WIDTH, height), "#0b1220")
    d = ImageDraw.Draw(img)

    title = font(50, bold=True)
    sub = font(25)
    mono = font(26)
    badge_font = font(21, bold=True)
    small = font(20)

    d.text(
        (64, 42),
        "MOSS 角色预设 v2.0.0 · 模型目录树",
        font=title,
        fill="#f8fafc",
        stroke_width=1,
        stroke_fill="#f8fafc",
    )
    d.text(
        (66, 112),
        "文件放到 ComfyUI/models/ 下对应的子目录；文件名必须保持一致。",
        font=sub,
        fill="#94a3b8",
    )

    # Legend
    lx = 1260
    for text, color in (
        ("必需", "#fb923c"),
        ("可选", "#60a5fa"),
        ("自动生成", "#34d399"),
    ):
        tw = d.textlength(text, font=badge_font)
        d.rounded_rectangle((lx, 62, lx + tw + 34, 106), 12, fill="#111c31", outline=color, width=2)
        d.text((lx + 17, 70), text, font=badge_font, fill=color)
        lx += tw + 52

    d.line((60, HEADER_H - 18, WIDTH - 60, HEADER_H - 18), fill="#1e293b", width=2)

    colors = {
        "dir": ("#93c5fd", "#16233a", "#334155"),
        "required": ("#fdba74", "#2a1b10", "#9a3412"),
        "optional": ("#93c5fd", "#122238", "#1e3a5f"),
        "generated": ("#86efac", "#122a20", "#166534"),
    }
    badge_text = {"required": "必需", "optional": "可选", "generated": "自动生成"}

    # Assign y positions.
    for i, row in enumerate(rows):
        row["y"] = HEADER_H + i * ROW_H + 10

    # Draw connectors parent -> children and vertical trunks.
    def draw_edges(node, x0, step=40):
        y = node["y"]
        for child in node["children"]:
            cy = child["y"]
            xv = x0 + 18
            d.line((xv, y + 20, xv, cy + 20), fill="#475569", width=3)
            d.line((xv, cy + 20, xv + step - 18, cy + 20), fill="#475569", width=3)
            draw_edges(child, xv + step - 18, step)

    draw_edges(rows[0], 64)

    # Draw rows.
    for row in rows:
        depth = row["depth"]
        x = 82 + depth * 40
        y = row["y"]
        kind = row["kind"]
        fg, bg, outline = colors[kind]
        label = row["label"]
        # Row pill
        if kind != "dir":
            d.rounded_rectangle(
                (x - 8, y - 3, WIDTH - 66, y + ROW_H - 12),
                10,
                fill=bg,
                outline=outline,
                width=1,
            )
        else:
            # Subtle folder heading bar
            d.line((x - 8, y + ROW_H - 10, WIDTH - 66, y + ROW_H - 10), fill="#1e293b", width=1)
        d.text((x, y + 1), label, font=mono, fill=fg if kind == "dir" else "#e2e8f0")

        if kind in badge_text:
            bw = d.textlength(badge_text[kind], font=badge_font)
            bx = WIDTH - 84 - bw - 26
            d.rounded_rectangle(
                (bx, y + 4, bx + bw + 26, y + 33),
                10,
                fill=bg,
                outline=outline,
                width=2,
            )
            d.text((bx + 13, y + 8), badge_text[kind], font=badge_font, fill=fg)
        if row["note"]:
            note = row["note"]
            tw = d.textlength(note, font=small)
            nx = WIDTH - 84 - tw
            if kind == "generated":
                badge_w = d.textlength(badge_text[kind], font=badge_font) + 26
                nx = WIDTH - 84 - badge_w - 18 - tw
                d.text((nx, y + 9), note, font=small, fill="#86efac")
            elif kind == "dir":
                d.text((nx, y + 9), note, font=small, fill="#94a3b8")
            else:
                # put note to the left of the badge
                d.text((nx - 72, y + 9), note, font=small, fill="#cbd5e1")

    fy = height - FOOTER_H + 26
    d.line((60, fy - 16, WIDTH - 60, fy - 16), fill="#1e293b", width=2)
    d.text(
        (64, fy),
        "必需：统一工作流的默认加载文件。可选：不装也能运行，自动退回规则识别 / 手动遮罩。",
        font=small,
        fill="#cbd5e1",
    )
    d.text(
        (64, fy + 36),
        "ComfyUI Desktop 的共享模型目录：把以上 models/ 下的子目录放到 extra_model_paths 指向的 models 根目录即可。",
        font=small,
        fill="#94a3b8",
    )
    d.text(
        (64, fy + 72),
        "完整下载命令与 Hugging Face 链接见仓库根目录 MODELS.md。",
        font=small,
        fill="#94a3b8",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print(f"saved {OUT} ({img.width}x{img.height})")


if __name__ == "__main__":
    main()
