import asyncio
import ctypes
import sys
import urllib.parse

from aiohttp import web

from .feature_prompts import (
    delete_preset_prompts,
    fill_preset_prompts,
    load_preset_prompts,
    rename_preset_prompts,
    save_preset_prompts,
)
from .nodes import _directories, _existing
from .preset_summary import summarize_preset
from .unified_presets import NEW_PRESET, rename_preset


def _ram_gb():
    try:
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / 1024 ** 3, 1), round(status.ullAvailPhys / 1024 ** 3, 1)
    except (AttributeError, OSError, ValueError):
        pass
    return None, None


def device_report():
    """Best-effort hardware probe used to recommend generation settings."""
    gpu = None
    vram_total = None
    vram_free = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info(0)
            vram_total = round(total / 1024 ** 3, 1)
            vram_free = round(free / 1024 ** 3, 1)
    except (ImportError, RuntimeError, OSError):
        pass
    ram_total, ram_free = _ram_gb()

    from .model_bridge import MEMORY_8G_LAYER, MEMORY_AUTO

    vram = vram_total or 0
    if vram >= 22:
        recommended = {"token_per_image": 1024, "width": 1024, "height": 1536, "steps": 28, "memory_mode": MEMORY_AUTO}
    elif vram >= 14:
        recommended = {"token_per_image": 768, "width": 832, "height": 1216, "steps": 28, "memory_mode": MEMORY_AUTO}
    elif vram >= 10:
        recommended = {"token_per_image": 512, "width": 832, "height": 1216, "steps": 24, "memory_mode": MEMORY_AUTO}
    else:
        recommended = {"token_per_image": 320, "width": 640, "height": 960, "steps": 20, "memory_mode": MEMORY_8G_LAYER}
    return {
        "gpu": gpu,
        "vram_total_gb": vram_total,
        "vram_free_gb": vram_free,
        "ram_total_gb": ram_total,
        "ram_free_gb": ram_free,
        "recommended": recommended,
    }


def segment_parts_report(relative: str, quality: str = "fast", names=None, backend: str = "") -> dict:
    """Coarse part masks for one input image, returned as PNG base64."""
    import base64
    import io

    import numpy as np
    from PIL import Image

    from .auto_parts import PART_NAMES, segment_parts
    from .reference_cards import _input_path

    requested = [str(name).strip() for name in (names or []) if str(name or "").strip()]
    if not requested:
        requested = list(PART_NAMES)

    path = _input_path(relative)
    image = Image.open(path).convert("RGB")
    arr = np.asarray(image, dtype=np.uint8)
    from . import auto_parts_multi

    requested_backend = str(backend or "").strip()
    used = ""
    if requested_backend in ("", "auto"):
        if quality == "model" and auto_parts_multi.available("clothes"):
            requested_backend = "clothes"
        else:
            requested_backend = ""
    if requested_backend:
        if not auto_parts_multi.available(requested_backend):
            raise ValueError(auto_parts_multi.unavailable_hint(requested_backend))
        parts, uncovered, used = auto_parts_multi.segment_backend(arr, requested, requested_backend)
    else:
        parts = segment_parts(arr, requested, quality)
        uncovered = [name for name in requested if name not in parts]
    uncovered = [name for name in requested if name not in parts]
    encoded = {}
    for name, mask in parts.items():
        buffer = io.BytesIO()
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(buffer, format="PNG")
        encoded[name] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "size": [int(image.width), int(image.height)],
        "parts": encoded,
        "uncovered": uncovered,
        "backend_used": used,
    }


def reference_budget(raw, subject_only=False):
    import torch
    from .reference_cards import collect_card_sources, parse_cards
    from .feature_prepare import prepare_sources

    sources = collect_card_sources(parse_cards(raw), subject_only=subject_only)
    if not sources:
        raise ValueError("请先添加参考图并选择要保存的特征。")
    prepared = prepare_sources(sources)
    counts = [torch.cat([s[2] for s in img.selections]).unique().numel() for img in prepared]
    return {"required": max(counts), "total": sum(counts)}


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


def _check_same_origin(request) -> web.Response | None:
    """Defense-in-depth against cross-site browser requests (CSRF) targeting local ComfyUI routes."""
    origin = (request.headers.get("Origin") or "").strip()
    if not origin or origin == "null":
        # Non-browser clients (no Origin) or local Electron file:// webview ("null")
        return None
    try:
        parsed = urllib.parse.urlparse(origin)
    except ValueError:
        return web.json_response({"ok": False, "error": "非法请求来源 (Origin)。"}, status=403)
    req_host = (request.host or "").split(":")[0].strip().lower()
    orig_host = (parsed.hostname or "").strip().lower()
    orig_netloc = (parsed.netloc or "").strip().lower()
    if orig_netloc == (request.host or "").strip().lower():
        return None
    if orig_host and orig_host == req_host:
        return None
    return web.json_response({"ok": False, "error": "拒绝跨站请求 (Cross-Origin Request Blocked)。"}, status=403)


async def _handle_feature_manage(request):
    from .character_store import delete_feature_file, rename_feature_file, set_feature_prompt

    directory, _ = _directories()
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("请求格式不正确。")
        action = str(data.get("action") or "").strip()
        character = str(data.get("character") or "").strip()
        if action == "rename":
            old_feature = str(data.get("old_feature") or data.get("feature") or "").strip()
            new_feature = str(data.get("new_feature") or "").strip()
            res = await asyncio.to_thread(
                rename_feature_file, directory, character, old_feature, new_feature
            )
            return web.json_response({"ok": True, **res})
        if action == "set_prompt":
            feature = str(data.get("feature") or "").strip()
            prompt = str(data.get("prompt") or "")
            res = await asyncio.to_thread(
                set_feature_prompt, directory, character, feature, prompt
            )
            return web.json_response({"ok": True, "feature": res})
        if action == "delete":
            feature = str(data.get("feature") or "").strip()
            res = await asyncio.to_thread(delete_feature_file, directory, character, feature)
            return web.json_response({"ok": True, **res})
        raise ValueError(f"不支持的特征操作：{action}")
    except FileExistsError as exc:
        return web.json_response({"error": str(exc)}, status=409)
    except FileNotFoundError as exc:
        return web.json_response({"error": str(exc)}, status=404)
    except (ValueError, OSError) as exc:
        return web.json_response({"error": str(exc)}, status=400)


async def _handle_segment_points(request):
    """Interactive SAM2.1 point-prompt segmentation (positive=1, negative=0)."""
    import base64
    import io
    import numpy as np
    from PIL import Image, ImageOps
    from . import auto_parts_multi as apm
    from .reference_cards import _input_path

    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("请求格式不正确。")
        relative = str(data.get("file") or "").strip()
        if not relative:
            raise ValueError("缺少参考图片路径。")
        raw_points = data.get("points")
        raw_labels = data.get("labels")
        if not isinstance(raw_points, list) or not isinstance(raw_labels, list) or not raw_points or len(raw_points) != len(raw_labels):
            raise ValueError("请提供有效的点选坐标与正负标签。")
        if len(raw_points) > 64:
            raise ValueError("单次点选提示不能超过 64 个点。")
        points = [(int(round(float(p[0]))), int(round(float(p[1])))) for p in raw_points]
        labels = [1 if int(lbl) > 0 else 0 for lbl in raw_labels]
        if not apm.available("sam2"):
            raise ValueError("未安装 SAM2.1 模型，请将 sam2.1_base_plus 或 sam2.1_tiny 放入 models/moss_parts/。")

        path = _input_path(relative)

        def _run():
            with Image.open(path) as src:
                img = ImageOps.exif_transpose(src).convert("RGB")
                arr = np.asarray(img, dtype=np.uint8)
            mask = apm.sam2_points(arr, points, labels)
            buf = io.BytesIO()
            Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(buf, format="PNG")
            return [int(arr.shape[1]), int(arr.shape[0])], base64.b64encode(buf.getvalue()).decode("ascii")

        size, encoded = await asyncio.to_thread(_run)
        return web.json_response({"ok": True, "size": size, "mask": encoded})
    except (ValueError, TypeError, IndexError, OSError, RuntimeError) as exc:
        return web.json_response({"error": str(exc)}, status=400)


async def _handle_discover_features(request):
    """Analyze reference images and propose salient character features (group or per-image)."""
    from PIL import Image, ImageOps
    from .reference_cards import _input_path
    from .vlm_mask_painter import discover_group_features, discover_per_image_features

    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("请求格式不正确。")
        raw_files = data.get("files")
        if not isinstance(raw_files, list) or not raw_files:
            raise ValueError("当前分组没有可分析的参考图片。")
        clean_files = [str(f).strip() for f in raw_files if str(f or "").strip()][:12]
        if not clean_files:
            raise ValueError("当前分组没有有效的参考图片路径。")
        max_features = max(1, min(8, int(data.get("max_features") or 8)))
        per_image_mode = bool(data.get("per_image"))
        paths = [(rel, _input_path(rel)) for rel in clean_files]

        def _run():
            loaded = []
            for rel, p in paths:
                with Image.open(p) as src:
                    loaded.append((rel, ImageOps.exif_transpose(src).convert("RGB").copy()))
            if per_image_mode:
                return discover_per_image_features(loaded, max_features=max_features)
            return discover_group_features([img for _, img in loaded], max_features=max_features)

        result = await asyncio.to_thread(_run)
        return web.json_response({"ok": True, **result})
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        return web.json_response({"error": str(exc)}, status=400)


async def _handle_feature_groups(request):
    from .character_store import (
        add_features_to_group,
        assign_feature_group,
        create_feature_group,
        delete_feature_group,
        remove_feature_from_group,
        rename_feature_group,
        update_group_preview,
    )

    directory, _ = _directories()
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("请求格式不正确。")
        action = str(data.get("action") or "").strip()
        if action == "create":
            previews = data.get("previews") if isinstance(data.get("previews"), list) else None
            res = await asyncio.to_thread(
                create_feature_group, directory, str(data.get("name") or "").strip(), previews=previews
            )
            return web.json_response({"ok": True, "group": res})
        if action == "rename":
            res = await asyncio.to_thread(
                rename_feature_group,
                directory,
                str(data.get("old_name") or "").strip(),
                str(data.get("new_name") or "").strip(),
            )
            return web.json_response({"ok": True, "group": res})
        if action == "delete":
            res = await asyncio.to_thread(
                delete_feature_group, directory, str(data.get("name") or "").strip()
            )
            return web.json_response({"ok": True, **res})
        if action == "add_features":
            raw_ids = data.get("feature_ids")
            if not isinstance(raw_ids, list):
                raise ValueError("请提供要添加的特征列表。")
            res = await asyncio.to_thread(
                add_features_to_group,
                directory,
                str(data.get("name") or data.get("group") or "").strip(),
                [str(x) for x in raw_ids],
            )
            return web.json_response({"ok": True, **res})
        if action == "remove_feature":
            res = await asyncio.to_thread(
                remove_feature_from_group,
                directory,
                str(data.get("name") or data.get("group") or "").strip(),
                str(data.get("character") or "").strip(),
                str(data.get("feature") or "").strip(),
            )
            return web.json_response({"ok": True, **res})
        if action == "assign":
            previews = data.get("previews") if isinstance(data.get("previews"), list) else None
            res = await asyncio.to_thread(
                assign_feature_group,
                directory,
                str(data.get("character") or "").strip(),
                str(data.get("feature") or "").strip(),
                str(data.get("group") or "").strip(),
                previews=previews,
            )
            return web.json_response({"ok": True, **res})
        if action in ("cycle_preview", "set_preview", "add_preview", "remove_preview"):
            sub = action.split("_", 1)[0]
            res = await asyncio.to_thread(
                update_group_preview,
                directory,
                str(data.get("name") or "").strip(),
                action=sub,
                delta=int(data.get("delta") or 1),
                index=data.get("index"),
                preview_ref=str(data.get("preview_ref") or "").strip(),
            )
            return web.json_response({"ok": True, "group": res})
        raise ValueError(f"不支持的特征分组操作：{action}")
    except FileExistsError as exc:
        return web.json_response({"error": str(exc)}, status=409)
    except FileNotFoundError as exc:
        return web.json_response({"error": str(exc)}, status=404)
    except (ValueError, OSError, TypeError) as exc:
        return web.json_response({"error": str(exc)}, status=400)


def register_preset_routes():
    from server import PromptServer

    server = getattr(PromptServer, "instance", None)
    if server is None or getattr(server, "_moss_character_presets_route", False):
        return

    @server.routes.get("/moss_character/preset_details")
    async def details(request):
        directory, _ = _directories()
        presets = [p.name for p in sorted(directory.glob("*.safetensors")) if p.is_file()]
        options = [NEW_PRESET, *presets]
        name = request.query.get("preset", "")
        if not name or name == NEW_PRESET:
            return web.json_response({"options": options, "preset": None})
        try:
            path = _existing(directory, name)
            if not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError("preset points outside the configured directory")
            info = await asyncio.to_thread(summarize_preset, path)
            info = {**info, "prompts": await asyncio.to_thread(load_preset_prompts, directory, name)}
        except FileNotFoundError:
            return web.json_response({"error": "预设文件不存在。", "options": options}, status=404)
        except (ValueError, OSError):
            return web.json_response({"error": "无法读取预设，请检查文件或重新预热。"}, status=400)
        return web.json_response({"options": options, "preset": {"name": name, **info}})

    @server.routes.post("/moss_character/feature_prompts")
    async def feature_prompts(request):
        directory, _ = _directories()
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise ValueError("请求格式不正确。")
            name = str(data.get("preset") or "").strip()
            if not name or name == NEW_PRESET:
                raise ValueError("请先选择已有预设。")
            prompts = data.get("prompts")
            if not isinstance(prompts, dict):
                raise ValueError("特征提示词必须是按特征名分组的对象。")
            path = _existing(directory, name)
            if not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError("preset points outside the configured directory")
            info = await asyncio.to_thread(summarize_preset, path)
            allowed = {feature["name"] for feature in info.get("features", [])}
            unknown = sorted(set(prompts) - allowed)
            if unknown:
                raise ValueError("预设中不存在这些特征：" + "、".join(unknown))
            saved = await asyncio.to_thread(save_preset_prompts, directory, name, prompts)
            return web.json_response({"prompts": saved})
        except FileNotFoundError:
            return web.json_response({"error": "预设文件不存在。"}, status=404)
        except (ValueError, OSError, TypeError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/moss_character/reference_appearance")
    async def reference_appearance(request):
        from dataclasses import replace
        import folder_paths

        from .project_mode import SUBJECT, subject_name
        from .reference_appearance import describe_sources
        from .reference_cards import collect_card_sources, feature_categories, parse_cards

        def backfill(data):
            directory, adapters = _directories()
            name = data.get("preset")
            path = _existing(directory, name)
            if not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError("预设超出配置目录。")
            features = {item["name"] for item in summarize_preset(path)["features"]}
            simple = data.get("subject_only") is True
            cards = parse_cards(data["cards"])
            categories = feature_categories(cards)
            sources = collect_card_sources(cards, subject_only=simple)
            if simple:
                target = subject_name(features)
                categories.setdefault(target, "角色")
                sources = tuple(replace(source, name=target) for source in sources if source.name == SUBJECT)
            current = load_preset_prompts(directory, path.name)
            matching = [source for source in sources if source.name in features]
            if not matching:
                raise ValueError("请连接当前预设的原始参考图，并在参考图节点中选择文件。")
            pending = [source for source in matching if source.name not in current]
            if pending:
                generated = describe_sources(
                    pending, folder_paths.models_dir, adapters.parent, categories=categories
                )
                added = fill_preset_prompts(directory, path.name, generated)
                if not added:
                    raise ValueError("参考图中未识别到可靠的外观标签。")
                current.update(added)
            return {"prompts": current, "added": list(set(current) & {source.name for source in pending})}

        try:
            data = await request.json()
            if not isinstance(data, dict) or not isinstance(data.get("preset"), str) or not isinstance(data.get("cards"), str):
                raise ValueError("请提供当前预设和参考图卡片。")
            return web.json_response(await asyncio.to_thread(backfill, data))
        except (ValueError, OSError, TypeError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/moss_character/reference_budget")
    async def budget(request):
        try:
            data = await request.json()
            if not isinstance(data, dict) or not isinstance(data.get("cards"), str):
                raise ValueError("参考图数据格式有误。")
            return web.json_response(await asyncio.to_thread(reference_budget, data["cards"], data.get("subject_only") is True))
        except (ValueError, OSError, RuntimeError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.get("/moss_character/device")
    async def device(request):
        return web.json_response(await asyncio.to_thread(device_report))

    @server.routes.post("/moss_character/rename_preset")
    async def rename(request):
        directory, _ = _directories()
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise ValueError("请求格式不正确。")
            name = await asyncio.to_thread(rename_preset, directory,
                                           str(data.get("preset") or ""), str(data.get("name") or ""))
            await asyncio.to_thread(rename_preset_prompts, directory,
                                    str(data.get("preset") or ""), name)
            return web.json_response({"name": name})
        except FileExistsError:
            return web.json_response({"error": "角色名已存在，请换一个名字。"}, status=409)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": f"改名失败：{exc}"}, status=400)

    @server.routes.post("/moss_character/delete_preset")
    async def delete_preset(request):
        directory, _ = _directories()

        def options():
            names = [p.name for p in sorted(directory.glob("*.safetensors")) if p.is_file()]
            return [NEW_PRESET, *names]

        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "请求格式不正确。"}, status=400)
        name = str((data or {}).get("preset") or "").strip()
        if not name or name == NEW_PRESET:
            return web.json_response({"error": "请先选中要删除的预设文件。", "options": options()}, status=400)
        if not name.lower().endswith(".safetensors"):
            return web.json_response({"error": "只能删除 .safetensors 预设文件。", "options": options()}, status=400)
        try:
            path = _existing(directory, name)
            target = path.resolve()
            root = directory.resolve()
            if not target.is_relative_to(root) or not target.is_file():
                raise ValueError("preset points outside the configured directory")
            await asyncio.to_thread(target.unlink)
            await asyncio.to_thread(delete_preset_prompts, directory, name)
        except FileNotFoundError:
            return web.json_response({"error": "预设文件不存在。", "options": options()}, status=404)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": f"删除失败：{exc}", "options": options()}, status=400)
        return web.json_response({"ok": True, "deleted": name, "options": options()})

    @server.routes.get("/moss_character/segment_info")
    async def segment_info(request):
        from . import auto_parts_model, auto_parts_multi

        available = await asyncio.to_thread(auto_parts_model.available)
        backends = await asyncio.to_thread(auto_parts_multi.backends_report)
        from .preprocess import face_dir
        from .vlm_mask_painter import vlm_painter_status
        return web.json_response({
            "face_available": bool(face_dir()),
            "model_available": available,
            "model_dir": auto_parts_model.model_dir(),
            "fallback": "fine",
            "backends": backends,
            "vlm": vlm_painter_status(),
        })

    @server.routes.get("/moss_character/scope_library")
    async def scope_library(request):
        from .scope_image_library import list_scope_images

        try:
            kind = request.query.get("kind", "input")
            return web.json_response({"images": await asyncio.to_thread(list_scope_images, kind, request.query.get("query", ""))})
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/moss_character/scope_layers")
    async def scope_layers(request):
        from .scope_prompt_layers import generate_prompt_layers

        try:
            data = await request.json()
            result = await asyncio.to_thread(generate_prompt_layers, data)
            return web.json_response(result)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/moss_character/recognize")
    async def recognize_one(request):
        from .preprocess import recognize
        try:
            result = await asyncio.to_thread(recognize, await request.json())
            return web.json_response(result)
        except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/moss_character/segment")
    async def segment(request):
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "请求格式不正确。"}, status=400)
        relative = str((data or {}).get("file") or "").strip()
        if not relative:
            return web.json_response({"error": "缺少参考图片路径。"}, status=400)
        try:
            names = (data or {}).get("features") or []
            if not isinstance(names, list):
                names = []
            result = await asyncio.to_thread(
                segment_parts_report,
                relative,
                str((data or {}).get("quality") or "fast"),
                [str(name) for name in names],
                str((data or {}).get("backend") or ""),
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except (OSError, ImportError) as exc:
            return web.json_response({"error": f"识别失败：{exc}"}, status=400)
        return web.json_response(result)

    @server.routes.get("/moss_character/library")
    async def library_index(request):
        from .character_store import list_library
        from .kv_distill import DISTILL_LABELS, DISTILL_MODES

        directory, _ = _directories()
        try:
            data = await asyncio.to_thread(list_library, directory)
            data["distill_modes"] = [{"id": m, "label": DISTILL_LABELS[m]} for m in DISTILL_MODES]
            return web.json_response(data)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/moss_character/characters")
    async def manage_characters(request):
        from .character_store import create_character, delete_character, rename_character

        directory, _ = _directories()
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise ValueError("请求格式不正确。")
            action = str(data.get("action") or "create").strip()
            if action == "create":
                meta = await asyncio.to_thread(
                    create_character, directory, str(data.get("name") or ""), str(data.get("notes") or "")
                )
                return web.json_response({"ok": True, "character": meta})
            if action == "rename":
                meta = await asyncio.to_thread(
                    rename_character, directory, str(data.get("old_name") or ""), str(data.get("new_name") or "")
                )
                return web.json_response({"ok": True, "character": meta})
            if action == "delete":
                res = await asyncio.to_thread(delete_character, directory, str(data.get("name") or ""))
                return web.json_response({"ok": True, **res})
            raise ValueError(f"不支持的角色操作：{action}")
        except FileExistsError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/moss_character/features/distill")
    async def feature_distill_route(request):
        from .character_store import delete_feature_file, distill_stored_feature

        directory, _ = _directories()
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise ValueError("请求格式不正确。")
            action = str(data.get("action") or "distill").strip()
            character = str(data.get("character") or "").strip()
            feature = str(data.get("feature") or "").strip()
            if action == "delete":
                res = await asyncio.to_thread(delete_feature_file, directory, character, feature)
                return web.json_response({"ok": True, **res})
            mode = str(data.get("mode") or "fp8_e4m3").strip()
            keep_backup = data.get("keep_backup", True) is not False
            res = await asyncio.to_thread(
                distill_stored_feature, directory, character, feature, action, mode=mode, keep_backup=keep_backup
            )
            return web.json_response({"ok": True, **res})
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/moss_character/features/manage")
    async def feature_manage_route(request):
        mod = sys.modules.get(__name__)
        fn = getattr(mod, "_handle_feature_manage", _handle_feature_manage)
        return await fn(request)

    @server.routes.post("/moss_character/segment_points")
    async def segment_points_route(request):
        mod = sys.modules.get(__name__)
        fn = getattr(mod, "_handle_segment_points", _handle_segment_points)
        return await fn(request)

    @server.routes.post("/moss_character/discover_features")
    async def discover_features_route(request):
        mod = sys.modules.get(__name__)
        fn = getattr(mod, "_handle_discover_features", _handle_discover_features)
        return await fn(request)

    @server.routes.post("/moss_character/features/groups")
    async def feature_groups_route(request):
        mod = sys.modules.get(__name__)
        fn = getattr(mod, "_handle_feature_groups", _handle_feature_groups)
        return await fn(request)

    @server.routes.post("/moss_character/presets/config")
    async def preset_config_route(request):
        from .character_store import (
            delete_preset_config,
            evaluate_config_summary,
            load_preset_config,
            save_preset_config,
        )

        directory, _ = _directories()
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise ValueError("请求格式不正确。")
            action = str(data.get("action") or "save").strip()
            name = str(data.get("name") or "").strip()
            if action == "load":
                cfg = await asyncio.to_thread(load_preset_config, directory, name)
                summary = await asyncio.to_thread(evaluate_config_summary, directory, cfg)
                return web.json_response({"ok": True, "config": summary})
            if action == "save":
                cfg = await asyncio.to_thread(save_preset_config, directory, name, data.get("config") or data)
                summary = await asyncio.to_thread(evaluate_config_summary, directory, cfg)
                return web.json_response({"ok": True, "config": summary})
            if action == "delete":
                res = await asyncio.to_thread(delete_preset_config, directory, name)
                return web.json_response({"ok": True, **res})
            raise ValueError(f"不支持的预设配置操作：{action}")
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/moss_character/presets/split_legacy")
    async def split_legacy_route(request):
        from .character_store import split_legacy_preset

        directory, _ = _directories()
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise ValueError("请求格式不正确。")
            res = await asyncio.to_thread(
                split_legacy_preset,
                directory,
                str(data.get("legacy_name") or "").strip(),
                character_name=str(data.get("character_name") or "").strip(),
                preset_config_name=str(data.get("preset_config_name") or "").strip(),
                overwrite=bool(data.get("overwrite", False)),
            )
            return web.json_response({"ok": True, **res})
        except FileExistsError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except (ValueError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.get("/moss_character/dev/mtime")
    async def dev_mtime_route(_request):
        from .dev_reload import collect_dev_mtimes

        return web.json_response({"ok": True, "mtimes": collect_dev_mtimes()})

    @server.routes.post("/moss_character/dev/reload")
    async def dev_reload_route(_request):
        from .dev_reload import reload_moss_modules

        try:
            res = reload_moss_modules(package_name=__package__)
            return web.json_response(res, status=200 if res.get("ok") else 500)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @server.routes.get("/moss_character/instruction_context")
    async def get_instruction_context(request):
        try:
            from .instruction_context import load_session_context
            from .instruction_planner import has_runtime_api_key
            sid = request.rel_url.query.get("session_id", "default").strip() or "default"
            raw_limit = request.rel_url.query.get("limit", "16") or "16"
            try:
                limit = int(raw_limit)
            except (TypeError, ValueError):
                return web.json_response({"ok": False, "error": "limit 参数必须为整数。"}, status=400)
            turns, source = load_session_context(sid, max_turns=max(1, min(limit, 64)), low_ram=True)
            return web.json_response({
                "ok": True,
                "session_id": sid,
                "source": source,
                "turns": turns,
                "has_api_key": has_runtime_api_key(sid),
            })
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception:
            return web.json_response({"ok": False, "error": "读取对话上下文失败。"}, status=500)

    @server.routes.post("/moss_character/instruction_context")
    async def manage_instruction_context(request):
        blocked = _check_same_origin(request)
        if blocked is not None:
            return blocked
        try:
            from .instruction_context import clear_session_context
            body = await request.json()
            if not isinstance(body, dict):
                return web.json_response({"ok": False, "error": "请求体必须为 JSON 对象。"}, status=400)
            sid = str(body.get("session_id", "default") or "default").strip() or "default"
            action = str(body.get("action", "")).strip()
            if action == "clear":
                clear_session_context(sid)
                return web.json_response({"ok": True, "session_id": sid, "cleared": True})
            return web.json_response({"ok": False, "error": f"未知操作：{action}"}, status=400)
        except (ValueError, TypeError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception:
            return web.json_response({"ok": False, "error": "对话上下文操作失败。"}, status=500)

    @server.routes.post("/moss_character/instruction_api_key")
    async def manage_instruction_api_key(request):
        """Store or clear external VLM API key in process memory only so secrets are never written to workflow JSON or PNG metadata."""
        blocked = _check_same_origin(request)
        if blocked is not None:
            return blocked
        try:
            from .instruction_planner import set_runtime_api_key
            body = await request.json()
            if not isinstance(body, dict):
                return web.json_response({"ok": False, "error": "请求体必须为 JSON 对象。"}, status=400)
            sid = str(body.get("session_id", "default") or "default").strip() or "default"
            api_key = str(body.get("api_key", "") or "")
            configured = set_runtime_api_key(sid, api_key)
            return web.json_response({"ok": True, "session_id": sid, "configured": configured})
        except Exception:
            return web.json_response({"ok": False, "error": "设置会话密钥失败。"}, status=400)

    # Enforce same-origin check across all state-changing POST /moss_character/* endpoints.
    app_obj_guard = getattr(server, "app", None)
    if app_obj_guard is not None and not getattr(server, "_moss_csrf_middleware", False):
        @web.middleware
        async def _moss_origin_guard(request, handler):
            if request.method in ("POST", "PUT", "DELETE", "PATCH") and request.path.startswith("/moss_character/"):
                blocked = _check_same_origin(request)
                if blocked is not None:
                    return blocked
            return await handler(request)

        try:
            app_obj_guard.middlewares.append(_moss_origin_guard)
            server._moss_csrf_middleware = True
        except Exception:
            pass

    # Disable aggressive browser caching on MOSS frontend assets so plain F5 picks up edits.
    app_obj = getattr(server, "app", None)
    if app_obj is not None and not getattr(server, "_moss_nocache_middleware", False):
        @web.middleware
        async def _moss_nocache(request, handler):
            resp = await handler(request)
            if request.path.startswith("/extensions/ComfyUI-MossCharacterPreset/"):
                resp.headers["Cache-Control"] = "no-cache, must-revalidate"
            return resp

        try:
            app_obj.middlewares.append(_moss_nocache)
            server._moss_nocache_middleware = True
        except Exception:
            pass

    server._moss_character_presets_route = True
