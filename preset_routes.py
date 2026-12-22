import asyncio
import ctypes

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

    vram = vram_total or 0
    if vram >= 22:
        recommended = {"token_per_image": 1024, "width": 1024, "height": 1536, "steps": 28}
    elif vram >= 14:
        recommended = {"token_per_image": 768, "width": 832, "height": 1216, "steps": 28}
    elif vram >= 9:
        recommended = {"token_per_image": 512, "width": 832, "height": 1216, "steps": 24}
    else:
        recommended = {"token_per_image": 320, "width": 640, "height": 960, "steps": 20}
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
        return web.json_response({
            "face_available": bool(face_dir()),
            "model_available": available,
            "model_dir": auto_parts_model.model_dir(),
            "fallback": "fine",
            "backends": backends,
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

    server._moss_character_presets_route = True
