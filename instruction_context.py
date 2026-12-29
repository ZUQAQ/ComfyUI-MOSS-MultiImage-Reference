"""Compact disk-backed multi-turn context store for MossInstructionEdit.

Stores only short text turns (no images/tensors) in JSONL files so multi-turn
editing context persists cleanly across turns and reloads. When RAM is low (or
a low-RAM memory mode is active), in-memory caching is bypassed/evicted and the
compact tail context is streamed directly from disk.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+")
_CONTEXT_LOCK = threading.RLock()
_MEM_CACHE: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict()
_MAX_MEM_SESSIONS = 8
_LOW_RAM_THRESHOLD_MB = 2048  # Switch to direct disk read when available RAM < 2 GB
_MAX_FIELD_CHARS = 180


def _sanitize_session_id(session_id: str) -> str:
    cleaned = _SAFE_SESSION_RE.sub("_", str(session_id or "").strip()).strip("_")
    return (cleaned[:64] or "default")


def _sessions_dir() -> Path:
    override = os.environ.get("MOSS_INSTRUCTION_SESSION_DIR", "").strip()
    if override:
        path = Path(override)
        path.mkdir(parents=True, exist_ok=True)
        return path
    try:
        from .nodes import _directories
        preset_dir, _ = _directories()
        path = Path(preset_dir) / "instruction_sessions"
    except Exception:
        path = Path(__file__).resolve().parent / ".instruction_sessions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def session_file_path(session_id: str) -> Path:
    base_dir = _sessions_dir().resolve()
    candidate = (base_dir / f"{_sanitize_session_id(session_id)}.jsonl").resolve()
    # Security best practice (FILES-001): enforce strict directory containment on session files.
    if not candidate.is_relative_to(base_dir):
        raise ValueError("非法会话 ID：路径超出允许的会话目录。")
    return candidate


def available_ram_mb() -> float | None:
    """Return approximate available system RAM in MiB, or None if unavailable."""
    try:
        if os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        kb = float(line.split()[1])
                        return kb / 1024.0
    except Exception:
        pass
    try:
        import psutil  # type: ignore
        return float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
    except Exception:
        return None


def should_read_from_disk(*, low_ram: bool = False, threshold_mb: float = _LOW_RAM_THRESHOLD_MB) -> bool:
    """Return True when context should be streamed from disk instead of held in RAM."""
    if low_ram:
        return True
    avail = available_ram_mb()
    return avail is not None and avail < float(threshold_mb)


def evict_memory_cache(session_id: str | None = None) -> None:
    with _CONTEXT_LOCK:
        if session_id is None:
            _MEM_CACHE.clear()
        else:
            _MEM_CACHE.pop(_sanitize_session_id(session_id), None)


def compact_turn_record(turn: dict[str, Any]) -> dict[str, Any]:
    """Strip any heavy fields and keep only compact text metadata for context."""
    def _clip(val: Any, limit: int = _MAX_FIELD_CHARS) -> str:
        s = " ".join(str(val or "").split())
        return s if len(s) <= limit else (s[: limit - 1] + "…")

    targets = []
    for t in turn.get("targets") or []:
        if isinstance(t, dict):
            lbl = _clip(t.get("label") or t.get("feature") or "", 32)
            act = _clip(t.get("action") or "", 16)
            if lbl:
                targets.append(f"{act}:{lbl}" if act else lbl)
        elif isinstance(t, str) and t.strip():
            targets.append(_clip(t, 32))

    return {
        "ts": int(turn.get("ts") or time.time()),
        "instruction": _clip(turn.get("instruction", ""), _MAX_FIELD_CHARS),
        "summary": _clip(turn.get("summary", ""), _MAX_FIELD_CHARS),
        "scope": "global" if str(turn.get("effective_scope") or turn.get("scope") or "").lower() == "global" else "local",
        "targets": targets[:6],
        "invoke": [_clip(x, 40) for x in (turn.get("invoke_features") or turn.get("invoke") or [])[:6]],
        "suppress": [_clip(x, 40) for x in (turn.get("suppress_features") or turn.get("suppress") or [])[:6]],
        "output_ref": _clip(turn.get("output_ref", ""), 160),
        "planner_used": _clip(turn.get("planner_used", ""), 24),
    }


def _read_jsonl_tail(path: Path, max_lines: int) -> list[dict[str, Any]]:
    """Read up to ``max_lines`` compact JSONL records from disk without loading huge files."""
    if not path.is_file():
        return []
    # Read from the end in small chunks so even long histories use minimal RAM.
    chunk_size = 8192
    buf = b""
    lines: list[bytes] = []
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        pos = fh.tell()
        while pos > 0 and len(lines) <= max_lines:
            read_len = min(chunk_size, pos)
            pos -= read_len
            fh.seek(pos)
            buf = fh.read(read_len) + buf
            lines = buf.splitlines()
    selected = lines[-max_lines:] if max_lines > 0 else lines
    records: list[dict[str, Any]] = []
    for raw in selected:
        try:
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, dict):
                records.append(compact_turn_record(obj))
        except Exception:
            continue
    return records


def append_session_turn(
    session_id: str,
    turn: dict[str, Any],
    *,
    low_ram: bool = False,
) -> dict[str, Any]:
    """Append one compact text turn to disk and update RAM cache only when RAM allows."""
    sid = _sanitize_session_id(session_id)
    record = compact_turn_record(turn)
    with _CONTEXT_LOCK:
        path = session_file_path(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

        if should_read_from_disk(low_ram=low_ram):
            _MEM_CACHE.pop(sid, None)
        else:
            cached = _MEM_CACHE.get(sid)
            if cached is not None:
                cached.append(record)
                if len(cached) > 32:
                    del cached[:-32]
                _MEM_CACHE.move_to_end(sid)
    return record


def load_session_context(
    session_id: str,
    *,
    inline_history: list[dict[str, Any]] | None = None,
    max_turns: int = 12,
    low_ram: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Load compact multi-turn context, streaming from disk when RAM is constrained.

    Returns ``(turns, source)`` where ``source`` is ``"disk"``, ``"ram"``, or ``"inline"``.
    """
    sid = _sanitize_session_id(session_id)
    disk_mode = should_read_from_disk(low_ram=low_ram)
    with _CONTEXT_LOCK:
        path = session_file_path(sid)

        if disk_mode:
            # Low-RAM mode: drop in-memory cache and read compact text directly from disk.
            _MEM_CACHE.clear()
            if path.is_file():
                return _read_jsonl_tail(path, max_turns), "disk"
            return [compact_turn_record(t) for t in (inline_history or [])[-max_turns:]], "inline"

        if sid in _MEM_CACHE:
            _MEM_CACHE.move_to_end(sid)
            return list(_MEM_CACHE[sid][-max_turns:]), "ram"

        if path.is_file():
            turns = _read_jsonl_tail(path, max(max_turns, 24))
            _MEM_CACHE[sid] = turns
            while len(_MEM_CACHE) > _MAX_MEM_SESSIONS:
                _MEM_CACHE.popitem(last=False)
            return list(turns[-max_turns:]), "disk"

    compact_inline = [compact_turn_record(t) for t in (inline_history or [])[-max_turns:]]
    return compact_inline, "inline"


def clear_session_context(session_id: str) -> None:
    sid = _sanitize_session_id(session_id)
    with _CONTEXT_LOCK:
        _MEM_CACHE.pop(sid, None)
        path = session_file_path(sid)
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass


def format_context_for_prompt(
    turns: list[dict[str, Any]],
    *,
    recent_verbatim: int = 5,
) -> str:
    """Format multi-turn context into a compact digest + recent turns for the VLM planner."""
    if not turns:
        return ""
    lines: list[str] = []
    older = turns[:-recent_verbatim] if len(turns) > recent_verbatim else []
    recent = turns[-recent_verbatim:]

    if older:
        brief_items = [t.get("instruction", "") for t in older if t.get("instruction")]
        if brief_items:
            lines.append("Earlier edits digest: " + " -> ".join(brief_items[-6:]))

    start_idx = len(older) + 1
    for offset, t in enumerate(recent):
        idx = start_idx + offset
        instr = t.get("instruction", "")
        summ = t.get("summary", "")
        scope = t.get("scope", "local")
        extras = []
        if t.get("invoke"):
            extras.append("invoked=" + ",".join(t["invoke"]))
        if t.get("suppress"):
            extras.append("suppressed=" + ",".join(t["suppress"]))
        extra_str = f" ({'; '.join(extras)})" if extras else ""
        if summ and summ != instr:
            lines.append(f"- Turn {idx} [{scope}]: user='{instr}' => {summ}{extra_str}")
        else:
            lines.append(f"- Turn {idx} [{scope}]: user='{instr}'{extra_str}")
    return "Conversation context:\n" + "\n".join(lines)
