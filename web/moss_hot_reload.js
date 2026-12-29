import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const EXT_PREFIX = "/extensions/ComfyUI-MossCharacterPreset/";
const WATCH_KEY = "moss_hot_reload_watch";
const POLL_INTERVAL_MS = 1500;

let watchTimer = null;
let lastMtimes = null;
let toastEl = null;
let toastTimer = null;

function showToast(message, tone = "info", durationMs = 2600) {
  if (typeof document === "undefined") return;
  if (!toastEl || !document.body.contains(toastEl)) {
    toastEl = document.createElement("div");
    toastEl.id = "moss-hot-reload-toast";
    Object.assign(toastEl.style, {
      position: "fixed",
      right: "16px",
      bottom: "16px",
      zIndex: "99999",
      padding: "8px 12px",
      borderRadius: "6px",
      font: '12px/1.4 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif',
      color: "#f4f4f5",
      background: "rgba(24, 24, 27, 0.94)",
      border: "1px solid rgba(96, 165, 250, 0.55)",
      boxShadow: "0 8px 24px rgba(0, 0, 0, 0.45)",
      pointerEvents: "none",
      transition: "opacity 160ms ease",
      opacity: "0",
    });
    document.body.append(toastEl);
  }
  const borderColor =
    tone === "error"
      ? "rgba(239, 68, 68, 0.75)"
      : tone === "warn"
        ? "rgba(245, 158, 11, 0.75)"
        : "rgba(34, 197, 94, 0.7)";
  toastEl.style.borderColor = borderColor;
  toastEl.textContent = message;
  toastEl.style.opacity = "1";
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    if (toastEl) toastEl.style.opacity = "0";
  }, durationMs);
}

export function reloadMossStylesheets() {
  if (typeof document === "undefined") return 0;
  const stamp = Date.now();
  let count = 0;
  for (const link of document.querySelectorAll('link[rel="stylesheet"]')) {
    const href = link.getAttribute("href") || "";
    if (!href.includes(EXT_PREFIX) && !href.includes("/ComfyUI-MossCharacterPreset/")) continue;
    const base = href.split("?")[0];
    link.setAttribute("href", `${base}?v=${stamp}`);
    count += 1;
  }
  return count;
}

export async function hotReloadAll({ silent = false } = {}) {
  const cssCount = reloadMossStylesheets();
  try {
    const resp = await api.fetchApi("/moss_character/dev/reload", { method: "POST" });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok || data.ok === false) {
      const errMsg = data?.errors?.[0]?.error || data?.error || `HTTP ${resp.status}`;
      showToast(`MOSS 热重载失败：${errMsg}`, "error", 4500);
      return { ok: false, cssCount, data };
    }
    if (data?.mtimes) lastMtimes = data.mtimes;
    const pyCount = Array.isArray(data?.reloaded) ? data.reloaded.length : 0;
    const nodeCount = Array.isArray(data?.patched_nodes) ? data.patched_nodes.length : 0;
    if (!silent) {
      showToast(`MOSS 热重载完成：Python ${pyCount} 模块 · ${nodeCount} 节点 · CSS ${cssCount} 份`);
    }
    return { ok: true, cssCount, data };
  } catch (err) {
    showToast(`MOSS 热重载请求异常：${err?.message || err}`, "error", 4000);
    return { ok: false, cssCount, error: err };
  }
}

async function pollMtimes() {
  if (typeof document !== "undefined" && document.hidden) return;
  try {
    const resp = await api.fetchApi("/moss_character/dev/mtime");
    if (!resp.ok) return;
    const data = await resp.json();
    const cur = data?.mtimes;
    if (!cur) return;
    if (!lastMtimes) {
      lastMtimes = cur;
      return;
    }
    const cssChanged = cur.css > lastMtimes.css;
    const pyChanged = cur.py > lastMtimes.py;
    const jsChanged = cur.js > lastMtimes.js;
    lastMtimes = cur;

    if (pyChanged) {
      await hotReloadAll({ silent: false });
    } else if (cssChanged) {
      const n = reloadMossStylesheets();
      showToast(`MOSS 样式已自动热更新（${n} 份 CSS）`);
    }
    if (jsChanged) {
      showToast("检测到 MOSS 前端 JS 已修改，按 F5 即可生效（无需重启 ComfyUI）", "warn", 4200);
    }
  } catch {
    // Ignore transient network errors when ComfyUI is restarting.
  }
}

export function setAutoWatch(enabled) {
  const on = Boolean(enabled);
  try {
    localStorage.setItem(WATCH_KEY, on ? "1" : "0");
  } catch {}
  if (watchTimer) {
    clearInterval(watchTimer);
    watchTimer = null;
  }
  if (on) {
    lastMtimes = null;
    pollMtimes();
    watchTimer = setInterval(pollMtimes, POLL_INTERVAL_MS);
  }
  return on;
}

export function isAutoWatchEnabled() {
  try {
    return localStorage.getItem(WATCH_KEY) === "1";
  } catch {
    return false;
  }
}

app.registerExtension({
  name: "MOSS.DevHotReload",
  setup() {
    if (typeof window === "undefined") return;
    window.__mossHotReload = hotReloadAll;
    window.__mossReloadCss = reloadMossStylesheets;
    window.__mossToggleHotWatch = () => {
      const next = setAutoWatch(!isAutoWatchEnabled());
      showToast(next ? "MOSS 自动热重载已开启（CSS/Python 自动生效，JS 提示 F5）" : "MOSS 自动热重载已关闭");
      return next;
    };

    window.addEventListener("keydown", ev => {
      if (!ev.altKey || !ev.shiftKey) return;
      const k = ev.key.toLowerCase();
      if (k === "r") {
        ev.preventDefault();
        hotReloadAll();
      } else if (k === "w") {
        ev.preventDefault();
        window.__mossToggleHotWatch();
      }
    });

    if (isAutoWatchEnabled()) {
      setAutoWatch(true);
    }
  },
});
