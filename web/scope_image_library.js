// web/scope_image_library.js
import { api } from "../../scripts/api.js";

const CSS = `
.sil-root{font:13px/1.4 system-ui,sans-serif;color:#ddd;display:flex;flex-direction:column;gap:8px;min-height:0}
.sil-head{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.sil-tabs{display:flex;gap:4px}
.sil-tab{background:#2a2a2a;color:#bbb;border:1px solid #444;border-radius:4px;padding:4px 10px;cursor:pointer}
.sil-tab[aria-selected="true"]{background:#3a5a8a;color:#fff;border-color:#5a8aca}
.sil-search{flex:1;min-width:120px;background:#1e1e1e;color:#ddd;border:1px solid #444;border-radius:4px;padding:4px 8px}
.sil-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:8px;overflow:auto;max-height:60vh;padding:2px}
.sil-cell{background:#222;border:1px solid #3a3a3a;border-radius:4px;padding:4px;cursor:pointer;display:flex;flex-direction:column;gap:4px;align-items:center;min-width:0}
.sil-cell:hover,.sil-cell:focus-visible{border-color:#5a8aca;outline:none}
.sil-cell[aria-busy="true"]{opacity:.6;pointer-events:none}
.sil-cell img{width:100%;max-width:140px;height:100px;object-fit:cover;border-radius:3px;background:#111}
.sil-name{font-size:11px;color:#aaa;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sil-msg{color:#e88;min-height:1.2em;font-size:12px}
.sil-empty{color:#888;padding:12px;text-align:center}
`;

function viewUrl(img, preview) {
  const p = new URLSearchParams();
  p.set("filename", img.filename || "");
  p.set("subfolder", img.subfolder || "");
  p.set("type", img.type || "input");
  if (preview) p.set("preview", "webp");
  return api.apiURL(`/view?${p.toString()}`);
}

function parseKey(key) {
  const s = String(key ?? "");
  const i = s.indexOf(":");
  if (i > 0) {
    const prefix = s.slice(0, i);
    if (prefix === "input" || prefix === "output") return { type: prefix, rest: s.slice(i + 1) };
  }
  return { type: "input", rest: s };
}

export async function loadLibraryImage(key) {
  const { type, rest } = parseKey(key);
  const slash = rest.lastIndexOf("/");
  const filename = slash >= 0 ? rest.slice(slash + 1) : rest;
  const subfolder = slash >= 0 ? rest.slice(0, slash) : "";
  const url = viewUrl({ filename, subfolder, type }, false);
  const img = new Image();
  img.src = url;
  await img.decode();
  return img;
}

export async function chooseScopeImage(dialog, onSelected) {
  if (!dialog || dialog.querySelector(".sil-root")) return;
  if (!dialog.querySelector("#sil-style")) {
    const st = document.createElement("style");
    st.id = "sil-style"; st.textContent = CSS;
    dialog.appendChild(st);
  }
  const prevFocus = document.activeElement;
  const root = document.createElement("div");
  root.className = "sil-root";
  root.setAttribute("role", "region");
  root.setAttribute("aria-label", "ComfyUI 图片库");
  root.innerHTML = `
    <div class="sil-head">
      <div class="sil-tabs" role="tablist" aria-label="图片库分类">
        <button class="sil-tab" role="tab" data-kind="input" aria-selected="true">输入图片</button>
        <button class="sil-tab" role="tab" data-kind="output" aria-selected="false">历史出图</button>
      </div>
      <input class="sil-search" type="search" placeholder="搜索文件名或子目录" aria-label="搜索文件名或子目录">
      <button class="sil-tab sil-close" type="button">关闭图片库</button>
    </div>
    <div class="sil-msg" role="alert" aria-live="polite"></div>
    <div class="sil-grid" role="listbox" aria-label="图片列表"></div>`;
  const workspace = dialog.querySelector(".fs-workspace");
  workspace.parentNode.insertBefore(root, workspace);

  const tabs = [...root.querySelectorAll("[role=tab]")];
  root.querySelector(".sil-close").onclick = () => { root.remove(); prevFocus?.focus?.(); };
  const search = root.querySelector(".sil-search");
  const grid = root.querySelector(".sil-grid");
  const msg = root.querySelector(".sil-msg");
  let kind = "input", images = [], token = 0, busy = false, searchTimer;

  const isDetached = () => !root.isConnected;
  const setMsg = (t) => { msg.textContent = t || ""; };

  function render() {
    const q = search.value.trim().toLowerCase();
    const list = q ? images.filter(i =>
      (i.filename || "").toLowerCase().includes(q) ||
      (i.subfolder || "").toLowerCase().includes(q)) : images;
    grid.innerHTML = "";
    if (!list.length) {
      const e = document.createElement("div");
      e.className = "sil-empty"; e.textContent = "无匹配图片";
      grid.appendChild(e); return;
    }
    for (const img of list) {
      const cell = document.createElement("div");
      cell.className = "sil-cell"; cell.tabIndex = 0;
      cell.setAttribute("role", "option");
      cell.setAttribute("aria-label", img.subfolder ? img.subfolder + "/" + img.filename : img.filename);
      const im = document.createElement("img");
      im.loading = "lazy"; im.decoding = "async"; im.alt = img.filename || "";
      im.src = viewUrl(img, true);
      const nm = document.createElement("span");
      nm.className = "sil-name"; nm.textContent = img.filename || img.key;
      nm.title = img.subfolder ? `${img.subfolder}/${img.filename}` : img.filename;
      cell.append(im, nm);
      const pick = async () => {
        if (busy || isDetached()) return;
        busy = true; cell.setAttribute("aria-busy", "true"); setMsg("");
        try {
          await onSelected(img.key);
          if (!isDetached()) { root.remove(); prevFocus?.focus?.(); }
        } catch (err) {
          setMsg(err?.message || "选择失败");
          cell.removeAttribute("aria-busy");
        } finally { busy = false; }
      };
      cell.addEventListener("click", pick);
      cell.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); }
      });
      grid.appendChild(cell);
    }
  }

  async function load(k) {
    const my = ++token;
    setMsg(""); grid.innerHTML = "";
    try {
      const resp = await api.fetchApi("/moss_character/scope_library?" + new URLSearchParams({kind:k, query:search.value.trim()}));
      if (!resp.ok) throw new Error(resp.status === 404 ? "当前 ComfyUI 后端尚未加载新版，请重启。" : `读取图片库失败（HTTP ${resp.status}）。`);
      const data = await resp.json();
      if (my !== token || isDetached()) return;
      images = Array.isArray(data?.images) ? data.images : [];
      render();
    } catch (err) {
      if (my !== token || isDetached()) return;
      images = []; setMsg(err?.message || "加载失败"); render();
    }
  }

  tabs.forEach(t => t.addEventListener("click", () => {
    if (t.dataset.kind === kind) return;
    kind = t.dataset.kind;
    tabs.forEach(x => x.setAttribute("aria-selected", String(x === t)));
    load(kind);
  }));
  search.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { if (!isDetached()) load(kind); }, 180);
  });

  await load(kind);
  search.focus();
}

