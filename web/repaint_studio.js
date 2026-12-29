// web/repaint_studio.js — MOSS 重绘工作台
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { hideBackingWidget } from "./preset_controls.js";
import { loadLibraryImage } from "./scope_image_library.js";
import { getConnectedPresetConfigNode, getPresetConfigSnapshot } from "./preset_manager.js";

const NODE_CLASS = "MossRepaintStudio";
const STYLESHEET = new URL("./repaint_studio.css", import.meta.url).href;
if (!document.querySelector(`link[data-mcr-style="${STYLESHEET}"]`)) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = STYLESHEET;
    link.dataset.mcrStyle = STYLESHEET;
    document.head.append(link);
}

const LAYER_COLORS = {
    角色: "#f472b6", 主体: "#f472b6", 脸: "#f87171", 头发: "#60a5fa",
    服装: "#34d399", 帽子: "#fbbf24", 眼镜: "#a78bfa", 鞋: "#fb923c",
    眼睛: "#38bdf8", 嘴: "#fb7185", 背景: "#94a3b8",
};
const LAYER_DEFAULT_DEPTHS = {
    背景: 0.15, 角色: 0.75, 主体: 0.75, 脸: 0.80, 头发: 0.78,
    服装: 0.70, 帽子: 0.85, 眼镜: 0.88, 鞋: 0.65, 眼睛: 0.82, 嘴: 0.82,
};
const defaultDepthFor = (name) => {
    const tail = String(name || "").split("·").pop().trim();
    return LAYER_DEFAULT_DEPTHS[name] ?? LAYER_DEFAULT_DEPTHS[tail] ?? 0.5;
};
const PALETTE = ["#f472b6", "#60a5fa", "#34d399", "#fbbf24", "#a78bfa", "#fb923c", "#38bdf8", "#fb7185"];
const TOOLS = [["brush", "画笔"], ["eraser", "橡皮"], ["rect", "矩形"], ["lasso", "套索"]];
const MAX_LAYERS = 8;

function dom(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
}

function clampNumber(value, lo, hi, fallback) {
    const n = Number(value);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(hi, Math.max(lo, n));
}

function viewUrl(item, preview = true) {
    const p = new URLSearchParams();
    p.set("filename", item.filename || "");
    p.set("subfolder", item.subfolder || "");
    p.set("type", item.type || "input");
    if (preview) p.set("preview", "webp");
    return api.apiURL(`/view?${p.toString()}`);
}

function loadDataImage(dataUrl) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error("底图解码失败"));
        img.src = dataUrl;
    });
}

function dimsFromBase(width, height) {
    const ow = Math.min(8192, Math.max(16, Math.round(width / 16) * 16));
    const oh = Math.min(8192, Math.max(16, Math.round(height / 16) * 16));
    const targetAspect = ow / oh;
    let best = null;
    const baseScale = Math.min(1, 1024 / Math.max(ow, oh));
    const nominalW = Math.max(64, Math.min(1024, Math.round((ow * baseScale) / 16) * 16));
    const nominalH = Math.max(64, Math.min(1024, Math.round((oh * baseScale) / 16) * 16));
    for (let dw = -48; dw <= 48; dw += 16) {
        for (let dh = -48; dh <= 48; dh += 16) {
            const cw = nominalW + dw, ch = nominalH + dh;
            if (cw < 64 || ch < 64 || cw > 1024 || ch > 1024) continue;
            const err = Math.abs(cw / ch - targetAspect);
            if (err > 0.0095) continue;
            const score = Math.abs(cw - nominalW) + Math.abs(ch - nominalH);
            if (!best || score < best.score) best = { cw, ch, score };
        }
    }
    if (!best) {
        best = { cw: nominalW, ch: nominalH };
    }
    return { outputWidth: ow, outputHeight: oh, canvasWidth: best.cw, canvasHeight: best.ch };
}

function openImageLibrary(initialKind, onPick) {
    const dialog = dom("dialog", "mrs-lib-dialog");
    const root = dom("div", "mrs-lib-root");
    const head = dom("div", "mrs-lib-head");
    const tabs = dom("div", "mrs-lib-head");
    const tabInput = dom("button", "mrs-lib-tab", "输入图片");
    const tabOutput = dom("button", "mrs-lib-tab", "历史出图");
    tabInput.type = tabOutput.type = "button";
    tabInput.dataset.kind = "input";
    tabOutput.dataset.kind = "output";
    const search = dom("input", "mrs-lib-search");
    search.type = "search";
    search.placeholder = "搜索文件名或子目录";
    search.setAttribute("aria-label", "搜索文件名或子目录");
    const close = dom("button", "mrs-lib-tab", "关闭图片库");
    close.type = "button";
    tabs.append(tabInput, tabOutput);
    head.append(tabs, search, close);
    const msg = dom("div", "mrs-lib-msg");
    msg.setAttribute("role", "alert");
    const grid = dom("div", "mrs-lib-grid");
    grid.setAttribute("role", "listbox");
    grid.setAttribute("aria-label", "图片列表");
    root.append(head, msg, grid);
    dialog.append(root);
    document.body.append(dialog);

    let kind = initialKind === "input" ? "input" : "output";
    let images = [];
    let token = 0;
    let busy = false;
    let timer = null;
    const setMsg = (t) => { msg.textContent = t || ""; };
    const setTab = (k) => {
        tabInput.setAttribute("aria-selected", String(k === "input"));
        tabOutput.setAttribute("aria-selected", String(k === "output"));
    };
    setTab(kind);
    const closeDialog = () => { try { dialog.close(); } catch {} dialog.remove(); };
    close.addEventListener("click", closeDialog);
    dialog.addEventListener("cancel", (ev) => { ev.preventDefault(); closeDialog(); });

    function render() {
        const q = search.value.trim().toLowerCase();
        const list = q ? images.filter(i =>
            (i.filename || "").toLowerCase().includes(q) ||
            (i.subfolder || "").toLowerCase().includes(q)) : images;
        grid.innerHTML = "";
        if (!list.length) {
            const e = dom("div", "mrs-lib-empty", "无匹配图片");
            grid.append(e);
            return;
        }
        for (const img of list) {
            const cell = dom("div", "mrs-lib-cell");
            cell.tabIndex = 0;
            cell.setAttribute("role", "option");
            cell.setAttribute("aria-label", img.subfolder ? `${img.subfolder}/${img.filename}` : img.filename);
            const im = document.createElement("img");
            im.loading = "lazy";
            im.decoding = "async";
            im.alt = img.filename || "";
            im.src = viewUrl(img, true);
            const nm = dom("span", "mrs-lib-name", img.filename || img.key);
            nm.title = img.subfolder ? `${img.subfolder}/${img.filename}` : img.filename;
            cell.append(im, nm);
            const pick = async () => {
                if (busy) return;
                busy = true;
                cell.setAttribute("aria-busy", "true");
                setMsg("");
                try {
                    await onPick(img.key);
                    closeDialog();
                } catch (err) {
                    setMsg(err?.message || "选择失败");
                    cell.removeAttribute("aria-busy");
                } finally {
                    busy = false;
                }
            };
            cell.addEventListener("click", pick);
            cell.addEventListener("keydown", (ev) => {
                if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); }
            });
            grid.append(cell);
        }
    }

    async function load(k) {
        const my = ++token;
        setMsg("");
        grid.innerHTML = "";
        try {
            const resp = await api.fetchApi("/moss_character/scope_library?" + new URLSearchParams({ kind: k, query: search.value.trim() }));
            if (!resp.ok) throw new Error(resp.status === 404 ? "当前 ComfyUI 后端尚未加载新版，请重启。" : `读取图片库失败（HTTP ${resp.status}）。`);
            const data = await resp.json();
            if (my !== token || !dialog.isConnected) return;
            images = Array.isArray(data?.images) ? data.images : [];
            render();
        } catch (err) {
            if (my !== token || !dialog.isConnected) return;
            images = [];
            setMsg(err?.message || "加载失败");
            render();
        }
    }

    for (const tab of [tabInput, tabOutput]) {
        tab.addEventListener("click", () => {
            const k = tab.dataset.kind;
            if (k === kind) return;
            kind = k;
            setTab(kind);
            load(kind);
        });
    }
    search.addEventListener("input", () => {
        clearTimeout(timer);
        timer = setTimeout(() => {
            if (dialog.isConnected) load(kind);
        }, 200);
    });
    dialog.showModal();
    load(kind);
    search.focus();
    return dialog;
}

function mountRepaintStudio(node, host) {
    const widget = (name) => node.widgets?.find(w => w.name === name);
    const presetWidget = widget("preset");
    const adapterWidget = widget("adapter");
    const baseWidget = widget("base_file");
    const scopeWidget = widget("scope_layers");
    const cwWidget = widget("canvas_width");
    const chWidget = widget("canvas_height");
    const widthWidget = widget("width");
    const heightWidget = widget("height");
    const prefixWidget = widget("filename_prefix");
    const semanticPromptWidget = widget("semantic_prompt");
    const semanticModeWidget = widget("semantic_weight_mode");
    const legacyVramWidget = widget("preset_vram_mode");
    for (const w of [presetWidget, adapterWidget, baseWidget, scopeWidget, cwWidget, chWidget, prefixWidget, semanticPromptWidget, semanticModeWidget, legacyVramWidget]) {
        if (w) hideBackingWidget(w);
    }
    node.__mrsDisposed = false;

    const root = dom("div", "mrs-root");
    root.tabIndex = -1;
    root.setAttribute("role", "region");
    root.setAttribute("aria-label", "MOSS 重绘工作台");
    host.append(root);

    // Header: preset picker + refresh
    const head = dom("div", "mrs-head");
    const presetField = dom("div", "mrs-field");
    presetField.append(dom("label", "", "预设"));
    const presetSelect = document.createElement("select");
    presetSelect.className = "mrs-preset-select";
    presetSelect.setAttribute("aria-label", "角色预设");
    presetField.append(presetSelect);
    const refreshBtn = dom("button", "mrs-btn mrs-refresh", "刷新");
    refreshBtn.type = "button";
    head.append(presetField, refreshBtn);
    const expandBtn = dom("button", "mrs-btn mrs-expand", "放大画布");
    expandBtn.type = "button";

    // Top options bar (brush size, undo, clear)
    const tools = dom("div", "mrs-tools");
    const toolRail = dom("div", "mrs-tool-rail");
    toolRail.setAttribute("role", "toolbar");
    toolRail.setAttribute("aria-label", "绘图工具栏");
    const TOOL_HOTKEYS = { brush: "B", eraser: "E", rect: "R", lasso: "L" };
    const toolButtons = {};
    for (const [key, label] of TOOLS) {
        const b = dom("button", "mrs-btn mrs-tool mrs-rail-btn");
        b.type = "button";
        b.dataset.tool = key;
        b.title = `${label} (${TOOL_HOTKEYS[key] || ""})`;
        b.innerHTML = `<span class="mrs-rail-name">${label}</span><kbd>${TOOL_HOTKEYS[key] || ""}</kbd>`;
        b.setAttribute("aria-pressed", String(key === "brush"));
        toolRail.append(b);
        toolButtons[key] = b;
    }
    const brushLabel = dom("label", "mrs-brush");
    brushLabel.append(document.createTextNode("笔刷 "));
    const brushInput = document.createElement("input");
    brushInput.type = "range";
    brushInput.min = "4";
    brushInput.max = "96";
    brushInput.step = "1";
    brushInput.value = "24";
    brushInput.setAttribute("aria-label", "笔刷大小");
    const brushVal = dom("span", "mrs-brush-val", "24px");
    brushLabel.append(brushInput, brushVal);
    tools.append(brushLabel);
    const undoBtn = dom("button", "mrs-btn mrs-undo", "撤销");
    undoBtn.type = "button";
    undoBtn.title = "撤销上一步 (Ctrl+Z)";
    const clearAllBtn = dom("button", "mrs-btn mrs-clearall", "清空全部");
    clearAllBtn.type = "button";
    const depthViewBtn = dom("button", "mrs-btn mrs-depth-view mrs-rail-btn");
    depthViewBtn.type = "button";
    depthViewBtn.setAttribute("aria-pressed", "false");
    depthViewBtn.title = "预览各图层的空间深度图：近白远黑 (Z)";
    depthViewBtn.innerHTML = `<span class="mrs-rail-name">景深</span><kbd>Z</kbd>`;
    toolRail.append(depthViewBtn);
    tools.append(undoBtn, clearAllBtn);

    // Body: Left Tool Rail | Center Checkerboard Canvas | Right Layers & Semantic Dock
    const body = dom("div", "mrs-body");
    const left = dom("div", "mrs-left");
    const wrap = dom("div", "mrs-canvas-wrap");
    const canvas = document.createElement("canvas");
    canvas.className = "mrs-canvas";
    canvas.width = 384;
    canvas.height = 576;
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", "重绘底图与涂选画布");
    wrap.append(canvas);
    const under = dom("div", "mrs-under");
    const baseName = dom("span", "mrs-base-name", "底图：未选择");
    const hint = dom("span", "mrs-hint", "B 画笔 · E 橡皮 · R 矩形 · L 套索 · [ / ] 调大小 · Z 景深 · Ctrl+Z 撤销");
    under.append(baseName, hint);
    left.append(wrap, under);

    wrap.addEventListener("pointerdown", () => {
        try { root.focus({ preventScroll: true }); } catch {}
    });

    root.addEventListener("keydown", ev => {
        if (ev.target && ["INPUT", "TEXTAREA", "SELECT"].includes(ev.target.tagName)) return;
        const k = ev.key.toLowerCase();
        if ((ev.ctrlKey || ev.metaKey) && k === "z") {
            ev.preventDefault();
            ev.stopPropagation();
            undoBtn.click();
            return;
        }
        if (k === "b") { ev.stopPropagation(); toolButtons.brush?.click(); }
        else if (k === "e") { ev.stopPropagation(); toolButtons.eraser?.click(); }
        else if (k === "r") { ev.stopPropagation(); toolButtons.rect?.click(); }
        else if (k === "l") { ev.stopPropagation(); toolButtons.lasso?.click(); }
        else if (k === "z" && !ev.ctrlKey && !ev.metaKey) { ev.stopPropagation(); depthViewBtn.click(); }
        else if (ev.key === "[" || ev.key === "]") {
            ev.stopPropagation();
            const next = clampNumber(Number(brushInput.value) + (ev.key === "]" ? 6 : -6), 4, 96, 24);
            brushInput.value = String(next);
            brushInput.dispatchEvent(new Event("input"));
        }
    });

    const side = dom("div", "mrs-side");
    const baseButtons = dom("div", "mrs-btnrow");
    const pickBtn = dom("button", "mrs-btn mrs-pick mrs-lib-output", "选择底图");
    const latestBtn = dom("button", "mrs-btn mrs-latest", "用最近成图");
    const uploadBtn = dom("button", "mrs-btn mrs-upload", "上传");
    for (const b of [pickBtn, latestBtn, uploadBtn]) b.type = "button";
    baseButtons.append(latestBtn, pickBtn, uploadBtn, expandBtn);
    const fileInput = document.createElement("input");
    fileInput.type = "file";
    fileInput.accept = "image/*";
    fileInput.style.display = "none";
    head.append(baseButtons, fileInput);
    const advanced = dom("details", "mrs-advanced");
    advanced.append(dom("summary", "", "适配器"));
    const adapterSelect = document.createElement("select");
    adapterSelect.className = "mrs-adapter-select";
    adapterSelect.setAttribute("aria-label", "适配器");
    advanced.append(adapterSelect);
    side.append(dom("div", "mrs-side-title", "重绘特征"));
    const layersBox = dom("div", "mrs-layers");
    layersBox.setAttribute("role", "group");
    layersBox.setAttribute("aria-label", "重绘特征图层");

    // Direct Semantic Repaint box — supports (特征名) syntax without requiring painted mask
    const semanticBox = dom("div", "mrs-semantic");
    semanticBox.append(dom("div", "mrs-side-title", "语义重绘（无需选区，用 (特征名) 引入特征）"));
    const semanticInput = document.createElement("textarea");
    semanticInput.className = "mrs-semantic-input";
    semanticInput.rows = 3;
    semanticInput.placeholder = "直接输入重绘指令，例如：让(可莉)穿上红色夹克站在夕阳海边（点击下方芯片插入特征）";
    semanticInput.setAttribute("aria-label", "语义重绘提示词");
    semanticInput.value = semanticPromptWidget?.value || "";
    semanticInput.addEventListener("input", () => {
        if (semanticPromptWidget) {
            semanticPromptWidget.value = semanticInput.value;
            semanticPromptWidget.callback?.(semanticPromptWidget.value);
        }
    });
    semanticInput.addEventListener("keydown", ev => ev.stopPropagation());
    const semanticChips = dom("div", "mrs-feat-chips");
    semanticChips.setAttribute("aria-label", "点击插入特征到语义提示词");
    function insertFeatureToken(featName) {
        const token = `(${featName})`;
        const start = semanticInput.selectionStart ?? semanticInput.value.length;
        const end = semanticInput.selectionEnd ?? start;
        const cur = semanticInput.value;
        semanticInput.value = cur.slice(0, start) + token + cur.slice(end);
        const nextPos = start + token.length;
        semanticInput.focus();
        semanticInput.setSelectionRange?.(nextPos, nextPos);
        semanticInput.dispatchEvent(new Event("input"));
    }
    const semanticRow = dom("div", "mrs-btnrow");
    const autoScopeBtn = dom("button", "mrs-btn mrs-auto-scope", "按语义自动选区");
    autoScopeBtn.type = "button";
    autoScopeBtn.title = "可选：若只想局部重绘，可自动识别底图部位并画到图层上";
    const semanticModeSelect = dom("select");
    semanticModeSelect.className = "mrs-semantic-mode";
    semanticModeSelect.setAttribute("aria-label", "语义权重策略");
    for (const optVal of ["自动语义调权", "仅按图层权重"]) {
        const o = document.createElement("option");
        o.value = optVal; o.textContent = optVal;
        semanticModeSelect.append(o);
    }
    semanticModeSelect.value = semanticModeWidget?.value || "自动语义调权";
    semanticModeSelect.addEventListener("change", () => {
        if (semanticModeWidget) {
            semanticModeWidget.value = semanticModeSelect.value;
            semanticModeWidget.callback?.(semanticModeWidget.value);
        }
    });
    semanticRow.append(autoScopeBtn, semanticModeSelect);
    semanticBox.append(semanticInput, semanticChips, semanticRow);

    side.append(semanticBox, layersBox, dom("div", "mrs-note", "直接填语义即可整图重绘，用 (特征名) 引入预设特征；如需限定局部范围再在画布涂抹选区。"), advanced);
    body.append(toolRail, left, side);

    const status = dom("div", "mrs-status", "请选择底图，并涂抹要重绘的区域。");
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "polite");
    root.append(head, tools, body, status);

    let drawingDialog;
    expandBtn.onclick = () => {
        if (drawingDialog) {
            drawingDialog.close();
            return;
        }
        const dialog = dom("dialog", "mrs-drawing-dialog");
        dialog.setAttribute("aria-label", "重绘画布");
        dialog.addEventListener("keydown", event => event.stopPropagation());
        dialog.append(root);
        dialog.addEventListener("close", () => {
            if (!node.__mrsDisposed) host.append(root);
            expandBtn.textContent = "放大画布";
            dialog.remove();
            drawingDialog = null;
        }, {once: true});
        drawingDialog = dialog;
        expandBtn.textContent = "返回工作流";
        document.body.append(dialog);
        dialog.showModal();
    };

    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const state = {
        baseImg: null, baseKey: "", baseRequest: 0,
        features: [], prompts: {},
        active: null, tool: "brush", brush: 24,
        depthView: false,
        layers: new Map(),
        undo: [],
        drag: null,
        busy: false,
        scratch: document.createElement("canvas"),
    };
    const scratchCtx = state.scratch.getContext("2d");

    function setStatus(text, kind = "") {
        status.textContent = text || "";
        if (kind) status.dataset.kind = kind;
        else delete status.dataset.kind;
    }

    function ensureLayer(name) {
        if (!state.layers.has(name)) {
            const c = document.createElement("canvas");
            c.width = canvas.width;
            c.height = canvas.height;
            const color = LAYER_COLORS[name] || PALETTE[state.layers.size % PALETTE.length];
            state.layers.set(name, {
                name, canvas: c, ctx: c.getContext("2d", { willReadFrequently: true }),
                color, enabled: true, strength: 1.0, noise: 0.0, depth: defaultDepthFor(name),
            });
        }
        return state.layers.get(name);
    }

    function resizeCanvas(w, h) {
        w = Math.max(64, Math.min(1024, Math.round(w)));
        h = Math.max(64, Math.min(1024, Math.round(h)));
        if (canvas.width === w && canvas.height === h) return;
        const oldW = canvas.width, oldH = canvas.height;
        for (const layer of state.layers.values()) {
            const old = document.createElement("canvas");
            old.width = oldW; old.height = oldH;
            old.getContext("2d").drawImage(layer.canvas, 0, 0);
            layer.canvas.width = w; layer.canvas.height = h;
            layer.ctx.clearRect(0, 0, w, h);
            layer.ctx.drawImage(old, 0, 0, w, h);
        }
        canvas.width = w;
        canvas.height = h;
        canvas.style.setProperty("--mrs-aspect", String(w / h));
        state.undo = [];
        syncUndoButton();
    }

    function hasInk(layer) {
        if (!layer) return false;
        const data = layer.ctx.getImageData(0, 0, layer.canvas.width, layer.canvas.height).data;
        for (let i = 3; i < data.length; i += 16) {
            if (data[i] !== 0) return true;
        }
        return false;
    }

    function redraw() {
        const w = canvas.width, h = canvas.height;
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = "#151619";
        ctx.fillRect(0, 0, w, h);
        if (state.depthView) {
            ctx.fillStyle = "#080808";
            ctx.fillRect(0, 0, w, h);
        } else if (state.baseImg) {
            ctx.drawImage(state.baseImg, 0, 0, w, h);
        } else {
            ctx.fillStyle = "#7c8595";
            ctx.font = "16px system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("请选择底图：点击「选择底图」或上传", w / 2, h / 2);
            ctx.textAlign = "start";
            ctx.textBaseline = "alphabetic";
        }
        state.scratch.width = w; state.scratch.height = h;
        const ordered = [...state.features]
            .map(name => ({ name, layer: state.layers.get(name) }))
            .filter(({ layer }) => layer && hasInk(layer))
            .sort((a, b) => (a.layer.depth ?? 0.5) - (b.layer.depth ?? 0.5));
        for (const { name, layer } of ordered) {
            if (!state.depthView && (!layer.enabled || layer.strength <= 0)) continue;
            scratchCtx.clearRect(0, 0, w, h);
            scratchCtx.globalCompositeOperation = "source-over";
            scratchCtx.drawImage(layer.canvas, 0, 0);
            scratchCtx.globalCompositeOperation = "source-in";
            if (state.depthView) {
                const gray = Math.round(clampNumber(layer.depth ?? 0.5, 0, 1, 0.5) * 255);
                scratchCtx.fillStyle = `rgb(${gray},${gray},${gray})`;
            } else {
                scratchCtx.fillStyle = layer.color;
            }
            scratchCtx.fillRect(0, 0, w, h);
            scratchCtx.globalCompositeOperation = "source-over";
            ctx.globalAlpha = state.depthView ? (layer.enabled ? 1.0 : 0.65) : (name === state.active ? 0.55 : 0.42);
            ctx.drawImage(state.scratch, 0, 0);
            ctx.globalAlpha = 1;
        }
        if (state.drag) {
            ctx.save();
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 2;
            ctx.setLineDash([6, 4]);
            if (state.drag.tool === "rect") {
                const { x, y, ex, ey } = state.drag;
                ctx.strokeRect(Math.min(x, ex), Math.min(y, ey), Math.abs(ex - x), Math.abs(ey - y));
            } else if (state.drag.tool === "lasso" && state.drag.pts?.length > 1) {
                ctx.beginPath();
                const pts = state.drag.pts;
                ctx.moveTo(pts[0].x, pts[0].y);
                for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
                ctx.stroke();
            }
            ctx.restore();
        }
    }

    function syncUndoButton() {
        undoBtn.disabled = state.undo.length === 0;
    }

    function pushUndo(layer) {
        state.undo.push({ name: layer.name, data: layer.canvas.toDataURL("image/png") });
        if (state.undo.length > 24) state.undo.shift();
        syncUndoButton();
    }

    async function undo() {
        const entry = state.undo.pop();
        if (!entry) return;
        const layer = ensureLayer(entry.name);
        const img = await loadDataImage(entry.data);
        layer.ctx.clearRect(0, 0, layer.canvas.width, layer.canvas.height);
        layer.ctx.drawImage(img, 0, 0, layer.canvas.width, layer.canvas.height);
        state.active = state.features.includes(entry.name) ? entry.name : state.active;
        syncUndoButton();
        saveLayers();
        renderSide();
        redraw();
    }

    function saveLayers() {
        if (!scopeWidget) return;
        const rows = [];
        for (const name of state.features.slice(0, MAX_LAYERS)) {
            const layer = state.layers.get(name) || ensureLayer(name);
            const png = hasInk(layer) ? layer.canvas.toDataURL("image/png").split(",")[1] : "";
            rows.push({
                name, png,
                enabled: !!layer.enabled,
                strength: Math.round(clampNumber(layer.strength, 0, 2, 1) * 100) / 100,
                noise: Math.round(clampNumber(layer.noise, 0, 1, 0) * 100) / 100,
                depth: Math.round(clampNumber(layer.depth, 0, 1, defaultDepthFor(name)) * 100) / 100,
            });
        }
        scopeWidget.value = JSON.stringify(rows);
        scopeWidget.callback?.(scopeWidget.value);
    }

    function renderSide() {
        layersBox.innerHTML = "";
        semanticChips.replaceChildren();
        for (const name of state.features) {
            const chip = dom("button", "mrs-btn mrs-feat-chip", `+(${name})`);
            chip.type = "button";
            chip.title = `点击在语义提示词中插入 (${name})`;
            chip.addEventListener("click", () => insertFeatureToken(name));
            semanticChips.append(chip);
        }
        if (!state.features.length) {
            const e = dom("div", "mrs-note", "没有可用特征：请先选择已保存的角色预设。");
            layersBox.append(e);
            return;
        }
        for (const name of state.features) {
            const layer = state.layers.get(name) || ensureLayer(name);
            const row = dom("div", "mrs-layer");
            row.dataset.name = name;
            row.tabIndex = 0;
            row.setAttribute("role", "button");
            row.setAttribute("aria-pressed", String(name === state.active));
            row.title = `选择「${name}」并涂抹重绘区域`;
            const sw = dom("span", "mrs-swatch");
            sw.style.setProperty("--c", layer.color);
            const nm = dom("span", "mrs-name", name);
            const top = dom("div", "mrs-layer-top");
            const cb = document.createElement("input");
            cb.type = "checkbox";
            cb.checked = !!layer.enabled;
            cb.title = "启用此特征（取消勾选则忽略）";
            cb.setAttribute("aria-label", `${name} 启用`);
            top.append(sw, nm, cb);
            const params = dom("div", "mrs-layer-params");
            const stLabel = dom("label", "mrs-param", "强度");
            const st = document.createElement("input");
            st.type = "number";
            st.className = "mrs-strength";
            st.min = "0"; st.max = "2"; st.step = "0.05";
            st.value = String(layer.strength);
            st.title = "该特征的参考强度 (0-2)";
            st.setAttribute("aria-label", `${name} 强度`);
            stLabel.append(st);
            const nzLabel = dom("label", "mrs-param", "噪声");
            const nz = document.createElement("input");
            nz.type = "number";
            nz.className = "mrs-noise";
            nz.min = "0"; nz.max = "1"; nz.step = "0.05";
            nz.value = String(layer.noise ?? 0);
            nz.title = "该特征的起始噪声 (0-1)：0 保留底图，1 完全不用底图生成特征";
            nz.setAttribute("aria-label", `${name} 噪声`);
            nzLabel.append(nz);
            const dpLabel = dom("label", "mrs-param", "深度");
            const dp = document.createElement("input");
            dp.type = "number";
            dp.className = "mrs-depth";
            dp.min = "0"; dp.max = "1"; dp.step = "0.05";
            dp.value = String(layer.depth ?? defaultDepthFor(name));
            dp.title = "空间深度 (0=远景, 1=近景)：高深度前景遮挡低深度背景；取消启用的高深度已涂选层会自动锁死前景像素";
            dp.setAttribute("aria-label", `${name} 深度`);
            dpLabel.append(dp);
            params.append(stLabel, nzLabel, dpLabel);
            row.append(top, params);
            const activate = () => {
                if (state.active === name) return;
                state.active = name;
                renderSide();
                redraw();
            };
            row.addEventListener("click", (ev) => {
                if (ev.target === cb || ev.target === st || ev.target === nz || ev.target === dp) return;
                if (ev.target.closest?.(".mrs-param")) return;
                activate();
            });
            row.addEventListener("keydown", (ev) => {
                if ((ev.key === "Enter" || ev.key === " ") && ev.target === row) {
                    ev.preventDefault();
                    activate();
                }
            });
            cb.addEventListener("change", () => {
                layer.enabled = cb.checked;
                saveLayers(); redraw();
            });
            st.addEventListener("change", () => {
                layer.strength = clampNumber(st.value, 0, 2, 1);
                st.value = String(layer.strength);
                saveLayers(); redraw();
            });
            nz.addEventListener("change", () => {
                layer.noise = clampNumber(nz.value, 0, 1, 0);
                nz.value = String(layer.noise);
                saveLayers(); redraw();
            });
            dp.addEventListener("change", () => {
                layer.depth = clampNumber(dp.value, 0, 1, defaultDepthFor(name));
                dp.value = String(layer.depth);
                saveLayers(); redraw();
            });
            layersBox.append(row);
        }
    }

    function applyPresetToLayers(features) {
        const keep = new Set(features);
        for (const old of [...state.layers.keys()]) {
            if (!keep.has(old)) state.layers.delete(old);
        }
        for (const name of features) ensureLayer(name);
        if (!features.includes(state.active)) {
            state.active = features.find(name => hasInk(state.layers.get(name))) || features[0] || null;
        }
    }

    function fillPresetOptions(options) {
        const current = presetSelect.value;
        presetSelect.innerHTML = "";
        const names = (options || []).filter(n => n && n !== "新建预设" && n.endsWith(".safetensors"));
        for (const n of names) {
            const o = document.createElement("option");
            o.value = n; o.textContent = n.replace(/\.safetensors$/i, "");
            presetSelect.append(o);
        }
        if (!names.includes(current) && names.length) presetSelect.value = names[0];
        else presetSelect.value = current;
    }

    async function loadPresetDetails(name) {
        if (!name) throw new Error("请先选择已保存的角色预设。");
        const resp = await api.fetchApi("/moss_character/preset_details?" + new URLSearchParams({ preset: name }));
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data?.error || `读取预设失败（HTTP ${resp.status}）`);
        const details = data?.preset;
        if (!details) throw new Error("预设不存在或为空。");
        const feats = (details.features || []).map(f => String(f.name)).filter(Boolean).slice(0, MAX_LAYERS);
        state.features = feats;
        state.prompts = details.prompts || {};
        applyPresetToLayers(feats);
        if (presetWidget) presetWidget.value = name;
        presetSelect.value = name;
        renderSide();
        saveLayers();
        redraw();
        if (!feats.length) setStatus(`预设「${name}」没有可用特征。`, "error");
    }

    async function syncConnectedPresetConfig() {
        const manager = getConnectedPresetConfigNode(node, "preset_config");
        if (!manager) {
            presetSelect.disabled = false;
            return false;
        }
        const snap = getPresetConfigSnapshot(manager);
        let items = snap?.items || [];
        if (!items.length && snap?.name) {
            try {
                const resp = await api.fetchApi("/moss_character/presets/config", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ action: "load", name: snap.name }),
                });
                if (resp.ok) {
                    const data = await resp.json();
                    items = data?.config?.items || [];
                }
            } catch { /* ignore */ }
        }
        const feats = items.map(i => String(i.alias || i.feature)).filter(Boolean).slice(0, MAX_LAYERS);
        state.features = feats;
        applyPresetToLayers(feats);
        presetSelect.innerHTML = "";
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = `预设配置 · ${snap?.name || "未命名"}`;
        presetSelect.append(opt);
        presetSelect.disabled = true;
        renderSide();
        saveLayers();
        redraw();
        return true;
    }

    async function refreshPresets({ selectFirst = false } = {}) {
        try {
            if (await syncConnectedPresetConfig()) return;
            const previous = presetSelect.value || presetWidget?.value || "";
            const resp = await api.fetchApi("/moss_character/preset_details?preset=" + encodeURIComponent(previous || ""));
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data?.error || `读取预设失败（HTTP ${resp.status}）`);
            fillPresetOptions(data?.options || []);
            let target = presetSelect.value || previous;
            if (presetWidget?.value && presetWidget.value !== "新建预设" && presetSelect.querySelector(`option[value="${CSS.escape(presetWidget.value)}"]`)) {
                target = presetWidget.value;
            }
            if (selectFirst && !target) target = presetSelect.value;
            if (target) {
                await loadPresetDetails(target);
            }
        } catch (err) {
            setStatus(err?.message || "读取预设列表失败", "error");
        }
    }

    async function restoreMaskLayers(rows) {
        state.layers.clear();
        for (const row of rows) {
            if (!row || typeof row !== "object") continue;
            const name = String(row.name ?? "").trim();
            if (!name) continue;
            const layer = ensureLayer(name);
            layer.enabled = row.enabled !== false;
            layer.strength = clampNumber(row.strength, 0, 2, 1);
            layer.noise = clampNumber(row.noise, 0, 1, 0);
            layer.depth = clampNumber(row.depth, 0, 1, defaultDepthFor(name));
            if (row.png) {
                try {
                    const img = await loadDataImage("data:image/png;base64," + row.png);
                    layer.ctx.clearRect(0, 0, layer.canvas.width, layer.canvas.height);
                    layer.ctx.drawImage(img, 0, 0, layer.canvas.width, layer.canvas.height);
                } catch { /* ignore a damaged layer */ }
            }
        }
    }

    async function loadBaseKey(key, { updateBaseWidget = true, syncDims = true, quiet = false } = {}) {
        if (!key) throw new Error("没有提供底图。");
        key = key.replaceAll("\\", "/");
        const request = ++state.baseRequest;
        if (!quiet) setStatus("正在读取底图…");
        let img;
        try {
            img = await loadLibraryImage(key);
        } catch {
            if (request !== state.baseRequest || node.__mrsDisposed) return null;
            throw new Error("底图读取失败：文件不存在或不是有效图片。");
        }
        if (request !== state.baseRequest || node.__mrsDisposed) return null;
        if (!img?.naturalWidth || !img?.naturalHeight) throw new Error("底图读取失败：不是有效图片。");
        state.baseImg = img;
        state.baseKey = key;
        if (syncDims) {
            const dims = dimsFromBase(img.naturalWidth, img.naturalHeight);
            resizeCanvas(dims.canvasWidth, dims.canvasHeight);
            if (cwWidget) cwWidget.value = dims.canvasWidth;
            if (chWidget) chWidget.value = dims.canvasHeight;
            if (widthWidget) widthWidget.value = dims.outputWidth;
            if (heightWidget) heightWidget.value = dims.outputHeight;
        }
        if (baseWidget && updateBaseWidget) baseWidget.value = key;
        const short = key.replace(/^(input|output):/, "");
        baseName.textContent = `底图：${short}`;
        baseName.title = key;
        redraw();
        if (!quiet) {
            const note = syncDims
                ? `底图已载入（${canvas.width}×${canvas.height}，输出 ${widthWidget?.value ?? "?"}×${heightWidget?.value ?? "?"}）`
                : `底图已载入（${canvas.width}×${canvas.height}）`;
            setStatus(note, "ok");
        }
        return img;
    }

    function repaintConfirmDialog(messageText) {
        return new Promise(resolve => {
            const dlg = document.createElement("dialog");
            dlg.className = "mrs-dialog";
            dlg.style.padding = "14px 16px";
            dlg.style.borderRadius = "8px";
            dlg.style.border = "1px solid rgba(255,255,255,0.16)";
            dlg.style.background = "#1e2024";
            dlg.style.color = "#e6e8ec";
            dlg.style.maxWidth = "380px";
            dlg.addEventListener("keydown", e => e.stopPropagation());
            const p = document.createElement("p");
            p.textContent = messageText;
            p.style.margin = "0 0 12px";
            p.style.fontSize = "12.5px";
            const actions = document.createElement("div");
            actions.style.display = "flex";
            actions.style.justifyContent = "flex-end";
            actions.style.gap = "8px";
            const cancelBtn = document.createElement("button");
            cancelBtn.type = "button";
            cancelBtn.className = "mrs-btn";
            cancelBtn.textContent = "取消";
            const okBtn = document.createElement("button");
            okBtn.type = "button";
            okBtn.className = "mrs-btn mrs-primary";
            okBtn.textContent = "确认切换";
            let settled = false;
            const finish = val => {
                if (settled) return;
                settled = true;
                dlg.close();
                resolve(val);
            };
            cancelBtn.onclick = () => finish(false);
            okBtn.onclick = () => finish(true);
            dlg.addEventListener("close", () => {
                if (!settled) { settled = true; resolve(false); }
                dlg.remove();
            }, { once: true });
            actions.append(cancelBtn, okBtn);
            dlg.append(p, actions);
            document.body.append(dlg);
            dlg.showModal();
        });
    }

    async function useGeneratedImage(key) {
        if (state.baseKey === key && state.baseImg) return true;
        if ([...state.layers.values()].some(hasInk) && !(await repaintConfirmDialog("换成最近成图会清空当前涂选。要继续吗？"))) {
            return false;
        }
        if (!await loadBaseKey(key)) return false;
        for (const layer of state.layers.values()) layer.ctx.clearRect(0, 0, layer.canvas.width, layer.canvas.height);
        state.undo = [];
        syncUndoButton();
        saveLayers();
        redraw();
        node.graph?.change?.();
        return true;
    }

    function refreshLatestImage() {
        const key = node.properties?.moss_latest_generated_image;
        latestBtn.hidden = !node.properties?.moss_repaint_from_generation;
        latestBtn.disabled = !key;
        latestBtn.title = key ? key.slice("output:".length) : "生图输出保存后可直接载入";
    }

    latestBtn.onclick = async () => {
        const key = node.properties?.moss_latest_generated_image;
        if (!key || latestBtn.disabled) return;
        latestBtn.disabled = true;
        try {
            await useGeneratedImage(key);
        } catch (error) {
            setStatus(error.message || "成图载入失败", "error");
        } finally {
            refreshLatestImage();
        }
    };

    async function uploadBase(file) {
        if (!file) return;
        setStatus("正在上传底图…");
        const form = new FormData();
        form.append("image", file);
        form.append("overwrite", "false");
        const resp = await api.fetchApi("/upload/image", { method: "POST", body: form });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data?.error || `上传底图失败（HTTP ${resp.status}）`);
        const sub = data.subfolder ? `${data.subfolder}/` : "";
        const key = `input:${sub}${data.name}`;
        await loadBaseKey(key);
    }

    function eventPoint(ev) {
        const rect = canvas.getBoundingClientRect();
        const sx = canvas.width / Math.max(1, rect.width);
        const sy = canvas.height / Math.max(1, rect.height);
        return {
            x: Math.min(canvas.width, Math.max(0, (ev.clientX - rect.left) * sx)),
            y: Math.min(canvas.height, Math.max(0, (ev.clientY - rect.top) * sy)),
        };
    }

    function activeLayer() {
        if (!state.active || !state.features.includes(state.active)) {
            setStatus("请先选择重绘特征。", "error");
            return null;
        }
        return ensureLayer(state.active);
    }

    function beginStroke(pt) {
        const layer = activeLayer();
        if (!layer) return null;
        if (!layer.enabled) {
            setStatus(`特征「${layer.name}」未启用，请取消勾选后重试或勾选启用。`, "error");
            return null;
        }
        pushUndo(layer);
        const lctx = layer.ctx;
        lctx.save();
        lctx.lineCap = "round";
        lctx.lineJoin = "round";
        lctx.lineWidth = state.brush;
        lctx.strokeStyle = "#ffffff";
        lctx.fillStyle = "#ffffff";
        lctx.globalCompositeOperation = state.tool === "eraser" ? "destination-out" : "source-over";
        lctx.beginPath();
        lctx.arc(pt.x, pt.y, state.brush / 2, 0, Math.PI * 2);
        if (state.tool === "eraser") {
            lctx.fillStyle = "#000000";
            lctx.fill();
        } else {
            lctx.fill();
        }
        lctx.beginPath();
        lctx.moveTo(pt.x, pt.y);
        return { layer, lctx, last: pt };
    }

    function onPointerDown(ev) {
        if (ev.button !== undefined && ev.button !== 0) return;
        if (!state.baseImg) {
            setStatus("请先选择底图，再涂抹重绘区域。", "error");
            return;
        }
        const pt = eventPoint(ev);
        canvas.setPointerCapture?.(ev.pointerId);
        ev.preventDefault();
        if (state.tool === "brush" || state.tool === "eraser") {
            const stroke = beginStroke(pt);
            if (!stroke) return;
            state.drag = { kind: "stroke", ...stroke, pointerId: ev.pointerId };
            redraw();
        } else {
            state.drag = { kind: state.tool, x: pt.x, y: pt.y, ex: pt.x, ey: pt.y, pts: [pt], pointerId: ev.pointerId };
        }
    }

    function onPointerMove(ev) {
        if (!state.drag || (state.drag.pointerId !== undefined && state.drag.pointerId !== ev.pointerId)) return;
        const pt = eventPoint(ev);
        ev.preventDefault();
        if (state.drag.kind === "stroke") {
            const { lctx } = state.drag;
            lctx.lineTo(pt.x, pt.y);
            lctx.stroke();
            state.drag.last = pt;
            redraw();
        } else if (state.drag.kind === "rect") {
            state.drag.ex = pt.x; state.drag.ey = pt.y;
            redraw();
        } else if (state.drag.kind === "lasso") {
            state.drag.pts.push(pt);
            redraw();
        }
    }

    function finishDrag(ev) {
        if (!state.drag) return;
        if (ev && state.drag.pointerId !== undefined && state.drag.pointerId !== ev.pointerId) return;
        const drag = state.drag;
        try { canvas.releasePointerCapture?.(drag.pointerId); } catch { /* ignore */ }
        state.drag = null;
        if (drag.kind === "stroke") {
            drag.lctx.restore();
            saveLayers();
            redraw();
            return;
        }
        const pt = ev ? eventPoint(ev) : { x: drag.ex, y: drag.ey };
        const layer = activeLayer();
        if (!layer) { redraw(); return; }
        if (drag.kind === "rect") {
            drag.ex = pt.x; drag.ey = pt.y;
            if (Math.abs(drag.ex - drag.x) < 3 || Math.abs(drag.ey - drag.y) < 3) { redraw(); return; }
        } else if (drag.kind === "lasso") {
            drag.pts.push(pt);
            if (drag.pts.length < 4) { redraw(); return; }
        }
        pushUndo(layer);
        const lctx = layer.ctx;
        lctx.save();
        lctx.fillStyle = "#ffffff";
        lctx.beginPath();
        if (drag.kind === "rect") {
            lctx.rect(Math.min(drag.x, drag.ex), Math.min(drag.y, drag.ey), Math.abs(drag.ex - drag.x), Math.abs(drag.ey - drag.y));
        } else {
            lctx.moveTo(drag.pts[0].x, drag.pts[0].y);
            for (let i = 1; i < drag.pts.length; i++) lctx.lineTo(drag.pts[i].x, drag.pts[i].y);
            lctx.closePath();
        }
        lctx.fill();
        lctx.restore();
        saveLayers();
        redraw();
    }

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", finishDrag);
    canvas.addEventListener("pointercancel", finishDrag);

    for (const [key, b] of Object.entries(toolButtons)) {
        b.addEventListener("click", () => {
            state.tool = key;
            for (const [k, btn] of Object.entries(toolButtons)) btn.setAttribute("aria-pressed", String(k === key));
            redraw();
        });
    }
    brushInput.addEventListener("input", () => {
        state.brush = clampNumber(brushInput.value, 4, 96, 24);
        brushVal.textContent = String(Math.round(state.brush));
    });
    undoBtn.addEventListener("click", () => { undo(); });
    depthViewBtn.addEventListener("click", () => {
        state.depthView = !state.depthView;
        depthViewBtn.setAttribute("aria-pressed", String(state.depthView));
        redraw();
    });
    clearAllBtn.addEventListener("click", () => {
        for (const layer of state.layers.values()) {
            if (hasInk(layer)) pushUndo(layer);
            layer.ctx.clearRect(0, 0, layer.canvas.width, layer.canvas.height);
        }
        saveLayers(); redraw();
    });
    autoScopeBtn.addEventListener("click", async () => {
        const promptText = semanticInput.value.trim();
        if (!state.baseKey) { setStatus("请先选择底图，再按语义自动选区。", "error"); return; }
        if (!promptText) { setStatus("请先输入语义重绘提示词（例如：把服装换成红色夹克）。", "error"); return; }
        autoScopeBtn.disabled = true;
        setStatus("正在按语义提示词自动识别底图区域…");
        try {
            const resp = await api.fetchApi("/moss_character/scope_layers", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ file: state.baseKey, prompt: promptText, allowed: state.features }),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data?.error || `自动选区失败（HTTP ${resp.status}）`);
            const generated = data?.layers || {};
            const applied = [];
            for (const [name, png] of Object.entries(generated)) {
                if (!png || !state.features.includes(name)) continue;
                const layer = ensureLayer(name);
                pushUndo(layer);
                const img = await loadDataImage("data:image/png;base64," + png);
                layer.ctx.clearRect(0, 0, layer.canvas.width, layer.canvas.height);
                layer.ctx.drawImage(img, 0, 0, layer.canvas.width, layer.canvas.height);
                layer.enabled = true;
                applied.push(name);
            }
            if (applied.length) {
                state.active = applied[0];
                saveLayers();
                renderSide();
                redraw();
                setStatus(`已按语义自动选区：${applied.join("、")}（可用画笔/橡皮继续微调）`, "ok");
            } else {
                const errs = Object.values(data?.errors || {}).join("；");
                setStatus(errs || "未能从底图自动定位对应区域，请手绘涂选。", "error");
            }
        } catch (err) {
            setStatus(err?.message || "自动选区失败", "error");
        } finally {
            autoScopeBtn.disabled = false;
        }
    });
    pickBtn.addEventListener("click", () => openImageLibrary("output", async (key) => {
        await loadBaseKey(key);
    }));
    uploadBtn.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", async () => {
        const file = fileInput.files?.[0];
        fileInput.value = "";
        if (!file) return;
        try { await uploadBase(file); } catch (err) { setStatus(err?.message || "上传底图失败", "error"); }
    });
    presetSelect.addEventListener("change", async () => {
        try {
            await loadPresetDetails(presetSelect.value);
            setStatus(`已切换预设：${presetSelect.value.replace(/\.safetensors$/i, "")}`, "ok");
        } catch (err) {
            setStatus(err?.message || "切换预设失败", "error");
        }
    });
    refreshBtn.addEventListener("click", async () => {
        try {
            const resp = await api.fetchApi("/moss_character/preset_details?preset=");
            const data = await resp.json().catch(() => ({}));
            fillPresetOptions(data?.options || []);
            await loadPresetDetails(presetSelect.value);
            setStatus("预设列表已刷新。", "ok");
        } catch (err) {
            setStatus(err?.message || "刷新失败", "error");
        }
    });
    if (adapterWidget) {
        const options = Array.isArray(adapterWidget.options?.values) ? adapterWidget.options.values : [];
        adapterSelect.innerHTML = "";
        for (const name of options) {
            const o = document.createElement("option");
            o.value = name; o.textContent = String(name).replace(/\.safetensors$/i, "");
            adapterSelect.append(o);
        }
        adapterSelect.value = adapterWidget.value || options[0] || "";
        adapterSelect.addEventListener("change", () => {
            adapterWidget.value = adapterSelect.value;
            adapterWidget.callback?.(adapterWidget.value);
        });
    }

    function readDims() {
        const cw = clampNumber(cwWidget?.value, 64, 1024, 384);
        const ch = clampNumber(chWidget?.value, 64, 1024, 576);
        return { cw: Math.round(cw), ch: Math.round(ch) };
    }

    let restoreToken = 0;
    async function restoreFromWidgets() {
        if (node.__mrsDisposed) return;
        refreshLatestImage();
        const my = ++restoreToken;
        const dims = readDims();
        resizeCanvas(dims.cw, dims.ch);
        state.undo = [];
        syncUndoButton();
        let rows = [];
        try {
            rows = JSON.parse(scopeWidget?.value || "[]");
            if (!Array.isArray(rows)) rows = [];
        } catch { rows = []; }
        await restoreMaskLayers(rows);
        if (my !== restoreToken || node.__mrsDisposed) return;
        baseName.textContent = "底图：未选择";
        baseName.title = "";
        state.baseKey = "";
        redraw();
        if (semanticPromptWidget) semanticInput.value = semanticPromptWidget.value || "";
        if (semanticModeWidget) semanticModeSelect.value = semanticModeWidget.value || "自动语义调权";
        const savedPreset = presetWidget?.value || "";
        try {
            await refreshPresets({ selectFirst: true });
            if (savedPreset && savedPreset !== "新建预设" && presetSelect.value !== savedPreset
                && [...presetSelect.options].some(o => o.value === savedPreset)) {
                presetSelect.value = savedPreset;
                await loadPresetDetails(savedPreset);
            }
        } catch (err) {
            if (my === restoreToken) setStatus(err?.message || "读取预设失败", "error");
        }
        if (my !== restoreToken || node.__mrsDisposed) return;
        const baseKey = baseWidget?.value;
        if (baseKey) {
            try {
                await loadBaseKey(baseKey, { updateBaseWidget: false, syncDims: false, quiet: true });
                if (my === restoreToken) setStatus("已恢复底图与涂选。", "ok");
            } catch (err) {
                if (my === restoreToken) setStatus(err?.message || "读取底图失败", "error");
            }
        } else if (my === restoreToken) {
            setStatus("请选择底图，并涂抹要重绘的区域。");
        }
    }

    async function handleOutput(output) {
        const saved = output?.moss_repaint_saved?.[0];
        const image = output?.moss_repaint_image?.[0];
        if (!saved && !image) return;
        const key = (saved || `output:${image.subfolder ? image.subfolder + "/" : ""}${image.filename}`).replaceAll("\\", "/");
        try {
            if (!await loadBaseKey(key, { updateBaseWidget: true, syncDims: false, quiet: true })) return;
            state.undo = [];
            syncUndoButton();
            const features = output?.moss_scoped_features || [];
            setStatus(`重绘完成并已保存：${key.replace(/^output:/, "")}${features.length ? `（特征：${features.join("、")}）` : "；已作为新底图"}`,
                "ok");
        } catch (err) {
            setStatus(`重绘已保存，但刷新预览失败：${err?.message || err}`, "error");
        }
    }

    const studio = { restoreFromWidgets, handleOutput, useGeneratedImage, refreshLatestImage, syncConnectedPresetConfig, dispose: () => drawingDialog?.close() };
    node.__mossOnPresetConfigChanged = () => studio.syncConnectedPresetConfig();
    restoreFromWidgets();
    return studio;
}

app.registerExtension({
    name: "Moss.ReactComfy.RepaintStudio",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name === "SaveImage") {
            const executed = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (output, ...args) {
                const result = executed?.call(this, output, ...args);
                if (this.properties?.moss_region !== "generate") return result;
                const image = output?.images?.findLast(item => item.type === "output" && item.filename);
                if (!image) return result;
                const path = [image.subfolder, image.filename].filter(Boolean).join("/").replaceAll("\\", "/");
                let stored = false;
                for (const node of this.graph?._nodes ?? []) {
                    if (node.comfyClass !== NODE_CLASS || !node.properties?.moss_repaint_from_generation) continue;
                    node.properties.moss_latest_generated_image = `output:${path}`;
                    node.__mossRepaintStudio?.refreshLatestImage();
                    stored = true;
                }
                if (stored) this.graph.change?.();
                return result;
            };
            return;
        }
        if (nodeData?.name !== NODE_CLASS) return;
        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated?.apply(this, arguments);
            const node = this;
            if (node.__mrsReady) return result;
            node.__mrsReady = true;
            const host = dom("div", "mrs-host");
            let studio = null;
            const widget = node.addDOMWidget("moss_repaint_studio", "MossRepaintStudio", host, {
                serialize: false,
                hideOnZoom: false,
                getMinHeight: () => 620,
            });
            studio = mountRepaintStudio(node, host);
            node.__mossRepaintStudio = studio;
            if (Array.isArray(node.size)) {
                node.setSize([Math.max(760, node.size[0] || 0), Math.max(1020, node.size[1] || 0)]);
            }
            if (widget) widget.options = { ...(widget.options || {}), serialize: false };
            const configure = node.onConfigure;
            node.onConfigure = function (...args) {
                const configured = configure?.apply(this, args);
                const run = () => studio?.restoreFromWidgets?.();
                setTimeout(run, 0);
                setTimeout(run, 160);
                return configured;
            };
            const executed = node.onExecuted;
            node.onExecuted = function (output) {
                const res = executed?.apply(this, arguments);
                studio?.handleOutput?.(output);
                return res;
            };
            const removed = node.onRemoved;
            node.onRemoved = function (...args) {
                node.__mrsDisposed = true;
                studio.dispose();
                delete node.__mossRepaintStudio;
                return removed?.apply(this, args);
            };
            if (node.graph) {
                setTimeout(() => studio?.restoreFromWidgets?.(), 0);
                setTimeout(() => studio?.restoreFromWidgets?.(), 160);
            }
            return result;
        };
    },
});
