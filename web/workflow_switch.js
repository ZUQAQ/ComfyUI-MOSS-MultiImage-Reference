import { app } from "../../scripts/app.js";
import { hideBackingWidget } from "./preset_controls.js";

export const REGION_KEY = "moss_region";
const SWITCH_CLASS = "MossWorkflowSwitch";
const REGION_NODE = { "生图": "generate", "重绘": "repaint" };
const LATEST_IMAGE = "moss_latest_generated_image";

const STYLESHEET = new URL("./workflow_switch.css", import.meta.url).href;
if (!document.querySelector(`link[data-mcr-style="${STYLESHEET}"]`)) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = STYLESHEET;
    link.dataset.mcrStyle = STYLESHEET;
    document.head.append(link);
}

function dom(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

function findSwitch(graph) {
    return (graph?._nodes ?? []).find(node => node?.comfyClass === SWITCH_CLASS || node?.type === SWITCH_CLASS) ?? null;
}

function switchRegionValue(switchNode) {
    const value = switchNode?.widgets?.find(widget => widget.name === "region")?.value;
    return REGION_NODE[value] ?? "generate";
}

function activeRegionKey(graph) {
    const switchNode = findSwitch(graph);
    return switchNode ? switchRegionValue(switchNode) : null;
}

function setWidgetsHidden(node, hidden) {
    for (const widget of node?.widgets ?? []) {
        for (const element of [widget.element, widget.inputEl]) {
            if (!(element instanceof HTMLElement)) continue;
            if (hidden) {
                if (element.dataset.mossRegionHidden === "1") continue;
                element.dataset.mossRegionDisplay = element.style.display;
                element.dataset.mossRegionHidden = "1";
                element.style.display = "none";
            } else if (element.dataset.mossRegionHidden === "1") {
                element.style.display = element.dataset.mossRegionDisplay ?? "";
                delete element.dataset.mossRegionHidden;
                delete element.dataset.mossRegionDisplay;
            }
        }
    }
}

function nodeBoundingRegion(graph, regionKey) {
    // 生图区把共享的模型/说明节点一起纳入取景；重绘区只聚焦手绘节点，避免整图缩太小。
    const nodes = (graph?._nodes ?? []).filter(node => {
        const nodeRegion = node?.properties?.[REGION_KEY];
        if (node?.comfyClass === SWITCH_CLASS || node?.type === SWITCH_CLASS) return false;
        if (nodeRegion === regionKey) return true;
        return regionKey === "generate" && !nodeRegion;
    });
    if (!nodes.length) return null;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const node of nodes) {
        const bounds = node.getBounding?.() ?? [node.pos[0], node.pos[1], node.size[0], node.size[1]];
        minX = Math.min(minX, bounds[0]);
        minY = Math.min(minY, bounds[1]);
        maxX = Math.max(maxX, bounds[0] + bounds[2]);
        maxY = Math.max(maxY, bounds[1] + bounds[3]);
    }
    return { minX, minY, maxX, maxY };
}

function recenterOnRegion(canvas, regionKey) {
    const ds = canvas?.ds;
    const bounds = nodeBoundingRegion(canvas?.graph ?? app.graph, regionKey);
    if (!ds || !bounds) return;
    const el = canvas?.canvas;
    const width = el?.clientWidth || el?.width || window.innerWidth;
    const height = el?.clientHeight || el?.height || window.innerHeight;
    // ComfyUI 左侧图标栏和顶部工具条会盖住画布边缘，留出安全区。
    const left = 96;
    const top = 132;
    const right = 18;
    const bottom = 64;
    const usableW = Math.max(320, width - left - right);
    const usableH = Math.max(280, height - top - bottom);
    const margin = 58;
    const bw = Math.max(1, bounds.maxX - bounds.minX + margin * 2);
    const bh = Math.max(1, bounds.maxY - bounds.minY + margin * 2);
    const scale = Math.max(0.30, Math.min(1.0, Math.min(usableW / bw, usableH / bh)));
    const cx = (bounds.minX + bounds.maxX) / 2;
    const cy = (bounds.minY + bounds.maxY) / 2;
    ds.scale = scale;
    // LiteGraph 的 ds.offset 在 scale 之后做 translate，换算成屏幕像素时要除以 scale。
    ds.offset = [
        (left + usableW / 2 - cx * scale) / scale,
        (top + usableH / 2 - cy * scale) / scale,
    ];
    canvas.setDirty?.(true, true);
    canvas.draw?.();
}

let overlay = null;
let boundSwitch = null;

function pickRegion(switchNode, value) {
    const widget = switchNode?.widgets?.find(item => item.name === "region");
    if (!widget || widget.value === value) return;
    widget.value = value;
    widget.callback?.(value);
    switchNode.graph?.change?.();
    applyWorkflowRegion(switchNode, { recenter: true });
}

function repaintNode(graph) {
    return graph?._nodes?.find(node => node.comfyClass === "MossRepaintStudio" && node.properties?.[REGION_KEY] === "repaint");
}

function ensureOverlay() {
    if (overlay) return overlay;
    const root = dom("div", "mcr-region-fixed");
    const inner = dom("div", "mcr-region-switch");
    const title = dom("strong", "mcr-region-title", "MOSS 多图参考");
    const buttons = dom("div", "mcr-region-buttons");
    buttons.setAttribute("role", "group");
    buttons.setAttribute("aria-label", "工作区");
    const options = [
        ["生图", "生图", "制作预设和生成图片"],
        ["重绘", "重绘", "在底图上涂选区域"],
    ];
    const entries = [];
    for (const [value, label, detail] of options) {
        const button = dom("button", "mcr-region-btn");
        button.type = "button";
        button.title = detail;
        button.dataset.region = value;
        button.textContent = label;
        button.addEventListener("click", () => pickRegion(boundSwitch, value));
        buttons.append(button);
        entries.push([value, button]);
    }
    const transfer = dom("button", "mcr-region-transfer", "用最近成图重绘");
    transfer.type = "button";
    const status = dom("span", "mcr-region-status");
    status.setAttribute("role", "status");
    overlay = { root, entries, transfer, status, transferring: false };
    transfer.addEventListener("click", async () => {
        const source = boundSwitch;
        const key = source?.properties?.[LATEST_IMAGE];
        const studio = repaintNode(source?.graph)?.__mossRepaintStudio;
        if (!key || !studio || overlay.transferring) return;
        overlay.transferring = true;
        status.textContent = "正在载入成图…";
        refreshOverlay();
        try {
            const loaded = await studio.useGeneratedImage(key);
            if (loaded && boundSwitch === source) pickRegion(source, "重绘");
            status.textContent = loaded && boundSwitch === source ? "已载入成图" : "";
        } catch (error) {
            status.textContent = error.message || "成图载入失败";
        } finally {
            overlay.transferring = false;
            refreshOverlay();
        }
    });
    inner.append(title, buttons, transfer, status);
    root.append(inner);
    document.body.append(root);
    return overlay;
}

function refreshOverlay() {
    const ui = overlay ?? ensureOverlay();
    const switchNode = findSwitch(app.graph);
    if (!switchNode) {
        boundSwitch = null;
        ui.root.style.display = "none";
        return;
    }
    if (boundSwitch !== switchNode) ui.status.textContent = "";
    boundSwitch = switchNode;
    ui.root.style.display = "";
    const current = switchNode.widgets?.find(widget => widget.name === "region")?.value ?? "生图";
    for (const [value, button] of ui.entries) {
        const active = value === current;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", active ? "true" : "false");
    }
    const key = switchNode.properties?.[LATEST_IMAGE];
    const studio = repaintNode(switchNode.graph)?.__mossRepaintStudio;
    ui.transfer.hidden = !studio;
    ui.transfer.disabled = !key || ui.transferring;
    ui.transfer.title = key ? key.slice("output:".length) : "生图区保存一张图片后可直接带入重绘";
}

export function applyWorkflowRegion(switchNode, { recenter = true } = {}) {
    const graph = switchNode?.graph;
    if (!graph) return "generate";
    const regionKey = switchRegionValue(switchNode);
    for (const node of graph._nodes ?? []) {
        const nodeRegion = node?.properties?.[REGION_KEY];
        if (!nodeRegion) continue;
        const active = nodeRegion === regionKey;
        if (active) {
            if (node.mode === 2) node.mode = 0;
        } else if (node.mode !== 2) {
            node.mode = 2;
        }
        setWidgetsHidden(node, !active);
        node.setDirtyCanvas?.(true, true);
    }
    switchNode.properties = switchNode.properties ?? {};
    switchNode.properties.moss_active_region = regionKey;
    switchNode.setDirtyCanvas?.(true, true);
    if (recenter) recenterOnRegion(app.canvas, regionKey);
    graph.setDirtyCanvas?.(true, true);
    app.canvas?.setDirty?.(true, true);
    refreshOverlay();
    return regionKey;
}

function installCanvasHooks(canvas) {
    if (!canvas || canvas.__mossRegionHooked) return;
    canvas.__mossRegionHooked = true;

    const drawNode = canvas.drawNode;
    if (typeof drawNode === "function") {
        canvas.drawNode = function (node, ...args) {
            if (node?.comfyClass === SWITCH_CLASS || node?.type === SWITCH_CLASS) return;
            const region = node?.properties?.[REGION_KEY];
            const current = activeRegionKey(node?.graph ?? app.graph);
            if (region && current && region !== current) return;
            return drawNode.call(this, node, ...args);
        };
    }

    const drawConnections = canvas.drawConnections;
    if (typeof drawConnections === "function") {
        canvas.drawConnections = function (...args) {
            const graph = app.graph;
            const current = activeRegionKey(graph);
            if (!current) return drawConnections.apply(this, args);
            const hiddenIds = new Set();
            for (const node of graph?._nodes ?? []) {
                const region = node?.properties?.[REGION_KEY];
                if (region && region !== current) hiddenIds.add(String(node.id));
            }
            if (!hiddenIds.size) return drawConnections.apply(this, args);
            const isHiddenLink = link => hiddenIds.has(String(link?.origin_id)) || hiddenIds.has(String(link?.target_id));
            const links = graph.links;
            if (links instanceof Map) {
                const removed = [];
                for (const [id, link] of links) if (isHiddenLink(link)) removed.push([id, link]);
                if (!removed.length) return drawConnections.apply(this, args);
                for (const [id] of removed) links.delete(id);
                try {
                    return drawConnections.apply(this, args);
                } finally {
                    for (const [id, link] of removed) links.set(id, link);
                }
            }
            if (Array.isArray(links)) {
                const removed = [];
                for (let index = links.length - 1; index >= 0; index--) {
                    if (isHiddenLink(links[index])) removed.push([index, links[index]]);
                }
                for (const [index] of removed) links.splice(index, 1);
                try {
                    return drawConnections.apply(this, args);
                } finally {
                    for (const [index, link] of removed.reverse()) links.splice(index, 0, link);
                }
            }
            return drawConnections.apply(this, args);
        };
    }

    const drawGroups = canvas.drawGroups;
    if (typeof drawGroups === "function") {
        canvas.drawGroups = function (...args) {
            const graph = app.graph;
            const current = activeRegionKey(graph);
            const groups = graph?._groups;
            if (!current || !Array.isArray(groups)) return drawGroups.apply(this, args);
            const hidden = groups.filter(group => {
                const region = group?.flags?.[REGION_KEY] ?? group?.properties?.[REGION_KEY];
                return region && region !== current;
            });
            if (!hidden.length) return drawGroups.apply(this, args);
            const snapshot = groups.slice();
            for (const group of hidden) {
                const index = groups.indexOf(group);
                if (index >= 0) groups.splice(index, 1);
            }
            try {
                return drawGroups.apply(this, args);
            } finally {
                groups.splice(0, groups.length, ...snapshot);
            }
        };
    }
}

app.registerExtension({
    name: "Moss.ReactComfy.WorkflowSwitch",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name === "SaveImage") {
            const executed = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (output, ...args) {
                const result = executed?.call(this, output, ...args);
                if (this.properties?.[REGION_KEY] !== "generate") return result;
                const switchNode = findSwitch(this.graph);
                const image = output?.images?.findLast(item => item.type === "output" && item.filename);
                if (switchNode && image) {
                    const path = [image.subfolder, image.filename].filter(Boolean).join("/").replaceAll("\\", "/");
                    switchNode.properties[LATEST_IMAGE] = `output:${path}`;
                    this.graph.change?.();
                    if (this.graph === app.graph) refreshOverlay();
                }
                return result;
            };
            return;
        }
        if (nodeData?.name !== SWITCH_CLASS) return;
        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated?.apply(this, arguments);
            const switchNode = this;
            if (switchNode.__mossRegionReady) return result;
            switchNode.__mossRegionReady = true;
            const regionWidget = switchNode.widgets?.find(widget => widget.name === "region");
            if (regionWidget) hideBackingWidget(regionWidget);
            // 开关画成左上角固定浮层，不占画布缩放；节点本体仍随工作流保存。
            switchNode.size = [80, 36];
            const configure = switchNode.onConfigure;
            switchNode.onConfigure = function (...args) {
                const configured = configure?.apply(this, args);
                if (switchNode.graph) {
                    const apply = () => {
                        installCanvasHooks(app.canvas);
                        ensureOverlay();
                        applyWorkflowRegion(switchNode, { recenter: true });
                    };
                    setTimeout(apply, 0);
                    setTimeout(apply, 140);
                }
                return configured;
            };
            const removed = switchNode.onRemoved;
            switchNode.onRemoved = function (...args) {
                if (boundSwitch === switchNode) {
                    boundSwitch = null;
                    if (overlay) overlay.root.style.display = "none";
                }
                return removed?.apply(this, args);
            };
            if (switchNode.graph) {
                setTimeout(() => {
                    installCanvasHooks(app.canvas);
                    ensureOverlay();
                    applyWorkflowRegion(switchNode, { recenter: true });
                }, 0);
            }
            return result;
        };
    },
    setup() {
        installCanvasHooks(app.canvas);
        ensureOverlay();
        refreshOverlay();
        const timer = setInterval(() => {
            if (!app.canvas?.__mossRegionHooked) installCanvasHooks(app.canvas);
            const current = findSwitch(app.graph);
            if (current !== boundSwitch) {
                if (current) {
                    applyWorkflowRegion(current, { recenter: false });
                }
                refreshOverlay();
            } else if (!current && overlay && overlay.root.style.display !== "none") {
                refreshOverlay();
            } else if (current) {
                refreshOverlay();
            }
        }, 500);
        if (timer?.unref) timer.unref();
    },
});
