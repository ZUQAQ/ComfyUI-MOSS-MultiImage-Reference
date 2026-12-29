import { app } from "../../scripts/app.js";
import { hideBackingWidget } from "./preset_controls.js";

const NODE = "MossModuleControl";
const MUTE = 2;
const PREVIOUS_MODE = "moss_module_previous_mode";
const PREVIOUS_COLLAPSED = "moss_module_previous_collapsed";

function collectModules(graph) {
    const modules = new Map();
    for (const node of graph?._nodes ?? []) {
        const key = node.properties?.moss_module;
        if (node.comfyClass === NODE || typeof key !== "string" || !key.trim()) continue;
        if (!modules.has(key)) modules.set(key, {label: node.properties.moss_module_label || key, nodes: []});
        modules.get(key).nodes.push(node);
    }
    return modules;
}

function readStates(widget) {
    try {
        const data = JSON.parse(widget.value);
        if (data && typeof data === "object" && !Array.isArray(data)) return new Map(Object.entries(data));
    } catch { /* Fall back to safe defaults for invalid payloads. */ }
    return new Map();
}

function applyMute(module, enabled) {
    for (const node of module.nodes) {
        if (!enabled) {
            if (node.mode !== MUTE) {
                node.properties[PREVIOUS_MODE] = node.mode;
                node.mode = MUTE;
            }
            const alreadyCollapsed = Boolean(node.flags?.collapsed);
            if (node.properties[PREVIOUS_COLLAPSED] === undefined) {
                node.properties[PREVIOUS_COLLAPSED] = alreadyCollapsed;
            }
            if (!alreadyCollapsed && typeof node.collapse === "function") {
                try { node.collapse(true); } catch { /* ignore */ }
            }
        } else {
            if (node.mode === MUTE) {
                node.mode = node.properties[PREVIOUS_MODE] ?? 0;
                delete node.properties[PREVIOUS_MODE];
            }
            const wasCollapsed = node.properties[PREVIOUS_COLLAPSED] === true;
            delete node.properties[PREVIOUS_COLLAPSED];
            if (!wasCollapsed && node.flags?.collapsed && typeof node.collapse === "function") {
                try { node.collapse(false); } catch { /* ignore */ }
            }
        }
        node.setDirtyCanvas?.(true, true);
    }
}

function mountController(node) {
    const backing = node.widgets?.find(widget => widget.name === "module_states");
    if (!backing) return;
    hideBackingWidget(backing);
    const host = document.createElement("div");
    host.className = "mcr-module-control";
    host.setAttribute("role", "group");
    host.setAttribute("aria-label", "模块中控");
    node.addDOMWidget("moss_module_controls", "MossModuleControls", host, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => Math.max(42, host.childElementCount * 37 + 12),
    });

    function refresh() {
        const graph = node.graph;
        if (!graph) return;
        const states = readStates(backing);
        const modules = collectModules(graph);
        host.replaceChildren();
        for (const [key, module] of modules) {
            const enabled = states.get(key) === true;
            applyMute(module, enabled);
            const button = document.createElement("button");
            button.type = "button";
            button.setAttribute("aria-label", module.label);
            const label = document.createElement("span");
            label.textContent = module.label;
            const state = document.createElement("span");
            state.className = "mcr-module-state";
            const showState = active => {
                button.setAttribute("aria-pressed", String(active));
                state.textContent = active ? "执行" : "静音 · 已折叠";
            };
            showState(enabled);
            button.append(label, state);
            button.onclick = () => {
                const current = collectModules(graph).get(key);
                if (!current) return;
                const nextStates = readStates(backing);
                const active = nextStates.get(key) !== true;
                nextStates.set(key, active);
                backing.value = JSON.stringify(Object.fromEntries(nextStates));
                applyMute(current, active);
                showState(active);
                graph.change?.();
                graph.setDirtyCanvas?.(true, true);
            };
            host.append(button);
        }
        if (!modules.size) host.textContent = "当前没有已配置的模块";
        graph.setDirtyCanvas?.(true, true);
    }

    const configure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configure?.apply(this, args);
        queueMicrotask(refresh);
        return result;
    };
    node.__mossRefreshModules = refresh;
    queueMicrotask(refresh);
}

const style = document.createElement("link");
style.rel = "stylesheet";
style.href = new URL("./module_control.css", import.meta.url).href;
document.head.append(style);

app.registerExtension({
    name: "MOSS.ModuleControl",
    nodeCreated(node) {
        if (node.comfyClass === NODE) mountController(node);
    },
    afterConfigureGraph() {
        for (const node of app.graph?._nodes ?? []) node.__mossRefreshModules?.();
    },
});
