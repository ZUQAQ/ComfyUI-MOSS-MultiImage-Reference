import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { createPoseBrush } from "./pose_brush.js";
import { POSE_EDGES } from "./pose_geometry.js";
import { isSimple, SUBJECT } from "./project_mode.js";
import { quickModes } from "./quick_modes.js";
import { getConnectedPresetConfigNode, getPresetConfigSnapshot } from "./preset_manager.js";

const COLORS = ["#67d9a2", "#f3a544", "#71a5ff", "#e879f9", "#f87171", "#facc15", "#38bdf8", "#a3e635"];
const MAX_BRUSH = 128;
const MAX_UNDO = 20;
const DEFAULT_DEPTHS = { 背景: 0.15, 角色: 0.75, 主体: 0.75, 脸: 0.8, 头发: 0.78, 服装: 0.7, 帽子: 0.85, 眼镜: 0.88, 配饰: 0.82 };
const lookup = (node, name) => node.widgets?.find(widget => widget.name === name);
const clamp = (value, min = 0, max = 1) => Math.max(min, Math.min(max, value));
const defaultDepthFor = name => {
  const tail = String(name || "").split("·").pop().trim();
  return DEFAULT_DEPTHS[name] ?? DEFAULT_DEPTHS[tail] ?? 0.5;
};

function ensureStyle() {
  if (document.getElementById("moss-generation-control-style")) return;
  const style = document.createElement("link");
  style.id = "moss-generation-control-style";
  style.rel = "stylesheet";
  style.href = new URL("./generation_control.css", import.meta.url).href;
  document.head.append(style);
}

function button(text, click) {
  const element = document.createElement("button");
  element.type = "button";
  element.textContent = text;
  element.onclick = click;
  return element;
}

function readJSON(widget, fallback) {
  try { return JSON.parse(widget?.value) ?? fallback; } catch { return fallback; }
}

function makeCanvas(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function validRect(value) {
  return Array.isArray(value) && value.length === 4
    && value.every(item => typeof item === "number" && Number.isFinite(item))
    && value[0] < value[2] && value[1] < value[3];
}

async function resolveAvailableFeatures(node) {
  const manager = getConnectedPresetConfigNode(node, "preset_config");
  if (manager) {
    const snap = getPresetConfigSnapshot(manager);
    if (snap?.items?.length) {
      return {
        sourceLabel: `配置 · ${snap.name || "未命名"}`,
        features: snap.items.map(item => ({
          name: String(item.alias || item.feature),
          defaultEnabled: item.enabled !== false,
          defaultStrength: Number.isFinite(Number(item.weight)) ? Number(item.weight) : 1.0,
        })),
      };
    }
    if (snap?.name) {
      try {
        const resp = await api.fetchApi("/moss_character/presets/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "load", name: snap.name }),
        });
        if (resp.ok) {
          const data = await resp.json();
          const items = data?.config?.items || [];
          return {
            sourceLabel: `配置 · ${snap.name}`,
            features: items.map(item => ({
              name: String(item.alias || item.feature),
              defaultEnabled: item.enabled !== false,
              defaultStrength: Number.isFinite(Number(item.weight)) ? Number(item.weight) : 1.0,
            })),
          };
        }
      } catch { /* fall through */ }
    }
  }

  let targets = [];
  if (node?.graph) {
    try {
      targets = (node.getOutputNodes?.(0) || []).filter(item => item.comfyClass === "MossCharacterPresetImage");
    } catch {
      targets = [];
    }
  }
  const target = targets.length === 1 ? targets[0] : null;
  if (target) {
    const targetManager = getConnectedPresetConfigNode(target, "preset_config");
    if (targetManager) {
      const snap = getPresetConfigSnapshot(targetManager);
      if (snap?.items?.length) {
        return {
          sourceLabel: `配置 · ${snap.name || "未命名"}`,
          features: snap.items.map(item => ({
            name: String(item.alias || item.feature),
            defaultEnabled: item.enabled !== false,
            defaultStrength: Number.isFinite(Number(item.weight)) ? Number(item.weight) : 1.0,
          })),
        };
      }
    }
    if (isSimple(target)) {
      return { sourceLabel: "简略模式", features: [{ name: SUBJECT, defaultEnabled: true, defaultStrength: 1.0 }] };
    }
    const preset = lookup(target, "preset")?.value;
    if (preset?.endsWith(".safetensors")) {
      const response = await api.fetchApi("/moss_character/preset_details?" + new URLSearchParams({ preset }));
      if (response.ok) {
        const data = await response.json();
        const names = [...new Set((data.preset?.features || []).map(row => row.name))];
        return {
          sourceLabel: preset.replace(/\.safetensors$/i, ""),
          features: names.map(name => ({ name, defaultEnabled: true, defaultStrength: 1.0 })),
        };
      }
    }
  }
  return { sourceLabel: "", features: [] };
}

function mountUnifiedControls(node, host) {
  ensureStyle();
  const controlsWidget = lookup(node, "feature_controls_json");
  const boxesWidget = lookup(node, "boxes_json");
  const depthsWidget = lookup(node, "layer_depths_json");
  const poseWidget = lookup(node, "skeleton_json");

  const root = document.createElement("div");
  root.className = "gc-inline-root";
  const head = document.createElement("div");
  head.className = "gc-inline-head";
  const title = document.createElement("strong");
  title.textContent = "生成控制";
  const refreshBtn = button("同步", () => sync());
  refreshBtn.className = "gc-inline-btn";
  head.append(title, refreshBtn);

  // 3-Tab Modular Switcher: 特征权重 | 作用域与景深 | 姿态骨架
  let activeTab = "weights";
  const tabBar = document.createElement("div");
  tabBar.className = "gc-inline-tabs";
  const tabDefs = [
    ["weights", "特征权重"],
    ["scope", "作用域与景深"],
    ["pose", "姿态骨架"],
  ];
  const tabBtns = new Map();
  for (const [key, label] of tabDefs) {
    const b = button(label, () => {
      activeTab = key;
      render();
    });
    b.className = "gc-inline-tab";
    tabBtns.set(key, b);
    tabBar.append(b);
  }

  const quickHost = document.createElement("div");
  quickHost.className = "gc-inline-quick";
  const list = document.createElement("div");
  list.className = "gc-inline-list";
  const status = document.createElement("div");
  status.className = "gc-inline-status";
  root.append(head, tabBar, quickHost, list, status);
  host.append(root);

  let currentFeatures = [];
  const lastNonZero = new Map();

  function readState() {
    const raw = readJSON(controlsWidget, {});
    return raw && typeof raw === "object" && !Array.isArray(raw) ? { ...raw } : {};
  }

  function writeState(next) {
    if (!controlsWidget) return;
    controlsWidget.value = JSON.stringify(next);
    controlsWidget.callback?.(controlsWidget.value);
    node.graph?.change?.();
    node.setDirtyCanvas?.(true, true);
  }

  function render() {
    const state = readState();
    const boxes = readJSON(boxesWidget, {});
    const depths = readJSON(depthsWidget, {});
    const pose = readJSON(poseWidget, null);
    for (const [key, b] of tabBtns.entries()) {
      const on = key === activeTab;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    }

    quickHost.replaceChildren();
    list.replaceChildren();

    if (activeTab === "scope") {
      const paintedNames = Object.keys(boxes || {}).filter(k => boxes[k]);
      const actions = document.createElement("div");
      actions.className = "gc-inline-actions";
      const openBtn = button("打开作用域与景深画板", () => editControl(node, "scope"));
      openBtn.className = "gc-inline-btn gc-inline-primary";
      const clearBtn = button("清空作用域", () => {
        if (boxesWidget) {
          boxesWidget.value = "{}";
          boxesWidget.callback?.("{}");
        }
        if (depthsWidget) {
          depthsWidget.value = "{}";
          depthsWidget.callback?.("{}");
        }
        node.graph?.change?.();
        node.setDirtyCanvas?.(true, true);
        render();
      });
      clearBtn.className = "gc-inline-btn";
      clearBtn.disabled = !paintedNames.length;
      actions.append(openBtn, clearBtn);
      quickHost.append(actions);

      const isoWidget = lookup(node, "regional_isolation");
      if (isoWidget) {
        const isoRow = document.createElement("label");
        isoRow.className = "gc-feat-row";
        const isoLbl = document.createElement("span");
        isoLbl.className = "gc-feat-name";
        isoLbl.style.width = "auto";
        isoLbl.textContent = "多角色防串色";
        const isoSel = document.createElement("select");
        isoSel.style.cssText = "margin-left:auto;height:22px;font-size:11px;max-width:190px;";
        const opts = isoWidget.options?.values || ["自动（多角色防串色）", "强力隔离（重叠严格分割）", "关闭"];
        for (const v of opts) isoSel.append(new Option(v, v));
        isoSel.value = isoWidget.value || opts[0];
        isoSel.onchange = () => {
          isoWidget.value = isoSel.value;
          isoWidget.callback?.(isoSel.value);
          node.graph?.change?.();
          node.setDirtyCanvas?.(true, true);
        };
        isoRow.append(isoLbl, isoSel);
        list.append(isoRow);
      }

      if (!paintedNames.length) {
        const empty = document.createElement("div");
        empty.className = "gc-inline-empty";
        empty.textContent = "尚未涂选任何特征作用域。点击上方按钮打开画板涂抹区域并设置远近景深（0 远景 → 1 近景）。";
        list.append(empty);
      } else {
        for (const name of paintedNames) {
          const row = document.createElement("div");
          row.className = "gc-feat-row";
          const d = Number.isFinite(Number(depths?.[name])) ? Number(depths[name]) : 0.5;
          const label = document.createElement("span");
          label.className = "gc-feat-name";
          label.textContent = `${name} ●`;
          const depthText = document.createElement("span");
          depthText.className = "gc-depth-pill";
          depthText.textContent = `景深 ${d.toFixed(2)}（${d >= 0.67 ? "前景" : d <= 0.33 ? "远景" : "中景"}）`;
          row.append(label, depthText);
          list.append(row);
        }
      }
      status.textContent = `已绘制 ${paintedNames.length} 个作用域图层`;
      return;
    }

    if (activeTab === "pose") {
      const jointCount = pose?.joints ? Object.keys(pose.joints).length : 0;
      const actions = document.createElement("div");
      actions.className = "gc-inline-actions";
      const openBtn = button("打开火柴人骨架画板", () => editControl(node, "pose"));
      openBtn.className = "gc-inline-btn gc-inline-primary";
      const clearBtn = button("清空骨架", () => {
        if (poseWidget) {
          poseWidget.value = "";
          poseWidget.callback?.("");
        }
        node.graph?.change?.();
        node.setDirtyCanvas?.(true, true);
        render();
      });
      clearBtn.className = "gc-inline-btn";
      clearBtn.disabled = !jointCount;
      actions.append(openBtn, clearBtn);
      quickHost.append(actions);

      const info = document.createElement("div");
      info.className = "gc-inline-empty";
      info.textContent = jointCount
        ? `已配置火柴人骨架（${jointCount} 个关节点），生图时将按此姿态生成。`
        : "未配置骨架姿态。点击上方按钮打开骨架画板拖拽关节点，或留空由提示词自由构图。";
      list.append(info);
      status.textContent = jointCount ? `骨架已启用 · ${jointCount} 关节点` : "骨架未启用";
      return;
    }

    // Default Tab: weights
    if (!currentFeatures.length) {
      status.textContent = "连接「MOSS 预设管理」或生图节点后，在此统一控制每个特征的启用和权重。";
      return;
    }

    const qm = quickModes(
      currentFeatures.map(f => ({ name: f.name })),
      values => {
        const next = readState();
        for (const f of currentFeatures) {
          const val = Number(values[f.name] ?? 1.0);
          next[f.name] = { enabled: val > 0, strength: val > 0 ? val : (lastNonZero.get(f.name) ?? 1.0) };
          if (val > 0) lastNonZero.set(f.name, val);
        }
        writeState(next);
        render();
      },
      msg => { status.textContent = msg; }
    );
    quickHost.append(qm);

    for (const feat of currentFeatures) {
      const saved = state[feat.name];
      const enabled = saved ? saved.enabled !== false : feat.defaultEnabled;
      const strength = saved && Number.isFinite(Number(saved.strength))
        ? Math.max(0, Math.min(2, Number(saved.strength)))
        : feat.defaultStrength;
      if (strength > 0) lastNonZero.set(feat.name, strength);

      const row = document.createElement("div");
      row.className = "gc-feat-row" + (enabled ? "" : " gc-feat-off");
      const toggle = document.createElement("input");
      toggle.type = "checkbox";
      toggle.checked = enabled;
      toggle.setAttribute("aria-label", `启用 ${feat.name}`);

      const nameEl = document.createElement("span");
      nameEl.className = "gc-feat-name";
      nameEl.textContent = feat.name + (boxes[feat.name] ? " ●" : "");
      nameEl.title = boxes[feat.name] ? `${feat.name}（已绘制作用域）` : feat.name;

      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = "0";
      slider.max = "2";
      slider.step = "0.05";
      slider.value = String(enabled ? strength : 0);
      slider.className = "gc-feat-slider";
      slider.setAttribute("aria-label", `${feat.name} 权重`);

      const num = document.createElement("input");
      num.type = "number";
      num.min = "0";
      num.max = "2";
      num.step = "0.05";
      num.value = String(enabled ? strength : 0);
      num.className = "gc-feat-num";

      const commit = (nextEnabled, nextStrength) => {
        const clamped = Math.max(0, Math.min(2, Number(nextStrength) || 0));
        if (clamped > 0) lastNonZero.set(feat.name, clamped);
        const next = readState();
        next[feat.name] = {
          enabled: nextEnabled && clamped > 0,
          strength: clamped > 0 ? clamped : (lastNonZero.get(feat.name) ?? 1.0),
        };
        writeState(next);
        render();
      };

      toggle.onchange = () => {
        const val = toggle.checked ? (lastNonZero.get(feat.name) ?? feat.defaultStrength ?? 1.0) : 0;
        commit(toggle.checked, val);
      };
      slider.oninput = () => {
        num.value = slider.value;
      };
      slider.onchange = () => commit(Number(slider.value) > 0, slider.value);
      num.onchange = () => commit(Number(num.value) > 0, num.value);

      row.append(toggle, nameEl, slider, num);
      list.append(row);
    }
    status.textContent = `共 ${currentFeatures.length} 项特征（● 表示已涂选作用域）`;
  }

  async function sync() {
    try {
      const { sourceLabel, features } = await resolveAvailableFeatures(node);
      currentFeatures = features;
      title.textContent = sourceLabel ? `生成控制 · ${sourceLabel}` : "生成控制";
      render();
    } catch (err) {
      status.textContent = err?.message || "读取特征列表失败";
    }
  }

  sync();
  return { sync, render };
}

async function editControl(node, initialPage = "scope") {
  ensureStyle();
  let targets = [];
  if (node?.graph) {
    try {
      targets = (node.getOutputNodes?.(0) || []).filter(item => item.comfyClass === "MossCharacterPresetImage");
    } catch {
      targets = [];
    }
  }
  const target = targets.length === 1 ? targets[0] : null;
  const boxesWidget = lookup(node, "boxes_json");
  const poseWidget = lookup(node, "skeleton_json");
  const controlsWidget = lookup(node, "feature_controls_json");
  const depthsWidget = lookup(node, "layer_depths_json");
  if (!boxesWidget || !poseWidget) return;
  const saved = readJSON(boxesWidget, {});
  const savedDepths = readJSON(depthsWidget, {});
  let pose = readJSON(poseWidget, null);
  let names = Object.keys(saved);
  const imageWidth = Number(lookup(target ?? {}, "width")?.value) || 384;
  const imageHeight = Number(lookup(target ?? {}, "height")?.value) || 576;
  const scale = Math.min(1, 900 / Math.max(imageWidth, imageHeight));
  const width = Math.max(1, Math.round(imageWidth * scale));
  const height = Math.max(1, Math.round(imageHeight * scale));

  const dialog = document.createElement("dialog");
  dialog.className = "moss-generation-control gc-ps-dialog";
  dialog.setAttribute("aria-label", "生成控制编辑器");

  const title = document.createElement("h2");
  title.textContent = "生成控制";
  const header = document.createElement("header");
  header.className = "gc-header";
  const dimensions = document.createElement("span");
  dimensions.textContent = `${imageWidth} × ${imageHeight}`;
  const navigation = document.createElement("div");
  navigation.className = "gc-nav";
  navigation.setAttribute("role", "group");
  navigation.setAttribute("aria-label", "绘制页面");

  // Top Options Bar (PS-style contextual tool options)
  const optionsBar = document.createElement("div");
  optionsBar.className = "gc-bar gc-ps-options";

  // Main 3-pane PS Workspace: Left Tool Rail | Center Checkerboard Stage | Right Layers & Properties
  const workspace = document.createElement("div");
  workspace.className = "gc-ps-workspace";
  const toolRail = document.createElement("div");
  toolRail.className = "gc-ps-tools";
  toolRail.setAttribute("role", "toolbar");
  toolRail.setAttribute("aria-label", "绘图工具栏");

  const stageWrap = document.createElement("div");
  stageWrap.className = "gc-panel gc-ps-stage";

  const rightDock = document.createElement("aside");
  rightDock.className = "gc-ps-dock";

  const status = document.createElement("p");
  status.className = "gc-status";
  status.setAttribute("role", "status");

  // Hidden compatibility select synced with active layer
  const picker = document.createElement("select");
  picker.hidden = true;
  picker.setAttribute("aria-label", "特征图层");

  // Zoomable / Pannable Canvas Holder
  const canvasBox = document.createElement("div");
  canvasBox.className = "gc-ps-canvas-box";
  const canvas = document.createElement("canvas");
  canvas.className = "gc-canvas gc-ps-canvas";
  canvas.width = width;
  canvas.height = height;
  canvas.setAttribute("aria-label", "特征作用域画布");
  const cursorRing = document.createElement("div");
  cursorRing.className = "gc-ps-cursor";
  cursorRing.hidden = true;
  canvasBox.append(canvas, cursorRing);

  const ctx = canvas.getContext("2d");
  const tintCanvas = makeCanvas(width, height);
  const tintCtx = tintCanvas.getContext("2d");

  let activePage = "scope";
  let drag = null;
  let poseBrush = null;
  let brushSize = 28;
  let activeTool = "draw"; // "draw" | "erase" | "rect" | "hand"
  let depthPreview = false;
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let spaceHeld = false;
  let rectPreview = null; // [x0, y0, x1, y1]
  const layers = new Map();
  const depths = new Map();
  const enabledMap = new Map();
  const strengthMap = new Map();
  const savedControls = readJSON(controlsWidget, {});
  const hiddenLayers = new Set();
  const savedLoads = [];

  function isFeatureEnabled(name) {
    if (!enabledMap.has(name)) {
      const entry = savedControls && Object.hasOwn(savedControls, name) ? savedControls[name] : null;
      enabledMap.set(name, entry ? entry.enabled !== false : true);
    }
    return enabledMap.get(name);
  }

  function strengthOf(name) {
    if (!strengthMap.has(name)) {
      const entry = savedControls && Object.hasOwn(savedControls, name) ? savedControls[name] : null;
      const raw = entry && Number.isFinite(Number(entry.strength)) ? Number(entry.strength) : 1.0;
      strengthMap.set(name, clamp(raw, 0, 2));
    }
    return strengthMap.get(name);
  }

  function depthOf(name) {
    if (!depths.has(name)) {
      const raw = savedDepths && Object.hasOwn(savedDepths, name) ? Number(savedDepths[name]) : defaultDepthFor(name);
      depths.set(name, Number.isFinite(raw) ? clamp(raw, 0, 1) : 0.5);
    }
    return depths.get(name);
  }

  function layerFor(name) {
    if (!layers.has(name)) {
      const layerCanvas = makeCanvas(width, height);
      layers.set(name, { canvas: layerCanvas, ctx: layerCanvas.getContext("2d", { willReadFrequently: true }), undo: [] });
    }
    return layers.get(name);
  }

  function hasFeatureSettings(name) {
    return depths.has(name) || enabledMap.has(name) || strengthMap.has(name)
      || (savedDepths && Object.hasOwn(savedDepths, name))
      || (savedControls && Object.hasOwn(savedControls, name));
  }

  function migrateFeatureAlias(fromName, toName) {
    const hasSourceLayer = layers.has(fromName);
    if (!hasSourceLayer && !hasFeatureSettings(fromName)) return;
    if (hasSourceLayer && !layers.has(toName)) {
      layers.set(toName, layers.get(fromName));
      layers.delete(fromName);
    }
    if (!depths.has(toName) && !(savedDepths && Object.hasOwn(savedDepths, toName))) {
      depths.set(toName, depthOf(fromName));
    }
    if (!enabledMap.has(toName) && !(savedControls && Object.hasOwn(savedControls, toName))) {
      enabledMap.set(toName, isFeatureEnabled(fromName));
    }
    if (!strengthMap.has(toName) && !(savedControls && Object.hasOwn(savedControls, toName))) {
      strengthMap.set(toName, strengthOf(fromName));
    }
    depths.delete(fromName);
    enabledMap.delete(fromName);
    strengthMap.delete(fromName);
  }

  function layerHasInk(layer) {
    if (!layer) return false;
    const data = layer.ctx.getImageData(0, 0, width, height).data;
    for (let index = 3; index < data.length; index += 4) if (data[index] > 0) return true;
    return false;
  }

  for (const [name, value] of Object.entries(saved)) {
    if (value === null || value === undefined) continue;
    if (validRect(value)) {
      const layer = layerFor(name);
      const [left, top, right, bottom] = value.map(item => clamp(item));
      layer.ctx.fillStyle = "#fff";
      layer.ctx.fillRect(left * width, top * height, (right - left) * width, (bottom - top) * height);
    } else if (typeof value === "string" && value) {
      const layer = layerFor(name);
      savedLoads.push(new Promise(resolve => {
        const image = new Image();
        image.onload = () => {
          layer.ctx.drawImage(image, 0, 0, width, height);
          resolve();
          redraw();
          renderLayersPanel();
        };
        image.onerror = () => resolve();
        image.src = "data:image/png;base64," + value;
      }));
    }
  }

  function applyStageTransform() {
    const baseScale = Math.min(1, 520 / Math.max(width, height));
    const dispW = Math.max(1, Math.round(width * baseScale * zoom));
    const dispH = Math.max(1, Math.round(height * baseScale * zoom));
    canvas.style.width = `${dispW}px`;
    canvas.style.height = `${dispH}px`;
    canvasBox.style.transform = `translate(${Math.round(panX)}px, ${Math.round(panY)}px)`;
    zoomReadout.textContent = `${Math.round(zoom * 100)}%`;
  }

  function drawPose(targetCtx) {
    if (!pose?.joints) return;
    targetCtx.save();
    targetCtx.lineWidth = Math.max(2, width / 160);
    targetCtx.lineCap = "round";
    for (const [a, b, color] of POSE_EDGES) {
      const pa = pose.joints[a], pb = pose.joints[b];
      if (!pa || !pb) continue;
      targetCtx.strokeStyle = color;
      targetCtx.beginPath();
      targetCtx.moveTo(pa[0] * width, pa[1] * height);
      targetCtx.lineTo(pb[0] * width, pb[1] * height);
      targetCtx.stroke();
    }
    for (const point of Object.values(pose.joints)) {
      if (!Array.isArray(point)) continue;
      targetCtx.fillStyle = "#fff";
      targetCtx.beginPath();
      targetCtx.arc(point[0] * width, point[1] * height, Math.max(2.5, width / 130), 0, Math.PI * 2);
      targetCtx.fill();
    }
    targetCtx.restore();
  }

  function paint(targetCtx, withPose = false) {
    targetCtx.clearRect(0, 0, width, height);
    if (depthPreview) {
      targetCtx.fillStyle = "#080808";
      targetCtx.fillRect(0, 0, width, height);
    }
    if (withPose && !depthPreview) drawPose(targetCtx);
    const ordered = names.map((name, index) => ({ name, index, depth: depthOf(name) }))
      .sort((a, b) => a.depth - b.depth || a.index - b.index);
    for (const { name, index, depth } of ordered) {
      if (hiddenLayers.has(name)) continue;
      const layer = layers.get(name);
      if (!layer) continue;
      const gray = Math.round(clamp(depth, 0, 1) * 255);
      const color = depthPreview ? `rgb(${gray},${gray},${gray})` : COLORS[index % COLORS.length];
      tintCtx.globalCompositeOperation = "source-over";
      tintCtx.clearRect(0, 0, width, height);
      tintCtx.drawImage(layer.canvas, 0, 0);
      tintCtx.globalCompositeOperation = "source-in";
      tintCtx.fillStyle = color;
      tintCtx.fillRect(0, 0, width, height);
      tintCtx.globalCompositeOperation = "source-over";
      targetCtx.save();
      targetCtx.globalAlpha = depthPreview ? 1.0 : (name === picker.value ? 0.56 : 0.28);
      targetCtx.drawImage(tintCanvas, 0, 0);
      targetCtx.restore();
    }
    if (rectPreview) {
      const [x0, y0, x1, y1] = rectPreview;
      targetCtx.save();
      targetCtx.strokeStyle = "#60a5fa";
      targetCtx.fillStyle = "rgba(96, 165, 250, 0.22)";
      targetCtx.lineWidth = Math.max(1.5, width / 260);
      targetCtx.setLineDash([6, 4]);
      const rx = Math.min(x0, x1), ry = Math.min(y0, y1);
      const rw = Math.abs(x1 - x0), rh = Math.abs(y1 - y0);
      targetCtx.fillRect(rx, ry, rw, rh);
      targetCtx.strokeRect(rx, ry, rw, rh);
      targetCtx.restore();
    }
    if (withPose && depthPreview) drawPose(targetCtx);
  }

  const redraw = () => paint(ctx, true);

  const pointFromEvent = e => {
    const bounds = canvas.getBoundingClientRect();
    return [
      clamp((e.clientX - bounds.left) / bounds.width) * width,
      clamp((e.clientY - bounds.top) / bounds.height) * height,
    ];
  };

  function stroke(layer, from, to) {
    const targetCtx = layer.ctx;
    targetCtx.save();
    targetCtx.globalCompositeOperation = activeTool === "erase" ? "destination-out" : "source-over";
    targetCtx.strokeStyle = "#fff";
    targetCtx.fillStyle = "#fff";
    targetCtx.lineCap = "round";
    targetCtx.lineJoin = "round";
    targetCtx.lineWidth = brushSize;
    if (from[0] === to[0] && from[1] === to[1]) {
      targetCtx.beginPath();
      targetCtx.arc(to[0], to[1], brushSize / 2, 0, Math.PI * 2);
      targetCtx.fill();
    } else {
      targetCtx.beginPath();
      targetCtx.moveTo(from[0], from[1]);
      targetCtx.lineTo(to[0], to[1]);
      targetCtx.stroke();
    }
    targetCtx.restore();
  }

  function pushUndo(layer) {
    layer.undo.push(layer.ctx.getImageData(0, 0, width, height));
    if (layer.undo.length > MAX_UNDO) layer.undo.shift();
  }

  function updateCursor(e) {
    if (activePage !== "scope" || spaceHeld || activeTool === "hand" || activeTool === "rect") {
      cursorRing.hidden = true;
      return;
    }
    const bounds = canvas.getBoundingClientRect();
    if (!bounds.width) return;
    const pxDiameter = Math.max(4, (brushSize / width) * bounds.width);
    cursorRing.hidden = false;
    cursorRing.style.width = `${pxDiameter}px`;
    cursorRing.style.height = `${pxDiameter}px`;
    cursorRing.style.left = `${e.clientX - bounds.left}px`;
    cursorRing.style.top = `${e.clientY - bounds.top}px`;
    cursorRing.classList.toggle("is-erase", activeTool === "erase");
  }

  canvas.onpointerenter = updateCursor;
  canvas.onpointerleave = () => { cursorRing.hidden = true; };

  canvas.onpointerdown = e => {
    if (e.button === 1 || spaceHeld || activeTool === "hand") {
      e.preventDefault();
      canvas.setPointerCapture(e.pointerId);
      drag = { kind: "pan", id: e.pointerId, startX: e.clientX, startY: e.clientY, origX: panX, origY: panY };
      return;
    }
    if (e.button !== 0 || !picker.value || drag) return;
    e.preventDefault();
    const name = picker.value;
    if (hiddenLayers.has(name)) {
      hiddenLayers.delete(name);
      renderLayersPanel();
    }
    const layer = layerFor(name);
    const point = pointFromEvent(e);
    canvas.setPointerCapture(e.pointerId);
    if (activeTool === "rect") {
      drag = { kind: "rect", id: e.pointerId, name, start: point };
      rectPreview = [point[0], point[1], point[0], point[1]];
      redraw();
      return;
    }
    pushUndo(layer);
    drag = { kind: "stroke", id: e.pointerId, name, from: point };
    stroke(layer, point, point);
    redraw();
  };

  canvas.onpointermove = e => {
    updateCursor(e);
    if (!drag || drag.id !== e.pointerId) return;
    e.preventDefault();
    if (drag.kind === "pan") {
      panX = drag.origX + (e.clientX - drag.startX);
      panY = drag.origY + (e.clientY - drag.startY);
      applyStageTransform();
      return;
    }
    const point = pointFromEvent(e);
    if (drag.kind === "rect") {
      rectPreview = [drag.start[0], drag.start[1], point[0], point[1]];
      redraw();
      return;
    }
    stroke(layers.get(drag.name), drag.from, point);
    drag.from = point;
    redraw();
  };

  canvas.onpointerup = e => {
    if (!drag || drag.id !== e.pointerId) return;
    if (drag.kind === "rect" && rectPreview) {
      const [x0, y0, x1, y1] = rectPreview;
      const rx = Math.min(x0, x1), ry = Math.min(y0, y1);
      const rw = Math.abs(x1 - x0), rh = Math.abs(y1 - y0);
      if (rw >= 2 && rh >= 2) {
        const layer = layerFor(drag.name);
        pushUndo(layer);
        layer.ctx.save();
        layer.ctx.fillStyle = "#fff";
        layer.ctx.fillRect(rx, ry, rw, rh);
        layer.ctx.restore();
      }
      rectPreview = null;
      drag = null;
      redraw();
      renderLayersPanel();
      return;
    }
    if (drag.kind === "stroke") {
      canvas.onpointermove(e);
      drag = null;
      redraw();
      renderLayersPanel();
      return;
    }
    drag = null;
  };
  canvas.onpointercancel = () => { drag = null; rectPreview = null; redraw(); };

  stageWrap.addEventListener("wheel", e => {
    if (activePage !== "scope") return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    zoom = clamp(zoom * factor, 0.35, 4.0);
    applyStageTransform();
  }, { passive: false });

  // Tool & Options Controls
  const toolButtons = new Map();
  function setTool(tool) {
    activeTool = tool;
    for (const [key, btn] of toolButtons.entries()) {
      const on = key === tool;
      btn.setAttribute("aria-pressed", String(on));
      btn.classList.toggle("is-active", on);
    }
    canvas.style.cursor = tool === "hand" ? "grab" : tool === "rect" ? "crosshair" : "none";
  }

  const toolSpecs = [
    ["draw", "画笔", "B", "画笔涂选 (B)"],
    ["erase", "橡皮", "E", "橡皮擦除 (E)"],
    ["rect", "框选", "R", "矩形快速填充 (R)"],
    ["hand", "抓手", "H", "拖动画布 / 按住空格平移 (H)"],
  ];
  for (const [key, label, hotkey, tip] of toolSpecs) {
    const b = button("", () => setTool(key));
    b.className = "gc-ps-tool-btn";
    b.title = tip;
    b.innerHTML = `<span class="gc-ps-tool-name">${label}</span><kbd>${hotkey}</kbd>`;
    toolButtons.set(key, b);
    toolRail.append(b);
  }

  const depthRailBtn = button("", () => {
    depthPreview = !depthPreview;
    depthRailBtn.setAttribute("aria-pressed", String(depthPreview));
    depthRailBtn.classList.toggle("is-active", depthPreview);
    redraw();
  });
  depthRailBtn.className = "gc-ps-tool-btn";
  depthRailBtn.title = "灰度深度图预览：近白远黑 (Z)";
  depthRailBtn.innerHTML = `<span class="gc-ps-tool-name">景深</span><kbd>Z</kbd>`;
  depthRailBtn.setAttribute("aria-pressed", "false");
  toolRail.append(depthRailBtn);

  const sizeInput = document.createElement("input");
  sizeInput.type = "range";
  sizeInput.min = "4";
  sizeInput.max = String(MAX_BRUSH);
  sizeInput.value = String(brushSize);
  sizeInput.className = "gc-range";
  sizeInput.setAttribute("aria-label", "笔刷大小");
  const sizeVal = document.createElement("span");
  sizeVal.className = "gc-ps-num";
  sizeVal.textContent = `${brushSize}px`;
  function setBrushSize(next) {
    brushSize = Math.max(4, Math.min(MAX_BRUSH, Math.round(Number(next) || 4)));
    sizeInput.value = String(brushSize);
    sizeVal.textContent = `${brushSize}px`;
  }
  sizeInput.oninput = () => setBrushSize(sizeInput.value);
  const sizeLabel = document.createElement("label");
  sizeLabel.append("笔刷 ", sizeInput, sizeVal);

  const zoomOutBtn = button("−", () => { zoom = clamp(zoom / 1.2, 0.35, 4.0); applyStageTransform(); });
  const zoomReadout = document.createElement("span");
  zoomReadout.className = "gc-ps-num";
  zoomReadout.textContent = "100%";
  const zoomInBtn = button("+", () => { zoom = clamp(zoom * 1.2, 0.35, 4.0); applyStageTransform(); });
  const zoomResetBtn = button("适配", () => { zoom = 1; panX = 0; panY = 0; applyStageTransform(); });
  const zoomGroup = document.createElement("div");
  zoomGroup.className = "gc-ps-zoom-group";
  zoomGroup.append(zoomOutBtn, zoomReadout, zoomInBtn, zoomResetBtn);

  function doUndo() {
    const layer = layers.get(picker.value);
    const previous = layer?.undo.pop();
    if (!previous) return;
    layer.ctx.putImageData(previous, 0, 0);
    redraw();
    renderLayersPanel();
  }
  const undoBtn = button("撤销", doUndo);
  undoBtn.title = "撤销当前图层上一步 (Ctrl+Z)";
  const clearMask = button("清空图层", () => {
    const layer = layers.get(picker.value);
    if (!layer || !layerHasInk(layer)) return;
    pushUndo(layer);
    layer.ctx.clearRect(0, 0, width, height);
    redraw();
    renderLayersPanel();
  });

  optionsBar.append(sizeLabel, undoBtn, clearMask, zoomGroup);

  // Right Dock: PS Layers + Selected Layer Depth Properties
  const layersHeader = document.createElement("div");
  layersHeader.className = "gc-ps-dock-title";
  layersHeader.textContent = "图层（前景 → 远景）";
  const layersList = document.createElement("div");
  layersList.className = "gc-ps-layers";

  const propsBox = document.createElement("div");
  propsBox.className = "gc-ps-props";
  const propsTitle = document.createElement("div");
  propsTitle.className = "gc-ps-dock-title";
  propsTitle.textContent = "选中图层属性";

  const depthInput = document.createElement("input");
  depthInput.type = "range";
  depthInput.min = "0";
  depthInput.max = "1";
  depthInput.step = "0.05";
  depthInput.value = "0.5";
  depthInput.className = "gc-range";
  depthInput.setAttribute("aria-label", "图层深度");
  const depthVal = document.createElement("span");
  depthVal.className = "gc-ps-num";
  depthVal.textContent = "0.50";
  const depthRow = document.createElement("label");
  depthRow.className = "gc-ps-prop-row";
  depthRow.append("景深 ", depthInput, depthVal);

  const depthPresets = document.createElement("div");
  depthPresets.className = "gc-ps-depth-presets";
  for (const [lbl, val] of [["远景 0.2", 0.2], ["中景 0.5", 0.5], ["前景 0.85", 0.85]]) {
    depthPresets.append(button(lbl, () => {
      if (!picker.value) return;
      depths.set(picker.value, val);
      syncDepthInput();
      renderLayersPanel();
      redraw();
    }));
  }

  const fillLayerBtn = button("整层填充", () => {
    if (!picker.value) return;
    const layer = layerFor(picker.value);
    pushUndo(layer);
    layer.ctx.fillStyle = "#fff";
    layer.ctx.fillRect(0, 0, width, height);
    redraw();
    renderLayersPanel();
  });
  const enableRow = document.createElement("label");
  enableRow.className = "gc-ps-enable-row";
  const enablePropBox = document.createElement("input");
  enablePropBox.type = "checkbox";
  enablePropBox.checked = true;
  enableRow.append(enablePropBox, document.createTextNode(" 启用此特征参与生图"));

  const weightInput = document.createElement("input");
  weightInput.type = "range";
  weightInput.min = "0";
  weightInput.max = "2";
  weightInput.step = "0.05";
  weightInput.value = "1";
  weightInput.className = "gc-range";
  weightInput.setAttribute("aria-label", "特征权重");
  const weightVal = document.createElement("span");
  weightVal.className = "gc-ps-num";
  weightVal.textContent = "1.00";
  const weightRow = document.createElement("label");
  weightRow.className = "gc-ps-prop-row";
  weightRow.append("权重 ", weightInput, weightVal);

  const layerQuickRow = document.createElement("div");
  layerQuickRow.className = "gc-ps-depth-presets";
  layerQuickRow.append(fillLayerBtn, button("清空此层", () => clearMask.click()));

  propsBox.append(propsTitle, enableRow, weightRow, depthRow, depthPresets, layerQuickRow);
  rightDock.append(layersHeader, layersList, propsBox);

  function syncDepthInput() {
    const cur = picker.value;
    const val = cur ? depthOf(cur) : 0.5;
    const en = cur ? isFeatureEnabled(cur) : false;
    const st = cur ? strengthOf(cur) : 1.0;
    enablePropBox.checked = en;
    enablePropBox.disabled = !cur;
    weightInput.value = String(st);
    weightVal.textContent = st.toFixed(2);
    weightInput.disabled = !cur || !en;
    depthInput.value = String(val);
    depthVal.textContent = val.toFixed(2);
    depthInput.disabled = !cur;
    propsTitle.textContent = cur ? `图层属性 · ${cur}` : "选中图层属性";
  }

  enablePropBox.onchange = () => {
    if (!picker.value) return;
    enabledMap.set(picker.value, enablePropBox.checked);
    weightInput.disabled = !enablePropBox.checked;
    renderLayersPanel();
    redraw();
  };

  weightInput.oninput = () => {
    if (!picker.value) return;
    const v = clamp(Number(weightInput.value), 0, 2);
    strengthMap.set(picker.value, v);
    weightVal.textContent = v.toFixed(2);
  };

  depthInput.oninput = () => {
    if (!picker.value) return;
    const v = clamp(Number(depthInput.value), 0, 1);
    depths.set(picker.value, v);
    depthVal.textContent = v.toFixed(2);
    renderLayersPanel();
    redraw();
  };

  function renderLayersPanel() {
    layersList.replaceChildren();
    if (!names.length) {
      const empty = document.createElement("div");
      empty.className = "gc-inline-empty";
      empty.textContent = "连接预设管理后自动列出特征图层";
      layersList.append(empty);
      return;
    }
    const ordered = names
      .map((name, index) => ({ name, index, depth: depthOf(name) }))
      .sort((a, b) => b.depth - a.depth || a.index - b.index);
    for (const { name, index, depth } of ordered) {
      const row = document.createElement("div");
      const active = picker.value === name;
      const hidden = hiddenLayers.has(name);
      const enabled = isFeatureEnabled(name);
      row.className =
        "gc-ps-layer-row" +
        (active ? " is-active" : "") +
        (hidden ? " is-hidden" : "") +
        (!enabled ? " is-disabled" : "");

      const enableBox = document.createElement("input");
      enableBox.type = "checkbox";
      enableBox.className = "gc-ps-enable";
      enableBox.checked = enabled;
      enableBox.title = enabled ? "已启用（点击禁用该特征）" : "已禁用（点击启用该特征）";
      enableBox.onclick = ev => ev.stopPropagation();
      enableBox.onchange = ev => {
        ev.stopPropagation();
        enabledMap.set(name, enableBox.checked);
        if (picker.value === name) syncDepthInput();
        renderLayersPanel();
        redraw();
      };

      const eye = button(hidden ? "○" : "👁", ev => {
        ev.stopPropagation();
        if (hiddenLayers.has(name)) hiddenLayers.delete(name);
        else hiddenLayers.add(name);
        renderLayersPanel();
        redraw();
      });
      eye.className = "gc-ps-eye";
      eye.title = hidden ? "显示此图层画布预览" : "隐藏此图层画布预览";

      const swatch = document.createElement("span");
      swatch.className = "gc-ps-swatch";
      swatch.style.background = COLORS[index % COLORS.length];

      const label = document.createElement("span");
      label.className = "gc-ps-layer-name";
      const painted = layerHasInk(layers.get(name));
      label.textContent = name + (painted ? " ●" : "");

      const zBadge = document.createElement("span");
      zBadge.className = "gc-ps-z";
      zBadge.textContent = `Z ${depth.toFixed(2)}`;

      row.onclick = () => {
        picker.value = name;
        syncDepthInput();
        renderLayersPanel();
        redraw();
      };
      row.append(enableBox, eye, swatch, label, zBadge);
      layersList.append(row);
    }
  }

  picker.onchange = () => { syncDepthInput(); renderLayersPanel(); redraw(); };

  // Keyboard Shortcuts scoped inside dialog
  dialog.addEventListener("keydown", event => {
    event.stopPropagation();
    if (activePage !== "scope") return;
    if (event.target && ["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName) && event.target.type !== "range") {
      return;
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      doUndo();
      return;
    }
    if (event.code === "Space") {
      event.preventDefault();
      if (!spaceHeld) {
        spaceHeld = true;
        canvas.style.cursor = "grab";
      }
      return;
    }
    const k = event.key.toLowerCase();
    if (k === "b") setTool("draw");
    else if (k === "e") setTool("erase");
    else if (k === "r") setTool("rect");
    else if (k === "h") setTool("hand");
    else if (k === "z" && !event.ctrlKey && !event.metaKey) depthRailBtn.click();
    else if (event.key === "[") setBrushSize(brushSize - 6);
    else if (event.key === "]") setBrushSize(brushSize + 6);
  });
  const resetSpace = () => {
    if (!spaceHeld) return;
    spaceHeld = false;
    setTool(activeTool);
  };
  dialog.addEventListener("keyup", event => {
    if (event.code === "Space") resetSpace();
  });
  window.addEventListener("blur", resetSpace);

  function persist() {
    const masks = {};
    const outDepths = {};
    const fc = { ...(readJSON(controlsWidget, {}) || {}) };
    let fcChanged = false;
    for (const name of names) {
      const layer = layers.get(name);
      outDepths[name] = Math.round(depthOf(name) * 100) / 100;
      if (layer && layerHasInk(layer)) {
        masks[name] = layer.canvas.toDataURL("image/png").split(",")[1];
      }
      const nextEnabled = isFeatureEnabled(name);
      const nextStrength = Math.round(strengthOf(name) * 100) / 100;
      const prev = fc[name];
      if (!prev || prev.enabled !== nextEnabled || Math.abs(Number(prev.strength ?? 1) - nextStrength) > 1e-4) {
        fc[name] = { enabled: nextEnabled, strength: nextStrength };
        fcChanged = true;
      }
    }
    boxesWidget.value = JSON.stringify(masks);
    poseWidget.value = pose ? JSON.stringify(pose) : "";
    if (depthsWidget) {
      depthsWidget.value = JSON.stringify(outDepths);
      depthsWidget.callback?.(depthsWidget.value);
    }
    if (fcChanged && controlsWidget) {
      controlsWidget.value = JSON.stringify(fc);
      controlsWidget.callback?.(controlsWidget.value);
    }
    node.__mossGenControlPanel?.render?.();
    node.graph?.change?.();
    node.setDirtyCanvas?.(true, true);
  }

  function showScope() {
    activePage = "scope";
    scopeTab.setAttribute("aria-pressed", "true");
    poseTab.setAttribute("aria-pressed", "false");
    optionsBar.hidden = false;
    toolRail.hidden = false;
    rightDock.hidden = false;
    stageWrap.replaceChildren(canvasBox);
    applyStageTransform();
    renderLayersPanel();
    status.textContent = names.length
      ? "B 画笔 · E 橡皮 · R 矩形框选 · [ / ] 调大小 · 滚轮缩放 · 空格平移 · Ctrl+Z 撤销"
      : "先连接「MOSS 预设管理」或选择已保存的预设，再涂抹特征作用域。";
    redraw();
  }

  function showPose() {
    activePage = "pose";
    scopeTab.setAttribute("aria-pressed", "false");
    poseTab.setAttribute("aria-pressed", "true");
    optionsBar.hidden = true;
    toolRail.hidden = true;
    rightDock.hidden = true;
    if (!poseBrush) poseBrush = createPoseBrush({
      getSize: () => ({ width, height }),
      getBackground: () => {
        const overlay = makeCanvas(width, height);
        paint(overlay.getContext("2d"));
        return overlay;
      },
      initial: pose,
      autoStick: true,
      embedded: true,
    });
    stageWrap.replaceChildren(poseBrush.element);
    poseBrush.refresh();
    status.textContent = "拖拽关节点调整人物姿态，保存时同时应用骨架和作用域。";
  }

  const scopeTab = button("作用域画板", showScope);
  const poseTab = button("火柴人骨架", showPose);
  const saveButton = button("保存", () => {
    if (savedLoads.length && !savedReady) {
      status.textContent = "正在载入已保存的涂选，请稍候…";
      return;
    }
    try {
      if (poseBrush) pose = poseBrush.readPose();
    } catch (error) {
      showPose();
      status.textContent = error.message;
      return;
    }
    persist();
    status.textContent = "已保存作用域与骨架设置。";
  });
  saveButton.className = "gc-save";
  const closeButton = button("关闭", () => dialog.close());
  const footer = document.createElement("footer");
  footer.className = "gc-footer";
  footer.append(status, saveButton, closeButton);
  navigation.append(scopeTab, poseTab);
  header.append(title, dimensions, navigation);
  workspace.append(toolRail, stageWrap, rightDock);
  dialog.append(header, optionsBar, picker, workspace, footer);
  dialog.onclose = () => {
    window.removeEventListener("blur", resetSpace);
    dialog.remove();
  };
  document.body.append(dialog);
  dialog.showModal();
  setTool("draw");
  let savedReady = savedLoads.length === 0;
  if (!savedReady) Promise.all(savedLoads).then(() => { savedReady = true; });
  if (initialPage === "pose") showPose();
  else showScope();

  try {
    const resolved = await resolveAvailableFeatures(node);
    if (resolved.features.length) {
      names = resolved.features.map(f => f.name).slice(0, 8);
    }
    if (!dialog.open) return;
    if (names.includes(SUBJECT) && !names.includes("角色")) {
      migrateFeatureAlias("角色", SUBJECT);
    }
    if (names.includes("角色") && !names.includes(SUBJECT)) {
      migrateFeatureAlias(SUBJECT, "角色");
    }
    for (const name of [...layers.keys()]) if (!names.includes(name)) layers.delete(name);
    picker.replaceChildren(...names.map(name => new Option(name, name)));
    syncDepthInput();
    renderLayersPanel();
    clearMask.disabled = !names.length;
    if (activePage === "scope") showScope();
  } catch (error) {
    status.textContent = error.message;
  }
}

app.registerExtension({
  name: "MOSS.GenerationControl",
  nodeCreated(node) {
    if (node.comfyClass !== "MossGenerationControl") return;
    for (const name of ["boxes_json", "skeleton_json", "feature_controls_json", "layer_depths_json"]) {
      const widget = lookup(node, name);
      if (widget) { widget.type = "hidden"; widget.computeSize = () => [0, -4]; }
    }
    const host = document.createElement("div");
    host.className = "gc-inline-host";
    const domWidget = node.addDOMWidget("moss_generation_control_panel", "MossGenerationControlPanel", host, {
      serialize: false,
      hideOnZoom: false,
      getMinHeight: () => 220,
    });
    if (domWidget) domWidget.options = { ...(domWidget.options || {}), serialize: false };
    const panel = mountUnifiedControls(node, host);
    node.__mossGenControlPanel = panel;
    node.__mossOnPresetConfigChanged = () => panel.sync();
    if (Array.isArray(node.size)) {
      node.setSize([Math.max(400, node.size[0] || 0), Math.max(360, node.size[1] || 0)]);
    }
    const origConnections = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
      const res = origConnections?.apply(this, args);
      setTimeout(() => panel.sync(), 30);
      return res;
    };
    const origConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const res = origConfigure?.apply(this, args);
      setTimeout(() => panel.sync(), 60);
      return res;
    };
  },
});
