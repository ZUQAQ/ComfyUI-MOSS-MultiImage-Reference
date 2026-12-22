import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { createPoseBrush } from "./pose_brush.js";
import { POSE_EDGES } from "./pose_geometry.js";
import { isSimple, SUBJECT } from "./project_mode.js";

const COLORS = ["#67d9a2", "#f3a544", "#71a5ff", "#e879f9", "#f87171", "#facc15", "#38bdf8", "#a3e635"];
const MAX_BRUSH = 128;
const MAX_UNDO = 20;
const lookup = (node, name) => node.widgets?.find(widget => widget.name === name);
const clamp = (value, min = 0, max = 1) => Math.max(min, Math.min(max, value));

function button(text, click) {
  const element = document.createElement("button");
  element.type = "button";
  element.textContent = text;
  element.onclick = click;
  return element;
}

function readJSON(widget, fallback) {
  try { return JSON.parse(widget.value) ?? fallback; } catch { return fallback; }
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

async function editControl(node) {
  const targets = (node.getOutputNodes(0) || []).filter(item => item.comfyClass === "MossCharacterPresetImage");
  const target = targets.length === 1 ? targets[0] : null;
  const boxesWidget = lookup(node, "boxes_json");
  const poseWidget = lookup(node, "skeleton_json");
  if (!boxesWidget || !poseWidget) return;
  const saved = readJSON(boxesWidget, {});
  let pose = readJSON(poseWidget, null);
  let names = Object.keys(saved);
  const imageWidth = Number(lookup(target ?? {}, "width")?.value) || 384;
  const imageHeight = Number(lookup(target ?? {}, "height")?.value) || 576;
  const scale = Math.min(1, 900 / Math.max(imageWidth, imageHeight));
  const width = Math.max(1, Math.round(imageWidth * scale));
  const height = Math.max(1, Math.round(imageHeight * scale));

  const dialog = document.createElement("dialog");
  dialog.className = "moss-generation-control";
  dialog.setAttribute("aria-label", "生成控制编辑器");
  dialog.addEventListener("keydown", event => event.stopPropagation());
  if (!document.getElementById("moss-generation-control-style")) {
    const style = document.createElement("link");
    style.id = "moss-generation-control-style";
    style.rel = "stylesheet";
    style.href = new URL("./generation_control.css", import.meta.url).href;
    document.head.append(style);
  }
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
  const bar = document.createElement("div");
  bar.className = "gc-bar";
  const panel = document.createElement("div");
  panel.className = "gc-panel";
  const status = document.createElement("p");
  status.className = "gc-status";
  status.setAttribute("role", "status");
  const picker = document.createElement("select");
  picker.setAttribute("aria-label", "特征图层");
  const canvas = document.createElement("canvas");
  canvas.className = "gc-canvas";
  canvas.width = width;
  canvas.height = height;
  canvas.style.width = `min(${width}px, ${58 * width / height}vh)`;
  canvas.setAttribute("aria-label", "特征作用域画布");
  const ctx = canvas.getContext("2d");
  const tintCanvas = makeCanvas(width, height);
  const tintCtx = tintCanvas.getContext("2d");
  let drag = null;
  let poseBrush = null;
  let brushSize = 24;
  let brushMode = "draw";
  const layers = new Map();
  const savedLoads = [];

  function layerFor(name) {
    if (!layers.has(name)) {
      const layerCanvas = makeCanvas(width, height);
      layers.set(name, {canvas: layerCanvas, ctx: layerCanvas.getContext("2d", {willReadFrequently: true}), undo: []});
    }
    return layers.get(name);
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
        };
        image.onerror = () => resolve();
        image.src = "data:image/png;base64," + value;
      }));
    }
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
    if (withPose) drawPose(targetCtx);
    for (const [index, name] of names.entries()) {
      const layer = layers.get(name);
      if (!layer) continue;
      const color = COLORS[index % COLORS.length];
      tintCtx.globalCompositeOperation = "source-over";
      tintCtx.clearRect(0, 0, width, height);
      tintCtx.drawImage(layer.canvas, 0, 0);
      tintCtx.globalCompositeOperation = "source-in";
      tintCtx.fillStyle = color;
      tintCtx.fillRect(0, 0, width, height);
      tintCtx.globalCompositeOperation = "source-over";
      targetCtx.save();
      targetCtx.globalAlpha = name === picker.value ? 0.48 : 0.26;
      targetCtx.drawImage(tintCanvas, 0, 0);
      targetCtx.restore();
      targetCtx.fillStyle = color;
      targetCtx.font = "bold 14px system-ui";
      targetCtx.fillText(name, 8, 20 + index * 18);
    }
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
    const target = layer.ctx;
    target.save();
    target.globalCompositeOperation = brushMode === "erase" ? "destination-out" : "source-over";
    target.strokeStyle = "#fff";
    target.fillStyle = "#fff";
    target.lineCap = "round";
    target.lineJoin = "round";
    target.lineWidth = brushSize;
    if (from[0] === to[0] && from[1] === to[1]) {
      target.beginPath();
      target.arc(to[0], to[1], brushSize / 2, 0, Math.PI * 2);
      target.fill();
    } else {
      target.beginPath();
      target.moveTo(from[0], from[1]);
      target.lineTo(to[0], to[1]);
      target.stroke();
    }
    target.restore();
  }
  function pushUndo(layer) {
    layer.undo.push(layer.ctx.getImageData(0, 0, width, height));
    if (layer.undo.length > MAX_UNDO) layer.undo.shift();
  }

  canvas.onpointerdown = e => {
    if (e.button !== 0 || !picker.value || drag) return;
    e.preventDefault();
    const name = picker.value;
    const layer = layerFor(name);
    pushUndo(layer);
    const point = pointFromEvent(e);
    canvas.setPointerCapture(e.pointerId);
    drag = {id: e.pointerId, name, from: point};
    stroke(layer, point, point);
    redraw();
  };
  canvas.onpointermove = e => {
    if (drag?.id !== e.pointerId) return;
    e.preventDefault();
    const point = pointFromEvent(e);
    stroke(layers.get(drag.name), drag.from, point);
    drag.from = point;
    redraw();
  };
  canvas.onpointerup = e => {
    if (drag?.id !== e.pointerId) return;
    canvas.onpointermove(e);
    drag = null;
    redraw();
  };
  canvas.onpointercancel = () => { drag = null; redraw(); };
  picker.onchange = redraw;

  function persist() {
    const masks = {};
    for (const name of names) {
      const layer = layers.get(name);
      if (layer && layerHasInk(layer)) masks[name] = layer.canvas.toDataURL("image/png").split(",")[1];
    }
    boxesWidget.value = JSON.stringify(masks);
    poseWidget.value = pose ? JSON.stringify(pose) : "";
    node.graph?.change?.();
    node.setDirtyCanvas?.(true, true);
  }
  function showScope() {
    scopeTab.setAttribute("aria-pressed", "true");
    poseTab.setAttribute("aria-pressed", "false");
    bar.hidden = false;
    panel.replaceChildren(canvas);
    status.textContent = names.length
      ? "用画笔涂抹要重绘的特征区域：切换特征、使用橡皮或调整笔刷大小。半透明颜色为当前涂选范围。"
      : "先在生图节点选择已保存的预设，再涂抹特征作用域。";
    redraw();
  }
  function showPose() {
    scopeTab.setAttribute("aria-pressed", "false");
    poseTab.setAttribute("aria-pressed", "true");
    bar.hidden = true;
    if (!poseBrush) poseBrush = createPoseBrush({getSize: () => ({width, height}), getBackground: () => {
      const overlay = makeCanvas(width, height);
      paint(overlay.getContext("2d"));
      return overlay;
    }, initial: pose, autoStick: true, embedded: true});
    panel.replaceChildren(poseBrush.element);
    poseBrush.refresh();
    status.textContent = "保存时应用骨架和作用域。骨架跟随建议使用至少 384 × 576 的画幅。";
  }
  const drawBtn = button("画笔", () => {
    brushMode = "draw";
    drawBtn.setAttribute("aria-pressed", "true");
    eraseBtn.setAttribute("aria-pressed", "false");
  });
  drawBtn.setAttribute("aria-pressed", "true");
  const eraseBtn = button("橡皮", () => {
    brushMode = "erase";
    drawBtn.setAttribute("aria-pressed", "false");
    eraseBtn.setAttribute("aria-pressed", "true");
  });
  eraseBtn.setAttribute("aria-pressed", "false");
  const sizeInput = document.createElement("input");
  sizeInput.type = "range";
  sizeInput.min = "4";
  sizeInput.max = String(MAX_BRUSH);
  sizeInput.value = String(brushSize);
  sizeInput.className = "gc-range";
  sizeInput.setAttribute("aria-label", "笔刷大小");
  const sizeVal = document.createElement("span");
  sizeVal.textContent = String(brushSize);
  sizeInput.oninput = () => {
    brushSize = Math.max(1, Math.min(MAX_BRUSH, Number(sizeInput.value) || 1));
    sizeVal.textContent = String(brushSize);
  };
  const sizeLabel = document.createElement("label");
  sizeLabel.append("笔刷大小 ", sizeInput, " ", sizeVal);
  const undoBtn = button("撤销", () => {
    const layer = layers.get(picker.value);
    const previous = layer?.undo.pop();
    if (!previous) return;
    layer.ctx.putImageData(previous, 0, 0);
    redraw();
  });
  const clearMask = button("清空当前涂选", () => {
    const layer = layers.get(picker.value);
    if (!layer) return;
    if (!layerHasInk(layer)) return;
    pushUndo(layer);
    layer.ctx.clearRect(0, 0, width, height);
    redraw();
  });
  const scopeTab = button("作用域", showScope);
  const poseTab = button("骨架", showPose);
  const saveButton = button("保存并关闭", () => {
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
    dialog.close();
  });
  saveButton.className = "gc-save";
  const footer = document.createElement("footer");
  footer.className = "gc-footer";
  footer.append(status, button("取消", () => dialog.close()), saveButton);
  navigation.append(scopeTab, poseTab);
  header.append(title, dimensions, navigation);
  bar.append(picker, drawBtn, eraseBtn, sizeLabel, undoBtn, clearMask);
  dialog.append(header, bar, panel, footer);
  dialog.onclose = () => dialog.remove();
  document.body.append(dialog);
  dialog.showModal();
  let savedReady = savedLoads.length === 0;
  if (!savedReady) Promise.all(savedLoads).then(() => { savedReady = true; });
  showScope();

  const preset = lookup(target ?? {}, "preset")?.value;
  try {
    if (target && isSimple(target)) names = [SUBJECT];
    else if (preset?.endsWith(".safetensors")) {
      const response = await api.fetchApi("/moss_character/preset_details?" + new URLSearchParams({preset}));
      if (!response.ok) throw new Error("无法读取当前预设的特征。");
      const data = await response.json();
      names = [...new Set((data.preset?.features || []).map(row => row.name))].slice(0, 8);
    }
    if (!dialog.open) return;
    if (names.includes(SUBJECT) && !names.includes("角色") && layers.has("角色") && !layers.has(SUBJECT)) {
      layers.set(SUBJECT, layers.get("角色"));
      layers.delete("角色");
    }
    if (names.includes("角色") && !names.includes(SUBJECT) && layers.has(SUBJECT) && !layers.has("角色")) {
      layers.set("角色", layers.get(SUBJECT));
      layers.delete(SUBJECT);
    }
    for (const name of [...layers.keys()]) if (!names.includes(name)) layers.delete(name);
    picker.replaceChildren(...names.map(name => new Option(name, name)));
    clearMask.disabled = !names.length;
    if (panel.firstChild === canvas) showScope();
  } catch (error) {
    status.textContent = error.message;
  }
}

app.registerExtension({
  name: "MOSS.GenerationControl",
  nodeCreated(node) {
    if (node.comfyClass !== "MossGenerationControl") return;
    for (const name of ["boxes_json", "skeleton_json"]) {
      const widget = lookup(node, name);
      if (widget) { widget.type = "hidden"; widget.computeSize = () => [0, -4]; }
    }
    node.addWidget("button", "绘制作用域与骨架", null, () => editControl(node), {serialize: false});
  },
});
