// web/feature_scope.js
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { createScopeLayers, POSE_GUARD } from "./scope_layers.js";
import { chooseScopeImage, loadLibraryImage } from "./scope_image_library.js";
import { loadImportedMask, uploadDraft } from "./scope_draft_upload.js";
import { createPoseBrush } from "./pose_brush.js";
import { isSimple, SUBJECT } from "./project_mode.js";
import { fitPoseToBounds, maskBounds } from "./subject_bounds.js";

const NODE_CLASS = "MossFeatureScope";
const POSE_NODE_CLASS = "MossPoseSketch";
const MAX_SIDE = 1024;
const MAX_UNDO = 20;
const TEXT_MODE = "仅蒙版（文生图）";
const LOCAL_MODE = "底图局部重绘";
const ONLY_DRAWN = "只用已绘制特征";
const KEEP_UNPAINTED = "保留未绘制特征";

function clampSize(v) {
  const n = Math.round(Number(v) || 0);
  return Math.max(64, Math.min(MAX_SIDE, n));
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("图片加载失败"));
    img.src = src;
  });
}

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

function drawMaskTo(ctx, src, w, h) {
  ctx.clearRect(0, 0, w, h);
  if (!src) return;
  ctx.drawImage(src, 0, 0, w, h);
}

function aspectMatches(width, height, otherWidth, otherHeight) {
  return Math.abs(width * otherHeight / (height * otherWidth) - 1) < 0.0095;
}

function generationSize(width, height, canvasWidth, canvasHeight) {
  const maxOutput = 8192;
  const scale = Math.min(1, maxOutput / Math.max(width, height));
  const goalWidth = width * scale;
  const goalHeight = height * scale;
  let best;
  for (let w = 16; w <= maxOutput; w += 16) {
    const h = 16 * Math.round((w * height / width) / 16);
    if (h < 16 || h > maxOutput || !aspectMatches(w, h, width, height) || !aspectMatches(w, h, canvasWidth, canvasHeight)) continue;
    const distance = Math.hypot(w - goalWidth, h - goalHeight);
    if (!best || distance < best.distance) best = {width: w, height: h, distance};
  }
  return best;
}

function safeInputNode(node, slot) {
  if (!node?.graph || slot == null || slot < 0) return null;
  try { return node.getInputNode?.(slot) ?? null; } catch { return null; }
}

function safeOutputNodes(node, slot = 0) {
  if (!node?.graph) return [];
  try { return node.getOutputNodes?.(slot) || []; } catch { return []; }
}

function openScopeDialog(node, widget, onSaved) {
  const get = name => node.widgets.find(w => w.name === name);
  const target = safeOutputNodes(node, 0).find(n => n.comfyClass === "MossCharacterPresetImage");
  const subjectWidget = get("subject_scope");
  const simple = Boolean(subjectWidget && isSimple(target));
  let savedSubject;
  try { if (simple && subjectWidget.value) savedSubject = JSON.parse(subjectWidget.value); }
  catch { /* The editor can replace malformed subject data. */ }
  const size = name => target?.isInputConnected?.(target.inputs.findIndex(i => i.name === name))
    ? null : Number(target?.widgets.find(w => w.name === name)?.value);
  const [tw, th] = [size("width"), size("height")];
  const scale = tw > 0 && th > 0 ? Math.min(1, MAX_SIDE / Math.max(tw, th)) : null;
  const hasSavedMask = Boolean(savedSubject || get("scope_layers")?.value || widget.value);
  let width = clampSize(savedSubject?.width ?? (scale && !hasSavedMask ? tw * scale : get("canvas_width").value));
  let height = clampSize(savedSubject?.height ?? (scale && !hasSavedMask ? th * scale : get("canvas_height").value));
  let pendingSize = tw > 0 && th > 0 && !aspectMatches(width, height, tw, th)
    ? generationSize(width, height, width, height) : null;
  const sameRatio = image => aspectMatches(image.naturalWidth, image.naturalHeight, width, height);
  const prevFocus = document.activeElement;

  const dialog = document.createElement("dialog");
  dialog.className = "moss-scope-dialog";
  dialog.addEventListener("keydown", event => event.stopPropagation());
  dialog.setAttribute("aria-label", "绘制作用域");
  dialog.style.cssText = "padding:0;border:0;border-radius:12px;max-width:min(96vw,1100px);max-height:96vh;overflow:auto;background:#17191f;color:#e8eaf0;font:14px/1.4 system-ui,sans-serif;";

  const style = document.createElement("style");
  style.textContent = `
    .moss-scope-dialog .fs-prompt{display:flex;align-items:end;gap:8px;flex-wrap:wrap}
    .moss-scope-dialog .fs-prompt label{flex:1;min-width:240px}
    .moss-scope-dialog .fs-prompt textarea{display:block;width:100%;box-sizing:border-box;resize:vertical;color:inherit;background:#20242d;border:1px solid #3c4352;border-radius:8px;padding:6px 8px;font:inherit}
    .moss-scope-dialog .fs-workspace{display:flex;align-items:start;justify-content:center;gap:12px;flex-wrap:wrap}
    .moss-scope-dialog .fs-workspace canvas{align-self:start;max-width:100%}
    .moss-scope-dialog .fs-primary{background:#304fc0;border-color:#6181ff}
    .moss-scope-dialog .fs-wrap{padding:16px;display:flex;flex-direction:column;gap:12px}
    .moss-scope-dialog .fs-head{display:flex;justify-content:space-between;align-items:center;gap:12px}
    .moss-scope-dialog .fs-title{font-size:16px;font-weight:600}
    .moss-scope-dialog .fs-bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
    .moss-scope-dialog .fs-btn{background:#2a2f3a;color:#e8eaf0;border:1px solid #3c4352;border-radius:8px;padding:6px 10px;cursor:pointer}
    .moss-scope-dialog .fs-btn:hover{background:#343b49}
    .moss-scope-dialog .fs-btn:focus-visible,.moss-scope-dialog .fs-input:focus-visible,.moss-scope-dialog .fs-range:focus-visible{outline:2px solid #7aa2ff;outline-offset:2px}
    .moss-scope-dialog .fs-btn[aria-pressed="true"]{background:#3b5bdb;border-color:#7aa2ff}
    .moss-scope-dialog .fs-canvas{width:100%;height:auto;display:block;border-radius:6px;background:repeating-conic-gradient(#2a2f3a 0 25%,#20242d 0 50%) 0 0/16px 16px;touch-action:none;cursor:crosshair}
    .moss-scope-dialog .fs-hint{font-size:12px;color:#ffd166;min-height:18px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
    .moss-scope-dialog .fs-hint[hidden]{display:none}
    .moss-scope-dialog .fs-status{font-size:12px;color:#ff8a8a;min-height:18px}
    .moss-scope-dialog .fs-input{background:#20242d;color:#e8eaf0;border:1px solid #3c4352;border-radius:8px;padding:5px 8px}
    .moss-scope-dialog .fs-range{width:120px}
  `;
  dialog.appendChild(style);

  const wrap = document.createElement("div");
  wrap.className = "fs-wrap";
  dialog.appendChild(wrap);

  const head = document.createElement("div");
  head.className = "fs-head";
  const title = document.createElement("div");
  title.className = "fs-title";
  const titleText = simple ? "绘制主体权重" : "绘制作用域";
  title.textContent = `${titleText}（${width}×${height}）`;
  const closeBtn = document.createElement("button");
  closeBtn.className = "fs-btn";
  closeBtn.textContent = "取消";
  closeBtn.setAttribute("aria-label", "取消并关闭");
  head.append(title, closeBtn);
  wrap.appendChild(head);

  const layerWidget = get("scope_layers");
  const layoutModeWidget = get("layout_mode");
  const unpaintedWidget = get("unpainted_mode");
  const poseWidget = get("pose_protection");
  const layoutSlot = node.inputs?.findIndex(input => input.name === "layout_image") ?? -1;
  const draftConnected = layoutSlot >= 0 && node.isInputConnected?.(layoutSlot);
  const promptBar = document.createElement("div");
  promptBar.className = "fs-prompt";
  const promptLabel = document.createElement("label");
  promptLabel.textContent = "作用域提示词";
  const promptInput = document.createElement("textarea");
  promptInput.rows = 2;
  promptInput.maxLength = 4000;
  promptInput.placeholder = "例如：少女戴着帽子，留着金色长发，穿蓝色外套";
  const promptSlot = target?.inputs.findIndex(input => input.name === "prompt");
  const promptNode = safeInputNode(target, promptSlot);
  promptInput.value = String(promptNode?.widgets?.find(w => w.name === "value")?.value ??
    target?.widgets?.find(w => w.name === "prompt")?.value ?? "");
  promptLabel.append(promptInput);
  const autoBtn = document.createElement("button");
  autoBtn.textContent = "按提示词绘制图层";
  autoBtn.className = "fs-btn fs-primary";
  promptBar.append(promptLabel, autoBtn);
  if (layerWidget && !simple) wrap.appendChild(promptBar);

  const bar = document.createElement("div");
  bar.className = "fs-bar";
  const drawBtn = document.createElement("button");
  drawBtn.className = "fs-btn";
  drawBtn.textContent = simple ? "权重画笔" : "画笔";
  drawBtn.setAttribute("aria-pressed", "true");
  const eraseBtn = document.createElement("button");
  eraseBtn.className = "fs-btn";
  eraseBtn.textContent = "橡皮";
  eraseBtn.setAttribute("aria-pressed", "false");
  const sizeLabel = document.createElement("label");
  sizeLabel.textContent = "笔刷大小";
  const sizeInput = document.createElement("input");
  sizeInput.type = "range";
  sizeInput.min = "1";
  sizeInput.max = "128";
  sizeInput.value = "24";
  sizeInput.className = "fs-range";
  sizeInput.setAttribute("aria-label", "笔刷大小");
  const sizeVal = document.createElement("span");
  sizeVal.textContent = "24";
  sizeLabel.appendChild(sizeInput);
  const weightLabel = document.createElement("label");
  weightLabel.textContent = "笔刷权重";
  const weightInput = document.createElement("input");
  weightInput.type = "range";
  weightInput.min = "10";
  weightInput.max = "100";
  weightInput.value = "100";
  weightInput.setAttribute("aria-label", "笔刷权重");
  const weightValue = document.createElement("span");
  weightValue.textContent = "100%";
  weightInput.oninput = () => { weightValue.textContent = weightInput.value + "%"; };
  weightLabel.append(weightInput, weightValue);
  const undoBtn = document.createElement("button");
  undoBtn.className = "fs-btn";
  undoBtn.textContent = "撤销";
  const clearBtn = document.createElement("button");
  clearBtn.className = "fs-btn";
  clearBtn.textContent = "清空当前图层";
  const fileLabel = document.createElement("label");
  fileLabel.textContent = "上传底图";
  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/png,image/jpeg,image/webp";
  fileInput.className = "fs-input";
  fileInput.setAttribute("aria-label", "选择本地背景图片");
  fileInput.disabled = !get("layout_file");
  fileLabel.appendChild(fileInput);
  const saveBtn = document.createElement("button");
  saveBtn.className = "fs-btn";
  saveBtn.textContent = "保存";
  const maskLabel = document.createElement("label");
  maskLabel.textContent = "导入蒙版";
  const maskInput = document.createElement("input");
  maskInput.type = "file";
  maskInput.accept = "image/png";
  maskInput.setAttribute("aria-label", "导入蒙版");
  maskLabel.appendChild(maskInput);
  const removeDraft = document.createElement("button");
  removeDraft.textContent = "移除底图";
  removeDraft.className = "fs-btn";
  const libraryBtn = document.createElement("button");
  libraryBtn.textContent = "使用 ComfyUI 图片";
  libraryBtn.className = "fs-btn";
  libraryBtn.disabled = !layerWidget;
  const layoutLabel = document.createElement("label");
  layoutLabel.textContent = "底图用途 ";
  const layoutMode = document.createElement("select");
  layoutMode.className = "fs-input";
  layoutMode.setAttribute("aria-label", "底图用途");
  layoutMode.add(new Option("仅对位或空白画布", TEXT_MODE));
  layoutMode.add(new Option("参与局部重绘", LOCAL_MODE));
  const priorMode = layoutModeWidget?.value;
  layoutMode.value = [TEXT_MODE, LOCAL_MODE].includes(priorMode)
    ? priorMode : (draftConnected || get("layout_file")?.value) ? LOCAL_MODE : TEXT_MODE;
  layoutLabel.append(layoutMode);
  layoutLabel.hidden = !layoutModeWidget;

  const policyLabel = document.createElement("label");
  policyLabel.textContent = "未绘制特征 ";
  const unpainted = document.createElement("select");
  unpainted.className = "fs-input";
  unpainted.setAttribute("aria-label", "未绘制特征");
  unpainted.add(new Option("禁用，只用已绘制特征", ONLY_DRAWN));
  unpainted.add(new Option("保留在已画区域之外", KEEP_UNPAINTED));
  const priorPolicy = unpaintedWidget?.value;
  unpainted.value = [ONLY_DRAWN, KEEP_UNPAINTED].includes(priorPolicy)
    ? priorPolicy : hasSavedMask ? KEEP_UNPAINTED : ONLY_DRAWN;
  policyLabel.append(unpainted);
  policyLabel.hidden = !unpaintedWidget;

  const denoiseLabel = document.createElement("label");
  denoiseLabel.textContent = "局部重绘幅度 ";
  const denoise = document.createElement("input");
  denoise.type = "number";
  denoise.min = "0.1";
  denoise.max = "1";
  denoise.step = "0.05";
  denoise.style.width = "58px";
  denoise.setAttribute("aria-label", "局部重绘幅度");
  const previousDenoise = Number(get("layout_denoise")?.value);
  const isUpgraded = /"strength"\s*:/.test(layerWidget?.value || "");
  denoise.value = isUpgraded && previousDenoise > 0 ? previousDenoise : 0.75;
  denoiseLabel.append(denoise);
  const addGuard = document.createElement("button");
  addGuard.textContent = "添加动作保护层";
  addGuard.className = "fs-btn";
  const poseBtn = document.createElement("button");
  poseBtn.type = "button";
  poseBtn.className = "fs-btn";
  poseBtn.textContent = "混合骨架画笔";
  bar.append(drawBtn, eraseBtn, sizeLabel, sizeVal, undoBtn, clearBtn, libraryBtn, fileLabel, removeDraft,
    maskLabel, layoutLabel, denoiseLabel, policyLabel, addGuard, poseBtn, saveBtn);
  if (simple) sizeVal.after(weightLabel);
  wrap.appendChild(bar);

  const hint = document.createElement("div");
  hint.className = "fs-hint";
  hint.setAttribute("role", "status");
  wrap.appendChild(hint);
  const conflict = document.createElement("div");
  conflict.className = "fs-hint";
  conflict.setAttribute("role", "status");
  conflict.hidden = true;
  wrap.appendChild(conflict);
  const presetHint = document.createElement("div");
  presetHint.className = "fs-hint";
  presetHint.setAttribute("role", "status");
  wrap.appendChild(presetHint);

  const previewCanvas = makeCanvas(width, height);
  previewCanvas.className = "fs-canvas";
  previewCanvas.style.width = `min(100%, 76vw, ${60 * width / height}vh)`;
  previewCanvas.style.alignSelf = "center";
  previewCanvas.setAttribute("aria-label", "作用域绘制画布");
  const workspace = document.createElement("div");
  workspace.className = "fs-workspace";
  workspace.append(previewCanvas);
  wrap.appendChild(workspace);

  const status = document.createElement("div");
  status.className = "fs-status";
  status.setAttribute("role", "alert");
  wrap.appendChild(status);

  const previewCtx = previewCanvas.getContext("2d");
  const undoStack = [];
  let drawing = false;
  let mode = "draw";
  let brush = 24;
  let last = null;
  let filename = get("layout_file")?.value || "";
  let busy = false;
  let bgImg = null;
  let loadToken = 0;
  let restoring = Boolean(widget.value || layerWidget?.value);
  let activePointer = null;
  let subjectStroke = null;
  const layers = createScopeLayers({
    width, height, onChange: renderPreview,
    canEdit: () => !busy && !restoring && !drawing,
    fixedSubject: simple ? SUBJECT : undefined,
  });
  if (layerWidget) workspace.append(layers.element);
  const posePanel = document.createElement("div");
  posePanel.hidden = true;
  wrap.appendChild(posePanel);
  const scopePanels = [promptBar, bar, hint, conflict, presetHint, workspace, status];
  const poseSlot = node.inputs?.findIndex(input => input.name === "pose_sketch") ?? -1;
  const sketchWidget = (sketch, name) => sketch?.widgets?.find(widget => widget.name === name);
  let poseBrush;

  function showPoseBrush(show) {
    for (const panel of scopePanels) panel.style.display = show ? "none" : "";
    posePanel.hidden = !show;
    if (show) poseBrush.refresh();
  }

  function savePose(pose) {
    if (!node?.graph) throw new Error("节点未挂载到工作流画布，请刷新后重试。");
    let sketch = safeInputNode(node, poseSlot);
    if (sketch && sketch.comfyClass !== POSE_NODE_CLASS) {
      throw new Error("请连接一个 MOSS 骨架草图节点后重试。");
    }
    if (!sketch) {
      sketch = globalThis.LiteGraph?.createNode(POSE_NODE_CLASS);
      if (!sketch) throw new Error("骨架节点尚未加载，请重启 ComfyUI 后刷新。");
      sketch.pos = [node.pos[0] - sketch.size[0] - 40, node.pos[1]];
      node.graph.add(sketch);
      sketch.connect(1, node, poseSlot);
      if (safeInputNode(node, poseSlot) !== sketch) {
        node.graph.remove(sketch);
        throw new Error("无法连接骨架草图节点。");
      }
    }
    sketchWidget(sketch, "skeleton_json").value = JSON.stringify(pose);
    sketchWidget(sketch, "width").value = width;
    sketchWidget(sketch, "height").value = height;
    node.graph.change?.();
    onSaved?.();
  }

  poseBtn.onclick = () => {
    if (busy || drawing) return;
    if (poseSlot < 0) {
      status.textContent = "请重启 ComfyUI 并刷新页面，再打开骨架画笔。";
      return;
    }
    if (!poseBrush) {
      const sketch = safeInputNode(node, poseSlot);
      let initial;
      try {
        initial = JSON.parse(sketchWidget(sketch, "skeleton_json")?.value || "null");
      } catch {
        status.textContent = "已有骨架草图无法读取，请检查其数据。";
        return;
      }
      poseBrush = createPoseBrush({
        getSize: () => ({ width, height }),
        getBackground: () => simple ? previewCanvas : bgImg,
        initial,
        fitSubject: simple ? pose => {
          const layer = layers.items.get(SUBJECT);
          const bounds = layer && maskBounds(layer.ctx.getImageData(0, 0, width, height));
          if (!bounds) throw new Error("先返回「主体权重」涂出人物出现的位置。");
          return fitPoseToBounds(pose, bounds);
        } : undefined,
        onSave: savePose,
        onClose: () => showPoseBrush(false),
      });
      posePanel.appendChild(poseBrush.element);
    }
    showPoseBrush(true);
  };
  addGuard.onclick = () => {
    if (!layers.add(POSE_GUARD)) return;
    status.textContent = "用黄色保护层涂住要保留的动作部位，例如手、肘、腿和人物外轮廓。";
  };
  const legacyName = simple ? SUBJECT : get("feature")?.value.trim() || "帽子";
  let availableFeatures = null;
  const attachedPreset = target?.widgets?.find(w => w.name === "preset")?.value;
  const available = name => !availableFeatures || availableFeatures.has(name)
    || (name === SUBJECT && availableFeatures.has("角色"))
    || (name === "角色" && availableFeatures.has(SUBJECT));

  async function readPresetFeatures() {
    if (simple) {
      presetHint.textContent = "涂出主体位置，再用骨架画笔确定动作。「骨架放入主体范围」会同步骨架的位置和大小。";
      return;
    }
    if (!attachedPreset?.endsWith(".safetensors")) {
      presetHint.textContent = "选择已保存的预设后，可从其中添加特征图层。";
      return;
    }
    try {
      const response = await api.fetchApi("/moss_character/preset_details?" + new URLSearchParams({preset: attachedPreset}));
      if (!response.ok) throw new Error("所选预设不可用。");
      const names = (await response.json()).preset?.features?.map(item => item.name);
      if (!names?.length) throw new Error("预设里没有可绘制的特征。");
      if (!dialog.open) return;
      availableFeatures = new Set(names);
      layers.setChoices(names);
      presetHint.textContent = "当前预设 " + attachedPreset.replace(/\.safetensors$/, "") + " · " + names.join("、");
      const inactive = [...layers.items.keys()].filter(name => name !== POSE_GUARD && !available(name));
      if (inactive.length) presetHint.textContent += "。本次跳过 " + inactive.join("、") + "，这些图层会保留。";
      const usable = [...layers.items.keys()].some(name => name === POSE_GUARD || available(name));
      if (!usable) {
        // Drop empty placeholder layers for other presets, then select a real feature.
        for (const [name, layer] of [...layers.items]) {
          if (name !== POSE_GUARD && !available(name) && !layers.hasPixels(layer)) layers.items.delete(name);
        }
        layers.add(names[0]);
        renderPreview();
      }
    } catch (error) {
      if (dialog.open) presetHint.textContent = error.message || "读取预设特征失败。";
    }
  }

  function editableLayer() {
    const layer = layers.active;
    if (!layer || layer.locked || !layer.visible) {
      status.textContent = "请选择可见且未锁定的图层。";
      return null;
    }
    return layer;
  }

  function pushUndo() {
    const layer = layers.active;
    const pixels = layer.ctx.getImageData(0, 0, width, height);
    undoStack.push({layer, pixels});
    if (undoStack.length > MAX_UNDO) undoStack.shift();
    return pixels;
  }

  function renderPreview() {
    previewCtx.clearRect(0, 0, width, height);
    if (bgImg) previewCtx.drawImage(bgImg, 0, 0, width, height);
    layers.paintOverlay(previewCtx);
    renderConflicts();
  }

  function renderConflicts() {
    if (simple) return;
    if (!target || !layerWidget) return;
    const getTarget = name => target.widgets.find(w => w.name === name)?.value;
    const active = [...layers.items].filter(([, layer]) => layer.enabled && layer.strength > 0);
    let message = "";
    let options = {};
    try {
      const name = getTarget("preset");
      const values = JSON.parse(getTarget("preset_strengths") || "{}")?.[name] || {};
      const muted = active.map(([key]) => key).filter(key => values[key] === 0);
      if (Number(getTarget("strength")) === 0) {
        message = "生图节点的总参考强度为 0，作用域不会参与重绘。";
        options = { totalZero: true };
      } else if (muted.length) {
        message = `生图节点把「${muted.join("、")}」设为 0；运行时会自动按作用域图层强度生效，也可以点右侧按钮同步恢复。`;
        options = { muted, preset: name };
      }
    } catch {
      message = "生图节点的特征强度数据无法读取，请检查该节点。";
    }
    conflict.replaceChildren();
    if (message) {
      const text = document.createElement("span");
      text.textContent = message;
      conflict.append(text);
    }
    const setTargetWidget = (name, value) => {
      const widget = target.widgets.find(w => w.name === name);
      if (!widget) return false;
      widget.value = value;
      widget.callback?.(value);
      target.graph?.change?.();
      target.setDirtyCanvas?.(true, true);
      return true;
    };
    if (options.totalZero) {
      const fix = document.createElement("button");
      fix.type = "button";
      fix.className = "fs-btn";
      fix.textContent = "把参考强度设为 1";
      fix.addEventListener("click", () => {
        if (setTargetWidget("strength", 1)) renderConflicts();
      });
      conflict.append(fix);
    } else if (options.muted?.length) {
      const fix = document.createElement("button");
      fix.type = "button";
      fix.className = "fs-btn";
      fix.textContent = "恢复这些特征强度";
      fix.addEventListener("click", () => {
        try {
          const backing = target.widgets.find(w => w.name === "preset_strengths");
          const state = JSON.parse(backing?.value || "{}");
          const values = state?.[options.preset] && typeof state[options.preset] === "object"
            ? state[options.preset] : {};
          for (const name of options.muted) values[name] = 1;
          state[options.preset] = values;
          if (setTargetWidget("preset_strengths", JSON.stringify(state))) {
            target.__mossRefreshFeaturePanel?.();
            renderConflicts();
          }
        } catch {
          status.textContent = "生图节点的特征强度数据无法读取，请检查该节点。";
        }
      });
      conflict.append(fix);
    }
    conflict.hidden = !message;
  }

  function pointFromEvent(e) {
    const rect = previewCanvas.getBoundingClientRect();
    return {
      x: (e.clientX - rect.left) * (width / rect.width),
      y: (e.clientY - rect.top) * (height / rect.height),
    };
  }

  function strokeTo(p) {
    const maskCtx = layers.active.ctx;
    const ctx = subjectStroke?.ctx ?? maskCtx;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = brush;
    ctx.globalCompositeOperation = mode === "erase" ? "destination-out" : "source-over";
    ctx.strokeStyle = "#fff";
    ctx.beginPath();
    if (last) {
      ctx.moveTo(last.x, last.y);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
    } else {
      ctx.fillStyle = "#fff";
      ctx.arc(p.x, p.y, brush / 2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    if (subjectStroke) {
      maskCtx.putImageData(subjectStroke.pixels, 0, 0);
      maskCtx.save();
      maskCtx.globalAlpha = subjectStroke.alpha;
      maskCtx.drawImage(ctx.canvas, 0, 0);
      maskCtx.restore();
    }
    last = p;
    renderPreview();
  }

  function onPointerDown(e) {
    if (restoring || busy || drawing || (e.button !== 0 && e.pointerType === "mouse") || !editableLayer()) return;
    e.preventDefault();
    const pixels = pushUndo();
    if (simple && mode === "draw" && layers.active === layers.items.get(SUBJECT)) {
      subjectStroke = {ctx: makeCanvas(width, height).getContext("2d"), pixels, alpha: Number(weightInput.value) / 100};
    }
    drawing = true;
    activePointer = e.pointerId;
    last = null;
    previewCanvas.setPointerCapture(e.pointerId);
    strokeTo(pointFromEvent(e));
  }
  function onPointerMove(e) {
    if (!drawing || activePointer !== e.pointerId) return;
    e.preventDefault();
    strokeTo(pointFromEvent(e));
  }
  function onPointerUp(e) {
    if (!drawing || activePointer !== e.pointerId) return;
    drawing = false;
    subjectStroke = null;
    activePointer = null;
    last = null;
  }

  previewCanvas.addEventListener("pointerdown", onPointerDown);
  previewCanvas.addEventListener("pointermove", onPointerMove);
  previewCanvas.addEventListener("pointerup", onPointerUp);
  previewCanvas.addEventListener("pointercancel", onPointerUp);
  previewCanvas.addEventListener("lostpointercapture", onPointerUp);

  drawBtn.addEventListener("click", () => {
    mode = "draw";
    drawBtn.setAttribute("aria-pressed", "true");
    eraseBtn.setAttribute("aria-pressed", "false");
  });
  eraseBtn.addEventListener("click", () => {
    mode = "erase";
    drawBtn.setAttribute("aria-pressed", "false");
    eraseBtn.setAttribute("aria-pressed", "true");
  });
  sizeInput.addEventListener("input", () => {
    brush = Number(sizeInput.value) || 1;
    sizeVal.textContent = String(brush);
  });
  undoBtn.addEventListener("click", () => {
    if (restoring || drawing) return;
    if (busy || !editableLayer()) return;
    const index = undoStack.findLastIndex(entry => entry.layer === layers.active);
    if (index < 0) return;
    const [prev] = undoStack.splice(index, 1);
    prev.layer.ctx.putImageData(prev.pixels, 0, 0);
    renderPreview();
  });
  clearBtn.addEventListener("click", () => {
    if (restoring || drawing) return;
    const layer = editableLayer();
    if (busy || !layer) return;
    pushUndo();
    layer.ctx.clearRect(0, 0, width, height);
    renderPreview();
  });
  function showDraft(file, image, selected = true) {
    const moved = selected && filename && file !== filename && [...layers.items.values()].some(layers.hasPixels);
    let migrated = false;
    if (selected) {
      const iw = image.naturalWidth;
      const ih = image.naturalHeight;
      const fit = Math.min(1, MAX_SIDE / Math.max(iw, ih));
      const grow = Math.max(fit, 64 / Math.min(iw, ih));
      const nextW = clampSize(iw * grow);
      const nextH = clampSize(ih * grow);
      if (!aspectMatches(nextW, nextH, iw, ih)) {
        throw new Error("图片的宽高比超出作用域画布范围。");
      }
      pendingSize = null;
      if (tw > 0 && th > 0 && !aspectMatches(nextW, nextH, tw, th)) {
        pendingSize = generationSize(iw, ih, nextW, nextH);
        if (!pendingSize) throw new Error("无法为这张图片匹配可用的生图宽高。");
      }
      if (width !== nextW || height !== nextH) {
        migrated = !sameRatio(image) && [...layers.items.values()].some(layers.hasPixels);
        layers.resize(nextW, nextH);
        width = nextW;
        height = nextH;
        previewCanvas.width = width;
        previewCanvas.height = height;
        previewCanvas.style.width = `min(100%, 76vw, ${60 * width / height}vh)`;
        title.textContent = `${titleText}（${width}×${height}）`;
        undoStack.length = 0;
      }
    } else if (!sameRatio(image)) {
      throw new Error("保存的底图与画布宽高比不同，请重新选择这张图片。");
    }
    filename = file;
    bgImg = image;
    renderLayoutHint();
    status.textContent = migrated ? "原蒙版已等比居中保留，请在新底图上检查位置。"
      : moved ? "已更换底图，原蒙版仍在。请检查部件位置是否对齐。" : "";
    renderPreview();
  }

  async function chooseAsset(input, load) {
    const file = input.files?.[0];
    if (busy || restoring || drawing || !file) return;
    const token = ++loadToken;
    busy = true;
    try {
      await load(file, () => dialog.open && token === loadToken);
    } catch (error) {
      if (dialog.open && token === loadToken) status.textContent = error.message;
    } finally {
      if (token === loadToken) busy = false;
      input.value = "";
    }
  }
  fileInput.addEventListener("change", () => chooseAsset(fileInput, async (file, current) => {
    const draft = await uploadDraft(file);
    if (current()) showDraft(draft.filename, draft.image);
  }));
  maskInput.addEventListener("change", () => chooseAsset(maskInput, async (file, current) => {
    const mask = await loadImportedMask(file, width, height);
    if (!current()) return;
    const layer = editableLayer();
    if (!layer) return;
    pushUndo();
    drawMaskTo(layer.ctx, mask, width, height);
    status.textContent = "";
    renderPreview();
  }));
  libraryBtn.addEventListener("click", () => {
    if (busy || restoring || drawing) return;
    chooseScopeImage(dialog, async key => {
      if (busy) throw new Error("请等待当前操作结束。");
      busy = true;
      try {
        const image = await loadLibraryImage(key);
        if (dialog.open) showDraft(key, image);
      } finally {
        busy = false;
      }
    });
  });
  function isLocalMode() {
    return layoutModeWidget ? layoutMode.value === LOCAL_MODE : Boolean(filename);
  }

  function renderLayoutHint() {
    const local = isLocalMode();
    denoiseLabel.hidden = !local;
    denoise.disabled = !local;
    policyLabel.hidden = simple || local || !unpaintedWidget;
    addGuard.hidden = !local || !poseWidget;
    const sync = pendingSize ? `保存时同步生图尺寸 ${pendingSize.width}×${pendingSize.height}。`
      : target && !(tw > 0 && th > 0) ? "生图尺寸由连线控制，请在上游设置同画幅尺寸。" : "";
    const meaning = local
      ? draftConnected ? "重绘使用连线底图。对位图应与连线画面一致，黄色保护层会保留底图动作部位。"
        : bgImg ? "使用底图局部重绘，黄色保护层和蒙版外像素保持原样。" : "局部重绘需要一张底图，也可以切换到仅对位。"
      : bgImg ? "底图仅用于绘图对位，文生图使用提示词和角色预设。"
        : "可在空白画布手绘。文生图会使用提示词、角色预设和已画的作用域。";
    hint.textContent = `画布 ${width}×${height}。${meaning}${sync}`;
  }
  layoutMode.addEventListener("change", renderLayoutHint);

  function clearDraft() {
    filename = "";
    bgImg = null;
    renderLayoutHint();
    renderPreview();
  }
  removeDraft.addEventListener("click", () => {
    if (!busy) clearDraft();
  });

  autoBtn.addEventListener("click", async () => {
    if (busy || restoring || drawing) return;
    if (!filename || !bgImg || !promptInput.value.trim()) {
      status.textContent = "自动绘制需要底图和提示词。你也可以在空白画布手绘。";
      return;
    }
    busy = true;
    autoBtn.disabled = true;
    status.textContent = "正在根据提示词查找底图中的特征…";
    try {
      const allowed = availableFeatures ? [...availableFeatures] : undefined;
      const response = await api.fetchApi("/moss_character/scope_layers", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({file: filename, prompt: promptInput.value.trim(), allowed}),
      });
      if (response.status === 404) throw new Error("请重启 ComfyUI 以加载自动绘制。");
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.error || "自动绘制失败。");
      let added = 0;
      const notices = Object.values(result.errors || {});
      for (const [name, png] of Object.entries(result.layers || {})) {
        if (!dialog.open) break;
        const existing = layers.items.get(name);
        if (existing && (existing.locked || layers.hasPixels(existing))) {
          notices.push(`已保留「${name}」的原图层`);
          continue;
        }
        const img = await loadImage(`data:image/png;base64,${png}`);
        if (dialog.open && layers.load(name, img)) added++;
        else notices.push(`「${name}」未添加：图层数量已达上限`);
      }
      if (dialog.open) {
        status.textContent = [`已自动绘制 ${added} 个图层`, ...notices].join(" · ");
        renderPreview();
      }
    } catch (error) {
      if (dialog.open) status.textContent = error.message;
    } finally {
      busy = false;
      autoBtn.disabled = false;
    }
  });

  saveBtn.addEventListener("click", () => {
    if (restoring || busy || drawing) return;
    if (isLocalMode() && !bgImg && !draftConnected) {
      status.textContent = "局部重绘需要有效底图。请选择图片，或切换到仅对位。";
      return;
    }
    const allLayers = layers.serialize();
    const guard = allLayers.find(layer => layer.name === POSE_GUARD);
    const entries = allLayers.filter(layer => layer.name !== POSE_GUARD);
    if (!entries.some(layer => layer.png && layer.enabled && layer.strength > 0)) {
      status.textContent = "请至少绘制并启用一个有效的作用域图层。";
      return;
    }
    if (layerWidget && !layoutModeWidget && !filename && !draftConnected) {
      status.textContent = "当前 ComfyUI 后端尚未加载空白画布支持，请重启后再保存。";
      return;
    }
    if (isLocalMode() && (!denoise.value || !denoise.checkValidity())) {
      status.textContent = "局部重绘幅度请输入 0.10 到 1.00。";
      return;
    }
    status.textContent = "";
    if (isLocalMode() && get("layout_denoise")) get("layout_denoise").value = Number(denoise.value);
    if (layoutModeWidget) layoutModeWidget.value = layoutMode.value;
    if (simple) {
      subjectWidget.value = JSON.stringify({...entries[0], width, height, guard});
      subjectWidget.callback?.(subjectWidget.value);
    } else {
      if (poseWidget) poseWidget.value = guard ? JSON.stringify(guard) : "";
      if (unpaintedWidget) unpaintedWidget.value = unpainted.value;
      if (layerWidget) {
        layerWidget.value = JSON.stringify(entries);
        layerWidget.callback?.(layerWidget.value);
        widget.value = "";
      } else widget.value = entries[0].png;
      widget.callback?.(widget.value);
      get("canvas_width").value = width;
      get("canvas_height").value = height;
    }
    if (pendingSize && target) {
      for (const name of ["width", "height"]) {
        const next = pendingSize[name];
        const targetWidget = target.widgets.find(item => item.name === name);
        targetWidget.value = next;
        targetWidget.callback?.(next);
      }
    }
    if (get("layout_file")) get("layout_file").value = filename;
    onSaved?.();
    dialog.close();
  });

  function cleanup() {
    loadToken++;
    bgImg = null;
    previewCanvas.removeEventListener("pointerdown", onPointerDown);
    previewCanvas.removeEventListener("pointermove", onPointerMove);
    previewCanvas.removeEventListener("pointerup", onPointerUp);
    previewCanvas.removeEventListener("pointercancel", onPointerUp);
    previewCanvas.removeEventListener("lostpointercapture", onPointerUp);
    dialog.remove();
    if (prevFocus && typeof prevFocus.focus === "function") prevFocus.focus();
  }

  closeBtn.addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", cleanup);
  dialog.addEventListener("cancel", (e) => { e.preventDefault(); dialog.close(); });

  document.body.appendChild(dialog);
  dialog.showModal();
  closeBtn.focus();
  renderLayoutHint();
  if (filename) {
    const token = ++loadToken;
    busy = true;
    loadLibraryImage(filename).then(image => {
      if (dialog.open && token === loadToken) showDraft(filename, image, false);
    }).catch(error => {
      if (dialog.open && token === loadToken) status.textContent = error.message;
    }).finally(() => { if (token === loadToken) busy = false; });
  } else clearDraft();

  async function restoreLayers() {
    try {
      let entries = layerWidget?.value ? JSON.parse(layerWidget.value)
        : widget.value || !attachedPreset?.endsWith(".safetensors") ? [{name: legacyName, png: widget.value}] : [];
      if (simple) {
        const subject = savedSubject ?? entries.find(entry => entry.name === SUBJECT || entry.name === "角色");
        entries = [{...subject, name: SUBJECT, enabled: true, visible: true, locked: false}];
        if (savedSubject?.guard) entries.push({...savedSubject.guard, name: POSE_GUARD});
      } else if (poseWidget?.value) {
        entries.push({...JSON.parse(poseWidget.value), name: POSE_GUARD});
      }
      for (const entry of entries) {
        if (!dialog.open) return;
        let image = entry.png ? await loadImage(`data:image/png;base64,${entry.png}`) : null;
        if (image && !sameRatio(image)) {
          status.textContent = "保存的蒙版与当前画幅不同。请重新绘制或导入蒙版。";
          image = null;
        }
        if (dialog.open) layers.load(entry.name, image, entry);
      }
    } catch (error) {
      if (dialog.open) status.textContent = "读取图层失败：" + error.message;
    } finally {
      restoring = false;
      if (dialog.open) renderPreview();
    }
  }
  restoreLayers().then(async () => {
    if (!dialog.open) return;
    await readPresetFeatures();
    if (dialog.open && !layers.items.size) {
      layers.load(legacyName, null);
      renderPreview();
    }
  });

}

app.registerExtension({
  name: "MossFeatureScope",
  async nodeCreated(node) {
    if (node.comfyClass === POSE_NODE_CLASS) {
      const data = node.widgets?.find(widget => widget.name === "skeleton_json");
      if (data) {
        data.type = "hidden";
        data.computeSize = () => [0, -4];
      }
      return;
    }
    if (node.comfyClass !== NODE_CLASS) return;
    const get = (name) => node.widgets?.find((w) => w.name === name);
    const scopeWidget = get("scope_png");
    for (const widget of [scopeWidget, get("layout_file"), get("scope_layers"), get("layout_mode"), get("unpainted_mode"), get("pose_protection"), get("subject_scope")]) {
      if (widget) {
        widget.type = "hidden";
        widget.computeSize = () => [0, -4];
      }
    }
    const btn = node.addWidget("button", "绘制作用域", null, () => {
      if (!scopeWidget) return;
      openScopeDialog(node, scopeWidget, () => {
        app.graph?.setDirtyCanvas?.(true, true);
      });
    });
    btn.serialize = false;
  },
});
