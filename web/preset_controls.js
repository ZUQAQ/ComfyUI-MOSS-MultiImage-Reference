import { quickModes, aspectModes } from "./quick_modes.js";
import { moveCover } from "./gallery.js";
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { EXPERIMENTAL_MODE, SIMPLE_MODE, isSimple } from "./project_mode.js";
import { pruneUnavailableScope } from "./scope_layers.js";

const NEW = "新建预设";

export function hideBackingWidget(widget) {
  if (!widget) return;
  widget.type = "hidden";
  widget.computeSize = () => [0, -4];
  widget.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0 });
  for (const element of [widget.inputEl, widget.element]) if (element?.style) element.style.display = "none";
}

export function setWidgetHidden(widget, hidden) {
  if (!widget) return;
  if (!widget.__mossOrigType && widget.type !== "hidden") {
    widget.__mossOrigType = widget.type;
    widget.__mossOrigComputeSize = widget.computeSize;
    widget.__mossOrigComputeLayoutSize = widget.computeLayoutSize;
  }
  if (hidden) {
    hideBackingWidget(widget);
  } else if (widget.__mossOrigType) {
    widget.type = widget.__mossOrigType;
    if (widget.__mossOrigComputeSize) widget.computeSize = widget.__mossOrigComputeSize;
    else delete widget.computeSize;
    if (widget.__mossOrigComputeLayoutSize) widget.computeLayoutSize = widget.__mossOrigComputeLayoutSize;
    else delete widget.computeLayoutSize;
    for (const element of [widget.inputEl, widget.element]) if (element?.style) element.style.display = "";
  }
}

export function isInputConnected(node, inputName, expectedClass = null) {
  if (!node?.graph) return false;
  const slot = node.inputs?.findIndex(input => input.name === inputName) ?? -1;
  if (slot < 0) return false;
  try {
    const upstream = node.getInputNode?.(slot);
    if (!upstream) return false;
    return expectedClass ? upstream.comfyClass === expectedClass : true;
  } catch {
    return false;
  }
}

export function ensurePromptInputSlot(node) {
  if (!node) return -1;
  const existing = node.inputs?.findIndex(input => input.name === "prompt") ?? -1;
  if (existing >= 0) {
    const input = node.inputs[existing];
    if (!input.widget) input.widget = { name: "prompt" };
    if (!input.localized_name) input.localized_name = "正向提示词";
    return existing;
  }
  if (typeof node.addInput !== "function") return -1;
  node.addInput("prompt", "STRING", {
    widget: { name: "prompt" },
    localized_name: "正向提示词",
  });
  return (node.inputs?.length ?? 1) - 1;
}

export function extractPromptToTextNode(node) {
  if (!node?.graph) return null;
  const slot = ensurePromptInputSlot(node);
  if (slot < 0) return null;
  try {
    const existing = node.getInputNode?.(slot);
    if (existing) {
      app.canvas?.selectNode?.(existing, false);
      return existing;
    }
  } catch { /* ignore */ }
  const LG = globalThis.LiteGraph;
  if (!LG?.createNode) return null;
  const nodeType = LG.registered_node_types?.PrimitiveStringMultiline
    ? "PrimitiveStringMultiline"
    : LG.registered_node_types?.PrimitiveNode
      ? "PrimitiveNode"
      : null;
  if (!nodeType) return null;
  const textNode = LG.createNode(nodeType);
  if (!textNode) return null;
  textNode.title = "正向提示词";
  const baseX = Number(node.pos?.[0] ?? 420);
  const baseY = Number(node.pos?.[1] ?? 100);
  textNode.pos = [Math.max(20, baseX - 360), baseY];
  textNode.size = [330, 180];
  node.graph.add(textNode);
  const promptWidget = node.widgets?.find(w => w.name === "prompt");
  const currentText = String(promptWidget?.value ?? "");
  const valueWidget = textNode.widgets?.find(w => w.name === "value") || textNode.widgets?.[0];
  if (valueWidget) {
    valueWidget.value = currentText;
    valueWidget.callback?.(currentText);
  }
  textNode.connect(0, node, slot);
  node.graph.change?.();
  node.setDirtyCanvas?.(true, true);
  textNode.setDirtyCanvas?.(true, true);
  return textNode;
}

export function reattachPromptInline(node) {
  if (!node?.graph) return false;
  const slot = node.inputs?.findIndex(input => input.name === "prompt") ?? -1;
  if (slot < 0) return false;
  try {
    const upstream = node.getInputNode?.(slot);
    if (upstream) {
      const valWidget = upstream.widgets?.find(w => w.name === "value") || upstream.widgets?.[0];
      const promptWidget = node.widgets?.find(w => w.name === "prompt");
      if (promptWidget && valWidget && typeof valWidget.value === "string") {
        promptWidget.value = valWidget.value;
        promptWidget.callback?.(promptWidget.value);
      }
    }
  } catch { /* ignore */ }
  node.disconnectInput?.(slot);
  node.graph.change?.();
  node.setDirtyCanvas?.(true, true);
  return true;
}

const SIMPLE_HIDDEN_WIDGETS = [
  "negative_prompt",
  "sampler",
  "scheduler",
  "skip_layer",
  "strength",
  "fidelity",
  "token_per_image",
  "use_reference_temp",
  "semantic_weight_mode",
  "save_to_character_dir",
];

// Widget order of the current node: LoRA and 参考图 are sockets, cards moved to their own node.
const MAIN_WIDGETS = [
  "preset", "new_name", "adapter", "prompt", "negative_prompt",
  "width", "height", "seed", "control_after_generate", "steps", "cfg", "sampler", "scheduler",
  "skip_layer", "strength", "fidelity", "token_per_image", "preset_strengths", "warmup",
];

const CURRENT_WIDGETS = MAIN_WIDGETS;

// Older saved workflows kept LoRA widgets and the inline reference-card fields.
const LEGACY_LAYOUTS = [
  // v0.2: LoRA widgets + inline cards before preset_strengths existed.
  ["preset", "new_name", "adapter", "prompt", "negative_prompt", "lora", "lora_model", "lora_clip",
   "width", "height", "seed", "control_after_generate", "steps", "cfg", "sampler", "scheduler",
   "skip_layer", "strength", "fidelity", "token_budget", "source_features", "feature_controls",
   "reference_cards"],
  // v0.3: LoRA widgets + inline cards + preset_strengths tail.
  ["preset", "new_name", "adapter", "prompt", "negative_prompt", "lora", "lora_model", "lora_clip",
   "width", "height", "seed", "control_after_generate", "steps", "cfg", "sampler", "scheduler",
   "skip_layer", "strength", "fidelity", "token_budget", "source_features", "feature_controls",
   "reference_cards", "preset_strengths"],
  // Split nodes: cards moved out, JSON fields still present.
  ["preset", "new_name", "adapter", "prompt", "negative_prompt",
   "width", "height", "seed", "control_after_generate", "steps", "cfg", "sampler", "scheduler",
   "skip_layer", "strength", "fidelity", "token_budget", "source_features", "feature_controls",
   "reference_cards", "preset_strengths"],
];
const REMAP_DEFAULTS = { preset_strengths: "{}", warmup: false, token_per_image: 512 };

// Saved workflows stored widgets_values positionally, so dropping widgets shifts every later value.
export function remapWidgetValues(raw) {
  if (!Array.isArray(raw) || raw.length === MAIN_WIDGETS.length || (raw.length >= MAIN_WIDGETS.length && typeof raw[18] === "boolean")) return null;
  const layout = LEGACY_LAYOUTS.find(items => items.length === raw.length);
  if (!layout) return null;
  const stored = new Map(layout.map((name, index) => [name, raw[index]]));
  return MAIN_WIDGETS.map(name => stored.has(name) ? stored.get(name) : REMAP_DEFAULTS[name]);
}

export function migrateLegacyWidgetValues(node) {
  const mapped = remapWidgetValues(node.widgets_values);
  if (!mapped) return false;
  for (const name of CURRENT_WIDGETS) {
    const target = node.widgets?.find(item => item.name === name);
    if (target && mapped[CURRENT_WIDGETS.indexOf(name)] !== undefined) {
      target.value = mapped[CURRENT_WIDGETS.indexOf(name)];
    }
  }
  node.widgets_values = mapped;
  return true;
}

export function presetControls(node, { button, el, label, loadJson }) {
  const widget = name => node.widgets?.find(item => item.name === name);
  migrateLegacyWidgetValues(node);
  // The JSON fields stay in the prompt for scripts; the panel is the only UI for them.
  hideBackingWidget(widget("source_features"));
  hideBackingWidget(widget("feature_controls"));
  const picker = widget("preset");
  const backing = widget("preset_strengths");
  const promptsBacking = widget("feature_prompts");
  const area = el("details", "mcr-preset-controls");
  if (!picker || !backing) return { element: area, sync() {} };
  hideBackingWidget(backing);
  hideBackingWidget(promptsBacking);

  const heading = el("summary", "", "本次生图使用的特征");
  const toolbar = el("div", "mcr-preset-toolbar");
  const status = el("span", "mcr-preset-status");
  status.setAttribute("role", "status");
  const rows = el("div", "mcr-preset-rows");
  const useNew = button("选择刚保存的预设", () => request(true));
  useNew.hidden = true;
  toolbar.append(button("刷新预设", () => request()), useNew, status);
  area.open = true;
  area.append(heading, toolbar, rows);

  let lastSelection;
  let pendingScopePreset;
  let requestVersion = 0;
  let info = null;
  let promptMap = {};
  let promptSave = Promise.resolve();
  const previous = new Map();

  function dict(obj) {
    return Object.assign(Object.create(null), obj && typeof obj === "object" && !Array.isArray(obj) ? obj : {});
  }
  function bounded(value, fallback = 1) {
    return typeof value === "number" && Number.isFinite(value)
      ? Math.max(0, Math.min(2, value)) : fallback;
  }
  function savedName() { return (widget("new_name")?.value?.trim() || "") + ".safetensors"; }
  function strength(name) {
    const saved = dict(loadJson(backing.value, {}))[info.name];
    return saved && Object.hasOwn(saved, name) ? bounded(saved[name]) : 1;
  }
  function setStrength(name, value) {
    const state = dict(loadJson(backing.value, {}));
    const saved = dict(state[info.name]);
    saved[name] = value;
    state[info.name] = saved;
    backing.value = JSON.stringify(state);
    backing.callback?.(backing.value);
    node.graph?.change?.();
    node.setDirtyCanvas(true, true);
  }
  function restoreDefaults() {
    if (!info) return;
    const state = dict(loadJson(backing.value, {}));
    delete state[info.name];
    backing.value = JSON.stringify(state);
    backing.callback?.(backing.value);
    node.graph?.change?.();
    node.setDirtyCanvas(true, true);
    render();
  }
  function storedPrompts(presetName, fallback) {
    const state = dict(loadJson(promptsBacking?.value, {}));
    const entry = state[presetName];
    if (entry && typeof entry === "object" && !Array.isArray(entry) && Object.keys(entry).length) return dict(entry);
    return dict(fallback);
  }
  function persistPrompts(presetName, prompts) {
    promptSave = promptSave.catch(() => {}).then(async () => {
      const response = await api.fetchApi("/moss_character/feature_prompts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: presetName, prompts }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || "特征提示词保存失败。");
    }).catch(error => {
      status.textContent = error.message;
    });
    return promptSave;
  }
  function setPrompt(name, value) {
    if (!info) return;
    const text = typeof value === "string" ? value.trim() : "";
    if (text) promptMap[name] = text;
    else delete promptMap[name];
    if (promptsBacking) {
      const state = dict(loadJson(promptsBacking.value, {}));
      if (Object.keys(promptMap).length) state[info.name] = { ...promptMap };
      else delete state[info.name];
      promptsBacking.value = JSON.stringify(state);
      promptsBacking.callback?.(promptsBacking.value);
    }
    node.graph?.change?.();
    node.setDirtyCanvas(true, true);
    persistPrompts(info.name, { ...promptMap });
  }
  function row(feature) {
    const r = el("div", "mcr-preset-feature");
    const title = el("div", "mcr-preset-name");
    title.append(el("strong", "", feature.name), el("small", "", feature.sources + " 个来源"));
    const toggle = el("input");
    toggle.type = "checkbox";
    const number = el("input");
    number.type = "number";
    number.min = "0";
    number.max = "2";
    number.step = "0.05";
    const slider = el("input");
    slider.type = "range";
    slider.min = number.min;
    slider.max = number.max;
    slider.step = number.step;
    slider.setAttribute("aria-label", feature.name + "强度");
    slider.oninput = () => {
      number.value = slider.value;
      number.dispatchEvent(new Event("change"));
    };
    const key = JSON.stringify([info.name, feature.name]);
    const update = value => {
      if (value > 0) previous.set(key, value);
      toggle.checked = value > 0;
      number.value = slider.value = value;
    };
    update(strength(feature.name));
    toggle.addEventListener("change", () => {
      const value = toggle.checked ? previous.get(key) ?? 1 : 0;
      setStrength(feature.name, value);
      update(value);
    });
    number.addEventListener("change", () => {
      const value = bounded(number.valueAsNumber, strength(feature.name));
      setStrength(feature.name, value);
      update(value);
    });
    const prompt = el("input", "mcr-preset-prompt");
    prompt.type = "text";
    prompt.value = promptMap[feature.name] ?? "";
    prompt.placeholder = "该特征的补充提示词（可选）";
    prompt.setAttribute("aria-label", feature.name + "提示词");
    prompt.title = "启用该特征时自动拼入正面提示词";
    prompt.addEventListener("input", () => setPrompt(feature.name, prompt.value));
    prompt.addEventListener("change", () => setPrompt(feature.name, prompt.value));
    r.append(title, label("启用", toggle), slider, label("强度", number), prompt);
    return r;
  }
  function generationControlConnected() {
    if (!node?.graph) return false;
    const slot = node.inputs?.findIndex(input => input.name === "generation_control") ?? -1;
    if (slot < 0) return false;
    try {
      return node.getInputNode?.(slot)?.comfyClass === "MossGenerationControl";
    } catch {
      return false;
    }
  }

  function render() {
    if (generationControlConnected()) {
      heading.textContent = "本次生图使用的特征（由「生成控制」统一管理）";
      status.textContent = "启用开关与权重已统一移至「生成控制」节点";
      rows.replaceChildren();
      area.open = false;
      return;
    }
    if (!info) {
      rows.replaceChildren();
      heading.textContent = "本次生图使用的特征";
      return;
    }
    heading.textContent = "本次生图使用的特征 · " + info.features.length + " 组";
    status.textContent = "调节只影响本次生图";
    status.title = info.tokens.toLocaleString() + " tokens · " +
      (info.kv_bytes / 1024 ** 2).toFixed(1) + " MiB K/V";
    const modes = quickModes(info.features, values => {
      const state = dict(loadJson(backing.value, {}));
      state[info.name] = values;
      backing.value = JSON.stringify(state);
      backing.callback?.(backing.value);
      node.graph?.change?.();
      node.setDirtyCanvas(true, true);
      render();
    }, message => status.textContent = message);
    rows.replaceChildren(modes, ...info.features.map(row), button("恢复默认强度", restoreDefaults));
  }
  async function get(name) {
    const query = name ? "?" + new URLSearchParams({ preset: name }) : "";
    const response = await api.fetchApi("/moss_character/preset_details" + query);
    if (response.status === 404) return response.json();
    if (!response.ok) throw new Error("无法读取预设信息。");
    return response.json();
  }
  async function request(selectSaved = false) {
    const version = ++requestVersion;
    const selection = picker.value;
    status.textContent = "正在读取预设…";
    try {
      const data = await get(selection === NEW ? "" : selection);
      if (version !== requestVersion) return;
      if (Array.isArray(data.options)) picker.options.values = data.options;
      const candidate = savedName();
      useNew.hidden = selection !== NEW || !data.options.includes(candidate);
      if (selectSaved && !useNew.hidden) {
        picker.value = candidate;
        picker.callback?.(candidate);
        node.graph?.change?.();
        node.setDirtyCanvas(true, true);
        return;
      }
      info = data.preset;
      promptMap = info ? storedPrompts(info.name, info.prompts) : {};
      if (!info) status.textContent = data.error || "创建或选择角色后，即可调整特征强度。";
      render();
      if (pendingScopePreset === selection && picker.value === selection && info?.name === selection) {
        pendingScopePreset = undefined;
        const removed = pruneUnavailableScope(node, info.features.map(feature => feature.name));
        if (removed.length) {
          const message = "已移除当前预设缺少的作用域图层 " + removed.join("、");
          status.textContent = message;
          node.__mossPresetNotice?.(message);
        }
      }
    } catch (error) {
      if (version !== requestVersion) return;
      info = null;
      render();
      status.textContent = error.message;
      useNew.hidden = true;
    }
  }
  function sync(prune = false) {
    if (lastSelection === picker.value) return;
    lastSelection = picker.value;
    pendingScopePreset = prune && picker.value !== NEW ? picker.value : undefined;
    info = null;
    render();
    request();
  }
  sync();
  const onSelect = picker.callback;
  picker.callback = function (...args) {
    const result = onSelect?.apply(this, args);
    node.__mossToolbarSync?.();
    sync(!node.__mossRestoringPreset);
    return result;
  };
  const onExecuted = node.onExecuted;
  node.onExecuted = function (...args) {
    const result = onExecuted?.apply(this, args);
    request();
    return result;
  };
  // A run can fail after the preset was already written to disk (for example a stale
  // feature group in feature_controls). onExecuted never fires then, so refresh on the
  // execution error too and keep the freshly saved preset selectable.
  const onExecutionError = event => {
    const id = event?.detail?.node_id;
    if (id !== undefined && String(id) !== String(node.id)) return;
    request();
  };
  api.addEventListener("execution_error", onExecutionError);
  const onRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    api.removeEventListener("execution_error", onExecutionError);
    return onRemoved?.apply(this, args);
  };
  const onConnectionsChange = node.onConnectionsChange;
  node.onConnectionsChange = function (...args) {
    const result = onConnectionsChange?.apply(this, args);
    setTimeout(() => render(), 0);
    return result;
  };
  const onConfigure = node.onConfigure;
  node.onConfigure = function (...args) {
    const result = onConfigure?.apply(this, args);
    setTimeout(() => render(), 50);
    return result;
  };
  node.__mossRefreshFeaturePanel = () => { sync(); return request(); };
  return { element: area, sync };
}

// Toolbar above the feature panel: 预设 / 新建名称 + 适配器 / 选择预设 + 开始预热.
export function presetToolbar(node, { button, el, label }) {
  const widget = name => node.widgets?.find(item => item.name === name);
  const picker = widget("preset");
  const newName = widget("new_name");
  const adapter = widget("adapter");
  const warmup = widget("warmup");
  const mode = widget("project_mode");
  const promptWidget = widget("prompt");
  const legacyVram = widget("preset_vram_mode");
  const rtx50Widget = widget("rtx50_accel");
  const area = el("div", "mcr-toolbar");
  if (!picker || !newName || !adapter) return { element: area, sync() {} };
  for (const item of [picker, newName, adapter, warmup, mode, promptWidget, legacyVram, rtx50Widget]) hideBackingWidget(item);

  const change = () => {
    node.graph?.change?.();
    node.setDirtyCanvas(true, true);
  };
  const first = el("div", "mcr-toolbar-row");
  const managedBadge = el("div", "mcr-managed-badge", "预设配置：已由「MOSS 预设管理」统一接管");
  managedBadge.hidden = true;
  const modeRow = el("div", "mcr-toolbar-row mcr-mode-row");
  modeRow.append(el("span", "mcr-toolbar-label", "模式"));
  const modeSimple = button("简易模式", () => setMode(SIMPLE_MODE));
  const modeExperimental = button("实验模式", () => setMode(EXPERIMENTAL_MODE));
  modeSimple.classList.add("mcr-mode-btn");
  modeExperimental.classList.add("mcr-mode-btn");
  const rtx50Btn = button("50系加速优化：关", () => {
    const w = widget("rtx50_accel");
    if (!w) {
      status.textContent = "请先重启一次 ComfyUI 以加载「50系加速优化」新参数。";
      return;
    }
    w.value = !Boolean(w.value);
    try { w.callback?.(w.value); } catch {}
    change();
    sync();
    status.textContent = w.value
      ? "已开启「50系加速优化」（Blackwell Tensor Core + SageAttention 2 自动接管）。"
      : "已关闭「50系加速优化」。";
  });
  rtx50Btn.classList.add("mcr-mode-btn");
  rtx50Btn.title = "RTX 50 系 Blackwell Tensor Core + SageAttention 2 加速（未装 sageattention 时自动安全回退）";
  modeRow.append(modeSimple, modeExperimental, rtx50Btn);

  const promptBox = el("div", "mcr-prompt-box");
  const promptHeader = el("div", "mcr-prompt-header");
  const promptTitle = el("span", "mcr-toolbar-label", "生图提示词");
  const promptLinkedHint = el("span", "mcr-prompt-linked", "已接入外部文本节点");
  promptLinkedHint.hidden = true;
  const detachPromptBtn = button("拉出文本节点", () => {
    const created = extractPromptToTextNode(node);
    if (!created) status.textContent = "无法创建独立文本节点（未找到 PrimitiveStringMultiline）。";
    sync();
  });
  detachPromptBtn.classList.add("mcr-prompt-detach");
  detachPromptBtn.title = "将正向提示词拆出为独立多行文本节点并自动连线，也可直接从左侧「正向提示词」端口拖线";
  const reattachPromptBtn = button("收回节点内", () => {
    reattachPromptInline(node);
    sync();
  });
  reattachPromptBtn.classList.add("mcr-prompt-detach");
  reattachPromptBtn.hidden = true;
  reattachPromptBtn.title = "断开外部连线并将文本收回此节点内编辑";
  const promptHeaderActions = el("span", "mcr-prompt-actions");
  promptHeaderActions.append(promptLinkedHint, detachPromptBtn, reattachPromptBtn);
  promptHeader.append(promptTitle, promptHeaderActions);
  const promptInput = el("textarea", "mcr-prompt-input");
  promptInput.rows = 4;
  promptInput.placeholder = "描述你想生成的画面、服装、动作、场景与光影…";
  promptInput.setAttribute("aria-label", "生图提示词");
  if (promptWidget) {
    promptInput.value = promptWidget.value ?? "";
    promptInput.addEventListener("input", () => {
      promptWidget.value = promptInput.value;
      promptWidget.callback?.(promptWidget.value);
      change();
    });
  }
  promptInput.addEventListener("keydown", event => event.stopPropagation());
  promptBox.append(promptHeader, promptInput);
  promptBox.hidden = !promptWidget;

  const presetSelect = el("select", "mcr-toolbar-select");
  presetSelect.setAttribute("aria-label", "预设");
  const adapterSelect = el("select", "mcr-toolbar-select");
  adapterSelect.setAttribute("aria-label", "SnapRef 适配器");
  const status = el("span", "mcr-toolbar-status");
  status.setAttribute("role", "status");
  node.__mossPresetNotice = message => { status.textContent = message; };

  function fill(select, values, current) {
    const options = Array.from(values ?? []);
    if (current && !options.includes(current)) options.push(current);
    select.replaceChildren(...options.map(item => {
      const option = el("option", "", item.replace(/\.safetensors$/i, ""));
      option.value = item;
      return option;
    }));
    if (current !== undefined) select.value = current;
  }
  function setMode(value) {
    if (!mode || mode.value === value) return;
    mode.value = value;
    try { mode.callback?.(value); } catch (error) { console.error("[Moss] project_mode callback", error); }
    change();
    sync();
  }
  function sync() {
    const current = picker.value;
    const names = (picker.options?.values ?? []).filter(item => item !== NEW);
    if (current && current !== NEW && !names.includes(current)) names.push(current);
    const presetManaged = isInputConnected(node, "preset_config", "MossPresetManager");
    const gcConnected = isInputConnected(node, "generation_control", "MossGenerationControl");
    const promptExternallyLinked = isInputConnected(node, "prompt");
    rename.disabled = details.disabled = warm.disabled = current === NEW;
    describe.disabled = current === NEW;
    const repaintNode = node.properties?.moss_region === "repaint";
    const simple = isSimple(node);
    first.style.display = presetManaged ? "none" : "";
    managedBadge.hidden = !presetManaged;
    rename.style.display = presetManaged ? "none" : "";
    details.style.display = presetManaged ? "none" : "";
    warm.style.display = (simple || repaintNode || current === NEW || presetManaged) ? "none" : "";
    describe.style.display = (repaintNode || presetManaged) ? "none" : "";
    const refSlotIdx = node.inputs?.findIndex(input => input.name === "reference") ?? -1;
    let hasRefCards = Boolean(safeGetInputNode(refSlotIdx));
    if (!hasRefCards && node?.graph?._nodes) {
      try { hasRefCards = node.graph._nodes.some(n => n?.comfyClass === "MossReferenceCards"); } catch { hasRefCards = false; }
    }
    create.style.display = (repaintNode || hasRefCards) ? "none" : "";
    actions.style.display = (presetManaged && (repaintNode || hasRefCards)) ? "none" : "";
    modeRow.style.display = repaintNode ? "none" : "";
    warm.textContent = "添加特征到当前预设";
    modeSimple.classList.toggle("is-active", simple);
    modeExperimental.classList.toggle("is-active", !simple);
    modeSimple.setAttribute("aria-pressed", simple ? "true" : "false");
    modeExperimental.setAttribute("aria-pressed", simple ? "false" : "true");
    const rtx50W = widget("rtx50_accel");
    const rtx50On = Boolean(rtx50W?.value);
    rtx50Btn.textContent = rtx50On ? "50系加速：开" : "50系加速：关";
    rtx50Btn.classList.toggle("is-active", rtx50On);
    rtx50Btn.setAttribute("aria-pressed", rtx50On ? "true" : "false");

    if (promptWidget) {
      promptLinkedHint.hidden = !promptExternallyLinked;
      detachPromptBtn.hidden = promptExternallyLinked;
      reattachPromptBtn.hidden = !promptExternallyLinked;
      promptInput.hidden = promptExternallyLinked;
      promptInput.disabled = promptExternallyLinked;
      if (!promptExternallyLinked && document.activeElement !== promptInput && promptInput.value !== (promptWidget.value ?? "")) {
        promptInput.value = promptWidget.value ?? "";
      }
    }

    for (const name of SIMPLE_HIDDEN_WIDGETS) {
      const item = widget(name);
      if (!item) continue;
      const hideByUpstream =
        (name === "semantic_weight_mode" && gcConnected) ||
        (name === "save_to_character_dir" && presetManaged);
      setWidgetHidden(item, simple || hideByUpstream);
    }

    fill(presetSelect, names, names.includes(current) ? current : undefined);
    if (current === NEW) {
      const option = el("option", "", `新建：${(newName.value || "未命名").trim()}`);
      option.value = NEW;
      presetSelect.append(option);
      presetSelect.value = NEW;
    }
    fill(adapterSelect, adapter.options?.values, adapter.value);
  }

  presetSelect.addEventListener("change", () => {
    if (presetSelect.value === NEW) return;
    picker.value = presetSelect.value;
    picker.callback?.(picker.value);
    change();
  });
  adapterSelect.addEventListener("change", () => {
    adapter.value = adapterSelect.value;
    adapter.callback?.(adapter.value);
    change();
  });

  function hasPresetManagerInGraph() {
    if (isInputConnected(node, "preset_config", "MossPresetManager")) return true;
    try {
      const nodes = node?.graph?._nodes || [];
      return nodes.some(n => n?.comfyClass === "MossPresetManager" || n?.type === "MossPresetManager");
    } catch {
      return false;
    }
  }

  function refreshPresetManagers(preferredConfig = "") {
    try {
      const nodes = node?.graph?._nodes || [];
      for (const n of nodes) {
        if (n?.comfyClass === "MossPresetManager") {
          n.__mossPresetManager?.reload?.(preferredConfig);
        }
      }
    } catch { /* ignore */ }
  }

  let activeCreateReporter = null;
  let waitingCreateFinish = false;
  function reportCreateProgress(state, percent, text) {
    if (text) status.textContent = text;
    try { activeCreateReporter?.({ state, percent, text }); } catch { /* ignore */ }
  }

  // The save action extracts reference features without running generation.
  function openCreate(onProgress) {
    if (typeof onProgress === "function") activeCreateReporter = onProgress;
    const dialog = el("dialog", "mcr-dialog");
    const header = el("header");
    header.append(el("strong", "", "新建角色 / 特征分组"), button("关闭", () => dialog.close()));
    const body = el("div", "mcr-create-body");
    const name = el("input", "mcr-toolbar-text");
    name.type = "text";
    name.placeholder = "角色名（同时作为特征库分组名）";
    name.value = picker.value === NEW ? (newName.value || "").trim() : "";
    const adapterPick = el("select", "mcr-toolbar-select");
    fill(adapterPick, adapter.options?.values, adapter.value);
    const nameRow = el("label", "mcr-field", "角色名");
    nameRow.append(name);
    const adapterRow = el("label", "mcr-field", "SnapRef 适配器");
    adapterRow.append(adapterPick);
    const saveToLibrary = hasPresetManagerInGraph();
    const notice = el("p", "", saveToLibrary
      ? "提取参考图特征并直接保存到特征库：自动创建同名分组，特征按「组名+特征名」命名并刷新预设管理。"
      : isSimple(node)
      ? "将启用的参考图提取为一个角色预设。保存后填写提示词即可生成角色。"
      : "提取已启用参考图中的特征并保存预设。之后可在已有预设上添加新特征，再绘制作用域并生图。");
    const advanced = el("details");
    advanced.append(el("summary", "", "高级设置"), adapterRow);
    body.append(nameRow, advanced, notice);
    const actions = el("div", "mcr-dialog-actions");
    actions.append(button("提取并保存角色", () => {
      const value = name.value.trim().replace(/\.safetensors$/i, "");
      if (!value || (!saveToLibrary && picker.options?.values?.includes(value + ".safetensors"))) {
        notice.textContent = value ? "角色已存在，请换一个名字。" : "请先填角色名。";
        name.focus();
        return;
      }
      newName.value = value;
      newName.callback?.(value);
      adapter.value = adapterPick.value;
      adapter.callback?.(adapterPick.value);
      picker.value = NEW;
      picker.callback?.(NEW);
      change();
      sync();
      dialog.close();
      queueWarmup("generate", saveToLibrary ? value : "");
    }, "mcr-warmup"));
    dialog.append(header, body, actions);
    dialog.addEventListener("close", () => dialog.remove(), { once: true });
    dialog.addEventListener("keydown", event => event.stopPropagation());
    document.body.append(dialog);
    dialog.showModal();
    name.focus();
  }

  function refreshOptions() {
    return api.fetchApi("/moss_character/preset_details")
      .then(response => response.ok ? response.json() : null)
      .then(data => {
        if (data?.options) picker.options.values = data.options;
        sync();
      })
      .catch(() => {});
  }

  function safeGetInputNode(slot) {
    if (!node?.graph || slot < 0) return null;
    try {
      return node.getInputNode?.(slot) ?? null;
    } catch {
      return null;
    }
  }

  function modalConfirm(titleText, messageText, confirmText = "确认") {
    return new Promise(resolve => {
      const dialog = el("dialog", "mcr-dialog");
      dialog.addEventListener("keydown", event => event.stopPropagation());
      dialog.append(
        el("h3", "", titleText),
        el("p", "mcr-dialog-note", messageText),
      );
      const actions = el("div", "mcr-dialog-actions");
      const cancelBtn = button("取消", () => finish(false));
      const okBtn = button(confirmText, () => finish(true), "mcr-primary");
      let settled = false;
      function finish(val) {
        if (settled) return;
        settled = true;
        dialog.close();
        resolve(val);
      }
      dialog.addEventListener("close", () => {
        if (!settled) { settled = true; resolve(false); }
        dialog.remove();
      }, { once: true });
      actions.append(cancelBtn, okBtn);
      dialog.append(actions);
      document.body.append(dialog);
      dialog.showModal();
    });
  }

  function modalPrompt(titleText, messageText, initialValue = "", confirmText = "确认") {
    return new Promise(resolve => {
      const dialog = el("dialog", "mcr-dialog");
      dialog.addEventListener("keydown", event => event.stopPropagation());
      dialog.append(
        el("h3", "", titleText),
        el("p", "mcr-dialog-note", messageText),
      );
      const input = document.createElement("input");
      input.type = "text";
      input.className = "mcr-name-input";
      input.value = String(initialValue || "");
      input.style.width = "100%";
      input.style.marginBottom = "10px";
      const actions = el("div", "mcr-dialog-actions");
      const cancelBtn = button("取消", () => finish(null));
      const okBtn = button(confirmText, () => finish(input.value.trim()), "mcr-primary");
      let settled = false;
      function finish(val) {
        if (settled) return;
        settled = true;
        dialog.close();
        resolve(val);
      }
      input.addEventListener("keydown", event => {
        if (event.key === "Enter") { event.preventDefault(); finish(input.value.trim()); }
      });
      dialog.addEventListener("close", () => {
        if (!settled) { settled = true; resolve(null); }
        dialog.remove();
      }, { once: true });
      actions.append(cancelBtn, okBtn);
      dialog.append(input, actions);
      document.body.append(dialog);
      dialog.showModal();
      input.focus();
      input.select();
    });
  }

  async function checkBudget() {
    const index = node.inputs?.findIndex(input => input.name === "reference");
    const ref = safeGetInputNode(index ?? -1);
    const raw = ref?.widgets?.find(w => w.name === "reference_cards")?.value;
    // Connected tensors are only available during actual graph execution.
    if (!ref) throw new Error("请先连接「MOSS 参考图」，添加图片和要提取的特征。");
    if (!raw || ref.inputs?.some(input => input.link != null)) return true;
    const response = await api.fetchApi("/moss_character/reference_budget", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cards: raw, subject_only: isSimple(node) })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "参考图检查失败。");
    const limit = widget("token_per_image");
    if (!limit || data.required <= limit.value) return true;
    const suggested = Math.ceil(data.required / 32) * 32;
    if (suggested > 8192) throw new Error("选区过大，请缩小遮罩。");
    const ok = await modalConfirm(
      "提高单图 Token 上限",
      `单图最多需要 ${data.required} tokens。将上限从 ${limit.value} 提高到 ${suggested} 后继续吗？这可能增加显存占用。`,
      "提高并继续"
    );
    if (!ok) return false;
    setWidget("token_per_image", suggested);
    return true;
  }

  let submitting = false;
  async function queueWarmup(kind, saveCharName = "") {
    if (submitting) {
      reportCreateProgress("running", 25, "已有创建角色任务正在提交，请稍候…");
      return;
    }
    if (!warmup) {
      reportCreateProgress("error", 100, "创建失败：未找到生图节点的 warmup 控件。");
      return;
    }
    const creating = kind === "generate";
    if (!creating) {
      const ok = await modalConfirm(
        "追加参考特征",
        `将参考图的新特征添加到「${picker.value}」？已有特征会保留，相同来源的权重会更新。`,
        "确认追加"
      );
      if (!ok) return;
    }
    submitting = true;
    waitingCreateFinish = creating;
    const selected = picker.value;
    const requestedName = newName.value;
    const saveCharWidget = widget("save_character");
    reportCreateProgress("running", 12, "正在检查参考图并自动分配 Token 预算…");
    try {
      if (!saveCharName) {
        if (!await checkBudget() || selected !== picker.value || requestedName !== newName.value) {
          waitingCreateFinish = false;
          reportCreateProgress("error", 100, "已取消保存。");
          return;
        }
      }
      reportCreateProgress(
        "running",
        28,
        saveCharName
          ? `正在提交角色「${saveCharName}」提取任务…`
          : "正在提交保存任务…"
      );
      if (saveCharWidget) {
        saveCharWidget.value = saveCharName || "";
        saveCharWidget.callback?.(saveCharWidget.value);
      }
      warmup.value = true;
      const queued = await app.queuePrompt(0, 1, {queueNodeIds: [String(node.id)]});
      if (queued === false) throw new Error("请检查工作流连线和必填参数。");
      if (waitingCreateFinish) {
        reportCreateProgress(
          "running",
          42,
          saveCharName
            ? `正在提取角色「${saveCharName}」特征并写入特征库，请稍候…`
            : "已提交，请等待角色保存完成…"
        );
      }
    } catch (error) {
      waitingCreateFinish = false;
      reportCreateProgress("error", 100, "创建失败：" + (error?.message || String(error)));
    } finally {
      warmup.value = false;
      if (saveCharWidget) {
        saveCharWidget.value = "";
        saveCharWidget.callback?.("");
      }
      submitting = false;
    }
  }

  const executed = node.onExecuted;
  node.onExecuted = function (output, ...rest) {
    const result = executed?.call(this, output, ...rest);
    const scopeGains = output?.moss_scope_strengths?.[0];
    const scopedNames = output?.moss_scoped_features ?? [];
    const scopeSummary = scopeGains
      ? `生效作用域 · ${scopedNames.length ? scopedNames.map(name =>
          `${name} ${Number(scopeGains[name]).toFixed(2)}`).join(" · ") : "无"}`
      : "";
    if (scopeSummary) status.textContent = scopeSummary;
    const report = output?.moss_semantic_weights?.[0];
    if (report) {
      status.textContent = (scopeSummary ? scopeSummary + " ｜ " : "") + "智能权重 · " + Object.entries(report)
        .map(([name, item]) => `${name} ${item.weight.toFixed(2)}（${item.reason}）`).join(" · ");
    }
    const autofix = output?.moss_scope_autofixed?.[0];
    if (autofix?.features?.length) {
      const backing = widget("preset_strengths");
      if (backing) {
        const settings = loadJson(backing.value, {});
        const presetName = autofix.preset || picker.value;
        if (settings && typeof settings === "object" && !Array.isArray(settings)) {
          const values = settings[presetName] && typeof settings[presetName] === "object"
            && !Array.isArray(settings[presetName]) ? settings[presetName] : {};
          let changed = false;
          for (const name of autofix.features) {
            if (values[name] === 0) {
              values[name] = 1;
              changed = true;
            }
          }
          if (changed) {
            settings[presetName] = values;
            backing.value = JSON.stringify(settings);
            backing.callback?.(backing.value);
            change();
          }
        }
      }
    }
    const lockedPixels = output?.moss_pose_locked_pixels?.[0];
    if (lockedPixels > 0) {
      const message = `保留动作保护区 ${Number(lockedPixels).toLocaleString()} 像素`;
      status.textContent = (status.textContent ? status.textContent + " ｜ " : "") + message;
    }
    const notice = output?.moss_scope_notice?.[0];
    if (notice) status.textContent = (status.textContent ? status.textContent + " · " : "") + notice;
    const savedChar = output?.moss_saved_character?.[0];
    const savedCfg = output?.moss_saved_config?.[0];
    if (savedChar) {
      waitingCreateFinish = false;
      const featCount = output?.moss_saved_features?.[0];
      const quantNote = output?.moss_auto_quantized?.[0];
      const msg = `✓ 已创建角色「${savedChar}」并同步到特征库（分组：${savedChar}${featCount ? ` · ${featCount} 项特征` : ""}${quantNote ? ` · ${quantNote}` : ""}）`;
      reportCreateProgress("done", 100, msg);
      refreshPresetManagers(savedCfg || "");
    }
    const target = output?.moss_saved?.[0];
    if (target) {
      waitingCreateFinish = false;
      reportCreateProgress("done", 100, `✓ 已保存预设 ${target}`);
      if (picker.value === NEW && newName.value.trim() + ".safetensors" === target) {
        picker.value = target;
        picker.callback?.(target);
        change();
      }
      refreshOptions();
      verifyPreset(target, output?.moss_appearance_notice?.[0]);
    }
    const appearance = output?.moss_appearance_prompt?.[0];
    if (appearance) status.textContent = "本次骨架外观提示词 " + appearance;
    const cache = output?.moss_kv_cache?.[0];
    if (cache?.mode === "逐层加载（低显存）") {
      const message = `预设逐层加载 · 每层 K/V ${(cache.layer_bytes / 1024 ** 2).toFixed(1)} MiB`;
      status.textContent = (status.textContent ? status.textContent + " ｜ " : "") + message;
    }
    return result;
  };
  const errorHandler = event => {
    const detail = event?.detail || {};
    if (String(detail.node_id) === String(node.id) || waitingCreateFinish) {
      const msg = "处理失败：" + (detail.exception_message || "执行发生错误");
      waitingCreateFinish = false;
      reportCreateProgress("error", 100, msg);
    }
  };
  const progressHandler = event => {
    if (!waitingCreateFinish) return;
    const detail = event?.detail || {};
    const max = Number(detail.max) || 0;
    const val = Number(detail.value) || 0;
    if (max > 0) {
      const pct = Math.max(42, Math.min(95, 42 + Math.round((val / max) * 53)));
      reportCreateProgress("running", pct, `正在提取角色特征并写入特征库（${val}/${max}）…`);
    }
  };
  api.addEventListener("execution_error", errorHandler);
  api.addEventListener("progress", progressHandler);
  const removed = node.onRemoved;
  node.onRemoved = function (...args) {
    api.removeEventListener("execution_error", errorHandler);
    api.removeEventListener("progress", progressHandler);
    return removed?.apply(this, args);
  };

  // Confirm the preset actually holds the baked features, not just that the file exists.
  function verifyPreset(name, appearanceNotice) {
    const query = "?" + new URLSearchParams({ preset: name });
    api.fetchApi("/moss_character/preset_details" + query)
      .then(response => response.ok ? response.json() : null)
      .then(data => {
        const preset = data?.preset;
        if (!preset) { status.textContent = `✗ ${name} 里没有可用的特征数据。`; return; }
        status.textContent = `✓ ${name}：${preset.features.length} 组特征，${preset.tokens.toLocaleString()} tokens，` +
          `${(preset.kv_bytes / 1024 ** 2).toFixed(1)} MiB K/V`;
        if (appearanceNotice) status.textContent += " ｜ " + appearanceNotice;
        else if (Object.keys(preset.prompts || {}).length) status.textContent += " ｜ 已保存外观提示词";
      })
      .catch(() => {});
  }

  async function renameRole() {
    const preset = picker.value;
    if (preset === NEW) return;
    const name = await modalPrompt(
      "重命名角色预设",
      "输入新角色名（其他工作流需要重新选择该角色）：",
      preset.slice(0, -12),
      "确认改名"
    );
    if (!name || name + ".safetensors" === preset) return;
    try {
      const response = await api.fetchApi("/moss_character/rename_preset", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset, name })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error);
      moveCover(preset, data.name);
      const backing = widget("preset_strengths");
      const settings = loadJson(backing.value, {});
      if (settings?.[preset]) {
        settings[data.name] = settings[preset];
        delete settings[preset];
        backing.value = JSON.stringify(settings);
      }
      if (promptsBacking) {
        const promptState = dict(loadJson(promptsBacking.value, {}));
        if (promptState[preset]) {
          promptState[data.name] = promptState[preset];
          delete promptState[preset];
          promptsBacking.value = JSON.stringify(promptState);
          promptsBacking.callback?.(promptsBacking.value);
        }
      }
      if (picker.value === preset) {
        picker.value = data.name;
        picker.callback?.(data.name);
      }
      change();
      await refreshOptions();
      status.textContent = "已改名为 " + name;
    } catch (error) { status.textContent = error.message; }
  }

  async function removePreset() {
    const name = picker.value;
    if (!name || name === NEW) { status.textContent = "请先在「预设」里选中要删除的文件。"; return; }
    if (!(await modalConfirm("删除旧版预设", `确认永久删除预设 ${name}？文件会被永久移除。`, "确认删除"))) return;
    status.textContent = "正在删除…";
    api.fetchApi("/moss_character/delete_preset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset: name }),
    })
      .then(async response => {
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.error || "删除失败。");
        if (data.options) picker.options.values = data.options;
        if (backing) {
          const settings = dict(loadJson(backing.value, {}));
          if (settings[name] !== undefined) {
            delete settings[name];
            backing.value = JSON.stringify(settings);
            backing.callback?.(backing.value);
          }
        }
        if (promptsBacking) {
          const promptState = dict(loadJson(promptsBacking.value, {}));
          if (promptState[name] !== undefined) {
            delete promptState[name];
            promptsBacking.value = JSON.stringify(promptState);
            promptsBacking.callback?.(promptsBacking.value);
          }
        }
        moveCover(name, null);
        picker.value = NEW;
        picker.callback?.(NEW);
        change();
        sync();
        status.textContent = `已删除 ${data.deleted ?? name}。`;
      })
      .catch(error => { status.textContent = error.message; });
  }

  function setWidget(name, value) {
    const item = widget(name);
    if (!item) return;
    item.value = value;
    item.callback?.(value);
    change();
  }

  const deviceRow = el("div", "mcr-device-row");
  const deviceText = el("span", "mcr-device-text", "正在检查设备…");
  let deviceInfo = null;
  const applyDevice = button("应用推荐", () => {
    if (!deviceInfo) { status.textContent = "还没有读到设备信息。"; return; }
    const r = deviceInfo.recommended;
    setWidget("token_per_image", r.token_per_image);
    setWidget("width", r.width);
    setWidget("height", r.height);
    setWidget("steps", r.steps);
    if (r.memory_mode) setWidget("memory_mode", r.memory_mode);
    status.textContent = `已应用推荐：Token/张 ${r.token_per_image}，${r.width}×${r.height}，${r.steps} 步`;
    sync();
  }, "mcr-mini-btn");
  function loadDevice() {
    api.fetchApi("/moss_character/device")
      .then(response => response.ok ? response.json() : Promise.reject(new Error("无法读取设备信息。")))
      .then(data => {
        deviceInfo = data;
        const r = data.recommended;
        const vram = data.vram_total_gb ? `显存 ${data.vram_total_gb} GB` : "显存未知";
        deviceText.textContent = `${data.gpu ?? "未检测到 GPU"} · ${vram} · 推荐 Token/张 ${r.token_per_image}，${r.width}×${r.height}，${r.steps} 步`;
      })
      .catch(error => { deviceText.textContent = error.message; });
  }

  function openDetails() {
    const name = picker.value;
    if (!name || name === NEW) { status.textContent = "先选中一个已有预设，再看详情。"; return; }
    api.fetchApi("/moss_character/preset_details?" + new URLSearchParams({ preset: name }))
      .then(response => response.ok ? response.json() : Promise.reject(new Error("无法读取预设。")))
      .then(data => {
        const preset = data?.preset;
        const dialog = el("dialog", "mcr-dialog mcr-detail-dialog");
        const header = el("header");
        header.append(el("strong", "", "预设详情"), button("关闭", () => dialog.close()));
        const body = el("div", "mcr-detail-body");
        if (!preset) {
          body.append(el("p", "", "这个预设里没有特征数据。"));
        } else {
          body.append(el("p", "mcr-detail-line", `文件：${name}`));
          if (preset.checkpoint_name)
            body.append(el("p", "mcr-detail-line", `底模：${preset.checkpoint_name}`));
          if (preset.adapter_name)
            body.append(el("p", "mcr-detail-line", `适配器：${preset.adapter_name}`));
          body.append(el("p", "mcr-detail-line",
            `特征 ${preset.features.length} 组 · ${preset.tokens.toLocaleString()} tokens · ${(preset.kv_bytes / 1024 ** 2).toFixed(1)} MiB K/V`));
          for (const feature of preset.features) {
            body.append(el("p", "mcr-detail-line", `· ${feature.name}：强度 1（${feature.sources} 个来源）`));
            if (preset.prompts?.[feature.name])
              body.append(el("p", "mcr-detail-line", preset.prompts[feature.name]));
          }
        }
        const actions = el("div", "mcr-dialog-actions");
        actions.append(button("重命名", () => { dialog.close(); renameRole(); }), button("删除预设", () => { dialog.close(); removePreset(); }, "mcr-danger"));
        dialog.append(header, body, actions);
        dialog.addEventListener("close", () => dialog.remove(), { once: true });
        dialog.addEventListener("keydown", event => event.stopPropagation());
        document.body.append(dialog);
        dialog.showModal();
      })
      .catch(error => { status.textContent = error.message; });
  }

  first.append(el("span", "mcr-toolbar-label", "当前角色"), presetSelect);
  const create = button("创建角色", () => { if (!submitting) openCreate(); }, "mcr-primary");
  const rename = button("重命名", renameRole);
  const details = button("详情", openDetails);
  const warm = button("追加参考特征", () => queueWarmup("warm"), "mcr-warmup mcr-toolbar-wide");
  const describe = button("从参考图补写外观", async () => {
    const slot = node.inputs.findIndex(input => input.name === "reference");
    const ref = safeGetInputNode(slot);
    const cards = ref?.widgets?.find(item => item.name === "reference_cards")?.value;
    if (!cards || cards === "[]") {
      status.textContent = "请先添加当前预设的原始参考文件。";
      return;
    }
    const preset = picker.value;
    describe.disabled = true;
    status.textContent = "正在从参考图识别外观…";
    try {
      const response = await api.fetchApi("/moss_character/reference_appearance", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset, cards, subject_only: isSimple(node) }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "无法识别参考外观。");
      if (picker.value === preset) {
        status.textContent = data.added.length ? "已保存外观提示词 · " + data.added.join("、") : "该预设已有外观提示词。";
        void node.__mossRefreshFeaturePanel?.();
      }
    } catch (error) {
      if (picker.value === preset) status.textContent = error.message;
    } finally {
      describe.disabled = picker.value === NEW;
    }
  }, "mcr-toolbar-wide");
  const actions = el("div", "mcr-toolbar-row mcr-toolbar-three");
  actions.append(create, rename, details);
  deviceRow.append(deviceText, applyDevice);
  const settings = el("details", "mcr-advanced");
  settings.append(el("summary", "", "设备推荐与适配器"), deviceRow, adapterSelect);
  area.append(modeRow, managedBadge, first, promptBox, actions, aspectModes((w,h) => {
    setWidget("width", w);
    setWidget("height", h);
  }), warm, describe, status, settings);
  node.__mossToolbarSync = sync;
  node.__mossOpenCreate = (onProgress) => {
    if (submitting) {
      if (typeof onProgress === "function") onProgress({ state: "running", percent: 30, text: "已有创建角色任务正在运行，请稍候…" });
      return;
    }
    openCreate(onProgress);
  };
  loadDevice();
  sync();
  return { element: area, sync };
}

function domEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function domButton(text, onClick, className) {
  const node = domEl("button", className);
  node.type = "button";
  node.textContent = text;
  node.addEventListener("click", onClick);
  return node;
}

function domLabel(text, input) {
  const label = domEl("label", "mcr-check");
  label.append(input, domEl("span", "", text));
  return label;
}

function loadJson(raw, fallback) {
  try {
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

app.registerExtension({
  name: "Moss.ReactComfy.PresetControls",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== "MossCharacterPresetImage") return;
    const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      const node = this;
      if (node.__mossPresetControlsMounted) return result;
      node.__mossPresetControlsMounted = true;

      const toolbarWidget = node.addDOMWidget("moss_preset_toolbar", "MossPresetToolbar", domEl("div", "mcr-panel"), {
        serialize: false,
        getMinHeight: () => 350,
      });
      if (toolbarWidget.element instanceof HTMLElement) {
        toolbarWidget.element.append(presetToolbar(node, { button: domButton, el: domEl, label: domLabel }).element);
      }

      const featureWidget = node.addDOMWidget("moss_feature_panel", "MossFeaturePanel", domEl("div", "mcr-panel"), {
        serialize: false,
        getMinHeight: () => {
          const gcConnected = isInputConnected(node, "generation_control", "MossGenerationControl");
          const repaintNode = node.properties?.moss_region === "repaint";
          if (gcConnected || repaintNode) return 0;
          return isSimple(node) ? 44 : 220;
        },
      });
      let featurePanel;
      if (featureWidget.element instanceof HTMLElement) {
        featurePanel = presetControls(node, { button: domButton, el: domEl, label: domLabel, loadJson }).element;
        featureWidget.element.append(featurePanel);
      }
      const simpleHelp = domEl("p", "", "简易模式：选好预设后直接填写上方生图提示词即可出图；需要精细调节采样/多特征参数时切换到「实验模式」。");
      featureWidget.element?.append(simpleHelp);
      const mode = node.widgets.find(widget => widget.name === "project_mode");
      function renderMode() {
        const simple = isSimple(node);
        const repaintNode = node.properties?.moss_region === "repaint";
        const gcConnected = isInputConnected(node, "generation_control", "MossGenerationControl");
        if (featurePanel) featurePanel.style.display = (simple || repaintNode || gcConnected) ? "none" : "";
        simpleHelp.hidden = !simple || repaintNode || gcConnected;
        if (featureWidget.element instanceof HTMLElement) {
          featureWidget.element.style.display = (repaintNode || gcConnected) ? "none" : "";
        }
        const refIndex = node.inputs?.findIndex(input => input.name === "reference") ?? -1;
        if (node.graph && refIndex >= 0) {
          try { node.getInputNode(refIndex)?.__mossRenderCards?.(); } catch {}
        }
        node.__mossToolbarSync?.();
        node.setDirtyCanvas(true, true);
      }
      if (mode) {
        const callback = mode.callback;
        mode.callback = function (...args) {
          const result = callback?.apply(this, args);
          renderMode();
          return result;
        };
      }
      const origConnectionsChange = node.onConnectionsChange;
      node.onConnectionsChange = function (...args) {
        const res = origConnectionsChange?.apply(this, args);
        queueMicrotask(renderMode);
        return res;
      };
      ensurePromptInputSlot(node);
      renderMode();

      const serialize = node.onSerialize;
      node.onSerialize = function (data) {
        const result = serialize?.call(this, data);
        if (typeof data.widgets_values?.[18] === "boolean") data.widgets_values[18] = false;
        if (data.widgets_values_named) data.widgets_values_named.warmup = false;
        return result;
      };
      const configure = node.onConfigure;
      node.onConfigure = function (...args) {
        node.__mossRestoringPreset = true;
        try {
          const result = configure?.apply(this, args);
          migrateLegacyWidgetValues(node);
          ensurePromptInputSlot(node);
          const warmup = node.widgets.find(w => w.name === "warmup");
          if (warmup) warmup.value = false;
          const preset = node.widgets.find(w => w.name === "preset");
          preset?.callback?.(preset.value);
          queueMicrotask(renderMode);
          return result;
        } finally {
          node.__mossRestoringPreset = false;
        }
      };
      const origExtraMenu = node.getExtraMenuOptions;
      node.getExtraMenuOptions = function (canvas, options) {
        origExtraMenu?.apply(this, arguments);
        const linked = isInputConnected(this, "prompt");
        options.push(null, {
          content: linked ? "将正向提示词收回节点内" : "将正向提示词拉出为独立文本节点",
          callback: () => {
            if (linked) reattachPromptInline(this);
            else extractPromptToTextNode(this);
            renderMode();
          },
        });
      };
      node.setSize([Math.max(node.size[0], 560), Math.max(node.size[1], 760)]);
      return result;
    };
  },
});
