import { quickModes, aspectModes } from "./quick_modes.js";
import { galleryTile, moveCover } from "./gallery.js";
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { isSimple } from "./project_mode.js";
import { pruneUnavailableScope } from "./scope_layers.js";

const NEW = "新建预设";

export function hideBackingWidget(widget) {
  if (!widget) return;
  widget.type = "hidden";
  widget.computeSize = () => [0, -4];
  widget.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0 });
  for (const element of [widget.inputEl, widget.element]) if (element?.style) element.style.display = "none";
}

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
  function render() {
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
  const area = el("div", "mcr-toolbar");
  if (!picker || !newName || !adapter) return { element: area, sync() {} };
  for (const item of [picker, newName, adapter, warmup]) hideBackingWidget(item);

  const change = () => {
    node.graph?.change?.();
    node.setDirtyCanvas(true, true);
  };
  const first = el("div", "mcr-toolbar-row");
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
  function sync() {
    const current = picker.value;
    const names = (picker.options?.values ?? []).filter(item => item !== NEW);
    if (current && current !== NEW && !names.includes(current)) names.push(current);
    rename.disabled = details.disabled = warm.disabled = current === NEW;
    describe.disabled = current === NEW;
    warm.style.display = isSimple(node) ? "none" : "";
    warm.textContent = current === NEW ? "先创建并保存角色" : "追加参考特征到当前预设";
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

  function choosePreset() {
    api.fetchApi("/moss_character/preset_details")
      .then(response => response.ok ? response.json() : Promise.reject(new Error("无法读取预设列表。")))
      .then(data => {
        const names = (data.options ?? []).filter(item => item !== NEW);
        if (!names.length) { status.textContent = "预设目录里还没有文件。"; return; }
        const dialog = el("dialog", "mcr-dialog");
        const header = el("header");
        header.append(el("strong", "", "角色库"), button("关闭", () => dialog.close()));
        const filter = el("input");
        filter.type = "search";
        filter.placeholder = "搜索角色名";
        const note = el("p", "", "点击封面使用角色。封面仅保存在当前浏览器。");
        const list = el("div", "mcr-file-list mcr-gallery");
        const render = () => {
          const found = names.filter(item => item.toLowerCase().includes(filter.value.toLowerCase()));
          list.replaceChildren(...found.map(item => galleryTile(item, () => {
            dialog.close();
            picker.value = item;
            picker.callback?.(item);
            change();
            sync();
          }, message => note.textContent = message)));
          if (!found.length) list.append(el("p", "", "没有匹配的预设。"));
        };
        filter.addEventListener("input", render);
        dialog.append(header, filter, note, list);
        dialog.addEventListener("close", () => dialog.remove(), { once: true });
        dialog.addEventListener("keydown", event => event.stopPropagation());
        document.body.append(dialog);
        dialog.showModal();
        render();
        filter.focus();
      })
      .catch(error => { status.textContent = error.message; });
  }

  // The save action extracts reference features without running generation.
  function openCreate() {
    const dialog = el("dialog", "mcr-dialog");
    const header = el("header");
    header.append(el("strong", "", "新建预设"), button("关闭", () => dialog.close()));
    const body = el("div", "mcr-create-body");
    const name = el("input", "mcr-toolbar-text");
    name.type = "text";
    name.placeholder = "角色名，例如 Mira";
    name.value = picker.value === NEW ? (newName.value || "").trim() : "";
    const adapterPick = el("select", "mcr-toolbar-select");
    fill(adapterPick, adapter.options?.values, adapter.value);
    const nameRow = el("label", "mcr-field", "角色名");
    nameRow.append(name);
    const adapterRow = el("label", "mcr-field", "SnapRef 适配器");
    adapterRow.append(adapterPick);
    const notice = el("p", "", isSimple(node)
      ? "将启用的参考图提取为一个「主体」。保存后，可以绘制主体权重和动作骨架。"
      : "提取已启用参考图中的特征并保存预设。保存完成后，再绘制作用域并生图。");
    const advanced = el("details");
    advanced.append(el("summary", "", "高级设置"), adapterRow);
    body.append(nameRow, advanced, notice);
    const actions = el("div", "mcr-dialog-actions");
    actions.append(button("提取并保存预设", () => {
      const value = name.value.trim().replace(/\.safetensors$/i, "");
      if (!value || picker.options?.values?.includes(value + ".safetensors")) {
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
      queueWarmup("generate");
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

  async function checkBudget() {
    const index = node.inputs?.findIndex(input => input.name === "reference");
    const ref = index >= 0 ? node.getInputNode?.(index) : null;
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
    if (!confirm("单图最多需要 " + data.required + " tokens。将上限从 " + limit.value + " 提高到 " +
      suggested + " 后继续吗？这可能增加显存占用。")) return false;
    setWidget("token_per_image", suggested);
    return true;
  }

  let submitting = false;
  async function queueWarmup(kind) {
    if (!warmup || submitting) return;
    const creating = kind === "generate";
    if (!creating && !confirm("将参考图追加到「" + picker.value + "」并更新相同来源的权重。继续吗？")) return;
    submitting = true;
    const selected = picker.value;
    const requestedName = newName.value;
    status.textContent = "正在检查参考图和选区大小…";
    try {
      if (!await checkBudget() || selected !== picker.value || requestedName !== newName.value) {
        status.textContent = "已取消保存。";
        return;
      }
      status.textContent = "正在提交保存任务…";
      warmup.value = true;
      const queued = await app.queuePrompt(0, 1, {queueNodeIds: [String(node.id)]});
      if (queued === false) throw new Error("请检查工作流连线和必填参数。");
      if (status.textContent === "正在提交保存任务…") status.textContent = "已提交，请等待角色保存完成。";
    } catch (error) {
      status.textContent = "排队失败：" + error.message;
    } finally {
      warmup.value = false;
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
    const target = output?.moss_saved?.[0];
    if (target) {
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
    if (String(event.detail?.node_id) === String(node.id))
      status.textContent = "处理失败：" + event.detail.exception_message;
  };
  api.addEventListener("execution_error", errorHandler);
  const removed = node.onRemoved;
  node.onRemoved = function (...args) {
    api.removeEventListener("execution_error", errorHandler);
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
    const name = window.prompt("输入新角色名。其他工作流需要重新选择该角色。", preset.slice(0, -12))?.trim();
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

  function removePreset() {
    const name = picker.value;
    if (!name || name === NEW) { status.textContent = "请先在「预设」里选中要删除的文件。"; return; }
    if (!window.confirm(`删除预设 ${name}？文件会被永久移除。`)) return;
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
  const choose = button("角色库", choosePreset);
  const create = button("创建角色", () => { if (!submitting) openCreate(); }, "mcr-primary");
  const rename = button("重命名", renameRole);
  const details = button("详情", openDetails);
  const warm = button("追加参考特征", () => queueWarmup("warm"), "mcr-warmup mcr-toolbar-wide");
  const describe = button("从参考图补写外观", async () => {
    const slot = node.inputs.findIndex(input => input.name === "reference");
    const ref = slot >= 0 && node.graph ? node.getInputNode(slot) : null;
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
  const actions = el("div", "mcr-toolbar-row mcr-toolbar-four");
  actions.append(choose, create, rename, details);
  deviceRow.append(deviceText, applyDevice);
  const settings = el("details", "mcr-advanced");
  settings.append(el("summary", "", "设备推荐与适配器"), deviceRow, adapterSelect);
  area.append(first, actions, aspectModes((w,h) => {
    setWidget("width", w);
    setWidget("height", h);
  }), warm, describe, status, settings);
  node.__mossToolbarSync = sync;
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
        getMinHeight: () => 258,
      });
      if (toolbarWidget.element instanceof HTMLElement) {
        toolbarWidget.element.append(presetToolbar(node, { button: domButton, el: domEl, label: domLabel }).element);
      }

      const featureWidget = node.addDOMWidget("moss_feature_panel", "MossFeaturePanel", domEl("div", "mcr-panel"), {
        serialize: false,
        getMinHeight: () => 240,
      });
      let featurePanel;
      if (featureWidget.element instanceof HTMLElement) {
        featurePanel = presetControls(node, { button: domButton, el: domEl, label: domLabel, loadJson }).element;
        featureWidget.element.append(featurePanel);
      }
      const simpleHelp = domEl("p", "", "简略模式使用一个主体。到「绘制作用域」画位置，再使用骨架确定动作。");
      featureWidget.element?.append(simpleHelp);
      const mode = node.widgets.find(widget => widget.name === "project_mode");
      function renderMode() {
        const simple = isSimple(node);
        if (featurePanel) featurePanel.style.display = simple ? "none" : "";
        simpleHelp.hidden = !simple;
        const refIndex = node.inputs?.findIndex(input => input.name === "reference") ?? -1;
        if (node.graph && refIndex >= 0) node.getInputNode(refIndex)?.__mossRenderCards?.();
      }
      if (mode) {
        const callback = mode.callback;
        mode.callback = function (...args) {
          const result = callback?.apply(this, args);
          renderMode();
          node.__mossToolbarSync?.();
          return result;
        };
      }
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
      node.setSize([Math.max(node.size[0], 560), Math.max(node.size[1], 960)]);
      return result;
    };
  },
});
