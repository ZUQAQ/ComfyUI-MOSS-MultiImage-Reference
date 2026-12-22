import { LayerEditor } from "./layer_editor.js";

const ROLE = "主体";

function element(tag, css, text) {
  const item = document.createElement(tag);
  item.className = css;
  if (text) item.textContent = text;
  return item;
}

function button(label, action) {
  const item = element("button", "mcr-mini-btn", label);
  item.type = "button";
  item.onclick = action;
  return item;
}

function selector(title, options, initial) {
  const label = element("label", "mcr-field", title);
  const select = element("select", "mcr-mini-select");
  select.setAttribute("aria-label", title);
  for (const [key, text, unavailable] of options) {
    const option = new Option(unavailable ? text + "（未安装）" : text, key);
    option.disabled = Boolean(unavailable);
    select.add(option);
  }
  if ([...select.options].some(option => option.value === initial && !option.disabled)) select.value = initial;
  label.append(select);
  return {label, select};
}

export function openSubjectMaskEditor({card, imageUrl, models, recognize, onSave}) {
  const dialog = element("dialog", "mcr-dialog mcr-subject-editor");
  dialog.setAttribute("aria-label", "绘制角色选区");
  dialog.addEventListener("keydown", event => event.stopPropagation());
  const heading = element("h2", "mcr-dialog-title", "绘制角色选区");
  const settings = element("fieldset", "mcr-subject-settings");
  settings.append(element("legend", "", "模型辅助"));
  const model = selector("绘制模型", models, card.subject_backend || "auto");
  const quality = selector("绘制精度", [["fast","快速"],["standard","标准"],["fine","精细"]],
                           card.subject_quality || "standard");
  const toolbar = element("div", "mcr-mask-toolbar mcr-subject-tools");
  toolbar.setAttribute("aria-label", "手动绘制工具");
  const viewport = element("div", "mcr-viewport");
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-label", "主体蒙版画布");
  canvas.style.marginInline = "auto";
  viewport.append(canvas);
  const status = element("div", "mcr-progress", "正在加载参考图…");
  status.setAttribute("role", "status");
  const actions = element("footer", "mcr-dialog-actions mcr-subject-actions");

  let selection = card.subject_selection;
  const draft = {
    file: card.file,
    features: [{name: ROLE, weight: 1, mode: "paint"}],
    layers: selection?.mask ? {[ROLE]: selection.mask} : {},
  };
  const editor = new LayerEditor(draft, canvas, toolbar, () => {
    const png = draft.layers[ROLE];
    selection = png ? {mask: png} : undefined;
  }, {imageUrl, paletteFor: () => "#37bce8", initialBox: selection?.box, fitViewportHeight: 54});

  const save = button("保存主体蒙版", () => {
    editor.commit();
    onSave(selection, model.select.value, quality.select.value);
    dialog.close();
  });
  save.classList.add("mcr-subject-save");
  const reset = button("使用整图", async () => {
    try {
      await editor.replaceLayerMask(ROLE, null);
      status.textContent = "保存后使用整张参考图。";
    } catch (error) {
      status.textContent = error.message;
    }
  });
  reset.classList.add("mcr-subject-reset");
  const automatic = button("按模型绘制", async () => {
    automatic.disabled = save.disabled = reset.disabled = true;
    model.select.disabled = quality.select.disabled = true;
    toolbar.inert = viewport.inert = true;
    const backend = model.select.value;
    const precision = quality.select.value;
    status.textContent = "正在识别角色前景…";
    try {
      const result = await recognize(backend, precision);
      if (await editor.replaceLayerMask(ROLE, result.mask))
        status.textContent = result.backend ? result.backend + " 已生成蒙版，可以用画笔和橡皮修正。" : "已生成蒙版，可以手工修正。";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      toolbar.inert = viewport.inert = false;
      model.select.disabled = quality.select.disabled = false;
      automatic.disabled = save.disabled = reset.disabled = false;
    }
  });
  automatic.disabled = save.disabled = reset.disabled = true;
  settings.append(model.label, quality.label, automatic);
  actions.append(reset, button("取消", () => dialog.close()), save);
  dialog.append(heading, settings, toolbar, viewport, status, actions);
  dialog.addEventListener("close", () => {
    editor.destroy();
    dialog.remove();
  }, {once: true});
  document.body.append(dialog);
  dialog.showModal();
  void editor.load().then(() => {
    if (!dialog.open) return;
    automatic.disabled = save.disabled = reset.disabled = false;
    status.textContent = "用画笔涂出角色，或选择模型后生成前景蒙版。";
  }).catch(error => { status.textContent = error.message; });
}

