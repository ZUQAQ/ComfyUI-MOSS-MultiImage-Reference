// web/scope_layers.js
export const POSE_GUARD = "@moss/pose-protection";
const MAX_LAYERS = 8;
const NAMED_COLORS = { '帽子': '#f3a544', '头发': '#71a5ff', '服装': '#67d9a2', '角色': '#e879f9', '脸': '#f87171' };
const PALETTE = ['#f3a544', '#71a5ff', '#67d9a2', '#e879f9', '#f87171', '#facc15', '#38bdf8', '#a3e635', '#fb923c', '#c084fc'];
const STYLE_ID = 'scope-layers-style';

function safeInputNode(node, slot) {
  if (!node?.graph || slot < 0) return null;
  try { return node.getInputNode?.(slot) ?? null; } catch { return null; }
}

function safeOutputNodes(node, slot = 0) {
  if (!node?.graph) return [];
  try { return node.getOutputNodes?.(slot) || []; } catch { return []; }
}

export function pruneUnavailableScope(target, names) {
  if (!target?.graph) return [];
  const controlSlot = target.inputs?.findIndex(input => input.name === "generation_control") ?? -1;
  const control = safeInputNode(target, controlSlot);
  if (control?.comfyClass === "MossGenerationControl") {
    if (safeOutputNodes(control, 0).some(node => node !== target)) return [];
    const widget = control.widgets?.find(item => item.name === "boxes_json");
    if (!widget) return [];
    let boxes;
    try { boxes = JSON.parse(widget.value || "{}"); } catch { return []; }
    if (!boxes || typeof boxes !== "object" || Array.isArray(boxes)) return [];
    const available = new Set(names);
    if (available.has("主体") || available.has("角色")) {
      available.add("主体");
      available.add("角色");
    }
    const removed = Object.keys(boxes).filter(name => !available.has(name));
    if (removed.length) {
      for (const name of removed) delete boxes[name];
      widget.value = JSON.stringify(boxes);
      widget.callback?.(widget.value);
      target.graph.change?.();
      target.graph.setDirtyCanvas?.(true, true);
    }
    return removed;
  }
  const slot = target.inputs?.findIndex(input => input.name === "feature_scope") ?? -1;
  if (!target.graph || slot < 0) return [];
  const scope = safeInputNode(target, slot);
  if (scope?.comfyClass !== "MossFeatureScope") return [];
  // A shared scope can still be needed by another generator.
  if (safeOutputNodes(scope, 0).some(node => node !== target)) return [];
  const get = name => scope.widgets.find(widget => widget.name === name);
  const layers = get("scope_layers");
  const legacyMask = get("scope_png");
  if (!layers) return [];
  let rows;
  try {
    rows = layers.value ? JSON.parse(layers.value) : legacyMask?.value
      ? [{name: get("feature")?.value.trim(), png: legacyMask.value}]
      : [];
  } catch {
    return [];
  }
  if (!Array.isArray(rows) || rows.some(row => typeof row?.name !== "string")) return [];
  const available = new Set(names);
  const existing = new Set(rows.map(row => row.name));
  const kept = rows.filter(({name}) => {
    if (available.has(name)) return true;
    const alias = name === "角色" ? "主体" : name === "主体" ? "角色" : null;
    return alias && available.has(alias) && !existing.has(alias);
  });
  if (kept.length === rows.length) return [];
  if (!layers.value && legacyMask) legacyMask.value = "";
  layers.value = JSON.stringify(kept);
  layers.callback?.(layers.value);
  target.graph.change?.();
  target.graph.setDirtyCanvas?.(true, true);
  return rows.filter(row => !kept.includes(row)).map(row => row.name);
}

const CSS = `
.scope-layers{font:12px/1.35 "Segoe UI","Inter",system-ui,sans-serif;background:#282828;color:#e6e6e6;border:1px solid #181818;border-radius:4px;padding:7px;width:270px;max-width:100%;box-sizing:border-box;user-select:none;box-shadow:inset 0 1px 0 rgba(255,255,255,.04)}
.scope-layers h3{margin:0 0 5px;padding-bottom:4px;border-bottom:1px solid #3c3c3c;font-size:11.5px;font-weight:600;letter-spacing:.3px;color:#e6e6e6}
.scope-layers .sl-add{display:flex;gap:4px;margin-bottom:5px}
.scope-layers .sl-add input,.scope-layers .sl-add select{flex:1;min-width:0;height:23px;background:#1f1f1f;border:1px solid #181818;color:#e6e6e6;border-radius:3px;padding:0 6px;font-size:11.5px}
.scope-layers .sl-add button{height:23px;background:#4772b3;border:1px solid #1f3352;color:#fff;border-radius:3px;padding:0 8px;font-size:11.5px;font-weight:600;cursor:pointer}
.scope-layers .sl-add button:hover:not(:disabled){background:#5680c2}
.scope-layers .sl-add button:disabled{opacity:.42;cursor:not-allowed}
.scope-layers .sl-list{display:flex;flex-direction:column;gap:2px;background:#1d1d1d;border:1px solid #181818;border-radius:3px;padding:3px}
.scope-layers .sl-row{display:flex;align-items:center;gap:4px;background:#282828;border:1px solid #181818;border-left:3px solid transparent;border-radius:3px;padding:3px 5px}
.scope-layers .sl-row:nth-child(even){background:#252525}
.scope-layers .sl-row.sl-sel{background:#2d3746;border-left-color:#6c9ce8}
.scope-layers .sl-name{flex:1;min-width:0;text-align:left;background:none;border:0;color:inherit;font-size:11.5px;font-weight:600;cursor:pointer;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding:1px 0}
.scope-layers .sl-strength{width:44px;height:19px;background:#1f1f1f;color:inherit;border:1px solid #181818;border-radius:3px;padding:0 4px;font-size:11px;text-align:right;font-variant-numeric:tabular-nums}
.scope-layers .sl-enabled{margin:0 1px;accent-color:#4772b3}
.scope-layers .sl-swatch{width:10px;height:10px;border-radius:2px;flex:none;border:1px solid rgba(0,0,0,.5)}
.scope-layers .sl-btn{background:#424242;border:1px solid #181818;color:#e6e6e6;border-radius:3px;width:21px;height:21px;font-size:11px;cursor:pointer;flex:none;line-height:1}
.scope-layers .sl-btn:hover{background:#525252}
.scope-layers .sl-btn[aria-pressed="true"]{background:#4772b3;border-color:#1f3352;color:#fff}
.scope-layers .sl-del{background:#4a2424;color:#f7c4c4}
.scope-layers .sl-empty{color:#767676;font-size:11.5px;padding:6px 4px;text-align:center}
`;
function ensureStyle() {
  if (typeof document === 'undefined' || document.getElementById(STYLE_ID)) return;
  const s = document.createElement('style'); s.id = STYLE_ID; s.textContent = CSS; document.head.appendChild(s);
}
function colorFor(name, used) {
  if (Object.hasOwn(NAMED_COLORS, name)) return NAMED_COLORS[name];
  for (const reserved of Object.values(NAMED_COLORS)) used.add(reserved);
  let h = 0; for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) >>> 0;
  for (let k = 0; k < PALETTE.length; k++) {
    const c = PALETTE[(h + k) % PALETTE.length];
    if (!used.has(c)) return c;
  }
  return PALETTE[h % PALETTE.length];
}
export function createScopeLayers({ width, height, onChange, canEdit, fixedSubject }) {
  ensureStyle();
  const items = new Map();
  let activeName = null;
  const element = document.createElement('div');
  element.className = 'scope-layers';
  const header = document.createElement('h3'); header.textContent = fixedSubject ? '主体权重' : '图层';
  const addBar = document.createElement('div'); addBar.className = 'sl-add';
  const input = document.createElement('input');
  input.type = 'text'; input.maxLength = 40; input.placeholder = '图层名称'; input.setAttribute('aria-label', '新图层名称');
  const addBtn = document.createElement('button'); addBtn.type = 'button'; addBtn.textContent = '添加图层';
  const choices = document.createElement("select");
  choices.className = "sl-choices";
  choices.hidden = true;
  choices.setAttribute("aria-label", "从预设选择特征");
  addBar.append(input, choices, addBtn);
  const list = document.createElement('div'); list.className = 'sl-list';
  element.append(header, addBar, list);
  if (fixedSubject) addBar.style.display = "none";
  const emit = () => { if (typeof onChange === 'function') onChange(); };
  const editable = () => (typeof canEdit === 'function' ? !!canEdit() : true);
  function render() {
    list.textContent = '';
    if (items.size === 0) {
      const e = document.createElement('div'); e.className = 'sl-empty'; e.textContent = '暂无图层'; list.appendChild(e);
    }
    for (const [name, layer] of items) {
      const label = name === POSE_GUARD ? "动作保护区" : name;
      const row = document.createElement('div');
      row.className = 'sl-row' + (name === activeName ? ' sl-sel' : '');
      const sw = document.createElement('span'); sw.className = 'sl-swatch'; sw.style.background = layer.color;
      const nm = document.createElement('button'); nm.type = 'button'; nm.className = 'sl-name'; nm.textContent = label;
      nm.title = label; nm.setAttribute('aria-pressed', String(name === activeName));
      nm.onclick = () => select(name);
      const vis = document.createElement('button'); vis.type = 'button'; vis.className = 'sl-btn';
      vis.textContent = layer.visible ? '👁' : '🚫';
      vis.setAttribute('aria-label', (layer.visible ? '隐藏图层 ' : '显示图层 ') + label);
      vis.setAttribute('aria-pressed', String(layer.visible));
      vis.onclick = () => { if (!editable()) return; layer.visible = !layer.visible; render(); emit(); };
      const lock = document.createElement('button'); lock.type = 'button'; lock.className = 'sl-btn';
      lock.textContent = layer.locked ? '🔒' : '🔓';
      lock.setAttribute('aria-label', (layer.locked ? '解锁图层 ' : '锁定图层 ') + label);
      lock.setAttribute('aria-pressed', String(layer.locked));
      lock.onclick = () => { if (!editable()) return; layer.locked = !layer.locked; render(); emit(); };
      const del = document.createElement('button'); del.type = 'button'; del.className = 'sl-btn sl-del';
      del.textContent = '✕'; del.setAttribute('aria-label', '删除图层 ' + label);
      del.onclick = () => { if (!editable()) return; items.delete(name); if (activeName === name) activeName = items.keys().next().value ?? null; render(); emit(); };
      const enabled = document.createElement("input");
      enabled.type = "checkbox";
      enabled.className = "sl-enabled";
      enabled.checked = layer.enabled;
      enabled.title = name === POSE_GUARD ? "保留涂过的底图像素" : "参与局部重绘";
      enabled.setAttribute("aria-label", name === POSE_GUARD ? "启用动作保护" : "参与重绘 " + label);
      enabled.onchange = () => {
        if (editable()) layer.enabled = enabled.checked;
        else enabled.checked = layer.enabled;
        emit();
      };
      const strength = document.createElement("input");
      strength.type = "number";
      strength.className = "sl-strength";
      strength.min = "0";
      strength.max = "2";
      strength.step = "0.05";
      strength.value = layer.strength;
      strength.title = "该图层的参考强度";
      strength.setAttribute("aria-label", "参考强度 " + name);
      strength.onchange = () => {
        if (editable() && strength.value !== "" && Number.isFinite(strength.valueAsNumber)) {
          layer.strength = Math.max(0, Math.min(2, strength.valueAsNumber));
        }
        strength.value = layer.strength;
      };
      row.append(sw, nm);
      if (name !== fixedSubject) row.append(enabled);
      if (name !== POSE_GUARD) row.append(strength);
      row.append(vis, lock);
      if (name !== fixedSubject) row.append(del);
      list.appendChild(row);
    }
    addBtn.disabled = items.size - Number(items.has(POSE_GUARD)) >= MAX_LAYERS;
  }
  function select(name) {
    if (!editable() || !items.has(name)) return;
    activeName = name; render(); emit();
  }
  function add(rawName) {
    if (!editable()) return undefined;
    const name = String(rawName ?? '').trim().slice(0, 40);
    if (!name) return undefined;
    if (items.has(name)) { select(name); return items.get(name); }
    const layer = load(name, null);
    if (layer) select(name);
    return layer;
  }
  const tmp = document.createElement('canvas'); tmp.width = width; tmp.height = height;
  const tctx = tmp.getContext('2d');
  function paintOverlay(previewCtx, opacity = 0.47) {
    const ordered = [...items].sort(([a], [b]) => Number(b === "角色") - Number(a === "角色"));
    for (const [name, layer] of ordered) {
      if (!layer.visible) continue;
      tctx.clearRect(0, 0, width, height);
      tctx.globalCompositeOperation = 'source-over';
      tctx.drawImage(layer.canvas, 0, 0);
      tctx.globalCompositeOperation = 'source-in';
      tctx.fillStyle = layer.color; tctx.fillRect(0, 0, width, height);
      tctx.globalCompositeOperation = 'source-over';
      previewCtx.save(); previewCtx.globalAlpha = !layer.enabled ? opacity * 0.35 : name === activeName ? Math.min(0.72, opacity + 0.16) : opacity * 0.75; previewCtx.drawImage(tmp, 0, 0); previewCtx.restore();
    }
  }
  function load(name, image, flags = {}) {
    if (typeof name !== 'string' || !name.trim() || name.length > 40) return undefined;
    let layer = items.get(name);
    if (!layer) {
      if (name !== POSE_GUARD && items.size - Number(items.has(POSE_GUARD)) >= MAX_LAYERS) return undefined;
      const used = new Set([...items.values()].map(l => l.color));
      const canvas = document.createElement('canvas'); canvas.width = width; canvas.height = height;
      layer = { canvas, ctx: canvas.getContext('2d', {willReadFrequently:true}), color: name === POSE_GUARD ? "#ffe44f" : colorFor(name, used), visible: true, locked: false, enabled: true, strength: name === "角色" || name === fixedSubject ? 1.0 : 1.25 };
      items.set(name, layer);
    }
    layer.ctx.clearRect(0, 0, width, height);
    if (image) layer.ctx.drawImage(image, 0, 0, width, height);
    if (typeof flags.visible === 'boolean') layer.visible = flags.visible;
    if (typeof flags.locked === "boolean") layer.locked = flags.locked;
    if (typeof flags.enabled === "boolean") layer.enabled = flags.enabled;
    if (Number.isFinite(flags.strength)) layer.strength = Math.max(0, Math.min(2, flags.strength));
    if (!activeName) activeName = name;
    render();
    return layer;
  }
  function resize(nextWidth, nextHeight) {
    if (width === nextWidth && height === nextHeight) return;
    const backup = document.createElement("canvas");
    backup.width = width;
    backup.height = height;
    const ctx = backup.getContext("2d");
    const scale = Math.min(nextWidth / width, nextHeight / height);
    const w = width * scale;
    const h = height * scale;
    for (const layer of items.values()) {
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(layer.canvas, 0, 0);
      layer.canvas.width = nextWidth;
      layer.canvas.height = nextHeight;
      layer.ctx.drawImage(backup, (nextWidth - w) / 2, (nextHeight - h) / 2, w, h);
    }
    width = nextWidth;
    height = nextHeight;
    tmp.width = width;
    tmp.height = height;
  }

  function hasPixels(layer) {
    const data = layer.ctx.getImageData(0, 0, width, height).data;
    for (let i = 3; i < data.length; i += 4) if (data[i]) return true;
    return false;
  }
  function serialize() {
    const out = [];
    for (const [name, layer] of items) {
      const png = hasPixels(layer) ? layer.canvas.toDataURL('image/png').split(',')[1] : '';
      out.push({ name, png, visible: layer.visible, locked: layer.locked, enabled: layer.enabled, strength: layer.strength });
    }
    return out;
  }
  function setChoices(names) {
    choices.replaceChildren(...names.map(name => new Option(name, name)));
    input.hidden = true;
    choices.hidden = false;
  }
  addBtn.onclick = () => {
    const layer = add(choices.hidden ? input.value : choices.value);
    if (layer) input.value = "";
  };
  input.addEventListener('keydown', e => { if (e.key === 'Enter') { const l = add(input.value); if (l) input.value = ''; } });
  render();
  return {
    element, items,
    get active() { return activeName ? items.get(activeName) : undefined; },
    add, select, paintOverlay, load, resize, serialize, hasPixels, setChoices,
  };
}


