// web/preset_manager.js — MOSS 预设管理节点 UI
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { hideBackingWidget } from "./preset_controls.js";
import {
  addFeatureToConfig,
  buildFeatureGroupBuckets,
  checkCombinationCompatibility,
  collectCharacters,
  featureKeyOf,
  formatBytes,
  removeFeatureFromConfig,
} from "./preset_manager_logic.js";

function previewUrlForRef(ref) {
  if (!ref || typeof ref !== "string") return "";
  const idx = ref.indexOf(":");
  const rawType = idx > 0 ? ref.slice(0, idx) : "input";
  const type = rawType === "output" ? "output" : "input";
  const rel = idx > 0 ? ref.slice(idx + 1) : ref;
  const parts = rel.replace(/\\/g, "/").split("/").filter(p => p && p !== "." && p !== "..");
  const filename = parts.pop() || "";
  if (!filename) return "";
  const subfolder = parts.join("/");
  return api.apiURL(
    `/view?filename=${encodeURIComponent(filename)}&type=${encodeURIComponent(type)}&subfolder=${encodeURIComponent(subfolder)}`
  );
}

const NODE_CLASS = "MossPresetManager";
const STYLESHEET = new URL("./preset_manager.css", import.meta.url).href;
if (!document.querySelector(`link[data-mpm-style="${STYLESHEET}"]`)) {
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = STYLESHEET;
  link.dataset.mpmStyle = STYLESHEET;
  document.head.append(link);
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function notifyDownstream(node) {
  if (!node?.graph) return;
  let outputs = [];
  try {
    outputs = node.getOutputNodes?.(0) || [];
  } catch {
    return;
  }
  for (const target of outputs) {
    target.__mossOnPresetConfigChanged?.(node);
  }
}

export function getConnectedPresetConfigNode(targetNode, inputName = "preset_config") {
  if (!targetNode?.graph) return null;
  const slot = targetNode.inputs?.findIndex(input => input.name === inputName) ?? -1;
  if (slot < 0) return null;
  try {
    const upstream = targetNode.getInputNode?.(slot);
    return upstream?.comfyClass === NODE_CLASS ? upstream : null;
  } catch {
    return null;
  }
}

export function getPresetConfigSnapshot(managerNode) {
  if (!managerNode) return null;
  const cfgWidget = managerNode.widgets?.find(w => w.name === "config_json");
  const nameWidget = managerNode.widgets?.find(w => w.name === "preset_config");
  let parsed = null;
  try {
    parsed = cfgWidget?.value ? JSON.parse(cfgWidget.value) : null;
  } catch {
    parsed = null;
  }
  return {
    name: String(nameWidget?.value || parsed?.name || "").trim(),
    characters: Array.isArray(parsed?.characters) ? parsed.characters : [],
    items: Array.isArray(parsed?.items) ? parsed.items : [],
  };
}

function openNameDialog({ title, label, placeholder = "", initialValue = "", note = "", confirmText = "确定" }) {
  return new Promise(resolve => {
    const dialog = el("dialog", "mpm-dialog");
    dialog.addEventListener("keydown", e => e.stopPropagation());
    const heading = el("h3", "", title);
    const field = el("label", "mpm-field", label);
    const input = document.createElement("input");
    input.type = "text";
    input.value = initialValue;
    input.placeholder = placeholder;
    field.append(input);
    const err = el("div", "mpm-err", "");
    const actions = el("div", "mpm-dialog-actions");
    const cancelBtn = el("button", "mpm-btn", "取消");
    cancelBtn.type = "button";
    const okBtn = el("button", "mpm-btn mpm-primary", confirmText);
    okBtn.type = "button";

    let settled = false;
    const finish = val => {
      if (settled) return;
      settled = true;
      dialog.close();
      resolve(val);
    };
    const submit = () => {
      const val = input.value.trim();
      if (!val) {
        err.textContent = "名称不能为空。";
        input.focus();
        return;
      }
      finish(val);
    };
    okBtn.onclick = submit;
    cancelBtn.onclick = () => finish(null);
    input.addEventListener("keydown", e => {
      if (e.key === "Enter") {
        e.preventDefault();
        submit();
      }
    });
    dialog.addEventListener("close", () => {
      if (!settled) {
        settled = true;
        resolve(null);
      }
      dialog.remove();
    });

    actions.append(cancelBtn, okBtn);
    dialog.append(heading);
    if (note) dialog.append(el("p", "mpm-dialog-note", note));
    dialog.append(field, err, actions);
    document.body.append(dialog);
    dialog.showModal();
    input.focus();
    input.select();
  });
}

function openConfirmDialog({ title, message, confirmText = "确认", danger = false, doubleConfirm = false }) {
  return new Promise(resolve => {
    const dialog = el("dialog", "mpm-dialog");
    dialog.addEventListener("keydown", e => e.stopPropagation());
    const heading = el("h3", "", title);
    const body = el("p", "mpm-dialog-note", message);
    const stepHint = el(
      "div",
      "mpm-confirm-hint",
      doubleConfirm ? "为防止误删，请连续点击两次下方确认按钮。" : ""
    );
    const actions = el("div", "mpm-dialog-actions");
    const cancelBtn = el("button", "mpm-btn", "取消");
    cancelBtn.type = "button";
    const okBtn = el(
      "button",
      danger ? "mpm-btn mpm-danger" : "mpm-btn mpm-primary",
      doubleConfirm ? `${confirmText} (1/2)` : confirmText
    );
    okBtn.type = "button";

    let settled = false;
    let armed = !doubleConfirm;
    const finish = val => {
      if (settled) return;
      settled = true;
      dialog.close();
      resolve(val);
    };
    okBtn.onclick = () => {
      if (!armed) {
        armed = true;
        okBtn.textContent = `再次点击${confirmText} (2/2)`;
        okBtn.classList.add("mpm-danger-armed");
        stepHint.textContent = "已进入最终确认：再次点击按钮将立即执行，无法撤销。";
        return;
      }
      finish(true);
    };
    cancelBtn.onclick = () => finish(false);
    dialog.addEventListener("close", () => {
      if (!settled) {
        settled = true;
        resolve(false);
      }
      dialog.remove();
    });
    actions.append(cancelBtn, okBtn);
    dialog.append(heading, body);
    if (doubleConfirm) dialog.append(stepHint);
    dialog.append(actions);
    document.body.append(dialog);
    dialog.showModal();
  });
}

const DISTILL_ESTIMATE_FACTORS = {
  fp8_e4m3: { baseName: "标准无损 · FP8 E4M3", mid: 0.51, low: 0.49, high: 0.53 },
  hadamard_int4: { baseName: "高效无损 · Hadamard-INT4", mid: 0.29, low: 0.27, high: 0.32 },
  prune_int4: { baseName: "极限压缩 · 冗余合并+INT4", mid: 0.21, low: 0.15, high: 0.27 },
};

function formatDistillModeOption(mode, featureInfo) {
  const spec = DISTILL_ESTIMATE_FACTORS[mode.id];
  const baseName = spec?.baseName || String(mode.label || mode.id).replace(/\s*[（(][^）)]*×[^）)]*[）)]\s*$/, "");
  const baseBytes =
    (featureInfo.has_backup && featureInfo.backup_bytes > 0 ? featureInfo.backup_bytes : 0) ||
    Number(featureInfo.kv_bytes || 0) ||
    Number(featureInfo.storage_bytes || 0);
  if (!spec || baseBytes <= 0) return baseName;
  const est = formatBytes(Math.round(baseBytes * spec.mid));
  const lo = formatBytes(Math.round(baseBytes * spec.low));
  const hi = formatBytes(Math.round(baseBytes * spec.high));
  return `${baseName}（约 ${est}，范围 ${lo}–${hi}）`;
}

function openDistillDialog(featureInfo, modes, onDone) {
  const dialog = el("dialog", "mpm-dialog");
  dialog.addEventListener("keydown", e => e.stopPropagation());
  const title = el("h3", "", `特征蒸馏压缩 · ${featureInfo.feature}`);
  const meta = el(
    "p",
    "mpm-dialog-meta",
    `当前占用：${formatBytes(featureInfo.storage_bytes)} · ${featureInfo.tokens} tokens · 状态：${featureInfo.compression_label || featureInfo.compression} · 适配底模：${featureInfo.checkpoint_name || "未知"}`
  );
  const note = el(
    "p",
    "mpm-dialog-note",
    "说明：量化/去重在数学上有轻微有损，无法从压缩文件无损反推原 BF16。勾选「保留原始备份」可在对比画质后一键还原；满意后再点「清理备份」释放磁盘空间。若已有备份，切换档位会始终从原版重新压缩，不叠加损耗。"
  );

  const modeLabel = el("label", "mpm-field", "压缩算法 ");
  const modeSelect = document.createElement("select");
  for (const m of modes) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = formatDistillModeOption(m, featureInfo);
    modeSelect.append(opt);
  }
  modeLabel.append(modeSelect);

  const backupLabel = el("label", "mpm-check");
  const backupBox = document.createElement("input");
  backupBox.type = "checkbox";
  backupBox.checked = true;
  backupLabel.append(backupBox, document.createTextNode(" 保留原始未压缩备份（可随时一键还原）"));

  const status = el("div", "mpm-status", "");
  const actions = el("div", "mpm-dialog-actions");
  const runBtn = el("button", "mpm-btn mpm-primary", "开始蒸馏压缩");
  runBtn.type = "button";
  const closeBtn = el("button", "mpm-btn", "关闭");
  closeBtn.type = "button";

  async function callDistill(payload, busyText) {
    runBtn.disabled = true;
    status.textContent = busyText;
    try {
      const resp = await api.fetchApi("/moss_character/features/distill", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.error || `操作失败 (HTTP ${resp.status})`);
      await onDone(data);
      dialog.close();
    } catch (err) {
      status.textContent = err?.message || "蒸馏失败";
      runBtn.disabled = false;
    }
  }

  runBtn.onclick = () =>
    callDistill(
      {
        action: "distill",
        character: featureInfo.character || "",
        feature: featureInfo.feature,
        mode: modeSelect.value,
        keep_backup: backupBox.checked,
      },
      "正在压缩特征 KV，请稍候…"
    );

  actions.append(runBtn);
  if (featureInfo.has_backup) {
    const restoreBtn = el("button", "mpm-btn", `还原原版 (${formatBytes(featureInfo.backup_bytes)})`);
    restoreBtn.type = "button";
    restoreBtn.onclick = () =>
      callDistill(
        { action: "restore", character: featureInfo.character || "", feature: featureInfo.feature },
        "正在还原原始特征…"
      );
    const cleanBtn = el("button", "mpm-btn mpm-danger", "清理备份释放空间");
    cleanBtn.type = "button";
    cleanBtn.onclick = async () => {
      const ok = await openConfirmDialog({
        title: "清理原始备份",
        message: "删除原始备份后将无法还原为未压缩 BF16，确认清理吗？",
        confirmText: "确认清理",
        danger: true,
        doubleConfirm: true,
      });
      if (!ok) return;
      callDistill(
        { action: "delete_backup", character: featureInfo.character || "", feature: featureInfo.feature },
        "正在清理备份…"
      );
    };
    actions.append(restoreBtn, cleanBtn);
  }
  actions.append(closeBtn);
  closeBtn.onclick = () => dialog.close();
  dialog.addEventListener("close", () => dialog.remove());
  dialog.append(title, meta, note, modeLabel, backupLabel, status, actions);
  document.body.append(dialog);
  dialog.showModal();
}

function openPromptDialog(featureInfo, onSaved) {
  const dialog = el("dialog", "mpm-dialog");
  dialog.addEventListener("keydown", e => e.stopPropagation());
  const title = el("h3", "", `特征描述 · ${featureInfo.feature}`);
  const note = el(
    "p",
    "mpm-dialog-note",
    "该描述保存在独立特征文件中，生图与语义重绘时会作为该特征的默认文本锚点；留空保存可清除自定义描述。"
  );
  const field = el("label", "mpm-field", "特征描述（最多 1000 字）");
  const textarea = document.createElement("textarea");
  textarea.rows = 4;
  textarea.maxLength = 1000;
  textarea.value = String(featureInfo.prompt || "");
  textarea.placeholder = "例如：silver long hair, red ribbon, school uniform / 银色长发，红色丝带…";
  textarea.style.width = "100%";
  textarea.style.boxSizing = "border-box";
  textarea.style.resize = "vertical";
  textarea.style.padding = "6px 8px";
  textarea.style.borderRadius = "6px";
  textarea.style.border = "1px solid rgba(255,255,255,0.16)";
  textarea.style.background = "rgba(0,0,0,0.28)";
  textarea.style.color = "inherit";
  textarea.style.fontFamily = "inherit";
  field.append(textarea);

  const status = el("div", "mpm-status", "");
  const actions = el("div", "mpm-dialog-actions");
  const saveBtn = el("button", "mpm-btn mpm-primary", "保存描述");
  const closeBtn = el("button", "mpm-btn", "取消");
  saveBtn.type = closeBtn.type = "button";

  saveBtn.onclick = async () => {
    saveBtn.disabled = true;
    status.textContent = "正在保存特征描述…";
    try {
      const resp = await api.fetchApi("/moss_character/features/manage", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "set_prompt",
          character: featureInfo.character || "",
          feature: featureInfo.feature,
          prompt: textarea.value.trim(),
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.error || `保存失败 (HTTP ${resp.status})`);
      await onSaved?.(data);
      dialog.close();
    } catch (err) {
      status.textContent = err?.message || "保存描述失败";
      saveBtn.disabled = false;
    }
  };
  closeBtn.onclick = () => dialog.close();
  actions.append(closeBtn, saveBtn);
  dialog.append(title, note, field, status, actions);
  dialog.addEventListener("close", () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
  textarea.focus();
}

function openSplitLegacyDialog(legacyPresets, onDone) {
  const dialog = el("dialog", "mpm-dialog");
  dialog.addEventListener("keydown", e => e.stopPropagation());
  const title = el("h3", "", "拆分旧版单文件预设为独立特征");
  const note = el(
    "p",
    "mpm-dialog-note",
    "旧版 .safetensors 会按特征拆分成独立文件存入角色目录，并自动生成纯 JSON 预设配置文件；原旧文件保留不删除。"
  );

  const pickLabel = el("label", "mpm-field", "旧版预设 ");
  const select = document.createElement("select");
  for (const item of legacyPresets) {
    const featList = (item.features || []).map(f => f.name).join("、");
    const opt = document.createElement("option");
    opt.value = item.name;
    opt.textContent = `${item.name} (${formatBytes(item.storage_bytes)} · ${featList})`;
    select.append(opt);
  }
  pickLabel.append(select);

  const charLabel = el("label", "mpm-field", "目标角色名 ");
  const charInput = document.createElement("input");
  charInput.type = "text";
  charLabel.append(charInput);

  const cfgLabel = el("label", "mpm-field", "生成预设配置名 ");
  const cfgInput = document.createElement("input");
  cfgInput.type = "text";
  cfgLabel.append(cfgInput);

  const syncDefaults = () => {
    const stem = String(select.value || "").replace(/\.safetensors$/i, "");
    charInput.value = stem;
    cfgInput.value = stem;
  };
  select.onchange = syncDefaults;
  syncDefaults();

  const overwriteLabel = el("label", "mpm-check");
  const overwriteBox = document.createElement("input");
  overwriteBox.type = "checkbox";
  overwriteLabel.append(overwriteBox, document.createTextNode(" 覆盖同名已有特征文件"));

  const status = el("div", "mpm-status", "");
  const actions = el("div", "mpm-dialog-actions");
  const runBtn = el("button", "mpm-btn mpm-primary", "开始拆分");
  runBtn.type = "button";
  const closeBtn = el("button", "mpm-btn", "取消");
  closeBtn.type = "button";

  runBtn.onclick = async () => {
    runBtn.disabled = true;
    status.textContent = "正在拆分特征文件…";
    try {
      const resp = await api.fetchApi("/moss_character/presets/split_legacy", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          legacy_name: select.value,
          character_name: charInput.value.trim(),
          preset_config_name: cfgInput.value.trim(),
          overwrite: overwriteBox.checked,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.error || `拆分失败 (HTTP ${resp.status})`);
      await onDone(data);
      dialog.close();
    } catch (err) {
      status.textContent = err?.message || "拆分失败";
      runBtn.disabled = false;
    }
  };
  closeBtn.onclick = () => dialog.close();
  actions.append(runBtn, closeBtn);
  dialog.addEventListener("close", () => dialog.remove());
  dialog.append(title, note, pickLabel, charLabel, cfgLabel, overwriteLabel, status, actions);
  document.body.append(dialog);
  dialog.showModal();
}

function mountPresetManager(node, host) {
  const nameWidget = node.widgets?.find(w => w.name === "preset_config");
  const jsonWidget = node.widgets?.find(w => w.name === "config_json");
  hideBackingWidget(nameWidget);
  hideBackingWidget(jsonWidget);

  const root = el("div", "mpm-root");
  root.setAttribute("role", "region");
  root.setAttribute("aria-label", "MOSS 预设管理");
  host.append(root);

  const topbar = el("div", "mpm-topbar");
  const cfgSelect = document.createElement("select");
  cfgSelect.className = "mpm-cfg-select";
  cfgSelect.setAttribute("aria-label", "选择预设配置");
  const newCfgBtn = el("button", "mpm-btn", "新建配置");
  const saveCfgBtn = el("button", "mpm-btn mpm-primary", "保存配置");
  const delCfgBtn = el("button", "mpm-btn mpm-danger", "删除配置");
  const maintBtn = el("button", "mpm-btn mpm-maint-toggle", "维护工具");
  maintBtn.title = "展开/收起蒸馏压缩、拆分旧预设与底模/Token 详情";
  const splitBtn = el("button", "mpm-btn mpm-maint-only", "拆分旧预设");
  const refreshBtn = el("button", "mpm-btn", "刷新");
  for (const b of [newCfgBtn, saveCfgBtn, delCfgBtn, maintBtn, splitBtn, refreshBtn]) b.type = "button";
  maintBtn.onclick = () => {
    const open = root.classList.toggle("mpm-maint-open");
    maintBtn.classList.toggle("is-active", open);
    maintBtn.setAttribute("aria-pressed", open ? "true" : "false");
  };
  topbar.append(el("span", "mpm-label", "预设配置"), cfgSelect, newCfgBtn, saveCfgBtn, delCfgBtn, maintBtn, splitBtn, refreshBtn);

  const body = el("div", "mpm-body");
  const libCol = el("div", "mpm-col mpm-library");
  const libHead = el("div", "mpm-col-head");
  const libTitle = el("strong", "", "特征库");
  const libHeadRight = el("div", "mpm-head-right");
  const PREVIEW_HIDE_KEY = "moss_mpm_hide_group_previews";
  let hidePreviews = false;
  try { hidePreviews = globalThis.localStorage?.getItem(PREVIEW_HIDE_KEY) === "true"; } catch { /* ignore */ }
  const togglePreviewBtn = el("button", "mpm-btn mpm-mini", hidePreviews ? "显示图片" : "隐藏图片");
  togglePreviewBtn.type = "button";
  togglePreviewBtn.title = "切换是否在特征库分组中显示预览图";
  const newGroupBtn = el("button", "mpm-btn mpm-mini", "+ 新建分组");
  newGroupBtn.type = "button";
  newGroupBtn.title = "新建特征分组（烘焙新角色时默认继承图片处理时的分组）";
  const libSummary = el("span", "mpm-summary", "");
  libHeadRight.append(libSummary, togglePreviewBtn, newGroupBtn);
  libHead.append(libTitle, libHeadRight);
  const libList = el("div", "mpm-list");
  libCol.append(libHead, libList);

  const cfgCol = el("div", "mpm-col mpm-composer");
  const cfgHead = el("div", "mpm-col-head");
  const cfgTitle = el("strong", "", "当前预设组合（纯配置）");
  const cfgSummary = el("span", "mpm-summary", "");
  cfgHead.append(cfgTitle, cfgSummary);
  const compatBanner = el("div", "mpm-compat");
  const cfgItemsList = el("div", "mpm-list");
  cfgCol.append(cfgHead, compatBanner, cfgItemsList);

  body.append(libCol, cfgCol);
  const status = el("div", "mpm-status", "正在读取特征库…");
  root.append(topbar, body, status);

  const state = {
    library: { characters: [], shared_features: [], feature_groups: [], preset_configs: [], legacy_presets: [], distill_modes: [] },
    activeConfigName: String(nameWidget?.value || "").trim(),
    draft: { name: "", characters: [], items: [] },
    dirty: false,
    collapsedGroups: new Set(),
  };

  async function callGroupsApi(payload) {
    const resp = await api.fetchApi("/moss_character/features/groups", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || "分组操作失败");
    return data;
  }

  function openAddFeaturesToGroupDialog(targetGroupName, allFeatures, allGroups) {
    return new Promise(resolve => {
      const dialog = el("dialog", "mpm-dialog");
      dialog.addEventListener("keydown", e => e.stopPropagation());
      const heading = el("h3", "", `向分组「${targetGroupName}」添加特征（可复用）`);
      const note = el("div", "mpm-dialog-note", "同一特征可同时归属于多个分组；可从全部特征或指定其他分组勾选添加。");

      const srcField = el("label", "mpm-field", "来源筛选");
      const srcSel = document.createElement("select");
      srcSel.append(new Option("所有特征", "__all__"));
      for (const g of allGroups || []) {
        if (g.name && g.name !== targetGroupName) {
          srcSel.append(new Option(`分组：${g.name}`, g.name));
        }
      }
      srcField.append(srcSel);

      const curGroup = (allGroups || []).find(g => g.name === targetGroupName);
      const alreadyIn = new Set(curGroup?.members || []);
      const chosen = new Set();

      const pickList = el("div", "mpm-list");
      pickList.style.maxHeight = "240px";

      function renderPickList() {
        pickList.replaceChildren();
        const src = srcSel.value;
        let list = allFeatures || [];
        if (src !== "__all__") {
          const other = (allGroups || []).find(g => g.name === src);
          const otherSet = new Set(other?.members || []);
          list = list.filter(f => otherSet.has(featureKeyOf(f)));
        }
        if (!list.length) {
          pickList.append(el("div", "mpm-empty", "当前来源下没有可选特征。"));
          return;
        }
        for (const f of list) {
          if (f.error) continue;
          const key = featureKeyOf(f);
          const inGroup = alreadyIn.has(key);
          const row = el("label", "mpm-check");
          row.style.margin = "2px 4px";
          const cb = document.createElement("input");
          cb.type = "checkbox";
          cb.disabled = inGroup;
          cb.checked = inGroup || chosen.has(key);
          cb.onchange = () => {
            if (cb.checked) chosen.add(key);
            else chosen.delete(key);
          };
          const label = el(
            "span",
            "",
            `${f.feature} (${formatBytes(f.storage_bytes)})${f.character ? " · " + f.character : ""}${inGroup ? " [已在组内]" : ""}`
          );
          if (inGroup) label.style.opacity = "0.55";
          row.append(cb, label);
          pickList.append(row);
        }
      }
      srcSel.onchange = renderPickList;
      renderPickList();

      const actions = el("div", "mpm-dialog-actions");
      const cancelBtn = el("button", "mpm-btn", "取消");
      cancelBtn.type = "button";
      const okBtn = el("button", "mpm-btn mpm-primary", "添加到本组");
      okBtn.type = "button";
      let done = false;
      const finish = val => {
        if (done) return;
        done = true;
        dialog.close();
        resolve(val);
      };
      okBtn.onclick = () => finish([...chosen]);
      cancelBtn.onclick = () => finish(null);
      dialog.addEventListener("close", () => {
        if (!done) { done = true; resolve(null); }
        dialog.remove();
      });
      actions.append(cancelBtn, okBtn);
      dialog.append(heading, note, srcField, pickList, actions);
      document.body.append(dialog);
      dialog.showModal();
    });
  }

  togglePreviewBtn.onclick = () => {
    hidePreviews = !hidePreviews;
    togglePreviewBtn.textContent = hidePreviews ? "显示图片" : "隐藏图片";
    try { globalThis.localStorage?.setItem(PREVIEW_HIDE_KEY, hidePreviews ? "true" : "false"); } catch { /* ignore */ }
    renderLibrary();
  };

  newGroupBtn.onclick = async () => {
    const gname = await openNameDialog({
      title: "新建特征分组",
      label: "分组名称",
      placeholder: "输入新分组名称…",
      initialValue: "",
      note: "烘焙新角色时会自动继承参考图图片处理中的分组与预览图；也可在此手动建组并归类已有特征。",
      confirmText: "创建分组",
    });
    if (!gname) return;
    try {
      await callGroupsApi({ action: "create", name: gname });
      status.textContent = `已新建特征分组「${gname}」。`;
      await reloadLibrary(state.activeConfigName);
    } catch (err) {
      status.textContent = err?.message || "新建分组失败";
    }
  };

  function buildFeatureLookup() {
    const map = new Map();
    for (const c of state.library.characters || []) {
      for (const f of c.features || []) {
        if (!f.error) map.set(`${c.name}/${f.feature}`, f);
      }
    }
    for (const f of state.library.shared_features || []) {
      if (!f.error) map.set(`@shared/${f.feature}`, f);
    }
    return map;
  }

  function syncWidgets() {
    const cleanName = state.activeConfigName || state.draft.name || "";
    if (nameWidget) {
      nameWidget.value = cleanName;
      nameWidget.callback?.(nameWidget.value);
    }
    if (jsonWidget) {
      jsonWidget.value = JSON.stringify({
        name: cleanName,
        characters: state.draft.characters || [],
        items: (state.draft.items || []).map(i => ({
          character: i.character || "",
          feature: i.feature,
          alias: i.alias || i.feature,
          enabled: i.enabled !== false,
          weight: Number(i.weight ?? 1.0),
          prompt: i.prompt || "",
        })),
      });
      jsonWidget.callback?.(jsonWidget.value);
    }
    node.graph?.change?.();
    node.setDirtyCanvas?.(true, true);
    notifyDownstream(node);
  }

  function selectConfigByName(name) {
    const found = (state.library.preset_configs || []).find(c => c.name === name);
    state.activeConfigName = found ? found.name : name || "";
    state.draft = found
      ? {
          name: found.name,
          characters: [...(found.characters || [])],
          items: (found.items || []).map(item => ({
            character: item.character || "",
            feature: item.feature,
            alias: item.alias || item.feature,
            enabled: item.enabled !== false,
            weight: Number(item.weight ?? 1.0),
            prompt: item.prompt || "",
          })),
        }
      : { name: state.activeConfigName, characters: [], items: [] };
    state.dirty = false;
    cfgSelect.value = state.activeConfigName;
    syncWidgets();
    renderComposer();
  }

  function renderFeatureRow(f, duplicateName = false, groupName = "") {
    const row = el("div", "mpm-feat-row");
    if (f.error) {
      row.append(el("span", "mpm-feat-name", f.feature), el("span", "mpm-err", f.error));
      return row;
    }
    const info = el("div", "mpm-feat-info");
    const head = el("div", "mpm-feat-head");
    head.append(
      el("span", "mpm-feat-name", f.feature),
      el("span", "mpm-badge", formatBytes(f.storage_bytes)),
      el("span", "mpm-badge mpm-badge-dim mpm-maint-only", `${f.tokens} tok`)
    );
    if (duplicateName && f.character) {
      head.append(el("span", "mpm-badge mpm-badge-dim", f.character));
    }
    if (f.compression && f.compression !== "none") {
      head.append(el("span", "mpm-badge mpm-badge-ok", f.compression));
    }
    const ckptShort = String(f.checkpoint_name || "未知").replace(/\.safetensors$/i, "");
    const ckptLine = el("div", "mpm-feat-ckpt", `底模：${ckptShort}`);
    ckptLine.title = f.checkpoint_name || "未知";
    const extraParts = [];
    if (f.adapter_name) extraParts.push(`适配器：${String(f.adapter_name).replace(/\.safetensors$/i, "")}`);
    if (f.has_backup) extraParts.push("有原版备份");
    if (f.prompt) {
      const pText = String(f.prompt).trim();
      extraParts.push(`描述：${pText.length > 36 ? pText.slice(0, 36) + "…" : pText}`);
    }
    info.append(head, ckptLine);
    if (extraParts.length) {
      const extraLine = el("div", "mpm-feat-meta mpm-maint-only", extraParts.join(" · "));
      extraLine.title = extraParts.join(" · ");
      info.append(extraLine);
    }

    const btns = el("div", "mpm-feat-btns");
    const addBtn = el("button", "mpm-btn mpm-mini mpm-primary mpm-compose-only", "添加 →");
    addBtn.type = "button";
    addBtn.title = "将该特征添加到右侧预设配置";
    addBtn.onclick = async () => {
      if (!state.activeConfigName) {
        const created = await openNameDialog({
          title: "新建预设配置",
          label: "新配置名称",
          placeholder: "输入新配置名称…",
          initialValue: "",
          note: "当前未选择配置，先为新配置命名后再添加该特征。",
          confirmText: "创建并添加",
        });
        if (!created) return;
        state.activeConfigName = created;
        state.draft = { name: created, characters: [], items: [] };
        fillConfigSelect();
      }
      state.draft = addFeatureToConfig(state.draft, f);
      state.dirty = true;
      syncWidgets();
      renderComposer();
    };
    const distillBtn = el("button", "mpm-btn mpm-mini mpm-distill mpm-maint-only", "蒸馏");
    distillBtn.type = "button";
    distillBtn.title = "压缩/还原该独立特征文件以降低磁盘占用";
    distillBtn.onclick = () =>
      openDistillDialog(f, state.library.distill_modes || [], async res => {
        status.textContent = res.report?.restored
          ? `已还原「${f.feature}」原版文件（${formatBytes(res.report.storage_bytes)}）。`
          : res.report?.deleted_backup
          ? `已清理「${f.feature}」备份，释放 ${formatBytes(res.report.freed_bytes)}。`
          : `「${f.feature}」蒸馏完成：${formatBytes(res.report.original_bytes)} → ${formatBytes(res.report.storage_bytes)}。`;
        await reloadLibrary(state.activeConfigName);
      });
    const promptBtn = el("button", "mpm-btn mpm-mini mpm-maint-only", "描述");
    promptBtn.type = "button";
    promptBtn.title = f.prompt
      ? `编辑特征描述（当前：${String(f.prompt).slice(0, 80)}）`
      : "编辑该特征的默认文本描述（影响生图与语义重绘）";
    promptBtn.onclick = () =>
      openPromptDialog(f, async res => {
        const nextPrompt = String(res?.feature?.prompt || "").trim();
        status.textContent = nextPrompt
          ? `已更新特征「${f.feature}」的描述。`
          : `已清除特征「${f.feature}」的自定义描述。`;
        await reloadLibrary(state.activeConfigName);
      });
    const renameBtn = el("button", "mpm-btn mpm-mini mpm-maint-only", "改名");
    renameBtn.type = "button";
    renameBtn.title = "重命名该特征文件并同步更新已有配置引用";
    renameBtn.onclick = async () => {
      const next = await openNameDialog({
        title: `重命名特征 · ${f.feature}`,
        label: "新特征名称",
        placeholder: "输入新的特征名称…",
        initialValue: f.feature,
        confirmText: "确认改名",
      });
      if (!next || next === f.feature) return;
      const resp = await api.fetchApi("/moss_character/features/manage", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "rename",
          character: f.character || "",
          old_feature: f.feature,
          new_feature: next,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        status.textContent = data.error || "重命名特征失败";
        return;
      }
      status.textContent = `已将特征「${f.feature}」重命名为「${next}」。`;
      updateDraftForFeatureRename(f.character || "", f.feature, next);
      await reloadLibrary(state.activeConfigName);
    };
    const removeFromGroupBtn = groupName ? el("button", "mpm-btn mpm-mini mpm-maint-only", "移除") : null;
    if (removeFromGroupBtn) {
      removeFromGroupBtn.type = "button";
      removeFromGroupBtn.title = `从分组「${groupName}」移除该特征（不删除特征文件，其他分组不受影响）`;
      removeFromGroupBtn.onclick = async () => {
        try {
          await callGroupsApi({
            action: "remove_feature",
            name: groupName,
            character: f.character || "",
            feature: f.feature,
          });
          status.textContent = `已将「${f.feature}」从分组「${groupName}」移除。`;
          await reloadLibrary(state.activeConfigName);
        } catch (err) {
          status.textContent = err?.message || "从分组移除失败";
        }
      };
    }
    const delBtn = el("button", "mpm-btn mpm-mini mpm-danger mpm-maint-only", "删除");
    delBtn.type = "button";
    delBtn.title = "永久删除该特征文件（需二次确认）";
    delBtn.onclick = async () => {
      const ok = await openConfirmDialog({
        title: `删除特征 · ${f.feature}`,
        message: `确认永久删除特征「${f.feature}」（${formatBytes(f.storage_bytes)}）及其备份文件吗？此操作不可撤销。`,
        confirmText: "确认删除",
        danger: true,
        doubleConfirm: true,
      });
      if (!ok) return;
      const resp = await api.fetchApi("/moss_character/features/manage", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "delete",
          character: f.character || "",
          feature: f.feature,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        status.textContent = data.error || "删除特征失败";
        return;
      }
      status.textContent = `已删除特征「${f.feature}」。`;
      removeDraftFeature(f.character || "", f.feature);
      await reloadLibrary(state.activeConfigName);
    };
    if (removeFromGroupBtn) btns.append(addBtn, distillBtn, promptBtn, renameBtn, removeFromGroupBtn, delBtn);
    else btns.append(addBtn, distillBtn, promptBtn, renameBtn, delBtn);
    row.append(info, btns);
    return row;
  }

  function collectAllFeatures() {
    const all = [];
    for (const c of state.library.characters || []) {
      for (const f of c.features || []) all.push(f);
    }
    for (const f of state.library.shared_features || []) all.push(f);
    all.sort((a, b) => String(a.feature || "").localeCompare(String(b.feature || ""), "zh-Hans-CN"));
    return all;
  }

  function openPreviewLightbox(groupName, previews, initialIdx = 0) {
    if (!previews || !previews.length) return;
    const list = [...previews];
    let idx = ((initialIdx % list.length) + list.length) % list.length;
    const dialog = el("dialog", "mpm-dialog mpm-lightbox");
    const head = el("div", "mpm-lb-head");
    const title = el("strong", "", "");
    const closeBtn = el("button", "mpm-btn mpm-mini", "关闭");
    closeBtn.type = "button";
    head.append(title, closeBtn);

    const stage = el("div", "mpm-lb-stage");
    const bigImg = document.createElement("img");
    bigImg.className = "mpm-lb-img";
    stage.append(bigImg);

    const foot = el("div", "mpm-dialog-actions");
    const prevBtn = el("button", "mpm-btn", "‹ 上一张");
    const nextBtn = el("button", "mpm-btn", "下一张 ›");
    const setCoverBtn = el("button", "mpm-btn mpm-primary", "设为组封面");
    const delImgBtn = el("button", "mpm-btn mpm-danger", "删除此图");
    for (const b of [prevBtn, nextBtn, setCoverBtn, delImgBtn]) b.type = "button";

    function syncView() {
      const ref = list[idx] || "";
      title.textContent = `${groupName || "预览图"} · ${idx + 1} / ${list.length}`;
      bigImg.src = previewUrlForRef(ref);
      bigImg.alt = ref;
      prevBtn.disabled = nextBtn.disabled = list.length <= 1;
      setCoverBtn.hidden = !groupName || list.length <= 1;
    }
    prevBtn.onclick = () => { idx = (idx - 1 + list.length) % list.length; syncView(); };
    nextBtn.onclick = () => { idx = (idx + 1) % list.length; syncView(); };
    setCoverBtn.onclick = async () => {
      if (!groupName) { dialog.close(); return; }
      try {
        await callGroupsApi({ action: "set_preview", name: groupName, index: idx });
        status.textContent = `已将第 ${idx + 1} 张设为分组「${groupName}」封面。`;
        await reloadLibrary(state.activeConfigName);
      } catch (err) {
        status.textContent = err?.message || "设置封面失败";
      }
      dialog.close();
    };
    delImgBtn.onclick = async () => {
      if (!groupName || !list.length) return;
      const ref = list[idx];
      const ok = await openConfirmDialog({
        title: `删除预览图 · ${groupName}`,
        message: "确认从该分组移除当前预览图吗？（仅移除分组预览引用，不删除原图文件）",
        confirmText: "确认删除",
        danger: true,
      });
      if (!ok) return;
      try {
        await callGroupsApi({ action: "remove_preview", name: groupName, preview_ref: ref });
        list.splice(idx, 1);
        status.textContent = `已删除分组「${groupName}」的预览图。`;
        await reloadLibrary(state.activeConfigName);
        if (!list.length) {
          dialog.close();
          return;
        }
        idx = idx % list.length;
        syncView();
      } catch (err) {
        status.textContent = err?.message || "删除预览图失败";
      }
    };
    closeBtn.onclick = () => dialog.close();
    dialog.addEventListener("keydown", e => {
      e.stopPropagation();
      if (e.key === "ArrowLeft") prevBtn.click();
      else if (e.key === "ArrowRight") nextBtn.click();
    });
    dialog.addEventListener("click", e => {
      if (e.target === dialog) dialog.close();
    });
    dialog.addEventListener("close", () => dialog.remove());

    if (list.length > 1) foot.append(prevBtn, nextBtn);
    if (groupName) foot.append(setCoverBtn, delImgBtn);
    foot.append(closeBtn);
    dialog.append(head, stage, foot);
    document.body.append(dialog);
    syncView();
    dialog.showModal();
  }

  function renderGroupBucket(bucket, nameCounts) {
    const isNamed = Boolean(bucket.name);
    const key = bucket.name || "__ungrouped__";
    const card = document.createElement("details");
    card.className = "mpm-fg-card";
    card.open = !state.collapsedGroups.has(key);
    card.addEventListener("toggle", () => {
      if (card.open) state.collapsedGroups.delete(key);
      else state.collapsedGroups.add(key);
    });

    const summary = document.createElement("summary");
    summary.className = "mpm-fg-head";

    // Preview box: only shown when the group has preview images AND user hasn't hidden images
    const previews = bucket.previews || [];
    const activeIdx = previews.length ? bucket.active_preview % previews.length : 0;
    const activeRef = previews[activeIdx] || "";

    if (!hidePreviews && activeRef) {
      const previewWrap = el("div", "mpm-fg-preview-wrap");
      previewWrap.addEventListener("click", e => e.stopPropagation());
      const thumbBox = el("div", "mpm-fg-thumb");
      const img = document.createElement("img");
      img.src = previewUrlForRef(activeRef);
      img.alt = bucket.name || "预览图";
      thumbBox.append(img);
      thumbBox.title = previews.length > 1
        ? `点击放大预览 / 删除 (${activeIdx + 1}/${previews.length})`
        : "点击放大预览 / 删除";
      thumbBox.style.cursor = "zoom-in";
      thumbBox.onclick = () => openPreviewLightbox(bucket.name, previews, activeIdx);
      previewWrap.append(thumbBox);

      if (isNamed && previews.length > 1) {
        const nav = el("div", "mpm-fg-nav");
        const prevBtn = el("button", "mpm-fg-nav-btn", "‹");
        const idxTag = el("span", "mpm-fg-idx", `${activeIdx + 1}/${previews.length}`);
        const nextBtn = el("button", "mpm-fg-nav-btn", "›");
        prevBtn.type = nextBtn.type = "button";
        prevBtn.title = "上一张预览图";
        nextBtn.title = "下一张预览图";
        prevBtn.onclick = async () => {
          try {
            await callGroupsApi({ action: "cycle_preview", name: bucket.name, delta: -1 });
            await reloadLibrary(state.activeConfigName);
          } catch (err) { status.textContent = err?.message || "切换预览图失败"; }
        };
        nextBtn.onclick = async () => {
          try {
            await callGroupsApi({ action: "cycle_preview", name: bucket.name, delta: 1 });
            await reloadLibrary(state.activeConfigName);
          } catch (err) { status.textContent = err?.message || "切换预览图失败"; }
        };
        nav.append(prevBtn, idxTag, nextBtn);
        previewWrap.append(nav);
      }
      summary.append(previewWrap);
    }

    const titleWrap = el("div", "mpm-fg-title-wrap");
    titleWrap.append(
      el("span", "mpm-fg-title", isNamed ? bucket.name : "全部特征"),
      el("span", "mpm-fg-meta", `${bucket.features.length} 特征 · ${formatBytes(bucket.total_bytes)}`)
    );

    summary.append(titleWrap);

    if (isNamed) {
      const gBtns = el("div", "mpm-fg-actions");
      gBtns.addEventListener("click", e => e.stopPropagation());
      const addFeatBtn = el("button", "mpm-btn mpm-mini mpm-primary mpm-maint-only", "+添特征");
      addFeatBtn.type = "button";
      addFeatBtn.title = "从所有特征或其他分组选择添加特征到本组（可复用）";
      addFeatBtn.onclick = async () => {
        const picked = await openAddFeaturesToGroupDialog(
          bucket.name,
          collectAllFeatures(),
          state.library.feature_groups || []
        );
        if (!picked || !picked.length) return;
        try {
          const res = await callGroupsApi({ action: "add_features", name: bucket.name, feature_ids: picked });
          status.textContent = `已向分组「${bucket.name}」添加 ${res.added ?? picked.length} 项特征。`;
          await reloadLibrary(state.activeConfigName);
        } catch (err) {
          // Graceful fallback if ComfyUI server hasn't restarted since route registration
          if (String(err?.message || "").includes("add_features")) {
            try {
              for (const fid of picked) {
                const idx = fid.indexOf("/");
                const character = fid.startsWith("@shared/") ? "" : (idx > 0 ? fid.slice(0, idx) : "");
                const feature = idx >= 0 ? fid.slice(idx + 1) : fid;
                await callGroupsApi({ action: "assign", group: bucket.name, character, feature });
              }
              status.textContent = `已向分组「${bucket.name}」添加 ${picked.length} 项特征（提示：重启一次 ComfyUI 后即可支持同特征跨组复用）。`;
              await reloadLibrary(state.activeConfigName);
              return;
            } catch (e2) {
              status.textContent = e2?.message || "添加特征到分组失败";
              return;
            }
          }
          status.textContent = err?.message || "添加特征到分组失败";
        }
      };
      const addImgBtn = el("button", "mpm-btn mpm-mini mpm-maint-only", "+预览");
      addImgBtn.type = "button";
      addImgBtn.title = "上传一张图片添加到该分组的预览图列表";
      const fileInp = document.createElement("input");
      fileInp.type = "file";
      fileInp.accept = "image/*";
      fileInp.hidden = true;
      addImgBtn.onclick = () => fileInp.click();
      fileInp.onchange = async () => {
        const file = fileInp.files?.[0];
        fileInp.value = "";
        if (!file) return;
        try {
          const form = new FormData();
          form.append("image", file, file.name);
          form.append("type", "input");
          const up = await api.fetchApi("/upload/image", { method: "POST", body: form });
          const upData = await up.json().catch(() => ({}));
          if (!up.ok || !upData?.name) throw new Error("上传预览图失败");
          const sub = upData.subfolder ? `${upData.subfolder}/` : "";
          await callGroupsApi({ action: "add_preview", name: bucket.name, preview_ref: `input:${sub}${upData.name}` });
          status.textContent = `已为分组「${bucket.name}」添加预览图。`;
          await reloadLibrary(state.activeConfigName);
        } catch (err) {
          status.textContent = err?.message || "添加预览图失败";
        }
      };

      const renGroupBtn = el("button", "mpm-btn mpm-mini mpm-maint-only", "改名");
      renGroupBtn.type = "button";
      renGroupBtn.onclick = async () => {
        const next = await openNameDialog({
          title: `重命名分组 · ${bucket.name}`,
          label: "新分组名称",
          initialValue: bucket.name,
          confirmText: "确认改名",
        });
        if (!next || next === bucket.name) return;
        try {
          await callGroupsApi({ action: "rename", old_name: bucket.name, new_name: next });
          status.textContent = `已将分组「${bucket.name}」重命名为「${next}」。`;
          await reloadLibrary(state.activeConfigName);
        } catch (err) { status.textContent = err?.message || "分组改名失败"; }
      };

      const delImgBtn = activeRef ? el("button", "mpm-btn mpm-mini", "删图") : null;
      if (delImgBtn) {
        delImgBtn.type = "button";
        delImgBtn.title = "删除当前显示的分组预览图（删除后不再显示图片）";
        delImgBtn.onclick = async () => {
          const ok = await openConfirmDialog({
            title: `删除预览图 · ${bucket.name}`,
            message: "确认删除该分组当前显示的预览图吗？（仅移除分组预览引用，不删除原图文件）",
            confirmText: "确认删图",
            danger: true,
          });
          if (!ok) return;
          try {
            await callGroupsApi({ action: "remove_preview", name: bucket.name, preview_ref: activeRef });
            status.textContent = `已删除分组「${bucket.name}」的预览图。`;
            await reloadLibrary(state.activeConfigName);
          } catch (err) { status.textContent = err?.message || "删除预览图失败"; }
        };
      }

      const delGroupBtn = el("button", "mpm-btn mpm-mini mpm-danger", "删组");
      delGroupBtn.type = "button";
      delGroupBtn.title = "删除该特征分组（组内特征文件不会删除，仍保留在「全部特征」中）";
      delGroupBtn.onclick = async () => {
        const ok = await openConfirmDialog({
          title: `删除分组 · ${bucket.name}`,
          message: `确认删除分组「${bucket.name}」吗？该组内的特征文件不会被删除，仍保留在「全部特征」中。`,
          confirmText: "确认删除分组",
          danger: true,
          doubleConfirm: true,
        });
        if (!ok) return;
        try {
          await callGroupsApi({ action: "delete", name: bucket.name });
          status.textContent = `已删除分组「${bucket.name}」（特征保留在全部特征中）。`;
          await reloadLibrary(state.activeConfigName);
        } catch (err) { status.textContent = err?.message || "删除分组失败"; }
      };

      if (delImgBtn) gBtns.append(addFeatBtn, addImgBtn, fileInp, renGroupBtn, delImgBtn, delGroupBtn);
      else gBtns.append(addFeatBtn, addImgBtn, fileInp, renGroupBtn, delGroupBtn);
      summary.append(gBtns);
    }

    const bodyBox = el("div", "mpm-fg-body");
    if (!bucket.features.length) {
      bodyBox.append(el("div", "mpm-empty", "空分组：可在维护工具中点「+添特征」从全部特征或其他分组复用添加。"));
    } else {
      for (const f of bucket.features) {
        bodyBox.append(renderFeatureRow(f, (nameCounts.get(f.feature) || 0) > 1, bucket.name));
      }
    }
    card.append(summary, bodyBox);
    return card;
  }

  function renderLibrary() {
    libList.replaceChildren();
    const all = collectAllFeatures();
    const groups = state.library.feature_groups || [];
    const totalBytes = all.reduce((sum, f) => sum + (Number(f.storage_bytes) || 0), 0);
    libSummary.textContent = all.length ? `${all.length} 特征 · ${formatBytes(totalBytes)}` : "0 特征";
    if (!all.length && !groups.length) {
      libList.append(el("div", "mpm-empty", "特征库为空。可在维护工具中点「拆分旧预设」导入，或在生图节点提取新特征。"));
      return;
    }
    const nameCounts = new Map();
    for (const f of all) {
      nameCounts.set(f.feature, (nameCounts.get(f.feature) || 0) + 1);
    }
    const buckets = buildFeatureGroupBuckets(all, groups);
    for (const bucket of buckets) {
      libList.append(renderGroupBucket(bucket, nameCounts));
    }
  }

  function renderComposer() {
    cfgTitle.textContent = state.activeConfigName
      ? `配置 · ${state.activeConfigName}${state.dirty ? " *" : ""}`
      : "当前预设组合（未选择配置）";
    const lookup = buildFeatureLookup();
    const items = state.draft.items || [];
    const compat = checkCombinationCompatibility(items, lookup);
    let totalBytes = 0;
    let totalTok = 0;
    for (const item of items) {
      const info = lookup.get(item.character ? `${item.character}/${item.feature}` : `@shared/${item.feature}`);
      if (info) {
        totalBytes += info.storage_bytes || 0;
        totalTok += info.tokens || 0;
      }
    }
    cfgSummary.textContent = `${items.length} 特征 · ${formatBytes(totalBytes)} · ${totalTok} tok`;
    if (!compat.ok) {
      compatBanner.textContent = "兼容性告警：" + compat.issues.join("；");
      compatBanner.dataset.kind = "error";
    } else if (items.length) {
      compatBanner.textContent = "组合底模一致，可直接用于生成控制、生图与重绘。";
      compatBanner.dataset.kind = "ok";
    } else {
      compatBanner.textContent = "从左侧点击「+ 组合」添加不同角色和特征。预设只保存 JSON 配置，不复制权重。";
      delete compatBanner.dataset.kind;
    }

    cfgItemsList.replaceChildren();
    if (!items.length) {
      cfgItemsList.append(el("div", "mpm-empty", "空配置：从左侧特征库点击「+ 组合」添加特征"));
      return;
    }
    items.forEach((item, index) => {
      const row = el("div", "mpm-cfg-row");
      const srcLabel = item.feature;
      const aliasInput = document.createElement("input");
      aliasInput.type = "text";
      aliasInput.className = "mpm-alias";
      aliasInput.value = item.alias || item.feature;
      aliasInput.title = "在生成控制与作用域中显示的槽位名";
      aliasInput.onchange = () => {
        item.alias = aliasInput.value.trim() || item.feature;
        state.dirty = true;
        syncWidgets();
        renderComposer();
      };
      const rmBtn = el("button", "mpm-btn mpm-mini mpm-danger", "移除");
      rmBtn.type = "button";
      rmBtn.onclick = () => {
        state.draft = removeFeatureFromConfig(state.draft, index);
        state.dirty = true;
        syncWidgets();
        renderComposer();
      };
      row.append(el("span", "mpm-cfg-src", srcLabel), el("span", "mpm-arrow", "→"), aliasInput, rmBtn);
      cfgItemsList.append(row);
    });
  }

  function fillConfigSelect() {
    const configs = state.library.preset_configs || [];
    cfgSelect.replaceChildren();
    cfgSelect.append(new Option("（选择预设配置）", ""));
    for (const c of configs) {
      cfgSelect.append(new Option(`${c.name} (${c.items.length} 特征)`, c.name));
    }
    if (state.activeConfigName && !configs.some(c => c.name === state.activeConfigName)) {
      cfgSelect.append(new Option(`${state.activeConfigName} (未保存草稿)`, state.activeConfigName));
      cfgSelect.value = state.activeConfigName;
    } else if (state.activeConfigName && configs.some(c => c.name === state.activeConfigName)) {
      cfgSelect.value = state.activeConfigName;
    } else if (!state.activeConfigName && configs.length && !state.dirty) {
      selectConfigByName(configs[0].name);
    }
  }

  async function reloadLibrary(preferredConfig = "") {
    try {
      const resp = await api.fetchApi("/moss_character/library");
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.error || `读取库失败 (HTTP ${resp.status})`);
      state.library = data;
      splitBtn.disabled = !(data.legacy_presets && data.legacy_presets.length);
      splitBtn.title = splitBtn.disabled
        ? "未发现旧版单文件 .safetensors 预设"
        : `发现 ${data.legacy_presets.length} 个旧预设可拆分`;
      fillConfigSelect();
      const target = preferredConfig || state.activeConfigName || nameWidget?.value || "";
      // Keep an unsaved draft when refreshing the library (same/no preferred config).
      const keepDraft = state.dirty && (!preferredConfig || preferredConfig === state.activeConfigName);
      if (!keepDraft && target && (data.preset_configs || []).some(c => c.name === target)) {
        selectConfigByName(target);
      } else {
        renderComposer();
      }
      renderLibrary();
      if (!status.textContent || status.textContent.startsWith("正在读取")) {
        const featCount = collectAllFeatures().length;
        status.textContent = `已加载 ${featCount} 项特征、${(data.preset_configs || []).length} 个预设配置。`;
      }
    } catch (err) {
      status.textContent = err?.message || "读取特征库失败";
    }
  }

  cfgSelect.onchange = async () => {
    const wanted = cfgSelect.value;
    if (wanted === state.activeConfigName) return;
    if (state.dirty) {
      const ok = await openConfirmDialog({
        title: "放弃未保存的修改？",
        message: `配置「${state.activeConfigName || "未命名"}」有未保存修改，切换到「${wanted || "（选择预设配置）"}」会丢弃这些修改。`,
        confirmText: "放弃并切换",
        danger: true,
      });
      if (!ok) {
        cfgSelect.value = state.activeConfigName;
        return;
      }
    }
    selectConfigByName(wanted);
  };
  function updateDraftForFeatureRename(character, oldFeature, newFeature) {
    let changed = false;
    for (const item of state.draft.items || []) {
      if ((item.character || "") === (character || "") && item.feature === oldFeature) {
        item.feature = newFeature;
        if (item.alias === oldFeature) item.alias = newFeature;
        changed = true;
      }
    }
    if (changed) {
      state.dirty = true;
      syncWidgets();
    }
  }

  function removeDraftFeature(character, feature) {
    const items = state.draft.items || [];
    const next = items.filter(item => !(
      (item.character || "") === (character || "") && item.feature === feature
    ));
    if (next.length === items.length) return;
    state.draft.items = next;
    state.draft.characters = collectCharacters(state.draft.characters, next);
    state.dirty = true;
    syncWidgets();
  }

  newCfgBtn.onclick = async () => {
    const name = await openNameDialog({
      title: "新建预设配置",
      label: "新配置名称",
      placeholder: "输入新配置名称…",
      initialValue: "",
      note: "新建的配置默认为空，创建后可从左侧特征库点击「+ 组合」自由组合特征。",
      confirmText: "创建空配置",
    });
    if (!name) return;
    state.activeConfigName = name;
    state.draft = { name, characters: [], items: [] };
    state.dirty = true;
    fillConfigSelect();
    syncWidgets();
    renderComposer();
    status.textContent = `已新建空配置「${name}」，请从左侧特征库点击「+ 组合」添加特征后点「保存配置」。`;
  };
  saveCfgBtn.onclick = async () => {
    let name = (state.activeConfigName || "").trim();
    if (!name) {
      name = (await openNameDialog({
        title: "保存预设配置",
        label: "预设配置名称",
        placeholder: "输入配置名称…",
        initialValue: "",
        confirmText: "保存",
      })) || "";
    }
    if (!name) return;
    try {
      const resp = await api.fetchApi("/moss_character/presets/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "save",
          name,
          config: {
            characters: collectCharacters(state.draft.characters, state.draft.items),
            items: state.draft.items,
          },
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.error || "保存失败");
      state.activeConfigName = name;
      state.dirty = false;
      status.textContent = `预设配置「${name}」已保存（纯 JSON 配置）。`;
      await reloadLibrary(name);
    } catch (err) {
      status.textContent = err?.message || "保存配置失败";
    }
  };
  delCfgBtn.onclick = async () => {
    if (!state.activeConfigName) return;
    const ok = await openConfirmDialog({
      title: `删除预设配置 · ${state.activeConfigName}`,
      message: `确认删除预设配置「${state.activeConfigName}」？（不会删除特征库中的特征文件）`,
      confirmText: "确认删除",
      danger: true,
      doubleConfirm: true,
    });
    if (!ok) return;
    try {
      const resp = await api.fetchApi("/moss_character/presets/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "delete", name: state.activeConfigName }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.error || "删除失败");
      const deleted = state.activeConfigName;
      state.activeConfigName = "";
      state.draft = { name: "", characters: [], items: [] };
      syncWidgets();
      status.textContent = `已删除预设配置「${deleted}」。`;
      await reloadLibrary("");
    } catch (err) {
      status.textContent = err?.message || "删除配置失败";
    }
  };
  splitBtn.onclick = () => {
    const list = state.library.legacy_presets || [];
    if (!list.length) return;
    openSplitLegacyDialog(list, async data => {
      const cfgName = data?.preset_config?.name || "";
      status.textContent = `已拆分为 ${(data?.features || []).length} 个独立特征文件，并生成配置「${cfgName}」。`;
      await reloadLibrary(cfgName);
    });
  };
  refreshBtn.onclick = () => reloadLibrary(state.activeConfigName);

  reloadLibrary(state.activeConfigName);
  return { reload: (preferred) => reloadLibrary(preferred || state.activeConfigName) };
}

app.registerExtension({
  name: "Moss.PresetManager",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_CLASS) return;
    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const res = origCreated?.apply(this, arguments);
      if (this.__mpmReady) return res;
      this.__mpmReady = true;
      const host = el("div", "mpm-host");
      const widget = this.addDOMWidget("moss_preset_manager", "MossPresetManager", host, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 520,
      });
      if (widget) widget.options = { ...(widget.options || {}), serialize: false };
      this.__mossPresetManager = mountPresetManager(this, host);
      if (Array.isArray(this.size)) {
        this.setSize([Math.max(760, this.size[0] || 0), Math.max(580, this.size[1] || 0)]);
      }
      const origConfigure = this.onConfigure;
      this.onConfigure = function (...args) {
        const configured = origConfigure?.apply(this, args);
        setTimeout(() => this.__mossPresetManager?.reload?.(), 40);
        return configured;
      };
      return res;
    };
  },
});
