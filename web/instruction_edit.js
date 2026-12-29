// web/instruction_edit.js — MOSS 指令改图：多轮对话界面、@特征引入与外部 API 配置
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { hideBackingWidget } from "./preset_controls.js";
import { getConnectedPresetConfigNode, getPresetConfigSnapshot } from "./preset_manager.js";

const NODE_CLASS = "MossInstructionEdit";
const STYLE_URL = new URL("./instruction_edit.css", import.meta.url).href;

function ensureStyle() {
  if (typeof document === "undefined") return;
  if (!document.querySelector(`link[data-moss-ie="${STYLE_URL}"]`)) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = STYLE_URL;
    link.dataset.mossIe = STYLE_URL;
    document.head.append(link);
  }
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function imageUrlForRef(ref) {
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

function loadHistory(widget) {
  try {
    const data = JSON.parse(widget?.value || "[]");
    return Array.isArray(data) ? data.filter(x => x && typeof x === "object") : [];
  } catch {
    return [];
  }
}

function mountInstructionEdit(node, host) {
  ensureStyle();
  const widget = name => node.widgets?.find(w => w.name === name);
  const instrW = widget("instruction");
  const baseW = widget("base_file");
  const histW = widget("history_json");
  const urlW = widget("api_base_url");
  const keyW = widget("api_key");
  const modelW = widget("api_model");
  const prefixW = widget("filename_prefix");
  const sessionW = widget("session_id");

  for (const w of [instrW, baseW, histW, urlW, keyW, modelW, prefixW, sessionW]) hideBackingWidget(w);
  const getSessionId = () => (sessionW?.value || "default").trim() || "default";

  const root = el("div", "mie-root");
  root.setAttribute("role", "region");
  root.setAttribute("aria-label", "MOSS 指令改图");
  host.append(root);

  // Header
  const head = el("div", "mie-head");
  const baseLabel = el("span", "mie-base-label", "底图：未选择（可连入上游图片或点右侧选图）");
  const latestBtn = el("button", "mie-btn", "用最近成图");
  const uploadBtn = el("button", "mie-btn", "上传底图");
  const apiToggle = el("button", "mie-btn", "外部 API");
  const clearHistBtn = el("button", "mie-btn", "清空对话");
  for (const b of [latestBtn, uploadBtn, apiToggle, clearHistBtn]) b.type = "button";
  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/*";
  fileInput.hidden = true;
  head.append(baseLabel, latestBtn, uploadBtn, apiToggle, clearHistBtn, fileInput);

  // Collapsible External OpenAI-Compatible API Settings
  const apiDrawer = el("div", "mie-api-drawer");
  apiDrawer.hidden = true;
  const apiGrid = el("div", "mie-api-grid");
  const mkField = (label, backing, type, placeholder) => {
    const f = el("label", "mie-field", label);
    const inp = document.createElement("input");
    inp.type = type;
    inp.placeholder = placeholder;
    inp.value = backing?.value || "";
    inp.addEventListener("keydown", e => e.stopPropagation());
    inp.addEventListener("input", () => {
      if (!backing) return;
      backing.value = inp.value;
      backing.callback?.(backing.value);
      node.graph?.change?.();
    });
    f.append(inp);
    return { f, inp };
  };
  const fUrl = mkField("API Base URL（留空用内置编码器）", urlW, "text", "https://api.openai.com/v1 或 http://127.0.0.1:11434/v1");
  // Security best practice (JS-STORAGE-001): never persist plaintext API keys into serialized workflow JSON or PNG tEXt chunks.
  const keyField = el("label", "mie-field", "API Key（仅存会话内存，不写入工作流）");
  const keyInp = document.createElement("input");
  keyInp.type = "password";
  keyInp.autocomplete = "off";
  keyInp.placeholder = "sk-... 或配置 MOSS_VLM_API_KEY";
  keyInp.addEventListener("keydown", e => e.stopPropagation());
  let keyTimer = null;
  let hasSessionKey = false;
  async function pushSessionApiKey(rawKey) {
    try {
      const resp = await api.fetchApi("/moss_character/instruction_api_key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: getSessionId(), api_key: rawKey }),
      });
      const data = await resp.json();
      if (resp.ok) {
        hasSessionKey = Boolean(data?.configured);
        keyInp.placeholder = hasSessionKey ? "已存入会话内存（留空即清空）" : "sk-... 或配置 MOSS_VLM_API_KEY";
      }
    } catch { /* ignore offline preview */ }
  }
  keyInp.addEventListener("input", () => {
    if (keyW && keyW.value) {
      keyW.value = "";
      keyW.callback?.("");
    }
    clearTimeout(keyTimer);
    const val = keyInp.value;
    keyTimer = setTimeout(() => { void pushSessionApiKey(val); }, 260);
  });
  keyField.append(keyInp);
  const fKey = { f: keyField, inp: keyInp };
  const fModel = mkField("模型名", modelW, "text", "gpt-4o-mini / qwen2.5vl:7b");
  apiGrid.append(fUrl.f, fKey.f, fModel.f);
  apiDrawer.append(apiGrid);

  apiToggle.onclick = () => {
    const open = apiDrawer.hidden;
    apiDrawer.hidden = !open;
    apiToggle.classList.toggle("is-active", open);
  };

  // Main Split: Left Active Image Preview | Right Multi-turn Chat History
  const main = el("div", "mie-main");
  const previewBox = el("div", "mie-preview");
  const chatBox = el("div", "mie-chat");
  main.append(previewBox, chatBox);

  // @Feature Quick Chips
  const chipsRow = el("div", "mie-chips");

  // Bottom Chat Input
  const composer = el("div", "mie-composer");
  const input = el("textarea", "mie-input");
  input.placeholder = "例如：把外套换成红色皮衣，戴上(小樱/帽子) [锁:脸] [幅度:0.65]（可选 :权重 / @前景、(-特征名)、/全局）";
  input.setAttribute("aria-label", "改图指令");
  input.value = instrW?.value || "";
  input.addEventListener("keydown", e => {
    e.stopPropagation();
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runBtn.click();
    }
  });
  input.addEventListener("input", () => {
    if (!instrW) return;
    instrW.value = input.value;
    instrW.callback?.(instrW.value);
    node.graph?.change?.();
  });

  const sendCol = el("div", "mie-send-col");
  const runBtn = el("button", "mie-btn mie-primary", "执行改图");
  runBtn.type = "button";
  runBtn.title = "执行本轮指令改图 (Ctrl+Enter)";
  runBtn.onclick = () => {
    if (!input.value.trim()) {
      status.textContent = "请先输入改图指令。";
      input.focus();
      return;
    }
    if (instrW) {
      instrW.value = input.value;
      instrW.callback?.(instrW.value);
    }
    status.textContent = "已提交本轮指令改图…";
    app.queuePrompt?.(0);
  };
  sendCol.append(runBtn);
  composer.append(input, sendCol);

  const status = el("div", "mie-status", "语法：(特征名) 默认权重 1.0，可选 (特征名:1.2@前景) / (-特征名) / [锁:脸] / [幅度:0.6] / /全局。");
  root.append(head, apiDrawer, main, chipsRow, composer, status);

  function setBaseFile(ref) {
    if (!baseW) return;
    baseW.value = ref || "";
    baseW.callback?.(baseW.value);
    node.graph?.change?.();
    renderPreview();
  }

  function renderPreview() {
    previewBox.replaceChildren();
    const ref = baseW?.value || "";
    if (!ref) {
      baseLabel.textContent = "底图：使用连线输入或点击选图";
      previewBox.append(el("div", "mie-preview-empty", "可连入「生图输出」，或点上方「用最近成图 / 上传底图」开始多轮改图"));
      return;
    }
    baseLabel.textContent = `当前底图：${ref}`;
    const img = document.createElement("img");
    img.src = imageUrlForRef(ref);
    img.alt = ref;
    previewBox.append(img);
  }

  function renderChips() {
    chipsRow.replaceChildren();
    let features = [];
    if (node?.graph) {
      try {
        const mgr = getConnectedPresetConfigNode(node, "preset_config");
        const snap = mgr ? getPresetConfigSnapshot(mgr) : null;
        if (snap?.items?.length) {
          features = [...new Set(snap.items.map(i => i.alias || i.feature).filter(Boolean))];
        }
      } catch {
        features = [];
      }
    }
    if (!features.length) return;
    chipsRow.append(el("span", "mie-base-label", "引入特征："));
    for (const feat of features.slice(0, 10)) {
      const chip = el("button", "mie-chip", `+ (${feat})`);
      chip.type = "button";
      chip.title = `插入 (${feat})（默认权重 1.0，可按需补 :权重 或 @前景/@远景）`;
      chip.onclick = () => {
        const cur = input.value.trim();
        input.value = cur ? `${cur} (${feat})` : `加上(${feat})`;
        input.dispatchEvent(new Event("input"));
        input.focus();
      };
      chipsRow.append(chip);
    }
  }

  function renderHistory() {
    chatBox.replaceChildren();
    const list = loadHistory(histW);
    if (!list.length) {
      chatBox.append(el("div", "mie-preview-empty", "暂无改图轮次。输入指令执行后，这里会记录每轮结果并支持随时回退。"));
      return;
    }
    const plannerLabels = { clip_vlm: "内置编码器", external_api: "外部 API", rules_fallback: "离线规则" };
    list.forEach((turn, idx) => {
      const card = el("div", "mie-turn");
      const h = el("div", "mie-turn-head");
      h.append(el("span", "mie-turn-user", `#${idx + 1} ${turn.instruction || ""}`));
      const meta = el("div", "mie-turn-meta");
      meta.append(
        el("span", "mie-badge", plannerLabels[turn.planner_used] || turn.planner_used || "自动"),
        el("span", "mie-badge", turn.effective_scope === "global" ? "全局" : "局部")
      );
      if (turn.output_ref) {
        const revertBtn = el("button", "mie-btn", "用此轮为底图");
        revertBtn.type = "button";
        revertBtn.onclick = () => {
          setBaseFile(turn.output_ref);
          status.textContent = `已切换回第 #${idx + 1} 轮结果作为底图，可继续对话修改。`;
        };
        meta.append(revertBtn);
      }
      h.append(meta);

      const b = el("div", "mie-turn-body");
      if (turn.output_ref) {
        const thumb = document.createElement("img");
        thumb.className = "mie-turn-thumb";
        thumb.src = imageUrlForRef(turn.output_ref);
        thumb.alt = `Turn ${idx + 1}`;
        b.append(thumb);
      }
      b.append(el("div", "mie-turn-summary", turn.summary || "已完成本轮改图"));
      card.append(h, b);
      chatBox.append(card);
    });
    chatBox.scrollTop = chatBox.scrollHeight;
  }

  latestBtn.onclick = async () => {
    try {
      const resp = await api.fetchApi("/moss_character/scope_library?kind=output");
      const data = await resp.json();
      const first = data?.images?.[0]?.key || data?.images?.[0]?.ref;
      if (!first) {
        status.textContent = "输出目录还没有成图，请先生成一张图片或点击上传。";
        return;
      }
      setBaseFile(first);
      status.textContent = `已载入最近成图：${first}`;
    } catch (err) {
      status.textContent = err?.message || "读取最近成图失败";
    }
  };

  uploadBtn.onclick = () => fileInput.click();
  fileInput.onchange = async () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (!file) return;
    try {
      const form = new FormData();
      form.append("image", file);
      form.append("type", "input");
      form.append("overwrite", "true");
      const resp = await api.fetchApi("/upload/image", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok || !data?.name) throw new Error("上传底图失败");
      const sub = data.subfolder ? `${data.subfolder}/` : "";
      setBaseFile(`input:${sub}${data.name}`);
      status.textContent = `已上传底图：${data.name}`;
    } catch (err) {
      status.textContent = err?.message || "上传底图失败";
    }
  };

  clearHistBtn.onclick = async () => {
    if (histW) {
      histW.value = "[]";
      histW.callback?.("[]");
    }
    node.graph?.change?.();
    renderHistory();
    try {
      await api.fetchApi("/moss_character/instruction_context", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "clear", session_id: getSessionId() }),
      });
    } catch { /* ignore */ }
    status.textContent = "已清空对话历史（含硬盘上下文）。";
  };

  async function hydrateFromDisk() {
    try {
      const resp = await api.fetchApi(`/moss_character/instruction_context?session_id=${encodeURIComponent(getSessionId())}&limit=16`);
      const data = await resp.json();
      if (resp.ok && data?.has_api_key) {
        hasSessionKey = true;
        fKey.inp.placeholder = "已载入会话/环境变量密钥（不写入工作流）";
      }
      if (!loadHistory(histW).length && resp.ok && Array.isArray(data?.turns) && data.turns.length && histW) {
        histW.value = JSON.stringify(data.turns);
        histW.callback?.(histW.value);
        renderHistory();
      }
    } catch { /* ignore */ }
  }

  node.__mossSyncInstructionEdit = () => {
    if (document.activeElement !== input && instrW) input.value = instrW.value || "";
    if (urlW && document.activeElement !== fUrl.inp) fUrl.inp.value = urlW.value || "";
    // Migrate any legacy workflow-embedded api_key into process memory and scrub it from serialized widget state.
    if (keyW && keyW.value) {
      const migrated = keyW.value;
      keyW.value = "";
      keyW.callback?.("");
      void pushSessionApiKey(migrated);
    }
    if (modelW && document.activeElement !== fModel.inp) fModel.inp.value = modelW.value || "";
    renderPreview();
    renderChips();
    renderHistory();
  };

  const origExecuted = node.onExecuted;
  node.onExecuted = function (output) {
    const res = origExecuted?.apply(this, arguments);
    const savedRef = output?.moss_instruction_saved?.[0];
    const plan = output?.moss_instruction_plan?.[0];
    if (savedRef) {
      const nextHist = loadHistory(histW);
      nextHist.push({
        instruction: instrW?.value || input.value || "",
        output_ref: savedRef,
        summary: plan?.summary || "",
        planner_used: plan?.planner_used || "",
        effective_scope: plan?.effective_scope || "local",
      });
      if (histW) {
        histW.value = JSON.stringify(nextHist.slice(-16));
        histW.callback?.(histW.value);
      }
      setBaseFile(savedRef);
      renderHistory();
      const ctxHint = plan?.context_source === "disk" ? "（上下文：硬盘读取）" : "";
      status.textContent = (plan?.summary ? `完成：${plan.summary}` : "本轮改图完成，已自动设为下一轮底图。") + ctxHint;
    }
    return res;
  };

  node.__mossOnPresetConfigChanged = () => renderChips();

  const origConnectionsChange = node.onConnectionsChange;
  node.onConnectionsChange = function (...args) {
    const res = origConnectionsChange?.apply(this, args);
    queueMicrotask(renderChips);
    return res;
  };

  node.__mossSyncInstructionEdit();
  void hydrateFromDisk();
}

app.registerExtension({
  name: "MOSS.InstructionEdit",
  nodeCreated(node) {
    if (node.comfyClass !== NODE_CLASS) return;
    if (node.__mossInstructionEditMounted) return;
    node.__mossInstructionEditMounted = true;
    const host = el("div", "mie-host");
    node.addDOMWidget("moss_instruction_edit_panel", "MossInstructionEditPanel", host, {
      serialize: false,
      getMinHeight: () => 460,
    });
    mountInstructionEdit(node, host);
    node.setSize([Math.max(node.size?.[0] || 0, 620), Math.max(node.size?.[1] || 0, 620)]);
  },
});
