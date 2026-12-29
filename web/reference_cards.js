import { LayerEditor } from "./layer_editor.js";
import { getVlmPaintEnabled, openStudio, processCard, setVlmPaintEnabled } from "./studio.js";
import { recognizeBatch } from "./batch.js";
import { app } from "../../scripts/app.js";
import { isSimple } from "./project_mode.js";
import { api } from "../../scripts/api.js";
import { hideBackingWidget } from "./preset_controls.js";
import { openSubjectSelection } from "./subject_selection.js";
import { openSubjectMaskEditor } from "./subject_mask_editor.js";
import { KNOWN_FEATURES, FEATURE_CLASSES, CLASS_NONE, fillClassOptions } from "./feature_classes.js";
import { cleanGroupName, groupCards, groupNames } from "./card_groups.js";

const STYLESHEET = new URL("./reference_cards.css", import.meta.url).href;
if (!document.querySelector(`link[data-mcr-style="${STYLESHEET}"]`)) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = STYLESHEET;
    link.dataset.mcrStyle = STYLESHEET;
    document.head.append(link);
}

const DOM_WIDGET = "moss_reference_panel";
const CARD_WIDGET = "reference_cards";
const FEATURES = KNOWN_FEATURES;
const PALETTE = ["#e2504f", "#3f7bd9", "#37a06b", "#d59a2a", "#8b5cf6", "#e06fa6", "#12a5b0", "#8a6d3b", "#5b6b7a"];
const MAX_SLOTS = 12;
const MASK_TYPES = [["paint", "绘制遮罩"], ["whole", "整图"], ["auto", "自动遮罩"]];
const MULTIVIEW_OPTIONS = [
    ["off", "多视角：关（仅原图）"],
    ["standard", "3D多视角：标准（侧视+特写）"],
    ["high", "3D多视角：高精度（全视角+特写+均衡）"],
];

function createNode(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

function parseCards(value, legacy) {
    const text = String(value || "").trim();
    const cards = new Map();
    if (!text) return cards;
    let slots = [];
    try {
        slots = JSON.parse(text);
    } catch {
        slots = [];
    }
    if (!Array.isArray(slots)) return cards;
    for (const raw of slots) {
        if (!raw || typeof raw !== "object") continue;
        const slot = Number(raw.slot);
        if (!Number.isInteger(slot) || slot < 0 || slot >= MAX_SLOTS) continue;
        const features = legacy(raw);
        // Old cards stored one card-level mask mode; features did not carry their own mode.
        if (raw.mask_mode === "whole" || raw.mask_mode === "auto") {
            for (const feature of features) feature.mode = raw.mask_mode;
        }
        const paint = typeof raw.paint === "string" ? raw.paint : "";
        cards.set(slot, {
            slot,
            file: String(raw.file || ""),
            enabled: raw.enabled !== false,
            group: cleanGroupName(raw.group),
            multiview_mode: ["off", "standard", "high"].includes(raw.multiview_mode) ? raw.multiview_mode : "off",
            subject_selection: raw.subject_selection,
            subject_backend: typeof raw.subject_backend === "string" ? raw.subject_backend : "",
            subject_quality: raw.subject_quality,
            features,
            paint,
            layers: raw.layers && typeof raw.layers === "object" && !Array.isArray(raw.layers)
                ? Object.assign(Object.create(null), raw.layers) : undefined,
            token_budget: Number(raw.token_budget) || 0,
            quality: ["fast", "standard", "fine", "model"].includes(raw.quality) ? raw.quality : "fast",
            states: raw.states || {},
            used: raw.used || {},
            resolution: Number(raw.resolution) || 0,
            part_model: typeof raw.part_model === "string" ? raw.part_model : "",
        });
    }
    return cards;
}

function fromTraits(raw) {
    if (Array.isArray(raw.features) && raw.features.length) {
        return raw.features.map((feature) => {
            const desc = String(feature.description || "").trim().slice(0, 160);
            const item = {
                name: String(feature.name || "").trim(),
                weight: Number(feature.weight ?? 1),
                savedWeight: feature.savedWeight,
                subtract: Array.isArray(feature.subtract) ? [...feature.subtract] : undefined,
                color: String(feature.color || ""),
                mode: ["paint", "whole", "auto"].includes(feature.mode) ? feature.mode : "paint",
                category: String(feature.category || "").trim(),
            };
            if (desc) item.description = desc;
            return item;
        }).filter((feature) => feature.name);
    }
    const traits = Array.isArray(raw.traits) ? raw.traits : [];
    return traits.map((trait) => ({
        name: String(trait.name || "").trim(),
        weight: Number(trait.weight) || 1,
        color: "",
        mode: "whole",
    })).filter((trait) => trait.name);
}

function serialize(cards) {
    return JSON.stringify([...cards.values()].sort((a, b) => a.slot - b.slot).map((card) => ({
        slot: card.slot,
        file: card.file,
        enabled: card.enabled,
        group: cleanGroupName(card.group),
        multiview_mode: ["off", "standard", "high"].includes(card.multiview_mode) ? card.multiview_mode : "off",
        subject_selection: card.subject_selection,
        subject_backend: card.subject_backend,
        subject_quality: card.subject_quality,
        features: card.features.map((feature) => {
            const desc = String(feature.description || "").trim().slice(0, 160);
            const item = {
                name: feature.name,
                weight: feature.weight,
                savedWeight: feature.savedWeight,
                subtract: Array.isArray(feature.subtract) ? [...feature.subtract] : undefined,
                color: feature.color,
                mode: feature.mode,
                category: String(feature.category || "").trim(),
            };
            if (desc) item.description = desc;
            return item;
        }),
        paint: card.paint,
        layers: card.layers,
        token_budget: card.token_budget,
        quality: card.quality || "fast",
        states: card.states, used: card.used, resolution: card.resolution,
        part_model: card.part_model || "",
    })));
}

function imageUrl(file) {
    if (!file) return "";
    const parts = file.replaceAll("\\", "/").split("/");
    const params = new URLSearchParams({ filename: parts.pop(), type: "input" });
    if (parts.length) params.set("subfolder", parts.join("/"));
    return api.apiURL(`/view?${params.toString()}`);
}

async function uploadOne(file) {
    const form = new FormData();
    form.append("image", file, file.name);
    form.append("type", "input");
    const response = await api.fetchApi("/upload/image", { method: "POST", body: form });
    if (!response.ok) throw new Error(`上传失败：HTTP ${response.status}`);
    const data = await response.json();
    return data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
}

function nextFreeSlot(cards) {
    let slot = 0;
    while (cards.has(slot)) slot++;
    return slot;
}

function paletteFor(index) {
    return PALETTE[index % PALETTE.length];
}

function categorySelect(feature, onChange) {
    const select = createNode("select", "mcr-mini-select mcr-feature-class");
    select.title = "自动识别时把该特征当作哪个类别；自定义角色名可选「角色」";
    fillClassOptions(select, feature?.category || "");
    select.addEventListener("change", () => {
        if (!feature) return;
        if (select.value) feature.category = select.value;
        else delete feature.category;
        onChange?.();
    });
    return select;
}

async function segmentPoints(file, points, labels) {
    let response = await api.fetchApi("/moss_character/segment_points", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file, points, labels }),
    });
    if (response.status === 404 || response.status === 405) {
        response = await api.fetchApi("/moss_character/recognize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "segment_points", file, points, labels }),
        });
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `点选抠图失败：HTTP ${response.status}`);
    return data;
}

class MaskEditor extends LayerEditor {
    constructor(card, canvas, toolbar, onClose, options) {
        super(card, canvas, toolbar, onClose, {imageUrl, paletteFor, segmentPoints, ...options});
    }
}

function hasMask(card) {
    return card.subject_selection || card.paint || Object.values(card.layers || {}).some(Boolean);
}

function createCardsWidget(node, root) {
    root.classList.add("mcr-cards-panel");
    const toolbar = createNode("div", "mcr-cards-toolbar");
    const title = createNode("span", "mcr-cards-title", "参考图片");
    const hint = createNode("span", "mcr-cards-hint", "0 张");
    const vlmWrap = createNode("label", "mcr-vlm-toggle");
    vlmWrap.title = "常开：识别参考图学习特征时自动调用文本编码器 VLM 辅助定位（支持自定义特征，配合 SAM2 精修轮廓）";
    const vlmCheck = document.createElement("input");
    vlmCheck.type = "checkbox";
    vlmCheck.checked = getVlmPaintEnabled();
    vlmCheck.addEventListener("change", () => setVlmPaintEnabled(vlmCheck.checked));
    vlmWrap.append(vlmCheck, createNode("span", "", "VLM 绘制"));
    const batch = createNode("button", "mcr-mini-btn mcr-primary", "一键识别全部");
    const upload = createNode("button", "mcr-mini-btn", "添加图片");
    toolbar.append(title, hint, createNode("span", "mcr-spacer"), vlmWrap, upload, batch);
    const progress = createNode("div", "mcr-progress");
    progress.setAttribute("role", "status");
    const report = message => progress.textContent = message;
    const studio = createNode("button", "mcr-mini-btn mcr-primary mws-open", "打开角色制作工作台");
    studio.onclick = () => {
        if (!busy) openStudio({cards, imageUrl, MaskEditor, palette:paletteFor, addFiles, sync, render, note:showUncovered});
    };
    const createChar = createNode("button", "mcr-mini-btn mcr-primary mws-open", "创建角色");
    createChar.type = "button";
    createChar.title = "提取当前参考图特征并保存到特征库（自动建立同名分组，特征按「组名+特征名」命名）";

    const createProgressBox = createNode("div", "mcr-create-progress");
    createProgressBox.hidden = true;
    createProgressBox.setAttribute("role", "status");
    createProgressBox.setAttribute("aria-live", "polite");
    const createTrack = createNode("div", "mcr-create-track");
    const createFill = createNode("div", "mcr-create-fill");
    createTrack.appendChild(createFill);
    const createMsg = createNode("div", "mcr-create-msg", "");
    createProgressBox.append(createTrack, createMsg);

    function updateCreateProgress({ state = "running", percent = 0, text = "" } = {}) {
        createProgressBox.hidden = false;
        createProgressBox.classList.toggle("is-running", state === "running");
        createProgressBox.classList.toggle("is-done", state === "done");
        createProgressBox.classList.toggle("is-error", state === "error");
        const pct = Math.max(0, Math.min(100, Number(percent) || 0));
        createFill.style.width = `${pct}%`;
        createMsg.textContent = text || "";
        createMsg.title = text || "";
    }

    function findPresetImageNode() {
        const isTarget = item =>
            item &&
            (item.comfyClass === "MossCharacterPresetImage" || item.type === "MossCharacterPresetImage") &&
            typeof item.__mossOpenCreate === "function";
        const g = node?.graph || app?.graph;
        if (node?.graph) {
            try {
                const outs = node.getOutputNodes?.(0) || [];
                const hit = outs.find(isTarget);
                if (hit) return hit;
            } catch { /* ignore */ }
        }
        if (g?._nodes) {
            try {
                const hit = g._nodes.find(isTarget);
                if (hit) return hit;
            } catch { /* ignore */ }
        }
        return null;
    }

    createChar.onclick = () => {
        if (busy) {
            updateCreateProgress({ state: "running", percent: 20, text: "当前正在处理参考图，请等待完成后再创建角色。" });
            return;
        }
        const enabledCards = [...cards.values()].filter(c => c.enabled && c.file);
        if (!enabledCards.length) {
            updateCreateProgress({ state: "error", percent: 100, text: "请先添加并启用至少一张参考图片。" });
            return;
        }
        const target = findPresetImageNode();
        if (!target) {
            updateCreateProgress({
                state: "error",
                percent: 100,
                text: "未找到「MOSS 角色预设生图」节点，请先连接或添加生图节点后再创建角色。",
            });
            return;
        }
        sync();
        try {
            target.__mossOpenCreate(updateCreateProgress);
        } catch (err) {
            updateCreateProgress({ state: "error", percent: 100, text: "打开创建角色失败：" + (err?.message || String(err)) });
        }
    };
    root.append(toolbar, studio, createChar, createProgressBox);

    const drop = createNode("div", "mcr-drop");
    drop.textContent = "拖拽图片到这里，可一次添加多张";
    root.append(drop, progress);
    drop.onclick = () => upload.click();

    const list = createNode("div", "mcr-cards-list");
    root.appendChild(list);

    const fileInput = createNode("input", "mcr-file-input");
    fileInput.type = "file";
    fileInput.accept = "image/*";
    fileInput.multiple = true;
    root.appendChild(fileInput);

    let cards = new Map();

    const widget = node.widgets?.find((item) => item.name === CARD_WIDGET);
    const hidden = widget;
    const simpleHelp = createNode("div", "mcr-progress", "启用的参考图统一提取为「主体」。可手动画蒙版、选择模型绘制，或使用整图。");
    toolbar.after(simpleHelp);
    function simpleMode() {
        if (!node?.graph) return false;
        try {
            const targets = (node.getOutputNodes?.(0) || []).filter(item => item.comfyClass === "MossCharacterPresetImage");
            return targets.length > 0 && targets.every(isSimple);
        } catch {
            return false;
        }
    }

    function cardNotice(message, inlineTarget) {
        report(message);
        if (inlineTarget) inlineTarget.textContent = message;
    }

    function cardConfirmDialog(titleText, messageText, confirmText = "确认") {
        return new Promise(resolve => {
            const dlg = createNode("dialog", "mcr-dialog");
            dlg.onkeydown = event => event.stopPropagation();
            dlg.addEventListener("click", event => event.stopPropagation());
            dlg.append(
                createNode("div", "mcr-dialog-title", titleText),
                createNode("div", "mcr-progress", messageText),
            );
            const actions = createNode("div", "mcr-dialog-actions");
            const cancelBtn = createNode("button", "mcr-mini-btn", "取消");
            const okBtn = createNode("button", "mcr-mini-btn mcr-primary", confirmText);
            cancelBtn.type = okBtn.type = "button";
            let settled = false;
            const finish = val => {
                if (settled) return;
                settled = true;
                dlg.close();
                resolve(val);
            };
            cancelBtn.onclick = () => finish(false);
            okBtn.onclick = () => finish(true);
            dlg.onclose = () => {
                if (!settled) { settled = true; resolve(false); }
                dlg.remove();
            };
            actions.append(cancelBtn, okBtn);
            dlg.appendChild(actions);
            document.body.appendChild(dlg);
            dlg.showModal();
        });
    }

    function sync() {
        if (hidden) hidden.value = serialize(cards);
        node.graph?.change?.();
        hint.textContent = `${cards.size} 张`;
        node.setDirtyCanvas?.(true, true);
    }

    function load() {
        notes.clear();
        cards = parseCards(hidden?.value || "", fromTraits);
        for (const card of cards.values()) showUncovered(card.slot,card.features.filter(f=>f.weight && card.states?.[f.name]?.startsWith("待检查")).map(f=>f.name));
        render();
    }

    function newCard(slot, file) {
        const features = ["脸", "头发", "服装"].map(name => ({ name, weight: 1, color: "", mode: "paint" }));
        return { slot, file, enabled: true, group: "", features, paint: "", token_budget: 0, quality: "model", part_model: "" };
    }
    let busy = false;
    async function locked(task) {
        if (busy) return;
        busy = true;
        list.inert = studio.disabled = createChar.disabled = batch.disabled = upload.disabled = true;
        try { await task(); }
        catch (error) { report(error.message); }
        finally { busy = list.inert = studio.disabled = createChar.disabled = batch.disabled = upload.disabled = false; }
    }
    async function addFiles(files, notify = report) {
        const list = [...files].filter((file) => file.type.startsWith("image/"));
        notify("正在上传…");
        const errors = [];
        if (list.length + cards.size > MAX_SLOTS) errors.push("最多添加 12 张，超出部分已跳过。");
        for (const file of list) {
            if (cards.size >= MAX_SLOTS) break;
            const slot = nextFreeSlot(cards);
            try {
                const name = await uploadOne(file);
                cards.set(slot, newCard(slot, name));
            } catch (error) {
                console.error("[MOSS] 上传失败", error);
                errors.push(file.name + "：" + error.message);
            }
        }
        notify(errors.join(" ") || (simpleMode() ? "已添加主体参考图。" : "已默认选择脸、头发和服装。点击「一键识别全部」生成遮罩。"));
        render();
        sync();
    }

    async function removeCardFeature(card, name) {
        if (!card.layers && card.paint) {
            try {
                const index = card.features.findIndex(item => item.name === name) + 1;
                if (index <= 0) return true;
                const image = new Image();
                image.src = card.paint.startsWith("data:") ? card.paint : "data:image/png;base64," + card.paint;
                await image.decode();
                const canvas = createNode("canvas");
                canvas.width = image.naturalWidth;
                canvas.height = image.naturalHeight;
                const ctx = canvas.getContext("2d");
                ctx.drawImage(image, 0, 0);
                const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
                const d = pixels.data;
                for (let i = 0; i < d.length; i += 4) {
                    const v = d[i];
                    d[i] = d[i + 1] = d[i + 2] = v === index ? 0 : v > index ? v - 1 : v;
                }
                card.paint = canvas.toDataURL().split(",")[1];
            } catch {
                return false;
            }
        }
        if (card.layers) delete card.layers[name];
        card.features = card.features.filter((feature) => feature.name !== name);
        for (const feature of card.features) {
            if (feature.subtract) feature.subtract = feature.subtract.filter(item => item !== name);
        }
        delete card.states?.[name];
        delete card.used?.[name];
        return true;
    }

    function featureDialog(card) {
        const dialog = createNode("dialog", "mcr-dialog");
        dialog.onkeydown = event => event.stopPropagation();
        dialog.addEventListener("click", (event) => event.stopPropagation());
        const title = createNode("div", "mcr-dialog-title", `参考图 ${card.slot + 1} 的特征`);
        dialog.appendChild(title);
        const dialogNote = createNode("div", "mcr-progress", "");
        const body = createNode("div", "mcr-dialog-body");
        body.appendChild(dialogNote);
        const categoryDefaults = new Map(card.features
            .filter(feature => feature.category)
            .map(feature => [feature.name, feature.category]));
        for (const name of new Set([...FEATURES, ...card.features.map(f => f.name)])) {
            const row = createNode("div", "mcr-check");
            function renderExtras() {
                row.querySelector(".mcr-class-wrap")?.remove();
                row.querySelector(".mcr-desc-wrap")?.remove();
                const feature = card.features.find(item => item.name === name);
                if (!feature) return;
                if (!FEATURES.includes(name)) {
                    const wrap = createNode("span", "mcr-class-wrap");
                    wrap.append(createNode("span", "mcr-label", "类别"), categorySelect(feature, sync));
                    row.append(wrap);
                }
                const descWrap = createNode("span", "mcr-desc-wrap");
                descWrap.style.flex = "1 1 180px";
                descWrap.style.display = "inline-flex";
                descWrap.style.marginLeft = "6px";
                const descInput = createNode("input", "mcr-input");
                descInput.maxLength = 160;
                descInput.placeholder = "可选视觉描述（如 红色双马尾 / golden badge）";
                descInput.title = "填写该特征的视觉描述，可提升自动识别定位精度并作为烘焙后的默认描述";
                descInput.value = String(feature.description || "");
                descInput.style.width = "100%";
                descInput.addEventListener("change", () => {
                    const val = descInput.value.trim().slice(0, 160);
                    if (val) feature.description = val;
                    else delete feature.description;
                    sync();
                });
                descWrap.append(descInput);
                row.append(descWrap);
            }
            const box = createNode("input");
            box.type = "checkbox";
            box.checked = card.features.some((feature) => feature.name === name);
            box.addEventListener("change", async () => {
                if (box.checked && card.features.length >= 8) {
                    box.checked = false;
                    cardNotice("每张图最多选择 8 个特征。", dialogNote);
                    return;
                }
                if (box.checked) {
                    if (!card.features.some((feature) => feature.name === name)) {
                        const feature = { name, weight: 1, color: "", mode: "paint" };
                        const category = categoryDefaults.get(name);
                        if (category) feature.category = category;
                        card.features.push(feature);
                    }
                } else {
                    dialog.inert = true;
                    const removed = await removeCardFeature(card, name);
                    dialog.inert = false;
                    if (!removed) {
                        box.checked = true;
                        cardNotice("无法读取遮罩，已保留原特征。", dialogNote);
                        return;
                    }
                }
                sync();
                render();
                renderExtras();
            });
            row.append(box, createNode("span", "", name));
            renderExtras();
            body.appendChild(row);
        }
        const custom = createNode("div", "mcr-row");
        const customClass = createNode("select", "mcr-mini-select mcr-feature-class");
        customClass.title = "自定义特征在自动识别时使用的类别";
        fillClassOptions(customClass, "角色");
        const input = createNode("input", "mcr-input");
        input.placeholder = "自定义特征（如人名）";
        const add = createNode("button", "mcr-mini-btn", "添加");
        add.addEventListener("click", () => {
            if (card.features.length >= 8) {
                cardNotice("每张图最多选择 8 个特征。", dialogNote);
                return;
            }
            const name = input.value.trim();
            if (name && !card.features.some((feature) => feature.name === name)) {
                const feature = { name, weight: 1, color: "", mode: "paint" };
                if (customClass.value) feature.category = customClass.value;
                card.features.push(feature);
                sync();
                render();
                dialog.close();
                featureDialog(card);
                return;
            }
            input.value = "";
        });
        custom.append(createNode("span", "mcr-label", "类别"), customClass, input, add);
        body.appendChild(custom);
        dialog.appendChild(body);
        const close = createNode("button", "mcr-mini-btn", "完成");
        close.onclick = () => dialog.close();
        dialog.onclose = () => dialog.remove();
        dialog.appendChild(close);
        document.body.appendChild(dialog);
        dialog.showModal();
    }

    function groupNameDialog(titleText, value, onSave) {
        const dialog = createNode("dialog", "mcr-dialog");
        dialog.onkeydown = event => event.stopPropagation();
        dialog.addEventListener("click", event => event.stopPropagation());
        dialog.appendChild(createNode("div", "mcr-dialog-title", titleText));
        const input = createNode("input", "mcr-input");
        input.maxLength = 32;
        input.placeholder = "分组名称（留空=不分组）";
        input.value = cleanGroupName(value);
        dialog.appendChild(input);
        const actions = createNode("div", "mcr-dialog-actions");
        const cancel = createNode("button", "mcr-mini-btn", "取消");
        cancel.type = "button";
        cancel.onclick = () => dialog.close();
        const ok = createNode("button", "mcr-mini-btn mcr-primary", "确定");
        ok.type = "button";
        const save = () => {
            const name = cleanGroupName(input.value);
            dialog.close();
            onSave?.(name);
        };
        ok.onclick = save;
        input.addEventListener("keydown", event => {
            if (event.key === "Enter") { event.preventDefault(); save(); }
        });
        actions.append(cancel, ok);
        dialog.appendChild(actions);
        dialog.onclose = () => dialog.remove();
        document.body.appendChild(dialog);
        dialog.showModal();
        input.focus();
        input.select();
    }

    function groupFeatureDialog(group, members) {
        const dialog = createNode("dialog", "mcr-dialog mcr-group-dialog");
        dialog.onkeydown = event => event.stopPropagation();
        dialog.addEventListener("click", event => event.stopPropagation());
        dialog.appendChild(createNode("div", "mcr-dialog-title", `分组「${group}」的特征 · ${members.length} 张`));
        const note = createNode("div", "mcr-progress", "组编辑只改特征设置；每张图的遮罩独立保留。");
        const rows = createNode("div", "mcr-group-rows");
        const body = createNode("div", "mcr-dialog-body");
        body.append(note, rows);

        function findFeature(card, name) {
            return card.features.find(feature => feature.name === name);
        }

        function rebuild() {
            rows.replaceChildren();
            const names = [...new Set([...FEATURES, ...members.flatMap(card => card.features.map(feature => feature.name))])];
            for (const name of names) {
                const holders = members.filter(card => findFeature(card, name));
                const row = createNode("div", "mcr-check mcr-group-feature-row");
                row.dataset.feature = name;
                const box = createNode("input");
                box.type = "checkbox";
                box.checked = holders.length > 0;
                box.indeterminate = holders.length > 0 && holders.length < members.length;
                row.append(box, createNode("span", "mcr-group-feature-name", name));

                let categorySel = null;
                const known = FEATURES.includes(name);
                if (!known) {
                    categorySel = createNode("select", "mcr-mini-select mcr-feature-class");
                    categorySel.title = "统一组内已有该特征的类别；留空则新建时不指定类别";
                    categorySel.append(new Option("类别：保持各自", "__keep__"), new Option(CLASS_NONE, ""));
                    for (const cls of FEATURE_CLASSES) categorySel.append(new Option("类：" + cls, cls));
                    const first = holders[0] ? findFeature(holders[0], name) : null;
                    const same = holders.length > 0 && holders.every(card => (findFeature(card, name)?.category || "") === (first?.category || ""));
                    categorySel.value = same ? (first?.category || "") : "__keep__";
                    categorySel.disabled = !holders.length;
                    categorySel.addEventListener("change", () => {
                        if (categorySel.value === "__keep__") return;
                        for (const card of members) {
                            const feature = findFeature(card, name);
                            if (!feature) continue;
                            if (categorySel.value) feature.category = categorySel.value;
                            else delete feature.category;
                        }
                        sync();
                        render();
                    });
                }

                const firstFeature = holders[0] ? findFeature(holders[0], name) : null;
                const weight = createNode("input", "mcr-input mcr-weight");
                weight.type = "number";
                weight.min = "0";
                weight.max = "2";
                weight.step = "0.05";
                weight.placeholder = "权重";
                weight.title = "统一权重（留空=保持各自）";
                const sameWeight = holders.length > 0 && holders.every(card => Number(findFeature(card, name)?.weight) === Number(firstFeature?.weight));
                weight.value = sameWeight ? String(firstFeature.weight) : "";
                weight.disabled = !holders.length;
                weight.addEventListener("change", () => {
                    const text = weight.value.trim();
                    if (!text) return;
                    const value = Math.max(0, Math.min(2, Number(text) || 0));
                    weight.value = String(value);
                    for (const card of holders) {
                        const feature = findFeature(card, name);
                        if (feature) feature.weight = value;
                    }
                    sync();
                    render();
                });

                const mode = createNode("select", "mcr-mini-select");
                mode.title = "统一遮罩模式（保持各自=不改）";
                mode.append(new Option("模式：保持各自", ""));
                for (const [key, text] of MASK_TYPES) mode.append(new Option(text, key));
                const sameMode = holders.length > 0 && holders.every(card => findFeature(card, name)?.mode === firstFeature?.mode);
                mode.value = sameMode ? (firstFeature?.mode || "") : "";
                mode.disabled = !holders.length;
                mode.addEventListener("change", () => {
                    if (!mode.value) return;
                    for (const card of holders) {
                        const feature = findFeature(card, name);
                        if (feature) feature.mode = mode.value;
                    }
                    sync();
                    render();
                });

                if (categorySel) row.append(categorySel);
                row.append(mode, weight);
                box.addEventListener("change", async () => {
                    if (box.checked) {
                        const missing = members.filter(card => !findFeature(card, name));
                        if (members.some(card => !findFeature(card, name) && card.features.length >= 8)) {
                            box.checked = false;
                            box.indeterminate = holders.length > 0 && holders.length < members.length;
                            cardNotice("每张图最多选择 8 个特征，已取消。", note);
                            return;
                        }
                        const category = categorySel && categorySel.value !== "__keep__" ? categorySel.value : "";
                        for (const card of missing) {
                            const feature = { name, weight: 1, color: "", mode: "paint" };
                            if (!known && category) feature.category = category;
                            card.features.push(feature);
                        }
                    } else {
                        dialog.inert = true;
                        for (const card of members) {
                            if (!findFeature(card, name)) continue;
                            if (!(await removeCardFeature(card, name))) {
                                dialog.inert = false;
                                cardNotice("无法读取遮罩，已保留原特征。", note);
                                rebuild();
                                return;
                            }
                        }
                        dialog.inert = false;
                    }
                    sync();
                    render();
                    rebuild();
                });
                rows.appendChild(row);
            }
        }

        const custom = createNode("div", "mcr-row");
        const customClass = createNode("select", "mcr-mini-select mcr-feature-class");
        customClass.title = "新增自定义特征在自动识别时使用的类别";
        fillClassOptions(customClass, "角色");
        const customInput = createNode("input", "mcr-input");
        customInput.placeholder = "自定义特征（应用到全组）";
        const customAdd = createNode("button", "mcr-mini-btn", "添加");
        customAdd.type = "button";
        customAdd.onclick = () => {
            const name = customInput.value.trim();
            if (!name) return;
            const missing = members.filter(card => !findFeature(card, name));
            if (missing.length && members.some(card => !findFeature(card, name) && card.features.length >= 8)) {
                cardNotice("每张图最多选择 8 个特征。", note);
                return;
            }
            for (const card of missing) {
                const feature = { name, weight: 1, color: "", mode: "paint" };
                const category = normalizeGroupClass(customClass.value);
                if (category) feature.category = category;
                card.features.push(feature);
            }
            customInput.value = "";
            sync();
            render();
            rebuild();
        };
        custom.append(createNode("span", "mcr-label", "类别"), customClass, customInput, customAdd);

        const actions = createNode("div", "mcr-dialog-actions");
        const close = createNode("button", "mcr-mini-btn", "完成");
        close.type = "button";
        close.onclick = () => dialog.close();
        actions.appendChild(close);
        dialog.append(body, custom, actions);
        dialog.onclose = () => dialog.remove();
        rebuild();
        document.body.appendChild(dialog);
        dialog.showModal();
    }

    async function discoverAndApplyGroupFeatures(group, members, triggerBtn) {
        const targetCards = members.filter(c => c.enabled && c.file);
        if (!targetCards.length) {
            report(group ? `分组「${group}」没有已启用的参考图，无法识别特征。` : "当前图片未加载，无法识别特征。");
            return;
        }
        const files = targetCards.map(c => c.file);
        const origLabel = triggerBtn ? triggerBtn.textContent : "识别总特征";
        if (triggerBtn) {
            triggerBtn.disabled = true;
            triggerBtn.textContent = "识别中…";
        }
        const scopeText = group ? `分组「${group}」（共 ${targetCards.length} 张）` : `参考图 ${targetCards[0].slot + 1}`;
        report(`正在逐张识别${scopeText}的可见特征并自动写入描述词…`);
        try {
            let resp = await api.fetchApi("/moss_character/discover_features", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ files, max_features: 8, per_image: true }),
            });
            if (resp.status === 404 || resp.status === 405) {
                resp = await api.fetchApi("/moss_character/recognize", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ action: "discover_features", files, max_features: 8, per_image: true }),
                });
            }
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.error || `识别特征失败 (HTTP ${resp.status})`);

            const perImageList = Array.isArray(data.per_image) ? data.per_image : [];
            const byFile = new Map();
            for (const entry of perImageList) {
                if (entry && entry.file) byFile.set(entry.file, Array.isArray(entry.features) ? entry.features : []);
            }
            const fallbackRaw = Array.isArray(data.features) ? data.features : [];

            const isRealVision = Boolean(data.backend && data.backend !== "fallback");
            const addedNames = new Set();
            const removedNames = new Set();
            let descFilledCount = 0;
            let capped = false;
            let touchedCards = 0;

            for (const card of targetCards) {
                const rawList = byFile.has(card.file) ? byFile.get(card.file) : fallbackRaw;
                const recommended = rawList.filter(f => f && f.recommended && String(f.name || "").trim());
                const chosen = (recommended.length ? recommended : rawList.slice(0, 8))
                    .map(f => ({
                        name: String(f.name || "").trim().slice(0, 24),
                        category: String(f.category || "").trim(),
                        description: String(f.description || "").trim().slice(0, 160),
                    }))
                    .filter(f => f.name);
                if (!chosen.length) continue;
                touchedCards++;
                // When a real vision model analyzed this specific image, remove unmasked default/absent features
                // (e.g. remove default "脸" on back-view images that only have a hat/hood), while preserving any masked feature!
                if (isRealVision) {
                    const detectedSet = new Set(chosen.map(c => c.name));
                    for (const old of [...card.features]) {
                        if (detectedSet.has(old.name)) continue;
                        const hasLayerMask = Boolean(card.layers && card.layers[old.name]);
                        const hasLegacyPaint = Boolean(!card.layers && card.paint);
                        if (!hasLayerMask && !hasLegacyPaint) {
                            card.features = card.features.filter(f => f.name !== old.name);
                            delete card.states?.[old.name];
                            delete card.used?.[old.name];
                            removedNames.add(old.name);
                        }
                    }
                }
                for (const item of chosen) {
                    let feat = card.features.find(f => f.name === item.name);
                    if (!feat) {
                        if (card.features.length >= 8) {
                            capped = true;
                            continue;
                        }
                        feat = { name: item.name, weight: 1, color: "", mode: "paint" };
                        card.features.push(feat);
                        addedNames.add(item.name);
                    }
                    if (!FEATURES.includes(item.name) && item.category && !feat.category) {
                        feat.category = item.category;
                    }
                    if (item.description && !feat.description) {
                        feat.description = item.description;
                        descFilledCount++;
                    }
                }
            }
            sync();
            render();
            const backendLabel = data.backend_label || data.backend || "视觉模型";
            const addedList = [...addedNames];
            const removedList = [...removedNames];
            const parts = [`已通过「${backendLabel}」逐张识别 ${touchedCards} 张图`];
            if (addedList.length) parts.push(`新增特征（${addedList.join("、")}）`);
            if (removedList.length) parts.push(`移除该视角未出现的无遮罩特征（${removedList.join("、")}）`);
            if (descFilledCount) parts.push(`自动写入 ${descFilledCount} 条描述词`);
            if (capped) parts.push("部分图片已达 8 项上限");
            report(parts.join("，") + "；可在卡片或「组编辑特征」中人工调整。");
        } catch (err) {
            report(err?.message || "识别特征失败");
        } finally {
            if (triggerBtn) {
                triggerBtn.disabled = false;
                triggerBtn.textContent = origLabel;
            }
        }
    }

    function normalizeGroupClass(value) {
        const text = String(value || "").trim();
        return FEATURE_CLASSES.includes(text) ? text : "";
    }

    const notes = new Map();

    const BACKEND_OPTIONS = [
        { id: "", short: "自动（全能模型）" },
        { id: "grounding_dino", short: "GroundingDINO + SAM2.1" },
        { id: "florence2", short: "Florence-2 + SAM2.1" },
    ];
    const backendsState = {};
    let backendsKnown = false;

    async function loadBackends() {
        if (backendsKnown) return;
        try {
            const response = await api.fetchApi("/moss_character/segment_info");
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const data = await response.json().catch(() => ({}));
            if (!Array.isArray(data.backends)) throw new Error("segment_info 返回格式不正确");
            Object.assign(backendsState, { auto: true });
            for (const item of data.backends) backendsState[item.id] = !!item.available;
            backendsKnown = true;
            render();
        } catch (error) {
            // Keep backendsKnown=false on failure: unknown != uninstalled, so options must not be disabled forever.
            console.error("[MOSS] 读取识别模型状态失败", error);
        }
    }

    function showUncovered(slot, names) {
        if (!names.length) {
            notes.delete(slot);
            return;
        }
        notes.set(slot, names);
    }

    async function autoSegment(card) {
        const {states} = await processCard(card, {use_vlm: vlmCheck.checked, report:message => {
            report("参考图 " + (card.slot+1) + " · " + message);
            sync();
        }});
        const failed = Object.keys(states).filter(name => states[name].startsWith("待检查"));
        showUncovered(card.slot, failed);
        sync();
        return failed;
    }

    function recognize(items) {
        return locked(async () => {
            try { await recognizeBatch(items.map(card =>
                card.features.some(f => f.mode !== "whole" && f.weight > 0) ? card : null
            ), autoSegment, report); }
            finally { render(); }
        });
    }
    batch.onclick = () => recognize([...cards.values()]);

    function render() {
        const simple = simpleMode();
        batch.style.display = studio.style.display = simple ? "none" : "";
        simpleHelp.style.display = simple ? "" : "none";
        list.replaceChildren();
        if (!cards.size) {
            const empty = createNode("div", "mcr-cards-empty", "还没有参考图片");
            list.appendChild(empty);
        } else if (simple) {
            for (const card of [...cards.values()].sort((a, b) => a.slot - b.slot)) list.appendChild(renderCard(card, true));
        } else {
            const grouped = groupCards([...cards.values()]);
            if (!grouped.groups.length) {
                for (const card of [...cards.values()].sort((a, b) => a.slot - b.slot)) list.appendChild(renderCard(card, false));
            } else {
                for (const bucket of grouped.groups) list.appendChild(renderGroupSection(bucket.name, bucket.cards));
                if (grouped.ungrouped.length) list.appendChild(renderGroupSection("", grouped.ungrouped));
            }
        }
        hint.textContent = `${cards.size} 张`;
    }

    function renderGroupSection(group, items) {
        const section = createNode("section", "mcr-card-group");
        const head = createNode("div", "mcr-group-head");
        head.append(createNode("strong", "mcr-group-title", group ? `分组：${group}` : "未分组"),
            createNode("span", "mcr-cards-hint", `${items.length} 张`));
        const mvSelect = createNode("select", "mcr-mini-select mcr-group-mv");
        mvSelect.title = "3D多视角增广烘焙（支持单图组与多图组：自动联动3D相机视角补齐侧视、五官高分特写与多视角权重均衡）";
        for (const [val, text] of MULTIVIEW_OPTIONS) mvSelect.append(new Option(text, val));
        const rank = { off: 0, standard: 1, high: 2 };
        let groupMv = "off";
        for (const card of items) {
            const m = card.multiview_mode || "off";
            if ((rank[m] || 0) > (rank[groupMv] || 0)) groupMv = m;
        }
        mvSelect.value = groupMv;
        mvSelect.addEventListener("change", () => {
            for (const card of items) card.multiview_mode = mvSelect.value;
            sync();
            render();
        });
        head.appendChild(mvSelect);
        if (group) {
            const edit = createNode("button", "mcr-mini-btn", "组编辑特征");
            edit.type = "button";
            edit.onclick = () => groupFeatureDialog(group, items);
            const discover = createNode("button", "mcr-mini-btn mcr-primary", "识别总特征");
            discover.type = "button";
            discover.title = "一键分析本组角色包含的所有特征并直接添加到本组（可在卡片或「组编辑特征」中人工调整）";
            discover.onclick = () => locked(() => discoverAndApplyGroupFeatures(group, items, discover));
            const rename = createNode("button", "mcr-mini-btn", "重命名");
            rename.type = "button";
            rename.onclick = () => groupNameDialog(`重命名分组「${group}」`, group, name => {
                for (const card of items) card.group = name;
                sync();
                render();
            });
            head.append(edit, discover, rename);
        }
        section.appendChild(head);
        for (const card of items) section.appendChild(renderCard(card, false));
        return section;
    }

    function renderCard(card, simple) {
        const box = createNode("div", "mcr-card");
        box.dataset.slot = String(card.slot);
        const head = createNode("div", "mcr-card-head");
        const name = createNode("span", "mcr-card-title", `参考图 ${card.slot + 1}`);
        const enabled = createNode("label", "mcr-check");
        const toggle = createNode("input");
        toggle.type = "checkbox";
        toggle.checked = card.enabled;
        toggle.addEventListener("change", () => {
            card.enabled = toggle.checked;
            sync();
        });
        enabled.append(toggle, createNode("span", "", "参与保存"));
        const remove = createNode("button", "mcr-mini-btn", "移除图片位");
        remove.addEventListener("click", async () => {
            if (hasMask(card) && !(await cardConfirmDialog("移除参考图", "确认移除这张参考图和已绘制的遮罩吗？", "确认移除"))) return;
            notes.delete(card.slot);
            cards.delete(card.slot);
            render();
            sync();
        });
        if (!simple) {
            const groupPick = createNode("label", "mcr-group-pick");
            const groupSelect = createNode("select", "mcr-mini-select mcr-card-group");
            groupSelect.title = "图片分组";
            groupSelect.append(new Option("不分组", ""));
            for (const group of groupNames([...cards.values()])) groupSelect.append(new Option(group, group));
            groupSelect.append(new Option("新建分组…", "__new__"));
            groupSelect.value = card.group || "";
            groupSelect.addEventListener("change", () => {
                const value = groupSelect.value;
                if (value === "__new__") {
                    groupSelect.value = card.group || "";
                    groupNameDialog("新建图片分组", card.group || "", name => {
                        card.group = name;
                        sync();
                        render();
                    });
                    return;
                }
                card.group = cleanGroupName(value);
                sync();
                render();
            });
            groupPick.append(createNode("span", "", "分组"), groupSelect);
            if (!card.group) {
                const mvCard = createNode("select", "mcr-mini-select mcr-card-mv");
                mvCard.title = "单图3D多视角增广烘焙（补齐3D相机侧视+高分五官特写，提升多角度还原准确度）";
                for (const [val, text] of MULTIVIEW_OPTIONS) mvCard.append(new Option(text, val));
                mvCard.value = card.multiview_mode || "off";
                mvCard.addEventListener("change", () => {
                    card.multiview_mode = mvCard.value;
                    sync();
                });
                head.append(name, groupPick, mvCard, enabled, remove);
            } else {
                head.append(name, groupPick, enabled, remove);
            }
        } else {
            head.append(name, enabled, remove);
        }
        box.appendChild(head);

        const body = createNode("div", "mcr-card-body");
        const thumb = createNode("div", "mcr-thumb");
        const imageBox = createNode("div", "mcr-thumb-box");
        if (card.file) {
            const img = createNode("img", "mcr-thumb-img");
            img.src = imageUrl(card.file);
            img.draggable = true;
            img.addEventListener("dragstart", (event) => event.dataTransfer.setData("text/plain", card.file));
            imageBox.appendChild(img);
        } else {
            imageBox.textContent = "拖拽图片到此卡片";
        }
        const replace = createNode("button", "mcr-mini-btn", "替换图片");
        replace.onclick = () => {
            const input = createNode("input");
            input.type = "file";
            input.accept = "image/*";
            input.onchange = () => locked(async () => {
                if (!input.files.length) return;
                if (hasMask(card) && !(await cardConfirmDialog("替换参考图", "替换图片会清除这张图已有的遮罩，确认继续吗？", "确认替换"))) return;
                card.file = await uploadOne(input.files[0]);
                card.paint = "";
                card.layers = undefined;
                card.subject_selection = undefined;
                for (const feature of card.features) feature.subtract = undefined;
                card.states = {}; card.used = {};
                notes.delete(card.slot);
                sync();
                render();
                report("已替换图片，请重新识别。");
            });
            input.click();
        };
        thumb.append(imageBox, replace);
        if (simple) {
            const subject = createNode("div", "mcr-card-features");
            const label = card.subject_selection?.box ? "主体 · 手动框选"
                : card.subject_selection?.mask ? "主体 · 已绘制蒙版" : "主体 · 整图";
            const controls = createNode("div", "mcr-row");
            const models = [
                ["auto", "自动（全能模型优先）"],
                ["grounding_dino", "GroundingDINO + SAM2.1（推荐）"],
                ["florence2", "Florence-2 + SAM2.1（全能定位）"],
            ].map(([key, title]) => [key, title, backendsKnown && key !== "auto" && !backendsState[key]]);
            const recognizeSubject = async (backend, quality) => {
                const input = {...card, features: [{name:"角色", weight:1, mode:"paint"}], quality,
                    part_model: backend,
                    layers: undefined, paint: "", states: {}, used: {}};
                await processCard(input, {fallback: backend === "auto"});
                const mask = input.layers?.["角色"];
                if (!mask) throw Error(input.states?.["角色"] || "未能定位角色，请手动绘制主体蒙版。");
                return {mask, backend:input.used?.["角色"]};
            };
            const storeSelection = (selection, backend, quality) => {
                card.subject_selection = selection || undefined;
                if (backend) card.subject_backend = backend;
                if (quality) card.subject_quality = quality;
                sync();
                render();
            };
            const paint = createNode("button", "mcr-mini-btn", "绘制角色");
            paint.disabled = !card.file;
            paint.onclick = () => openSubjectMaskEditor({card, imageUrl, models,
                recognize: recognizeSubject, onSave: storeSelection});
            const select = createNode("button", "mcr-mini-btn", "框选角色");
            select.disabled = !card.file;
            select.onclick = () => openSubjectSelection({
                url: imageUrl(card.file),
                initial: card.subject_selection,
                recognize: async () => (await recognizeSubject(card.subject_backend || "auto", card.subject_quality || "standard")).mask,
                onSave: storeSelection,
            });
            controls.append(paint, select);
            subject.append(createNode("span", "mcr-label", label), controls);
            body.append(thumb, subject);
            box.appendChild(body);
            return box;
        }

        const features = createNode("div", "mcr-card-features");
        const featureHead = createNode("div", "mcr-row mcr-feature-head");
        featureHead.append(createNode("span", "mcr-label", "保存的特征"), createNode("span", "mcr-label mcr-weight-label", "权重"));
        features.appendChild(featureHead);
        for (const feature of card.features) {
            const row = createNode("div", "mcr-row mcr-feature-row");
            const customFeature = !FEATURES.includes(feature.name);
            if (customFeature) row.classList.add("is-custom");
            const color = createNode("span", "mcr-feature-dot");
            color.style.background = paletteFor(card.features.indexOf(feature));
            const input = createNode("input", "mcr-input mcr-feature-name");
            input.value = feature.name;
            if (feature.description) input.title = `描述词：${feature.description}`;
            input.addEventListener("change", () => {
                const name = input.value.trim();
                const previous = feature.name;
                if (!name || card.features.some(item => item !== feature && item.name === name)) {
                    input.value = previous;
                    report("特征名不能为空或重复。");
                    return;
                }
                if (name === previous) return;
                feature.name = name;
                if (card.layers && Object.hasOwn(card.layers, previous)) {
                    card.layers = Object.assign(Object.create(null), card.layers);
                    card.layers[name] = card.layers[previous];
                    delete card.layers[previous];
                }
                for (const item of card.features)
                    if (item.subtract) item.subtract = item.subtract.map(key => key === previous ? name : key);
                card.states = {}; card.used = {};
                sync();
                render();
            });
            const weight = createNode("input", "mcr-input mcr-weight");
            weight.type = "number";
            weight.min = "0";
            weight.max = "2";
            weight.step = "0.05";
            weight.value = String(feature.weight);
            weight.addEventListener("input", () => {
                feature.weight = Number(weight.value) || 0;
                sync();
            });
            const mode = createNode("select", "mcr-mini-select");
            for (const [key, text] of MASK_TYPES) mode.add(new Option(text, key));
            mode.value = feature.mode;
            mode.onchange = () => { feature.mode = mode.value; sync(); };
            if (customFeature) {
                const options = createNode("div", "mcr-feature-options");
                options.append(categorySelect(feature, sync), mode);
                row.append(color, input, weight, options);
            } else {
                row.append(color, input, mode, weight);
            }
            features.appendChild(row);
        }
        const actions = createNode("div", "mcr-row");
            const addFeature = createNode("button", "mcr-mini-btn", "单独编辑特征");
        addFeature.title = "选择特征与编辑视觉描述";
        addFeature.addEventListener("click", () => featureDialog(card));
        const discoverOne = createNode("button", "mcr-mini-btn", "识别特征");
        discoverOne.type = "button";
        discoverOne.title = "单独识别这张图片的特征并自动补充描述词";
        discoverOne.disabled = !card.file;
        discoverOne.onclick = () => locked(() => discoverAndApplyGroupFeatures("", [card], discoverOne));
        actions.append(addFeature, discoverOne);
        features.appendChild(actions);

        const maskPanel = createNode("div", "mcr-mask-panel");
        maskPanel.classList.add("is-hidden");
        const maskCanvas = createNode("canvas", "mcr-mask-canvas");
        const maskToolbar = createNode("div", "mcr-mask-toolbar");
        const paint = createNode("button", "mcr-mini-btn", "绘制遮罩");
        paint.addEventListener("click", async () => {
            const show = maskPanel.classList.contains("is-hidden");
            maskPanel.classList.toggle("is-hidden", !show);
            paint.classList.toggle("is-active", show);
            if (show && !maskPanel.editor) {
                if (!card.file) return;
                const editor = new MaskEditor(card, maskCanvas, maskToolbar, () => { notes.delete(card.slot); sync(); });
                maskPanel.editor = editor;
                try { await editor.load(); }
                catch (error) {
                    maskPanel.editor = null;
                    maskPanel.classList.add("is-hidden");
                    paint.classList.remove("is-active");
                    report(error.message);
                }
            }
        });
        paint.disabled = !card.file || !card.features.length;
        const quality = createNode("select", "mcr-mini-select");
        for (const [value, text] of [["model", "模型"], ["fast", "快速"], ["standard", "标准"], ["fine", "精细"]]) {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = text;
            quality.appendChild(option);
        }
        quality.value = card.quality || "fast";
        quality.title = "识别精度：模型（推荐，需本地 SegFormer 权重，缺失时自动退回精细）/ 快速（规则）/ 标准（边缘对齐）/ 精细（高分辨率多轮）";
        quality.addEventListener("change", () => {
            card.quality = quality.value;
            sync();
        });
        const advanced = createNode("details", "mcr-advanced");
        advanced.append(createNode("summary", "", "识别设置"), quality);
        const backend = createNode("select", "mcr-mini-select mcr-mini-backend");
        for (const item of BACKEND_OPTIONS) {
            const option = document.createElement("option");
            option.value = item.id;
            option.textContent = item.short;
            if (item.id && backendsKnown && !backendsState[item.id]) {
                option.disabled = true;
                option.textContent = `${item.short}（未安装）`;
            }
            backend.appendChild(option);
        }
        if ([...backend.options].some((option) => option.value === (card.part_model || "") && !option.disabled)) {
            backend.value = card.part_model || "";
        } else {
            backend.value = "";
        }
        backend.title = "全能识别模型：自动优先使用 GroundingDINO / Florence-2 精准出框 + SAM2.1 像素精修（支持任意自定义特征）";
        backend.addEventListener("change", () => {
            card.part_model = backend.value;
            sync();
        });
        advanced.appendChild(backend);
        features.appendChild(advanced);
        const auto = createNode("button", "mcr-mini-btn", "自动识别");
        auto.onclick = () => recognize([card]);
        actions.appendChild(auto);
        actions.appendChild(paint);

        const viewport = createNode("div", "mcr-viewport");
        viewport.append(maskCanvas);
        maskPanel.append(maskToolbar, viewport);
        features.appendChild(maskPanel);
        if (notes.has(card.slot)) {
            features.appendChild(createNode("div", "mcr-auto-note", `未识别：${notes.get(card.slot).join("、")}（请手绘遮罩）`));
        }

        body.append(thumb, features);
        box.appendChild(body);
        return box;
    }

    fileInput.onchange = () => {
        const files = [...fileInput.files];
        fileInput.value = "";
        locked(() => addFiles(files));
    };
    upload.onclick = () => fileInput.click();
    drop.addEventListener("dragover", (event) => {
        event.preventDefault();
        drop.classList.add("is-over");
    });
    drop.addEventListener("dragleave", () => drop.classList.remove("is-over"));
    drop.addEventListener("drop", async (event) => {
        event.preventDefault();
        drop.classList.remove("is-over");
        event.stopPropagation();
        const files = [...event.dataTransfer.files];
        await locked(() => addFiles(files));
    });
    node.__mossSyncCards = sync;
    node.__mossRenderCards = render;
    const connections = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const result = connections?.apply(this, args);
        queueMicrotask(render);
        return result;
    };
    node.__mossSetCards = (value) => {
        cards = parseCards(value || "", fromTraits);
        render();
        hint.textContent = `${cards.size} 张`;
    };
    const configure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configure?.apply(this, args);
        load();
        return result;
    };
    load();
    void loadBackends();
    return root;
}

app.registerExtension({
    name: "Moss.ReactComfy.ReferenceCards",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!nodeData?.name?.startsWith?.("MossReferenceCards")) return;
        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated?.apply(this, arguments);
            const node = this;
            const widget = node.addDOMWidget(DOM_WIDGET, "MossReferencePanel", createNode("div", "mcr-host"), {
                serialize: false,
                getMinHeight: () => 620,
            });
            const root = widget.element;
            if (!(root instanceof HTMLElement)) return result;
            if (typeof node.__mossSetCards === "function") return result;
            hideBackingWidget(node.widgets?.find((w) => w.name === CARD_WIDGET));
            createCardsWidget(node, root);
            node.setSize([Math.max(node.size[0], 520), Math.max(node.size[1], 980)]);
            return result;
        };
    },
});
