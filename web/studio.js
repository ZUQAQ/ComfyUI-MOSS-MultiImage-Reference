import { api } from "../../scripts/api.js";
import { studioLayout } from "./studio_layout.js";
import { recognizeFeatures } from "./recognize.js";
import { KNOWN_FEATURES, normalizeClass } from "./feature_classes.js";

const models = {
    auto: "自动（全能模型优先）",
    grounding_dino: "GroundingDINO + SAM2.1（推荐 · 精准检测）",
    florence2: "Florence-2 + SAM2.1（全能视觉定位）",
};
const VLM_STORAGE_KEY = "moss_vlm_mask_paint_enabled";

export function getVlmPaintEnabled() {
    try {
        const saved = globalThis.localStorage?.getItem(VLM_STORAGE_KEY);
        // Default ON (always-on toggle unless explicitly disabled by user)
        return saved === null ? true : saved !== "false";
    } catch {
        return true;
    }
}

export function setVlmPaintEnabled(enabled) {
    try {
        globalThis.localStorage?.setItem(VLM_STORAGE_KEY, enabled ? "true" : "false");
    } catch { /* ignore storage restrictions */ }
}
const active = card => card.features.filter(f => f.weight > 0 && f.mode !== "whole").map(f => f.name);
const success = value => value?.endsWith("成功");
const el = (tag, text, css) => {
    const item = document.createElement(tag);
    if (text) item.textContent = text;
    if (css) item.className = css;
    return item;
};

export function cardStatus(card) {
    const names = active(card);
    if (!card.file || !card.enabled) return "todo";
    if (!names.length) return card.features.some(f => f.weight > 0) ? "done" : "todo";
    if (names.some(n => card.states?.[n]?.startsWith("待检查"))) return "check";
    return names.every(n => (card.layers?.[n] || (!card.layers && card.paint)) && success(card.states?.[n])) ? "done" : "todo";
}

export async function processCard(card, options = {}) {
    const names = active(card);
    const order = card.features.map(f => f.name);
    if (order.some(n => !n) || new Set(order).size !== order.length) throw Error("请检查空白或重复特征名");
    const classes = Object.fromEntries(card.features
        .map(feature => [feature.name, normalizeClass(feature.category)])
        .filter(([, category]) => category));
    const descriptions = Object.fromEntries(card.features
        .map(feature => [feature.name, String(feature.description || "").trim()])
        .filter(([, desc]) => desc));
    const used = Object.create(null);
    const useVlm = options.use_vlm !== undefined ? Boolean(options.use_vlm) : getVlmPaintEnabled();
    const result = await recognizeFeatures(names, async (features, retry) => {
        const response = await api.fetchApi("/moss_character/recognize", {
            method: "POST", headers: {"Content-Type":"application/json"},
            body: JSON.stringify({ file:card.file, order, features, paint:card.paint, layers:card.layers, independent:true,
                classes,
                descriptions,
                use_vlm: useVlm,
                backend: Object.hasOwn(models, card.part_model) ? card.part_model : "auto",
                quality:retry ? "fine" : card.quality === "model" ? "standard" : card.quality,
                resolution:card.resolution || 0, retry, fallback:options.fallback !== false })
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw Error(data.error || "识别请求失败 " + response.status);
        if (data.layers) { card.layers = data.layers; card.paint = ""; }
        else if (data.paint) card.paint = data.paint;
        const baseLabel = models[data.backend] || data.backend;
        const vlmTag = data.vlm_used ? " + VLM" : "";
        for (const name of features) used[name] = baseLabel + vlmTag;
        return data;
    }, {...options, report(message, states) {
        card.states = states;
        card.used = used;
        options.report?.(message);
    }});
    card.states = result.states;
    return result;
}

export function openStudio({cards, imageUrl, MaskEditor, palette, addFiles, sync, render, note}) {
    const dialog = studioLayout();
    const ui = Object.fromEntries([...dialog.querySelectorAll("[data-id]")].map(e => [e.dataset.id,e]));
    const all = () => Array.from(cards.values()).sort((a,b) => a.slot-b.slot);
    const selected = new Set(all().filter(c => c.enabled && c.file));
    let current = [...selected][0] || all()[0], busy = false, paused = false, stop = false, resume;
    let editing = false, version = 0, editor;
    const settings = dialog.querySelector(".mws-settings");
    const say = message => { ui.status.title = ui.status.textContent = message; };
    const setProgress = n => {
        ui.progress.setAttribute("aria-valuenow", Math.round(n));
        ui.progressBar.style.width = n + "%";
    };
    const visible = () => all().filter(c => {
        const group = ui.group.value;
        const inGroup = group === "all" || String(c.group || "") === group;
        return inGroup && (ui.filter.value === "all" || cardStatus(c) === ui.filter.value);
    });
    const updateCount = () => {
        ui.count.textContent = "已选 " + selected.size + " / " + cards.size;
        ui.start.disabled = busy || !selected.size;
    };
    const setBusy = value => {
        busy = value;
        settings.inert = ui.gallery.inert = busy;
        for (const key of ["edit","clearCard","clearGroup","filter","group","selectGroup","all","invert","importFiles","folder","save","done"]) {
            if (ui[key]) ui[key].disabled = busy;
        }
        ui.pause.disabled = ui.stop.disabled = !busy;
        ui.pause.textContent = "暂停";
        updateCount();
    };
    function gallery() {
        const list = visible();
        ui.gallery.replaceChildren();
        for (const card of list) {
            const tile = el("div", "", "mws-tile");
            tile.tabIndex = 0;
            tile.onkeydown = e => {
                if (e.target === tile && e.key === "Enter") select(card, editing);
            };
            tile.classList.toggle("is-current", current === card);
            const img = el("img");
            if (card.file) img.src = imageUrl(card.file);
            img.alt = card.file || "无图片";
            const box = el("input");
            box.type = "checkbox";
            box.checked = selected.has(card);
            box.disabled = !card.enabled || !card.file;
            box.setAttribute("aria-label", "选择参考图 " + (card.slot + 1));
            box.onclick = e => e.stopPropagation();
            box.onchange = () => { box.checked ? selected.add(card) : selected.delete(card); updateCount(); };
            const state = cardStatus(card);
            const label = !card.enabled ? "已停用" : {done:"已完成", check:"待检查", todo:"待处理"}[state];
            const caption = el("small", (card.slot+1)+" · "+label+(card.group ? " · "+card.group : ""));
            caption.dataset.state = state;
            tile.append(img,box,caption);
            tile.onclick = () => { if (card !== current) select(card, editing); };
            tile.ondblclick = () => { if (card.file && card.features.length) select(card,true); };
            ui.gallery.append(tile);
        }
        if (!list.length) ui.gallery.append(el("span", cards.size ? "暂无匹配图片" : "添加图片或拖入此处"));
        updateCount();
    }
    function results() {
        ui.results.replaceChildren();
        if (!current) return;
        const card = current;
        card.features.forEach((f,i) => {
            const text = !f.weight ? "不参与" : f.mode === "whole" ? "整图" :
                card.states?.[f.name] || ((card.layers?.[f.name] || (!card.layers && card.paint)) ? "已有遮罩 · 未校验" : "待处理");
            const row = el("div", "", "mws-row");
            const dot = el("span","","mcr-feature-dot");
            dot.style.background = palette(i);
            const detail = el("span", text);
            detail.dataset.state = success(text) ? "done" : text.startsWith("待检查") ? "check" : "";
            row.append(dot,el("strong",f.name),detail,el("small",card.used?.[f.name]));
            if (!busy && (text.startsWith("待检查") || !f.weight)) {
                const mark = el("button", f.weight ? "未出现" : "恢复", "mws-btn");
                mark.onclick = () => {
                    if (f.weight) { f.savedWeight = f.weight; f.weight = 0; }
                    else f.weight = f.savedWeight || 1;
                    sync(); results(); gallery();
                };
                row.append(mark);
            }
            ui.results.append(row);
        });
    }
    function studioConfirm(titleText, messageText, confirmText = "确认清除") {
        return new Promise(resolve => {
            const box = el("dialog", "", "mcr-dialog");
            box.onkeydown = e => e.stopPropagation();
            box.append(
                el("div", titleText, "mcr-dialog-title"),
                el("p", messageText, "mws-hint"),
            );
            const actions = el("div", "", "mcr-dialog-actions");
            const cancelBtn = el("button", "取消", "mws-btn");
            const okBtn = el("button", confirmText, "mws-btn mws-btn-primary");
            cancelBtn.type = okBtn.type = "button";
            let settled = false;
            const finish = val => {
                if (settled) return;
                settled = true;
                box.close();
                resolve(val);
            };
            cancelBtn.onclick = () => finish(false);
            okBtn.onclick = () => finish(true);
            box.onclose = () => {
                if (!settled) { settled = true; resolve(false); }
                box.remove();
            };
            actions.append(cancelBtn, okBtn);
            box.append(actions);
            document.body.append(box);
            box.showModal();
        });
    }
    function clearCardMasks(card) {
        if (!card) return false;
        const had = Boolean(
            card.paint ||
            card.subject_selection ||
            (card.layers && Object.values(card.layers).some(Boolean)) ||
            (card.states && Object.keys(card.states).length) ||
            (card.used && Object.keys(card.used).length)
        );
        card.paint = "";
        card.layers = Object.create(null);
        card.states = {};
        card.used = {};
        delete card.subject_selection;
        note(card.slot, []);
        return had;
    }
    function flush(discardEditor = false) {
        if (discardEditor && editor) editor.dirty = false;
        editor?.destroy();
        editor = null;
    }
    async function preview() {
        const token = ++version;
        const card = current;
        ui.title.title = ui.title.textContent = card ? (card.slot+1)+" · "+(card.file || "无图片") : "预览";
        ui.edit.disabled = busy || !card?.file || !card.features.length;
        if (ui.clearCard) ui.clearCard.disabled = busy || !card?.file;
        if (ui.clearGroup) ui.clearGroup.disabled = busy || !all().length;
        ui.edit.textContent = editing ? "完成编辑" : "编辑遮罩";
        ui.edit.classList.toggle("mws-btn-primary", editing);
        dialog.classList.toggle("is-editing", editing);
        ui.view.hidden = editing;
        ui.drawingTools.hidden = ui.drawingPanel.hidden = !editing;
        ui.drawingTools.replaceChildren();
        ui.drawingLayers.replaceChildren();
        ui.drawingStatus.replaceChildren();
        ui.stage.replaceChildren();
        ui.stage.classList.toggle("editing", editing);
        results();
        if (!card?.file) { ui.stage.append(el("span","选择图片以预览遮罩")); return; }
        if (!editing && ui.view.value === "original") {
            const img = el("img");
            img.src = imageUrl(card.file);
            ui.stage.append(img);
            return;
        }
        const canvas = el("canvas");
        const toolbar = el("div","","mcr-mask-toolbar");
        const isEditing = editing;
        const instance = new MaskEditor(card, canvas, isEditing ? ui.drawingTools : toolbar, () => {
            sync(); gallery(); results();
        }, isEditing ? {layersPanel: ui.drawingLayers, statusPanel: ui.drawingStatus, fitViewport: ui.stage} : undefined);
        instance.readOnly = !isEditing;
        instance.maskOnly = !isEditing && ui.view.value === "mask";
        ui.stage.append(canvas);
        if (isEditing) editor = instance;
        else canvas.style.pointerEvents = "none";
        try { await instance.load(); }
        catch (error) {
            instance.destroy();
            if (token !== version) return;
            ui.stage.replaceChildren(el("span", error.message));
            throw error;
        }
        if (token !== version) { instance.destroy(); return; }
    }
    function multiviewTargets() {
        const g = ui.group.value;
        if (g && g !== "all") return all().filter(c => String(c.group || "") === g);
        if (current?.group) return all().filter(c => String(c.group || "") === current.group);
        if (selected.size) return all().filter(c => selected.has(c));
        return current ? [current] : [];
    }
    function syncMultiviewSelect() {
        if (!ui.multiview) return;
        const targets = multiviewTargets();
        const rank = { off: 0, standard: 1, high: 2 };
        let mv = "off";
        for (const c of targets) {
            const m = c.multiview_mode || "off";
            if ((rank[m] || 0) > (rank[mv] || 0)) mv = m;
        }
        ui.multiview.value = mv;
    }
    function select(card, edit=false) {
        flush();
        current = card;
        editing = Boolean(edit && card?.file && card.features.length);
        syncMultiviewSelect();
        gallery();
        preview().catch(err => say(err.message));
    }
    const choices = new Map();
    function addChoice(name, checked) {
        if (choices.has(name)) return;
        const label = el("label");
        const box = el("input"); box.type="checkbox"; box.checked = checked;
        box.onchange = () => { ui.applyFeatures.checked = true; };
        choices.set(name,box);
        label.append(box,el("span",name));
        ui.features.append(label);
    }
    const defaults = current ? active(current) : ["脸","头发","服装"];
    for (const name of KNOWN_FEATURES) addChoice(name, defaults.includes(name));
    const syncMode = () => {
        const byGroup = ui.byGroup.checked;
        ui.features.hidden = byGroup;
        ui.applyFeatures.closest(".mws-check").hidden = byGroup;
        ui.hint.textContent = byGroup
            ? "按组处理：每张图使用自己已设置的特征与类别。选好分组后点「全选本组」（或只勾选单张）再点「开始处理」。"
            : "统一特征模式：勾选要识别的特征，其他特征权重会置零；只填空白，保留已有遮罩。每张最多 8 项。";
    };
    ui.byGroup.onchange = syncMode;
    syncMode();
    for (const [key,label] of Object.entries(models)) ui.model.add(new Option(label,key));
    ui.model.value = Object.hasOwn(models,current?.part_model) ? current.part_model : "auto";
    ui.quality.value = ["fast","standard","fine"].includes(current?.quality) ? current.quality : "standard";
    ui.resolution.value = String(current?.resolution || 0);
    if (ui.useVlm) {
        ui.useVlm.checked = getVlmPaintEnabled();
        ui.useVlm.onchange = () => setVlmPaintEnabled(ui.useVlm.checked);
    }
    api.fetchApi("/moss_character/segment_info").then(r=>r.json()).then(data=>{
        const installed = new Set(["auto", ...data.backends.filter(b=>b.available).map(b=>b.id)]);
        for (const option of ui.model.options) if (!installed.has(option.value)) {
            if (option.selected) ui.model.value="auto";
            option.disabled = true; option.textContent += "（未安装）";
        }
        if (ui.useVlmLabel && data.vlm) {
            ui.useVlmLabel.textContent = data.vlm.available
                ? `VLM 语义辅助绘制（常开 · ${data.vlm.label}）`
                : "VLM 语义辅助绘制（常开 · 自动复用编码器/外部API）";
        }
    }).catch(()=>say("无法读取模型列表，可用规则识别"));
    ui.filter.onchange = () => { selected.clear(); for(const c of visible()) if(c.enabled && c.file) selected.add(c); select([...selected][0]); };
    function refreshGroups() {
        const currentGroup = ui.group.value || "all";
        const names = [...new Set(all().map(card => String(card.group || "")).filter(Boolean))].sort();
        ui.group.replaceChildren(new Option("全部分组", "all"), ...names.map(name => new Option("分组：" + name, name)));
        ui.group.value = names.includes(currentGroup) ? currentGroup : "all";
    }
    refreshGroups();
    ui.group.onchange = () => { selected.clear(); for(const c of visible()) if(c.enabled && c.file) selected.add(c); select([...selected][0]); syncMultiviewSelect(); };
    if (ui.multiview) {
        ui.multiview.onchange = () => {
            const targets = multiviewTargets();
            if (!targets.length) return;
            for (const c of targets) c.multiview_mode = ui.multiview.value;
            sync();
            const scopeName = ui.group.value !== "all" ? `分组「${ui.group.value}」`
                : current?.group ? `分组「${current.group}」` : `已选 ${targets.length} 张参考图`;
            const label = ui.multiview.options[ui.multiview.selectedIndex]?.textContent || ui.multiview.value;
            say(`已为${scopeName}设置多视角烘焙：${label}`);
        };
    }
    ui.selectGroup.onclick = () => {
        selected.clear();
        for (const c of visible()) if (c.enabled && c.file) selected.add(c);
        gallery();
        select([...selected][0] || current);
    };
    for (const action of ["all","invert"]) ui[action].onclick = () => {
        for (const c of visible()) if (c.enabled && c.file) {
            if (action === "invert" && selected.has(c)) selected.delete(c); else selected.add(c);
        }
        gallery();
    };
    ui.edit.onclick = () => select(current,!editing);
    if (ui.clearCard) {
        ui.clearCard.onclick = async () => {
            if (busy || !current?.file) return;
            const ok = await studioConfirm(
                "清除单图遮罩",
                `确认清除「${current.slot + 1} · ${current.file}」的全部特征遮罩吗？此操作不可撤销。`,
                "确认清除"
            );
            if (!ok) return;
            flush(true);
            clearCardMasks(current);
            sync();
            render();
            select(current, editing);
            say(`已清除第 ${current.slot + 1} 张图的全部遮罩`);
        };
    }
    if (ui.clearGroup) {
        ui.clearGroup.onclick = async () => {
            if (busy) return;
            const g = ui.group.value;
            let targets = [];
            let scopeLabel = "";
            if (g && g !== "all") {
                targets = all().filter(c => String(c.group || "") === g);
                scopeLabel = `分组「${g}」（${targets.length} 张图）`;
            } else if (selected.size) {
                targets = all().filter(c => selected.has(c));
                scopeLabel = `已勾选的 ${targets.length} 张图`;
            } else {
                targets = visible();
                scopeLabel = `当前列表的 ${targets.length} 张图`;
            }
            if (!targets.length) {
                say("没有可清除遮罩的图片");
                return;
            }
            const ok = await studioConfirm(
                "清除组遮罩",
                `确认清除${scopeLabel}的全部特征遮罩吗？此操作不可撤销。`,
                "确认清除全部"
            );
            if (!ok) return;
            const touchesCurrent = current && targets.includes(current);
            if (touchesCurrent) flush(true);
            for (const c of targets) clearCardMasks(c);
            sync();
            render();
            select(current, editing);
            say(`已清除${scopeLabel}的全部遮罩`);
        };
    }
    ui.retry.onchange = () => { ui.fallback.disabled = !ui.retry.checked; };
    ui.view.onchange = () => select(current);
    async function importList(files) {
        if (busy || !files.length) return;
        const old = new Set(all());
        select(current); setBusy(true);
        try {
            await addFiles(files,say);
            const added = all().filter(c=>!old.has(c));
            for (const c of added) selected.add(c);
            ui.filter.value = "all";
            select(added[0] || current);
        } catch (err) { say(err.message); }
        finally { setBusy(false); }
    }
    for (const key of ["folder","importFiles"]) ui[key].onclick = () => {
        const input = el("input"); input.type="file"; input.multiple=true; input.accept="image/*";
        if (key === "folder") input.webkitdirectory=true;
        input.onchange = () => importList([...input.files]);
        input.click();
    };
    dialog.ondragover = e => {e.preventDefault(); e.stopPropagation();};
    dialog.ondrop = e => {e.preventDefault(); e.stopPropagation(); importList([...e.dataTransfer.files]);};
    const checkpoint = async () => {
        if (paused && !stop) await new Promise(resolve => {resume=resolve;});
        return !stop;
    };
    ui.pause.onclick = () => {
        paused = !paused;
        ui.pause.textContent = paused ? "继续" : "暂停";
        say(paused ? "当前请求完成后暂停" : "继续处理");
        if (!paused) resume?.();
    };
    ui.stop.onclick = () => { stop=true; paused=false; resume?.(); say("当前请求完成后停止"); ui.pause.disabled=true; };
    ui.start.onclick = async () => {
        const queue = all().filter(c=>selected.has(c));
        if (!queue.length || busy) return;
        const byGroup = ui.byGroup.checked;
        const chosen = [...choices].filter(([,box])=>box.checked).map(([name])=>name);
        if (!byGroup && ui.applyFeatures.checked && (!chosen.length || queue.some(c=>new Set([...c.features.map(f=>f.name),...chosen]).size>8))) {
            say("请选择特征，每张图含保留的原图层最多 8 项"); return;
        }
        flush(); editing=false;
        paused=stop=false; setBusy(true); setProgress(0);
        let done=0, skipped=0, check=0, count=0;
        try {
            for (const card of queue) {
                if (!await checkpoint()) break;
                const before = active(card).join("\n");
                if (!byGroup && ui.applyFeatures.checked) {
                    for (const f of card.features) {
                        if (chosen.includes(f.name)) {
                            f.weight ||= f.savedWeight || 1;
                        }
                        else if (f.weight) { f.savedWeight=f.weight; f.weight=0; }
                    }
                    for (const name of chosen) if (!card.features.some(f=>f.name===name)) {
                        card.features.push({name,weight:1,color:"",mode:"paint"});
                    }
                }
                const unchanged = before===active(card).join("\n") && card.part_model===ui.model.value &&
                    card.quality===ui.quality.value && card.resolution===Number(ui.resolution.value);
                if (!active(card).length || (ui.skip.checked && unchanged && cardStatus(card)==="done")) {
                    skipped++; count++; setProgress(count/queue.length*100); sync(); continue;
                }
                card.quality=ui.quality.value; card.part_model=ui.model.value; card.resolution=Number(ui.resolution.value);
                select(card);
                const report = message => {
                    say((count+1)+"/"+queue.length+" · "+message);
                    results(); gallery(); sync();
                    if (message.endsWith("完成")) preview().catch(e=>say(e.message));
                };
                try {
                    const result = await processCard(card,{use_vlm:ui.useVlm ? ui.useVlm.checked : getVlmPaintEnabled(),retry:ui.retry.checked,fallback:ui.fallback.checked,checkpoint,report});
                    if (result.stopped) break;
                } catch (error) {
                    card.states = Object.fromEntries(active(card).map(n=>[n,"待检查 · "+error.message]));
                }
                if (cardStatus(card)==="done") done++; else check++;
                count++; setProgress(100*count/queue.length); sync();
            }
            say((stop?"已停止":"处理结束")+" · 完成 "+done+" 张 · 待检查 "+check+" 张 · 跳过 "+skipped+" 张");
        } catch (err) { say(err.message); }
        finally { setBusy(false); select(current); sync(); }
    };
    dialog.onkeydown = e => e.stopPropagation();
    dialog.oncancel = e => { if (busy) e.preventDefault(); };
    if (ui.save) {
        ui.save.onclick = () => {
            if (busy) return;
            editor?.commit?.();
            for (const card of all()) note(card.slot, active(card).filter(n => card.states?.[n]?.startsWith("待检查")));
            sync();
            render();
            say("已保存当前修改");
        };
    }
    ui.done.onclick = () => dialog.close();
    dialog.onclose = () => {
        flush(); version++;
        for (const card of all()) note(card.slot,active(card).filter(n=>card.states?.[n]?.startsWith("待检查")));
        sync(); render(); dialog.remove();
    };
    document.body.append(dialog); dialog.showModal();
    setBusy(false); select(current);
}
