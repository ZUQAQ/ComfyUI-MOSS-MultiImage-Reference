import { api } from "../../scripts/api.js";
import { studioLayout } from "./studio_layout.js";
import { recognizeFeatures } from "./recognize.js";

const models = {auto:"自动推荐", clothes:"衣服解析 · SegFormer", rules:"规则识别", face:"面部解析", birefnet:"前景抠图 · BiRefNet", sam2:"SAM2 精修"};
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
    const used = Object.create(null);
    const result = await recognizeFeatures(names, async (features, retry) => {
        const response = await api.fetchApi("/moss_character/recognize", {
            method: "POST", headers: {"Content-Type":"application/json"},
            body: JSON.stringify({ file:card.file, order, features, paint:card.paint, layers:card.layers, independent:true,
                backend:card.part_model || (card.quality === "model" ? "auto" : "rules"),
                quality:retry ? "fine" : card.quality === "model" ? "standard" : card.quality,
                resolution:card.resolution || 0, retry, fallback:options.fallback !== false })
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw Error(data.error || "识别请求失败 " + response.status);
        if (data.layers) { card.layers = data.layers; card.paint = ""; }
        else if (data.paint) card.paint = data.paint;
        for (const name of features) used[name] = models[data.backend] || data.backend;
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
    const tools = el("div", "", "mcr-mask-toolbar");
    ui.stage.before(tools);
    const say = message => { ui.status.title = ui.status.textContent = message; };
    const setProgress = n => {
        ui.progress.setAttribute("aria-valuenow", Math.round(n));
        ui.progressBar.style.width = n + "%";
    };
    const visible = () => all().filter(c => ui.filter.value === "all" || cardStatus(c) === ui.filter.value);
    const updateCount = () => {
        ui.count.textContent = "已选 " + selected.size + " / " + cards.size;
        ui.start.disabled = busy || !selected.size;
    };
    const setBusy = value => {
        busy = value;
        settings.inert = ui.gallery.inert = busy;
        for (const key of ["edit","filter","all","invert","importFiles","folder","done"]) ui[key].disabled = busy;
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
                if (e.target === tile && e.key === "Enter") select(card);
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
            const caption = el("small", (card.slot+1)+" · "+label);
            caption.dataset.state = state;
            tile.append(img,box,caption);
            tile.onclick = () => { if (card !== current) select(card); };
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
    function flush() {
        editor?.destroy();
        editor = null;
    }
    async function preview() {
        const token = ++version;
        const card = current;
        ui.title.title = ui.title.textContent = card ? (card.slot+1)+" · "+(card.file || "无图片") : "预览";
        ui.edit.disabled = busy || !card?.file || !card.features.length;
        ui.edit.textContent = editing ? "完成编辑" : "编辑遮罩";
        ui.view.disabled = editing;
        tools.replaceChildren();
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
        const instance = new MaskEditor(card,canvas,toolbar,() => {
            sync(); gallery(); results();
        });
        instance.readOnly = !editing;
        instance.maskOnly = !editing && ui.view.value === "mask";
        await instance.load();
        if (token !== version) { instance.destroy(); return; }
        if (editing) { editor = instance; tools.append(toolbar); }
        else canvas.style.pointerEvents = "none";
        ui.stage.append(canvas);
    }
    function select(card, edit=false) {
        flush();
        current = card;
        editing = edit;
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
        label.append(box,el("span",name)); ui.features.append(label);
    }
    const defaults = current ? active(current) : ["脸","头发","服装"];
    for (const name of ["脸","头发","服装","角色","眼睛","嘴唇","眉毛","鼻子","配饰","帽子","鞋",...all().flatMap(c=>c.features.map(f=>f.name))])
        addChoice(name, defaults.includes(name));
    const custom = el("input","","mws-select"); custom.placeholder="自定义特征";
    const plus = el("button","添加","mws-btn");
    plus.onclick = () => {
        const name = custom.value.trim();
        if (name) { addChoice(name,true); choices.get(name).checked=true; ui.applyFeatures.checked=true; custom.value=""; }
    };
    const customRow = el("div","","mws-row"); customRow.append(custom,plus);
    ui.features.after(customRow);
    for (const [key,label] of Object.entries(models)) ui.model.add(new Option(label,key));
    ui.model.value = Object.hasOwn(models,current?.part_model) ? current.part_model : "auto";
    ui.quality.value = ["fast","standard","fine"].includes(current?.quality) ? current.quality : "standard";
    ui.resolution.value = String(current?.resolution || 0);
    api.fetchApi("/moss_character/segment_info").then(r=>r.json()).then(data=>{
        const installed = new Set(["auto","rules",...data.backends.filter(b=>b.available).map(b=>b.id)]);
        if (data.face_available) installed.add("face");
        for (const option of ui.model.options) if (!installed.has(option.value)) {
            if (option.selected) ui.model.value="auto";
            option.disabled = true; option.textContent += "（未安装）";
        }
    }).catch(()=>say("无法读取模型列表，可用规则识别"));
    ui.filter.onchange = () => { selected.clear(); for(const c of visible()) if(c.enabled && c.file) selected.add(c); select([...selected][0]); };
    for (const action of ["all","invert"]) ui[action].onclick = () => {
        for (const c of visible()) if (c.enabled && c.file) {
            if (action === "invert" && selected.has(c)) selected.delete(c); else selected.add(c);
        }
        gallery();
    };
    ui.edit.onclick = () => select(current,!editing);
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
        const chosen = [...choices].filter(([,box])=>box.checked).map(([name])=>name);
        if (ui.applyFeatures.checked && (!chosen.length || queue.some(c=>new Set([...c.features.map(f=>f.name),...chosen]).size>8))) {
            say("请选择特征，每张图含保留的原图层最多 8 项"); return;
        }
        flush(); editing=false;
        paused=stop=false; setBusy(true); setProgress(0);
        let done=0, skipped=0, check=0, count=0;
        try {
            for (const card of queue) {
                if (!await checkpoint()) break;
                const before = active(card).join("\n");
                if (ui.applyFeatures.checked) {
                    for (const f of card.features) {
                        if (chosen.includes(f.name)) f.weight ||= f.savedWeight || 1;
                        else if (f.weight) { f.savedWeight=f.weight; f.weight=0; }
                    }
                    for (const name of chosen) if (!card.features.some(f=>f.name===name))
                        card.features.push({name,weight:1,color:"",mode:"paint"});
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
                    const result = await processCard(card,{retry:ui.retry.checked,fallback:ui.fallback.checked,checkpoint,report});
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
    ui.done.onclick = () => dialog.close();
    dialog.onclose = () => {
        flush(); version++;
        for (const card of all()) note(card.slot,active(card).filter(n=>card.states?.[n]?.startsWith("待检查")));
        sync(); render(); dialog.remove();
    };
    document.body.append(dialog); dialog.showModal();
    setBusy(false); select(current);
}



