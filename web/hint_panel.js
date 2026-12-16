import { app } from "../../scripts/app.js";

const STYLESHEET = new URL("./hint_panel.css", import.meta.url).href;
if (!document.querySelector(`link[data-mcr-style="${STYLESHEET}"]`)) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = STYLESHEET;
    link.dataset.mcrStyle = STYLESHEET;
    document.head.append(link);
}

const DOM_WIDGET = "moss_hint_panel";
const REPO = "mattmdjaga/segformer_b2_clothes";
const COMMAND = `huggingface-cli download ${REPO} --local-dir models/moss_parts/segformer_b2_clothes --include "*.json" "model.safetensors"`;

function createNode(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

function buildPanel(node) {
    const root = createNode("div", "mcr-hint");
    const head = createNode("div", "mcr-hint-head");
    const title = createNode("span", "mcr-hint-title", "部位识别模型（可选）");
    const refresh = createNode("button", "mcr-hint-refresh", "刷新");
    head.append(title, refresh);

    const body = createNode("div", "mcr-hint-body");
    const dot = createNode("span", "mcr-hint-dot");
    const status = createNode("span", "", "读取中…");
    const statusRow = createNode("div", "mcr-hint-row");
    statusRow.append(dot, status);

    const pathRow = createNode("div", "mcr-hint-row mcr-hint-path");
    const pathText = createNode("span", "", "");
    pathRow.append(pathText);

    const command = createNode("code", "mcr-hint-cmd");
    command.textContent = COMMAND;
    const copy = createNode("button", "mcr-hint-copy", "复制命令");
    const foot = createNode("div", "mcr-hint-foot", "");
    const hint = createNode("div", "mcr-hint-hint", "");
    const models = createNode("div", "mcr-hint-models");

    body.append(statusRow, pathRow, command, copy, models, foot, hint);
    root.append(head, body);

    const render = (info) => {
        const installed = !!(info && info.model_available);
        dot.classList.toggle("is-ok", installed);
        dot.classList.toggle("is-missing", !installed);
        status.textContent = installed ? "已安装，可直接用「模型」档" : "未安装，先把权重放到下面目录";
        const dir = info && info.model_dir ? info.model_dir : "（未安装）";
        pathText.textContent = dir;
        pathText.title = dir;
        foot.textContent = installed
            ? "模型档在 CPU 上跑，约 0.6 秒/张；CLIP 类噪声有时会被误标到袜子、扣子上，用「绘制遮罩·绘制」修。"
            : "未安装时「模型」档自动退回「精细」，不影响出图；装好后点「刷新」即可，无需重启。";
        hint.textContent = "许可证：other（ATR 数据集标注，原仓库未声明商用条款）。";
        if (installed) copy.classList.remove("is-hidden");
        models.replaceChildren();
        for (const item of (info && Array.isArray(info.backends) ? info.backends : [])) {
            const row = createNode("div", "mcr-hint-row mcr-hint-model");
            const modelDot = createNode("span", "mcr-hint-dot");
            modelDot.classList.add(item.available ? "is-ok" : "is-missing");
            const label = createNode("span", "mcr-hint-model-label", `${item.label}：${item.available ? "已装" : "未装"}`);
            label.title = item.dir || "";
            row.append(modelDot, label);
            models.append(row);
        }
    };

    const load = async () => {
        status.textContent = "读取中…";
        try {
            const response = await fetch("/moss_character/segment_info", { cache: "no-store" });
            render(response.ok ? await response.json() : null);
        } catch (error) {
            render(null);
        }
    };
    refresh.addEventListener("click", load);
    copy.addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(COMMAND);
            copy.textContent = "已复制";
            setTimeout(() => (copy.textContent = "复制命令"), 1200);
        } catch (error) {
            copy.textContent = "复制失败";
        }
    });

    load();
    node.__mossHintRefresh = load;
    return root;
}

app.registerExtension({
    name: "Moss.ReactComfy.PartsHint",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!nodeData?.name?.startsWith?.("MossPartsHint")) return;
        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated?.apply(this, arguments);
            const node = this;
            if (typeof node.__mossHintRefresh === "function") return result;
            const widget = node.addDOMWidget(DOM_WIDGET, "MossPartsHintPanel", createNode("div", "mcr-hint-host"), {
                serialize: false,
                getMinHeight: () => 268,
            });
            const root = widget.element;
            if (!(root instanceof HTMLElement)) return result;
            root.append(buildPanel(node));
            node.setSize([Math.max(node.size[0], 420), Math.max(node.size[1], 292)]);
            return result;
        };
    },
});
