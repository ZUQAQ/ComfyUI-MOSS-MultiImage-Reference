// Feature classes shared by the reference-card editor and the studio.
export const FEATURE_CLASSES = [
    "角色", "脸", "头发", "服装", "帽子", "眼睛", "嘴唇", "眉毛", "鼻子", "配饰", "鞋",
];

export const KNOWN_FEATURES = [
    "角色", "脸", "头发", "服装", "帽子", "眼睛", "嘴唇", "眉毛", "鼻子", "配饰", "鞋",
    "场景", "画风", "区域",
];

export const CLASS_NONE = "无类别（仅手动）";

export function normalizeClass(value) {
    const text = typeof value === "string" ? value.trim() : "";
    return FEATURE_CLASSES.includes(text) ? text : "";
}

export function fillClassOptions(select, current = "", { noneLabel = CLASS_NONE, prefix = "" } = {}) {
    select.append(new Option(noneLabel, ""));
    for (const name of FEATURE_CLASSES) select.append(new Option(prefix + name, name));
    select.value = normalizeClass(current);
    return select;
}
