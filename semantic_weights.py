"""Experimental prompt-based weighting using the existing MOSS text encoder."""
import re

import torch
import torch.nn.functional as F

FEATURE_ALIASES = {
    "person": ["人物", "人物主体", "角色", "角色主体", "主体", "character", "person", "subject"],
    "hat": ["帽子", "帽", "贝雷帽", "鸭舌帽", "hat", "cap", "beret"],
    "glasses": ["眼镜", "墨镜", "glasses", "sunglasses"],
    "scarf": ["围巾", "scarf"],
    "earrings": ["耳环", "耳饰", "earrings"],
    "necklace": ["项链", "necklace"],
    "bag": ["背包", "手提包", "bag", "backpack", "handbag"],
    "face": ["脸", "面部", "五官", "face"],
    "hair": ["头发", "发型", "hair", "hairstyle"],
    "garment": ["服装", "衣服", "服饰", "garment", "clothing", "outfit"],
}
ACCESSORIES = {"hat", "glasses", "scarf", "earrings", "necklace", "bag"}
CLAUSE_SPLIT = re.compile(r"[，,。.;；!！?？\n]+")
HAS_CJK = re.compile(r"[\u3400-\u9fff]")
PERSON_IN_SCENE = re.compile(r"少女|女孩|男孩|女人|男人|女士|男士|人物|角色|少年|模特|\b(?:woman|man|girl|boy|person|character|model)\b", re.I)
PRODUCT_ONLY = re.compile(r"商品摄影|商品图|产品摄影|静物|product (?:photo|photography|shot)|still life", re.I)
SEMANTIC_THRESHOLD = 0.12


def _extract_ids(tokens):
    if len(tokens) != 1 or "qwen35_9b" not in tokens:
        raise ValueError("实验调权需要 MOSS-Image Qwen 3.5 文本编码器。")
    return [token[0] for chunk in tokens["qwen35_9b"] for token in chunk]


def _encode(clip, text, empty_ids, cache):
    if text in cache:
        return cache[text]
    tokens = clip.tokenize(text)
    ids = _extract_ids(tokens)
    start = 0
    while start < min(len(ids), len(empty_ids)) and ids[start] == empty_ids[start]:
        start += 1
    end, empty_end = len(ids), len(empty_ids)
    while end > start and empty_end > start and ids[end - 1] == empty_ids[empty_end - 1]:
        end -= 1
        empty_end -= 1
    cond = clip.encode_from_tokens(tokens, return_dict=True)["cond"]
    if cond.ndim != 3 or cond.shape[0] != 1 or not start < end <= cond.shape[1]:
        raise ValueError("无法定位 MOSS 文本编码器的内容 Token。")
    rows = F.normalize(cond[0, start:end].float(), dim=-1)
    vector = F.normalize(rows.mean(dim=0), dim=0).cpu()
    if not vector.isfinite().all():
        raise ValueError("MOSS 语义向量包含无效数值。")
    cache[text] = vector
    return vector


def _alias_pattern(aliases):
    terms = [re.escape(a) if HAS_CJK.search(a) else r"\b" + re.escape(a) + r"s?\b"
             for a in sorted(aliases, key=len, reverse=True) if a != "帽"]
    return "(?:" + "|".join(terms) + ")"


def _explicit_state(clauses, aliases):
    pattern = _alias_pattern(aliases)
    negative = re.compile(r"(?:没有戴|没戴|未戴|不戴|不穿|没有|无|without\s+|no\s+|not wearing\s+)[^，。\s]{0,4}" + pattern, re.I)
    replacement = re.compile(r"(?:另一[顶个件条副双只]|换成|替换成|another\s+|a different\s+)[^，。]{0,6}" + pattern, re.I)
    separate = re.compile(r"拿着|手里|手中|桌上|桌子上|摘下|holding|on the table|takes? off|remov", re.I)
    if any(replacement.search(clause) for clause in clauses):
        return "replace"
    if any(separate.search(c) and re.search(pattern, negative.sub("", c), re.I) for c in clauses):
        return "mention"
    if any(negative.search(clause) for clause in clauses):
        return "absent"
    if any(re.search(pattern, clause, re.I) for clause in clauses):
        return "mention"
    return None


def _custom_aliases(name: str) -> list[str]:
    cleaned = str(name or "").strip()
    if not cleaned:
        return []
    out = [cleaned]
    for sep in ("/", ":", "·", "_"):
        if sep in cleaned:
            tail = cleaned.rsplit(sep, 1)[-1].strip()
            if tail and tail not in out:
                out.append(tail)
    return out


@torch.inference_mode()
def recommend_weights(clip, prompt, feature_names):
    cache = {}
    empty_ids = _extract_ids(clip.tokenize(""))
    clauses = [c.strip() for c in CLAUSE_SPLIT.split(prompt) if c.strip()]
    cjk = bool(HAS_CJK.search(prompt))
    encode = lambda text: _encode(clip, text, empty_ids, cache)
    vectors = [encode(c[:512]) for c in clauses[:16]]
    neutral = encode("街道风景" if cjk else "street scenery") if vectors else None
    result = {}
    for name in dict.fromkeys(feature_names):
        custom = _custom_aliases(name)
        kind = next(
            (
                kind
                for kind, aliases in FEATURE_ALIASES.items()
                if any(cand.casefold() in aliases for cand in custom)
            ),
            None,
        )
        aliases = list(dict.fromkeys([*FEATURE_ALIASES.get(kind, []), *custom]))
        descriptor = next((alias for alias in aliases if bool(HAS_CJK.search(alias)) == cjk), custom[-1] if custom else name)
        difference = encode(descriptor) - neutral if vectors else None
        score = max((float(torch.dot(vector, difference)) for vector in vectors), default=None)
        state = _explicit_state(clauses, aliases)
        if state in {"absent", "replace"}:
            coefficient, reason = 0.0, "明确排除" if state == "absent" else "明确替换"
        elif kind == "person" and PRODUCT_ONLY.search(prompt) and not PERSON_IN_SCENE.search(prompt):
            coefficient, reason = 0.0, "仅拍摄物品"
        elif kind not in ACCESSORIES:
            coefficient, reason = 1.0, "默认保留"
        elif state == "mention":
            coefficient = round(0.5 + min(max(score or 0.0, 0.0), 0.4) * 0.5, 3)
            reason = "明确提及，按编码分数微调"
        elif score is not None and score >= SEMANTIC_THRESHOLD:
            coefficient, reason = round(min(score, 0.4), 3), "编码器匹配"
        else:
            coefficient, reason = 0.0, "未找到足够证据"
        result[name] = {"coefficient": coefficient, "reason": reason, "score": score}
    return result

