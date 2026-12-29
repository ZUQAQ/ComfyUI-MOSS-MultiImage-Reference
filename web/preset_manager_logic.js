// Pure helpers for MOSS 预设管理 (unit-tested in Node 24).

export function formatBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = n;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value >= 100 || idx === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[idx]}`;
}

export function suggestAlias(items, character, feature) {
  const used = new Set((items || []).map(item => String(item?.alias || item?.feature || "").trim()));
  if (!used.has(feature)) return feature;
  if (character) {
    const qualified = `${character}·${feature}`;
    if (!used.has(qualified)) return qualified;
  }
  for (let i = 2; i < 100; i += 1) {
    const candidate = `${feature}_${i}`;
    if (!used.has(candidate)) return candidate;
  }
  return `${feature}_${Date.now()}`;
}

export function addFeatureToConfig(config, featureEntry) {
  const items = Array.isArray(config?.items) ? config.items.map(item => ({ ...item })) : [];
  const character = String(featureEntry?.character || "").trim();
  const feature = String(featureEntry?.feature || "").trim();
  if (!feature) return { ...config, items };
  const duplicate = items.some(item => item.character === character && item.feature === feature);
  if (duplicate) return { ...config, items };
  const alias = suggestAlias(items, character, feature);
  items.push({
    character,
    feature,
    alias,
    enabled: true,
    weight: 1.0,
    prompt: "",
  });
  const characters = collectCharacters(config?.characters, items);
  return { ...config, characters, items };
}

export function removeFeatureFromConfig(config, index) {
  const items = Array.isArray(config?.items) ? config.items.filter((_, i) => i !== index) : [];
  const characters = collectCharacters([], items);
  return { ...config, characters, items };
}

export function collectCharacters(existing, items) {
  const out = [];
  const seen = new Set();
  for (const name of [...(existing || []), ...(items || []).map(i => i?.character)]) {
    const clean = String(name || "").trim();
    if (clean && !seen.has(clean)) {
      seen.add(clean);
      out.push(clean);
    }
  }
  return out;
}

export function featureKeyOf(f) {
  const c = String(f?.character || "").trim();
  const n = String(f?.feature || "").trim();
  return c ? `${c}/${n}` : `@shared/${n}`;
}

export function buildFeatureGroupBuckets(features, groups) {
  const buckets = [];
  const byName = new Map();
  const featByKey = new Map();
  for (const f of features || []) featByKey.set(featureKeyOf(f), f);

  const groupedKeys = new Set();
  for (const g of groups || []) {
    const name = String(g?.name || "").trim();
    if (!name || byName.has(name)) continue;
    const previews = Array.isArray(g?.previews) ? g.previews.filter(Boolean) : [];
    const rawIdx = Number(g?.active_preview ?? 0);
    const active_preview = previews.length
      ? ((Number.isFinite(rawIdx) ? Math.trunc(rawIdx) : 0) % previews.length + previews.length) % previews.length
      : 0;
    const members = Array.isArray(g?.members) ? g.members.filter(Boolean) : [];
    const bucket = { name, previews, active_preview, members, features: [], total_bytes: 0 };
    for (const key of members) {
      const f = featByKey.get(key);
      if (!f) continue;
      bucket.features.push(f);
      bucket.total_bytes += Number(f?.storage_bytes) || 0;
      groupedKeys.add(key);
    }
    byName.set(name, bucket);
    buckets.push(bucket);
  }

  const ungrouped = { name: "", previews: [], active_preview: 0, members: [], features: [], total_bytes: 0 };
  for (const f of features || []) {
    const key = featureKeyOf(f);
    const explicitGroups = Array.isArray(f?.groups) && f.groups.length
      ? f.groups
      : (String(f?.group || "").trim() ? [String(f.group).trim()] : []);
    if (explicitGroups.length) {
      for (const rawG of explicitGroups) {
        const gname = String(rawG || "").trim();
        if (!gname) continue;
        let bucket = byName.get(gname);
        if (!bucket) {
          bucket = { name: gname, previews: [], active_preview: 0, members: [], features: [], total_bytes: 0 };
          byName.set(gname, bucket);
          buckets.push(bucket);
        }
        if (!bucket.features.some(item => featureKeyOf(item) === key)) {
          bucket.features.push(f);
          bucket.total_bytes += Number(f?.storage_bytes) || 0;
        }
        groupedKeys.add(key);
      }
    } else if (!groupedKeys.has(key)) {
      ungrouped.features.push(f);
      ungrouped.total_bytes += Number(f?.storage_bytes) || 0;
    }
  }
  if (ungrouped.features.length) buckets.push(ungrouped);
  return buckets;
}

export function checkCombinationCompatibility(items, featureLookup) {
  const issues = [];
  let ref = null;
  let refLabel = "";
  for (const item of items || []) {
    const key = item.character ? `${item.character}/${item.feature}` : `@shared/${item.feature}`;
    const info = featureLookup.get(key);
    const label = item.alias || item.feature;
    if (!info) {
      issues.push(`缺少特征文件：${item.character ? item.character + "/" : ""}${item.feature}`);
      continue;
    }
    const compat = info.compatibility || {};
    if (!ref) {
      ref = compat;
      refLabel = label;
    } else {
      for (const field of ["checkpoint_sha256", "adapter_sha256", "inference_dtype"]) {
        if (compat[field] !== ref[field]) {
          issues.push(`「${label}」与「${refLabel}」适配底模/适配器不一致`);
          break;
        }
      }
    }
  }
  return { ok: issues.length === 0, issues };
}
