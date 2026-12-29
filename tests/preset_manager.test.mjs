import test from "node:test";
import assert from "node:assert/strict";
import {
  addFeatureToConfig,
  buildFeatureGroupBuckets,
  checkCombinationCompatibility,
  formatBytes,
  removeFeatureFromConfig,
  suggestAlias,
} from "../web/preset_manager_logic.js";

test("formatBytes formats B/KB/MB/GB cleanly", () => {
  assert.equal(formatBytes(0), "0 B");
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(1024 * 50), "50.0 KB");
  assert.equal(formatBytes(1024 ** 3 * 1.5), "1.5 GB");
});

test("suggestAlias qualifies colliding feature names with character name", () => {
  const existing = [{ character: "诺姆", feature: "服装", alias: "服装" }];
  assert.equal(suggestAlias(existing, "小樱", "服装"), "小樱·服装");
  assert.equal(suggestAlias(existing, "小樱", "帽子"), "帽子");
});

test("addFeatureToConfig and removeFeatureFromConfig maintain character list", () => {
  let cfg = { name: "混搭", characters: [], items: [] };
  cfg = addFeatureToConfig(cfg, { character: "诺姆", feature: "角色" });
  cfg = addFeatureToConfig(cfg, { character: "小樱", feature: "服装" });
  // Duplicate (character, feature) is ignored.
  cfg = addFeatureToConfig(cfg, { character: "小樱", feature: "服装" });
  assert.equal(cfg.items.length, 2);
  assert.deepEqual(cfg.characters, ["诺姆", "小樱"]);

  cfg = removeFeatureFromConfig(cfg, 1);
  assert.equal(cfg.items.length, 1);
  assert.deepEqual(cfg.characters, ["诺姆"]);
});

test("checkCombinationCompatibility detects checkpoint mismatch and missing feature", () => {
  const lookup = new Map([
    ["诺姆/角色", { compatibility: { checkpoint_sha256: "a", adapter_sha256: "x", inference_dtype: "bf16" } }],
    ["小樱/服装", { compatibility: { checkpoint_sha256: "b", adapter_sha256: "x", inference_dtype: "bf16" } }],
  ]);
  const mismatch = checkCombinationCompatibility(
    [
      { character: "诺姆", feature: "角色", alias: "角色" },
      { character: "小樱", feature: "服装", alias: "服装" },
    ],
    lookup
  );
  assert.equal(mismatch.ok, false);
  assert.equal(mismatch.issues.length, 1);

  const missing = checkCombinationCompatibility(
    [{ character: "诺姆", feature: "帽子", alias: "帽子" }],
    lookup
  );
  assert.equal(missing.ok, false);
});

test("buildFeatureGroupBuckets supports reusable many-to-many membership, empty groups, and preview wrap", () => {
  const groups = [
    { name: "日常装", previews: ["input:a.png", "input:b.png"], active_preview: 3, members: ["小樱/头发", "小樱/服装"] },
    { name: "战斗服", previews: [], active_preview: 0, members: ["小樱/头发"] },
    { name: "空分组", previews: [], active_preview: 0, members: [] },
  ];
  const features = [
    { character: "小樱", feature: "头发", groups: ["日常装", "战斗服"], storage_bytes: 1000 },
    { character: "小樱", feature: "服装", groups: ["日常装"], storage_bytes: 2000 },
    { character: "小樱", feature: "徽章", groups: [], storage_bytes: 500 },
  ];
  const buckets = buildFeatureGroupBuckets(features, groups);
  assert.equal(buckets.length, 4);
  assert.equal(buckets[0].name, "日常装");
  assert.equal(buckets[0].features.length, 2);
  assert.equal(buckets[0].total_bytes, 3000);
  assert.equal(buckets[0].active_preview, 1);
  // Same feature "小樱/头发" is reused in "战斗服"!
  assert.equal(buckets[1].name, "战斗服");
  assert.equal(buckets[1].features.length, 1);
  assert.equal(buckets[1].features[0].feature, "头发");
  assert.equal(buckets[2].name, "空分组");
  assert.equal(buckets[2].features.length, 0);
  assert.equal(buckets[3].name, "");
  assert.equal(buckets[3].features.length, 3);
  assert.equal(buckets[3].total_bytes, 3500);
});
