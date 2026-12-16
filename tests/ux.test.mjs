// tests/ux.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { recognizeBatch } from "../web/batch.js";
import { quickModes, aspectModes } from "../web/quick_modes.js";

// 简单假 DOM：仅覆盖 quick_modes 用到的 createElement/appendChild/addEventListener/click
function installFakeDom() {
  const make = (tag) => {
    const node = {
      tagName: tag.toUpperCase(),
      children: [],
      listeners: {},
      textContent: "",
      className: "",
      type: "",
      appendChild(child) { this.children.push(child); return child; },
      addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
      click() { for (const fn of this.listeners.click || []) fn(); },
    };
    return node;
  };
  globalThis.document = { createElement: make };
  return () => { delete globalThis.document; };
}

const card = (over = {}) => ({ enabled: true, file: "a.png", features: ["x"], slot: 0, ...over });

test("批量过滤：只处理启用、有文件、有特征的卡片", async () => {
  const seen = [];
  const reports = [];
  const cards = [
    card({ slot: 0 }),
    card({ slot: 1, enabled: false }),
    card({ slot: 2, file: "" }),
    card({ slot: 3, features: [] }),
    null,
    card({ slot: 4, features: ["y"] }),
  ];
  await recognizeBatch(cards, async (c) => { seen.push(c.slot); return []; }, (m) => reports.push(m));
  assert.deepEqual(seen, [0, 4]);
  assert.match(reports.at(-1), /成功 2\/2 张，跳过 4 张/);
  assert.match(reports.at(-1), /所有卡片均识别成功/);
});

test("单张失败继续：抛错与未识别特征都记录且不中断", async () => {
  const reports = [];
  const cards = [card({ slot: 0 }), card({ slot: 1 }), card({ slot: 2 })];
  await recognizeBatch(
    cards,
    async (c) => {
      if (c.slot === 0) throw new Error("boom");
      if (c.slot === 1) return ["眼睛", 42];
      return [];
    },
    (m) => reports.push(m)
  );
  const last = reports.at(-1);
  assert.match(last, /成功 1\/3 张，跳过 0 张/);
  assert.match(last, /卡片编号 1：识别失败：boom/);
  assert.match(last, /卡片编号 2：存在未识别特征（眼睛、42）/);
  assert.match(reports[0], /正在识别第 1\/3 张，卡片编号 1…/);
});

test("空输入与非数组输入：提示无可处理卡片且不调用 run", async () => {
  for (const input of [[], null, undefined, "x", [card({ enabled: false })]]) {
    let called = 0;
    const reports = [];
    await recognizeBatch(input, async () => { called++; return []; }, (m) => reports.push(m));
    assert.equal(called, 0);
    assert.equal(reports.length, 1);
    assert.match(reports[0], /没有可处理的卡片/);
  }
});

test("快捷模式：保持原貌映射全部特征为 1", () => {
  const restore = installFakeDom();
  try {
    const applied = [];
    const box = quickModes([{ name: "眼睛" }, { name: "服装" }, null], (m) => applied.push(m), () => {});
    assert.equal(box.className, "mcr-quick");
    assert.equal(box.children.length, 3);
    box.children[0].click();
    assert.deepEqual({ ...applied[0] }, { 眼睛: 1, 服装: 1 });
  } finally { restore(); }
});

test("快捷模式：更换服装与仅保留面部", () => {
  const restore = installFakeDom();
  try {
    const applied = [];
    const notes = [];
    const box = quickModes([{ name: "眼睛" }, { name: "服装" }], (m) => applied.push(m), (n) => notes.push(n));
    box.children[1].click();
    assert.deepEqual({ ...applied[0] }, { 眼睛: 1, 服装: 0 });
    box.children[2].click();
    assert.deepEqual({ ...applied[1] }, { 眼睛: 1, 服装: 0 });
    assert.equal(notes.length, 0);
  } finally { restore(); }
});

test("快捷模式：缺失特征与空列表走 notify 分支", () => {
  const restore = installFakeDom();
  try {
    const applied = [];
    const notes = [];
    const empty = quickModes([], (m) => applied.push(m), (n) => notes.push(n));
    empty.children[0].click();
    empty.children[1].click();
    empty.children[2].click();
    assert.equal(applied.length, 0);
    assert.equal(notes.length, 3);
    assert.match(notes[0], /没有可用的特征/);
    assert.match(notes[1], /没有服装相关特征/);
    assert.match(notes[2], /没有面部相关特征/);

    const onlyCloth = quickModes([{ name: "服装" }], (m) => applied.push(m), (n) => notes.push(n));
    onlyCloth.children[2].click();
    assert.match(notes.at(-1), /没有面部相关特征/);
    assert.equal(applied.length, 0);
  } finally { restore(); }
});

test("画幅：三个按钮分别设置尺寸", () => {
  const restore = installFakeDom();
  try {
    const sizes = [];
    const box = aspectModes((w, h) => sizes.push([w, h]));
    assert.equal(box.children.length, 3);
    box.children.forEach((b) => b.click());
    assert.deepEqual(sizes, [[832, 1216], [1024, 1024], [1216, 832]]);
  } finally { restore(); }
});

