import {test} from "node:test";
import assert from "node:assert/strict";
import {cardGroup, cleanGroupName, groupCards, groupNames} from "../web/card_groups.js";

test("group names are trimmed and capped at 32 characters", () => {
  assert.equal(cleanGroupName("  人物组  "), "人物组");
  assert.equal(cleanGroupName(null), "");
  assert.equal(cleanGroupName("x".repeat(40)).length, 32);
});

test("cards partition into named groups and ungrouped, ordered by slot", () => {
  const cards = [
    {slot: 3, group: ""},
    {slot: 0, group: " 主角 "},
    {slot: 2, group: "背景"},
    {slot: 1, group: "主角"},
  ];
  const {groups, ungrouped} = groupCards(cards);
  assert.deepEqual(groups.map(group => group.name), ["主角", "背景"]);
  assert.deepEqual(groups[0].cards.map(card => card.slot), [0, 1]);
  assert.deepEqual(groups[1].cards.map(card => card.slot), [2]);
  assert.deepEqual(ungrouped.map(card => card.slot), [3]);
  assert.deepEqual(groupNames(cards), ["主角", "背景"]);
  assert.equal(cardGroup({group: "  主角 "}), "主角");
});
