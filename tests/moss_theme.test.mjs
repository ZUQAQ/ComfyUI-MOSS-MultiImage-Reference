import test from "node:test";
import assert from "node:assert/strict";
import { BLENDER_NODE_COLORS, getBlenderNodeColors, sliderPercent } from "../web/moss_theme_tokens.js";

test("all core MOSS nodes map to Blender category header colors", () => {
  for (const name of [
    "MossReferenceCards",
    "MossPresetManager",
    "MossGenerationControl",
    "MossCharacterPresetImage",
    "MossRepaintStudio",
    "MossInstructionEdit",
    "MossModuleControl",
    "MossWorkflowSwitch",
    "MossPartsHint",
  ]) {
    const palette = getBlenderNodeColors(name);
    assert.ok(palette, `missing palette for ${name}`);
    assert.match(palette.color, /^#[0-9a-f]{6}$/i);
    assert.equal(palette.bgcolor, "#282828");
  }
  assert.equal(getBlenderNodeColors("UnknownNode"), null);
  assert.ok(Object.keys(BLENDER_NODE_COLORS).length >= 10);
});

test("sliderPercent clamps and formats percentage for Blender filled slider", () => {
  assert.equal(sliderPercent(1, 0, 2), "50.0%");
  assert.equal(sliderPercent(0, 0, 2), "0.0%");
  assert.equal(sliderPercent(3, 0, 2), "100.0%");
  assert.equal(sliderPercent(-1, 0, 2), "0.0%");
  assert.equal(sliderPercent(24, 4, 96), "21.7%");
});
