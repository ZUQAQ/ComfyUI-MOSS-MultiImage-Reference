import {test} from "node:test";
import assert from "node:assert/strict";
import {fitPoseToBounds, maskBounds} from "../web/subject_bounds.js";

test("weak strokes do not move the skeleton's placement area", () => {
  const data = new Uint8ClampedArray(5 * 4 * 4);
  data[(1 * 5 + 1) * 4 + 3] = 255;
  data[(2 * 5 + 2) * 4 + 3] = 255;
  data[(1 * 5 + 4) * 4 + 3] = 77;
  assert.deepEqual(maskBounds({data, width: 5, height: 4}), {left: .2, top: .25, right: .6, bottom: .75});
});

test("placement translates and uniformly scales every joint", () => {
  const pose = {joints: {nose: [.5, .1], neck: [.5, .3], wrist: [.8, .3]}};
  const bounds = {left: .1, top: .35, right: .4, bottom: .85};
  const {joints} = fitPoseToBounds(pose, bounds);
  const scaleX = (joints.wrist[0] - joints.neck[0]) / .3;
  const scaleY = (joints.neck[1] - joints.nose[1]) / .2;
  assert.ok(Math.abs(scaleX - scaleY) < 1e-12);
  assert.ok(Object.values(joints).every(([x,y]) => x > .1 && x < .4 && y > .35 && y < .85));
  assert.deepEqual(pose.joints.neck, [.5, .3]);
});
