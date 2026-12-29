import {test} from "node:test";
import assert from "node:assert/strict";
import {applyPoseStroke} from "../web/pose_geometry.js";
import {POSE_TEMPLATES, fitPoseIntoBox, mirrorPoseHorizontally} from "../web/pose_brush.js";

test("空白笔迹只生成需要的关节，再画一条腿时保留已画手臂", () => {
  const arm = applyPoseStroke({joints: {}}, "画面左臂", [[0.4, 0.3], [0.3, 0.4], [0.2, 0.4]]);
  assert.deepEqual(Object.keys(arm.joints), ["rs", "re", "rw"]);
  const leg = applyPoseStroke(arm, "画面右腿", [[0.6, 0.5], [0.6, 0.7], [0.7, 0.9]]);
  assert.deepEqual(leg.joints.rw, arm.joints.rw);
  assert.ok(leg.joints.lk[1] > leg.joints.lh[1]);
  assert.equal(arm.joints.lk, undefined);
});

test("内置姿态模板坐标合法，左右镜像互换左右关节且放入涂选区自动对齐", () => {
  assert.equal(Object.keys(POSE_TEMPLATES.stand.joints).length, 14);
  assert.equal(Object.keys(POSE_TEMPLATES.half.joints).length, 8);
  const wave = POSE_TEMPLATES.wave;
  // In wave template, rw (screen-left wrist) is raised high (y = 0.10), lw is down (y = 0.52)
  assert.ok(wave.joints.rw[1] < 0.2 && wave.joints.lw[1] > 0.4);
  const mirrored = mirrorPoseHorizontally(wave);
  // After anatomical horizontal mirror, lw is now the raised wrist on screen-right!
  assert.ok(mirrored.joints.lw[1] < 0.2 && mirrored.joints.lw[0] > 0.7);
  assert.ok(mirrored.joints.rw[1] > 0.4 && mirrored.joints.rw[0] < 0.4);

  const fitted = fitPoseIntoBox(POSE_TEMPLATES.stand, [0.05, 0.10, 0.45, 0.90]);
  for (const [x, y] of Object.values(fitted.joints)) {
    assert.ok(x >= 0.05 && x <= 0.45, `x=${x} out of target box`);
    assert.ok(y >= 0.10 && y <= 0.90, `y=${y} out of target box`);
  }
});
