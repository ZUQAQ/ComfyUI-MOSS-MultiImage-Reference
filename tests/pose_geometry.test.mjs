import {test} from "node:test";
import assert from "node:assert/strict";
import {applyPoseStroke} from "../web/pose_geometry.js";

test("空白笔迹只生成需要的关节，再画一条腿时保留已画手臂", () => {
  const arm = applyPoseStroke({joints: {}}, "画面左臂", [[0.4, 0.3], [0.3, 0.4], [0.2, 0.4]]);
  assert.deepEqual(Object.keys(arm.joints), ["rs", "re", "rw"]);
  const leg = applyPoseStroke(arm, "画面右腿", [[0.6, 0.5], [0.6, 0.7], [0.7, 0.9]]);
  assert.deepEqual(leg.joints.rw, arm.joints.rw);
  assert.ok(leg.joints.lk[1] > leg.joints.lh[1]);
  assert.equal(arm.joints.lk, undefined);
});
