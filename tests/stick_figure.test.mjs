// tests/stick_figure.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { completeFullBodyJoints, inferStickFigure } from '../web/stick_figure.js';

function circle(cx, cy, r, n = 16) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
  }
  pts.push(pts[0].slice()); // close the loop
  return pts;
}

function line(x0, y0, x1, y1, n = 8) {
  const pts = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    pts.push([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]);
  }
  return pts;
}

function reverse(stroke) {
  return stroke.slice().reverse();
}

function shuffle(arr, seed = 7) {
  const out = arr.slice();
  let s = seed;
  for (let i = out.length - 1; i > 0; i--) {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    const j = s % (i + 1);
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function dist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function assertNear(actual, expected, tol, label) {
  assert.ok(actual, `missing joint ${label}`);
  const d = dist(actual, expected);
  assert.ok(d <= tol, `${label} off by ${d.toFixed(4)} (expected ~[${expected}], got [${actual}])`);
}

function buildFigure() {
  const head = circle(0.5, 0.15, 0.08);
  const torso = line(0.5, 0.25, 0.5, 0.55); // neck -> hips

  // screen-left arm raised: shoulder -> elbow up-left -> wrist higher
  const rShoulder = [0.44, 0.28];
  const rElbow = [0.34, 0.22];
  const rWrist = [0.28, 0.12];
  const rArm = [rShoulder, rElbow, rWrist];

  // screen-right arm hanging down
  const lShoulder = [0.56, 0.28];
  const lElbow = [0.62, 0.38];
  const lWrist = [0.64, 0.48];
  const lArm = [lShoulder, lElbow, lWrist];

  // screen-left leg straight
  const rHip = [0.46, 0.56];
  const rKnee = [0.45, 0.72];
  const rAnkle = [0.44, 0.88];
  const rLeg = [rHip, rKnee, rAnkle];

  // screen-right leg bent at knee (knee pushed outward)
  const lHip = [0.54, 0.56];
  const lKnee = [0.66, 0.68];
  const lAnkle = [0.58, 0.86];
  const lLeg = [lHip, lKnee, lAnkle];

  return {
    strokes: [head, torso, rArm, lArm, rLeg, lLeg],
    expected: {
      nose: [0.5, 0.15],
      neck: [0.5, 0.25],
      rw: rWrist,
      le: lElbow,
      lw: lWrist,
      rk: rKnee,
      ra: rAnkle,
      lk: lKnee,
      la: lAnkle,
    },
  };
}

test('raised arm and bent knee are recovered from shuffled, reversed strokes', () => {
  const { strokes, expected } = buildFigure();
  const scrambled = shuffle(
    strokes.map((s, i) => (i % 2 === 0 ? reverse(s) : s)),
    13
  );

  const result = inferStickFigure(scrambled, 1);
  assert.ok(result && result.joints, 'expected {joints} output');
  const j = result.joints;

  assertNear(j.nose, expected.nose, 0.02, 'nose');
  assertNear(j.neck, expected.neck, 0.03, 'neck');

  // raised screen-left arm: wrist is the distal end, above the elbow
  assertNear(j.rw, expected.rw, 0.03, 'rw');
  assert.ok(j.re, 'expected re joint for raised arm');
  assert.ok(j.rw[1] < j.re[1], 'raised wrist should sit above elbow');

  // hanging screen-right arm
  assertNear(j.le, expected.le, 0.03, 'le');
  assertNear(j.lw, expected.lw, 0.03, 'lw');

  // straight screen-left leg
  assertNear(j.rk, expected.rk, 0.03, 'rk');
  assertNear(j.ra, expected.ra, 0.03, 'ra');

  // bent screen-right leg: knee pushed outward, ankle distal
  assertNear(j.lk, expected.lk, 0.03, 'lk');
  assertNear(j.la, expected.la, 0.03, 'la');
  assert.ok(j.lk[0] > j.la[0], 'bent knee should sit outside the ankle');
});

test('stray marks are ignored and unpainted limbs produce no phantom joints', () => {
  const head = circle(0.5, 0.15, 0.08);
  const torso = line(0.5, 0.25, 0.5, 0.55);

  // only screen-left arm and screen-right leg painted
  const rArm = [[0.44, 0.28], [0.36, 0.34], [0.30, 0.42]];
  const lLeg = [[0.54, 0.56], [0.56, 0.72], [0.55, 0.88]];

  // spurious marks: tiny dot, tiny squiggle, distant long stroke
  const tinyDot = [[0.1, 0.1], [0.102, 0.101]];
  const tinySquiggle = [[0.8, 0.2], [0.805, 0.205], [0.81, 0.2]];
  const distantStroke = line(0.02, 0.95, 0.98, 0.97, 10);

  const strokes = [head, torso, rArm, lLeg, tinyDot, tinySquiggle, distantStroke];
  const result = inferStickFigure(shuffle(strokes, 29), 1);
  const j = result.joints;

  assertNear(j.nose, [0.5, 0.15], 0.02, 'nose');
  assertNear(j.neck, [0.5, 0.25], 0.03, 'neck');

  // painted limbs present
  assert.ok(j.rw, 'expected rw for painted screen-left arm');
  assert.ok(j.la, 'expected la for painted screen-right leg');

  // unpainted limbs absent (no phantom joints)
  assert.equal(j.lw, undefined, 'unpainted screen-right arm must be absent');
  assert.equal(j.le, undefined, 'unpainted screen-right elbow must be absent');
  assert.equal(j.rk, undefined, 'unpainted screen-left knee must be absent');
    assert.equal(j.ra, undefined, 'unpainted screen-left ankle must be absent');

  // stray marks must not have been promoted into joints
  for (const [name, pt] of Object.entries(j)) {
    if (!pt) continue;
    assert.ok(
      dist(pt, [0.1, 0.1]) > 0.05,
      `joint ${name} was polluted by tiny dot at [0.1,0.1]`
    );
    assert.ok(
      pt[1] < 0.9,
      `joint ${name} was polluted by distant stroke near y=0.95`
    );
  }
});

test('incomplete input throws an actionable error', () => {
  // no torso, no head
  assert.throws(
    () => inferStickFigure([line(0.1, 0.1, 0.2, 0.2)], 1),
    (err) => {
      assert.ok(err instanceof Error, 'expected an Error instance');
      assert.match(
        err.message,
        /躯干|头部/,
        `error message should mention torso or head, got: ${err.message}`
      );
      return true;
    }
  );

  // head only, missing torso
  assert.throws(
    () => inferStickFigure([circle(0.5, 0.15, 0.08)], 1),
    (err) => {
      assert.ok(err instanceof Error);
      assert.match(err.message, /躯干|头部/);
      return true;
    }
  );

  // empty input
  assert.throws(
    () => inferStickFigure([], 1),
    (err) => {
      assert.ok(err instanceof Error);
      assert.match(err.message, /躯干|头部/);
      return true;
    }
  );
});

test('a folded limb with a short end-to-end chord is kept by its drawn path length', () => {
  const head = circle(0.5, 0.15, 0.08);
  const torso = line(0.5, 0.25, 0.5, 0.6);
  // Shoulder -> elbow far left -> wrist returns near the shoulder: chord < 0.22*torso,
  // while the actual drawn path is much longer.
  const foldedArm = [[0.44, 0.28], [0.20, 0.42], [0.40, 0.30]];
  const result = inferStickFigure([head, torso, foldedArm], 1);
  const j = result.joints;
  assertNear(j.nose, [0.5, 0.15], 0.02, 'nose');
  assert.ok(j.rw, 'folded arm must still produce a wrist');
  assertNear(j.rw, foldedArm[2], 0.03, 'rw');
  assert.ok(j.re, 'folded arm must still produce an elbow');
  assertNear(j.re, foldedArm[1], 0.03, 're');
});

test('hanging arms whose wrists land near the hips are not stolen by the leg slots', () => {
  const head = circle(0.5, 0.15, 0.06);
  const torso = line(0.5, 0.21, 0.5, 0.55);
  // Both arms hang beside the torso; their wrist ends sit close to the hips.
  const rArm = [[0.46, 0.27], [0.42, 0.40], [0.44, 0.55]];
  const lArm = [[0.54, 0.27], [0.58, 0.40], [0.56, 0.55]];
  const rLeg = [[0.46, 0.56], [0.45, 0.72], [0.44, 0.88]];
  const lLeg = [[0.54, 0.56], [0.55, 0.72], [0.56, 0.88]];

  const result = inferStickFigure([head, torso, rArm, lArm, rLeg, lLeg], 0.7);
  const j = result.joints;
  for (const key of ['nose','neck','rs','re','rw','ls','le','lw','rh','rk','ra','lh','lk','la']) {
    assert.ok(j[key], `missing joint ${key}`);
  }
  assertNear(j.rw, rArm[2], 0.03, 'rw');
  assertNear(j.lw, lArm[2], 0.03, 'lw');
  assertNear(j.ra, rLeg[2], 0.03, 'ra');
  assertNear(j.la, lLeg[2], 0.03, 'la');
});

test('arms attached around the middle of the torso are still recovered', () => {
  const head = circle(0.5, 0.15, 0.08);
  const torso = line(0.5, 0.25, 0.5, 0.60);
  // Arm starts mid-torso: gap is about 0.5 * torso length from both neck and hips.
  const rArm = [[0.50, 0.42], [0.35, 0.48], [0.25, 0.52]];
  const lArm = [[0.50, 0.42], [0.65, 0.48], [0.75, 0.52]];
  const rLeg = [[0.46, 0.60], [0.45, 0.74], [0.44, 0.88]];
  const lLeg = [[0.54, 0.60], [0.55, 0.74], [0.56, 0.88]];

  const j = inferStickFigure([head, torso, rArm, lArm, rLeg, lLeg], 0.7).joints;
  assertNear(j.rw, rArm[2], 0.03, 'rw');
  assertNear(j.lw, lArm[2], 0.03, 'lw');
  assertNear(j.ra, rLeg[2], 0.03, 'ra');
  assertNear(j.la, lLeg[2], 0.03, 'la');
});

test('a folded arm shaped like a loop is not discarded as another head', () => {
  const head = circle(0.5, 0.15, 0.08);
  const torso = line(0.5, 0.25, 0.5, 0.6);
  // 5+ points, closed-looking chord, near-square bounds: matches the head heuristic
  // too, but it is attached near the shoulder and must remain an arm.
  const foldedArm = [[0.44, 0.28], [0.30, 0.30], [0.25, 0.38], [0.30, 0.45], [0.40, 0.32], [0.44, 0.28]];
  const j = inferStickFigure([head, torso, foldedArm], 1).joints;
  assert.ok(j.rw, 'expected rw for looped arm');
  assert.ok(j.re, 'expected re for looped arm');
});

test('classic 4-stroke stick figure (unclosed head + torso + 1-stroke cross arms + 1-stroke V legs) recovers all 14 joints', () => {
  // Slightly unclosed head arc (0 .. 1.65*PI)
  const openHead = [];
  for (let i = 0; i <= 10; i++) {
    const a = (i / 10) * Math.PI * 1.65;
    openHead.push([0.5 + Math.cos(a) * 0.07, 0.16 + Math.sin(a) * 0.07]);
  }
  const torso = line(0.5, 0.25, 0.5, 0.56);
  // Single continuous horizontal stroke across neck for both arms
  const crossArms = line(0.24, 0.30, 0.76, 0.30, 12);
  // Single continuous inverted-V stroke for both legs: left ankle -> hips -> right ankle
  const vLegs = [...line(0.36, 0.88, 0.50, 0.56, 6), ...line(0.50, 0.56, 0.64, 0.88, 6).slice(1)];

  const j = inferStickFigure([openHead, torso, crossArms, vLegs], 1).joints;
  for (const key of ['nose', 'neck', 'rs', 're', 'rw', 'ls', 'le', 'lw', 'rh', 'rk', 'ra', 'lh', 'lk', 'la']) {
    assert.ok(j[key], `expected joint ${key} from 4-stroke stick figure`);
  }
  assertNear(j.rw, [0.24, 0.30], 0.03, 'rw');
  assertNear(j.lw, [0.76, 0.30], 0.03, 'lw');
  assertNear(j.ra, [0.36, 0.88], 0.03, 'ra');
  assertNear(j.la, [0.64, 0.88], 0.03, 'la');
});

test('3-stroke half-body stick figure works cleanly and completeFullBodyJoints fills legs', () => {
  const head = circle(0.5, 0.22, 0.08);
  const torso = line(0.5, 0.31, 0.5, 0.65);
  const crossArms = line(0.22, 0.36, 0.78, 0.36, 10);
  const half = inferStickFigure([head, torso, crossArms], 0.75);
  assert.ok(half.joints.nose && half.joints.neck && half.joints.rw && half.joints.lw);
  assert.equal(half.joints.ra, undefined);
  const full = completeFullBodyJoints(half, 0.75);
  assert.equal(Object.keys(full.joints).length, 14);
});
