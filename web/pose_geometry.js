/**
 * pose_geometry.js
 * ComfyUI 原生 ES module：姿态几何纯函数工具
 * 无 DOM、无依赖、无 I/O。
 *
 * pose 数据格式：
 * {
 *   joints: {
 *     nose:[x,y], neck:[x,y],
 *     rs:[x,y], re:[x,y], rw:[x,y],
 *     ls:[x,y], le:[x,y], lw:[x,y],
 *     rh:[x,y], rk:[x,y], ra:[x,y],
 *     lh:[x,y], lk:[x,y], la:[x,y]
 *   }
 * }
 *
 * 坐标 x,y 归一化到 [0,1]，面向镜头标准 OpenPose 全身 14 点。
 * rs 是人体右肩，同时位于画面左侧。
 */

/** 关节键 -> 中文短名 */
export const POSE_JOINTS = Object.freeze({
  nose: "鼻",
  neck: "颈",
  rs: "右肩", // 画面左肩
  re: "右肘", // 画面左肘
  rw: "右腕", // 画面左腕
  ls: "左肩", // 画面右肩
  le: "左肘", // 画面右肘
  lw: "左腕", // 画面右腕
  rh: "右髋", // 画面左髋
  rk: "右膝", // 画面左膝
  ra: "右踝", // 画面左踝
  lh: "左髋", // 画面右髋
  lk: "左膝", // 画面右膝
  la: "左踝", // 画面右踝
});

/** 骨架边：[起点键, 终点键, 颜色] */
export const POSE_EDGES = Object.freeze([
  ["neck", "rs", "#ff0000"],
  ["neck", "ls", "#ff5500"],
  ["rs", "re", "#ffaa00"],
  ["re", "rw", "#ffff00"],
  ["ls", "le", "#aaff00"],
  ["le", "lw", "#55ff00"],
  ["neck", "rh", "#00ff00"],
  ["rh", "rk", "#00ff55"],
  ["rk", "ra", "#00ffaa"],
  ["neck", "lh", "#00ffff"],
  ["lh", "lk", "#00aaff"],
  ["lk", "la", "#0055ff"],
  ["neck", "nose", "#0000ff"],
]);

/** 手绘分段中文键 -> 关节键数组 */
export const POSE_STROKES = Object.freeze({
  "头到颈": ["nose", "neck"],
  "画面左臂": ["rs", "re", "rw"],
  "画面右臂": ["ls", "le", "lw"],
  "画面左腿": ["rh", "rk", "ra"],
  "画面右腿": ["lh", "lk", "la"],
  "肩线": ["rs", "neck", "ls"],
  "臀线": ["rh", "lh"],
  "画面左躯干": ["neck", "rh"],
  "画面右躯干": ["neck", "lh"],
});

const ALL_JOINT_KEYS = Object.freeze(Object.keys(POSE_JOINTS));
const STROKE_NAMES = Object.freeze(Object.keys(POSE_STROKES));

const EPS = 1e-9;

function clamp01(value) {
  if (!Number.isFinite(value)) return 0;
  if (value < 0) return 0;
  if (value > 1) return 1;
  return value;
}

function isPoint(point) {
  return (
    Array.isArray(point) &&
    point.length >= 2 &&
    Number.isFinite(Number(point[0])) &&
    Number.isFinite(Number(point[1]))
  );
}

function clonePoint(point) {
  return [clamp01(Number(point[0])), clamp01(Number(point[1]))];
}

function clonePose(pose) {
  const source = pose && pose.joints ? pose.joints : {};
  const joints = {};
  for (const key of ALL_JOINT_KEYS) {
    const point = source[key];
    if (isPoint(point)) joints[key] = clonePoint(point);
  }
  return { joints };
}

/**
 * 将点列转换为有效点数组。
 */
function normalizeStrokePoints(points) {
  if (!Array.isArray(points)) {
    throw new Error("笔迹点必须是有效点数组");
  }

  const valid = [];
  for (const p of points) {
    if (!isPoint(p)) continue;
    const x = Number(p[0]);
    const y = Number(p[1]);
    if (
      Number.isFinite(x) &&
      Number.isFinite(y) &&
      x >= 0 &&
      x <= 1 &&
      y >= 0 &&
      y <= 1
    ) {
      valid.push([x, y]);
    }
  }

  if (valid.length < 2) {
    throw new Error("笔迹至少需要两个有效点");
  }

  return valid;
}

/**
 * 计算折线累计长度。
 */
function polylineLength(points) {
  let total = 0;
  for (let i = 1; i < points.length; i++) {
    const dx = points[i][0] - points[i - 1][0];
    const dy = points[i][1] - points[i - 1][1];
    total += Math.hypot(dx, dy);
  }
  return total;
}

/**
 * 沿折线按累计距离比例取点。
 * t ∈ [0,1]，t=0 为起点，t=1 为终点。
 */
function pointAtPolylineRatio(points, t) {
  const ratio = clamp01(t);
  const total = polylineLength(points);

  if (total <= EPS) {
    return clonePoint(points[0]);
  }

  const target = total * ratio;
  let accumulated = 0;

  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1];
    const b = points[i];
    const segment = Math.hypot(b[0] - a[0], b[1] - a[1]);

    if (segment <= EPS) continue;

    if (accumulated + segment >= target) {
      const local = (target - accumulated) / segment;
      return [
        clamp01(a[0] + (b[0] - a[0]) * local),
        clamp01(a[1] + (b[1] - a[1]) * local),
      ];
    }

    accumulated += segment;
  }

  return clonePoint(points[points.length - 1]);
}

/**
 * 为三关节链寻找明显的折角位置。
 * 如果路径中段存在明显折角，则返回最明显的折角点；
 * 否则退回路径中段采样点。
 */
function pickMiddlePoint(points) {
  if (points.length <= 2) {
    return pointAtPolylineRatio(points, 0.5);
  }

  // 用折线拐角的转向幅度评分，跳过首尾附近，避免选到路径端点。
  let bestIndex = -1;
  let bestScore = -1;

  for (let i = 1; i < points.length - 1; i++) {
    const prev = points[i - 1];
    const curr = points[i];
    const next = points[i + 1];

    const v1x = curr[0] - prev[0];
    const v1y = curr[1] - prev[1];
    const v2x = next[0] - curr[0];
    const v2y = next[1] - curr[1];

    const l1 = Math.hypot(v1x, v1y);
    const l2 = Math.hypot(v2x, v2y);

    if (l1 <= EPS || l2 <= EPS) continue;

    const cos =
      (v1x * v2x + v1y * v2y) / (l1 * l2);
    const angle = Math.acos(Math.max(-1, Math.min(1, cos)));
    const score = angle * Math.min(l1, l2);

    // 只把中段附近作为候选。
    const positionRatio = i / (points.length - 1);
    const middleWeight =
      positionRatio > 0.15 && positionRatio < 0.85 ? 1 : 0.6;

    const weightedScore = score * middleWeight;
    if (weightedScore > bestScore) {
      bestScore = weightedScore;
      bestIndex = i;
    }
  }

  // 明显折角阈值。
  if (bestIndex > 0 && bestScore > 0.2) {
    return clonePoint(points[bestIndex]);
  }

  return pointAtPolylineRatio(points, 0.5);
}

/**
 * 应用手绘分段到 pose。
 *
 * @param {object} pose 原姿态对象，不修改
 * @param {string} strokeName 手绘分段中文键，必须在 POSE_STROKES 中
 * @param {Array<[number,number]>} points 笔迹点，归一化画布坐标
 * @returns {object} 新 pose，其它关节保留
 */
export function applyPoseStroke(pose, strokeName, points) {
  if (!Object.prototype.hasOwnProperty.call(POSE_STROKES, strokeName)) {
    throw new Error(
      `未知手绘分段“${strokeName}”，可用分段：${STROKE_NAMES.join("、")}`
    );
  }

  const validPoints = normalizeStrokePoints(points);
  const jointKeys = POSE_STROKES[strokeName];

  const nextPose = clonePose(pose);

  if (jointKeys.length === 2) {
    const start = pointAtPolylineRatio(validPoints, 0);
    const end = pointAtPolylineRatio(validPoints, 1);

    nextPose.joints[jointKeys[0]] = start;
    nextPose.joints[jointKeys[1]] = end;
    return nextPose;
  }

  if (jointKeys.length === 3) {
    const start = pointAtPolylineRatio(validPoints, 0);
    const middle = pickMiddlePoint(validPoints);
    const end = pointAtPolylineRatio(validPoints, 1);

    nextPose.joints[jointKeys[0]] = start;
    nextPose.joints[jointKeys[1]] = middle;
    nextPose.joints[jointKeys[2]] = end;
    return nextPose;
  }

  return nextPose;
}
