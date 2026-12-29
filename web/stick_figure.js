// Interpret separate or cross-connected head, torso, and limb strokes in normalized canvas coordinates.

function splitCrossStroke(points, pivot, maxPivotGap, minArmLen, distance) {
  if (points.length < 3) return null;
  let bestIdx = -1;
  let bestGap = Infinity;
  for (let i = 1; i < points.length - 1; i++) {
    const g = distance(points[i], pivot);
    if (g < bestGap) {
      bestGap = g;
      bestIdx = i;
    }
  }
  if (bestIdx < 0 || bestGap > maxPivotGap) return null;
  const first = points[0];
  const last = points.at(-1);
  // Endpoints must sit on opposite horizontal sides of the pivot (e.g. left wrist -> neck -> right wrist,
  // or left ankle -> hips -> right ankle) and both halves must have real length.
  const dx1 = first[0] - pivot[0];
  const dx2 = last[0] - pivot[0];
  if (dx1 * dx2 >= -1e-5) return null;
  const partA = points.slice(0, bestIdx + 1);
  const partB = points.slice(bestIdx);
  let lenA = 0, lenB = 0;
  for (let i = 1; i < partA.length; i++) lenA += distance(partA[i - 1], partA[i]);
  for (let i = 1; i < partB.length; i++) lenB += distance(partB[i - 1], partB[i]);
  if (lenA < minArmLen || lenB < minArmLen) return null;
  return [partA, partB];
}

export function inferStickFigure(strokes, aspect = 1) {
  const distance = (a, b) => Math.hypot((a[0] - b[0]) * aspect, a[1] - b[1]);
  const summarize = points => {
    const first = points[0], last = points.at(-1);
    const xs = points.map(point => point[0]), ys = points.map(point => point[1]);
    const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
    let pathLength = 0;
    for (let i = 1; i < points.length; i++) pathLength += distance(points[i - 1], points[i]);
    return {
      points,
      first,
      last,
      center: [(left + right) / 2, (top + bottom) / 2],
      width: (right - left) * aspect,
      height: bottom - top,
      bottom,
      span: distance(first, last),
      pathLength,
    };
  };

  const lines = (strokes || []).filter(points => Array.isArray(points) && points.length >= 2).map(summarize);
  // Accept both tightly closed circles and slightly unclosed hand-drawn head ovals,
  // while rejecting straight line segments (where pathLength ~= span).
  const heads = lines.filter(line => {
    if (line.points.length < 4 || line.width < 0.018 || line.height < 0.018) return false;
    const ratio = line.width / line.height;
    if (ratio < 0.35 || ratio > 2.85) return false;
    const minSide = Math.min(line.width, line.height);
    const maxSide = Math.max(line.width, line.height);
    const tightlyClosed = line.points.length >= 5 && line.span < minSide * 0.85;
    const curvedLoop = line.span < maxSide * 1.15 && line.pathLength >= (line.width + line.height) * 1.18;
    return tightlyClosed || curvedLoop;
  });
  if (!heads.length) throw new Error("请先画一个头部圆圈（或直接使用顶部预设站姿模板）。");

  let body;
  for (const head of heads) {
    const base = [head.center[0], head.bottom];
    for (const line of lines) {
      if (line === head) continue;
      const {first, last, span} = line;
      const [neck, hips] = first[1] < last[1] ? [first, last] : [last, first];
      // Allow dynamic leaning torsos (down to 0.55 vertical ratio) and comfortable hand-drawn head-to-neck gap.
      if (span < 0.045 || hips[1] - neck[1] < span * 0.55) continue;
      const gap = distance(base, neck);
      if (gap > Math.max(0.065, head.height * 1.25)) continue;
      const score = gap / span;
      if (!body || score < body.score) body = {head, line, neck, hips, score};
    }
  }
  if (!body) throw new Error("请从头部下方画一笔向下的躯干线，再画手臂或双腿。");

  const {head, line, neck, hips} = body;
  const length = line.span;
  const joints = {nose: head.center, neck};
  const limbs = new Map();

  // Expand 1-stroke cross-arms ("—") or 1-stroke inverted-V legs ("/\") into left + right limb strokes
  // when neither endpoint starts near neck/hips but the stroke passes right across neck or hips.
  const limbLines = [];
  for (const stroke of lines) {
    if (stroke === line || stroke === head || stroke.pathLength < length * 0.20) continue;
    const minEndGap = Math.min(
      distance(neck, stroke.first),
      distance(neck, stroke.last),
      distance(hips, stroke.first),
      distance(hips, stroke.last)
    );
    if (minEndGap > length * 0.36) {
      const armSplit = splitCrossStroke(stroke.points, neck, length * 0.38, length * 0.18, distance);
      if (armSplit) {
        limbLines.push(summarize(armSplit[0]), summarize(armSplit[1]));
        continue;
      }
      const legSplit = splitCrossStroke(stroke.points, hips, length * 0.38, length * 0.20, distance);
      if (legSplit) {
        limbLines.push(summarize(legSplit[0]), summarize(legSplit[1]));
        continue;
      }
    }
    limbLines.push(stroke);
  }

  const slotKeys = ["0-true", "0-false", "1-true", "1-false"];
  const slotIndex = new Map(slotKeys.map((key, index) => [key, index]));
  const candidatesByStroke = [];
  for (const stroke of limbLines) {
    if (stroke.pathLength < length * 0.20) continue;
    const candidates = [];
    for (const [lower, base] of [[0, neck], [1, hips]]) {
      const firstGap = distance(base, stroke.first);
      const lastGap = distance(base, stroke.last);
      const reverse = lastGap < firstGap;
      const gap = reverse ? lastGap : firstGap;
      if (gap > length * 0.65) continue;
      const path = reverse ? [...stroke.points].reverse() : stroke.points;
      const anchor = path[0], tip = path.at(-1);
      const side = Math.abs(anchor[0] - base[0]) * aspect > length * 0.05 ? anchor[0] : tip[0];
      const left = side < base[0];
      const key = `${lower}-${left}`;
      let cost = gap;
      if (lower === 1 && tip[1] < anchor[1]) cost += (anchor[1] - tip[1]) * 0.9;
      candidates.push({base, lower, gap, path, left, key, cost});
    }
    if (candidates.length) candidatesByStroke.push(candidates);
  }

  let states = new Map([[0, {count: 0, cost: 0, assign: []}]]);
  for (const candidates of candidatesByStroke) {
    const next = new Map(states);
    for (const [mask, state] of states) {
      for (const candidate of candidates) {
        const bit = 1 << slotIndex.get(candidate.key);
        if (mask & bit) continue;
        const nextMask = mask | bit;
        const proposal = {count: state.count + 1, cost: state.cost + candidate.cost, assign: [...state.assign, candidate]};
        const current = next.get(nextMask);
        if (!current || proposal.count > current.count || (proposal.count === current.count && proposal.cost < current.cost)) {
          next.set(nextMask, proposal);
        }
      }
    }
    states = next;
  }
  let best = null;
  for (const state of states.values()) {
    if (!best || state.count > best.count || (state.count === best.count && state.cost < best.cost)) best = state;
  }
  for (const limb of best ? best.assign : []) {
    limbs.set(limb.key, limb);
  }
  for (const {base, lower, path, left} of limbs.values()) {
    const start = path[0], end = path.at(-1);
    const sign = left ? -1 : 1;
    const prefix = left ? "r" : "l";
    const anchor = distance(start, base) < length * 0.05
      ? [Math.max(0, Math.min(1, base[0] + sign * length * 0.12 / aspect)), base[1]] : start;
    const dx = (end[0] - start[0]) * aspect, dy = end[1] - start[1];
    let middle = [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2];
    let bend = Math.hypot(dx, dy) ** 2 * 0.045;
    for (const point of path.slice(1, -1)) {
      const deviation = Math.abs(dx * (point[1] - start[1]) - dy * (point[0] - start[0]) * aspect);
      if (deviation > bend) { middle = point; bend = deviation; }
    }
    joints[prefix + (lower ? "h" : "s")] = anchor;
    joints[prefix + (lower ? "k" : "e")] = middle;
    joints[prefix + (lower ? "a" : "w")] = end;
  }
  if (!limbs.size) throw new Error("请在躯干上画至少一条手臂或腿（支持一笔横穿双臂、一笔倒V双腿）。");
  return {joints};
}

/** Fill any missing joints on a partial/half-body skeleton with proportional defaults relative to neck. */
export function completeFullBodyJoints(pose, aspect = 1) {
  const j = {...(pose?.joints || {})};
  const clamp = v => Math.max(0.02, Math.min(0.98, v));
  const neck = j.neck || [0.5, 0.26];
  const nose = j.nose || [neck[0], clamp(neck[1] - 0.10)];
  j.neck = neck;
  j.nose = nose;
  const headSpan = Math.max(0.06, Math.hypot((neck[0] - nose[0]) * aspect, neck[1] - nose[1]));
  const torsoLen = Math.min(0.36, Math.max(0.18, headSpan * 2.5));
  const shOff = Math.min(0.18, (torsoLen * 0.36) / Math.max(0.45, aspect));
  const hipOff = Math.min(0.14, (torsoLen * 0.24) / Math.max(0.45, aspect));
  const hipY = clamp(neck[1] + torsoLen);

  if (!j.rs) j.rs = [clamp(neck[0] - shOff), clamp(neck[1] + torsoLen * 0.06)];
  if (!j.re) j.re = [clamp(j.rs[0] - shOff * 0.45), clamp(j.rs[1] + torsoLen * 0.42)];
  if (!j.rw) j.rw = [clamp(j.re[0] - shOff * 0.25), clamp(j.re[1] + torsoLen * 0.42)];

  if (!j.ls) j.ls = [clamp(neck[0] + shOff), clamp(neck[1] + torsoLen * 0.06)];
  if (!j.le) j.le = [clamp(j.ls[0] + shOff * 0.45), clamp(j.ls[1] + torsoLen * 0.42)];
  if (!j.lw) j.lw = [clamp(j.le[0] + shOff * 0.25), clamp(j.le[1] + torsoLen * 0.42)];

  if (!j.rh) j.rh = [clamp(neck[0] - hipOff), hipY];
  if (!j.rk) j.rk = [clamp(j.rh[0] - hipOff * 0.12), clamp(hipY + torsoLen * 0.56)];
  if (!j.ra) j.ra = [clamp(j.rk[0] - hipOff * 0.08), clamp(j.rk[1] + torsoLen * 0.56)];

  if (!j.lh) j.lh = [clamp(neck[0] + hipOff), hipY];
  if (!j.lk) j.lk = [clamp(j.lh[0] + hipOff * 0.12), clamp(hipY + torsoLen * 0.56)];
  if (!j.la) j.la = [clamp(j.lk[0] + hipOff * 0.08), clamp(j.lk[1] + torsoLen * 0.56)];

  return {joints: j};
}
