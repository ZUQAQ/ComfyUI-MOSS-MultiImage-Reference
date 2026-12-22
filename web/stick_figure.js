// Interpret separate head, torso, and limb strokes in normalized canvas coordinates.
export function inferStickFigure(strokes, aspect = 1) {
  const distance = (a, b) => Math.hypot((a[0] - b[0]) * aspect, a[1] - b[1]);
  const lines = strokes.filter(points => points.length >= 2).map(points => {
    const first = points[0], last = points.at(-1);
    const xs = points.map(point => point[0]), ys = points.map(point => point[1]);
    const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
    let pathLength = 0;
    for (let i = 1; i < points.length; i++) pathLength += distance(points[i - 1], points[i]);
    return {points, first, last, center: [(left + right) / 2, (top + bottom) / 2],
      width: (right - left) * aspect, height: bottom - top, bottom, span: distance(first, last), pathLength};
  });
  const heads = lines.filter(line => line.points.length >= 5 && line.width >= 0.02 && line.height >= 0.02
    && line.width / line.height >= 0.4 && line.width / line.height <= 2.5
    && line.span < Math.min(line.width, line.height) * 0.8);
  if (!heads.length) throw new Error("请用一笔画一个闭合的头部圆圈。");
  let body;
  for (const head of heads) {
    const base = [head.center[0], head.bottom];
    for (const line of lines) {
      const {first, last, span} = line;
      const [neck, hips] = first[1] < last[1] ? [first, last] : [last, first];
      if (span < 0.05 || hips[1] - neck[1] < span * 0.72) continue;
      const gap = distance(base, neck);
      if (gap > Math.max(0.035, head.height * 0.65)) continue;
      const score = gap / span;
      if (!body || score < body.score) body = {head, line, neck, hips, score};
    }
  }
  if (!body) throw new Error("请从头部下方画一笔向下的躯干线，再分别画手臂和腿。");
  const {head, line, neck, hips} = body;
  const length = line.span;
  const joints = {nose: head.center, neck};
  const limbs = new Map();
  // A limb is mounted at one end to the neck (arm) or the hips (leg). A hanging arm
  // can end next to the hips, so pick mounts globally instead of letting that arm
  // steal a leg slot.  Each slot is used at most once.
  const slotKeys = ["0-true", "0-false", "1-true", "1-false"];
  const slotIndex = new Map(slotKeys.map((key, index) => [key, index]));
  const candidatesByStroke = [];
  for (const stroke of lines) {
    // A folded limb can have a short end-to-end chord; use the drawn path length so it is not dropped.
    if (stroke === line || stroke === head || stroke.pathLength < length * 0.22) continue;
    const candidates = [];
    for (const [lower, base] of [[0, neck], [1, hips]]) {
      const firstGap = distance(base, stroke.first);
      const lastGap = distance(base, stroke.last);
      const reverse = lastGap < firstGap;
      const gap = reverse ? lastGap : firstGap;
      // Arms are often attached around the middle of the torso, up to ~half a torso
      // from the neck/hips; 0.48 was too tight and silently dropped those limbs.
      if (gap > length * 0.6) continue;
      const path = reverse ? [...stroke.points].reverse() : stroke.points;
      const anchor = path[0], tip = path.at(-1);
      const side = Math.abs(anchor[0] - base[0]) * aspect > length * 0.05 ? anchor[0] : tip[0];
      const left = side < base[0];
      const key = `${lower}-${left}`;
      let cost = gap;
      // A leg hangs down from the hips; a stroke pointing up from the hips is
      // much more likely to be a hanging arm whose wrist landed near the hip.
      if (lower === 1 && tip[1] < anchor[1]) cost += (anchor[1] - tip[1]) * 0.9;
      candidates.push({base, lower, gap, path, left, key, cost});
    }
    if (candidates.length) candidatesByStroke.push(candidates);
  }
  // Dynamic programming over the 4 possible limb slots. First maximize the number
  // of recovered limbs, then minimize the total mount cost.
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
  if (!limbs.size) throw new Error("请在躯干上接至少一条手臂或腿。每条肢体单独画一笔。");
  return {joints};
}
