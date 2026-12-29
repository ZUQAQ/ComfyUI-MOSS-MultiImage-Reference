import {POSE_JOINTS, POSE_EDGES, POSE_STROKES, applyPoseStroke} from "./pose_geometry.js";
import {completeFullBodyJoints, inferStickFigure} from "./stick_figure.js";

const jointKeys = Object.keys(POSE_JOINTS);

const MIRROR_PAIRS = [
  ["rs", "ls"],
  ["re", "le"],
  ["rw", "lw"],
  ["rh", "lh"],
  ["rk", "lk"],
  ["ra", "la"],
];

/** Built-in normalized [0..1] human-friendly pose templates. */
export const POSE_TEMPLATES = Object.freeze({
  stand: {
    label: "标准站姿",
    joints: {
      nose: [0.50, 0.14], neck: [0.50, 0.24],
      rs: [0.41, 0.25], re: [0.37, 0.39], rw: [0.35, 0.52],
      ls: [0.59, 0.25], le: [0.63, 0.39], lw: [0.65, 0.52],
      rh: [0.44, 0.53], rk: [0.43, 0.71], ra: [0.43, 0.89],
      lh: [0.56, 0.53], lk: [0.57, 0.71], la: [0.57, 0.89],
    },
  },
  half: {
    label: "半身特写",
    joints: {
      nose: [0.50, 0.22], neck: [0.50, 0.38],
      rs: [0.35, 0.41], re: [0.28, 0.65], rw: [0.32, 0.86],
      ls: [0.65, 0.41], le: [0.72, 0.65], lw: [0.68, 0.86],
    },
  },
  wave: {
    label: "活力挥手",
    joints: {
      nose: [0.50, 0.15], neck: [0.50, 0.25],
      rs: [0.41, 0.26], re: [0.31, 0.21], rw: [0.27, 0.10],
      ls: [0.59, 0.27], le: [0.64, 0.40], lw: [0.61, 0.52],
      rh: [0.45, 0.53], rk: [0.43, 0.71], ra: [0.41, 0.89],
      lh: [0.56, 0.54], lk: [0.58, 0.71], la: [0.60, 0.89],
    },
  },
  walk: {
    label: "漫步行走",
    joints: {
      nose: [0.51, 0.14], neck: [0.50, 0.24],
      rs: [0.42, 0.25], re: [0.47, 0.38], rw: [0.53, 0.48],
      ls: [0.58, 0.25], le: [0.53, 0.38], lw: [0.46, 0.47],
      rh: [0.45, 0.52], rk: [0.52, 0.70], ra: [0.57, 0.88],
      lh: [0.55, 0.52], lk: [0.45, 0.70], la: [0.39, 0.87],
    },
  },
  sit: {
    label: "端坐姿态",
    joints: {
      nose: [0.50, 0.18], neck: [0.50, 0.29],
      rs: [0.41, 0.31], re: [0.38, 0.45], rw: [0.44, 0.55],
      ls: [0.59, 0.31], le: [0.62, 0.45], lw: [0.56, 0.55],
      rh: [0.44, 0.56], rk: [0.36, 0.64], ra: [0.38, 0.85],
      lh: [0.56, 0.56], lk: [0.64, 0.64], la: [0.62, 0.85],
    },
  },
});

function clamp01(v) {
  return Math.min(1, Math.max(0, Number(v) || 0));
}

function sanitizePose(raw) {
  if (!raw || typeof raw !== "object" || !raw.joints || typeof raw.joints !== "object") return {joints: {}};
  const joints = {};
  for (const k of jointKeys) {
    const v = raw.joints[k];
    if (Array.isArray(v) && v.length >= 2 && Number.isFinite(v[0]) && Number.isFinite(v[1])) {
      joints[k] = [clamp01(v[0]), clamp01(v[1])];
    }
  }
  return {joints};
}

function validEdges(pose) {
  let n = 0;
  for (const [a, b] of POSE_EDGES) {
    const first = pose.joints[a], second = pose.joints[b];
    if (first && second && Math.hypot(first[0] - second[0], first[1] - second[1]) > 1e-9) n++;
  }
  return n;
}

function clonePose(p) {
  const out = {joints: {}};
  for (const [k, v] of Object.entries(p?.joints || {})) out.joints[k] = [v[0], v[1]];
  return out;
}

export function mirrorPoseHorizontally(pose) {
  const src = pose?.joints || {};
  const flipped = {};
  for (const [k, pt] of Object.entries(src)) {
    flipped[k] = [clamp01(1 - pt[0]), clamp01(pt[1])];
  }
  const out = {...flipped};
  for (const [a, b] of MIRROR_PAIRS) {
    const hasA = Boolean(flipped[a]);
    const hasB = Boolean(flipped[b]);
    if (hasA && hasB) {
      out[a] = flipped[b];
      out[b] = flipped[a];
    } else if (hasA) {
      out[b] = flipped[a];
      delete out[a];
    } else if (hasB) {
      out[a] = flipped[b];
      delete out[b];
    }
  }
  return {joints: out};
}

function poseBounds(pose) {
  const pts = Object.values(pose?.joints || {});
  if (pts.length < 2) return null;
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const [x, y] of pts) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  const pad = 0.035;
  return {
    minX: Math.max(0.01, minX - pad),
    minY: Math.max(0.01, minY - pad),
    maxX: Math.min(0.99, maxX + pad),
    maxY: Math.min(0.99, maxY + pad),
    cx: (minX + maxX) / 2,
    cy: (minY + maxY) / 2,
  };
}

function pointToSegmentPx(pt, a, b, W, H) {
  const px = pt[0] * W, py = pt[1] * H;
  const ax = a[0] * W, ay = a[1] * H;
  const bx = b[0] * W, by = b[1] * H;
  const dx = bx - ax, dy = by - ay;
  const len2 = dx * dx + dy * dy;
  if (len2 <= 1e-6) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function detectCanvasOpaqueBounds(bg) {
  if (!bg || !bg.width || !bg.height) return null;
  try {
    const c = document.createElement("canvas");
    const sw = Math.min(256, bg.width);
    const sh = Math.max(1, Math.round((bg.height / bg.width) * sw));
    c.width = sw;
    c.height = sh;
    const g = c.getContext("2d", {willReadFrequently: true});
    g.drawImage(bg, 0, 0, sw, sh);
    const data = g.getImageData(0, 0, sw, sh).data;
    let x0 = sw, y0 = sh, x1 = -1, y1 = -1;
    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        const a = data[(y * sw + x) * 4 + 3];
        if (a > 16) {
          if (x < x0) x0 = x;
          if (y < y0) y0 = y;
          if (x > x1) x1 = x;
          if (y > y1) y1 = y;
        }
      }
    }
    if (x1 <= x0 || y1 <= y0) return null;
    return [x0 / sw, y0 / sh, (x1 + 1) / sw, (y1 + 1) / sh];
  } catch {
    return null;
  }
}

export function fitPoseIntoBox(pose, [bx0, by0, bx1, by1]) {
  const pts = Object.entries(pose?.joints || {});
  if (pts.length < 2) return clonePose(pose);
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const [, [x, y]] of pts) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  const srcW = Math.max(0.04, maxX - minX);
  const srcH = Math.max(0.04, maxY - minY);
  const dstW = Math.max(0.08, (bx1 - bx0) * 0.86);
  const dstH = Math.max(0.08, (by1 - by0) * 0.88);
  const scale = Math.min(dstW / srcW, dstH / srcH);
  const srcCx = (minX + maxX) / 2;
  const srcCy = (minY + maxY) / 2;
  const dstCx = (bx0 + bx1) / 2;
  const dstCy = (by0 + by1) / 2;
  const joints = {};
  for (const [k, [x, y]] of pts) {
    joints[k] = [clamp01(dstCx + (x - srcCx) * scale), clamp01(dstCy + (y - srcCy) * scale)];
  }
  return {joints};
}

export function createPoseBrush({getSize, getBackground, initial, fitSubject, autoStick = false, embedded = false, onSave, onClose}) {
  const style = document.createElement("style");
  style.textContent = `
.pb-wrap{font:var(--bl-font,12px/1.35 system-ui,sans-serif);color:var(--bl-text,#ddd);background:var(--bl-panel,#2a2a2a);padding:8px;border-radius:6px;width:100%;height:100%;max-width:100%;box-sizing:border-box;display:flex;flex-direction:column;gap:6px;min-height:0}
.pb-wrap *{box-sizing:border-box}
.pb-bar{display:flex;flex-wrap:wrap;gap:5px;align-items:center;padding:5px 7px;background:var(--bl-header,#303030);border:1px solid var(--bl-border,#444);border-radius:4px;flex:0 0 auto}
.pb-templates{display:flex;flex-wrap:wrap;gap:4px;align-items:center;padding:4px 7px;background:var(--bl-subpanel,#262626);border:1px solid var(--bl-border,#444);border-radius:4px;flex:0 0 auto}
.pb-tpl-label{font-size:11px;color:var(--bl-text-muted,#999);margin-right:2px;font-weight:600}
.pb-bar button,.pb-bar select,.pb-bar input,.pb-templates button{font:inherit;font-size:11.5px;background:var(--bl-widget,#222);color:var(--bl-text,#eee);border:1px solid var(--bl-border,#444);border-radius:4px;padding:0 8px;height:24px}
.pb-bar button,.pb-templates button{cursor:pointer;white-space:nowrap}
.pb-bar button:hover:not(:disabled),.pb-templates button:hover:not(:disabled){background:var(--bl-widget-hover,#3f3f46)}
.pb-bar button.is-active,.pb-bar button.pb-primary{background:var(--bl-blue,#3b82f6);border-color:var(--bl-blue-dim,#2563eb);color:#fff;font-weight:600}
.pb-bar button:disabled,.pb-templates button:disabled{opacity:.42;cursor:not-allowed}
.pb-bar label{display:inline-flex;gap:5px;align-items:center;color:var(--bl-text-muted,#aaa);font-size:11.5px;cursor:pointer}
.pb-bar input[type="checkbox"]{height:14px;width:14px;padding:0;accent-color:var(--bl-blue,#3b82f6)}
.pb-seg{display:inline-flex;gap:0}
.pb-seg button{border-radius:0;margin-left:-1px}
.pb-seg button:first-child{border-radius:4px 0 0 4px;margin-left:0}
.pb-seg button:last-child{border-radius:0 4px 4px 0}
.pb-spacer{flex:1 1 auto}
.pb-stage-holder{flex:1 1 auto;min-height:240px;display:flex;align-items:center;justify-content:center;overflow:hidden;background:#14161a;border:1px solid var(--bl-border,#444);border-radius:4px;padding:6px}
.pb-stage{position:relative;border:1px solid var(--bl-border,#555);border-radius:3px;overflow:hidden;display:inline-block;background-color:#22252b;background-image:linear-gradient(45deg,#2c3038 25%,transparent 25%),linear-gradient(-45deg,#2c3038 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#2c3038 75%),linear-gradient(-45deg,transparent 75%,#2c3038 75%);background-size:16px 16px;background-position:0 0,0 8px,8px -8px,-8px 0;box-shadow:0 8px 24px rgba(0,0,0,.55)}
.pb-stage canvas{display:block;width:100%;height:100%;touch-action:none}
.pb-footer{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;align-items:center;flex:0 0 auto}
.pb-status{min-height:1.35em;color:var(--bl-text,#d4d4d8);font-size:11.5px}
.pb-status.err{color:var(--bl-red,#f87171)}
.pb-current{font-size:11px;color:var(--bl-text-muted,#9ca3af)}`;

  const wrap = document.createElement("div");
  wrap.className = "pb-wrap";
  wrap.tabIndex = 0;
  wrap.appendChild(style);

  const bar = document.createElement("div");
  bar.className = "pb-bar";
  wrap.appendChild(bar);

  const tplBar = document.createElement("div");
  tplBar.className = "pb-templates";
  tplBar.appendChild(Object.assign(document.createElement("span"), {className: "pb-tpl-label", textContent: "一键模板"}));
  wrap.appendChild(tplBar);

  const modeSel = document.createElement("select");
  modeSel.setAttribute("aria-label", "绘制模式");
  modeSel.hidden = true;
  modeSel.append(new Option("调姿态", "joint"), new Option("线段画笔", "stroke"));
  if (autoStick) modeSel.prepend(new Option("画火柴人", "stick"));

  const modeSeg = document.createElement("div");
  modeSeg.className = "pb-seg";
  modeSeg.setAttribute("role", "group");
  modeSeg.setAttribute("aria-label", "骨架工具");
  const modeBtns = new Map();
  const modeOptions = autoStick
    ? [["joint", "调姿态（推荐）"], ["stick", "手绘火柴人"], ["stroke", "单肢画笔"]]
    : [["joint", "调姿态"], ["stroke", "单肢画笔"]];
  for (const [val, lbl] of modeOptions) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = lbl;
    b.onclick = () => setMode(val);
    modeBtns.set(val, b);
    modeSeg.append(b);
  }
  bar.append(modeSel, modeSeg);

  const jointSel = document.createElement("select");
  jointSel.setAttribute("aria-label", "放置缺失关节");
  jointSel.title = "点击画布空白处时要补放的关节（已有骨架可直接拖动任意关节或骨骼）";
  for (const k of jointKeys) jointSel.appendChild(new Option(`补点：${POSE_JOINTS[k]}`, k));
  bar.appendChild(jointSel);

  const strokeSel = document.createElement("select");
  strokeSel.setAttribute("aria-label", "线段类型");
  for (const s of Object.keys(POSE_STROKES)) strokeSel.appendChild(new Option(s, s));
  bar.appendChild(strokeSel);

  const inferBtn = document.createElement("button");
  inferBtn.type = "button";
  inferBtn.className = "pb-primary";
  inferBtn.textContent = "应用火柴人";
  if (autoStick) bar.appendChild(inferBtn);

  const popStrokeBtn = document.createElement("button");
  popStrokeBtn.type = "button";
  popStrokeBtn.textContent = "删上一笔";
  if (autoStick) bar.appendChild(popStrokeBtn);

  const mirrorBtn = document.createElement("button");
  mirrorBtn.type = "button";
  mirrorBtn.textContent = "左右镜像";
  mirrorBtn.title = "水平翻转姿态并自动互换左右关节颜色";
  bar.appendChild(mirrorBtn);

  const completeBtn = document.createElement("button");
  completeBtn.type = "button";
  completeBtn.textContent = "补全全身";
  completeBtn.title = "将半身/残缺骨架自动按比例补齐为全身 14 关节";
  bar.appendChild(completeBtn);

  const fitScopeBtn = document.createElement("button");
  fitScopeBtn.type = "button";
  fitScopeBtn.textContent = "放入涂选区";
  fitScopeBtn.title = "自动把当前骨架缩放并居中到已涂抹的作用域范围内";
  bar.appendChild(fitScopeBtn);

  if (fitSubject) {
    const fitBtn = document.createElement("button");
    fitBtn.type = "button";
    fitBtn.textContent = "放入主体范围";
    fitBtn.onclick = () => {
      try {
        if (validEdges(pose) < 2) throw new Error("请先放置预设模板或画出至少两段相连骨骼。");
        const fitted = fitSubject(pose);
        pushHistory();
        pose = fitted;
        setStatus("骨架已自动对齐到主体范围。");
        updateControls();
        draw();
      } catch (error) {
        setStatus(error.message, true);
      }
    };
    bar.appendChild(fitBtn);
  }

  const spacer = document.createElement("span");
  spacer.className = "pb-spacer";
  bar.appendChild(spacer);

  const bgLabel = document.createElement("label");
  const bgChk = document.createElement("input");
  bgChk.type = "checkbox";
  bgChk.checked = true;
  bgLabel.append(bgChk, autoStick ? "显示作用域" : "显示底图");
  bar.appendChild(bgLabel);

  const undoBtn = document.createElement("button");
  undoBtn.type = "button";
  undoBtn.textContent = "撤销";
  undoBtn.title = "撤销上一步 (Ctrl+Z)";
  bar.appendChild(undoBtn);

  const clearBtn = document.createElement("button");
  clearBtn.type = "button";
  clearBtn.textContent = "清空";
  bar.appendChild(clearBtn);

  const saveBtn = document.createElement("button");
  saveBtn.type = "button";
  saveBtn.className = "pb-primary";
  saveBtn.textContent = "保存骨架";
  if (!embedded) bar.appendChild(saveBtn);

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.textContent = autoStick ? "返回作用域" : fitSubject ? "返回主体权重" : "返回特征图层";
  if (!embedded) bar.appendChild(closeBtn);

  const stageHolder = document.createElement("div");
  stageHolder.className = "pb-stage-holder";
  const stage = document.createElement("div");
  stage.className = "pb-stage";
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-label", "姿势骨架画布");
  stage.appendChild(canvas);
  stageHolder.appendChild(stage);
  wrap.appendChild(stageHolder);

  const footer = document.createElement("div");
  footer.className = "pb-footer";
  const statusEl = document.createElement("div");
  statusEl.className = "pb-status";
  statusEl.setAttribute("role", "status");
  statusEl.setAttribute("aria-live", "polite");
  const curLabel = document.createElement("div");
  curLabel.className = "pb-current";
  footer.append(statusEl, curLabel);
  wrap.appendChild(footer);

  // State
  let pose = sanitizePose(initial);
  let history = [];
  // Default to "joint" when a pose exists; if blank, still start in "joint" with 1-click templates visible (or stick when user clicks stick)!
  let mode = validEdges(pose) >= 2 ? "joint" : (autoStick ? "stick" : "joint");
  let strokes = [];
  let ghostPose = null;
  let currentJoint = jointKeys[0];
  let hoverJoint = null;
  let hoverBone = false;
  let hoverCorner = null;
  let strokePath = [];
  let dragging = null;
  let bgImage = null;
  let bgReady = false;
  let size = {width: 640, height: 640};

  const COLORS = ["#ff3b30","#ff7a00","#ffb800","#ffe600","#a6ff00","#22c55e","#06b6d4","#3b82f6","#6366f1","#d946ef","#ffffff"];
  const jointColor = k => COLORS[jointKeys.indexOf(k) % COLORS.length] || "#fff";

  // Populate 1-click template buttons
  for (const [tplKey, tpl] of Object.entries(POSE_TEMPLATES)) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `+ ${tpl.label}`;
    b.title = `一键载入「${tpl.label}」骨架（载入后可直接拖关节、拖骨骼整体平移、拖四角缩放）`;
    b.onclick = () => {
      pushHistory();
      let next = clonePose(tpl);
      const scopeBox = bgImage ? detectCanvasOpaqueBounds(bgImage) : null;
      if (scopeBox && (scopeBox[2] - scopeBox[0] < 0.92 || scopeBox[3] - scopeBox[1] < 0.92)) {
        next = fitPoseIntoBox(next, scopeBox);
      }
      pose = next;
      strokes = [];
      ghostPose = null;
      setMode("joint");
      setStatus(`已载入「${tpl.label}」：直接拖圆点调关节、拖骨骼线整体移动、拖虚线框四角整体缩放。`);
      draw();
    };
    tplBar.appendChild(b);
  }

  function setStatus(msg, isErr = false) {
    statusEl.textContent = msg || "";
    statusEl.classList.toggle("err", !!isErr);
  }

  function setMode(nextMode) {
    mode = nextMode;
    modeSel.value = nextMode;
    strokePath = [];
    updateControls();
    draw();
  }

  function recomputeGhost() {
    ghostPose = null;
    if (!strokes.length) return null;
    try {
      const inferred = inferStickFigure(strokes, size.width / Math.max(1, size.height));
      if (validEdges(inferred) >= 2) {
        ghostPose = inferred;
      }
    } catch {
      ghostPose = null;
    }
    return ghostPose;
  }

  function updateControls() {
    const ej = validEdges(pose);
    const nj = Object.keys(pose.joints).length;
    for (const [k, btn] of modeBtns.entries()) {
      const on = k === mode;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-pressed", String(on));
    }
    const missingCount = jointKeys.filter(k => !pose.joints[k]).length;
    saveBtn.disabled = !(ej >= 2 && nj >= 3);
    undoBtn.disabled = history.length === 0;
    mirrorBtn.disabled = nj < 2;
    completeBtn.disabled = nj < 2 || missingCount === 0;
    fitScopeBtn.disabled = nj < 2;
    jointSel.hidden = mode !== "joint" || missingCount === 0;
    strokeSel.hidden = mode !== "stroke";
    inferBtn.hidden = mode !== "stick";
    popStrokeBtn.hidden = mode !== "stick";
    popStrokeBtn.disabled = strokes.length === 0;
    inferBtn.disabled = !ghostPose;

    if (mode === "joint") {
      curLabel.textContent = nj >= 3
        ? `当前 ${nj}/14 关节（支持半身或全身）· 拖圆点调动作 · 拖骨骼线整体平移 · 拖四角缩放`
        : "点上方「一键模板」秒建骨架，或切换到「手绘火柴人」自由画";
    } else if (mode === "stick") {
      curLabel.textContent = "画法：头画圈(O) + 竖线躯干(|) + 一笔横穿双臂(—) + 倒V双腿(/\\)；只画上半身也可直接应用！";
    } else {
      curLabel.textContent = `${strokeSel.value}：从靠近躯干一端拖向手腕/脚踝`;
    }
  }

  function pushHistory() {
    history.push({pose: clonePose(pose), strokes: strokes.map(s => s.map(p => [p[0], p[1]]))});
    if (history.length > 30) history.shift();
  }

  function resize() {
    const s = getSize ? getSize() : {width: 640, height: 640};
    size = {width: Math.max(64, s.width | 0), height: Math.max(64, s.height | 0)};
    canvas.width = size.width;
    canvas.height = size.height;
    const holderRect = stageHolder.getBoundingClientRect();
    const availW = Math.max(260, (holderRect.width || 680) - 16);
    const availH = Math.max(240, (holderRect.height || 460) - 16);
    const scale = Math.min(1.35, availW / size.width, availH / size.height);
    stage.style.width = `${Math.max(120, Math.round(size.width * scale))}px`;
    stage.style.height = `${Math.max(120, Math.round(size.height * scale))}px`;
    draw();
  }

  function toNorm(e) {
    const r = canvas.getBoundingClientRect();
    const x = (e.clientX - r.left) / (r.width || 1);
    const y = (e.clientY - r.top) / (r.height || 1);
    return [clamp01(x), clamp01(y)];
  }

  function nearestJoint(pt, maxScreenPx = 22) {
    let best = null, bd = Infinity;
    const r = canvas.getBoundingClientRect();
    const rw = r.width || size.width;
    const rh = r.height || size.height;
    for (const [k, v] of Object.entries(pose.joints)) {
      const d = Math.hypot((v[0] - pt[0]) * rw, (v[1] - pt[1]) * rh);
      if (d < bd && d <= maxScreenPx) {
        bd = d;
        best = k;
      }
    }
    return best;
  }

  function hitScaleCorner(pt, maxScreenPx = 14) {
    const b = poseBounds(pose);
    if (!b) return null;
    const r = canvas.getBoundingClientRect();
    const rw = r.width || size.width;
    const rh = r.height || size.height;
    const corners = [
      ["nw", [b.minX, b.minY], [b.maxX, b.maxY]],
      ["ne", [b.maxX, b.minY], [b.minX, b.maxY]],
      ["se", [b.maxX, b.maxY], [b.minX, b.minY]],
      ["sw", [b.minX, b.maxY], [b.maxX, b.minY]],
    ];
    for (const [name, corner, anchor] of corners) {
      const d = Math.hypot((corner[0] - pt[0]) * rw, (corner[1] - pt[1]) * rh);
      if (d <= maxScreenPx) return {name, corner, anchor};
    }
    return null;
  }

  function hitAnyBone(pt, maxScreenPx = 14) {
    const r = canvas.getBoundingClientRect();
    const rw = r.width || size.width;
    const rh = r.height || size.height;
    for (const [a, b] of POSE_EDGES) {
      const pa = pose.joints[a], pb = pose.joints[b];
      if (!pa || !pb) continue;
      if (pointToSegmentPx(pt, pa, pb, rw, rh) <= maxScreenPx) return true;
    }
    return false;
  }

  function renderSkeleton(ctx, targetPose, W, H, {alpha = 1, dashed = false} = {}) {
    if (!targetPose?.joints) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    if (dashed) ctx.setLineDash([7, 5]);
    ctx.lineCap = "round";
    ctx.lineWidth = Math.max(3, W / 125);
    for (const [a, b, color] of POSE_EDGES) {
      const pa = targetPose.joints[a], pb = targetPose.joints[b];
      if (!pa || !pb) continue;
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(pa[0] * W, pa[1] * H);
      ctx.lineTo(pb[0] * W, pb[1] * H);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    // Draw head ring between nose and neck for clear visual orientation
    const nose = targetPose.joints.nose, neck = targetPose.joints.neck;
    if (nose && neck) {
      const headR = Math.max(6, Math.hypot((nose[0] - neck[0]) * W, (nose[1] - neck[1]) * H) * 0.52);
      ctx.strokeStyle = "rgba(255,255,255,0.45)";
      ctx.lineWidth = Math.max(1.5, W / 280);
      ctx.beginPath();
      ctx.arc(nose[0] * W, nose[1] * H, headR, 0, Math.PI * 2);
      ctx.stroke();
    }
    const dotR = Math.max(5.5, W / 88);
    for (const [k, v] of Object.entries(targetPose.joints)) {
      const x = v[0] * W, y = v[1] * H;
      ctx.fillStyle = "rgba(0,0,0,0.65)";
      ctx.beginPath();
      ctx.arc(x, y, dotR + 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = jointColor(k);
      ctx.beginPath();
      ctx.arc(x, y, dotR, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = hoverJoint === k && !dashed ? 2.5 : 1.25;
      ctx.beginPath();
      ctx.arc(x, y, hoverJoint === k && !dashed ? dotR + 3.5 : dotR, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  function draw() {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    if (bgChk.checked && bgImage && bgReady) {
      ctx.save();
      ctx.globalAlpha = 0.85;
      try { ctx.drawImage(bgImage, 0, 0, W, H); } catch {}
      ctx.restore();
    }

    // Bounding box & 4 corner scale handles in "joint" mode
    const bounds = mode === "joint" ? poseBounds(pose) : null;
    if (bounds) {
      ctx.save();
      const bx = bounds.minX * W, by = bounds.minY * H;
      const bw = (bounds.maxX - bounds.minX) * W, bh = (bounds.maxY - bounds.minY) * H;
      ctx.strokeStyle = hoverBone ? "rgba(96,165,250,0.85)" : "rgba(255,255,255,0.28)";
      ctx.lineWidth = Math.max(1.2, W / 360);
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(bx, by, bw, bh);
      ctx.setLineDash([]);
      const hs = Math.max(7, W / 72);
      for (const [cname, cx, cy] of [
        ["nw", bx, by],
        ["ne", bx + bw, by],
        ["se", bx + bw, by + bh],
        ["sw", bx, by + bh],
      ]) {
        ctx.fillStyle = hoverCorner?.name === cname ? "#60a5fa" : "#f4f4f5";
        ctx.strokeStyle = "#18181b";
        ctx.lineWidth = 1.5;
        ctx.fillRect(cx - hs / 2, cy - hs / 2, hs, hs);
        ctx.strokeRect(cx - hs / 2, cy - hs / 2, hs, hs);
      }
      ctx.restore();
    }

    // Active skeleton (dimmed slightly when drawing new stick figure on top)
    renderSkeleton(ctx, pose, W, H, {alpha: mode === "stick" && strokes.length ? 0.25 : 1});

    // Live ghost skeleton inferred from stick-figure strokes
    if (mode === "stick" && ghostPose) {
      renderSkeleton(ctx, ghostPose, W, H, {alpha: 0.78, dashed: true});
    }

    // Hand-drawn stick-figure strokes
    if (mode === "stick") {
      ctx.save();
      ctx.lineWidth = Math.max(3, W / 160);
      ctx.strokeStyle = "#f8fafc";
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (const points of strokes) {
        if (!points.length) continue;
        ctx.beginPath();
        ctx.moveTo(points[0][0] * W, points[0][1] * H);
        for (const [x, y] of points.slice(1)) ctx.lineTo(x * W, y * H);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Active stroke preview
    if (strokePath.length > 1) {
      ctx.save();
      ctx.strokeStyle = mode === "stick" ? "#60a5fa" : "#22d3ee";
      ctx.lineWidth = Math.max(2.5, W / 180);
      ctx.lineCap = "round";
      if (mode !== "stick") ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(strokePath[0][0] * W, strokePath[0][1] * H);
      for (let i = 1; i < strokePath.length; i++) ctx.lineTo(strokePath[i][0] * W, strokePath[i][1] * H);
      ctx.stroke();
      ctx.restore();
    }

    // Floating Chinese joint label when hovering/dragging a joint
    const activeJ = dragging?.kind === "joint" ? dragging.joint : hoverJoint;
    if (mode === "joint" && activeJ && pose.joints[activeJ]) {
      const [jx, jy] = pose.joints[activeJ];
      const px = jx * W, py = jy * H;
      const text = POSE_JOINTS[activeJ] || activeJ;
      ctx.save();
      ctx.font = `600 ${Math.max(12, Math.round(W / 44))}px system-ui, sans-serif`;
      const tw = ctx.measureText(text).width + 12;
      const th = Math.max(20, Math.round(W / 28));
      const lx = Math.min(W - tw - 4, Math.max(4, px + 10));
      const ly = Math.max(4, py - th - 8);
      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.strokeStyle = "rgba(96, 165, 250, 0.8)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(lx, ly, tw, th, 4) : ctx.rect(lx, ly, tw, th);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#f8fafc";
      ctx.textBaseline = "middle";
      ctx.fillText(text, lx + 6, ly + th / 2);
      ctx.restore();
    }
  }

  function applyInferredStick(silent = false) {
    const inferred = inferStickFigure(strokes, size.width / Math.max(1, size.height));
    if (validEdges(inferred) < 2) {
      throw new Error("火柴人笔画还不够完整，请画出头部圆圈、躯干和至少一条肢体。");
    }
    pushHistory();
    pose = sanitizePose(inferred);
    strokes = [];
    ghostPose = null;
    const count = Object.keys(pose.joints).length;
    setMode("joint");
    if (!silent) {
      setStatus(
        count === 14
          ? "已生成完整 14 关节全身骨架！可直接拖圆点微调、拖骨骼整体移动。"
          : `已生成 ${count} 关节局部/半身骨架（可直接保存使用，或点「补全全身」自动生成双腿）。`
      );
    }
    return pose;
  }

  function onDown(e) {
    wrap.focus({preventScroll: true});
    if (dragging || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    const pt = toNorm(e);

    if (mode === "joint") {
      const hitJ = nearestJoint(pt, 24);
      if (hitJ) {
        pushHistory();
        dragging = {
          kind: "joint",
          joint: hitJ,
          offset: [pose.joints[hitJ][0] - pt[0], pose.joints[hitJ][1] - pt[1]],
          id: e.pointerId,
        };
        currentJoint = hitJ;
        jointSel.value = hitJ;
        setStatus(`正在调整「${POSE_JOINTS[hitJ]}」`);
        draw();
        return;
      }
      const corner = hitScaleCorner(pt, 16);
      if (corner) {
        pushHistory();
        const startDist = Math.max(0.03, Math.hypot(pt[0] - corner.anchor[0], pt[1] - corner.anchor[1]));
        dragging = {
          kind: "scale",
          anchor: corner.anchor,
          startDist,
          basePose: clonePose(pose),
          id: e.pointerId,
        };
        setStatus("拖动四角整体等比缩放骨架");
        draw();
        return;
      }
      if (hitAnyBone(pt, 16) || e.shiftKey) {
        if (Object.keys(pose.joints).length >= 2) {
          pushHistory();
          dragging = {
            kind: "translate",
            startPt: pt,
            basePose: clonePose(pose),
            id: e.pointerId,
          };
          setStatus("整体拖动平移骨架");
          draw();
          return;
        }
      }
      // Place next missing joint if user clicks empty space while joints are missing
      const missingKey = !pose.joints[currentJoint] ? currentJoint : jointKeys.find(k => !pose.joints[k]);
      if (missingKey) {
        pushHistory();
        pose.joints[missingKey] = pt;
        const nextMissing = jointKeys.find(k => !pose.joints[k]);
        if (nextMissing) {
          currentJoint = nextMissing;
          jointSel.value = nextMissing;
        }
        setStatus(`已放置「${POSE_JOINTS[missingKey]}」`);
        updateControls();
        draw();
      }
      return;
    }

    strokePath = [pt];
    dragging = {kind: "stroke", id: e.pointerId};
    setStatus(mode === "stick" ? "正在绘制火柴人笔画…" : `正在绘制「${strokeSel.value}」…`);
    draw();
  }

  function onMove(e) {
    const pt = toNorm(e);
    if (!dragging) {
      if (mode === "joint") {
        const hj = nearestJoint(pt, 24);
        const hc = hj ? null : hitScaleCorner(pt, 16);
        const hb = !hj && !hc ? hitAnyBone(pt, 16) : false;
        if (hj !== hoverJoint || Boolean(hc) !== Boolean(hoverCorner) || hb !== hoverBone) {
          hoverJoint = hj;
          hoverCorner = hc;
          hoverBone = hb;
          canvas.style.cursor = hj ? "grab" : hc ? "nwse-resize" : hb ? "move" : "crosshair";
          draw();
        }
      } else {
        canvas.style.cursor = "crosshair";
      }
      return;
    }
    if (dragging.id !== e.pointerId) return;

    if (dragging.kind === "stroke") {
      const last = strokePath[strokePath.length - 1];
      if (!last || Math.hypot((pt[0] - last[0]) * canvas.width, (pt[1] - last[1]) * canvas.height) > 3) {
        strokePath.push(pt);
      }
    } else if (dragging.kind === "joint") {
      const j = dragging.joint;
      pose.joints[j] = [clamp01(pt[0] + dragging.offset[0]), clamp01(pt[1] + dragging.offset[1])];
    } else if (dragging.kind === "translate") {
      const dx = pt[0] - dragging.startPt[0];
      const dy = pt[1] - dragging.startPt[1];
      for (const [k, [bx, by]] of Object.entries(dragging.basePose.joints)) {
        pose.joints[k] = [clamp01(bx + dx), clamp01(by + dy)];
      }
    } else if (dragging.kind === "scale") {
      const curDist = Math.max(0.02, Math.hypot(pt[0] - dragging.anchor[0], pt[1] - dragging.anchor[1]));
      const ratio = Math.max(0.2, Math.min(3.5, curDist / dragging.startDist));
      const [ax, ay] = dragging.anchor;
      for (const [k, [bx, by]] of Object.entries(dragging.basePose.joints)) {
        pose.joints[k] = [clamp01(ax + (bx - ax) * ratio), clamp01(ay + (by - ay) * ratio)];
      }
    }
    draw();
  }

  function onUp(e) {
    if (!dragging || dragging.id !== e.pointerId) return;
    const d = dragging;
    dragging = null;
    try { canvas.releasePointerCapture(e.pointerId); } catch {}
    if (d.kind === "stroke") {
      const path = [...strokePath, toNorm(e)];
      strokePath = [];
      if (mode === "stick") {
        const moved = path.some(p => Math.hypot((p[0] - path[0][0]) * size.width, (p[1] - path[0][1]) * size.height) > 3);
        if (moved) {
          pushHistory();
          strokes = [...strokes, path].slice(-32);
        }
        const ghost = recomputeGhost();
        if (ghost) {
          const cnt = Object.keys(ghost.joints).length;
          if (cnt === 14) {
            pose = sanitizePose(ghost);
            strokes = [];
            ghostPose = null;
            setMode("joint");
            setStatus("已自动识别完整 14 关节火柴人！直接拖彩色圆点微调，或拖骨骼线整体移动。");
          } else {
            setStatus(`已实时识别 ${cnt} 个彩色虚线关节（半身可用）· 点「应用火柴人」即可使用，或继续补画双腿。`);
          }
        } else {
          setStatus(`已画 ${strokes.length} 笔（先画头圈 O，再画竖线躯干 |，再画手臂 — 或双腿 /\\）`);
        }
      } else if (path.length >= 2) {
        try {
          pushHistory();
          const res = applyPoseStroke(pose, strokeSel.value, path);
          if (res && typeof res === "object") pose = sanitizePose(res);
          setStatus(`已更新「${strokeSel.value}」`);
        } catch (err) {
          history.pop();
          setStatus("绘制线段失败：" + (err?.message || err), true);
        }
      }
    }
    updateControls();
    draw();
  }

  function onCancel(e) {
    if (!dragging || dragging.id !== e.pointerId) return;
    const d = dragging;
    dragging = null;
    try { canvas.releasePointerCapture(e.pointerId); } catch {}
    if (d.kind === "stroke") {
      strokePath = [];
    } else if (history.length) {
      ({pose, strokes} = history.pop());
      recomputeGhost();
    }
    updateControls();
    draw();
  }

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onCancel);
  canvas.addEventListener("pointerleave", () => {
    hoverJoint = null;
    hoverBone = false;
    hoverCorner = null;
    draw();
  });

  // Controls
  modeSel.addEventListener("change", () => setMode(modeSel.value));
  jointSel.addEventListener("change", () => { currentJoint = jointSel.value; updateControls(); draw(); });
  strokeSel.addEventListener("change", () => updateControls());
  bgChk.addEventListener("change", draw);

  wrap.addEventListener("keydown", ev => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
      ev.preventDefault();
      undoBtn.click();
    }
  });

  undoBtn.addEventListener("click", () => {
    if (!history.length) return;
    ({pose, strokes} = history.pop());
    recomputeGhost();
    setStatus("已撤销上一步");
    updateControls();
    draw();
  });

  popStrokeBtn.addEventListener("click", () => {
    if (!strokes.length) return;
    pushHistory();
    strokes = strokes.slice(0, -1);
    recomputeGhost();
    setStatus(strokes.length ? `已删上一笔，剩余 ${strokes.length} 笔` : "已清空火柴人笔画");
    updateControls();
    draw();
  });

  clearBtn.addEventListener("click", () => {
    pushHistory();
    pose = {joints: {}};
    strokes = [];
    ghostPose = null;
    strokePath = [];
    setStatus("已清空骨架（可点上方「一键模板」快速创建）");
    updateControls();
    draw();
  });

  mirrorBtn.addEventListener("click", () => {
    if (Object.keys(pose.joints).length < 2) return;
    pushHistory();
    pose = mirrorPoseHorizontally(pose);
    setStatus("已左右镜像翻转姿态");
    updateControls();
    draw();
  });

  completeBtn.addEventListener("click", () => {
    if (Object.keys(pose.joints).length < 2) return;
    pushHistory();
    pose = sanitizePose(completeFullBodyJoints(pose, size.width / Math.max(1, size.height)));
    setStatus("已按人体比例自动补全全身 14 关节");
    updateControls();
    draw();
  });

  fitScopeBtn.addEventListener("click", () => {
    const scopeBox = bgImage ? detectCanvasOpaqueBounds(bgImage) : null;
    if (!scopeBox) {
      setStatus("未检测到已涂抹的作用域图案，请先在「作用域画板」涂选区域。", true);
      return;
    }
    pushHistory();
    pose = fitPoseIntoBox(pose, scopeBox);
    setStatus("已自动将骨架缩放并对齐到涂选作用域内！");
    updateControls();
    draw();
  });

  inferBtn.onclick = () => {
    try {
      applyInferredStick(false);
      updateControls();
      draw();
    } catch (error) {
      setStatus(error.message, true);
    }
  };

  function readPose() {
    // If user drew a valid stick figure and clicked outer "保存并关闭" directly, auto-apply it!
    if (mode === "stick" && strokes.length && validEdges(pose) < 2) {
      applyInferredStick(true);
    }
    if (!Object.keys(pose.joints).length && !strokes.length) return null;
    if (validEdges(pose) < 2 || Object.keys(pose.joints).length < 3) {
      throw new Error("骨架至少需要 3 个相连关节点（可点上方「一键模板」或画完火柴人）。");
    }
    return clonePose(pose);
  }

  saveBtn.addEventListener("click", async () => {
    try {
      const next = readPose();
      if (!next) return;
      const result = await onSave?.(next);
      setStatus(result === false ? "保存未完成" : "骨架已保存", result === false);
    } catch (err) {
      setStatus("保存失败: " + (err?.message || err), true);
    }
  });
  closeBtn.addEventListener("click", () => { onClose?.(); });

  jointSel.value = currentJoint;
  modeSel.value = mode;

  function loadBackground() {
    const bg = getBackground ? getBackground() : null;
    if (bg && typeof bg === "object" && bg.width && bg.height) {
      bgImage = bg;
      if (typeof bg.complete !== "undefined" && !bg.complete) {
        bgReady = false;
        bg.addEventListener("load", () => { bgReady = true; draw(); }, {once: true});
      } else {
        bgReady = true;
      }
    } else {
      bgImage = null;
      bgReady = false;
    }
  }

  loadBackground();
  resize();
  updateControls();
  if (!Object.keys(pose.joints).length) {
    setStatus("提示：直接点上方「+ 标准站姿 / + 半身特写」最快；也可一笔双臂(—)+倒V双腿(/\\)手绘火柴人。");
  }

  return {
    element: wrap,
    readPose,
    refresh() {
      loadBackground();
      requestAnimationFrame(() => {
        resize();
        updateControls();
        draw();
      });
    },
  };
}
