import {POSE_JOINTS, POSE_EDGES, POSE_STROKES, applyPoseStroke} from "./pose_geometry.js";
import {inferStickFigure} from "./stick_figure.js";

const jointKeys = Object.keys(POSE_JOINTS);

function sanitizePose(raw) {
  if (!raw || typeof raw !== "object" || !raw.joints || typeof raw.joints !== "object") return {joints: {}};
  const joints = {};
  for (const k of jointKeys) {
    const v = raw.joints[k];
    if (Array.isArray(v) && v.length >= 2 && Number.isFinite(v[0]) && Number.isFinite(v[1])) {
      joints[k] = [Math.min(1, Math.max(0, +v[0])), Math.min(1, Math.max(0, +v[1]))];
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
  for (const [k, v] of Object.entries(p.joints)) out.joints[k] = [v[0], v[1]];
  return out;
}

export function createPoseBrush({getSize, getBackground, initial, fitSubject, autoStick = false, embedded = false, onSave, onClose}) {
  const style = document.createElement("style");
  style.textContent = `.pb-wrap{font:14px/1.4 system-ui,sans-serif;color:#e8e8e8;background:#111;padding:10px;border-radius:8px;max-width:100%;box-sizing:border-box}
.pb-wrap *{box-sizing:border-box}
.pb-bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}
.pb-bar button,.pb-bar select,.pb-bar input{font:inherit;background:#222;color:#eee;border:1px solid #444;border-radius:6px;padding:4px 8px}
.pb-bar button{cursor:pointer}
.pb-bar button:disabled{opacity:.45;cursor:not-allowed}
.pb-bar label{display:inline-flex;gap:4px;align-items:center}
.pb-stage{position:relative;background:#000;border:1px solid #333;border-radius:6px;overflow:hidden;display:inline-block;max-width:100%}
.pb-stage canvas{display:block;width:100%;height:auto;touch-action:none}
.pb-status{min-height:1.4em;margin-top:6px;color:#9dd}
.pb-status.err{color:#f88}
.pb-current{margin-top:8px}`;

  const wrap = document.createElement("div");
  wrap.className = "pb-wrap";
  wrap.appendChild(style);

  const bar = document.createElement("div");
  bar.className = "pb-bar";
  wrap.appendChild(bar);

  const modeSel = document.createElement("select");
  modeSel.setAttribute("aria-label", "绘制模式");
  const optJoint = new Option("画关节/拖关节", "joint");
  const optStroke = new Option("线段画笔", "stroke");
  modeSel.append(optJoint, optStroke);
  if (autoStick) modeSel.prepend(new Option("画火柴人", "stick"));
  bar.appendChild(modeSel);

  const jointSel = document.createElement("select");
  jointSel.setAttribute("aria-label", "当前关节");
  for (const k of jointKeys) jointSel.appendChild(new Option(POSE_JOINTS[k], k));
  bar.appendChild(jointSel);

  const strokeSel = document.createElement("select");
  strokeSel.setAttribute("aria-label", "线段类型");
  for (const s of Object.keys(POSE_STROKES)) strokeSel.appendChild(new Option(s, s));
  bar.appendChild(strokeSel);

  const bgLabel = document.createElement("label");
  const bgChk = document.createElement("input");
  bgChk.type = "checkbox";
  bgChk.checked = true;
  bgLabel.append(bgChk, autoStick ? "显示作用域" : "显示底图");
  bar.appendChild(bgLabel);

  const inferBtn = document.createElement("button");
  inferBtn.type = "button";
  inferBtn.textContent = "识别火柴人并生成骨架";
  if (autoStick) bar.appendChild(inferBtn);

  const undoBtn = document.createElement("button");
  undoBtn.type = "button";
  undoBtn.textContent = "撤销";
  bar.appendChild(undoBtn);

  const clearBtn = document.createElement("button");
  clearBtn.type = "button";
  clearBtn.textContent = "清空骨架";
  bar.appendChild(clearBtn);

  if (fitSubject) {
    const fitBtn = document.createElement("button");
    fitBtn.type = "button";
    fitBtn.textContent = "骨架放入主体范围";
    fitBtn.onclick = () => {
      try {
        if (validEdges(pose) < 2) throw new Error("请先手动画出至少两段相连的骨骼。");
        const fitted = fitSubject(pose);
        pushHistory();
        pose = fitted;
        setStatus("骨架的位置和大小已按主体权重范围调整。");
        updateControls();
        draw();
      } catch (error) {
        setStatus(error.message, true);
      }
    };
    bar.appendChild(fitBtn);
  }

  const saveBtn = document.createElement("button");
  saveBtn.type = "button";
  saveBtn.textContent = "保存骨架";
  if (!embedded) bar.appendChild(saveBtn);

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.textContent = autoStick ? "返回作用域" : fitSubject ? "返回主体权重" : "返回特征图层";
  if (!embedded) bar.appendChild(closeBtn);

  const stage = document.createElement("div");
  stage.className = "pb-stage";
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-label", "姿势骨架画布");
  stage.appendChild(canvas);
  wrap.appendChild(stage);

  const statusEl = document.createElement("div");
  statusEl.className = "pb-status";
  statusEl.setAttribute("role", "status");
  statusEl.setAttribute("aria-live", "polite");
  wrap.appendChild(statusEl);

  const curLabel = document.createElement("div");
  curLabel.className = "pb-current";
  wrap.appendChild(curLabel);

  // State
  let pose = sanitizePose(initial);
  let history = [];
  let mode = autoStick && !validEdges(pose) ? "stick" : "joint";
  let strokes = [];
  let currentJoint = jointKeys[0];
  let strokePath = [];
  let dragging = null;
  let bgImage = null;
  let bgReady = false;
  let size = {width: 0, height: 0};
  const COLORS = ["#ff0000","#ff5500","#ffaa00","#ffff00","#aaff00","#00ff55","#00ffff","#0088ff","#5500ff","#ff00aa","#ffffff"];
  const jointColor = k => COLORS[jointKeys.indexOf(k) % COLORS.length] || "#fff";

  function setStatus(msg, isErr) {
    statusEl.textContent = msg || "";
    statusEl.classList.toggle("err", !!isErr);
  }

  function updateControls() {
    const ej = validEdges(pose);
    const nj = Object.keys(pose.joints).length;
    saveBtn.disabled = !(ej >= 2 && nj >= 3);
    undoBtn.disabled = history.length === 0;
    jointSel.disabled = mode !== "joint";
    strokeSel.disabled = mode !== "stroke";
    jointSel.hidden = autoStick && mode !== "joint";
    strokeSel.hidden = autoStick && mode !== "stroke";
    inferBtn.hidden = mode !== "stick";
    inferBtn.disabled = strokes.length < 2;
    curLabel.textContent = mode === "joint"
      ? `${POSE_JOINTS[currentJoint]}${pose.joints[currentJoint] ? "（已放置，可拖动）" : "（点击画布放置）"}`
      : mode === "stick" ? "头画圆圈，躯干画一条竖线，每条手臂和腿各画一笔；画完四肢会自动生成骨架。"
      : `${strokeSel.value}（从靠近躯干的一端画向手腕或脚踝）`;
  }

  function pushHistory() {
    history.push({pose: clonePose(pose), strokes});
    if (history.length > 20) history.shift();
  }

  function resize() {
    const s = getSize ? getSize() : {width: 640, height: 640};
    size = {width: Math.max(1, s.width | 0), height: Math.max(1, s.height | 0)};
    canvas.width = size.width;
    canvas.height = size.height;
    stage.style.width = `min(${size.width}px, ${55 * size.width / size.height}vh)`;
    stage.style.maxWidth = "100%";
    draw();
  }

  function toNorm(e) {
    const r = canvas.getBoundingClientRect();
    const x = (e.clientX - r.left) / (r.width || 1);
    const y = (e.clientY - r.top) / (r.height || 1);
    return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))];
  }

  function nearestJoint(pt, maxPx) {
    let best = null, bd = Infinity;
    const r = canvas.getBoundingClientRect();
    for (const [k, v] of Object.entries(pose.joints)) {
      const dx = (v[0] - pt[0]) * r.width, dy = (v[1] - pt[1]) * r.height;
      const d = Math.hypot(dx, dy);
      if (d < bd && d <= maxPx) { bd = d; best = k; }
    }
    return best;
  }

  function draw() {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, W, H);
    if (bgChk.checked && bgImage && bgReady) {
      try { ctx.drawImage(bgImage, 0, 0, W, H); } catch {}
    }
    if (mode === "stick") {
      ctx.lineWidth = Math.max(2, W / 220);
      ctx.strokeStyle = "#e7eaf1";
      ctx.lineCap = "round";
      for (const points of strokes) {
        ctx.beginPath();
        ctx.moveTo(points[0][0] * W, points[0][1] * H);
        for (const [x, y] of points.slice(1)) ctx.lineTo(x * W, y * H);
        ctx.stroke();
      }
    }
    // edges
    ctx.lineWidth = Math.max(2, W / 160);
    for (const [a, b, color] of POSE_EDGES) {
      const pa = pose.joints[a], pb = pose.joints[b];
      if (!pa || !pb) continue;
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(pa[0] * W, pa[1] * H);
      ctx.lineTo(pb[0] * W, pb[1] * H);
      ctx.stroke();
    }
    // joints
    for (const [k, v] of Object.entries(pose.joints)) {
      const x = v[0] * W, y = v[1] * H;
      ctx.fillStyle = jointColor(k);
      ctx.beginPath();
      ctx.arc(x, y, Math.max(3, W / 120), 0, Math.PI * 2);
      ctx.fill();
      if (k === currentJoint && mode === "joint") {
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(x, y, Math.max(7, W / 70), 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    // stroke path preview
    if (strokePath.length > 1) {
      ctx.strokeStyle = "#0ff";
      ctx.lineWidth = Math.max(1, W / 400);
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(strokePath[0][0] * W, strokePath[0][1] * H);
      for (let i = 1; i < strokePath.length; i++) ctx.lineTo(strokePath[i][0] * W, strokePath[i][1] * H);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // Pointer events
  function onDown(e) {
    if (dragging || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    const pt = toNorm(e);
    if (mode === "joint") {
      const hit = nearestJoint(pt, 10);
      if (hit) {
        dragging = {joint: hit, offset: [pose.joints[hit][0] - pt[0], pose.joints[hit][1] - pt[1]], id: e.pointerId};
        pushHistory();
        setStatus(`拖动${POSE_JOINTS[hit]}`);
      } else {
        // place current joint
        const k = currentJoint;
        if (!pose.joints[k]) {
          pushHistory();
          pose.joints[k] = pt;
          setStatus(`已放置${POSE_JOINTS[k]}`);
          updateControls();
        } else {
          // start dragging existing current joint
          dragging = {joint: k, offset: [pose.joints[k][0] - pt[0], pose.joints[k][1] - pt[1]], id: e.pointerId};
          pushHistory();
          setStatus(`拖动${POSE_JOINTS[k]}`);
        }
      }
    } else {
      strokePath = [pt];
      dragging = {stroke: true, id: e.pointerId};
      setStatus("绘制折线中…");
    }
    draw();
  }

  function onMove(e) {
    if (!dragging || dragging.id !== e.pointerId) return;
    const pt = toNorm(e);
    if (dragging.stroke) {
      const last = strokePath[strokePath.length - 1];
      if (!last || Math.hypot((pt[0]-last[0])*canvas.width, (pt[1]-last[1])*canvas.height) > 4) {
        strokePath.push(pt);
      }
    } else {
      const j = dragging.joint;
      pose.joints[j] = [Math.min(1, Math.max(0, pt[0] + dragging.offset[0])), Math.min(1, Math.max(0, pt[1] + dragging.offset[1]))];
    }
    draw();
  }

  function onUp(e) {
    if (!dragging || dragging.id !== e.pointerId) return;
    const d = dragging;
    dragging = null;
    try { canvas.releasePointerCapture(e.pointerId); } catch {}
    if (d.stroke) {
      const path = [...strokePath, toNorm(e)];
      strokePath = [];
      if (mode === "stick") {
        if (path.some(p => Math.hypot((p[0] - path[0][0]) * size.width, (p[1] - path[0][1]) * size.height) > 3)) {
          pushHistory();
          strokes = [...strokes, path].slice(-32);
        }
        setStatus(`已画 ${strokes.length} 笔`);
        try {
          const inferred = inferStickFigure(strokes, size.width / size.height);
          if (Object.keys(inferred.joints).length === 14) {
            pose = inferred;
            modeSel.value = mode = "joint";
            setStatus("骨架已根据火柴人生成。拖动彩色关节调整姿势，再保存骨架。");
          }
        } catch {}
      } else if (path.length >= 2) {
        try {
          pushHistory();
          const res = applyPoseStroke(pose, strokeSel.value, path);
          if (res && typeof res === "object") pose = sanitizePose(res);
          setStatus(`线段画笔已应用: ${strokeSel.value}`);
        } catch (err) {
          history.pop();
          setStatus("应用线段失败: " + (err && err.message || err), true);
        }
      } else {
        setStatus("折线太短，未应用");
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
    if (d.stroke) {
      strokePath = [];
    } else if (history.length) {
      ({pose, strokes} = history.pop());
    }
    setStatus("操作已取消");
    updateControls();
    draw();
  }

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onCancel);

  // Controls
  modeSel.addEventListener("change", () => { mode = modeSel.value; strokePath = []; updateControls(); draw(); });
  jointSel.addEventListener("change", () => { currentJoint = jointSel.value; updateControls(); draw(); });
  strokeSel.addEventListener("change", () => updateControls());
  bgChk.addEventListener("change", draw);
  undoBtn.addEventListener("click", () => {
    if (!history.length) return;
    ({pose, strokes} = history.pop());
    setStatus("已撤销");
    updateControls();
    draw();
  });
  clearBtn.addEventListener("click", () => {
    pushHistory();
    pose = {joints: {}};
    strokes = [];
    strokePath = [];
    setStatus("已清空骨架");
    updateControls();
    draw();
  });
  inferBtn.onclick = () => {
    try {
      const inferred = inferStickFigure(strokes, size.width / size.height);
      const missing = jointKeys.filter(k => !inferred.joints?.[k]);
      if (missing.length) {
        throw new Error(`已识别 ${jointKeys.length - missing.length}/14 个关节，缺少：${missing.map(k => POSE_JOINTS[k]).join("、")}。请补画缺失肢体（每条单独一笔），或切换到「画关节/拖关节」手动补齐。`);
      }
      pushHistory();
      pose = inferred;
      modeSel.value = mode = "joint";
      setStatus("骨架已生成。拖动彩色关节调整姿势，再保存骨架。");
      updateControls();
      draw();
    } catch (error) {
      setStatus(error.message, true);
    }
  };
  function readPose() {
    if (!Object.keys(pose.joints).length && !strokes.length) return null;
    if (validEdges(pose) < 2 || Object.keys(pose.joints).length < 3) {
      throw new Error("请先识别火柴人，或至少放置 3 个相连的关节。");
    }
    if (autoStick) {
      const missing = jointKeys.filter(k => !pose.joints?.[k]);
      if (missing.length) {
        throw new Error(`保存前需要补齐 14 个关节。缺少：${missing.map(k => POSE_JOINTS[k]).join("、")}。`);
      }
    }
    return clonePose(pose);
  }
  saveBtn.addEventListener("click", async () => {
    try {
      const next = readPose();
      if (!next) return;
      const result = await onSave?.(next);
      setStatus(result === false ? "保存未完成" : "保存成功", result === false);
    } catch (err) {
      setStatus("保存失败: " + (err && err.message || err), true);
    }
  });
  closeBtn.addEventListener("click", () => { onClose?.(); });

  // Init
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

  return {
    element: wrap,
    readPose,
    refresh() {
      loadBackground();
      resize();
      updateControls();
      draw();
    }
  };
}
