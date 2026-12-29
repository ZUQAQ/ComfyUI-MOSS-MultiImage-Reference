// web/layer_editor.js
const MAX_SCREEN_SIDE = 1280;
const MAX_EDIT_SIDE = 2048;
const MAX_HISTORY = 12;

function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

function canvasToRaw(canvas) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const d = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  const out = new Uint8Array(canvas.width * canvas.height);
  for (let i = 0, j = 0; i < d.length; i += 4, j++) out[j] = d[i];
  return out;
}

function rawToCanvas(raw, w, h) {
  const c = makeCanvas(w, h);
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let i = 0, j = 0; j < raw.length; i += 4, j++) {
    const v = raw[j];
    d[i] = v; d[i + 1] = v; d[i + 2] = v; d[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function rawToBase64(raw, w, h) {
  const c = rawToCanvas(raw, w, h);
  return c.toDataURL('image/png').split(',')[1];
}

function base64ToRaw(b64, w, h) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      try {
        const c = makeCanvas(w, h);
        const ctx = c.getContext('2d', { willReadFrequently: true });
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(img, 0, 0, w, h);
        resolve(canvasToRaw(c));
      } catch (e) { reject(e); }
    };
    img.onerror = () => reject(new Error('图层图像解码失败'));
    img.src = b64.startsWith("data:") ? b64 : "data:image/png;base64," + b64;
  });
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('源图像加载失败: ' + url));
    img.src = url;
  });
}

function fitSize(w, h, maxSide) {
  const s = Math.min(1, maxSide / Math.max(w, h));
  return { w: Math.max(1, Math.round(w * s)), h: Math.max(1, Math.round(h * s)) };
}

export class LayerEditor {
  constructor(card, canvas, toolbar, onClose, opts = {}) {
    this.card = card;
    this.canvas = canvas;
    this.toolbar = toolbar;
    this.onClose = onClose || (() => {});
    this.imageUrl = opts.imageUrl || '';
    this.paletteFor = opts.paletteFor || (() => '#ff0000');
    this.segmentPoints = typeof opts.segmentPoints === 'function' ? opts.segmentPoints : null;
    this.initialBox = opts.initialBox;
    this.fitViewportHeight = opts.fitViewportHeight;
    this.fitViewport = opts.fitViewport;
    this.layersPanel = opts.layersPanel;
    this.statusPanel = opts.statusPanel;
    this.maskOnly = false;
    this.selected = 0;
    this.readOnly = false;
    this.tool = 'paint';
    this.brushSize = 12;
    this.zoom = 1;
    this.locked = new Set();
    this.hidden = new Set();
    this.subtract = new Map();
    this.previewExtract = false;
    this.history = [];
    this.future = [];
    this.migrated = !card.layers && Boolean(card.paint);
    this.dirty = false;
    this.destroyed = false;
    this.abort = new AbortController();
    this._pointer = null;
    this._states = new Map();
    this._screen = { w: 0, h: 0 };
    this._edit = { w: 0, h: 0 };
    this._source = null;
    this._ready = false;
    this._wandPoints = [];
    this._wandSeq = 0;
    this._wandBusy = false;

  }

  async load() {
    this._buildDom();
    await this._loadSource();
    if (this.destroyed) return;
    await this._loadLayers();
    if (this.destroyed) return;
    this._ready = true;
    this._bindEvents();
    this._renderAll();
    if (this.fitViewport) {
      this._resizeObserver = new ResizeObserver(() => this._applyView());
      this._resizeObserver.observe(this.fitViewport);
    }
  }

  _buildDom() {
    if (this.readOnly) return;
    this.toolbar.classList.add('mcr-toolbar');
    this.toolbar.innerHTML = '';
    this._controls = document.createElement('div');
    this._controls.className = 'mcr-controls';
    this.toolbar.appendChild(this._controls);

    this._layerList = document.createElement('div');
    this._layerList.className = 'mcr-layer-list';
    (this.layersPanel || this.toolbar).appendChild(this._layerList);
    if (this.layersPanel) {
      const details = document.createElement('details');
      details.className = 'mcr-subtract-details';
      const title = document.createElement('summary');
      title.textContent = '提取时扣除';
      this._subtractContent = document.createElement('div');
      details.append(title, this._subtractContent);
      this.layersPanel.append(details);
    }

    this._status = document.createElement('div');
    this._status.className = 'mcr-status';
    (this.statusPanel || this.toolbar).appendChild(this._status);

    this._status.setAttribute("role", "status");
    this.canvas.style.touchAction = "none";
  }

  async _loadSource() {
    if (!this.imageUrl) throw new Error('缺少 imageUrl');
    const img = await loadImage(this.imageUrl(this.card.file));
    const screen = fitSize(img.naturalWidth, img.naturalHeight, MAX_SCREEN_SIDE);
    const edit = fitSize(img.naturalWidth, img.naturalHeight, MAX_EDIT_SIDE);
    this._screen = screen;
    this._edit = edit;
    this._source = img;
    this.canvas.width = screen.w;
    this.canvas.height = screen.h;
  }

  async _loadLayers() {
    const layers = this.card.layers;
    const {w, h} = this._edit;
    const legacy = !layers && this.card.paint ? await base64ToRaw(this.card.paint, w, h) : null;
    for (const [index, feature] of this.card.features.entries()) {
      const png = layers && Object.hasOwn(layers, feature.name) && layers[feature.name];
      let raw = png ? await base64ToRaw(png, w, h)
        : legacy ? Uint8Array.from(legacy, label => label === index + 1 ? 255 : 0) : null;
      if (!raw && index === 0 && this.initialBox) {
        const [left, top, right, bottom] = this.initialBox;
        raw = new Uint8Array(w * h);
        for (let y = Math.floor(top * h); y < Math.ceil(bottom * h); y++) {
          raw.fill(255, y * w + Math.floor(left * w), y * w + Math.ceil(right * w));
        }
      }
      this._states.set(feature.name, {raw, dirty: false});
      this.subtract.set(feature.name, new Set(feature.subtract || []));
    }
  }

  _bindEvents() {
    const sig = { signal: this.abort.signal };
    const c = this.canvas;
    c.addEventListener('pointerdown', e => this._onPointerDown(e), sig);
    c.addEventListener('pointermove', e => this._onPointerMove(e), sig);
    c.addEventListener('pointerup', e => this._onPointerUp(e), sig);
    c.addEventListener('pointercancel', e => this._onPointerUp(e), sig);
    c.addEventListener('contextmenu', e => e.preventDefault(), sig);
    c.addEventListener("lostpointercapture", e => this._onPointerUp(e), sig);
  }

  _toEditCoords(ev) {
    const rect = this.canvas.getBoundingClientRect();
    const sx = (ev.clientX - rect.left) / rect.width * this.canvas.width;
    const sy = (ev.clientY - rect.top) / rect.height * this.canvas.height;
    const ex = clamp(Math.floor(sx / this.canvas.width * this._edit.w), 0, this._edit.w - 1);
    const ey = clamp(Math.floor(sy / this.canvas.height * this._edit.h), 0, this._edit.h - 1);
    return { x: ex, y: ey };
  }

  _clearWandPoints(rerender = false) {
    this._wandPoints = [];
    this._wandSeq++;
    this._wandBusy = false;
    if (rerender && this._ready) {
      this._renderCanvas();
      if (!this.readOnly) this.renderToolbar();
    }
  }

  async _runWandSegment(featureName) {
    if (!this.segmentPoints || !this._source || !this._wandPoints.length) return;
    const seq = ++this._wandSeq;
    this._wandBusy = true;
    if (this._status) this._status.textContent = `SAM2 点选分割「${featureName}」中…`;
    const scaleX = (this._source.naturalWidth || this._edit.w) / Math.max(1, this._edit.w);
    const scaleY = (this._source.naturalHeight || this._edit.h) / Math.max(1, this._edit.h);
    const points = this._wandPoints.map(pt => [
      Math.round(pt.x * scaleX),
      Math.round(pt.y * scaleY),
    ]);
    const labels = this._wandPoints.map(pt => pt.label);
    try {
      const data = await this.segmentPoints(this.card.file, points, labels);
      if (seq !== this._wandSeq || this.destroyed || this._currentFeature()?.name !== featureName) return;
      this._wandBusy = false;
      if (data?.mask) {
        await this.replaceLayerMask(featureName, data.mask);
        if (seq !== this._wandSeq || this.destroyed) return;
        if (this._status) this._status.textContent = `点选完成（${points.length} 点 · 左键加选 / 右键排除）`;
      } else if (this._status) {
        this._status.textContent = 'SAM2 未返回有效区域，请继续点选或调整位置';
      }
    } catch (err) {
      if (seq !== this._wandSeq || this.destroyed) return;
      this._wandBusy = false;
      if (this._status) this._status.textContent = err?.message || '点选抠图失败';
    }
  }

  _onPointerDown(ev) {
    if (!this._ready || this.readOnly || this.previewExtract || this._pointer || ev.button === 1) return;
    const f = this._currentFeature();
    if (!f || this.readOnly || this.previewExtract || this._pointer) return;
    if (this.locked.has(f.name)) { this._status.textContent = '当前图层已锁定'; return; }
    if (this.tool === 'wand') {
      if (!this.segmentPoints) {
        if (this._status) this._status.textContent = '当前环境未启用 SAM2 点选抠图';
        return;
      }
      if (ev.button !== 0 && ev.button !== 2) return;
      const p = this._toEditCoords(ev);
      this._wandPoints.push({ x: p.x, y: p.y, label: ev.button === 0 ? 1 : 0 });
      this.render();
      if (!this.readOnly) this.renderToolbar();
      void this._runWandSegment(f.name);
      return;
    }
    this._pushHistory(f.name);
    const p = this._toEditCoords(ev);
    this._pointer = { id: ev.pointerId, last: p, erase: ev.button === 2 || this.tool === 'erase' };
    this.canvas.setPointerCapture(ev.pointerId);
    this._paintAt(p.x, p.y, this._pointer.erase);
    this.render();
  }

  _onPointerMove(ev) {
    if (this._pointer?.id !== ev.pointerId) return;
    const p = this._toEditCoords(ev);
    this._paintLine(this._pointer.last, p, this._pointer.erase);
    this._pointer.last = p;
    this.render();
  }

  _onPointerUp(ev) {
    if (this._pointer?.id !== ev.pointerId) return;
    this._pointer = null;
    this.commit();
  }

  _currentFeature() {
    const features = this.card.features || [];
    return features[this.selected] || null;
  }

  _paintAt(x, y, erase) {
    const f = this._currentFeature();
    if (!f) return;
    const st = this._states.get(f.name);
    if (!st.raw) st.raw = new Uint8Array(this._edit.w * this._edit.h);
    const r = Math.max(1, Math.floor(this.brushSize / 2));
    const w = this._edit.w, h = this._edit.h;
    const val = erase ? 0 : 255;
    for (let dy = -r; dy <= r; dy++) {
      const yy = y + dy;
      if (yy < 0 || yy >= h) continue;
      for (let dx = -r; dx <= r; dx++) {
        if (dx * dx + dy * dy > r * r) continue;
        const xx = x + dx;
        if (xx < 0 || xx >= w) continue;
        st.raw[yy * w + xx] = val;
      }
    }
    st.dirty = true;
    this.dirty = true;
  }

  _paintLine(a, b, erase) {
    const dx = b.x - a.x, dy = b.y - a.y;
    const steps = Math.max(Math.abs(dx), Math.abs(dy), 1);
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      this._paintAt(Math.round(a.x + dx * t), Math.round(a.y + dy * t), erase);
    }
  }

  _pushHistory(name) {
    this.future.length = 0;
    this.history.push({name, raw: this._states.get(name).raw?.slice() || null});
    if (this.history.length > MAX_HISTORY) this.history.shift();
    this._syncHistoryButtons();
  }

  _syncHistoryButtons() {
    if (!this._historyButtons) return;
    for (const [button, entries] of this._historyButtons) {
      button.disabled = !entries.length || this.locked.has(entries.at(-1).name);
    }
  }

  undo() { this._restoreHistory(this.history, this.future); }
  redo() { this._restoreHistory(this.future, this.history); }

  async replaceLayerMask(name, png) {
    const state = this._states.get(name);
    if (!this._ready || this.destroyed || !state) return false;
    if (this.locked.has(name)) throw new Error("请先解锁主体图层。");
    const raw = png ? await base64ToRaw(png, this._edit.w, this._edit.h) : null;
    if (this.destroyed) return false;
    this._pushHistory(name);
    state.raw = raw;
    state.dirty = true;
    this.dirty = true;
    this._renderAll();
    this.commit();
    return true;
  }

  _restoreHistory(from, to) {
    if (this.readOnly || this._pointer || !from.length) return;
    const {name, raw} = from.at(-1);
    if (this.locked.has(name)) return;
    from.pop();
    const state = this._states.get(name);
    to.push({name, raw: state.raw});
    state.raw = raw;
    state.dirty = true;
    this.dirty = true;
    this._syncHistoryButtons();
    this.render();
    this.commit();
  }

  _applyView() {
    if (this.fitViewport) {
      const {clientWidth, clientHeight} = this.fitViewport;
      if (clientWidth && clientHeight && this._screen.h) {
        const width = Math.min(clientWidth - 16, (clientHeight - 16) * this._screen.w / this._screen.h);
        this.canvas.style.width = `${Math.max(1, width) * this.zoom}px`;
      }
      return;
    }
    const width = this.zoom * 100 + "%";
    this.canvas.style.width = this.fitViewportHeight
      ? `min(${width}, ${this.fitViewportHeight * this._screen.w / this._screen.h * this.zoom}vh)`
      : width;
  }

  _renderAll() {
    if (!this._ready) return;
    this._renderCanvas();
    if (!this.readOnly) this.renderToolbar();
    this._applyView();
  }

  _renderCanvas() {
    const {width, height} = this.canvas;
    const ctx = this.canvas.getContext("2d", {willReadFrequently: true});
    ctx.clearRect(0, 0, width, height);
    if (!this.maskOnly) ctx.drawImage(this._source, 0, 0, width, height);
    const image = ctx.getImageData(0, 0, width, height);
    const current = this._currentFeature();
    const {w, h} = this._edit;
    for (const [index, f] of this.card.features.entries()) {
      if (this.previewExtract ? f !== current : this.hidden.has(f.name)) continue;
      const raw = this.previewExtract ? this._effectiveRaw(f.name) : this._states.get(f.name).raw;
      if (!raw) continue;
      const hex = parseInt(this.paletteFor(index).slice(1), 16);
      const color = [hex >> 16, (hex >> 8) & 255, hex & 255];
      for (let y = 0; y < height; y++) {
        const sy = Math.floor(y * h / height) * w;
        for (let x = 0; x < width; x++) {
          if (!raw[sy + Math.floor(x * w / width)]) continue;
          const off = (y * width + x) * 4;
          const alpha = this.maskOnly && !image.data[off + 3] ? 1 : 0.55;
          for (let k = 0; k < 3; k++) image.data[off + k] += alpha * (color[k] - image.data[off + k]);
          image.data[off + 3] = 255;
        }
      }
    }
    ctx.putImageData(image, 0, 0);
    if (this._wandPoints.length) {
      ctx.save();
      for (const pt of this._wandPoints) {
        const cx = (pt.x + 0.5) * width / Math.max(1, w);
        const cy = (pt.y + 0.5) * height / Math.max(1, h);
        const r = Math.max(5, Math.min(9, Math.round(Math.min(width, height) * 0.012)));
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.fillStyle = pt.label ? '#22c55e' : '#ef4444';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(cx - r * 0.45, cy);
        ctx.lineTo(cx + r * 0.45, cy);
        if (pt.label) {
          ctx.moveTo(cx, cy - r * 0.45);
          ctx.lineTo(cx, cy + r * 0.45);
        }
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = '#ffffff';
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  _effectiveRaw(name) {
    const st = this._states.get(name);
    const feature = this.card.features.find(item => item.name === name);
    const out = feature.mode === "whole" ? new Uint8Array(this._edit.w * this._edit.h).fill(255) : st.raw?.slice();
    if (!out) return null;
    const subs = this.subtract.get(name);
    for (const other of subs) {
      const os = this._states.get(other);
      if (!os || !os.raw) continue;
      for (let i = 0; i < out.length; i++) {
        if (os.raw[i] > 127) out[i] = 0;
      }
    }
    return out;
  }

  render() {
    if (!this._ready) return;
    this._renderCanvas();
  }

  renderToolbar() {
    if (!this._controls || this.readOnly) return;
    const features = this.card.features || [];
    this._controls.innerHTML = '';
    this._layerList.innerHTML = '';

    const mkBtn = (label, fn, cls = 'mcr-mini-btn') => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = cls;
      b.textContent = label;
      b.addEventListener('click', fn);
      return b;
    };

    const group = label => {
      if (!this.layersPanel) return this._controls;
      const element = document.createElement('div');
      element.className = 'mcr-tool-group';
      element.setAttribute('role', 'group');
      element.setAttribute('aria-label', label);
      this._controls.append(element);
      return element;
    };
    const brushControls = group('笔刷');
    const historyControls = group('修改');
    const viewControls = group('画布视图');
    const undo = mkBtn('撤销', () => this.undo());
    const redo = mkBtn('重做', () => this.redo());
    historyControls.append(undo, redo);
    if (this.layersPanel) {
      const setTool = value => {
        if (this.tool === 'wand' && value !== 'wand' && this._wandPoints.length) {
          this._clearWandPoints(false);
          this.render();
        }
        this.tool = value;
        draw.setAttribute('aria-pressed', String(value === 'paint'));
        erase.setAttribute('aria-pressed', String(value === 'erase'));
        if (wand) wand.setAttribute('aria-pressed', String(value === 'wand'));
        this._showDrawingStatus();
      };
      const draw = mkBtn('画笔', () => setTool('paint'));
      const erase = mkBtn('橡皮', () => setTool('erase'));
      const wand = this.segmentPoints ? mkBtn('点选抠图', () => setTool('wand')) : null;
      if (wand) wand.title = 'SAM2.1 点选抠图：左键点选保留，右键点选排除';
      setTool(this.tool);
      brushControls.append(draw, erase);
      if (wand) brushControls.append(wand);
      if (this.tool === 'wand' && this._wandPoints.length) {
        brushControls.append(mkBtn('清点', () => this._clearWandPoints(true)));
      }
      this._historyButtons = [[undo, this.history], [redo, this.future]];
      this._syncHistoryButtons();
    } else {
      brushControls.append(mkBtn(this.tool === 'paint' ? '画笔' : '橡皮', () => {
        if (this.tool === 'wand') this._clearWandPoints(false);
        this.tool = this.tool === 'paint' ? 'erase' : 'paint';
        this.renderToolbar();
        this.render();
      }));
      if (this.segmentPoints) {
        const wand = mkBtn('点选抠图', () => {
          if (this.tool === 'wand') {
            this._clearWandPoints(false);
            this.tool = 'paint';
          } else {
            this.tool = 'wand';
          }
          this.renderToolbar();
          this.render();
        }, 'mcr-mini-btn' + (this.tool === 'wand' ? ' is-active' : ''));
        wand.title = 'SAM2.1 点选抠图：左键点选保留，右键点选排除';
        brushControls.append(wand);
        if (this.tool === 'wand' && this._wandPoints.length) {
          brushControls.append(mkBtn('清点', () => this._clearWandPoints(true)));
        }
      }
    }
    historyControls.append(mkBtn('清除当前', () => this._clearCurrent()));


    const sizeLabel = document.createElement('label');
    sizeLabel.textContent = '笔刷 ';
    const sizeInput = document.createElement('input');
    sizeInput.type = 'range';
    sizeInput.className = 'mcr-brush-size';
    sizeInput.min = '1';
    sizeInput.max = '80';
    sizeInput.value = String(this.brushSize);
    const sizeValue = document.createElement('span');
    sizeValue.textContent = `${this.brushSize} px`;
    sizeInput.addEventListener('input', () => {
      this.brushSize = Number(sizeInput.value);
      sizeValue.textContent = `${this.brushSize} px`;
    });
    sizeLabel.appendChild(sizeInput);
    if (this.layersPanel) sizeLabel.append(sizeValue);
    brushControls.append(sizeLabel);

    const zoomLabel = document.createElement('label');
    zoomLabel.textContent = '缩放 ';
    const zoomInput = document.createElement('input');
    const zoomValue = document.createElement('span');
    zoomValue.textContent = `${Math.round(this.zoom * 100)}%`;
    zoomInput.type = 'range';
    zoomInput.className = 'mcr-zoom';
    zoomInput.min = '1';
    zoomInput.max = '4';
    zoomInput.step = '0.05';
    zoomInput.value = String(this.zoom);
    zoomInput.addEventListener('input', () => {
      this.zoom = Number(zoomInput.value);
      zoomValue.textContent = `${Math.round(this.zoom * 100)}%`;
      this._applyView();
    });
    zoomLabel.appendChild(zoomInput);
    if (this.layersPanel) zoomLabel.append(zoomValue);
    viewControls.append(zoomLabel);

    const previewLabel = document.createElement('label');
    const previewCb = document.createElement('input');
    previewCb.type = 'checkbox';
    previewCb.checked = this.previewExtract;
    previewCb.addEventListener('change', () => {
      this.previewExtract = previewCb.checked;
      this._renderCanvas();
      if (this.layersPanel) this._showDrawingStatus();
    });
    previewLabel.appendChild(previewCb);
    previewLabel.appendChild(document.createTextNode('查看提取区域'));
    if (this.layersPanel) previewCb.setAttribute('aria-label', '查看提取区域');
    viewControls.append(previewLabel);

    if (this._subtractContent) {
      this._subtractContent.replaceChildren();
      this._subtractContent.parentElement.hidden = features.length < 2;
    }

    features.forEach((f, i) => {
      const row = document.createElement('div');
      row.className = 'mcr-layer' + (i === this.selected ? ' selected' : '');

      const swatch = document.createElement('span');
      swatch.className = 'mcr-swatch';
      swatch.style.background = this.paletteFor(i);
      swatch.style.display = 'inline-block';
      swatch.style.width = '12px';
      swatch.style.height = '12px';
      row.appendChild(swatch);

      const nameBtn = document.createElement('button');
      nameBtn.type = 'button';
      nameBtn.className = this.layersPanel ? 'mcr-layer-name' : 'mcr-swatch';
      if (this.layersPanel) nameBtn.setAttribute('aria-pressed', String(i === this.selected));
      else nameBtn.style.background = this.paletteFor(i);
      nameBtn.classList.toggle('is-active', i === this.selected);
      nameBtn.textContent = f.name;
      nameBtn.addEventListener('click', () => {
        if (this.selected !== i) this._clearWandPoints(false);
        this.selected = i;
        this._renderAll();
        if (this.layersPanel) this._layerList.children[i]?.querySelector('.mcr-layer-name')?.focus();
      });
      row.appendChild(nameBtn);

      const eye = document.createElement('button');
      eye.type = 'button';
      eye.className = 'mcr-eye';
      eye.textContent = this.hidden.has(f.name) ? '○' : '◉';
      eye.title = '显示或隐藏「' + f.name + '」';
      eye.setAttribute('aria-label', eye.title);
      eye.setAttribute('aria-pressed', String(!this.hidden.has(f.name)));
      eye.addEventListener('click', () => {
        if (this.hidden.has(f.name)) this.hidden.delete(f.name);
        else this.hidden.add(f.name);
        this._renderAll();
      });
      row.appendChild(eye);

      const lock = document.createElement('button');
      lock.type = 'button';
      lock.className = 'mcr-mini-btn';
      lock.textContent = this.locked.has(f.name) ? '已锁' : '锁定';
      lock.setAttribute('aria-label', '锁定「' + f.name + '」');
      lock.setAttribute('aria-pressed', String(this.locked.has(f.name)));
      lock.addEventListener('click', () => {
        if (this.locked.has(f.name)) this.locked.delete(f.name);
        else this.locked.add(f.name);
        this.renderToolbar();
      });
      row.appendChild(lock);

      if (i === this.selected) {
        const subWrap = document.createElement('span');
        subWrap.className = 'mcr-subtract';
        features.forEach(other => {
          if (other.name === f.name) return;
          const lbl = document.createElement('label');
          const cb = document.createElement('input');
          cb.type = 'checkbox';
          cb.checked = this.subtract.get(f.name).has(other.name);
          cb.addEventListener('change', () => {
            const set = this.subtract.get(f.name);
            if (cb.checked) set.add(other.name); else set.delete(other.name);
            f.subtract = [...set];
            this.onClose(this.card);
            this._renderCanvas();
          });
          lbl.appendChild(cb);
          lbl.appendChild(document.createTextNode((this.layersPanel ? '' : '提取时扣除 ') + other.name));
          subWrap.appendChild(lbl);
        });
        if (this._subtractContent) this._subtractContent.append(subWrap);
        else row.appendChild(subWrap);
      }

      this._layerList.appendChild(row);
    });

    this._showDrawingStatus();
  }

  _showDrawingStatus() {
    if (this.layersPanel && this.previewExtract) {
      this._status.textContent = '正在查看提取区域。取消勾选后继续绘制。';
    } else if (this.tool === 'wand') {
      this._status.textContent = '点选抠图：左键加选（绿+），右键排除（红-），可连续点选精修';
    } else {
      this._status.textContent = '蒙版随工作流保存';
    }
  }

  _clearCurrent() {
    const f = this._currentFeature();
    if (!f) return;
    if (this.locked.has(f.name)) { this._status.textContent = '当前图层已锁定'; return; }
    this._clearWandPoints(false);
    this._pushHistory(f.name);
    const st = this._states.get(f.name);
    st.raw = new Uint8Array(this._edit.w * this._edit.h);
    st.dirty = true;
    this.dirty = true;
    this._renderAll();
    this.commit();
  }

  commit() {
    if (!this.dirty) return;
    const layers = Object.assign(Object.create(null), this.card.layers);
    const changed = new Set();
    for (const feature of this.card.features) {
      const state = this._states.get(feature.name);
      if (!state.dirty && !this.migrated) continue;
      if (state.raw?.some(Boolean)) layers[feature.name] = rawToBase64(state.raw, this._edit.w, this._edit.h);
      else delete layers[feature.name];
      if (state.dirty) changed.add(feature.name);
      state.dirty = false;
    }
    for (const feature of this.card.features) {
      if (changed.has(feature.name) || feature.subtract?.some(name => changed.has(name))) {
        delete this.card.states?.[feature.name];
        delete this.card.used?.[feature.name];
      }
    }
    this.card.layers = layers;
    this.card.paint = "";
    this.migrated = false;
    this.dirty = false;
    this.onClose(this.card);
  }

  destroy() {
    this.destroyed = true;
    this._wandSeq++;
    this._wandPoints = [];
    this._resizeObserver?.disconnect();
    this.abort.abort();
    this.commit();
  }
}

