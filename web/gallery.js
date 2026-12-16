// web/gallery.js
const KEY = 'moss.cover.';
const PREFIX = 'data:image/jpeg;base64,';
const MAX = 10 * 1024 * 1024;
const SIZE = 160;
const TYPES = ['image/png', 'image/jpeg', 'image/webp'];

function readCover(name) {
  try {
    const v = localStorage.getItem(KEY + name);
    return typeof v === 'string' && v.startsWith(PREFIX) ? v : null;
  } catch (e) {
    return null;
  }
}

function writeCover(name, data) {
  try {
    if (data) localStorage.setItem(KEY + name, data);
    else localStorage.removeItem(KEY + name);
    return true;
  } catch (e) {
    return false;
  }
}

function paint(btn, name, cover) {
  btn.textContent = '';
  if (cover) {
    const img = document.createElement('img');
    img.src = cover;
    img.alt = name;
    img.style.width = '100%';
    img.style.height = '100%';
    img.style.objectFit = 'cover';
    img.style.display = 'block';
    btn.appendChild(img);
  } else {
    btn.textContent = (name || '?').charAt(0);
  }
}

function toJpeg(bitmap) {
  const side = Math.min(bitmap.width, bitmap.height);
  const sx = (bitmap.width - side) / 2;
  const sy = (bitmap.height - side) / 2;
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(bitmap, sx, sy, side, side, 0, 0, SIZE, SIZE);
  return canvas.toDataURL('image/jpeg', 0.85);
}

function pickFile(name, btn, notify) {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = TYPES.join(',');
  input.addEventListener('change', async () => {
    const file = input.files && input.files[0];
    if (!file) return;
    if (!TYPES.includes(file.type)) {
      notify('仅支持 PNG/JPEG/WebP 图片');
      return;
    }
    if (file.size >= MAX) {
      notify('图片需小于 10MB');
      return;
    }
    let bitmap = null;
    try {
      bitmap = await createImageBitmap(file);
      const data = toJpeg(bitmap);
      if (!data.startsWith(PREFIX)) throw new Error('encode');
      if (!writeCover(name, data)) throw new Error('storage');
      paint(btn, name, data);
      notify('封面已更新');
    } catch (e) {
      notify('封面设置失败');
    } finally {
      if (bitmap && bitmap.close) bitmap.close();
    }
  });
  input.click();
}

export function galleryTile(name, choose, notify) {
  const tile = document.createElement('div');
  tile.className = 'mcr-tile';

  const coverBtn = document.createElement('button');
  coverBtn.type = 'button';
  coverBtn.className = 'mcr-cover';
  coverBtn.style.width = SIZE + 'px';
  coverBtn.style.height = SIZE + 'px';
  coverBtn.style.overflow = 'hidden';
  coverBtn.style.padding = '0';
  coverBtn.addEventListener('click', () => choose(name));
  coverBtn.setAttribute('aria-label', '选择 ' + name);
  paint(coverBtn, name, readCover(name));

  const label = document.createElement('div');
  label.className = 'mcr-name';
  label.textContent = name.replace(/\.safetensors$/i, '');

  const setBtn = document.createElement('button');
  setBtn.type = 'button';
  setBtn.className = 'mcr-set-cover';
  setBtn.textContent = '设置封面';
  setBtn.addEventListener('click', () => pickFile(name, coverBtn, notify));

  tile.appendChild(coverBtn);
  tile.appendChild(label);
  tile.appendChild(setBtn);
  return tile;
}

export function moveCover(name, next) {
  try {
    const data = readCover(name);
    if (!data) {
      if (!next) writeCover(name, null);
      return;
    }
    if (next && !writeCover(next, data)) return;
    if (next !== name) writeCover(name, null);
  } catch (e) {
    // 存储异常时静默保留原状
  }
}

