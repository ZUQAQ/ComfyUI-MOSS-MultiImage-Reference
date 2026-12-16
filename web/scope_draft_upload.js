// web/scope_draft_upload.js
import { api } from "../../scripts/api.js";

const SUBFOLDER = "MOSS Scope";
const ALLOWED_MIME = new Set(["image/png", "image/jpeg", "image/webp"]);
const ALLOWED_EXT = new Set(["png", "jpg", "jpeg", "webp"]);
const SIZE_TOLERANCE = 0.01;

function isSafeRelativeFilename(name) {
  if (typeof name !== "string" || name.length === 0) return false;
  if (name.includes("\\") || name.includes("\0")) return false;
  if (name.startsWith("/") || /^[a-zA-Z]:/.test(name)) return false;
  const parts = name.split("/");
  for (const part of parts) {
    if (part === "" || part === "." || part === "..") return false;
  }
  return true;
}

function normalizeSubfolder(subfolder) {
  if (subfolder == null || subfolder === "") return "";
  if (typeof subfolder !== "string") throw new Error("子目录参数无效");
  const cleaned = subfolder.replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
  if (!isSafeRelativeFilename(cleaned)) throw new Error("子目录路径不安全");
  return cleaned;
}

function buildViewUrl(filename, subfolder) {
  const params = new URLSearchParams();
  params.set("filename", filename);
  params.set("type", "input");
  const sub = normalizeSubfolder(subfolder);
  if (sub) params.set("subfolder", sub);
  return api.apiURL(`/view?${params.toString()}`);
}

function getExtension(name) {
  const idx = name.lastIndexOf(".");
  if (idx < 0) return "";
  return name.slice(idx + 1).toLowerCase();
}

function validateLocalFile(file) {
  if (!(file instanceof Blob)) throw new Error("未选择有效的本地文件");
  const type = (file.type || "").toLowerCase();
  const ext = getExtension(file.name || "");
  if (!ALLOWED_MIME.has(type)) {
    throw new Error("仅支持 PNG、JPEG、WebP 图片文件");
  }
  if (ext && !ALLOWED_EXT.has(ext)) {
    throw new Error("文件扩展名与支持的图片格式不符");
  }
}

async function decodeLocalImage(file) {
  if (typeof createImageBitmap === "function") {
    try {
      const bitmap = await createImageBitmap(file);
      return { source: bitmap, width: bitmap.width, height: bitmap.height, release: () => bitmap.close?.() };
    } catch (err) {
      throw new Error("无法解码本地图片，请确认文件未损坏");
    }
  }
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(url);
    return { source: img, width: img.naturalWidth, height: img.naturalHeight, release: () => {} };
  } finally {
    URL.revokeObjectURL(url);
  }
}

function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("无法解码本地图片，请确认文件未损坏"));
    img.src = url;
  });
}

async function loadServerImage(filename, subfolder) {
  const url = buildViewUrl(filename, subfolder);
  const img = await loadImageElement(url);
  if (!img.naturalWidth || !img.naturalHeight) {
    throw new Error("服务器返回的图片尺寸无效");
  }
  return img;
}

export async function uploadDraft(file, canvas) {
  validateLocalFile(file);
  const decoded = await decodeLocalImage(file);
  try {
    if (!decoded.width || !decoded.height) {
      throw new Error("本地图片尺寸无效");
    }
    if (canvas && Math.abs(decoded.width * canvas.height / (decoded.height * canvas.width) - 1) >= SIZE_TOLERANCE) {
      throw new Error(`底图为 ${decoded.width}×${decoded.height}，请先调整生图尺寸到相同宽高比。`);
    }
  } finally {
    decoded.release();
  }

  const form = new FormData();
  form.append("image", file, file.name || "draft");
  form.append("overwrite", "false");
  form.append("type", "input");
  form.append("subfolder", SUBFOLDER);

  let response;
  try {
    response = await api.fetchApi("/upload/image", { method: "POST", body: form });
  } catch (err) {
    throw new Error("上传草稿失败：无法连接本地 Comfy 服务");
  }
  if (!response.ok) {
    throw new Error(`上传草稿失败：服务器返回 ${response.status}`);
  }

  let payload;
  try {
    payload = await response.json();
  } catch (err) {
    throw new Error("上传草稿失败：服务器响应格式无效");
  }

  const rawName = payload?.filename ?? payload?.name;
  if (!isSafeRelativeFilename(rawName)) {
    throw new Error("上传草稿失败：服务器返回的文件名不安全");
  }
  const subfolder = payload?.subfolder != null ? normalizeSubfolder(payload.subfolder) : SUBFOLDER;

  const filename = subfolder ? `${subfolder}/${rawName}` : rawName;
  return { filename, image: await loadDraft(filename) };
}

export async function loadDraft(filename) {
  if (!isSafeRelativeFilename(filename)) {
    throw new Error("草稿文件名不安全，无法加载");
  }
  const parts = filename.split("/");
  const name = parts.pop();
  try {
    return await loadServerImage(name, parts.join("/"));
  } catch (err) {
    throw new Error("加载草稿图片失败，请确认文件仍然存在");
  }
}

function createCanvas(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function getImageData(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("无法创建画布上下文");
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

function hasTransparentPixels(data) {
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] < 255) return true;
  }
  return false;
}

function luminanceMask(data) {
  const out = new Uint8ClampedArray(data.length);
  let count = 0;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    let mask;
    if (lum <= 64) {
      mask = 0;
    } else if (lum >= 192) {
      mask = 255;
    } else {
      mask = Math.round(((lum - 64) / 128) * 255);
    }
    out[i] = 255;
    out[i + 1] = 255;
    out[i + 2] = 255;
    out[i + 3] = mask;
    if (mask > 0) count++;
  }
  return { pixels: out, count };
}

function alphaMask(data) {
  const out = new Uint8ClampedArray(data.length);
  let count = 0;
  for (let i = 0; i < data.length; i += 4) {
    const alpha = data[i + 3];
    out[i] = 255;
    out[i + 1] = 255;
    out[i + 2] = 255;
    out[i + 3] = alpha;
    if (alpha > 0) count++;
  }
  return { pixels: out, count };
}

function fitSize(srcW, srcH, targetW, targetH) {
  const scaleX = targetW / srcW;
  const scaleY = targetH / srcH;
  const scale = Math.min(scaleX, scaleY);
  const w = Math.max(1, Math.round(srcW * scale));
  const h = Math.max(1, Math.round(srcH * scale));
  return { width: w, height: h };
}

function withinTolerance(a, b) {
  const max = Math.max(a, b);
  if (max === 0) return false;
  return Math.abs(a - b) / max <= SIZE_TOLERANCE;
}

export async function loadImportedMask(file, width, height) {
  validateLocalFile(file);
  const targetW = Math.round(Number(width));
  const targetH = Math.round(Number(height));
  if (!Number.isFinite(targetW) || !Number.isFinite(targetH) || targetW <= 0 || targetH <= 0) {
    throw new Error("目标画布尺寸无效");
  }

  const url = URL.createObjectURL(file);
  let source = null;
  try {
    source = await loadImageElement(url);
    const srcW = source.naturalWidth;
    const srcH = source.naturalHeight;
    if (!srcW || !srcH) throw new Error("导入的蒙版图片尺寸无效");

    const fitted = fitSize(srcW, srcH, targetW, targetH);
    if (!withinTolerance(fitted.width, targetW) || !withinTolerance(fitted.height, targetH)) {
      throw new Error(
        `蒙版尺寸与目标画布不匹配：蒙版 ${srcW}×${srcH}，目标 ${targetW}×${targetH}（允许误差 ±1%）`
      );
    }

    const canvas = createCanvas(targetW, targetH);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("无法创建画布上下文");
    ctx.clearRect(0, 0, targetW, targetH);
    ctx.drawImage(source, 0, 0, targetW, targetH);

    const imageData = getImageData(canvas);
    const isPng = (file.type || "").toLowerCase() === "image/png" || getExtension(file.name || "") === "png";
    const result = isPng && hasTransparentPixels(imageData.data)
      ? alphaMask(imageData.data)
      : luminanceMask(imageData.data);

    if (result.count === 0) {
      throw new Error("导入的蒙版为空，未检测到有效遮罩区域");
    }

    const outCanvas = createCanvas(targetW, targetH);
    const outCtx = outCanvas.getContext("2d");
    if (!outCtx) throw new Error("无法创建画布上下文");
    const outData = new ImageData(result.pixels, targetW, targetH);
    outCtx.putImageData(outData, 0, 0);
    return outCanvas;
  } finally {
    URL.revokeObjectURL(url);
  }
}

