function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("无法预览参考图。"));
    image.src = url;
  });
}

function button(label, click) {
  const item = document.createElement("button");
  item.type = "button";
  item.className = "mcr-mini-btn";
  item.textContent = label;
  item.onclick = click;
  return item;
}

export function openSubjectSelection({url, initial, recognize, onSave}) {
  const dialog = document.createElement("dialog");
  dialog.className = "mcr-dialog mcr-subject-picker";
  dialog.setAttribute("aria-label", "角色框选");
  dialog.addEventListener("keydown", event => event.stopPropagation());
  const header = document.createElement("div");
  header.className = "mcr-dialog-title";
  header.textContent = "角色框选";
  const tools = document.createElement("div");
  tools.className = "mcr-row";
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-label", "手动框选角色");
  canvas.style.cssText = "display:block;max-width:min(80vw,620px);max-height:68vh;touch-action:none;cursor:crosshair";
  const ctx = canvas.getContext("2d");
  const overlay = document.createElement("canvas");
  const status = document.createElement("div");
  status.setAttribute("role", "status");
  status.textContent = "在图上拖出矩形，或点击「自动框选」。";
  let image, selection = initial, drag, preview, maskImage, busy = false;

  function draw() {
    if (!image) return;
    const {width, height} = canvas;
    ctx.drawImage(image, 0, 0, width, height);
    const box = preview ?? selection?.box;
    if (box) {
      const [left, top, right, bottom] = box;
      const bounds = [left * width, top * height, (right-left) * width, (bottom-top) * height];
      ctx.fillStyle = "#41c9fa44";
      ctx.fillRect(...bounds);
      ctx.strokeStyle = "#56dafa";
      ctx.lineWidth = 2;
      ctx.strokeRect(...bounds);
    } else if (selection?.mask && maskImage) {
      ctx.drawImage(overlay, 0, 0);
    }
  }

  async function setMask(raw) {
    const bitmap = await loadImage("data:image/png;base64," + raw);
    if (!dialog.open) return;
    maskImage = bitmap;
    overlay.width = canvas.width;
    overlay.height = canvas.height;
    const mask = overlay.getContext("2d");
    mask.drawImage(bitmap, 0, 0, overlay.width, overlay.height);
    const pixels = mask.getImageData(0, 0, overlay.width, overlay.height);
    for (let i = 0; i < pixels.data.length; i += 4) {
      const alpha = pixels.data[i];
      pixels.data[i] = 56;
      pixels.data[i + 1] = 202;
      pixels.data[i + 2] = 244;
      pixels.data[i + 3] = Math.round(alpha * .38);
    }
    mask.putImageData(pixels, 0, 0);
    selection = {mask: raw};
    draw();
  }

  const point = event => {
    const bounds = canvas.getBoundingClientRect();
    return [(event.clientX-bounds.left)/bounds.width, (event.clientY-bounds.top)/bounds.height]
      .map(value => Math.max(0, Math.min(1,value)));
  };
  canvas.onpointerdown = event => {
    if (!image || busy || event.button !== 0) return;
    drag = {id:event.pointerId, point:point(event)};
    canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointermove = event => {
    if (drag?.id !== event.pointerId) return;
    const [x,y] = point(event);
    const [x0,y0] = drag.point;
    preview = [Math.min(x,x0), Math.min(y,y0), Math.max(x,x0), Math.max(y,y0)];
    draw();
  };
  canvas.onpointerup = event => {
    if (drag?.id !== event.pointerId) return;
    canvas.onpointermove(event);
    drag = null;
    if ((preview[2]-preview[0])*canvas.width >= 8 && (preview[3]-preview[1])*canvas.height >= 8) {
      selection = {box: preview};
      status.textContent = "已手动框选。";
    }
    preview = null;
    draw();
  };
  canvas.onpointercancel = () => { drag = preview = null; draw(); };

  const auto = button("自动框选", async () => {
    busy = auto.disabled = save.disabled = true;
    status.textContent = "正在识别角色前景…";
    try {
      const raw = await recognize();
      await setMask(raw);
      status.textContent = "已识别角色前景。拖动可改为手动框选。";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      busy = auto.disabled = save.disabled = false;
    }
  });
  const save = button("保存角色选区", () => { onSave(selection); dialog.close(); });
  const reset = button("使用整图", () => {
    if (busy) return;
    selection = null;
    draw();
    status.textContent = "将使用整张参考图。";
  });
  tools.append(auto, reset, save, button("取消", () => dialog.close()));
  auto.disabled = save.disabled = true;
  dialog.append(header, tools, canvas, status);
  dialog.addEventListener("close", () => dialog.remove(), {once:true});
  document.body.appendChild(dialog);
  dialog.showModal();
  void loadImage(url).then(async decoded => {
    if (!dialog.open) return;
    image = decoded;
    const scale = Math.min(1, 720/Math.max(image.width,image.height));
    canvas.width = Math.max(1, Math.round(image.width*scale));
    canvas.height = Math.max(1, Math.round(image.height*scale));
    draw();
    auto.disabled = save.disabled = false;
    if (selection?.mask) await setMask(selection.mask);
  }).catch(error => { status.textContent = error.message; });
}

