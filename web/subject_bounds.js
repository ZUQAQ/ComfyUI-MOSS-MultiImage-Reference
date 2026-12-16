export function maskBounds(imageData) {
  if (!imageData || !imageData.data || !Number.isFinite(imageData.width) || !Number.isFinite(imageData.height)) {
    throw new Error("无效的 ImageData：需要包含宽度、高度和像素数据。");
  }
  const width = imageData.width;
  const height = imageData.height;
  const data = imageData.data;
  let peak = 0;
  for (let index = 3; index < data.length; index += 4) peak = Math.max(peak, data[index]);
  const threshold = Math.max(24, Math.ceil(peak * 0.55));
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const alpha = data[(y * width + x) * 4 + 3];
      if (alpha >= threshold) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) return null;
  return {
    left: minX / width,
    top: minY / height,
    right: (maxX + 1) / width,
    bottom: (maxY + 1) / height
  };
}

export function fitPoseToBounds(pose, bounds) {
  if (!pose || typeof pose !== "object" || !pose.joints || typeof pose.joints !== "object") {
    throw new Error("无效的姿态：缺少关节字典。");
  }
  if (!bounds || typeof bounds !== "object") {
    throw new Error("无效的边界：需要一个包含 left、top、right、bottom 的对象。");
  }
  const left = bounds.left;
  const top = bounds.top;
  const right = bounds.right;
  const bottom = bounds.bottom;
  if (![left, top, right, bottom].every((value) => Number.isFinite(value) && value >= 0 && value <= 1)) {
    throw new Error("无效的边界：left、top、right、bottom 必须是 0 到 1 之间的有限数值。");
  }
  if (right <= left || bottom <= top) {
    throw new Error("无效的边界：right 必须大于 left，bottom 必须大于 top。");
  }
  const joints = pose.joints;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let validCount = 0;
  for (const key of Object.keys(joints)) {
    const point = joints[key];
    if (!Array.isArray(point) || point.length < 2) continue;
    const x = point[0];
    const y = point[1];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    if (x < 0 || x > 1 || y < 0 || y > 1) continue;
    validCount++;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  if (validCount < 3) {
    throw new Error("无效的姿态：至少需要 3 个位于 0 到 1 范围内的有限关节。");
  }
  const sourceWidth = maxX - minX;
  const sourceHeight = maxY - minY;
  if (sourceWidth <= 0 && sourceHeight <= 0) {
    throw new Error("无效的姿态：姿态在水平或垂直方向上均无尺寸。");
  }
  const boundWidth = right - left;
  const boundHeight = bottom - top;
  const paddingRatio = 0.06;
  const usableWidth = boundWidth * (1 - paddingRatio * 2);
  const usableHeight = boundHeight * (1 - paddingRatio * 2);
  let scale;
  if (sourceWidth > 0 && sourceHeight > 0) {
    scale = Math.min(usableWidth / sourceWidth, usableHeight / sourceHeight);
  } else if (sourceWidth > 0) {
    scale = usableWidth / sourceWidth;
  } else {
    scale = usableHeight / sourceHeight;
  }
  const centerX = (left + right) / 2;
  const centerY = (top + bottom) / 2;
  const offsetX = centerX - (minX + sourceWidth / 2) * scale;
  const offsetY = centerY - (minY + sourceHeight / 2) * scale;
  const resultJoints = {};
  for (const key of Object.keys(joints)) {
    const point = joints[key];
    if (!Array.isArray(point) || point.length < 2) {
      resultJoints[key] = point;
      continue;
    }
    const x = point[0];
    const y = point[1];
    if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 1 || y < 0 || y > 1) {
      resultJoints[key] = point;
      continue;
    }
    resultJoints[key] = [x * scale + offsetX, y * scale + offsetY];
  }
  return { joints: resultJoints };
}
