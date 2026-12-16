// web/quick_modes.js
const CLOTHING_NAMES = ['服装', '衣服', '衣着', '穿搭', '衣裙'];
const FACE_NAMES = ['脸', '面部', '人脸', '五官', '眼睛', '嘴唇'];

function createButton(label, onClick) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = label;
  btn.addEventListener('click', onClick);
  return btn;
}

function buildContainer() {
  const box = document.createElement('div');
  box.className = 'mcr-quick';
  return box;
}

function findFeature(features, name) {
  for (let i = 0; i < features.length; i += 1) {
    const item = features[i];
    if (item && item.name === name) {
      return item;
    }
  }
  return null;
}

function hasAnyFeature(features, names) {
  for (let i = 0; i < names.length; i += 1) {
    if (findFeature(features, names[i])) {
      return true;
    }
  }
  return false;
}

function buildMapping(features, rule) {
  const map = Object.create(null);
  let ones = 0;
  for (let i = 0; i < features.length; i += 1) {
    const item = features[i];
    if (!item || typeof item.name !== 'string') {
      continue;
    }
    const value = rule(item.name) ? 1 : 0;
    map[item.name] = value;
    if (value === 1) {
      ones += 1;
    }
  }
  return { map, ones };
}

export function quickModes(features, apply, notify) {
  const list = Array.isArray(features) ? features : [];
  const box = buildContainer();

  const keepAll = createButton('保持原貌', () => {
    if (list.length === 0) {
      notify('当前没有可用的特征，无法保持原貌');
      return;
    }
    const map = Object.create(null);
    for (let i = 0; i < list.length; i += 1) {
      const item = list[i];
      if (item && typeof item.name === 'string') {
        map[item.name] = 1;
      }
    }
    apply(map);
  });

  const changeClothing = createButton('更换服装', () => {
    if (!hasAnyFeature(list, CLOTHING_NAMES)) {
      notify('当前没有服装相关特征，无法更换服装');
      return;
    }
    const result = buildMapping(list, (name) => CLOTHING_NAMES.indexOf(name) === -1);
    if (result.ones === 0) {
      notify('更换服装后所有特征都会被关闭，已取消');
      return;
    }
    apply(result.map);
  });

  const faceOnly = createButton('仅保留面部', () => {
    if (!hasAnyFeature(list, FACE_NAMES)) {
      notify('当前没有面部相关特征，无法仅保留面部');
      return;
    }
    const result = buildMapping(list, (name) => FACE_NAMES.indexOf(name) !== -1);
    if (result.ones === 0) {
      notify('仅保留面部后所有特征都会被关闭，已取消');
      return;
    }
    apply(result.map);
  });

  box.appendChild(keepAll);
  box.appendChild(changeClothing);
  box.appendChild(faceOnly);
  return box;
}

export function aspectModes(setSize) {
  const box = buildContainer();

  box.appendChild(createButton('竖图 832×1216', () => setSize(832, 1216)));
  box.appendChild(createButton('方图 1024×1024', () => setSize(1024, 1024)));
  box.appendChild(createButton('横图 1216×832', () => setSize(1216, 832)));

  return box;
}

