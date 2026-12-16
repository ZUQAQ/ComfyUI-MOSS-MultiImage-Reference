// web/recognize.js
const PENDING = '等待处理';
const FIRST_OK = '首次成功';
const RETRY_OK = '补识别成功';
const failText = reason => `待检查 · ${reason}`;

export async function recognizeFeatures(names, attempt, { retry = true, checkpoint = async () => true, report = () => {} } = {}) {
  const states = Object.create(null);
  for (const name of names) states[name] = PENDING;
  if (!names.length) return { stopped: false, states };

  const snapshot = () => ({ ...states });
  const run = async (list, isRetry, label) => {
    if (!(await checkpoint())) return false;
    report(label, snapshot());
    let result;
    try {
      result = await attempt(list, isRetry);
    } catch (err) {
      result = { valid: [], errors: Object.create(null) };
      const reason = (err && err.message) || String(err);
      for (const name of list) result.errors[name] = reason;
    }
    const valid = new Set((result && result.valid) || []);
    const errors = (result && result.errors) || {};
    for (const name of list) {
      if (valid.has(name)) states[name] = isRetry ? RETRY_OK : FIRST_OK;
      else states[name] = failText(Object.hasOwn(errors,name) ? errors[name] : '未返回结果');
    }
    report(`${label}完成`, snapshot());
    return true;
  };

  if (!(await run(names, false, `整体识别（共 ${names.length} 项）`))) return { stopped: true, states };

  if (retry) {
    const failed = names.filter(name => states[name] !== FIRST_OK);
    for (let i = 0; i < failed.length; i++) {
      const name = failed[i];
      const label = `单特征补识别第 ${i + 1}/${failed.length} 项：${name}`;
      if (!(await run([name], true, label))) return { stopped: true, states };
    }
  }
  return { stopped: false, states };
}

