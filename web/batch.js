// web/batch.js
export async function recognizeBatch(cards, run, report) {
  const list = Array.isArray(cards) ? cards : [];
  const targets = list.filter(
    (card) =>
      card &&
      card.enabled &&
      typeof card.file === "string" &&
      card.file.length > 0 &&
      Array.isArray(card.features) &&
      card.features.length > 0
  );

  if (targets.length === 0) {
    report("没有可处理的卡片：请启用带图片和有效遮罩特征的卡片。整图无需识别。");
    return;
  }

  const total = targets.length;
  const skipped = list.length - total;
  let success = 0;
  const failures = [];

  for (let i = 0; i < targets.length; i++) {
    const card = targets[i];
    const cardNo = Number.isInteger(card.slot) ? card.slot + 1 : i + 1;
    report(`正在识别第 ${i + 1}/${total} 张，卡片编号 ${cardNo}…`);

    try {
      const unrecognized = await run(card);
      if (Array.isArray(unrecognized) && unrecognized.length > 0) {
        failures.push({
          cardNo,
          reason: "存在未识别特征",
          features: unrecognized.map((f) => String(f)),
        });
      } else success++;
    } catch (err) {
      const message =
        err && typeof err.message === "string" && err.message
          ? err.message
          : String(err);
      failures.push({
        cardNo,
        reason: `识别失败：${message}`,
        features: [],
      });
    }
  }

  const lines = [`识别完成：成功 ${success}/${total} 张，跳过 ${skipped} 张。`];

  if (failures.length > 0) {
    lines.push("以下卡片存在问题：");
    for (const item of failures) {
      if (item.features.length > 0) {
        lines.push(
          `- 卡片编号 ${item.cardNo}：${item.reason}（${item.features.join("、")}）`
        );
      } else {
        lines.push(`- 卡片编号 ${item.cardNo}：${item.reason}`);
      }
    }
  } else {
    lines.push("所有卡片均识别成功。");
  }

  report(lines.join("\n"));
}

