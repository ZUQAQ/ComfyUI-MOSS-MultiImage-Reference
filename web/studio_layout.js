// web/studio_layout.js
export function studioLayout() {
  const dialog = document.createElement('dialog');
  dialog.className = 'mws';
  dialog.innerHTML = `
    <header class="mws-header">
      <h1 class="mws-title">角色制作工作台</h1>
      <div class="mws-actions">
        <button type="button" class="mws-btn" data-id="importFiles">添加图片</button>
        <button type="button" class="mws-btn" data-id="folder">导入文件夹</button>
        <button type="button" class="mws-btn mws-btn-primary" data-id="save">保存</button>
        <button type="button" class="mws-btn" data-id="done">关闭</button>
      </div>
    </header>

    <div class="mws-grid">
      <section class="mws-library">
        <div class="mws-row">
          <select class="mws-select" data-id="group" aria-label="图片分组"></select>
          <button type="button" class="mws-btn" data-id="selectGroup">全选本组</button>
          <button type="button" class="mws-btn" data-id="clearGroup" title="清除当前分组（或已勾选图片）的全部遮罩">清除组遮罩</button>
        </div>
        <div class="mws-row">
          <select class="mws-select" data-id="filter" aria-label="筛选">
            <option value="all">全部</option>
            <option value="done">已完成</option>
            <option value="todo">待处理</option>
            <option value="check">待检查</option>
          </select>
          <button type="button" class="mws-btn" data-id="all">全选</button>
          <button type="button" class="mws-btn" data-id="invert">反选</button>
          <span class="mws-count" data-id="count">0 张</span>
        </div>
        <div class="mws-gallery" data-id="gallery"></div>
      </section>

      <section class="mws-preview">
        <div class="mws-row">
          <strong class="mws-preview-title" data-id="title">未选择图片</strong>
          <select class="mws-select" data-id="view" aria-label="预览视图">
            <option value="overlay">遮罩叠加</option>
            <option value="original">原图</option>
            <option value="mask">仅遮罩</option>
          </select>
          <button type="button" class="mws-btn" data-id="edit">编辑遮罩</button>
          <button type="button" class="mws-btn" data-id="clearCard" title="清除当前图片的全部特征遮罩">清除遮罩</button>
        </div>
        <div class="mcr-mask-toolbar mws-drawing-tools" data-id="drawingTools" aria-label="绘制工具" hidden></div>
        <div class="mws-stage" data-id="stage"></div>
        <div class="mws-results" data-id="results"></div>
      </section>

      <aside class="mws-settings">
        <h2 class="mws-subtitle">按组处理 / 识别设置</h2>
        <label class="mws-field">
          <span>模型</span>
          <select class="mws-select" data-id="model" aria-label="模型"></select>
        </label>
        <label class="mws-field">
          <span>精度</span>
          <select class="mws-select" data-id="quality" aria-label="精度">
            <option value="fast">快速</option>
            <option value="standard">标准</option>
            <option value="fine">精细</option>
          </select>
        </label>
        <label class="mws-field">
          <span>分辨率</span>
          <select class="mws-select" data-id="resolution" aria-label="分辨率">
            <option value="0">原图</option>
            <option value="512">512（最长边）</option>
            <option value="768">768（最长边）</option>
            <option value="1024">1024（最长边）</option>
            <option value="1536">1536（最长边）</option>
          </select>
        </label>
        <label class="mws-field">
          <span>组多视角烘焙增广（单图/多图均支持）</span>
          <select class="mws-select" data-id="multiview" aria-label="多视角烘焙增广">
            <option value="off">关闭（仅原图）</option>
            <option value="standard">3D多视角增广（标准 · 侧视+特写）</option>
            <option value="high">3D多视角精修（高精度 · 全视角+特写+均衡）</option>
          </select>
        </label>

        <label class="mws-check">
          <input type="checkbox" data-id="useVlm" checked />
          <span data-id="useVlmLabel">VLM 语义辅助绘制遮罩（常开，支持自定义特征）</span>
        </label>
        <label class="mws-check">
          <input type="checkbox" data-id="byGroup" checked />
          <span>按组处理（每张图使用各自已设置的特征）</span>
        </label>

        <div class="mws-features" data-id="features"></div>

        <label class="mws-check">
          <input type="checkbox" data-id="applyFeatures" />
          <span>统一特征（其他项权重置零）</span>
        </label>
        <label class="mws-check">
          <input type="checkbox" data-id="skip" checked />
          <span>跳过已完成</span>
        </label>
        <label class="mws-check">
          <input type="checkbox" data-id="retry" checked />
          <span>逐项补识别一次</span>
        </label>
        <label class="mws-check">
          <input type="checkbox" data-id="fallback" checked />
          <span>补识别时可换模型</span>
        </label>
        <p class="mws-hint" data-id="hint"></p>
      </aside>
      <aside class="mws-layer-panel" data-id="drawingPanel" aria-label="特征图层" hidden>
        <h2 class="mws-subtitle">特征图层</h2>
        <div class="mws-layer-content" data-id="drawingLayers"></div>
        <div class="mws-layer-status" data-id="drawingStatus"></div>
      </aside>
    </div>

    <footer class="mws-footer">
      <div class="mws-progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" data-id="progress">
        <div class="mws-progress-bar" data-id="progressBar"></div>
      </div>
      <span class="mws-status" aria-live="polite" data-id="status">就绪</span>
      <div class="mws-actions">
        <button type="button" class="mws-btn mws-btn-primary" data-id="start">开始处理</button>
        <button type="button" class="mws-btn" data-id="pause">暂停</button>
        <button type="button" class="mws-btn" data-id="stop">停止</button>
      </div>
    </footer>
  `;
  return dialog;
}
