# 工作流说明

## 推荐：`moss-unified.json`

一个工作流同时包含「生图」与「重绘」两个大区块，共用 UNET / CLIP / VAE 加载器。

| 区块 | 主要节点 | 用途 |
| --- | --- | --- |
| 生图 | `MossReferenceCards` → `MossCharacterPresetImage` → `SaveImage` | 添加参考图、分组与特征、提取/追加角色预设并生成图片 |
| 重绘 | `MossRepaintStudio` → `SaveImage` | 选择预设和底图，在画布上涂选区域后按特征局部重绘 |
| 控制 | `MossModuleControl`、`MossGenerationControl`、`Note` | 模块启停/静音、实验模式特征作用域与骨架控制、使用说明 |

首次使用前：

1. 安装 ComfyUI 0.43.0+（实测 0.47.5），按 [MODELS.md](../MODELS.md) 准备好 MOSS-Image 模型、文本编码器、VAE 和 SnapRef 适配器；模型目标位置见 [模型目录树](../assets/models-tree.png)。
2. 打开工作流，检查三个模型加载器和适配器。
3. 在「生图」模块添加参考图，创建并保存一个角色预设。
4. 切到「重绘」模块，选择刚创建的预设，点击「选择底图」从历史出图/输入图片/本地上传选择底图，涂选区域后运行。

工作流只保存默认预设占位 `新建预设` 与未选择姿态 LoRA；运行前请按本机资源选择。

模块化约定：给同一模块的节点设置 `properties.moss_module`，用 `properties.moss_module_label` 指定「MOSS 模块中控」的按钮名称；节点属性 `moss_region` 为 `generate` 或 `repaint`，用于控制工作区显示。

## 旧版模板：`legacy/`

这些模板由早期版本维护，**仅作参考和兼容**；其中的预设已重置为 `新建预设`，但仍可能需要替换模型名、适配器、底图和 LoRA 路径。

| 文件 | 说明 |
| --- | --- |
| `legacy/character_image.json` | 早期完整生图示例（内置参考图节点出现前） |
| `legacy/moss-multi-image-reference.json` | 简略模式参考图生图 |
| `legacy/simple-character.json` | 旧「简易模块」独立模板 |
| `legacy/moss-multi-image-experimental.json` | 旧「实验模块」：多特征与生成控制 |
| `legacy/moss-experimental-repaint.json` | 旧实验重绘（`MossFeatureScope` + 生图节点） |
| `legacy/moss-multi-feature-regional-repaint.json` | 旧两阶段区域重绘测试模板，需自行准备 LoadImage 底图 |

新项目建议只使用 `moss-unified.json`。
