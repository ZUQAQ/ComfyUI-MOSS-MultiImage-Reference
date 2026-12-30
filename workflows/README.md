# 工作流说明

## 推荐（v2.0.0 主力）：`MOSS 统一工作流 v2 · 预设管理与语义重绘.json`

v2.0.0 全功能统一工作流，由「MOSS 模块中控」一键切换 **生图 / 局部与语义重绘 / 对话式指令改图** 三大模块，共用 UNET / CLIP / VAE 加载器与 **MOSS 预设管理** 节点：

| 区块 | 主要节点 | 用途 |
| --- | --- | --- |
| 预设管理 | `MossPresetManager` | 独立特征库、多对多可复用分组、特征描述编辑、逐特征蒸馏压缩与纯 JSON 组合配置 |
| 生图 | `MossReferenceCards` → `MossGenerationControl` → `MossCharacterPresetImage` → `SaveImage` | 参考图分组、混合模型逐图特征识别与自动描述词、SAM2.1 点选抠图、作用域景深、多角色防串色、火柴人骨架与角色生图 |
| 重绘 | `MossRepaintStudio` | 局部涂选重绘与无蒙版直接语义重绘 |
| 指令改图 | `MossInstructionEdit` | 对话式多轮自然语言指令改图（复用内置 VLM 编码器或外部 API） |

---

## 经典版（生图 + 重绘双区）：`moss-unified.json`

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
