# MOSS 角色预设 v2.0.0（ComfyUI 多图参考 / 预设管理 / 语义与指令重绘）

> **当前版本：`v2.0.0`** ｜ 完整更新日志见 [**CHANGELOG.md**](CHANGELOG.md) ｜ 旧版 v1 压缩包见 [**`archive/ComfyUI-MOSS-MultiImage-Reference-v1.zip`**](archive/ComfyUI-MOSS-MultiImage-Reference-v1.zip)（同时保留 `v1` 分支与 `v0.1.0`–`v0.2.1` 标签）。

## v2.0.0 新增与核心特性

- **模块化特征库与纯配置预设管理（`MossPresetManager`）**：单特征独立文件存储、纯 JSON 自由组合跨角色特征、多对多可复用特征分组与可放大预览图、逐特征蒸馏压缩（FP8 / Hadamard-INT4 / 冗余合并+INT4，支持原版备份与还原）、旧版单文件预设一键拆分，以及单特征默认描述词在线编辑。
- **全能视觉识别 + 多模型混合特征发现 + SAM2.1 精修**：支持 `GroundingDINO-base` / `Florence-2-large` + `SAM2.1`（CUDA 加速）、小物体高分辨率裁切二次精修（Crop-and-Refine）、遮罩编辑器 **SAM2.1 交互式点选抠图**（左键保留/右键排除）、常开 VLM 语义辅助绘制，以及参考图分组/单卡一键 **「识别总特征」**（`VLM + GroundingDINO + Florence-2 + FaceParsing` 混合交叉投票，逐图识别并自动写入描述词）。
- **多角色防串色、3D 多视角烘焙与空间景深**：生成控制新增 Z 轴景深与空间布局翻译、多角色自注意力防串色隔离（Regional Self-Attn Isolation）、单图/多图组 3D 多视角增广烘焙，以及 5 套姿态模板 + 4 笔火柴人骨架编辑器。
- **对话式「指令改图」与无蒙版语义重绘**：新增 `MossInstructionEdit` 多轮对话改图节点（支持 `(特征名)` / `[锁:部位]` / `/局部` `/全局` 行内语法，内置 VLM / 外部 API / 离线规则三层回退）与无蒙版直接语义重绘。
- **低显存与硬件加速**：新增 **8G 显存按层流式载入** 模式与 **RTX 50 系加速优化**（SageAttention 2 自动路由与回退）。
- **统一工作流 v2 与原生 UI 体验**：全新 [MOSS 统一工作流 v2 · 预设管理与语义重绘.json](workflows/MOSS%20%E7%BB%9F%E4%B8%80%E5%B7%A5%E4%BD%9C%E6%B5%81%20v2%20%C2%B7%20%E9%A2%84%E8%AE%BE%E7%AE%A1%E7%90%86%E4%B8%8E%E8%AF%AD%E4%B9%89%E9%87%8D%E7%BB%98.json) 一键切换生图 / 重绘 / 指令改图；角色制作工作台支持单图/组清除遮罩、编辑态右侧停靠特征图层、拆分「保存 / 关闭」按钮，全面适配 ComfyUI Desktop (Electron) 原生 `<dialog>` 与 0.50 接口。

用多张参考图给一个角色做一份可反复调用的预设：把脸、头发、服装、帽子等部位分别提取成参考特征，再按特征开关决定新画面读取哪些视觉信息。项目同时提供**生图**与**手绘局部重绘**工作台，附带的统一工作流可在同一画布中切换「生图 / 重绘」两个大区块。预热复用 SnapRef Moss PRE1 的适配器权重，示例工作流使用官方 MOSS-Image SFT INT8，在 ComfyUI 0.47.5 上已实测出图。

提取预设时可由本地 WD14 识别参考选区，已有预设也可使用「从参考图补写外观」把外观标签写入特征提示词。该功能依赖 ComfyUI Python 环境里的 `onnxruntime`，以及 `models/wd14_tagger/` 下的 `wd-v1-4-moat-tagger-v2.onnx` 和同名 CSV 标签表；手工保存的描述优先。未安装时其余功能可正常使用。

「MOSS 角色预设生图」的高级设置中可选「预设显存模式」。默认「自动」对实际参加生成、大小达到 1 GiB 的 K/V 逐层加载。显存紧张时也可手动选择「逐层加载（低显存）」。完整预设留在系统内存，只把当前模型层的参考缓存送到采样设备。采样期间的传输会增加耗时。

简略模式的参考卡片可点「绘制角色」。原来的画笔、橡皮、撤销和重做都可使用，也可选择模型和精度后点击「按模型绘制」，再手工修改蒙版。「框选角色」仍可快速画矩形。选区随工作流保存，提取时裁切主体并去除选区外的背景。已有预设需用新选区重新提取才能更新。使用 BiRefNet 时，该模型的 Python 模块还需要 ComfyUI 环境中的 `timm`。

## 安装

1. 把本目录放进 ComfyUI 的 `custom_nodes/` 后重启。使用带原生 MOSS-Image 参考接口的 ComfyUI，最低版本为 0.43.0。本项目的模型接口固定到 0.47.0。
2. 从 [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) 选择权重。示例使用 `moss_image_sft_int8_convrot.safetensors`、`flux2-vae_small.safetensors` 和 `qwen3.5_9b_w4a8_gptq.safetensors`，分别放到 `models/diffusion_models/`、`models/vae/`、`models/text_encoders/`。已经装好时可直接选择现有文件。
3. 从 [SnapRef Moss PRE1](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1) 下载 `snapref_moss_v1_pre1.safetensors` 或发布的 FP8 版本，放到 `models/snapref_moss/`。该目录需要时自行新建。项目已包含所用的 SnapRef 运行时代码。

必需和可选模型的直接下载链接、文件大小、许可证与一键下载命令见 [MODELS.md](MODELS.md)。模型在 ComfyUI 中的目标位置如下：

![模型目录树](assets/models-tree.png)

## 主要节点

- **MOSS 参考图**（`MossReferenceCards`）：上传参考图、图片分组、给每张图勾选或自定义特征、设置特征类别、画遮罩（可分层隐藏、可撤回）、一键自动识别（规则三档 / 衣服解析 / 前景抠图 / SAM2）。两个输出：「参考图数据」接生图节点的「图片」输入，「预览」可直接接 Preview Image。
- **MOSS 角色预设生图**（`MossCharacterPresetImage`）：预设管理、预热与生图。输入依次是 模型 / 文本编码器 / FLUX VAE / LoRA（可选）/ 图片。
- **MOSS 重绘工作台**（`MossRepaintStudio`）：节点内显示底图，用画笔、橡皮、矩形或套索涂选区域，按预设特征设置强度与独立噪声，无需在主流程填写提示词即可局部重绘；蒙版外保留底图。
- **MOSS 模块中控**（`MossModuleControl` / `MossWorkflowSwitch`）：在统一工作流里独立启用或静音各模块。
- **生成控制**（`MossGenerationControl`）：在同一画幅里绘制特征作用域和火柴人骨架，可选加载 MOSS 姿态 LoRA。
- **MOSS 提示**（`MossPartsHint`）：只读，显示各识别模型是否已装、放在哪、怎么下；不参与计算，可随意摆放或删掉。
- 高级/兼容节点：`MossFeatureScope`、`MossAutoFeatureScope`、`MossPoseSketch`，以及 `MossCharacterSource` / `MossCharacterControl` / `MossCharacterBake` / `MossCharacterLoad` / `MossCharacterPreview`。

## 工作流

推荐直接使用 v2.0.0 全功能模板 [MOSS 统一工作流 v2 · 预设管理与语义重绘.json](workflows/MOSS%20%E7%BB%9F%E4%B8%80%E5%B7%A5%E4%BD%9C%E6%B5%81%20v2%20%C2%B7%20%E9%A2%84%E8%AE%BE%E7%AE%A1%E7%90%86%E4%B8%8E%E8%AF%AD%E4%B9%89%E9%87%8D%E7%BB%98.json)（同时保留经典双区版 [统一工作流](workflows/moss-unified.json)）：

- 生图输出旁边就是重绘工作台，两者共用模型加载器。在「MOSS 模块中控」独立控制每个模块是否执行。默认开启生图、静音重绘。重绘工作台里的「选择底图」可从历史出图、输入图片或本地上传选择底图，也可点「用最近成图」载入刚生成的图片。
- **生图区**。简略模式用多张参考图提取角色主体，实验模式支持多特征提取和追加。打开「生成控制」后可在「作用域」和「骨架」之间切换，两项草稿通过底部的「保存并关闭」一并保存。
- **重绘区**。用画笔、橡皮、矩形或套索涂选范围，按特征调整强度与噪声。点「放大画布」可以在大画布继续编辑同一份涂选。局部重绘沿用当前重绘预设，蒙版外保留底图像素。

更多模板见 [工作流说明](workflows/README.md)。旧的独立模板保留在 `workflows/legacy/` 中，仅作兼容与参考；其中的预设、模型和图片引用需要在 ComfyUI 中替换为你自己的资源。

维护统一工作流时，给同一模块的节点设置同一个 `properties.moss_module`，用 `properties.moss_module_label` 指定中控按钮名称。中控自动列出这些模块，未配置状态的模块默认静音。共用加载器保持无模块标签。

## 批量预处理工作台

在「MOSS 参考图」点击「打开角色制作工作台」。建议画布缩放到 60% 以上。可拖入图片、选择多张图片或导入文件夹。每节点最多 12 张，单张含保留图层最多 8 项。

1. 在左侧选择图片。全选和反选仅影响当前筛选结果，切换筛选后默认选中可用的可见图片。单击预览，双击进入遮罩编辑。停用的图片需先在节点内重新启用。
   **图片分组**：每张参考图卡片的「分组」下拉可新建分组或移入已有分组；卡片列表按组显示。分组标题栏的「组编辑特征」可统一勾选/取消组内特征，设置权重、区域模式或自定义特征类别，并向全组添加自定义特征；「重命名」可批量修改组名。组编辑只改特征设置，各卡的手绘遮罩会保留。单张卡片用「单独编辑特征」只改自己。工作台顶部的「图片分组」可筛选，「全选本组」会选中当前分组中所有可用图片。
2. 在右侧统一选择识别模型、精度和最长边。默认自动推荐会优先用衣服解析，否则使用规则识别。最长边用于限制送入预处理的图像尺寸，模型内部仍可能缩放。设置按单图依次执行，避免多个模型同时占用内存。
   右侧默认勾选「按组处理」：每张图使用自己在卡片上已设置的特征、权重和类别，左侧筛选分组后点「全选本组」即可整组处理（只勾选单张即为单独编辑）。取消「按组处理」才进入统一特征批量模式，该模式只显示内置特征，不再列出或新增自定义特征。
   自定义特征可以设置「类别」（角色/脸/头发/服装/帽子/眼睛/嘴唇/眉毛/鼻子/配饰/鞋，或「无类别（仅手动）」）。类别只决定自动识别时套用哪个部位的模型或规则，特征名仍按自定义名称保存到预设；例如把「诺姆」的类别设为「角色」，即可自动识别为整图角色，`诺姆` 仍作为独立特征名使用。手动绘制的遮罩不依赖类别。
3. 默认保留每张卡片自己的特征。更改特征勾选会开启统一模式，未选图层权重置零且保留像素。整图特征无需自动识别。要释放已占用的像素，请手动擦除，或在卡片「单独编辑特征」里移除对应图层。
4. 点击「开始处理」。先整体识别，再按顺序对每个失败特征单独补识别一次。补识别使用精细档，可关闭换模型。空结果、几乎覆盖整图的异常局部、被其他遮罩完全挡住或无法形成有效 token 的选区会进入检查。启用备用模型时，可使用本机已有的衣服解析、面部解析或规则。暂停和停止在当前请求结束后生效。
5. 处理只填空白。原图、遮罩叠加、仅遮罩三种视图可切换。失败项可手绘或标记「未出现」将权重设为零。一个像素只能属于一个图层，眼睛等小部位若已被脸部覆盖，需手动调整。自动校验无法保证语义正确，请查看叠加预览。
6. 「保存并关闭」会将结果同步回节点，再保存 ComfyUI 工作流可保留图片引用、选区、各项结果和处理设置。创建或更新角色仍需在生图节点单独操作。原始图片保存在 ComfyUI 输入目录。

前端回归使用 Node.js 24 执行 `node --test tests/*.mjs`。本地面部解析可使用 moss_parts/face_parsing 下的 jonathandinu/face-parsing 权重，不会自动下载。

## 快速开始

1. 下载并安装本项目后，打开 [统一工作流](workflows/moss-unified.json)，检查三个模型加载器和 SnapRef 适配器；切换到「生图」模块。
2. 在「MOSS 参考图」拖入图片或点击「添加图片」，最多 12 张。新图默认选择脸、头发和服装。可用「分组」整理多张参考图，用「单独编辑特征」或分组标题的「组编辑特征」调整特征、权重与类别；每张最多 8 项。
3. 点击「一键识别全部」或打开「角色制作工作台」批量处理。识别不准时点「绘制遮罩」手动修整；整图参考请选择「整图」，无需画遮罩。
4. 在生图节点点「创建角色」，输入新名字，核对高级设置里的适配器，点「创建并保存角色」。使用直接连接的文件卡片时，保存前会检查选区；接入外部图像张量时由运行阶段校验。
5. 保存完成后会自动选择新角色。输入提示词，选择画幅，按 ComfyUI 的运行按钮生成图片。需要局部修改时切换到「重绘」模块，选择预设和底图，涂选区域后直接重绘。

## 已有角色与参考图

| 操作 | 参考图的用途 | 是否修改角色文件 |
|---|---|---|
| 选择已有角色后正常运行 | 默认忽略连接的参考图 | 否 |
| 开启「临时使用参考图（不保存）」后运行 | 将参考图和原角色一起用于生成，开关保持到手动关闭 | 否 |
| 点击「将参考图保存到当前角色」并确认 | 追加新来源，更新相同来源的权重 | 是 |

**升级提醒** 旧工作流如果依赖自动追加，升级后需要明确点击保存。API 调用已有角色时，追加用 `warmup=true`，临时混合用 `temporary=true`。选择「新建预设」并直接运行仍会创建文件并生图。仅保存时，适配器与参考图仍为必需。

在「当前角色」下拉中直接选择已有预设；新建时使用「创建角色」。重命名需要文件系统支持硬链接，其他工作流需重新选择角色。删除入口位于「详情」，确认后会永久删除文件。预设文件存放在模型目录的 `moss_character_presets` 中。

「保持原貌」将所有组强度恢复为 1。「更换服装」关闭服装组，其余组设为 1，请在提示词中描述新的穿着。「仅保留面部」保留脸、眼睛等面部组。快捷模式通过特征名称匹配，自定义名称可能需要手动调节。快捷模式和滑块会写入当前工作流，不会修改预设文件。

「识别设置」中可选精度和模型，新图片默认优先使用已安装的衣服解析模型。识别不准时可手绘。「设备推荐与适配器」可查看设备信息并应用推荐值。

### 可选：独立 Qwen-VL 辅助识别

自动识别会优先复用最近的 Qwen3.5 VLM；如需更强或更稳定的特征理解，可以把辅助识别接到独立的 Qwen-VL，**不要替换生图用的 `qwen3.5_9b` 文本编码器**。外部接口采用 OpenAI 兼容 `/chat/completions`，模型需按提示返回 JSON `box_yxyx` 归一化坐标（`qwen3-vl*` / `qwen2.5-vl*` 均可尝试，以实际服务为准）：

```bash
# Windows cmd 用 set，Linux/macOS 用 export；修改后重启 ComfyUI
export MOSS_VLM_PROVIDER=external   # auto | clip | external
export MOSS_VLM_API_URL=http://127.0.0.1:11434/v1
export MOSS_VLM_API_MODEL=qwen3-vl:8b
export MOSS_VLM_API_KEY=...         # 本地服务可留空
export MOSS_VLM_ALL=1               # 可选：所有特征都经 VLM 复核，而不只补识别/自定义特征
export MOSS_VLM_IMAGE_SIZE=768      # 可选：内置 VLM 输入长边，默认 512
export MOSS_VLM_API_IMAGE_SIZE=1024 # 可选：外部 VLM 输入长边，默认 896
```

`external` 会优先外部接口并在失败时回退内置 VLM；`clip` 只用内置编码器；`auto` 维持内置优先。VLM 返回同一特征的多个实例框时会自动合并到该特征的遮罩。

## 可选：模型级部位识别权重

把模型放到 `models/moss_parts/` 下（三个后端可单独安装，互不影响；也可用环境变量 `MOSS_PARTS_MODEL_DIR` 指向别处）：

| 目录 | 内容 | 来源 |
| --- | --- | --- |
| `moss_parts/segformer_b2_clothes` | `config.json`、`model.safetensors` | mattdjaga/segformer_b2_clothes（ATR，许可证 other） |
| `moss_parts/birefnet_lite` | `config.json`、`model.safetensors`、`birefnet.py` 等 *.py | ZhengPeng7/BiRefNet_lite（MIT） |
| `moss_parts/sam2.1_tiny` | `config.json`、`model.safetensors`、`preprocessor_config.json` | facebook/sam2.1-hiera-tiny（Apache-2.0） |

「MOSS 提示」节点会逐个显示是否已安装。SegFormer 下载命令：

```bash
huggingface-cli download mattmdjaga/segformer_b2_clothes --local-dir models/moss_parts/segformer_b2_clothes --include "*.json" "model.safetensors"
```

没有权重时插件照常工作，「模型」档自动退回「精细」。

## 使用角色预设生成

选好已有预设后直接运行。底模、适配器、采样精度必须与预热时一致，否则节点会拒绝并提示重建。模型权重 LoRA 由上游节点加载，不进预设兼容性：换 LoRA 不需要新建预设，但同一预设请沿用同一条 LoRA 链。

- **本次生图使用的特征** 面板按特征组开关，强度 0 关闭该组；强度跟随预设文件保存在工作流里。
- **特征提示词** 每个特征行下方有一个输入框（placeholder「该特征的补充提示词（可选）」）。填写后按预设文件名保存到模型目录的 `feature_prompts.json`，也可由节点隐藏字段 `feature_prompts` 覆盖；生成时在主提示词后按预设来源顺序追加补充文本（逗号分隔、同名去重），强度为 0 的特征不拼接。它只影响提示词输入，不是局部重绘或目标遮罩。
- **自动补写外观去重** 新提取预设或点击「从参考图补写外观」时，同一特征的多张参考图分别识别外观标签，再按出现次数与语义组去重：例如 `blonde_hair`/`yellow_hair` 只保留一项，`braid`/`braided_hair`、`long_hair`/`very_long_hair`、`bangs`/`blunt_bangs`、`hat`/`helmet` 各只保留一项；颜色款会覆盖通用款（如 `white_thighhighs` 覆盖 `thighhighs`）。类别为角色/主体的特征还会补识别头部区域。最后按组得分排序取前 12 项写入特征提示词；已有手工提示词不会覆盖。
- **参考强度 / 参考保真度** 控制整体参考影响与 CFG 放大；服装仍跟参考走时，注意人物特写里是否带上衣领等区域。
- 整图编码的前景 token 会携带周边信息，遮罩越紧，特征越干净。

## 实现与验证

`moss_refs.py` 解析参考图数据的 JSON、绘制遮罩和按编号切分特征；`reference_cards.py` / `reference_node.py` 是参考图节点；`auto_parts.py` 做脸/头发/服装的规则分割（`/moss_character/segment`，`quality` 为 `fast|standard|fine`）；`auto_parts_model.py` 是可选的 SegFormer 模型分割（`quality=model`，权重缺失时自动退回 `fine`）；`unified_presets.py` 负责预热、增量追加与 Token/张 限制；`unified_node.py` 负责采样与预设管理；`preset_routes.py` 提供预设列表、详情、删除、设备推荐、自动分割与特征提示词存取；`feature_prompts.py` 负责特征提示词 JSON 校验、持久化和主提示词拼接；`preset_io.py` 保存 K/V 与索引；`model_bridge.py` 接入 MOSS 采样。

单元测试需要带 PyTorch、safetensors、NumPy、Pillow、scipy 的 ComfyUI Python 环境，以及 Node.js 24：

```bash
# 在 ComfyUI 根目录运行（把自定义节点目录放在 custom_nodes/ 下）
python -m unittest discover -s custom_nodes/ComfyUI-MossCharacterPreset/tests -p "test_*.py"
node --test custom_nodes/ComfyUI-MossCharacterPreset/tests/*.test.mjs
```

`tests/native_smoke.py` 需要在 ComfyUI 根目录运行（或将其源码目录加入 `PYTHONPATH`），使用微型模型检查原生注意力、参考图处理、保存及回执。文件写入测试使用补齐维度的测试数据，不需要加载完整权重。

## 项目结构

```text
ComfyUI-MossCharacterPreset/
├── __init__.py              # 节点注册与路由注册
├── MODELS.md                # 模型下载链接、命令与目录树
├── unified_node.py          # 生图、预设预热与预设管理
├── repaint_studio.py        # 手绘局部重绘工作台后端
├── reference_cards.py       # 参考图数据、分组与特征解析
├── preset_routes.py         # /moss_character/* HTTP 路由
├── feature_*.py / scope_*.py / pose_*.py
├── auto_parts*.py           # 规则/模型特征识别
├── web/                     # ComfyUI 前端脚本与样式
├── workflows/
│   ├── moss-unified.json    # 推荐：生图 + 重绘统一工作流
│   └── legacy/              # 旧版独立模板
├── assets/models-tree.png   # 模型放置目录树（由 scripts/make_model_tree.py 生成）
├── scripts/make_model_tree.py
├── tests/                   # Python unittest 与 Node 前端测试
└── _snapref/                # SnapRef Moss 运行时（Apache-2.0）
```

角色身份、配饰与风格在底层模型空间仍可能耦合，请用固定种子比较各特征开关的实际效果。

运行时源自 Apache-2.0 的 [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef/tree/f34edda1f786a8adbc621ad178b51ba6775f89eb/comfyui_nodes/snapref_moss)，放在 `_snapref/`。本项目为该运行时增加了读取回调并隔离了 hook 命名。上游许可证见 [_snapref/LICENSE](_snapref/LICENSE)。

本项目自身未额外声明许可证；`_snapref/` 以及 README 中列出的模型权重、适配器与可选识别权重分别遵循其各自上游许可证。分发或商用前请自行确认相应条款。
