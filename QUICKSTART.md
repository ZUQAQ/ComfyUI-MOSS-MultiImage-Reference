# MOSS 角色预设 · 快速开始

## 安装

1. 下载本仓库或 Release 压缩包，解压到 `ComfyUI/custom_nodes/ComfyUI-MOSS-MultiImage-Reference/`，确认 `__init__.py` 位于该目录下。如果已经用其他目录名安装同一个插件，请只保留一份，然后重启 ComfyUI。
2. 按 [MODELS.md](MODELS.md) 下载 [MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) 的 UNET、文本编码器与 VAE，以及 [SnapRef Moss PRE1](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1) 适配器。目录和文件名见 [模型目录树](assets/models-tree.png) 与 [README](README.md#安装)。
3. 建议同时执行 `pip install -r requirements.txt`（或让 ComfyUI Manager 处理）；缺少可选识别模型时，请把 [MOSS 提示] 节点里的对应权重放到 `models/moss_parts/`。

## 第一个角色

1. 把 `workflows/moss-unified.json` 拖进 ComfyUI，检查三个模型加载器和 SnapRef 适配器。
2. 在「MOSS 参考图」中拖入 2–4 张同一角色的参考图。可以「绘制角色」或「框选角色」，也可以点「自动识别」。多特征可在「实验模式」中勾选脸、头发、服装等并按区域绘制遮罩。
3. 在「MOSS 角色预设生图」点「创建角色」，填入名字并保存。保存后预设会自动选中。
4. 写提示词（场景、动作、镜头、光线），设置画幅和种子，运行工作流。

## 局部重绘

1. 在「MOSS 模块中控」切到「重绘」，或在「工作区大开关」选择「重绘」。
2. 在「MOSS 重绘工作台」选择角色预设，点击「选择底图」（历史出图 / 输入图片 / 上传），或直接点「用最近成图」。
3. 用画笔、橡皮、矩形或套索涂选修改区域；按预设特征启用、调整强度与噪声。噪声越高，局部越不依赖底图。
4. 点击运行。结果保存到 `output/MOSS-Unified/repaint_*`，蒙版外保持底图像素。

更多参数、模型权重和批量工作台说明见 [README.md](README.md)。
