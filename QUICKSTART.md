# MOSS 多图参考 · 简略工作流

## 安装

1. 下载 Release 中的插件压缩包，解压到 `ComfyUI/custom_nodes/`。确认 `__init__.py` 位于 `custom_nodes/ComfyUI-MOSS-MultiImage-Reference/` 下。如果已通过旧目录名安装同一个插件，请只保留一份，然后重启 ComfyUI。
2. 准备 [MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) 的图像模型、文本编码器与 VAE，以及 [SnapRef Moss PRE1](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1) 适配器。权重文件与存放目录见 [安装说明](README.md#安装)。选择你本机已有的对应权重即可。

## 用多张图建立一个角色预设

1. 将 `moss-multi-image-reference.json` 拖入 ComfyUI。工作流已设为「简略模式」，参考卡片共用「主体」这一个特征。
2. 在「MOSS 参考图」中添加同一角色的几张图。可以用「框选角色」快速确定范围，或在「绘制角色」中用画笔和橡皮编辑蒙版。已安装分割模型时，也可以选择模型和精度，点击「按模型绘制」再修整。
3. 在「MOSS 角色预设生图」点「创建角色」，填入名称，核对适配器，再点「创建并保存角色」。以后可以在预设列表里直接选用这个角色。

## 用预设生成新图

1. 选好角色预设，在提示词里写场景、动作、镜头或光线。角色的外观由预设提供，无需重复描述。
2. 设置尺寸和种子，点击 ComfyUI 的运行按钮。结果由工作流的保存节点写入 `ComfyUI/output/`。
3. 显存紧张时，在生图节点的高级设置里将「预设显存模式」改为「逐层加载（低显存）」。
