# 模型下载与目录位置

MOSS 角色预设插件本身只包含节点源码、前端和运行时，不包含数十 GB 的模型权重。下面列出统一工作流 `workflows/MOSS 统一工作流 v2 · 预设管理与语义重绘.json`（及经典版 `workflows/moss-unified.json`）需要或可选使用的模型，全部来自官方 / 原作者 Hugging Face 仓库。

![模型目录树](assets/models-tree.png)

> 目录根：`ComfyUI/models/`。如果使用 ComfyUI Desktop 的共享模型目录或 `extra_model_paths.yaml`，把 `models/` 下的同名子目录放到对应的共享 `models/` 根目录即可。下载或移动模型后重启 ComfyUI（或刷新节点列表）。

## 必需模型（统一工作流默认）

| 放置位置（相对 `ComfyUI/models/`） | 文件名 | 大小 | 来源仓库 | 许可证 |
| --- | --- | --- | --- | --- |
| `diffusion_models/` | `moss_image_sft_int8_convrot.safetensors` | 5.16 GB | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | Apache-2.0 |
| `text_encoders/` | `qwen3.5_9b_w4a8_gptq.safetensors` | 7.00 GB | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | Apache-2.0 |
| `vae/` | `flux2-vae_small.safetensors` | 238 MB | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | Apache-2.0 |
| `snapref_moss/` | `snapref_moss_v1_pre1.safetensors` | 347 MB | [0ppxnhximxr/SnapRef-Moss-PRE1](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1) | Apache-2.0 |

合计约 **12.7 GB**。`moss-unified.json` 中的 UNET、文本编码器、VAE 加载器和「SnapRef 适配器」下拉默认就是以上文件名；文件名不要改。也可以从 `Comfy-Org/MOSS-Image` 选择 bf16、base 或其他精度版本，但需要同步修改各加载器和重新预热角色预设。

### 一键下载必需模型

先安装 Hugging Face 下载工具：

```bash
pip install -U huggingface_hub
```

在 ComfyUI 根目录下执行（Windows PowerShell / CMD、Linux、macOS 均可使用相同命令；路径里的 `ComfyUI/models` 换成你的实际 ComfyUI 目录）：

```bash
hf download Comfy-Org/MOSS-Image \
  diffusion_models/moss_image_sft_int8_convrot.safetensors \
  text_encoders/qwen3.5_9b_w4a8_gptq.safetensors \
  vae/flux2-vae_small.safetensors \
  --local-dir ComfyUI/models

hf download 0ppxnhximxr/SnapRef-Moss-PRE1 \
  snapref_moss_v1_pre1.safetensors \
  --local-dir ComfyUI/models/snapref_moss
```

旧版 `huggingface_hub` 没有 `hf` 命令时，把上面的 `hf download` 换成 `huggingface-cli download` 即可。下载完成后目录应满足：

```text
ComfyUI/models/
├── diffusion_models/moss_image_sft_int8_convrot.safetensors
├── text_encoders/qwen3.5_9b_w4a8_gptq.safetensors
├── vae/flux2-vae_small.safetensors
└── snapref_moss/snapref_moss_v1_pre1.safetensors
```

> SnapRef 仓库另提供 `snapref_moss_v1_pre1_fp8.safetensors`（179.5 MB）。如使用它，请把文件放在 `snapref_moss/` 并在生图节点的适配器下拉框中选它；同一角色重新预热时需保持模型、适配器与精度一致。

## 可选模型

以下模型不装插件也能运行：识别会自动退回规则识别 / 手动遮罩，骨架控制不使用姿态 LoRA 时仍可保存草稿，WD14 缺失只是不能「从参考图补写外观」。

| 功能 | 放置位置（相对 `ComfyUI/models/`） | 必须文件 | 来源仓库 | 大小 | 许可证 |
| --- | --- | --- | --- | --- | --- |
| **GroundingDINO-base（v2 推荐 · 开放词汇精准检测）** | `moss_parts/grounding_dino_base/` | `config.json`、`preprocessor_config.json`、tokenizer、`model.safetensors` | [IDEA-Research/grounding-dino-base](https://huggingface.co/IDEA-Research/grounding-dino-base) | 894 MB | Apache-2.0 |
| **Florence-2-large（v2 推荐 · 全能视觉定位）** | `moss_parts/florence2_large/` | `config.json`、`*.py`、tokenizer、`preprocessor_config.json`、`model.safetensors` | [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large) | 1.54 GB | MIT |
| **SAM2.1 Base+（v2 推荐 · 像素精修 / 点选抠图 / 小物体裁切精修）** | `moss_parts/sam2.1_base_plus/` | `config.json`、`preprocessor_config.json`、`processor_config.json`、`model.safetensors` | [facebook/sam2.1-hiera-base-plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus) | 324 MB | Apache-2.0 |
| SAM2.1 Tiny（轻量兼容版，未装 Base+ 时自动使用） | `moss_parts/sam2.1_tiny/` | `config.json`、`preprocessor_config.json`、`processor_config.json`、`model.safetensors` | [facebook/sam2.1-hiera-tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) | 149 MB | Apache-2.0 |
| 面部解析（v2 混合识别五官核验，防止背面误判为脸） | `moss_parts/face_parsing/` | `config.json`、`preprocessor_config.json`、`model.safetensors` | [jonathandinu/face-parsing](https://huggingface.co/jonathandinu/face-parsing) | 323 MB | 仅限非商业研究 / 教育用途（见上游） |
| 姿态 / 骨架控制 LoRA | `loras/`（也可放 `loras/MOSS/`） | `moss_image_sft_pose_control_lora.safetensors` | [thedeoxen/MOSS-Image-pose-control-lora](https://huggingface.co/thedeoxen/MOSS-Image-pose-control-lora) | 277 MB | Apache-2.0 |
| 服装解析 SegFormer（可选兼容兜底） | `moss_parts/segformer_b2_clothes/` | `config.json`、`preprocessor_config.json`、`model.safetensors` | [mattmdjaga/segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes) | 104 MB | other（见上游） |
| 前景抠图 BiRefNet-lite（可选兼容兜底） | `moss_parts/birefnet_lite/` | `config.json`、`birefnet.py`、`BiRefNet_config.py`、`model.safetensors` 等 | [ZhengPeng7/BiRefNet_lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite) | 169 MB | MIT |
| WD14 外观标签（「从参考图补写外观」） | `wd14_tagger/` | `wd-v1-4-moat-tagger-v2.onnx`、`wd-v1-4-moat-tagger-v2.csv` | [SmilingWolf/wd-v1-4-moat-tagger-v2](https://huggingface.co/SmilingWolf/wd-v1-4-moat-tagger-v2) | 311 MB | Apache-2.0 |

### 可选模型下载命令

也可以按需单独下载：

```bash
# v2 推荐：GroundingDINO-base（开放词汇精准检测）
hf download IDEA-Research/grounding-dino-base --local-dir ComfyUI/models/moss_parts/grounding_dino_base --include "*.json" "*.safetensors" "*.txt"

# v2 推荐：Florence-2-large（全能视觉定位）
hf download microsoft/Florence-2-large --local-dir ComfyUI/models/moss_parts/florence2_large --include "*.json" "*.py" "*.safetensors" "*.txt"

# v2 推荐：SAM2.1 Base+（像素精修 & 点选抠图）
hf download facebook/sam2.1-hiera-base-plus --local-dir ComfyUI/models/moss_parts/sam2.1_base_plus --include "*.json" "*.safetensors"

# 姿态 / 骨架控制 LoRA（统一工作流默认「未选择」，需要时在生成控制里选中它）
hf download thedeoxen/MOSS-Image-pose-control-lora moss_image_sft_pose_control_lora.safetensors --local-dir ComfyUI/models/loras

# 面部解析（推荐：用于 v2 混合识别五官核验；非商业研究 / 教育用途）
hf download jonathandinu/face-parsing --local-dir ComfyUI/models/moss_parts/face_parsing --include "config.json" "preprocessor_config.json" "model.safetensors"

# 可选兼容：SegFormer 服装解析 / BiRefNet-lite / SAM2.1 Tiny
hf download mattmdjaga/segformer_b2_clothes --local-dir ComfyUI/models/moss_parts/segformer_b2_clothes --include "*.json" "model.safetensors"
hf download ZhengPeng7/BiRefNet_lite --local-dir ComfyUI/models/moss_parts/birefnet_lite --include "*.json" "*.py" "*.safetensors" "*.txt"
hf download facebook/sam2.1-hiera-tiny --local-dir ComfyUI/models/moss_parts/sam2.1_tiny --include "*.json" "*.safetensors"
```

WD14 需要把下载的 `model.onnx` 和 `selected_tags.csv` 改成插件读取的文件名：

```powershell
hf download SmilingWolf/wd-v1-4-moat-tagger-v2 model.onnx selected_tags.csv --local-dir ComfyUI/models/wd14_tagger
Rename-Item ComfyUI/models/wd14_tagger/model.onnx wd-v1-4-moat-tagger-v2.onnx
Rename-Item ComfyUI/models/wd14_tagger/selected_tags.csv wd-v1-4-moat-tagger-v2.csv
```

（Linux / macOS 用 `mv` 完成同样的重命名。）

## 目录树速查

```text
ComfyUI/
└── models/
    ├── diffusion_models/
    │   └── moss_image_sft_int8_convrot.safetensors      # 必需
    ├── text_encoders/
    │   └── qwen3.5_9b_w4a8_gptq.safetensors             # 必需
    ├── vae/
    │   └── flux2-vae_small.safetensors                  # 必需
    ├── snapref_moss/
    │   └── snapref_moss_v1_pre1.safetensors             # 必需
    ├── loras/
    │   └── moss_image_sft_pose_control_lora.safetensors # 可选
    ├── moss_parts/                                      # 可选：v2 全能识别与精修
    │   ├── grounding_dino_base/{config.json,preprocessor_config.json,model.safetensors,...}  # v2 推荐
    │   ├── florence2_large/{config.json,*.py,preprocessor_config.json,model.safetensors,...} # v2 推荐
    │   ├── sam2.1_base_plus/{config.json,preprocessor_config.json,model.safetensors,...}     # v2 推荐（兼容 sam2.1_tiny）
    │   ├── face_parsing/{config.json,preprocessor_config.json,model.safetensors}             # 推荐：五官核验
    │   ├── segformer_b2_clothes/{...}                                                        # 可选兼容
    │   └── birefnet_lite/{...}                                                               # 可选兼容
    ├── wd14_tagger/
    │   ├── wd-v1-4-moat-tagger-v2.onnx                  # 可选
    │   └── wd-v1-4-moat-tagger-v2.csv
    └── moss_character_presets/                          # 运行时自动生成（characters/ · presets/ · feature_groups.json）
```

## 可选运行依赖

基础依赖见 [requirements.txt](requirements.txt)。此外：

- WD14 外观标签需要 `onnxruntime`（已列在 `requirements.txt`）。
- SegFormer、BiRefNet、SAM2、面部解析需要 ComfyUI 环境里的 `transformers`；BiRefNet 还需要 `timm`。
- 「MOSS 提示」节点会逐个显示识别模型是否已安装，可用来确认放置位置。

模型权重和适配器分别遵循其各自上游许可证；本项目自身未额外声明许可证，分发或商用前请查阅各上游仓库条款（尤其是仅限非商业研究 / 教育用途的 `face-parsing`）。
