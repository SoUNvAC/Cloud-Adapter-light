# CloudSeg

**CloudSeg** 是一个面向高分辨率光学遥感云与云影分割（CloudSEN12，`512×512`）的轻量级基础视觉模型适配框架。基于冻结的 **DINOv3-L/16** 主干，通过 **注意力 `LoRA-r16`（推理零开销折叠）+ 双向亚 Patch 读写闭环适配（*Sub-Patch Read / Write* + *Mid-Pyramid Refine*）+ 语义门控多尺度高分辐射边界金字塔（*HRPB*）+ 紧凑 Mask2Former（`P3-D3-Q50, C128`）** 实现高精度边界与暗地表鲁棒分割。

> **CloudSEN12 参考指标**（`val535`，`509×509` 核心口径，`512×512` 单尺度无 TTA，`seed=50601`，`batch=2 × 40K` 步，`FP32`）：
> - 地表 IoU：**`90.72%`** | 云 IoU：**`87.32%`** | 云影 IoU：**`69.43%`** | mIoU：**`82.49%`**
> - 可训练参数：**`5.48M`** | LoRA 折叠合并后单张 `512×512` 推理 P50：**`63.52 ms`**（RTX 4090）

---

## 1. 目录结构

```text
CloudSeg_Full/
├── cloudseg/
│   ├── __init__.py          # 自动注册全部模型、数据集、变换、评估指标与 Hook
│   ├── backbone.py          # CloudSegBackbone（冻结 DINOv3-L + LoRA-r16 + 双向亚 Patch 读写闭环）
│   ├── decoder.py           # CloudSegPixelDecoder（DetailBoundary + GatedFusion + HRPB）
│   ├── segmentor.py         # CloudSegSegmentor（纯原生 Mask2Former 匈牙利匹配 + PointRend 损失）
│   ├── data.py              # CloudSEN12Dataset + RandomHVFlip + LinearExposureAug
│   ├── metrics.py           # ExactCloudIoUMetric & CoreCloudIoUMetric（509x509 核心口径）
│   ├── optim.py             # TrainableOnlyOptimWrapperConstructor
│   └── hooks.py             # CloudSegAuditHook（冻结权重校验与进度记录）
├── configs/
│   └── cloudseg_512.py      # 完整可独立运行的 512x512 训练配置
├── scripts/
│   ├── smoke_test.py        # 零数据集一键自检（前向/反向/冻结校验/LoRA 折叠等价性）
│   └── convert_hf_dinov3.py # HuggingFace DINOv3-L safetensors 转原生 .pth 脚本
├── train.py                 # 一键训练入口
├── eval.py                  # 一键评测入口（含 509 核心指标、LoRA 合并校验与延迟基准）
├── dinov3_loader.py         # 加载官方 DINOv3-L/16 主干
├── setup_env.py             # 安装 PyTorch 和 OpenMMLab 依赖
├── requirements.txt         # Python 依赖包
├── environment.yml          # Conda Python 3.10 环境清单
└── README.md
```

---

## 2. 在 IDE 中安装环境

1. 在 IntelliJ IDEA（启用 Python 插件）或 PyCharm 中打开 `CloudSeg_Full`，选择独立的 **64 位 Python 3.10** 虚拟环境作为项目解释器。
2. 右键 `setup_env.py` 并选择 **Run**。脚本会向当前解释器安装 CUDA 12.1 版 PyTorch、带编译算子的 MMCV 及其余依赖。首次安装需要联网。
3. 运行 `scripts/smoke_test.py` 验证环境。训练和评测建议使用 NVIDIA GPU 和支持 CUDA 12.1 的驱动。

---

## 3. 准备预训练底座与数据集

### 3.1 准备官方 DINOv3-L/16 代码与权重

1. 在 [官方 DINOv3 仓库](https://github.com/facebookresearch/dinov3) 选择 **Code → Download ZIP**，将源码解压到 `third_party/dinov3`，确认文件位于 `third_party/dinov3/dinov3/hub/backbones.py`。
2. 将原生权重放到 `weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`。如果手上是 Hugging Face 权重，把文件放在 `weights/model.safetensors`，然后在 IDE 运行 `scripts/convert_hf_dinov3.py` 生成原生权重。

### 3.2 准备 CloudSEN12 数据集
将 CloudSEN12 High L1C 切片整理为标准 MMSegmentation 目录结构（原始标注 `0=Clear`, `1=Thick Cloud`, `2=Thin Cloud`, `3=Cloud Shadow`，数据集类内部自动映射为 3 类 `{0: surface, 1: cloud, 2: shadow}`）：

```text
data/cloudsen12_high_l1c/
├── img_dir/
│   ├── train/*.png
│   ├── val/*.png
│   └── test/*.png
└── ann_dir/
    ├── train/*.png
    ├── val/*.png
    └── test/*.png
```

---

## 4. 从 IDE 直接运行

| 右键运行的文件 | 默认行为 |
| --- | --- |
| `scripts/smoke_test.py` | 使用模拟 DINOv3 验证前向、反向、冻结权重和 LoRA 合并，无需数据集或预训练权重。 |
| `train.py` | 训练 40,000 步，批大小为 2，随机种子为 50601，输出到 `work_dirs/cloudseg_512`。 |
| `eval.py` | 加载 `work_dirs/cloudseg_512/iter_40000.pth`，评测验证集的 509×509 核心区域。 |

默认路径以项目目录为准。使用其他路径或参数时，可在 IDE 的 **Run → Edit Configurations → Parameters** 中填写相应选项。

- 自定义数据、源码、预训练权重或训练输出目录可用 `--data-root`、`--dinov3-repo`、`--dinov3-weights` 或 `--work-dir`。评测其他训练权重可用 `--checkpoint`。
- 显存紧张时，可给 `train.py` 添加 `--checkpoint-blocks`。多随机种子复现时，可分别设置 `--seed` 和 `--work-dir`。
- 用真实 DINOv3 自检时，给 `scripts/smoke_test.py` 同时设置 `--dinov3-repo` 和 `--dinov3-weights`。
- 切换到测试集可给 `eval.py` 设置 `--split test`。`--merge-lora` 验证 LoRA 合并等效性，`--bench-latency` 记录 P50/P95 推理延迟。

评测结果保存在训练权重同级目录下的 `eval_<split>/EVAL_RESULT.json`，包含各类 IoU、mIoU、云影 Precision/Recall、无影图误报像素以及所选的附加测试结果。
