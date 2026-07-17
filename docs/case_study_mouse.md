> **历史验证记录：** 本文保留鼠标事件当时的命令和结果。通用新事件请以根目录 `README.md` 和 `configs/events/` 为准。

# DAS-Ego → HUG

将 DAS-Ego 第一视角双目抓取录制转换为 HUG 可训练样本。

当前端到端示例：

```text
事件：右手抓取黑色鼠标
抓取帧：001085
无手输入帧：000990、001010、001020、001030
输出：4 个 HUG .pkl
```

## 当前状态

```text
RGB-D 构建                 pass
MANO 米制拟合              pass
官方相机位姿审计           pass
静态点验证                 pass
抓取姿态传播               pass
人工 Object Mask           pass，4/4，当前正式样本来源
SAM 3 单帧 Mask            pass，001030 score=0.9492
SAM 3 批量脚本             ready，待 4 帧批量审核
condition point            pass
HUG pkl                    pass
GraspDataset 验收          pass
4 样本过拟合               pass
推理与交互可视化           pass
overfit_test               pass
ready_for_training         true
production_ready           false
```

`ready_for_training=true` 表示流水线可继续扩展事件和开展试验性训练；目前只有 1 个事件、4 个高度相关样本，不能据此判断泛化能力或生产可用性。

## 流水线

```text
MCAP
→ 双目校正 RGB
→ S2M2 对齐深度
→ 抓取事件提取
→ HaMeR
→ RGB-D 米制 MANO
→ 官方 VIO/外参审计
→ 静态点验证
→ 抓取姿态传播到无手帧
→ Object Mask（人工多边形或 SAM 3）
→ condition point
→ 裁剪、缩放、更新 K
→ HUG pkl
→ GraspDataset 验收
→ 4 样本过拟合
→ 推理与可视化
```

## 环境

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hug
cd ~/hug

export PYTHONNOUSERSITE=1
export PYTHONPATH=.:src
```

当前已验证：

```text
Ubuntu 22.04
Python 3.10.6
PyTorch 2.9.1
CUDA 12.8
NumPy 2.2.6
OpenCV 5.0.0.93
SciPy 1.15.3
ModelScope 1.38.1
Transformers Sam3Model / Sam3Processor 可用
```

SAM 3 本地目录：

```text
local_models/sam3/
├── model.safetensors
├── config.json
├── processor_config.json
└── tokenizer / 其他 Transformers 配置
```

## Object Mask：保留两种方法

两种方法输出相同格式：

```text
单通道 uint8 PNG
背景=0，目标=255
shape=(1300,1600)
文件名=<frame>_camera2.png
```

### 方法 A：人工多边形

```bash
PYTHONNOUSERSITE=1 python tools/annotate_object_masks.py \
  event_samples/event_000_mouse
```

交互：左键加点、右键撤销、`R` 清空、Enter/空格保存、Esc 退出。

### 方法 B：SAM 3 文本提示

```bash
PYTHONNOUSERSITE=1 python tools/annotate_object_masks_sam3.py \
  event_samples/event_000_mouse \
  --model-dir local_models/sam3 \
  --frames 000990 001010 001020 001030 \
  --camera 2 \
  --text-prompt "computer mouse" \
  --output-dir \
    event_samples/event_000_mouse/object_masks_sam3_candidate
```

脚本会：

```text
只加载一次模型
逐帧选择最高 score 的实例
保存 0/255 全分辨率 Mask
生成 previews/*.jpg
记录面积、bbox、深度统计
人工 Mask 存在时计算 IoU / Dice / Precision / Recall
已有 Mask 默认跳过
```

覆盖已有输出用 `--overwrite`；需要只保留最大连通域时加 `--keep-largest-component`。

当前单图验证：

```text
frame=001030
prompt=computer mouse
score=0.9492
人工检查：良好
```

批量生成后必须查看：

```text
event_samples/event_000_mouse/object_masks_sam3_candidate/previews/
event_samples/event_000_mouse/object_masks_sam3_candidate/mask_annotation_report.json
```

## 从 Mask 之后重建 4 个样本

先选择本次 Mask 来源：

```bash
# 当前正式样本使用人工 Mask
MASK_DIR=event_samples/event_000_mouse/object_masks_manual_candidate

# SAM 3 四帧审核通过后可改为
# MASK_DIR=event_samples/event_000_mouse/object_masks_sam3_candidate
```

### 1. MANO 转 HUG schema

```bash
PYTHONNOUSERSITE=1 python tools/convert_metric_fit_for_hug.py \
  event_samples/event_000_mouse/mano_candidates/001085/metric_alignment_multijoint/metric_fit_multijoint.npz \
  event_samples/event_000_mouse/mano_candidates/001085/metric_alignment_multijoint/metric_fit_multijoint_hug.npz
```

### 2. condition point 与 annotation

```bash
PYTHONNOUSERSITE=1 python tools/build_final_annotations.py \
  event_samples/event_000_mouse \
  --reference-frame 001030 \
  --grasp-frame 001085 \
  --source-frames 000990 001010 001020 001030 \
  --object-name mouse \
  --mano-fit \
    mano_candidates/001085/metric_alignment_multijoint/metric_fit_multijoint_hug.npz \
  --crop-size 1200 \
  --mask-dir "$MASK_DIR"
```

### 3. 生成 HUG 样本

```bash
PYTHONNOUSERSITE=1 python tools/das_ego_to_hug.py \
  event_samples/event_000_mouse \
  --annotations event_samples/event_000_mouse/final_annotations.json \
  --output-dir data/das_hug/event_000_mouse \
  --rgb-dir event_samples/event_000_mouse/rgb \
  --depth-dir event_samples/event_000_mouse/depth \
  --pose-dir event_samples/event_000_mouse/poses_official_candidate \
  --pose-validation-review \
    event_samples/event_000_mouse/pose_validation_official_candidate/static_validation_review.json \
  --propagation-review \
    event_samples/event_000_mouse/propagated_grasp_official_candidate/propagation_visual_review.json \
  --calibration event_samples/event_000_mouse/calib/camera2.npz \
  --mask-dir "$MASK_DIR"
```

`build_final_annotations.py` 和 `das_ego_to_hug.py` 必须使用同一个 `MASK_DIR`。

## 快速验证现有样本

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python tools/validate_hug_dataset_visuals.py \
  data/das_hug/event_000_mouse
```

当前结果：

```text
样本数：4
MANO 重投影 median/P90：0 px / 0 px
condition point：4/4 位于 224×224 内
condition point 到点云最近距离：0～3.2 mm
```

## 4 样本过拟合

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.train \
  --config-path configs/examples/train_event_000_mouse_smoke.yaml

PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.train \
  --config-path configs/examples/train_event_000_mouse_overfit.yaml
```

当前 3000 步结果：

```text
val_loss    = 0.337208
val_loss_v  = 0.232360
val_loss_3d = 0.005242
```

## 推理与可视化

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.inference \
  --checkpoint-path outputs/event_000_mouse_overfit/checkpoints/last.pt \
  --dataset-path data/das_hug/event_000_mouse \
  --batch-size 4 \
  --no-use-ema
```

`pcl_use_rgb: true` 时，`src/inference.py` 必须把 `batch["pcl_rgb"]` 传给 `model.sample()`。

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.visualize_predictions \
  --dataset-path data/das_hug/event_000_mouse
```

浏览器访问 `http://localhost:8080`。

## 重要约束

1. 不根据目录名猜测 Pose 语义。
2. 修改位姿链后必须重做静态点验证。
3. 人工和 SAM 3 Mask 必须分目录保存，并明确记录 `MASK_DIR`。
4. 修改或切换 Mask 后必须重做 condition point、annotation、pkl、验收和相关训练。
5. SAM 3 高置信度不等于自动通过，必须审核预览、面积、深度和跨帧一致性。
6. Depth 与 Mask 缩放必须使用最近邻插值。
7. 当前只验证了 1 个事件，正式训练前必须扩充数据并按事件或录制划分 train/val/test。
