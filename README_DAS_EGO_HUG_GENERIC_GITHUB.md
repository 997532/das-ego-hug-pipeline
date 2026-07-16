# DAS-Ego → HUG

将 DAS-Ego 第一视角双目抓取录制转换为 HUG 可训练样本。

本仓库包含一套面向多物体、多事件的通用数据构建流程：

```text
MCAP 原始录制
→ 双目校正 RGB
→ S2M2 对齐深度
→ 参数化事件提取
→ HaMeR 手部估计
→ RGB-D 米制 MANO 对齐
→ 官方相机位姿构建与静态点验证
→ 抓取姿态传播到无手帧
→ 目标物体 Mask
→ condition point
→ 裁剪、缩放和相机内参更新
→ HUG .pkl
→ Dataset / 几何 / 点云验收
→ 训练、推理与可视化
```

当前已完成并验收一个“右手抓取黑色鼠标”的端到端示例。项目代码已经移除鼠标事件的固定默认值，可继续处理笔记本、杯子和其他静态目标物体。

---

## 当前状态

```text
RGB-D 构建                 pass
MANO 米制拟合              pass
官方相机位姿审计           pass
静态点验证                 pass
抓取姿态传播               pass
人工 Object Mask           pass
SAM 3 图像 Mask            pass
SAM 3 视频 Mask            available
condition point           pass
HUG pkl                   pass
GraspDataset 验收          pass
4 样本过拟合               pass
推理与交互可视化           pass
overfit_test               pass
ready_for_training         true
production_ready           false
```

`ready_for_training=true` 表示代码链、数据格式、训练和推理入口已经打通，可以继续扩充事件并开展试验性训练。当前示例规模不足以证明泛化能力或生产可用性。

---

## 环境

所有命令建议从仓库根目录运行：

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hug
cd /path/to/hug

export PYTHONNOUSERSITE=1
export PYTHONPATH=.:src
```

当前已验证环境：

```text
Ubuntu 22.04
Python 3.10.6
PyTorch 2.9.1
CUDA 12.8
NumPy 2.2.6
OpenCV 5.0.0.93
SciPy 1.15.3
```

安装项目依赖：

```bash
conda env create -f environment.yaml
conda activate hug
```

或按 `pyproject.toml` 安装：

```bash
python -m pip install -e .
```

SAM 3、HaMeR、S2M2 和 MANO 资源需要按各自许可证单独准备，模型权重不随本仓库分发。

---

## 仓库结构

```text
.
├── README.md
├── LICENSE
├── environment.yaml
├── pyproject.toml
├── assets/
├── configs/
├── docs/
├── src/
└── tools/
```

核心工具：

| 工具 | 作用 |
|---|---|
| `tools/das_ego_record_episode.py` | 从 MCAP 导出 episode |
| `tools/das_ego_rectify_stereo_matlab_equiv.py` | 双目校正 |
| `tools/das_ego_s2m2_depth.py` | 生成对齐深度 |
| `tools/extract_event_frames.py` | 参数化提取抓取事件 |
| `tools/run_hamer_candidates.py` | 生成 HaMeR 抓取候选 |
| `tools/align_mano_multijoint_depth.py` | 多关节 RGB-D 米制对齐 |
| `tools/build_official_camera2_pose_candidates.py` | 构建校正 camera2 位姿 |
| `tools/validate_pose_propagation.py` | 静态点跨帧验证 |
| `tools/propagate_grasp_to_nohand.py` | 把抓取标签传播到无手帧 |
| `tools/annotate_object_masks.py` | 人工多边形 Mask |
| `tools/annotate_object_masks_sam3.py` | SAM 3 图像序列 Mask |
| `tools/annotate_object_masks_sam3_video.py` | SAM 3 视频跟踪 Mask |
| `tools/build_final_annotations.py` | condition point 与最终 annotation |
| `tools/convert_metric_fit_for_hug.py` | MANO 旋转矩阵转 HUG 轴角 |
| `tools/das_ego_to_hug.py` | 写入 HUG `.pkl` |
| `tools/validate_hug_dataset_visuals.py` | Dataset 与几何验收 |
| `tools/validate_hug_dataset_visuals_pretty.py` | 清晰版人工检查图 |

---

# 新事件完整流程

下面使用通用占位变量。实际运行时替换为真实路径和帧号。

```bash
EPISODE=processed/<episode>
EVENT=event_samples/event_001_notebook
GRASP=001890
NO_HAND=(001770 001780 001790 001795)
```

## 1. 提取抓取事件

事件提取工具不再写死鼠标、`001085` 或固定无手帧。事件角色必须通过参数显式给出。

```bash
python tools/extract_event_frames.py \
  "$EPISODE" \
  --output-dir "$EVENT" \
  --frames \
    001770 001780 001790 001795 \
    001830 001850 \
    001870 001880 001890 001900 001910 \
  --event-id event_001_notebook \
  --object-name notebook \
  --hand right \
  --no-hand-frames \
    001770 001780 001790 001795 \
  --approach-frame 001830 \
  --contact-frame 001850 \
  --stable-grasp-candidates \
    001870 001880 001890 001900 \
  --primary-grasp-frame 001890 \
  --post-grasp-check-frame 001910 \
  --notes \
    "Brown spiral notebook grasped from the right edge."
```

工具会检查：

```text
事件角色帧是否包含在 --frames 中
主抓取帧是否属于稳定抓取候选
帧号是否重复
```

输出：

```text
event_samples/<event>/
├── rgb/
├── depth/
├── calib/
├── poses/
├── frames.jsonl
└── annotation_draft.json
```

`annotation_draft.json` 中的：

```text
roles.no_hand_frames
roles.stable_grasp_candidates
roles.primary_grasp_frame
```

会被后续部分工具自动读取。

---

## 2. 生成 HaMeR 抓取候选

```bash
python tools/run_hamer_candidates.py \
  "$EVENT" \
  --hamer-root /path/to/hamer \
  --frames 001870 001880 001890 001900
```

查看：

```text
$EVENT/mano_candidates/candidates_compare.jpg
$EVENT/mano_candidates/<frame>/overlay.jpg
```

选择标准：

```text
手部框完整
手腕和手指未被截断
MANO 网格覆盖真实手
目标物体尚未明显移动或抬起
抓取姿态已经稳定
```

---

## 3. RGB-D 米制 MANO 对齐

`--frame` 为必填参数，不再默认使用鼠标事件的 `001085`。

```bash
python tools/align_mano_multijoint_depth.py \
  "$EVENT" \
  --frame "$GRASP" \
  --max-adjust-rotation-deg 15
```

检查：

```text
$EVENT/mano_candidates/$GRASP/metric_alignment_multijoint/
├── metric_fit_multijoint.npz
├── multijoint_overlay.jpg
├── multijoint_depth_preview.jpg
└── multijoint_report.json
```

重点检查：

```text
有效 RGB-D 关节点数量
二维重投影误差
三维残差
附加旋转是否触及上限
网格是否与真实手重合
```

转换为 HUG 兼容 schema：

```bash
python tools/convert_metric_fit_for_hug.py \
  "$EVENT/mano_candidates/$GRASP/metric_alignment_multijoint/metric_fit_multijoint.npz" \
  "$EVENT/mano_candidates/$GRASP/metric_alignment_multijoint/metric_fit_multijoint_hug.npz"
```

预期关键字段：

```text
T_camera_wrist  (4,4)
hand_pose        (15,3)
betas            (10,)
```

---

## 4. 构建并验证相机位姿

生成校正 camera2 的候选位姿：

```bash
python tools/build_official_camera2_pose_candidates.py \
  "$EVENT" \
  --pose-txt /path/to/pose.txt
```

选择一个不会移动的静态点进行跨帧验证。不能选择手或即将被抓取的物体。

```bash
python tools/validate_pose_propagation.py \
  "$EVENT" \
  --source-frame 001790 \
  --target-frames 001870 001880 001890 \
  --u 650 \
  --v 480
```

`--source-frame` 为必填参数。

必须人工查看：

```text
$EVENT/pose_validation_official_candidate/
```

只有投影点在各帧中始终落在同一物理位置，才能将评审结果设置为：

```json
{
  "verdict": "pass"
}
```

---

## 5. 抓取姿态传播到无手帧

`--grasp-frame` 为必填参数。

```bash
python tools/propagate_grasp_to_nohand.py \
  "$EVENT" \
  --grasp-frame "$GRASP" \
  --target-frames "${NO_HAND[@]}" \
  --pose-dir "$EVENT/poses_official_candidate" \
  --output-dir "$EVENT/propagated_grasp_official_candidate"
```

人工查看：

```text
$EVENT/propagated_grasp_official_candidate/<frame>/propagated_overlay.jpg
```

确认虚拟手落在目标抓取区域后，创建或更新：

```text
$EVENT/propagated_grasp_official_candidate/
└── propagation_visual_review.json
```

关键内容：

```json
{
  "verdict": "pass_for_object_mask_stage",
  "source_grasp_frame": "001890",
  "reviewed_frames": [
    "001770",
    "001780",
    "001790",
    "001795"
  ]
}
```

---

# Object Mask

项目保留三种方法。下游统一要求：

```text
单通道 PNG
dtype = uint8
背景 = 0
目标物体 = 255
尺寸与 RGB/Depth 一致
```

## 方法 A：人工多边形标注

未提供 `--frames` 时，工具会从：

```text
annotation_draft.json
→ roles.no_hand_frames
```

自动读取帧号。

```bash
python tools/annotate_object_masks.py \
  "$EVENT"
```

显式指定帧：

```bash
python tools/annotate_object_masks.py \
  "$EVENT" \
  --frames "${NO_HAND[@]}"
```

交互方式：

```text
左键：增加轮廓点
右键：撤销
R：清空
Enter/空格：保存
Esc：退出
```

默认输出：

```text
$EVENT/object_masks_manual_candidate/
```

---

## 方法 B：SAM 3 图像序列标注

SAM 3 模型目录示例：

```text
local_models/sam3/
├── config.json
├── processor_config.json
└── model.safetensors
```

文本提示为必填参数，不再默认使用 `computer mouse`。

```bash
python tools/annotate_object_masks_sam3.py \
  "$EVENT" \
  --model-dir local_models/sam3 \
  --text-prompt "brown spiral notebook"
```

工具同样会从 `annotation_draft.json` 自动读取无手帧，也支持显式覆盖：

```bash
python tools/annotate_object_masks_sam3.py \
  "$EVENT" \
  --model-dir local_models/sam3 \
  --frames "${NO_HAND[@]}" \
  --text-prompt "brown spiral notebook" \
  --output-dir "$EVENT/object_masks_sam3_candidate"
```

输出包括：

```text
逐帧 0/255 Mask
叠加预览
置信度
Mask 面积与 bbox
深度统计
与人工 Mask 的 IoU / Dice / Precision / Recall
mask_annotation_report.json
```

---

## 方法 C：SAM 3 视频跟踪 Mask

用于连续视频或连续 RGB 序列，通过固定目标轨迹减少逐帧识别跳变。

直接处理 MP4：

```bash
python tools/annotate_object_masks_sam3_video.py \
  /path/to/event_notebook.mp4 \
  --model-dir local_models/sam3 \
  --text-prompt "brown spiral notebook" \
  --camera 2 \
  --frame-start 1770 \
  --zero-pad 6 \
  --output-dir notebook_video_sam3_masks
```

处理事件 RGB 序列：

```bash
python tools/annotate_object_masks_sam3_video.py \
  "$EVENT" \
  --model-dir local_models/sam3 \
  --text-prompt "brown spiral notebook" \
  --camera 2 \
  --output-dir "$EVENT/object_masks_sam3_video_candidate"
```

输出：

```text
逐帧二值 Mask
sam3_tracking_preview.mp4
sam3_binary_masks.mp4
mask_annotation_report.json
```

正式 HUG 打包必须使用与 Depth、Pose 和 `frames.jsonl` 同步的事件 RGB 帧。普通 MP4 主要用于测试和预览。

---

## 6. 生成 condition point 和最终 annotation

以下参数均为必填项：

```text
--reference-frame
--grasp-frame
--source-frames
--object-name
--mano-fit
```

选择一种 Mask：

```bash
MASK_DIR="$EVENT/object_masks_sam3_candidate"
```

运行：

```bash
python tools/build_final_annotations.py \
  "$EVENT" \
  --reference-frame 001790 \
  --grasp-frame "$GRASP" \
  --source-frames "${NO_HAND[@]}" \
  --object-name notebook \
  --mano-fit \
    "mano_candidates/$GRASP/metric_alignment_multijoint/metric_fit_multijoint_hug.npz" \
  --pose-dir "$EVENT/poses_official_candidate" \
  --mask-dir "$MASK_DIR" \
  --crop-size 1200
```

检查：

```text
$EVENT/final_annotations.json
$EVENT/condition_point_report.json
$EVENT/condition_point_review/
```

必须满足：

```text
condition point 位于目标 Mask 内部
所有 source frame 均 in_image=true
所有 source frame 均 inside_mask=true 或通过允许的膨胀检查
目标深度有效且跨帧变化合理
```

注意：`build_final_annotations.py` 和后续打包必须使用同一个 `MASK_DIR`。

---

## 7. 生成 HUG 样本

```bash
OUTPUT=data/das_hug/event_001_notebook

python tools/das_ego_to_hug.py \
  "$EVENT" \
  --annotations "$EVENT/final_annotations.json" \
  --output-dir "$OUTPUT" \
  --rgb-dir "$EVENT/rgb" \
  --depth-dir "$EVENT/depth" \
  --pose-dir "$EVENT/poses_official_candidate" \
  --pose-validation-review \
    "$EVENT/pose_validation_official_candidate/static_validation_review.json" \
  --propagation-review \
    "$EVENT/propagated_grasp_official_candidate/propagation_visual_review.json" \
  --calibration "$EVENT/calib/camera2.npz" \
  --mask-dir "$MASK_DIR"
```

输出：

```text
data/das_hug/<event>/
├── g000_<frame>.pkl
└── samples.txt
```

---

## 8. Dataset 与几何验收

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python tools/validate_hug_dataset_visuals.py \
  "$OUTPUT"
```

生成清晰人工检查图：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python tools/validate_hug_dataset_visuals_pretty.py \
  "$OUTPUT" \
  --scale 4 \
  --resize-mode cubic \
  --hand-zoom-size 800
```

通过标准：

```text
样本能够被 GraspDataset 读取
字段 shape 正确
无 NaN / Inf
condition point 位于 224×224 图像内
condition point 接近有效点云
MANO 二维重投影一致
虚拟手落在目标抓取区域
```

---

# 已验证的鼠标示例

```text
事件：event_000_mouse
抓取帧：001085
无手帧：000990、001010、001020、001030
输出：4 个 HUG .pkl
```

验收结果：

```text
MANO 重投影 median/P90：0 px / 0 px
condition point：4/4 位于图像内
condition point 到点云最近距离：0～3.2 mm
3000 步过拟合：completed
checkpoint 推理：pass
viser 人工可视化：可接受
```

示例训练配置位于：

```text
configs/examples/train_event_000_mouse_smoke.yaml
configs/examples/train_event_000_mouse_overfit.yaml
```

若配置仍在 `configs/` 根目录，请按实际路径运行。

冒烟训练：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.train \
  --config-path configs/examples/train_event_000_mouse_smoke.yaml
```

正式过拟合：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.train \
  --config-path configs/examples/train_event_000_mouse_overfit.yaml
```

训练入口必须使用模块形式：

```text
正确：python -m src.train
错误：python src/train.py
```

---

## 推理

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.inference \
  --checkpoint-path outputs/event_000_mouse_overfit/checkpoints/last.pt \
  --dataset-path data/das_hug/event_000_mouse \
  --batch-size 4 \
  --no-use-ema
```

当前 `src/inference.py` 已包含 `pcl_rgb` 传递修复。模型配置使用：

```yaml
pcl_use_rgb: true
```

时，推理会把 Dataset 返回的 `pcl_rgb` 传入 PointNeXt，不需要额外运行补丁脚本。

交互式可视化：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.visualize_predictions \
  --dataset-path data/das_hug/event_000_mouse
```

浏览器访问：

```text
http://localhost:8080
```

---

## HUG 样本字段

`GraspDataset` 当前返回：

```text
point_uv       (3,)       实际为 [u,v,depth_m]
camera_K       (3,3)
mano_params    (99,)      3 + 6 + 15×6
mano_shape     (10,)
landmarks_3d   (21,3)
landmarks_2d   (21,2)
rgb            (3,224,224)
pcl_xyz        (4096,3)
pcl_rgb        (4096,3)
```

`point_uv` 不是 `[X,Y,Z]`。恢复 camera2 三维点时使用：

\[
p_C=ZK^{-1}[u,v,1]^T
\]

---

## 数据与模型文件

本 GitHub 仓库只提交代码、配置、文档和小型静态资源。以下内容由 `.gitignore` 排除：

```text
raw_episodes/
processed/
event_samples/
data/
outputs/
local_models/
checkpoints/
*.mcap
*.mp4
*.pkl
*.pt
*.pth
*.ckpt
*.safetensors
```

不要提交：

```text
原始录制
未脱敏图像和视频
模型权重
MANO 模型文件
HUG 训练样本
训练 checkpoint
个人 Token 或私有路径
```

---

## 重要约束

1. 不根据目录名猜测 Pose 坐标语义。
2. 新录制或新标定必须重新完成相机位姿审计和静态点验证。
3. 静态验证点不能选在手或会移动的目标物体上。
4. 抓取帧应位于抓取已经稳定、物体尚未明显移动的时刻。
5. 修改 Pose、Mask、condition point、MANO schema 或裁剪逻辑后，下游结果必须重跑。
6. RGB、Depth、Mask、二维点和相机内参必须同步裁剪与缩放。
7. Depth 和 Mask 缩放使用最近邻插值。
8. `metric_fit_multijoint.npz` 与 `metric_fit_multijoint_hug.npz` 应同时保留。
9. 当前 `point_uv` 实际表示 `[u,v,depth_m]`。
10. 数据集划分应按 episode、参与者、物体或场景进行，不能把相邻帧随机拆分到训练集和测试集。

---

## 代码检查

语法检查：

```bash
python -m compileall src tools
```

清理缓存：

```bash
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
find . -type f -name "*.pyc" -delete
```

检查是否残留事件专用默认值：

```bash
grep -RInE \
  'object_name.*mouse|default=.*001085|DEFAULT_FRAMES|default=.*000990' \
  src tools
```

鼠标示例命令中出现 `event_000_mouse`、`000990` 和 `001085` 属于正常示例；通用工具的 `default=` 和业务逻辑中不应再出现固定事件值。

---

## License

项目代码许可证见 [`LICENSE`](LICENSE)。

第三方项目与模型（HUG、HaMeR、SAM 3、S2M2、MANO 等）仍受各自许可证约束。使用和再分发前请分别检查对应条款。
