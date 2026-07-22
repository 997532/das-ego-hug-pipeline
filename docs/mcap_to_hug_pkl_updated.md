# 从 DAS-Ego MCAP 到 HUG `.pkl` 的通用流程

本文档适用于任意一段新的 DAS-Ego 录制，不绑定具体物体、事件编号或帧号。
整条链目前只支持右手。所有人工审核结论必须由操作者根据可视化结果填写，
脚本不会自动替代人工审核。

## 0. 流程概览

```text
原始 MCAP
  -> 官方 Ego SLAM：pose.txt
  -> MCAP 导出：RGB、标定、逐帧相机 Pose、MP4
  -> 双目校正：校正 RGB、标定、逐帧相机 Pose、检查视频
  -> 选择事件帧
  -> S2M2：仅为事件帧生成深度
  -> 事件抽帧与 HaMeR
  -> MANO 米制对齐
  -> 相机 Pose 静态点验证（人工审核门）
  -> 抓取传播（人工审核门）
  -> 目标物体 Mask（人工审核门）
  -> 最终标注与 HUG .pkl
  -> Dataset 数值和可视化验收
  -> 20 步 smoke 训练（训练链连通性检查）
  -> 3000 步 overfit 训练（小样本记忆能力检查，可选）
  -> 批量推理：dataset/grasp_pred/*.pkl
  -> Viser 本地网页：浏览器查看 3D 抓取效果或点击目标点实时推理
```

以下命令除明确标注“容器内”外，均在宿主机的仓库根目录执行。

所有新任务的宿主机生成物统一放在 `artifacts/`，避免在仓库根目录散落多个
输出文件夹：

```text
artifacts/
├── recordings/<recording>/
│   ├── raw/                 # MCAP 导出的 RGB、Pose、标定和 MP4
│   └── processed/           # 校正 RGB、深度、校正 Pose 和检查视频
└── events/<event-id>/
    ├── workspace/           # 抽帧、MANO、审核图、Mask 和运行报告
    └── dataset/             # 最终 .pkl、samples.txt 和验收图
```

`rawdata/data/` 是数据构建阶段的例外：MCAP 输入及 Docker VIO 输出保留在这里，
因为它是官方容器的挂载目录。现有单 GPU 训练器仍通过配置项
`trainer.output_dir` 写入 `outputs/`；本仓库的 smoke/overfit 示例继续沿用该目录。
旧版的 `raw_episodes/`、`processed/`、`event_samples/` 和 `data/das_hug/` 仍兼容，
但新的数据构建任务不要继续使用这些分散路径。

各阶段只在以下边界间读写：

| 阶段 | 主要输入 | 主要输出 |
|---|---|---|
| Docker VIO | `rawdata/data/<recording>.mcap` | `rawdata/data/output/<recording>/pose.txt` |
| MCAP 导出 | MCAP + `pose.txt` | `artifacts/recordings/<recording>/raw/` |
| 双目校正与深度 | recording `raw/` | recording `processed/` |
| 事件流水线 | recording `processed/` + event YAML | event `workspace/` |
| 打包与验收 | event `workspace/` | event `dataset/` |
| smoke/overfit 训练 | event `dataset/` + 训练 YAML | `outputs/<event>_*` |
| 推理与网页可视化 | event `dataset/` + checkpoint | `dataset/grasp_pred/` + 本地网页 |

`run_event_pipeline.py` 每次启动都会先打印这三个关键路径；实际执行后还会把它们
写入 `workspace/pipeline_run_report.json` 的 `layout` 字段，便于追踪输入输出。

## 1. 初始化变量和检查环境

进入仓库并激活环境：

```bash
cd /home/wfs/hug
conda activate hug
export REPO_ROOT=$PWD
```

设置录制名称。`RECORDING` 必须是 MCAP 文件名去掉 `.mcap` 后的完整 stem：

```bash
export RECORDING=REPLACE_WITH_MCAP_STEM
export MCAP=$REPO_ROOT/rawdata/data/${RECORDING}.mcap
export VIO_DIR=$REPO_ROOT/rawdata/data/output/$RECORDING
export ARTIFACT_ROOT=$REPO_ROOT/artifacts
export RECORDING_ROOT=$ARTIFACT_ROOT/recordings/$RECORDING
export RAW_EPISODE=$RECORDING_ROOT/raw
export PROCESSED=$RECORDING_ROOT/processed

export LEFT_CAMERA=2
export RIGHT_CAMERA=3
export S2M2_ROOT=/home/wfs/s2m2
export HAMER_ROOT=/home/wfs/hamer
export SAM3_MODEL_DIR=$REPO_ROOT/local_models/sam3
```

确认输入、脚本和模型存在：

```bash
test -f "$MCAP"
test -f tools/das_ego_record_episode.py
test -f tools/run_event_pipeline.py
test -f "$S2M2_ROOT/weights/pretrain_weights/CH256NTR3.pth"
test -f "$HAMER_ROOT/_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
test -f "$SAM3_MODEL_DIR/model.safetensors"
test -f assets/mano/models/MANO_RIGHT.pkl
```

需要运行 S2M2、HaMeR 或 SAM 3 时，确认宿主机 CUDA 可用：

```bash
nvidia-smi
python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY
```

## 2. 使用官方 Ego SLAM 生成 `pose.txt`

### 2.1 `pose.txt` 与逐帧 Pose `.npy` 的区别

官方 Ego SLAM 根据相机和 IMU 估计一条设备全局轨迹，输出：

```text
rawdata/data/output/<recording>/pose.txt
```

后续 MCAP 导出器读取这条轨迹，结合每个相机的外参和 RGB 时间戳，生成：

```text
artifacts/recordings/<recording>/raw/poses/<frame>_T_world_camera2.npy
artifacts/recordings/<recording>/raw/poses/<frame>_T_world_camera3.npy
```

两者不是重复文件。`pose.txt` 是整条 VIO 轨迹；每个 `.npy` 是某一帧、某一
相机的 4×4 位姿矩阵，体积很小，后续校正和传播需要保留。

### 2.2 首次安装官方 Docker 镜像

镜像只需拉取一次：

```bash
cd /home/wfs/hug/rawdata
./init.sh
```

看到 `镜像可用` 或 Docker 的 `Downloaded newer image` 才表示成功。网络超时
可重新运行，Docker 会复用已下载的 layer。

### 2.3 运行 VIO

```bash
cd /home/wfs/hug/rawdata
./run.sh
```

进入容器后会看到 `root@<container-id>:/app#`。以下命令在容器内执行；容器
不会自动继承宿主机的 `RECORDING`，需要重新设置：

```bash
RECORDING=REPLACE_WITH_MCAP_STEM

/app/pipeline.sh \
  --input-dir "/app/data/${RECORDING}.mcap" \
  --output-dir "/app/data/output/${RECORDING}" \
  --device-type ego \
  --terminal-logs
```

不要直接执行 `/app/data/<recording>.mcap`，MCAP 是数据文件，不是程序。
`无法设置 rmem_max` 警告通常不阻止离线处理。

成功日志应包含：

```text
[SUCCESS] Ego VIO 处理完成
[SUCCESS] 坐标系转换完成
[SUCCESS] ✓ Ego VIO 处理完成！
```

结束后退出容器：

```bash
exit
```

### 2.4 验证 VIO 输出

回到宿主机：

```bash
cd /home/wfs/hug
conda activate hug
export VIO_DIR=$PWD/rawdata/data/output/$RECORDING

test -f "$VIO_DIR/pose.txt"
test -f "$VIO_DIR/trajectory.txt"
test -f "$VIO_DIR/result.json"
test -f "$VIO_DIR/${RECORDING}_ego_vio.mcap"
```

检查结果：

```bash
python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["VIO_DIR"])
result = json.loads((root / "result.json").read_text())
rows = [
    line for line in (root / "pose.txt").read_text().splitlines()
    if line and not line.startswith("#")
]
validation = result["data"]["task"]["trajectory_validation"]
print("result:", result["code"])
print("pose rows:", len(rows))
print("validated poses:", validation["num_poses"])
print("violations:", validation["num_violations"])
PY
```

继续处理的最低条件：`result: success`、Pose 行数与 validated poses 一致、
`violations: 0`。

## 3. MCAP 导出 RGB、标定、逐帧 Pose 和 MP4

MCAP 位于 `rawdata/data/<recording>.mcap` 且 VIO 位于标准输出目录时，导出器
会自动找到 `pose.txt`，无需传 `--pose-txt`：

```bash
cd /home/wfs/hug
conda activate hug

python tools/das_ego_record_episode.py "$MCAP" \
  --episode-dir "$RAW_EPISODE" \
  --reference-camera "$LEFT_CAMERA" \
  --stereo-partner "$RIGHT_CAMERA" \
  --cameras "$LEFT_CAMERA" "$RIGHT_CAMERA" \
  --no-depth \
  --no-annotate
```

Pose 放在其他位置时才显式增加：

```text
--pose-txt /absolute/path/to/pose.txt
```

成功日志会打印 `using external VIO trajectory`，输出至少包括：

```text
artifacts/recordings/<recording>/raw/
├── rgb/<frame>_camera2.jpg
├── rgb/<frame>_camera3.jpg
├── calib/camera2.npz
├── calib/camera3.npz
├── poses/<frame>_T_world_camera2.npy
├── poses/<frame>_T_world_camera3.npy
├── videos/camera2.mp4
├── videos/camera3.mp4
├── frames.jsonl
└── metadata.json
```

检查不能仍是 `rgb_calib_only`，并确认每条记录都有 Pose：

```bash
python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["RAW_EPISODE"])
meta = json.loads((root / "metadata.json").read_text())
records = [json.loads(line) for line in (root / "frames.jsonl").read_text().splitlines()]
assert meta["rgb_calib_only"] is False, meta
assert records and all(record.get("T_world_camera") for record in records)
print("frames:", len(records))
print("pose source:", meta.get("pose_source"))
PY
```

人工打开 `videos/camera2.mp4` 和 `videos/camera3.mp4`，确认图像连续、方向正确。

## 4. 双目去畸变与极线校正

```bash
python tools/das_ego_rectify_stereo_matlab_equiv.py "$RAW_EPISODE" \
  --output-dir "$PROCESSED" \
  --left-camera "$LEFT_CAMERA" \
  --right-camera "$RIGHT_CAMERA" \
  --focal-scale 1.4 \
  --principal-point-mode center \
  --transform-convention cam_to_ref \
  --require-poses \
  --debug-pairs 5 \
  --stereo-video
```

必须人工检查：

```text
artifacts/recordings/<recording>/processed/debug/
artifacts/recordings/<recording>/processed/review_camera2.mp4
artifacts/recordings/<recording>/processed/review_stereo.mp4
```

通过条件：左右同一物理点基本在同一水平线、视差方向一致、公共有效区域不过
小、视频无明显翻转或错帧。后续 RGB、Pose 和标定都以当前录制的
`artifacts/recordings/<recording>/processed/` 为准。

## 5. 选择事件帧

在校正视频中选择一小段完整抓取事件，并记录六位帧号：

- `no_hand`：手还未出现，目标物体清晰；这些帧成为 HUG 输入样本。
- `approach`：手接近物体，可选。
- `contact`：首次接触，可选。
- `stable_grasp_candidates`：手和物体都清楚、抓取稳定，供 HaMeR 候选。
- `primary_grasp`：最终使用的抓取帧，必须属于 stable candidates。
- `object_motion_start`、`post_grasp_check`：可选质量检查帧。

`frames.all` 决定需要保留 RGB 和 Pose 的全部事件帧；`frames.depth` 单独决定
哪些帧需要生成并复制深度。这样 approach、contact 或其他 HaMeR 候选可以只保留
RGB/Pose，不必浪费深度空间。

`frames.depth` 至少必须覆盖：

- 全部 `frames.no_hand`，因为它们会打包为 HUG 样本；
- `frames.primary_grasp`，因为 MANO 米制对齐需要该帧深度；
- `pose_validation.source_frame`，因为静态点反投影需要该帧深度。

程序会在运行前校验这些约束。其他帧是否生成深度由操作者决定。

例如先在 shell 中记录所选帧：

```bash
export DEPTH_FRAMES="000100 000110 000140"
```

这里的数字只是格式示例，必须换成当前录制的实际帧号。

## 6. 仅为事件帧生成 S2M2 深度

```bash
python tools/das_ego_s2m2_depth.py "$PROCESSED" \
  --s2m2-root "$S2M2_ROOT" \
  --model-type L \
  --num-refine 3 \
  --left-camera "$LEFT_CAMERA" \
  --right-camera "$RIGHT_CAMERA" \
  --min-depth-m 0.1 \
  --max-depth-m 5.0 \
  --frames $DEPTH_FRAMES
```

指定 `--frames` 时只生成：

```text
artifacts/recordings/<recording>/processed/depth/<selected-frame>_camera2.png
```

HUG 下游使用 `uint16` 毫米深度 PNG。若额外增加 `--save-disparity`，会生成
`s2m2/disparity/<frame>.npy`；视差 NPY 仅用于调试，不是 `.pkl` 必需输入，
空间敏感时不要保存。

检查 `frames.depth` 中的所有帧都有深度，并查看
`artifacts/recordings/<recording>/processed/s2m2/summary.json` 中
的 `selected_frames`、有效比例和中位深度。

## 7. 创建通用事件 YAML

设置事件 ID，并复制仓库提供的通用模板：

```bash
cd /home/wfs/hug
export EVENT_ID=REPLACE_WITH_EVENT_ID
export EVENT=$ARTIFACT_ROOT/events/$EVENT_ID/workspace
export DATASET=$ARTIFACT_ROOT/events/$EVENT_ID/dataset
export MASK_PROMPT="REPLACE_WITH_ENGLISH_OBJECT_DESCRIPTION"

cp configs/events/event.example.yaml "configs/events/${EVENT_ID}.yaml"
```

编辑：

```bash
nano "configs/events/${EVENT_ID}.yaml"
```

必须修改：

1. `event.id`、`object_name` 和备注；
2. `paths.episode_dir` 和 `pose_txt`；`event_dir`、`dataset_dir` 会根据
   `event.id` 自动放到 `artifacts/events/<event-id>/`，通常不要再填写；
3. `frames.all` 及全部角色帧，并把确认生成深度的帧写入 `frames.depth`；
4. `primary_grasp`，且它必须属于 `stable_grasp_candidates` 和 `frames.depth`；
5. `pose_validation` 的 source/target；
6. `condition.reference_frame`，且它必须属于 `frames.no_hand`；
7. Mask 方法；输出目录默认位于事件 workspace，SAM 3 方法还必须填写
   `text_prompt`。需要固定自动分割行为时，可在 `mask` 下保存
   `score_threshold`、`binary_threshold` 和 `keep_largest_component`；命令行
   的同名 `--mask-*` 参数只覆盖本次运行。

例如，将当前事件验证有效的自动分割参数持久化到事件 YAML：

```yaml
mask:
  method: sam3_image
  text_prompt: "<OBJECT_DESCRIPTION_IN_ENGLISH>"
  score_threshold: 0.25
  keep_largest_component: true
```

YAML 仍然是默认配置来源。新版 `run_event_pipeline.py` 还允许在命令行中只覆盖
本次运行的 Mask 方法，不会修改 YAML，也不会改变其他 stage 的默认行为。常用覆盖值：

- `--mask-method manual`：人工多边形标注；
- `--mask-method auto`：自动使用 `sam3_video`；
- `--mask-method sam3_image`：SAM 3 逐帧自动分割；
- `--mask-method sam3_video`：SAM 3 视频目标跟踪；
- 不传或传 `--mask-method config`：完全沿用 YAML，兼容旧命令。

检查 YAML 和完整执行计划：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" --list-stages
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml"
```

第二条命令只是 plan，不执行；只有增加 `--execute` 才会运行。

## 8. 分阶段执行事件流水线

### 8.1 抽帧和 HaMeR

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --stages extract hamer \
  --execute
```

HaMeR 默认逐帧打开窗口，请框选右手后按 Enter。脚本已经在加载模型时自动
切换到 HaMeR 根目录，因此从 HUG 根目录或执行器启动都能解析 `_DATA`。

无图形界面时，可准备绝对路径的 bbox JSON，并直接调用 HaMeR：

```json
{
  "000130": [x1, y1, x2, y2],
  "000140": [x1, y1, x2, y2]
}
```

```bash
python tools/run_hamer_candidates.py "$EVENT" \
  --hamer-root "$HAMER_ROOT" \
  --camera "$LEFT_CAMERA" \
  --bbox-json /absolute/path/to/bboxes.json
```

成功后必须存在：

```text
artifacts/events/<event>/workspace/annotation_draft.json
artifacts/events/<event>/workspace/mano_candidates/summary.json
artifacts/events/<event>/workspace/mano_candidates/<primary-grasp>/prediction_raw.npz
```

人工检查每个候选的 `input_with_bbox.jpg` 和 `overlay.jpg`。HaMeR 失败时不要
继续运行 align；缺少 `prediction_raw.npz` 是 HaMeR 失败的连锁结果。

### 8.2 MANO 米制对齐、转换、Pose 候选和静态点验证

只有 8.1 成功且主抓取候选人工确认后执行：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --from-stage align \
  --to-stage validate_pose \
  --execute
```

检查 MANO 对齐目录中的 overlay、RANSAC 残差、尺度和附加旋转。静态点验证
若 YAML 的 `static_point_uv` 为 `null`，会打开窗口，请选择容易跨帧辨认的
静态背景点。该点必须在整个验证区间内保持不动，例如桌面固定边角或固定设备
上的清晰特征；不要选择手、被抓取物体或其他可能移动、遮挡的物体。

如果静态点选错，或者 `pose_validation_report.json` 已经存在但需要重新验证，
只强制重跑 `validate_pose`。下面是一组可在新终端直接使用的完整命令；将事件
ID 替换为当前 YAML 的文件名（不含 `.yaml`）：

```bash
cd /home/wfs/hug
conda activate hug
export EVENT_ID=REPLACE_WITH_EVENT_ID
export EVENT=$PWD/artifacts/events/$EVENT_ID/workspace

python tools/run_event_pipeline.py \
  "configs/events/${EVENT_ID}.yaml" \
  --stages validate_pose \
  --force \
  --execute
```

其中 `--stages validate_pose` 表示只执行这一阶段，`--force` 表示已有验证报告时
也重新执行；它不会重新运行 align、convert 或 pose。若
`static_validation_review.json` 已经存在，旧审核结论不能继续使用：重新查看本次
生成的全部投影图，并重新填写第 8.3 节的审核文件。

检查：

```text
artifacts/events/<event>/workspace/pose_validation_official_candidate/
├── source_selected_point.jpg
├── camera_to_world/*.jpg
├── world_to_camera/*.jpg
└── pose_validation_report.json
```

确认正确约定下，投影标记在所有目标帧中始终落在同一物理点。

### 8.3 填写静态 Pose 人工审核

模板已随仓库提供：

```bash
mkdir -p "$EVENT/pose_validation_official_candidate"
cp configs/reviews/static_validation_review.example.json \
  "$EVENT/pose_validation_official_candidate/static_validation_review.json"
```

编辑目标文件：

```bash
nano "$EVENT/pose_validation_official_candidate/static_validation_review.json"
```

必须填写：

- `pose_dir`：`$EVENT/poses_official_candidate` 的绝对路径；
- `source_frame`：YAML 的 `pose_validation.source_frame`；
- `reviewed_target_frames`：实际看过的所有 target frames；
- `verdict`：审核前保持 `pending`，全部通过后才改为 `pass`。

获取绝对路径：

```bash
realpath "$EVENT/poses_official_candidate"
```

不得复制旧事件的审核 JSON，也不得在未查看可视化时设置 `pass`。

### 8.4 传播抓取姿态

静态审核 verdict 为 `pass` 后执行：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --stages propagate \
  --execute
```

逐帧查看：

```text
artifacts/events/<event>/workspace/propagated_grasp_official_candidate/
  <no-hand-frame>/propagated_overlay.jpg
```

确认手腕、手指、尺度、方向和深度合理，且与未移动的目标物体对齐。

### 8.5 填写传播人工审核

```bash
cp configs/reviews/propagation_visual_review.example.json \
  "$EVENT/propagated_grasp_official_candidate/propagation_visual_review.json"

nano "$EVENT/propagated_grasp_official_candidate/propagation_visual_review.json"
```

必须填写：

- `pose_dir`：与静态审核完全相同的绝对路径；
- `source_grasp_frame`：YAML 的 `frames.primary_grasp`；
- `reviewed_frames`：所有 `frames.no_hand`，且每一帧都实际看过；
- `verdict`：审核前保持 `pending`，全部通过后才改为
  `pass_for_object_mask_stage`。

打包器会拒绝 source grasp 不一致或未覆盖全部 no-hand frames 的审核文件。

### 8.6 生成并审核目标物体 Mask

Mask 阶段支持两种控制方式：

1. **默认方式**：读取 YAML 中的 `mask.method`、`text_prompt` 和输出目录；
2. **运行时覆盖**：通过 `run_event_pipeline.py` 的 `--mask-*` 参数，在不修改
   YAML 的情况下选择人工或自动标注。

#### 8.6.1 沿用 YAML（完全兼容旧流程）

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --stages mask \
  --execute
```

YAML 支持：

- `manual`：逐帧画多边形；左键加点、右键撤销、`R` 清空、Enter 保存；
- `sam3_image`：按文本提示逐张分割；
- `sam3_video`：在事件序列中保持同一个 object ID 跟踪。

#### 8.6.2 临时切换为人工标注

无需修改 YAML：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --stages mask \
  --mask-method manual \
  --force \
  --execute
```

默认输出到：

```text
artifacts/events/<event>/workspace/object_masks_manual_candidate/
```

#### 8.6.3 自动标注：推荐的视频跟踪模式

`auto` 是 `sam3_video` 的简写：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --stages mask \
  --mask-method auto \
  --mask-prompt "$MASK_PROMPT" \
  --mask-keep-largest-component \
  --mask-fail-on-empty \
  --force \
  --execute
```

默认输出到：

```text
artifacts/events/<event>/workspace/object_masks_sam3_video_candidate/
```

视频模式默认使用 `best-track` 选择整段最稳定的目标轨迹。也可以显式选择：

```bash
--mask-selection object-id --mask-object-id 3
```

可选策略为：

```text
best-track  object-id  union  highest-score  largest
```

#### 8.6.4 自动标注：逐帧图像模式

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --stages mask \
  --mask-method sam3_image \
  --mask-prompt "$MASK_PROMPT" \
  --mask-score-threshold 0.25 \
  --mask-binary-threshold 0.50 \
  --mask-keep-largest-component \
  --force \
  --execute
```

默认输出到：

```text
artifacts/events/<event>/workspace/object_masks_sam3_candidate/
```

#### 8.6.5 常用运行时参数

| 参数 | 作用 |
|---|---|
| `--mask-method config` | 沿用 YAML，默认值 |
| `--mask-method manual` | 人工标注 |
| `--mask-method auto` | 自动使用 SAM 3 视频跟踪 |
| `--mask-method sam3_image` | SAM 3 逐帧自动分割 |
| `--mask-method sam3_video` | SAM 3 视频跟踪 |
| `--mask-prompt TEXT` | 覆盖自动标注文本提示 |
| `--mask-output-dir PATH` | 指定本次 Mask 输出目录 |
| `--mask-model-dir PATH` | 覆盖 SAM 3 模型目录 |
| `--mask-device auto/cuda/cpu` | 指定推理设备 |
| `--mask-dtype auto/bfloat16/float16/float32` | 指定推理精度 |
| `--mask-score-threshold 0..1` | 逐帧模式的候选分数阈值 |
| `--mask-binary-threshold 0..1` | 逐帧模式的 Mask 二值化阈值 |
| `--mask-keep-largest-component` | 只保留最大连通区域 |
| `--mask-fail-on-empty` | 视频模式任一帧为空时立即失败 |

命令行切换方法时，默认使用互不覆盖的目录：

```text
manual       -> object_masks_manual_candidate/
sam3_image   -> object_masks_sam3_candidate/
sam3_video   -> object_masks_sam3_video_candidate/
```

因此自动结果不会覆盖人工结果。使用 `--mask-output-dir` 时，应确保目录与其他候选
目录不同。

#### 8.6.6 先看计划，再实际执行

建议先去掉 `--execute`，确认打印出的脚本、提示词和输出目录：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --stages mask \
  --mask-method auto \
  --mask-prompt "$MASK_PROMPT"
```

确认后再增加 `--execute`。

#### 8.6.7 人工审核仍然不可跳过

无论 Mask 是人工生成还是自动生成，每个 `no_hand` frame 都必须有一个与 RGB
同尺寸的单通道 `uint8` PNG：背景为 `0`，目标为 `255`。必须逐帧查看 Mask 和
预览图，确认：

- 没有选错同类实例；
- 没有把手、桌面或背景包含进来；
- 没有漏掉目标主体；
- 视频模式没有发生 object ID 漂移；
- 目标区域深度不是大面积无效。

Mask 失败或缺失时不要进入 annotations，否则会报缺少
`object_masks*/<frame>_camera2.png`。

### 8.7 生成最终标注、打包和验收

只有以下内容全部完成后执行：

- 主抓取 MANO 已人工确认；
- 静态 Pose 审核 verdict 为 `pass`；
- 传播审核 verdict 为 `pass_for_object_mask_stage`；
- 全部 no-hand Mask 已人工确认。

使用 YAML 中的 Mask 时：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --from-stage annotations \
  --to-stage validate_dataset \
  --execute
```

如果 Mask 阶段是通过命令行切换的方法生成的，下游命令必须重复相同的
`--mask-method`，从而让 annotations 和 package 读取同一个候选目录。例如前面使用
`--mask-method auto`：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --from-stage annotations \
  --to-stage validate_dataset \
  --mask-method auto \
  --execute
```

如果 Mask 阶段还指定了 `--mask-output-dir`，下游命令也必须重复同一个绝对或相对
目录。自动 Mask 的文本提示只在执行 `mask` stage 时必需，下游打包阶段不需要重复。

检查 condition point review，确认点在目标物体内部且对应有效深度。最终输出：

```text
artifacts/events/<event>/dataset/
├── <sample>.pkl
├── samples.txt
└── dataset_validation_pretty/
    ├── dataset_validation_pretty_report.json
    ├── <sample>_input224.png
    ├── <sample>_review.png
    ├── <sample>_hand_zoom.png
    └── all_samples_contact_sheet.png
```

只有 JSON 验收通过，并且人工看过 contact sheet 与手部局部图后，才能使用
这些 `.pkl`。

### 8.8 在浏览器查看 Dataset 验收图

不训练模型也可以先通过本地网页查看 contact sheet 和每个样本的审核图：

```bash
cd "$DATASET/dataset_validation_pretty"
python -m http.server 8000 --bind 127.0.0.1
```

保持该终端运行，在同一台电脑的浏览器打开：

```text
http://127.0.0.1:8000/
```

可直接点击 `all_samples_contact_sheet.png`，或打开具体的
`<sample>_review.png`、`<sample>_hand_zoom.png`。看完按 `Ctrl+C` 关闭静态服务器，
再回到仓库根目录：

```bash
cd /home/wfs/hug
```

## 9. Dataset 通过后的训练链验证

本节用于验证新生成的 HUG Dataset 是否能够被当前训练器正常读取、前向传播、
反向传播并保存 checkpoint。它不属于 `run_event_pipeline.py` 的事件处理 stage，
而是 Dataset 验收通过后的独立步骤。

当前训练入口为 `src/train.py`，但必须以 Python 模块形式启动：

```text
正确：python -m src.train
错误：python src/train.py
```

原因是 `src/train.py` 使用包内相对导入。当前实现是单 GPU flow-matching 训练器，
训练 PointNeXt、RGB-PC fusion 和 flow transformer，同时保持 DINOv2 与 MANO
冻结。训练器不支持 DDP、EMA 或 MuJoCo 验证。

### 9.1 训练前提和通用变量

继续使用第 7 节设置的 `EVENT_ID`。如果打开了新终端，重新设置：

```bash
cd /home/wfs/hug
conda activate hug

export EVENT_ID=REPLACE_WITH_EVENT_ID
export TRAIN_DATASET="$PWD/artifacts/events/${EVENT_ID}/dataset"

test -f "$TRAIN_DATASET/samples.txt"
test -f "$TRAIN_DATASET/dataset_validation_pretty/dataset_validation_pretty_report.json"

export SAMPLE_COUNT=$(awk 'NF {count++} END {print count+0}' \
  "$TRAIN_DATASET/samples.txt")
export BATCH_SIZE=$(( SAMPLE_COUNT < 4 ? SAMPLE_COUNT : 4 ))

test "$SAMPLE_COUNT" -gt 0
find "$TRAIN_DATASET" -maxdepth 1 -name '*.pkl' -type f | sort
printf 'event=%s samples=%s batch_size=%s\n' \
  "$EVENT_ID" "$SAMPLE_COUNT" "$BATCH_SIZE"
```

训练 DataLoader 使用 `drop_last=True`，因此 `batch_size` 不能大于样本数。这里将
batch size 自动限制为 `min(样本数, 4)`。正式训练不应把同一事件同时作为训练集和
泛化验证集；下面的 smoke/overfit 配置复用同一 Dataset，只用于连通性和小样本记忆
测试。

### 9.2 创建 20 步 smoke 配置

smoke 训练只检查训练链是否连通，不用于判断模型是否收敛。复制通用模板，并替换
事件 ID 和自动计算的 batch size：

```bash
cp configs/train_event_smoke.example.yaml \
  "configs/train_${EVENT_ID}_smoke.yaml"

sed -i \
  -e "s/REPLACE_EVENT_ID/${EVENT_ID}/g" \
  -e "s/REPLACE_BATCH_SIZE/${BATCH_SIZE}/g" \
  "configs/train_${EVENT_ID}_smoke.yaml"
```

生成后的关键配置应等价于：

```yaml
trainer:
  output_dir: outputs/<event-id>_smoke

  data:
    train_dataset_path: artifacts/events/<event-id>/dataset
    val_dataset_path: artifacts/events/<event-id>/dataset
    train_samples_filename: samples.txt
    val_samples_filename: samples.txt
    num_workers: 0

  train:
    batch_size: <min(sample-count,4)>
    steps: 20
    warmup_steps: 5
    log_every: 1
    val_every: 10
    checkpoint_every: 20
    keep_last: true
```

确认模板占位符已全部替换，并检查配置：

```bash
! grep -n 'REPLACE_' "configs/train_${EVENT_ID}_smoke.yaml"
grep -nE \
  "output_dir|train_dataset_path|val_dataset_path|batch_size|steps|warmup_steps|checkpoint_every" \
  "configs/train_${EVENT_ID}_smoke.yaml"
```

说明：该命令也会匹配模型字段 `sampling_steps`，这是正常现象；真正的训练步数位于
`trainer.train.steps`。

### 9.3 执行并验收 smoke 训练

运行：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.train \
  --config-path "configs/train_${EVENT_ID}_smoke.yaml"
```

smoke 训练的通过标准是：

1. CUDA 设备和模型权重成功加载；
2. 20 个 step 均完成，无异常退出、NaN 或 Inf；
3. step 10 和 step 20 能完成验证；
4. 能保存 step checkpoint 和 `last.pt`；
5. 输出目录中保留实际使用的 `config.yaml`。

检查：

```bash
find "outputs/${EVENT_ID}_smoke" \
  -maxdepth 3 -type f | sort

test -f "outputs/${EVENT_ID}_smoke/checkpoints/last.pt" \
  && echo "SMOKE PASS" \
  || echo "SMOKE FAILED"
```

对 20 步配置，正常输出至少包括：

```text
outputs/<event>_smoke/
├── config.yaml
└── checkpoints/
    ├── step_0000020.pt
    └── last.pt
```

`loss` 在少量 step 中允许波动。smoke 的目标是检查训练链，而不是要求损失单调
下降。只有训练完整结束、数值有限且两个 checkpoint 都存在，才判定 smoke 通过。

运行中可能看到下面的 PyTorch 警告：

```text
Mismatch dtype between input and weight ... Cannot dispatch to fused implementation
```

该信息表示 BF16 输入与部分 FP32 权重无法使用融合 LayerNorm/RMSNorm 内核，通常只
影响性能优化。只要训练继续、损失有限且 checkpoint 正常保存，就不属于 smoke 失败。

### 9.4 创建 3000 步 overfit 配置

smoke 通过后，复制通用 overfit 模板：

```bash
cp configs/train_event_overfit.example.yaml \
  "configs/train_${EVENT_ID}_overfit.yaml"

sed -i \
  -e "s/REPLACE_EVENT_ID/${EVENT_ID}/g" \
  -e "s/REPLACE_BATCH_SIZE/${BATCH_SIZE}/g" \
  "configs/train_${EVENT_ID}_overfit.yaml"
```

生成后的关键配置应等价于：

```yaml
trainer:
  output_dir: outputs/<event-id>_overfit

  data:
    train_dataset_path: artifacts/events/<event-id>/dataset
    val_dataset_path: artifacts/events/<event-id>/dataset
    train_samples_filename: samples.txt
    val_samples_filename: samples.txt
    num_workers: 0

  model:
    dropout: 0.0

  train:
    batch_size: <min(sample-count,4)>
    steps: 3000
    lr: 1.0e-4
    pointnext_lr: 4.0e-4
    weight_decay: 0.0
    warmup_steps: 100
    precision: bf16
    log_every: 20
    val_every: 100
    val_batches: 1
    checkpoint_every: 500
    keep_last: true
```

检查配置：

```bash
! grep -n 'REPLACE_' "configs/train_${EVENT_ID}_overfit.yaml"
grep -nE \
  "output_dir|train_dataset_path|val_dataset_path|batch_size|steps|warmup_steps|checkpoint_every" \
  "configs/train_${EVENT_ID}_overfit.yaml"
```

训练集和验证集在这个实验中故意指向同一批样本。该设置只用于判断模型能否记住这批
小样本，不可用于报告泛化性能。

### 9.5 执行和检查 overfit 训练

运行：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.train \
  --config-path "configs/train_${EVENT_ID}_overfit.yaml"
```

训练器会按照 `checkpoint_every: 500` 保存：

```text
outputs/<event>_overfit/
├── config.yaml
└── checkpoints/
    ├── step_0000500.pt
    ├── step_0001000.pt
    ├── step_0001500.pt
    ├── step_0002000.pt
    ├── step_0002500.pt
    ├── step_0003000.pt
    └── last.pt
```

检查：

```bash
find "outputs/${EVENT_ID}_overfit" \
  -maxdepth 3 -type f | sort

test -f "outputs/${EVENT_ID}_overfit/checkpoints/last.pt" \
  && echo "OVERFIT CHECKPOINT READY" \
  || echo "OVERFIT CHECKPOINT MISSING"
```

过拟合验收除检查最终 loss 外，还应使用 `last.pt` 运行推理并查看预测可视化，确认
预测手整体位于目标物体附近，手掌方向、尺度和手指姿态没有明显翻转或大尺度错位。
3000 步完成并不自动等于过拟合通过，最终结论仍需结合预测可视化人工填写。

## 10. 推理并在浏览器查看抓取效果

先记住三条规则：

1. `src.inference` 读取 `$CHECKPOINT`，并生成 `dataset/grasp_pred/*.pkl`；
2. `src.visualize_predictions` **不读取 checkpoint**，只读取已经生成的
   `grasp_pred/*.pkl`；
3. 每次修改 `$CHECKPOINT` 后，都必须重新执行 10.1 的推理命令，再打开网页。

推理和浏览器可视化都必须在仓库根目录、`hug` Conda 环境中运行：

```bash
cd /home/wfs/hug
conda activate hug

export EVENT_ID=REPLACE_WITH_EVENT_ID
export TRAIN_DATASET="$PWD/artifacts/events/${EVENT_ID}/dataset"

test -f "$TRAIN_DATASET/samples.txt"

export SAMPLE_COUNT=$(awk 'NF {count++} END {print count+0}' \
  "$TRAIN_DATASET/samples.txt")
export BATCH_SIZE=$(( SAMPLE_COUNT < 4 ? SAMPLE_COUNT : 4 ))

test "$BATCH_SIZE" -gt 0
```

要查看模型效果，默认使用 overfit 或正式训练 checkpoint，并先检查文件确实存在：

```bash
export CHECKPOINT="$PWD/outputs/${EVENT_ID}_overfit/checkpoints/last.pt"

if test -f "$CHECKPOINT"; then
  echo "使用 checkpoint: $CHECKPOINT"
else
  echo "错误：overfit checkpoint 不存在，请先完成第 9.4～9.5 节"
fi

test -f "$CHECKPOINT"
```

如只想验证程序能否运行，可以临时改用 smoke：

```bash
export CHECKPOINT="$PWD/outputs/${EVENT_ID}_smoke/checkpoints/last.pt"
test -f "$CHECKPOINT"
```

20 步 smoke 模型没有实际预测质量，不能用它判断抓取效果。

### 10.1 批量推理生成 `grasp_pred`

当前训练器不生成 EMA 权重，因此使用 `--no-use-ema`：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.inference \
  --checkpoint-path "$CHECKPOINT" \
  --dataset-path "$TRAIN_DATASET" \
  --sample-name "$TRAIN_DATASET/samples.txt" \
  --batch-size "$BATCH_SIZE" \
  --no-use-ema
```

检查终端打印的配置：正常效果验证应显示 `<event-id>_overfit` 和
`steps: 3000`（或正式训练对应的输出目录和步数），不能显示 `_smoke`、`steps: 20`。
该命令会用当前 checkpoint 的结果覆盖同名旧预测。

推理结果写入 Dataset 内部，不会与输入 PKL 混在一起：

```text
artifacts/events/<event-id>/dataset/grasp_pred/<sample>.pkl
```

检查预测数量：

```bash
export PRED_COUNT=$(find "$TRAIN_DATASET/grasp_pred" \
  -maxdepth 1 -name '*.pkl' -type f | wc -l)

printf 'dataset samples=%s predictions=%s\n' "$SAMPLE_COUNT" "$PRED_COUNT"
test "$PRED_COUNT" -eq "$SAMPLE_COUNT"
find "$TRAIN_DATASET/grasp_pred" -maxdepth 1 -name '*.pkl' -type f | sort
```

若显存不足，将 `--batch-size 4` 改为 `2` 或 `1`。若只想测试一个样本，先从
`samples.txt` 取一个 stem：

```bash
export SAMPLE_NAME=$(awk 'NF {print; exit}' "$TRAIN_DATASET/samples.txt")

PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.inference \
  --checkpoint-path "$CHECKPOINT" \
  --dataset-path "$TRAIN_DATASET" \
  --sample-name "$SAMPLE_NAME" \
  --batch-size 1 \
  --no-use-ema
```

### 10.2 启动预测结果的 3D 网页

该查看器只显示模型预测，不再在预测缺失时静默退回输入数据。先执行硬检查：

```bash
test -d "$TRAIN_DATASET/grasp_pred"
test "$(find "$TRAIN_DATASET/grasp_pred" -maxdepth 1 -name '*.pkl' -type f | wc -l)" \
  -eq "$SAMPLE_COUNT"
```

检查通过后运行：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.visualize_predictions \
  --dataset-path "$TRAIN_DATASET" \
  --sample-name "$TRAIN_DATASET/samples.txt" \
  --port 8080
```

保持终端运行，在同一台电脑的浏览器打开：

```text
http://127.0.0.1:8080
```

页面中可以切换样本、查看 RGB、深度点云、预测 MANO 手网格、关键点、骨架和
condition point。浏览结束后在服务器终端按 `Ctrl+C`；程序会正常打印服务器已停止，
不会再输出 `KeyboardInterrupt` traceback。

### 10.3 启动可点击目标点的交互推理网页

该模式不要求预先运行批量推理。启动后在侧栏 RGB 图像中点击目标点，程序会即时
运行模型并更新 3D 抓取结果：

```bash
PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.app \
  --checkpoint-path "$CHECKPOINT" \
  --dataset-path "$TRAIN_DATASET" \
  --sample-name "$TRAIN_DATASET/samples.txt" \
  --port 8080 \
  --no-use-ema \
  --save-pred
```

浏览器仍打开：

```text
http://127.0.0.1:8080
```

`--save-pred` 会把每次点击的预测保存到 `dataset/grasp_pred/`，之后可用 10.2 节
重新查看。`src.app` 与 `src.visualize_predictions` 不能同时占用同一个端口；切换模式
前先按 `Ctrl+C` 关闭前一个服务器，或给其中一个指定其他端口。

### 10.4 从另一台电脑访问

如果代码运行在远程工作站，不要直接暴露服务端口。先在本地电脑建立 SSH 转发：

```bash
ssh -L 8080:127.0.0.1:8080 USER@REMOTE_HOST
```

然后在远程工作站启动 10.2 或 10.3 的命令，并在本地浏览器访问
`http://127.0.0.1:8080`。静态验收图使用 8000 端口时，按同样方法转发 8000。

## 11. 断点续跑和常见错误

执行器根据主要输出是否存在自动跳过阶段。查看计划：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml"
```

重跑支持 overwrite 的阶段：

```bash
python tools/run_event_pipeline.py "configs/events/${EVENT_ID}.yaml" \
  --from-stage mask \
  --force \
  --execute
```

常见问题：

- `ModuleNotFoundError: tools._common`：当前仓库不完整；应确认
  `tools/_common.py` 和 `tools/event_config.py` 存在。
- `FileNotFoundError: ./_DATA/...`：HaMeR 数据目录不完整；确认
  `$HAMER_ROOT/_DATA/data/mano_mean_params.npz` 存在。当前脚本会自动切换工作
  目录，不需要手工 `cd`。
- 缺少 `prediction_raw.npz`：HaMeR 没成功，不能执行 align。
- 缺少 `static_validation_review.json`：复制仓库模板并完成人工审核。
- 静态 review 的 `pose_dir` 不一致：必须写实际候选 Pose 目录的绝对路径。
- 缺少 `propagation_visual_review.json`：传播结果尚未完成人工审核。
- 缺少 Mask PNG：先运行并审核 mask，不能直接跳到 annotations。
- 自动 Mask 报“需要文本提示”：在 YAML 填写 `mask.text_prompt`，或执行 mask stage
  时传 `--mask-prompt`。
- 自动 Mask 已生成但 annotations 找不到：下游命令没有重复相同的
  `--mask-method` 或 `--mask-output-dir`。
- `--mask-selection object-id` 报错：还需要同时传 `--mask-object-id <整数>`。
- 不带 `--execute`：只打印计划，不会生成任何数据。
- `ImportError: attempted relative import with no known parent package`：训练入口错误；
  使用 `python -m src.train`，不要使用 `python src/train.py`。
- smoke 训练没有 batch：检查 `batch_size` 是否大于样本数；训练 DataLoader 使用
  `drop_last=True`。
- `src.visualize_predictions` 启动后没有样本：先确认
  `$TRAIN_DATASET/grasp_pred/` 中已有批量推理结果，并检查传入的 `samples.txt` 中 stem
  与预测文件名一致。
- 网页仍显示旧模型效果：只修改 `CHECKPOINT` 不会更新预测；重新执行 10.1，覆盖
  `grasp_pred/*.pkl` 后重启网页。推理日志必须显示期望的训练目录和 step 数。
- `Address already in use`：8000 或 8080 端口已被占用；关闭旧服务器，或改用
  `--port 8081`。静态服务器可改为 `python -m http.server 8001`。
- 浏览器打不开本地网址：保持服务器终端运行，先在服务器本机使用
  `http://127.0.0.1:<端口>`；远程工作站需要按 10.4 节建立 SSH 端口转发。
- 推理 checkpoint 报缺少 EMA：当前训练器不保存 EMA，推理和交互应用传
  `--no-use-ema`。

不要通过创建空报告、空 `samples.txt` 或复制其他事件的审核文件绕过检查。

## 12. 最终检查清单

生成和使用 `.pkl` 前确认：

- VIO `result.json` 为 success、Pose 数量一致、无轨迹违规；
- 原始导出不是 `rgb_calib_only`，每帧都有 camera2/3 Pose；
- 双目校正视频极线水平、视差方向正确；
- 所有 `frames.depth` 都有对齐的 `uint16` 毫米深度，且覆盖 no-hand、主抓取帧
  和静态验证源帧；
- HaMeR 主抓取候选和 MANO 米制对齐已人工确认；
- 静态 Pose 审核为 `pass`；
- 传播审核覆盖全部 no-hand frames；
- 每张 Mask 只包含目标物体且值为 0/255；
- condition point 位于目标物体内部且深度有效；
- `samples.txt` 中每个 `.pkl` 均通过数值、几何和人工可视化验收；
- smoke 训练完整结束，并生成 step checkpoint 和 `last.pt`；
- 需要开展小样本记忆测试时，overfit 配置的数据路径、batch size、step 和输出目录
  已逐项核对；
- overfit 结论只能在 checkpoint 推理和预测可视化人工检查后填写；
- 批量推理已生成 `dataset/grasp_pred/*.pkl`；
- 浏览器能打开 `http://127.0.0.1:8080`，预测手网格、点云、目标点和图像对应一致。

`.pkl` 使用 Python pickle，只加载由可信流水线生成的文件。
