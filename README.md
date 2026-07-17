# DAS-Ego → HUG Pipeline

![HUG overview](assets/img/teaser.webp)

> 上图为仓库中保留的 HUG 总体示意图；本项目重点补充 DAS-Ego 数据构建与质量审核链。

把 DAS-Ego 第一视角双目抓取录制转换为 HUG 可训练样本，并提供训练、推理和可视化入口。

当前仓库已完成一次端到端鼠标抓取验证，同时将事件相关参数从通用代码中移除，可继续处理笔记本、杯子等新物体。

```text
MCAP
→ RGB/标定/Pose 导出
→ 双目校正
→ S2M2 深度
→ 参数化事件提取
→ HaMeR 候选
→ RGB-D 米制 MANO
→ 相机 Pose 验证
→ 抓取姿态传播
→ Object Mask
→ condition point
→ HUG pkl
→ Dataset 验收
→ 训练/推理/可视化
```

## 项目状态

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
推理与可视化               pass
ready_for_training         true
production_ready           false
```

`ready_for_training=true` 只表示代码链和数据格式已打通。当前示例规模不足以证明模型泛化能力。

## 代码结构

```text
.
├── src/                         # HUG 模型、Dataset、训练、推理、可视化
│   ├── dataloader/
│   ├── models/
│   ├── utils/
│   └── cli.py                   # 安装后的命令行入口
├── tools/                       # DAS-Ego → HUG 数据流水线工具
│   ├── _common.py               # 轻量公共 I/O、帧号和路径函数
│   ├── event_config.py          # 事件 YAML 解析与校验
│   └── run_event_pipeline.py    # 配置驱动的流水线计划/执行器
├── configs/
│   ├── events/                  # 事件配置示例
│   └── examples/                # 鼠标训练示例
├── tests/                       # 不依赖模型权重的基础测试
├── docs/                        # 详细流程、代码地图和开发说明
├── assets/                      # 小型公开资源
├── environment.yaml
└── pyproject.toml
```

每个文件的职责见 [`docs/codebase_guide.md`](docs/codebase_guide.md)。

## 环境安装

建议继续使用已验证的 Conda 环境：

```bash
conda env create -f environment.yaml
conda activate hug
python -m pip install -e .
```

已验证环境：

```text
Ubuntu 22.04
Python 3.10.6
PyTorch 2.9.1
CUDA 12.8
NumPy 2.2.6
```

SAM 3、HaMeR、S2M2、MANO 和对应权重需要按各自许可证单独安装，不随仓库上传。

## 快速开始：配置驱动的新事件

复制一个事件配置：

```bash
cp configs/events/event_001_notebook.example.yaml \
   configs/events/event_001_notebook.yaml
```

先修改：

```text
paths.episode_dir
paths.pose_txt
frames.*
pose_validation.static_point_uv
mask.method / mask.text_prompt
```

只打印完整执行计划，不运行：

```bash
python tools/run_event_pipeline.py \
  configs/events/event_001_notebook.yaml
```

查看阶段：

```bash
python tools/run_event_pipeline.py \
  configs/events/event_001_notebook.yaml \
  --list-stages
```

执行指定阶段：

```bash
python tools/run_event_pipeline.py \
  configs/events/event_001_notebook.yaml \
  --stages extract hamer \
  --execute
```

从某一步执行到某一步：

```bash
python tools/run_event_pipeline.py \
  configs/events/event_001_notebook.yaml \
  --from-stage align \
  --to-stage mask \
  --execute
```

已存在的输出默认跳过；使用 `--force` 强制重跑。

> 流水线不会自动把人工审核标记为通过。HaMeR、静态 Pose、传播结果和 Mask 仍必须人工查看。

## 主要流水线工具

| 阶段 | 工具 |
|---|---|
| MCAP 导出 | `tools/das_ego_record_episode.py` |
| 双目校正 | `tools/das_ego_rectify_stereo_matlab_equiv.py` |
| S2M2 深度 | `tools/das_ego_s2m2_depth.py` |
| 事件提取 | `tools/extract_event_frames.py` |
| HaMeR 候选 | `tools/run_hamer_candidates.py` |
| MANO 米制对齐 | `tools/align_mano_multijoint_depth.py` |
| MANO schema 转换 | `tools/convert_metric_fit_for_hug.py` |
| camera2 Pose | `tools/build_official_camera2_pose_candidates.py` |
| Pose 静态点验证 | `tools/validate_pose_propagation.py` |
| 抓取传播 | `tools/propagate_grasp_to_nohand.py` |
| 人工 Mask | `tools/annotate_object_masks.py` |
| SAM 3 图像 Mask | `tools/annotate_object_masks_sam3.py` |
| SAM 3 视频 Mask | `tools/annotate_object_masks_sam3_video.py` |
| condition point | `tools/build_final_annotations.py` |
| HUG 打包 | `tools/das_ego_to_hug.py` |
| Dataset 验收 | `tools/validate_hug_dataset_visuals.py` |

所有工具仍支持原来的直接脚本方式：

```bash
python tools/extract_event_frames.py --help
```

也支持模块方式：

```bash
python -m tools.extract_event_frames --help
```

## Object Mask

下游统一要求：

```text
单通道 PNG
uint8
背景=0
目标物体=255
尺寸与事件 RGB 一致
文件名=<frame>_camera<camera>.png
```

### 人工标注

```bash
python tools/annotate_object_masks.py \
  event_samples/event_001_notebook
```

省略 `--frames` 时自动读取：

```text
annotation_draft.json → roles.no_hand_frames
```

### SAM 3 图像模式

```bash
python tools/annotate_object_masks_sam3.py \
  event_samples/event_001_notebook \
  --model-dir local_models/sam3 \
  --text-prompt "brown spiral notebook"
```

### SAM 3 视频模式

```bash
python tools/annotate_object_masks_sam3_video.py \
  event_samples/event_001_notebook \
  --model-dir local_models/sam3 \
  --text-prompt "brown spiral notebook" \
  --output-dir \
    event_samples/event_001_notebook/object_masks_sam3_video_candidate
```

视频模式会保持目标轨迹并输出预览视频，但正式 HUG 数据仍应使用与 Depth、Pose 同步的事件 RGB 序列。

## 训练

默认配置：

```bash
python -m src.train \
  --config-path configs/train.yaml
```

安装项目后也可以：

```bash
hug-train --config-path configs/train.yaml
```

鼠标冒烟测试：

```bash
python -m src.train \
  --config-path configs/examples/train_event_000_mouse_smoke.yaml
```

鼠标 3000 步过拟合：

```bash
python -m src.train \
  --config-path configs/examples/train_event_000_mouse_overfit.yaml
```

## 推理

```bash
python -m src.inference \
  --checkpoint-path outputs/event_000_mouse_overfit/checkpoints/last.pt \
  --dataset-path data/das_hug/event_000_mouse \
  --batch-size 4 \
  --no-use-ema
```

当前 `src/inference.py` 已包含 `pcl_rgb` 传递修复。

## 可视化

```bash
python -m src.visualize_predictions \
  --dataset-path data/das_hug/event_000_mouse
```

或者：

```bash
python -m src.app --help
```

## 开发检查

```bash
make check
```

等价于：

```bash
python -m compileall src tools tests
pytest -q
python tools/check_project.py
```

提交前清理缓存：

```bash
find . -type d -name __pycache__ -prune -exec rm -rf {} +
find . -type f -name '*.pyc' -delete
```

## 数据和权重

仓库不包含：

```text
原始 MCAP / MP4
processed / event_samples
HUG pkl
SAM 3 / HaMeR / S2M2 权重
MANO 模型文件
训练 checkpoint
```

详见 [`.gitignore`](.gitignore) 和 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 详细文档

- [`docs/pipeline_reference.md`](docs/pipeline_reference.md)：原始完整流程参考
- [`docs/case_study_mouse.md`](docs/case_study_mouse.md)：鼠标事件验证记录
- [`docs/codebase_guide.md`](docs/codebase_guide.md)：文件职责和依赖关系
- [`docs/configuration.md`](docs/configuration.md)：事件 YAML 配置
- [`docs/development.md`](docs/development.md)：开发和测试规范
- [`docs/review_gates.md`](docs/review_gates.md)：人工审核 JSON 和通过条件
- [`docs/migration_v0.2.md`](docs/migration_v0.2.md)：把整理版同步到现有 Git 仓库
- [`ORGANIZATION_REPORT.md`](ORGANIZATION_REPORT.md)：本轮代码整理和验证报告

## License

项目代码许可证见 [`LICENSE`](LICENSE)。第三方项目和模型仍受各自许可证约束。
