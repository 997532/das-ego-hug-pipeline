# 代码地图

本文档说明仓库中每个模块的职责、输入输出和依赖边界。

## 设计原则

1. `src/` 负责模型、Dataset、训练、推理和可视化。
2. `tools/` 负责 DAS-Ego 数据构建和质量审核。
3. 事件名称、帧号和路径放在 `configs/events/*.yaml`，不写进通用代码。
4. 大型第三方模型和权重不进入仓库。
5. 人工审核结果必须保留为 JSON，流水线不能自行伪造 `pass`。

## Python 包名

仓库中的物理目录是 `src/`。`pyproject.toml` 将它映射为安装后的 Python 包 `hug`：

```text
源码运行：python -m src.train
安装后运行：hug-train 或 python -m hug.train
```

这种方式保留了现有命令兼容性，同时允许通过 `pip install -e .` 使用正式包名。

## `src/`

### 顶层入口

| 文件 | 职责 |
|---|---|
| `src/train.py` | 读取 OmegaConf 配置，构建 Dataset、模型和优化器，执行训练与验证 |
| `src/inference.py` | 加载 checkpoint，对 HUG 数据集采样抓取结果并写出预测 pkl |
| `src/prepare_inputs.py` | 把单组 RGB、Depth 和相机内参整理成模型输入 pkl |
| `src/app.py` | 基于 Viser 的交互式推理应用 |
| `src/visualize_predictions.py` | 展示已有预测、点云、MANO 网格和 condition point |
| `src/cli.py` | 安装项目后的 console-script 包装器 |

### `src/dataloader/`

| 文件 | 职责 |
|---|---|
| `data_classes.py` | `GraspData`、`CameraIntrinsics`、`Grasp` 数据结构 |
| `grasp_dataset.py` | 读取 HUG pkl、构造 RGB/点云/MANO 训练张量 |

### `src/models/`

| 文件 | 职责 |
|---|---|
| `grasp_model.py` | 总体 HUG 抓取生成模型 |
| `encoders.py` | DINOv2 RGB 编码器和 PointNeXt 点云编码器 |
| `fusion.py` | RGB patch、点云与条件点融合 |
| `grasp_flow.py` | Flow Matching 抓取生成头 |
| `pointnext.py` | PointNeXt 主干实现 |
| `transformer.py` | Transformer、交叉注意力和 AdaLN 模块 |
| `mano.py` | MANO 前向、姿态转换、二维投影和输出结构 |

### `src/utils/`

| 文件 | 职责 |
|---|---|
| `data_keys.py` | 小型资产文件路径常量 |
| `pcl_utils.py` | 深度反投影、点云采样和像素到三维点转换 |
| `transform_utils.py` | 6D 旋转表示转换 |
| `compute_norm_stats.py` | 计算 MANO 训练归一化统计量 |
| `visualization_utils.py` | OpenCV/Plotly 可视化 |
| `viser_utils.py` | Viser 场景对象和交互组件 |

## `tools/`

### 公共基础

| 文件 | 职责 |
|---|---|
| `_common.py` | JSON、SHA-256、帧号、RGB 路径等轻量公共函数 |
| `_geometry.py` | 共享的三维点投影函数 |
| `_sam3_common.py` | SAM 3 图像/视频共用的设备和连通域函数 |
| `event_config.py` | 读取并验证事件 YAML |
| `run_event_pipeline.py` | 生成或执行阶段化流水线命令 |

### 原始数据与 RGB-D

| 文件 | 职责 |
|---|---|
| `das_ego_record_episode.py` | 从 MCAP 导出视频流、标定、Pose 和帧记录 |
| `inspect_das_ego_pose_official.py` | 审计 MCAP 中官方 Pose 语义和时间同步 |
| `das_ego_rectify_stereo_matlab_equiv.py` | 双目鱼眼校正、共同内参、校正后 Pose |
| `das_ego_s2m2_depth.py` | 调用 S2M2 生成与 camera2 对齐的深度 |

### 事件和手部

| 文件 | 职责 |
|---|---|
| `extract_event_frames.py` | 按配置提取事件所需 RGB、Depth、Pose、Calib |
| `run_hamer_candidates.py` | 在抓取候选帧运行 HaMeR |
| `align_mano_multijoint_depth.py` | 用多关节 RGB-D 对应恢复米制 MANO |
| `convert_metric_fit_for_hug.py` | 把拟合结果转换为 HUG 所需轴角 schema |

### Pose 和标签传播

| 文件 | 职责 |
|---|---|
| `build_official_camera2_pose_candidates.py` | 按时间戳生成 camera2 Pose 文件 |
| `validate_pose_propagation.py` | 用静态 RGB-D 点比较 Pose 方向和跨帧一致性 |
| `propagate_grasp_to_nohand.py` | 将抓取帧 MANO 传播到无手输入帧 |

### 目标分割

| 文件 | 职责 |
|---|---|
| `annotate_object_masks.py` | 人工多边形二值 Mask |
| `annotate_object_masks_sam3.py` | SAM 3 文本提示逐帧分割 |
| `annotate_object_masks_sam3_video.py` | SAM 3 视频轨迹分割和跨帧目标保持 |

### HUG 打包与验收

| 文件 | 职责 |
|---|---|
| `build_final_annotations.py` | 选择 condition point，生成最终 annotation |
| `das_ego_to_hug.py` | 裁剪、更新内参并写 HUG pkl |
| `validate_hug_dataset_visuals.py` | 检查 Dataset、投影、点云和标签 |

## 关键数据边界

```text
processed episode
  └── event_samples/<event>
        ├── annotation_draft.json
        ├── rgb / depth / calib / pose
        ├── mano_candidates
        ├── pose_validation_*
        ├── propagated_grasp_*
        ├── object_masks_*
        └── final_annotations.json
              ↓
        data/das_hug/<event>/*.pkl
              ↓
        src/dataloader/grasp_dataset.py
              ↓
        train / inference / visualization
```

## 不建议继续扩大单文件的区域

以下脚本较长，但目前仍是清晰的独立算法阶段，不应仅为了缩短行数而盲目拆分：

- `das_ego_rectify_stereo_matlab_equiv.py`
- `annotate_object_masks_sam3_video.py`
- `align_mano_multijoint_depth.py`
- `das_ego_record_episode.py`

后续只有在出现多种后端、独立单元测试需求或函数被其他模块复用时，再拆成库模块。
