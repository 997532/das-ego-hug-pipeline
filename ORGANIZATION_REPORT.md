# 代码整理报告（v0.2.0）

## 整理目标

本轮只做工程化整理和确定性修复，不改 HUG 模型结构、训练损失、Flow Matching、PointNeXt、MANO 数学逻辑、RGB-D 对齐算法和 Pose 变换公式。

## 主要结果

### 1. 文档去重和分层

- 根目录只保留一个正式 `README.md`。
- 旧鼠标 README 移至 `docs/case_study_mouse.md`。
- 完整历史流程移至 `docs/pipeline_reference.md`。
- 新增代码地图、配置说明、开发说明和人工审核说明。
- 删除未引用的 8 MB `hug_demo.gif`，保留并展示体积更小的 `teaser.webp`。

### 2. 通用事件配置

新增：

```text
configs/events/event_000_mouse.example.yaml
configs/events/event_001_notebook.example.yaml
tools/event_config.py
tools/run_event_pipeline.py
```

帧号、物体名、路径、Mask 方法和静态验证点全部进入 YAML，不再需要修改 Python 源码。

### 3. 公共函数整理

新增：

```text
tools/_common.py
tools/_geometry.py
tools/_sam3_common.py
```

合并了多份重复实现：

- 帧号标准化；
- `annotation_draft.json` 角色帧读取；
- RGB 文件定位；
- JSON 读取和原子写入；
- SHA-256；
- 三维点投影；
- SAM 3 最大连通域；
- SAM 3 device 解析。

历史命令仍可继续使用：

```bash
python tools/<script>.py
```

同时支持：

```bash
python -m tools.<script>
```

### 4. 确定性 Bug 修复

修复 `annotate_object_masks_sam3.py` 在省略 `--frames` 时的错误：

```text
原问题：最终报告和完成提示仍访问 args.frames；args.frames=None 时会报错。
修复后：统一使用从 annotation_draft.json 解析后的 frames。
```

Mask 报告改为原子写入，减少中断时产生半截 JSON 的风险。

SAM 3 依赖改为执行阶段再导入，使 `--help` 在未安装支持 SAM 3 的 Transformers 时也能正常显示。

### 5. 安装和命令行

`pyproject.toml` 已更新为 v0.2.0，并新增：

```text
hug-train
hug-infer
hug-prepare-inputs
hug-visualize
hug-app
hug-compute-norm-stats
```

原有命令仍保留：

```bash
python -m src.train
python -m src.inference
python -m src.visualize_predictions
```

### 6. 安全和质量检查

新增：

```text
tools/check_project.py
tests/
.github/workflows/ci.yml
```

检查内容包括：

- Python 语法；
- 必要文件；
- 私人绝对路径；
- Token；
- 通用代码中的鼠标帧默认值；
- 大文件、权重、MCAP 和数据 pkl；
- 事件 YAML 合法性。

## 当前验证结果

```text
Python compileall        pass
pytest                   13 passed
project checks           pass
editable installation    pass
wheel build/install        pass
直接脚本 --help           pass
模块方式 --help           pass
事件配置计划生成          pass
```

## 未修改的核心算法区域

以下区域保持原实现：

```text
src/dataloader/
src/models/
src/train.py
src/inference.py
src/app.py
src/prepare_inputs.py
src/visualize_predictions.py
src/utils/ 中的模型与可视化算法
```

部分数据工具只调整了公共函数导入，没有改变算法步骤：

```text
align_mano_multijoint_depth.py
propagate_grasp_to_nohand.py
validate_pose_propagation.py
run_hamer_candidates.py
annotate_object_masks_sam3_video.py
```

## 仍需真实数据验证的内容

本环境不包含用户本机的 DAS-Ego 录制、SAM 3 权重、HaMeR 权重、S2M2 和 MANO 资产，因此以下阶段需要在原 `hug` Conda 环境中复测：

```text
MCAP 导出
双目校正
S2M2 深度
HaMeR 推理
MANO 米制对齐
SAM 3 图像/视频推理
真实 HUG pkl 打包
训练和推理
```

推荐首先使用笔记本事件做完整回归测试。
