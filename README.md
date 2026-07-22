# DAS-Ego → HUG

将 DAS-Ego 第一视角双目抓取录制转换为 HUG 可训练 `.pkl`，并完成小样本训练、
批量推理和浏览器 3D 可视化。

> 研究项目，目前只支持右手和单 GPU。仓库不包含原始 MCAP、生成数据、训练输出，
> 也不分发 MANO、SAM 3、HaMeR、S2M2 或 Ego SLAM 的第三方模型权重。

## 能做什么

```text
MCAP
  → Ego SLAM pose.txt
  → RGB / Pose / 标定 / MP4 导出
  → 双目校正与选择性深度生成
  → HaMeR + RGB-D MANO 米制对齐
  → 位姿验证、抓取传播、目标 Mask
  → HUG .pkl 与可视化验收
  → smoke / overfit 训练
  → 批量推理与 Viser 网页
```

完整操作手册见
[从 DAS-Ego MCAP 到 HUG `.pkl` 的通用流程](docs/mcap_to_hug_pkl_updated.md)。
该文档不绑定具体录制、物体、事件 ID 或帧号。

## 仓库结构

```text
src/                         HUG 数据加载、模型、训练、推理和 Viser 应用
tools/                       DAS-Ego → HUG 数据构建工具
configs/events/              通用事件 YAML 模板
configs/reviews/             人工审核 JSON 模板
configs/train_event_*.yaml   通用 smoke / overfit 训练模板
docs/                        完整端到端操作手册
rawdata/                     Ego SLAM Docker 启动脚本；data/ 由用户本地创建
assets/                      可公开的小型运行资源，不含 MANO 模型文件
tests/                       流水线和目录约束测试
```

运行产生的数据统一放在以下目录，它们不会提交到 Git：

```text
rawdata/data/                原始 MCAP 与 Docker VIO 输出
artifacts/recordings/        录制级 RGB、Pose、标定、MP4 和深度
artifacts/events/            事件 workspace、HUG Dataset 和 grasp_pred
outputs/                     训练 checkpoint
local_models/                用户自行下载的第三方模型
```

## 环境

推荐 Ubuntu、Python 3.10、NVIDIA GPU 和 CUDA。先创建 Conda 环境：

```bash
conda env create -f environment.yaml
conda activate hug
```

PyTorch、`torch-cluster` 和 `chumpy` 与 CUDA 版本有关，请按
[完整手册的环境章节](docs/mcap_to_hug_pkl_updated.md#1-初始化变量和检查环境)
安装。开发模式安装项目：

```bash
python -m pip install -e '.[dev,das-ego]'
make check
```

## 必需的外部项目和模型

| 组件 | 用途 | 默认位置 |
|---|---|---|
| Ego SLAM Docker | 从 MCAP 生成 `pose.txt` | 由 `rawdata/init.sh` 拉取 |
| S2M2 + 权重 | 双目深度 | `/home/$USER/s2m2` |
| HaMeR + 权重 | 抓取帧手部候选 | `/home/$USER/hamer` |
| SAM 3 权重 | 自动目标 Mask，可选 | `local_models/sam3/` |
| MANO_RIGHT.pkl | MANO 手模型 | `assets/mano/models/MANO_RIGHT.pkl` |

MANO 需要用户在[官方 MANO 网站](https://mano.is.tue.mpg.de/)注册并接受许可后自行
下载。许可不允许本仓库直接向第三方重新分发模型文件。第三方说明见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

大模型和 checkpoint 不应直接提交到普通 Git：

```text
local_models/sam3/model.safetensors
checkpoints/*.safetensors
outputs/**/*.pt
assets/mano/models/*.pkl
```

如需公开自有 checkpoint，请使用 GitHub Release、Git LFS 或独立模型托管，并确认
训练数据和第三方许可证允许发布。

## 从新录制开始

把 MCAP 放入 `rawdata/data/`，然后按完整手册设置录制变量：

```bash
cd /path/to/hug
conda activate hug

export RECORDING=REPLACE_WITH_MCAP_STEM
export MCAP="$PWD/rawdata/data/${RECORDING}.mcap"
```

首次准备 Ego SLAM Docker：

```bash
cd rawdata
./init.sh
./run.sh
```

容器内执行手册给出的 VIO 命令。生成 `pose.txt` 后回到仓库根目录，依次完成 MCAP
导出、双目校正、选择事件帧和选择性深度生成。

## 事件流水线

复制通用事件模板：

```bash
cd /path/to/hug
export EVENT_ID=REPLACE_WITH_EVENT_ID

cp configs/events/event.example.yaml "configs/events/${EVENT_ID}.yaml"
```

填写录制路径、帧号、抓取候选、位姿审核点和 Mask 配置后，先查看执行计划：

```bash
python tools/run_event_pipeline.py \
  "configs/events/${EVENT_ID}.yaml" \
  --list-stages

python tools/run_event_pipeline.py \
  "configs/events/${EVENT_ID}.yaml"
```

第二条命令只打印计划。增加 `--execute` 才会运行；Pose、传播和 Mask 的人工审核门
不能跳过。完整分阶段命令和审核文件写法见通用流程文档。

最终 Dataset 位于：

```text
artifacts/events/<event-id>/dataset/
├── <sample>.pkl
├── samples.txt
└── dataset_validation_pretty/
```

## 训练

先使用通用 smoke 模板验证训练链，再按需运行 overfit：

```bash
export EVENT_ID=REPLACE_WITH_EVENT_ID
export TRAIN_DATASET="$PWD/artifacts/events/${EVENT_ID}/dataset"
export SAMPLE_COUNT=$(awk 'NF {count++} END {print count+0}' \
  "$TRAIN_DATASET/samples.txt")
export BATCH_SIZE=$(( SAMPLE_COUNT < 4 ? SAMPLE_COUNT : 4 ))

cp configs/train_event_smoke.example.yaml \
  "configs/train_${EVENT_ID}_smoke.yaml"
sed -i \
  -e "s/REPLACE_EVENT_ID/${EVENT_ID}/g" \
  -e "s/REPLACE_BATCH_SIZE/${BATCH_SIZE}/g" \
  "configs/train_${EVENT_ID}_smoke.yaml"

PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.train \
  --config-path "configs/train_${EVENT_ID}_smoke.yaml"
```

Smoke 只检查代码链路，不能用来评价预测质量。有效果判断需求时，应完成 overfit 或
正式训练。

## 推理和浏览器查看

以下顺序不能颠倒：

```text
选择 checkpoint → 重新运行 inference → 检查 grasp_pred → 启动网页
```

`visualize_predictions` 不读取 checkpoint，只读取已经生成的 `grasp_pred/*.pkl`。
每次更换 checkpoint 后必须重新推理。

```bash
export EVENT_ID=REPLACE_WITH_EVENT_ID
export TRAIN_DATASET="$PWD/artifacts/events/${EVENT_ID}/dataset"
export CHECKPOINT="$PWD/outputs/${EVENT_ID}_overfit/checkpoints/last.pt"
export SAMPLE_COUNT=$(awk 'NF {count++} END {print count+0}' \
  "$TRAIN_DATASET/samples.txt")
export BATCH_SIZE=$(( SAMPLE_COUNT < 4 ? SAMPLE_COUNT : 4 ))

test -f "$CHECKPOINT"

PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.inference \
  --checkpoint-path "$CHECKPOINT" \
  --dataset-path "$TRAIN_DATASET" \
  --sample-name "$TRAIN_DATASET/samples.txt" \
  --batch-size "$BATCH_SIZE" \
  --no-use-ema

PYTHONPATH=.:src PYTHONNOUSERSITE=1 \
python -m src.visualize_predictions \
  --dataset-path "$TRAIN_DATASET" \
  --sample-name "$TRAIN_DATASET/samples.txt" \
  --port 8080
```

浏览器打开 `http://127.0.0.1:8080`。按 `Ctrl+C` 正常关闭服务器。

交互式点击目标点推理：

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

## 质量与安全约束

- 不根据目录名猜测 Pose 语义；修改坐标链后必须重做静态点验证。
- 深度和 Mask 缩放只能使用最近邻插值。
- 自动 Mask 必须逐帧人工检查，不能只看置信度。
- Smoke、同事件 overfit 和少量高度相关样本不能证明泛化能力。
- `.pkl` 使用 Python pickle，只加载可信流水线生成的数据。
- 不要提交 MCAP、RGB、深度、人物图像、访问凭据或受限第三方模型。

## 开发检查

```bash
make check
```

当前检查包括 Python 编译、Ruff 和自动化测试。提交前还应确认：

```bash
find . -type f -size +50M -print
git status --short
```

## License

项目代码采用 [MIT License](LICENSE)。第三方项目、模型和数据仍受各自许可证约束；
本仓库的 MIT License 不覆盖这些第三方内容。
