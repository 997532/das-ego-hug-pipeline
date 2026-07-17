# 事件配置说明

事件配置放在 `configs/events/*.yaml`。配置只描述一个抓取事件，不保存模型权重或审核结论。

## 基本结构

```yaml
version: 1

event:
  id: event_001_notebook
  object_name: notebook
  hand: right
  camera: 2
  notes: Brown spiral notebook grasped from the right edge.

paths:
  episode_dir: processed/<episode>
  event_dir: event_samples/event_001_notebook
  dataset_dir: data/das_hug/event_001_notebook
  pose_txt: pose.txt
  hamer_root: ~/hamer
  sam3_model_dir: local_models/sam3

frames:
  all: ["001770", "001780", "001790"]
  no_hand: ["001770", "001780"]
  approach: "001830"
  contact: "001850"
  stable_grasp_candidates: ["001870", "001880", "001890"]
  primary_grasp: "001890"
  object_motion_start: null
  post_grasp_check: "001910"
```

## 校验规则

`tools/event_config.py` 会检查：

- `event.hand` 是否为 `left` 或 `right`；当前模型链只允许 `right`；
- 帧号是否统一为六位字符串；
- 帧号是否重复；
- 所有角色帧是否包含在 `frames.all`；
- `primary_grasp` 是否属于 `stable_grasp_candidates`；
- SAM 3 模式是否提供文本提示；
- 静态点是否为 `[u, v]`。

## Mask 方法

```yaml
mask:
  method: manual
```

或者：

```yaml
mask:
  method: sam3_image
  text_prompt: brown spiral notebook
```

或者：

```yaml
mask:
  method: sam3_video
  text_prompt: brown spiral notebook
```

## 流水线执行器

只看命令：

```bash
python tools/run_event_pipeline.py configs/events/<event>.yaml
```

执行：

```bash
python tools/run_event_pipeline.py configs/events/<event>.yaml --execute
```

阶段顺序：

```text
extract
hamer
align
convert
pose
validate_pose
propagate
mask
annotations
package
validate_dataset
```

人工审核必须在对应阶段后完成，审核 JSON 不由执行器自动生成。
