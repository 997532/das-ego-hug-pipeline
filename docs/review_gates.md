# 人工审核门

数据打包前必须通过两个人工审核门。代码只生成报告和预览，不会自动写入通过结论。

## 1. 静态 Pose 审核

工具：

```bash
python tools/validate_pose_propagation.py ...
```

检查：

- 选择的点属于静态背景；
- 正确 Pose 约定下，跨帧投影始终位于同一物理点；
- 错误约定明显漂移或出界；
- `pose_dir` 与后续传播和打包使用的目录完全一致。

复制模板：

```bash
cp configs/reviews/static_validation_review.example.json \
  event_samples/<event>/pose_validation_official_candidate/static_validation_review.json
```

将 `pose_dir` 改为绝对路径，确认后把：

```json
"verdict": "pending"
```

改为：

```json
"verdict": "pass"
```

## 2. 抓取传播审核

工具：

```bash
python tools/propagate_grasp_to_nohand.py ...
```

检查：

- 虚拟手腕和手指位于目标抓取区域；
- 每个无手帧均检查；
- 没有系统性漂移、翻转、尺度异常或负深度；
- 使用的 `pose_dir` 与静态审核一致。

复制模板：

```bash
cp configs/reviews/propagation_visual_review.example.json \
  event_samples/<event>/propagated_grasp_official_candidate/propagation_visual_review.json
```

审核通过后把 verdict 改为：

```json
"verdict": "pass_for_object_mask_stage"
```

## 为什么必须记录绝对 `pose_dir`

打包工具会把审核 JSON 中的 `pose_dir` 解析成绝对路径，并与当前请求的 Pose 目录比较。这样可以避免“审核的是一套 Pose，打包时却误用了另一套 Pose”。
