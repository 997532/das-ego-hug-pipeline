# 开发说明

## 修改原则

- 模型算法修改与数据流水线修改分开提交。
- 不把具体事件帧号写进通用脚本默认值。
- 不把个人绝对路径、Token、权重和原始录制加入 Git。
- 修改 Pose、Mask、MANO schema、裁剪或相机内参后，必须重跑下游验收。
- 新工具应同时支持 `python tools/x.py` 和 `python -m tools.x`。

## 本地检查

```bash
python -m compileall src tools
pytest -q
python tools/check_project.py
```

## 提交建议

```bash
git status
git add -A
git diff --cached --stat
git commit -m "Describe the change"
git push
```

## 测试层级

1. 纯函数测试：帧号、配置、路径和 JSON。
2. 小型集成测试：事件配置生成命令，不加载模型。
3. 数据验收：真实事件上运行 `validate_hug_dataset_visuals.py`。
4. 模型验收：小样本 smoke/overfit。
5. 人工验收：HaMeR、Pose、传播、Mask 和最终可视化。

## 兼容性

核心训练命令仍保留：

```bash
python -m src.train
python -m src.inference
python -m src.visualize_predictions
```

安装后还可使用：

```bash
hug-train
hug-infer
hug-visualize
```
