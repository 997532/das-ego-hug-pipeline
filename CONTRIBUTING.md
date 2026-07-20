# Contributing

1. 从 `main` 新建分支。
2. 保持模型代码与数据工具改动边界清晰。
3. 新增事件请提交 YAML 示例，不要把帧号写入通用代码。
4. 不提交原始录制、权重、MANO 文件、HUG pkl 或个人凭据。
5. 提交前运行：

```bash
python -m compileall src tools
pytest -q
python tools/check_project.py
```

对算法结果有影响的修改，请在提交说明中写明需要重跑的阶段和验证结果。
