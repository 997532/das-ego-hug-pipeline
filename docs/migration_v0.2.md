# 从当前 GitHub 仓库迁移到整理版

## 推荐方式：新分支覆盖代码

假设：

```text
当前仓库：~/hug_github_release_20260716_152609
整理版解压：~/das-ego-hug-pipeline-organized
```

先确认当前仓库干净：

```bash
cd ~/hug_github_release_20260716_152609
git status
```

创建整理分支：

```bash
git switch -c refactor/codebase-v0.2
```

同步整理版代码，同时保护本地数据和 `.git`：

```bash
rsync -av --delete \
  --exclude='.git/' \
  --exclude='raw_episodes/' \
  --exclude='processed/' \
  --exclude='event_samples/' \
  --exclude='data/' \
  --exclude='outputs/' \
  --exclude='local_models/' \
  --exclude='checkpoints/' \
  ~/das-ego-hug-pipeline-organized/ \
  ~/hug_github_release_20260716_152609/
```

验证：

```bash
cd ~/hug_github_release_20260716_152609
python -m compileall -q src tools
pytest -q
python tools/check_project.py
git status --short
git diff --stat
```

提交：

```bash
git add -A
git commit -m "Refactor codebase and add config-driven event pipeline"
git push -u origin refactor/codebase-v0.2
```

确认 GitHub 分支和笔记本事件回归测试正常后，再合并到 `main`。
