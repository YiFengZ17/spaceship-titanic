# Spaceship Titanic 多 Agent 协作与防阻塞铁律

1. **防 CPU 阻塞（强制）**：本项目已启用 `.agents/hooks.json` 的 `cpu-guard` 钩子。所有模型训练代码（LightGBM / CatBoost / XGBoost / Scikit-Learn）**严禁使用 `n_jobs=-1`、`thread_count=-1`、`nthread=-1`**，统一显式设置为 `<= 4`（推荐 `n_jobs=4` / `thread_count=4`）。
2. **统一验证尺子（强制）**：所有实验必须使用 `src/cv_framework.py` 定义的同一套 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`（按 `PassengerId` 的 `Group` 分组切分），严禁改写切分逻辑或在切分外使用标签 `Transported`。
3. **文件写入隔离（强制）**：并行实验 Agent 仅可写入指派给自己的 `src/exp*.py` 与 `outputs/exp*_{oof,test}.npy`，禁止多个实验 Agent 同时修改 `src/cv_framework.py`、`experiments.md` 或 `multi_agent/lessons.json`。
4. **Python 环境**：统一使用 `/home/yifeng/miniconda3/envs/kaggle/bin/python` 运行所有脚本。
