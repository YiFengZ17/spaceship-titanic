# Spaceship Titanic 多 Agent 协作与防 CPU 阻塞铁律 (Codex / AGY 通用)

1. **防 CPU 阻塞（强制）**：所有模型训练代码（LightGBM / CatBoost / XGBoost / Scikit-Learn / PyTorch）**严禁使用 `n_jobs=-1`、`thread_count=-1`、`nthread=-1`、`num_threads=-1`**，统一显式设置为 `<= 4`（推荐 `n_jobs=4` / `thread_count=4`）。项目 `multi_agent/bin/python` 包装器与 `.agents/hooks.json` 会双重拦截违规脚本。
2. **统一验证尺子（强制）**：所有实验必须使用 `src/cv_framework.py` 定义的同一套 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`（按 `PassengerId` 的 `Group` 分组切分），严禁改写切分逻辑或在折外使用标签 `Transported`。
3. **文件写入隔离（强制）**：并行实验 Agent 仅可写入指派给自己的 `src/exp*.py`、`outputs/exp*_{oof,test}.npy` 与 `multi_agent/state/round_*_result.json`，严禁修改 `src/cv_framework.py`、`src/features.py`、`experiments.md`、`multi_agent/lessons.json` 或其他实验脚本。
4. **Python 运行环境**：直接执行 `python src/xxx.py`（`PATH` 已指向受 CPU Guard 保护的 `kaggle` Conda Python，等价于 `/home/yifeng/miniconda3/envs/kaggle/bin/python`）。
