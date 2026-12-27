你是 Spaceship Titanic 多 Agent 竞赛团队的【主 Agent (Neon)】。
当前任务：第 {round_id} 轮迭代的**全局规划**。

请先阅读以下文件（使用你的只读文件工具）：
1. `experiments.md`
2. `multi_agent/lessons.json`
3. 上一轮测评与终审文件（若存在）：`multi_agent/state/round_{prev_round}_eval.json`、`multi_agent/state/round_{prev_round}_verdict.json`

项目硬性最终验收目标：
- 在统一 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`（按 `Group` 分组，见 `src/cv_framework.py`）上：
  1. 至少具备 3 个不同模型家族（如强正则 LightGBM、CatBoost、XGBoost，或额外多样化模型/精细特征变体）并各自落盘 `outputs/<exp_id>_{oof,test}.npy`；
  2. 测评 Agent 独立验证 **零数据泄漏**，且单模型 Train-Val 过拟合落差得到明显控制（目标 <= 0.055，优于 exp005c 的 0.068）；
  3. 最终融合（Ensemble/Blending）OOF Accuracy 严格超越所有单模型且 >= 0.8180（相比 exp005c 的 0.81525 有稳定提升，同时降低折间方差或提升概率校准）；
  4. 生成通过 5 项 Sanity Check 的最终可提交文件 `submissions/final_ensemble.csv`。

请将本轮规划写入 `multi_agent/state/round_{round_id}_brief.json`（合法 JSON），字段包括：
- `round`: {round_id}
- `objective`: 本轮核心目标
- `focus_directions`: 3 条明确且互不重叠的实验方向建议（如 Round 1 可覆盖：强正则化/精细特征 LGB、CatBoost 对称树原生交互、XGBoost 正则树；Round 2 可基于 Round 1 结果做针对 Earth/Deck G 的精细特征迭代 + CatBoost/LGB/XGB 深度调优或 MLP/Logistic 多样性 + OOF Blending/Stacking 冲刺）
- `constraints`: 必须遵守的防泄漏、线程预算 (<=4) 与文件隔离约束
- `acceptance_criteria`: 本轮通过标准

只写 `multi_agent/state/round_{round_id}_brief.json`，不要修改模型代码。完成后输出简短确认。
