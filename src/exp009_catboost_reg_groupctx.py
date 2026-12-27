"""
exp009_catboost_reg_groupctx: 强正则对称树 CatBoost + 严格 X-only 同组同伴上下文 & 细粒度年龄阶段

假设与设计（Round 2 Proposal）：
1. 只读调用 src/features.py 的 build_features(..., apply_logic_impute=True) 与 exp005c_plus_spend_ratio (25 维)
2. 保留 Round 1 验证有效的 4 个纯行级正交特征（GroupNum, Deck_Side, HomePlanet_Destination, CabinRegion），构成 29 维 R1 基线
3. 严禁拼接 train+test；在断言 train/test Group 零交集后，分别在 train_fe 与 test_fe 内部按 Group 独立聚合 6 个 X-only 候选特征：
   - Group A（年龄与同伴结构）: GroupNumChildren, GroupHasAdult, FineAgeStage
   - Group B（留一法休眠与消费上下文）: OtherCryoRate, OtherTotalSpendLog, OtherHasSpend
4. 两阶段受控实验流程（遵守 L004/L005）：
   - Stage 1: 在固定强正则基座（depth=5, l2_leaf_reg=20, max_ctr_complexity=2）上做控制变量特征消融（含分组与 LOO 裁剪）
   - Stage 2: 在最优特征子集上扫描紧凑正则候选集，自动淘汰 train_val_gap > 0.055 的配置，按 OOF LogLoss 最优（OOF Acc 平局决胜）选出冠军后做 5-seed 折内平均，并二次校验 overfitting_gate_passed == True
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from cv_framework import (
    N_SPLITS,
    OUT_DIR,
    PROJECT_DIR,
    SEED,
    TARGET_COL,
    get_groups,
    load_raw_data,
)
from features import build_features, get_feature_sets

EXP_ID = "exp009_catboost_reg_groupctx"
ROUND_NUM = 2
SCRIPT_PATH = "src/exp009_catboost_reg_groupctx.py"
RESULT_PATH = PROJECT_DIR / "multi_agent" / "state" / f"round_{ROUND_NUM}_{EXP_ID}_result.json"

ABLATION_SEEDS = [42, 1024]
SCAN_SEEDS = [42, 1024, 2025]
FINAL_SEEDS = [42, 1024, 2025, 777, 9999]
GAP_LIMIT = 0.055

R1_NUM_COLS = ["GroupNum"]
R1_CAT_COLS = ["Deck_Side", "HomePlanet_Destination", "CabinRegion"]

GROUP_A_NUM = ["GroupNumChildren", "GroupHasAdult"]
GROUP_A_CAT = ["FineAgeStage"]
GROUP_B_NUM = ["OtherCryoRate", "OtherTotalSpendLog", "OtherHasSpend"]
GROUP_B_CAT: list[str] = []

CANDIDATE_NEW_NUM = GROUP_A_NUM + GROUP_B_NUM
CANDIDATE_NEW_CAT = GROUP_A_CAT + GROUP_B_CAT
ALL_CANDIDATE_NEW = CANDIDATE_NEW_NUM + CANDIDATE_NEW_CAT


def _to_clean_str(series: pd.Series) -> pd.Series:
    return series.where(series.notna(), "__MISSING__").astype(str)


def add_r1_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加 Round 1 exp007 验证有效的 4 个纯行级正交特征。"""
    out = df.copy()
    out["GroupNum"] = out["PassengerId"].str.split("_").str[0].astype(int)
    out["Deck_Side"] = _to_clean_str(out["Deck"]) + "_" + _to_clean_str(out["Side"])
    out["HomePlanet_Destination"] = (
        _to_clean_str(out["HomePlanet"]) + "_" + _to_clean_str(out["Destination"])
    )

    cabin_region = pd.Series("__MISSING__", index=out.index, dtype="object")
    valid_cabin = out["CabinNum"].notna()
    cabin_region.loc[valid_cabin] = (
        np.floor(out.loc[valid_cabin, "CabinNum"] / 150.0).astype(int).astype(str)
    )
    out["CabinRegion"] = cabin_region
    return out


def add_xonly_groupctx_and_fineage(df: pd.DataFrame) -> pd.DataFrame:
    """
    严格 X-only、单数据集内部按 Group 独立聚合的同伴上下文与细分年龄阶段特征。
    严禁 train 与 test 拼接后聚合，零标签接触。
    """
    out = df.copy()

    # 1. GroupNumChildren: 同组内 Age <= 12 人数
    is_child = (out["Age"] <= 12).astype(int)
    out["GroupNumChildren"] = is_child.groupby(out["Group"]).transform("sum").astype(float)

    # 2. GroupHasAdult: 同组是否存在 Age >= 18 成员 (0/1)
    is_adult = (out["Age"] >= 18).astype(int)
    out["GroupHasAdult"] = (is_adult.groupby(out["Group"]).transform("sum") > 0).astype(int)

    # 3. OtherCryoRate: 留一法同伴休眠率（独行或无同伴已知时为 NaN）
    cryo_known = out["CryoSleep"].notna().astype(float)
    cryo_true = (out["CryoSleep"] == True).astype(float)
    group_cryo_cnt = cryo_known.groupby(out["Group"]).transform("sum")
    group_cryo_sum = cryo_true.groupby(out["Group"]).transform("sum")
    other_cnt = group_cryo_cnt - cryo_known
    other_sum = group_cryo_sum - cryo_true
    out["OtherCryoRate"] = np.where(other_cnt > 0, other_sum / other_cnt, np.nan)

    # 4. OtherTotalSpendLog: 留一法同伴总消费对数 log1p(sum_group_spend - self_spend)
    group_spend_sum = out["TotalSpend"].groupby(out["Group"]).transform("sum")
    other_spend = np.maximum(0.0, group_spend_sum - out["TotalSpend"])
    out["OtherTotalSpendLog"] = np.log1p(other_spend)

    # 5. OtherHasSpend: 留一法同伴是否存在消费成员 (0/1)
    group_spenders = out["HasSpend"].groupby(out["Group"]).transform("sum")
    other_spenders = group_spenders - out["HasSpend"]
    out["OtherHasSpend"] = (other_spenders > 0).astype(int)

    # 6. FineAgeStage: 6 段细分年龄类别，缺失 '__MISSING__'
    age = out["Age"]
    fine_age = pd.Series("__MISSING__", index=out.index, dtype="object")
    fine_age.loc[age == 0] = "infant_0"
    fine_age.loc[(age > 0) & (age <= 4)] = "toddler_1_4"
    fine_age.loc[(age > 4) & (age <= 12)] = "child_5_12"
    fine_age.loc[(age > 12) & (age <= 17)] = "teen_13_17"
    fine_age.loc[(age > 17) & (age <= 35)] = "adult_18_35"
    fine_age.loc[age > 35] = "senior_36p"
    out["FineAgeStage"] = fine_age

    return out


def prepare_catboost_frames(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """统一类别列为无缺失字符串，数值列保持数值类型与原生 NaN。"""
    X_tr_all = tr_df[feature_cols].copy()
    X_te_all = te_df[feature_cols].copy()

    num_cols = [c for c in feature_cols if c not in cat_cols]
    for col in cat_cols:
        X_tr_all[col] = _to_clean_str(X_tr_all[col])
        X_te_all[col] = _to_clean_str(X_te_all[col])
        assert not X_tr_all[col].isin(["nan", "None", "<NA>"]).any(), f"Invalid string in {col}"
        assert not X_te_all[col].isin(["nan", "None", "<NA>"]).any(), f"Invalid string in {col}"

    for col in num_cols:
        X_tr_all[col] = pd.to_numeric(X_tr_all[col], errors="coerce")
        X_te_all[col] = pd.to_numeric(X_te_all[col], errors="coerce")

    return X_tr_all, X_te_all


def compute_subgroup_metrics(
    tr_fe: pd.DataFrame,
    y: np.ndarray,
    oof_probs: np.ndarray,
    boundary_mask_ref: np.ndarray | None,
) -> dict[str, float]:
    preds = (oof_probs >= 0.5).astype(int)
    deck_g_mask = (tr_fe["Deck"] == "G").to_numpy()
    deck_g_cryo_mask = deck_g_mask & (tr_fe["CryoSleep"] == True).to_numpy()

    deck_g_acc = float(accuracy_score(y[deck_g_mask], preds[deck_g_mask]))
    deck_g_cryo_acc = float(accuracy_score(y[deck_g_cryo_mask], preds[deck_g_cryo_mask]))

    if boundary_mask_ref is not None and boundary_mask_ref.sum() > 0:
        b_mask = boundary_mask_ref
    else:
        b_mask = (oof_probs >= 0.35) & (oof_probs <= 0.65)
    boundary_acc = float(accuracy_score(y[b_mask], preds[b_mask]))

    return {
        "deck_g_acc": deck_g_acc,
        "deck_g_cryo_acc": deck_g_cryo_acc,
        "boundary_035_065_acc": boundary_acc,
    }


def evaluate_catboost_cv(
    tr_fe: pd.DataFrame,
    te_fe: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    feature_cols: list[str],
    cat_cols: list[str],
    cb_params: dict[str, Any],
    seeds: list[int],
    boundary_mask_ref: np.ndarray | None = None,
    collect_importances: bool = False,
) -> dict[str, Any]:
    """运行严格 5-Fold StratifiedGroupKFold CatBoost 评估（零泄漏 + 多 seed 平均）。"""
    X, X_test = prepare_catboost_frames(tr_fe, te_fe, feature_cols, cat_cols)
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_probs = np.zeros(len(tr_fe), dtype=np.float64)
    test_probs = np.zeros(len(te_fe), dtype=np.float64)
    fold_scores: list[float] = []
    fold_train_accs: list[float] = []
    importances = np.zeros(len(feature_cols), dtype=np.float64)
    best_iters_all: list[list[int]] = []

    test_pool = Pool(X_test, cat_features=cat_cols)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "Group leakage detected!"

        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
        va_pool = Pool(X_va, y_va, cat_features=cat_cols)

        fold_tr_prob = np.zeros(len(tr_idx), dtype=np.float64)
        fold_va_prob = np.zeros(len(va_idx), dtype=np.float64)
        fold_te_prob = np.zeros(len(X_test), dtype=np.float64)
        fold_iters: list[int] = []

        for seed in seeds:
            params = {
                "loss_function": "Logloss",
                "eval_metric": "Logloss",
                "iterations": 3500,
                "learning_rate": 0.025,
                "early_stopping_rounds": 150,
                "thread_count": 4,
                "allow_writing_files": False,
                "verbose": False,
                "random_seed": seed,
            }
            params.update(cb_params)

            model = CatBoostClassifier(**params)
            model.fit(tr_pool, eval_set=va_pool, use_best_model=True)

            fold_tr_prob += model.predict_proba(tr_pool)[:, 1] / len(seeds)
            fold_va_prob += model.predict_proba(va_pool)[:, 1] / len(seeds)
            fold_te_prob += model.predict_proba(test_pool)[:, 1] / len(seeds)
            fold_iters.append(int(model.get_best_iteration()))

            if collect_importances:
                importances += model.get_feature_importance(tr_pool) / (N_SPLITS * len(seeds))

        oof_probs[va_idx] = fold_va_prob
        test_probs += fold_te_prob / N_SPLITS
        best_iters_all.append(fold_iters)

        fold_train_accs.append(float(accuracy_score(y_tr, fold_tr_prob >= 0.5)))
        fold_scores.append(float(accuracy_score(y_va, fold_va_prob >= 0.5)))

    train_acc = float(np.mean(fold_train_accs))
    oof_acc = float(accuracy_score(y, oof_probs >= 0.5))
    oof_logloss = float(log_loss(y, oof_probs))
    fold_mean = float(np.mean(fold_scores))
    fold_std = float(np.std(fold_scores))
    train_val_gap = float(train_acc - oof_acc)
    sub_metrics = compute_subgroup_metrics(tr_fe, y, oof_probs, boundary_mask_ref)

    return {
        "oof_probs": oof_probs,
        "test_probs": test_probs,
        "train_acc": train_acc,
        "oof_acc": oof_acc,
        "oof_logloss": oof_logloss,
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "fold_scores": fold_scores,
        "train_val_gap": train_val_gap,
        "overfitting_gate_passed": bool(train_val_gap <= GAP_LIMIT),
        "test_pos_rate": float((test_probs >= 0.5).mean()),
        "best_iters_all": best_iters_all,
        "importances": importances,
        **sub_metrics,
    }


def _summarize_run(name: str, res: dict[str, Any], added_features: list[str], params: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        "name": name,
        "added_features": added_features,
        "num_features": len(added_features) + 29,
        "oof_acc": round(res["oof_acc"], 6),
        "oof_logloss": round(res["oof_logloss"], 6),
        "train_acc": round(res["train_acc"], 6),
        "train_val_gap": round(res["train_val_gap"], 6),
        "overfitting_gate_passed": res["overfitting_gate_passed"],
        "deck_g_acc": round(res["deck_g_acc"], 6),
        "deck_g_cryo_acc": round(res["deck_g_cryo_acc"], 6),
        "boundary_035_065_acc": round(res["boundary_035_065_acc"], 6),
    }
    if params is not None:
        out["params"] = params
        out["num_features"] = None
    return out


def run_experiment() -> dict[str, Any]:
    t0 = time.time()
    train_raw, test_raw, _ = load_raw_data()

    # 只读调用共享特征模块
    tr_fe, te_fe = build_features(train_raw, test_raw, apply_logic_impute=True)
    tr_fe = add_r1_row_features(tr_fe)
    te_fe = add_r1_row_features(te_fe)

    # 强制断言 train / test Group 零交集后再独立计算 X-only 同组上下文特征
    tr_groups_set = set(tr_fe["Group"])
    te_groups_set = set(te_fe["Group"])
    assert len(tr_groups_set & te_groups_set) == 0, "Train/Test Group overlap detected!"

    tr_fe = add_xonly_groupctx_and_fineage(tr_fe)
    te_fe = add_xonly_groupctx_and_fineage(te_fe)

    base_feats, base_cats = get_feature_sets()["exp005c_plus_spend_ratio"]
    r1_feats = base_feats + R1_NUM_COLS + R1_CAT_COLS
    r1_cats = base_cats + R1_CAT_COLS
    assert len(r1_feats) == 29
    assert len(r1_cats) == 9

    y = tr_fe[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(train_raw)

    # 参考边界带与 Round 1 OOF（仅用于诊断评估，不参与训练）
    p005_path = OUT_DIR / "exp005c_plus_spend_ratio_oof.npy"
    boundary_mask_ref = None
    if p005_path.exists():
        p005 = np.load(p005_path)
        boundary_mask_ref = (p005 >= 0.35) & (p005 <= 0.65)

    p006_path = OUT_DIR / "exp006_lgbm_reg_spatial_oof.npy"
    p006 = np.load(p006_path) if p006_path.exists() else None
    p007_path = OUT_DIR / "exp007_catboost_oblivious_oof.npy"
    p007 = np.load(p007_path) if p007_path.exists() else None

    # =========================================================================
    # Stage 1: 受控特征消融 (L005) —— 固定强正则基座
    # =========================================================================
    ablation_base_params = {
        "depth": 5,
        "l2_leaf_reg": 20.0,
        "max_ctr_complexity": 2,
        "random_strength": 2.5,
        "bagging_temperature": 0.9,
        "rsm": 0.80,
        "one_hot_max_size": 12,
    }
    print("=" * 72)
    print(f"Stage 1: Controlled Feature Ablation | seeds={ABLATION_SEEDS} | base={ablation_base_params}")
    print("=" * 72)

    def make_feat_lists(extra_cols: list[str]) -> tuple[list[str], list[str]]:
        cols = r1_feats + [c for c in extra_cols]
        cats = r1_cats + [c for c in CANDIDATE_NEW_CAT if c in extra_cols]
        return cols, cats

    ablation_configs = [
        ("S0_R1_base", []),
        ("S1_plus_GroupA", GROUP_A_NUM + GROUP_A_CAT),
        ("S2_plus_GroupB", GROUP_B_NUM + GROUP_B_CAT),
        ("S3_plus_All6", ALL_CANDIDATE_NEW),
    ]

    ablation_summary: list[dict[str, Any]] = []
    ablation_results: dict[str, dict[str, Any]] = {}

    for name, extra in ablation_configs:
        f_cols, c_cols = make_feat_lists(extra)
        res = evaluate_catboost_cv(
            tr_fe, te_fe, y, groups, f_cols, c_cols, ablation_base_params, ABLATION_SEEDS, boundary_mask_ref
        )
        ablation_results[name] = res
        rec = _summarize_run(name, res, extra)
        ablation_summary.append(rec)
        print(
            f"[{name:16s}] feats={len(f_cols):2d} | oof_acc={res['oof_acc']:.5f} | "
            f"logloss={res['oof_logloss']:.5f} | gap={res['train_val_gap']:.5f} | "
            f"deckG={res['deck_g_acc']:.5f} | deckG_cryo={res['deck_g_cryo_acc']:.5f}"
        )

    # 在全量 6 特征上做 LOO 检验，检查是否存在负收益单项（必要时裁剪）
    print("\n--- Leave-One-Out check on S3_plus_All6 ---")
    loo_best_name = None
    loo_best_ll = ablation_results["S3_plus_All6"]["oof_logloss"]
    loo_best_extra = list(ALL_CANDIDATE_NEW)

    for drop_col in ALL_CANDIDATE_NEW:
        sub_extra = [c for c in ALL_CANDIDATE_NEW if c != drop_col]
        name = f"LOO_no_{drop_col}"
        f_cols, c_cols = make_feat_lists(sub_extra)
        res = evaluate_catboost_cv(
            tr_fe, te_fe, y, groups, f_cols, c_cols, ablation_base_params, ABLATION_SEEDS, boundary_mask_ref
        )
        ablation_results[name] = res
        rec = _summarize_run(name, res, sub_extra)
        ablation_summary.append(rec)
        delta_ll = res["oof_logloss"] - ablation_results["S3_plus_All6"]["oof_logloss"]
        print(
            f"[{name:24s}] oof_acc={res['oof_acc']:.5f} | logloss={res['oof_logloss']:.5f} "
            f"(d_ll={delta_ll:+.6f}) | deckG={res['deck_g_acc']:.5f}"
        )
        if res["oof_logloss"] < loo_best_ll:
            loo_best_ll = res["oof_logloss"]
            loo_best_name = name
            loo_best_extra = sub_extra

    # 贪心/受控最终确认：如果某个 LOO 子集明显优于 S3_plus_All6，再检查与 S1/S2/S0 对比选最优
    best_ablation_entry = min(ablation_summary, key=lambda x: (x["oof_logloss"], -x["oof_acc"]))
    selected_extra = list(best_ablation_entry["added_features"])

    # 如果 LOO 剔除了一项且仍有其他明显负收益项，检查再剔除一项是否有额外明显收益
    if loo_best_name is not None and len(loo_best_extra) == 5:
        for drop_col in list(loo_best_extra):
            sub_extra2 = [c for c in loo_best_extra if c != drop_col]
            name2 = f"LOO2_no_{drop_col}"
            f_cols, c_cols = make_feat_lists(sub_extra2)
            res2 = evaluate_catboost_cv(
                tr_fe, te_fe, y, groups, f_cols, c_cols, ablation_base_params, ABLATION_SEEDS, boundary_mask_ref
            )
            ablation_results[name2] = res2
            rec2 = _summarize_run(name2, res2, sub_extra2)
            ablation_summary.append(rec2)
            print(
                f"[{name2:24s}] oof_acc={res2['oof_acc']:.5f} | logloss={res2['oof_logloss']:.5f} | "
                f"deckG={res2['deck_g_acc']:.5f}"
            )
        best_ablation_entry = min(ablation_summary, key=lambda x: (x["oof_logloss"], -x["oof_acc"]))
        selected_extra = list(best_ablation_entry["added_features"])

    selected_features, selected_cats = make_feat_lists(selected_extra)
    print(
        f"\n>>> Stage 1 Selected Feature Set: {best_ablation_entry['name']} "
        f"(total={len(selected_features)}, added={selected_extra})"
    )

    # =========================================================================
    # Stage 2: 正则收敛与过拟合门禁扫描
    # =========================================================================
    reg_candidates = [
        ("C1_d5_l2_18", {"depth": 5, "l2_leaf_reg": 18.0, "max_ctr_complexity": 2, "rsm": 0.80, "random_strength": 2.5, "bagging_temperature": 0.9, "one_hot_max_size": 12}),
        ("C2_d5_l2_25", {"depth": 5, "l2_leaf_reg": 25.0, "max_ctr_complexity": 2, "rsm": 0.75, "random_strength": 3.0, "bagging_temperature": 0.9, "one_hot_max_size": 12}),
        ("C3_d5_l2_32", {"depth": 5, "l2_leaf_reg": 32.0, "max_ctr_complexity": 2, "rsm": 0.70, "random_strength": 3.0, "bagging_temperature": 0.9, "one_hot_max_size": 12}),
        ("C4_d4_l2_15", {"depth": 4, "l2_leaf_reg": 15.0, "max_ctr_complexity": 2, "rsm": 0.80, "random_strength": 2.0, "bagging_temperature": 0.9, "one_hot_max_size": 12}),
        ("C5_d6_l2_28", {"depth": 6, "l2_leaf_reg": 28.0, "max_ctr_complexity": 2, "rsm": 0.70, "random_strength": 3.0, "bagging_temperature": 0.9, "one_hot_max_size": 12}),
    ]

    print("\n" + "=" * 72)
    print(f"Stage 2: Regularization & Overfitting Gate Scan | seeds={SCAN_SEEDS} | gap_limit={GAP_LIMIT}")
    print("=" * 72)

    reg_scan_summary: list[dict[str, Any]] = []
    compliant_candidates: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    for cname, cparams in reg_candidates:
        res = evaluate_catboost_cv(
            tr_fe, te_fe, y, groups, selected_features, selected_cats, cparams, SCAN_SEEDS, boundary_mask_ref
        )
        entry = {
            "name": cname,
            "params": cparams,
            "oof_acc": round(res["oof_acc"], 6),
            "oof_logloss": round(res["oof_logloss"], 6),
            "train_acc": round(res["train_acc"], 6),
            "train_val_gap": round(res["train_val_gap"], 6),
            "overfitting_gate_passed": res["overfitting_gate_passed"],
            "deck_g_acc": round(res["deck_g_acc"], 6),
            "deck_g_cryo_acc": round(res["deck_g_cryo_acc"], 6),
            "boundary_035_065_acc": round(res["boundary_035_065_acc"], 6),
        }
        reg_scan_summary.append(entry)
        gate_str = "PASS" if res["overfitting_gate_passed"] else "FAIL_GAP"
        print(
            f"[{cname:12s}] {gate_str:8s} | oof_acc={res['oof_acc']:.5f} | "
            f"logloss={res['oof_logloss']:.5f} | train_acc={res['train_acc']:.5f} | "
            f"gap={res['train_val_gap']:.5f} | deckG={res['deck_g_acc']:.5f}"
        )
        if res["overfitting_gate_passed"]:
            compliant_candidates.append((cname, cparams, res))

    # 若全部超出 gap 门禁，则启用兜底强正则配置
    if not compliant_candidates:
        fallback_list = [
            ("F1_d4_l2_25", {"depth": 4, "l2_leaf_reg": 25.0, "max_ctr_complexity": 2, "rsm": 0.70, "random_strength": 3.0, "bagging_temperature": 1.0, "one_hot_max_size": 12}),
            ("F2_d4_l2_35", {"depth": 4, "l2_leaf_reg": 35.0, "max_ctr_complexity": 1, "rsm": 0.65, "random_strength": 3.5, "bagging_temperature": 1.0, "one_hot_max_size": 12}),
        ]
        for cname, cparams in fallback_list:
            res = evaluate_catboost_cv(
                tr_fe, te_fe, y, groups, selected_features, selected_cats, cparams, SCAN_SEEDS, boundary_mask_ref
            )
            entry = {
                "name": cname,
                "params": cparams,
                "oof_acc": round(res["oof_acc"], 6),
                "oof_logloss": round(res["oof_logloss"], 6),
                "train_acc": round(res["train_acc"], 6),
                "train_val_gap": round(res["train_val_gap"], 6),
                "overfitting_gate_passed": res["overfitting_gate_passed"],
                "deck_g_acc": round(res["deck_g_acc"], 6),
                "deck_g_cryo_acc": round(res["deck_g_cryo_acc"], 6),
                "boundary_035_065_acc": round(res["boundary_035_065_acc"], 6),
            }
            reg_scan_summary.append(entry)
            if res["overfitting_gate_passed"]:
                compliant_candidates.append((cname, cparams, res))

    # 按 OOF LogLoss 最优（OOF Acc 平局决胜）排序合规候选
    compliant_candidates.sort(key=lambda item: (item[2]["oof_logloss"], -item[2]["oof_acc"]))

    # =========================================================================
    # Stage 3: 冠军配置 5-Seed 折内平均 & 最终过拟合门禁校验
    # =========================================================================
    print("\n" + "=" * 72)
    print(f"Stage 3: Final 5-Seed Averaging & Gate Verification | seeds={FINAL_SEEDS}")
    print("=" * 72)

    final_res = None
    final_cname = None
    final_cparams = None

    # 依次尝试合规候选；若 5-seed 后 gap > 0.055 则自动回退至更严正则候选
    fallback_queue = list(compliant_candidates) + [
        ("F_strict_d4_l2_28", {"depth": 4, "l2_leaf_reg": 28.0, "max_ctr_complexity": 2, "rsm": 0.70, "random_strength": 3.0, "bagging_temperature": 1.0, "one_hot_max_size": 12}, None),
        ("F_strict_d4_l2_40", {"depth": 4, "l2_leaf_reg": 40.0, "max_ctr_complexity": 1, "rsm": 0.65, "random_strength": 3.5, "bagging_temperature": 1.0, "one_hot_max_size": 12}, None),
    ]

    for cname, cparams, _ in fallback_queue:
        res_5 = evaluate_catboost_cv(
            tr_fe,
            te_fe,
            y,
            groups,
            selected_features,
            selected_cats,
            cparams,
            FINAL_SEEDS,
            boundary_mask_ref,
            collect_importances=True,
        )
        print(
            f"[5-Seed {cname}] oof_acc={res_5['oof_acc']:.5f} | logloss={res_5['oof_logloss']:.5f} | "
            f"train_acc={res_5['train_acc']:.5f} | gap={res_5['train_val_gap']:.5f} | "
            f"gate={'PASS' if res_5['overfitting_gate_passed'] else 'FAIL'}"
        )
        if res_5["overfitting_gate_passed"]:
            final_res = res_5
            final_cname = cname
            final_cparams = cparams
            break
        else:
            # 记录未通过5-seed门禁的尝试，自动加严/回退
            print(f"  -> {cname} exceeded gap limit ({res_5['train_val_gap']:.5f} > {GAP_LIMIT}), tightening...")

    assert final_res is not None and final_res["overfitting_gate_passed"], "Failed to pass overfitting gate!"

    oof_probs = final_res["oof_probs"]
    test_probs = final_res["test_probs"]

    # 严格输出校验
    assert len(oof_probs) == 8693, f"Unexpected oof length: {len(oof_probs)}"
    assert len(test_probs) == 4277, f"Unexpected test length: {len(test_probs)}"
    assert np.isfinite(oof_probs).all(), "oof_probs contains NaN/Inf"
    assert np.isfinite(test_probs).all(), "test_probs contains NaN/Inf"
    assert (oof_probs >= 0.0).all() and (oof_probs <= 1.0).all(), "oof_probs out of [0,1]"
    assert (test_probs >= 0.0).all() and (test_probs <= 1.0).all(), "test_probs out of [0,1]"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = OUT_DIR / f"{EXP_ID}_oof.npy"
    test_path = OUT_DIR / f"{EXP_ID}_test.npy"
    np.save(oof_path, oof_probs)
    np.save(test_path, test_probs)

    oof_corr_vs_exp006 = float(np.corrcoef(oof_probs, p006)[0, 1]) if p006 is not None else None
    oof_corr_vs_exp007 = float(np.corrcoef(oof_probs, p007)[0, 1]) if p007 is not None else None

    imp_df = pd.DataFrame(
        {"feature": selected_features, "importance": final_res["importances"]}
    ).sort_values("importance", ascending=False)

    elapsed = time.time() - t0
    print("-" * 72)
    print(f"[{EXP_ID}] Champion Config  : {final_cname} -> {final_cparams}")
    print(f"[{EXP_ID}] Selected Features: {len(selected_features)} (added={selected_extra})")
    print(f"[{EXP_ID}] OOF Accuracy     : {final_res['oof_acc']:.5f}")
    print(f"[{EXP_ID}] OOF LogLoss      : {final_res['oof_logloss']:.5f}")
    print(f"[{EXP_ID}] Train Accuracy   : {final_res['train_acc']:.5f}")
    print(f"[{EXP_ID}] Train-Val Gap    : {final_res['train_val_gap']:+.5f} (gate_passed={final_res['overfitting_gate_passed']})")
    print(f"[{EXP_ID}] Fold Mean±Std    : {final_res['fold_mean']:.5f} ± {final_res['fold_std']:.5f}")
    print(f"[{EXP_ID}] Deck G Acc       : {final_res['deck_g_acc']:.5f}")
    print(f"[{EXP_ID}] Deck G Cryo Acc  : {final_res['deck_g_cryo_acc']:.5f}")
    print(f"[{EXP_ID}] Boundary 35-65   : {final_res['boundary_035_065_acc']:.5f}")
    print(f"[{EXP_ID}] Test True%       : {final_res['test_pos_rate']:.4f}")
    if oof_corr_vs_exp006 is not None:
        print(f"[{EXP_ID}] Corr vs exp006   : {oof_corr_vs_exp006:.5f}")
    if oof_corr_vs_exp007 is not None:
        print(f"[{EXP_ID}] Corr vs exp007   : {oof_corr_vs_exp007:.5f}")
    print(f"[{EXP_ID}] Elapsed          : {elapsed:.1f}s")
    print("\nTop 15 Features (CatBoost PredictionValuesChange):")
    print(imp_df.head(15).to_string(index=False))

    result = {
        "exp_id": EXP_ID,
        "round": ROUND_NUM,
        "script_path": SCRIPT_PATH,
        "model_family": "catboost",
        "status": "success",
        "oof_acc": round(final_res["oof_acc"], 6),
        "oof_logloss": round(final_res["oof_logloss"], 6),
        "train_acc": round(final_res["train_acc"], 6),
        "train_val_gap": round(final_res["train_val_gap"], 6),
        "overfitting_gate_passed": bool(final_res["overfitting_gate_passed"]),
        "fold_mean": round(final_res["fold_mean"], 6),
        "fold_std": round(final_res["fold_std"], 6),
        "fold_scores": [round(s, 6) for s in final_res["fold_scores"]],
        "test_pos_rate": round(final_res["test_pos_rate"], 6),
        "deck_g_acc": round(final_res["deck_g_acc"], 6),
        "deck_g_cryo_acc": round(final_res["deck_g_cryo_acc"], 6),
        "boundary_035_065_acc": round(final_res["boundary_035_065_acc"], 6),
        "oof_corr_vs_exp006": round(oof_corr_vs_exp006, 6) if oof_corr_vs_exp006 is not None else None,
        "oof_corr_vs_exp007": round(oof_corr_vs_exp007, 6) if oof_corr_vs_exp007 is not None else None,
        "num_features": len(selected_features),
        "selected_added_features": selected_extra,
        "champion_config_name": final_cname,
        "champion_params": final_cparams,
        "ablation_summary": ablation_summary,
        "reg_scan_summary": reg_scan_summary,
        "notes": (
            f"Regularized Oblivious CatBoost ({final_cname}: depth={final_cparams['depth']}, "
            f"l2_leaf_reg={final_cparams['l2_leaf_reg']}, max_ctr_complexity={final_cparams['max_ctr_complexity']}, "
            f"rsm={final_cparams['rsm']}, random_strength={final_cparams['random_strength']}, thread_count=4) "
            f"with 5-seed in-fold bagging ({FINAL_SEEDS}) and {len(selected_features)} features "
            f"(29 R1 base + {len(selected_extra)} X-only group-context/fine-age features: {selected_extra}). "
            f"Strictly passes train_val_gap <= 0.055 gate ({final_res['train_val_gap']:.5f})."
        ),
        "oof_path": f"outputs/{EXP_ID}_oof.npy",
        "test_path": f"outputs/{EXP_ID}_test.npy",
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved result JSON: {RESULT_PATH}")
    return result


if __name__ == "__main__":
    run_experiment()
