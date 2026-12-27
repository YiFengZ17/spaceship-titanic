"""
exp010_xgboost_diverse_groupctx:
去同质化精调 XGBoost（跨列非单调消费结构表征 + 严格 X-only 同组同伴上下文 + 折内频次编码 + 适度容量正则 + 5-seed Bagging）。

遵循工程与零泄漏铁律：
1. 顶部显式限制 OMP/OPENBLAS/MKL/NUMEXPR 线程数 <= 4，XGBoost 设置 n_jobs=4, nthread=4 (L000)。
2. 严格只读调用 src/features.py，保留原始消费尺度（严禁原位单调 log1p 替换，L003）。
3. X-only 同组上下文特征严格在 train_df 与 test_df 各自内部按 Group 独立聚合，零跨集混合、零标签接触。
4. 严格复用 StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) 按 Group 切分，每折断言零重叠。
5. CabinNumRelInDeck、DeckSideFreq、HomeDestFreq 与类别词表 100% 在每折 X_tr 内拟合后再变换 X_va / X_te。
6. 两阶段流程：阶段1 固定适度正则基座做受控特征消融 (L005)；阶段2 在胜出特征上对比 depthwise 与 lossguide 容量/正则配置，自动拦截 train_val_gap > 0.055 (L004)，优选兼顾低 LogLoss 与低 exp006 相关度 (r < 0.990) 的配置执行 5-seed 最终训练。
"""

from __future__ import annotations

import os

# 必须在导入任何科学计算库前设置线程上限 <= 4 (L000)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cv_framework import (
    N_SPLITS,
    OUT_DIR,
    PROJECT_DIR,
    SEED,
    TARGET_COL,
    encode_categoricals_per_fold,
    get_groups,
    load_raw_data,
)
from features import SPEND_COLS, build_features, get_feature_sets

EXP_ID = "exp010_xgboost_diverse_groupctx"
ROUND_NUM = 2
SCRIPT_PATH = f"src/{EXP_ID}.py"
OOF_PATH = f"outputs/{EXP_ID}_oof.npy"
TEST_PATH = f"outputs/{EXP_ID}_test.npy"
RESULT_PATH = PROJECT_DIR / "multi_agent" / "state" / f"round_{ROUND_NUM}_{EXP_ID}_result.json"

ABLATION_SEEDS = [42, 1024, 2025]
FINAL_SEEDS = [42, 1024, 2025, 777, 9999]
GAP_LIMIT = 0.055


def add_row_level_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加纯行级确定性特征：空间/细分年龄 + 非单调消费结构表征（不修改原始消费尺度）。"""
    out = df.copy()

    # 1. GroupNum & 组合类别（用于类别分裂或折内频次编码）
    out["GroupNum"] = out["Group"].astype(int)
    out["Deck_Side"] = (
        out["Deck"].fillna("__MISSING__").astype(str)
        + "_"
        + out["Side"].fillna("__MISSING__").astype(str)
    )
    out["HomePlanet_Destination"] = (
        out["HomePlanet"].fillna("__MISSING__").astype(str)
        + "_"
        + out["Destination"].fillna("__MISSING__").astype(str)
    )

    # 2. 细分年龄阶段 (0: Age==0 婴儿, 1: 1..4, 2: 5..12, 3: 13..17, 4: 18..35, 5: >35, NaN 保留)
    age = pd.to_numeric(out["Age"], errors="coerce")
    fine_age = np.full(len(out), np.nan, dtype=float)
    fine_age[age == 0] = 0.0
    fine_age[(age >= 1) & (age <= 4)] = 1.0
    fine_age[(age >= 5) & (age <= 12)] = 2.0
    fine_age[(age >= 13) & (age <= 17)] = 3.0
    fine_age[(age >= 18) & (age <= 35)] = 4.0
    fine_age[age > 35] = 5.0
    out["FineAgeStageNum"] = fine_age

    # 3. 跨列非单调消费占比（省略 VRDeckRatio 消除求和为 1 的完全共线）
    total_spend = pd.to_numeric(out["TotalSpend"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    denom = total_spend + 1e-5
    for col in ["RoomService", "FoodCourt", "ShoppingMall", "Spa"]:
        vals = pd.to_numeric(out[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        out[f"{col}Ratio"] = vals / denom

    # 4. 5 项消费占比香农熵 SpendEntropy（零消费样本为 0.0）
    spend_mat = out[SPEND_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    row_sums = spend_mat.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    probs = spend_mat / safe_sums
    entropy = -np.sum(
        np.where(probs > 0.0, probs * np.log(np.maximum(probs, 1e-12)), 0.0),
        axis=1,
    )
    out["SpendEntropy"] = np.where(row_sums.ravel() > 0.0, entropy, 0.0)

    return out


def add_x_only_group_context(df: pd.DataFrame) -> pd.DataFrame:
    """
    严格在单个数据集（train 或 test）内部按 Group 独立聚合 X-only 同组同伴上下文特征。
    严禁跨数据集拼接，严禁接触目标列。
    """
    out = df.copy()

    # 1. GroupNumChildren: 同组 Age <= 12 人数
    is_child = (pd.to_numeric(out["Age"], errors="coerce") <= 12).fillna(False).astype(int)
    out["_is_child"] = is_child
    out["GroupNumChildren"] = out.groupby("Group")["_is_child"].transform("sum").astype(float)

    # 2. GroupHasAdult: 同组是否存在 Age >= 18 成员 (0/1)
    is_adult = (pd.to_numeric(out["Age"], errors="coerce") >= 18).fillna(False).astype(int)
    out["_is_adult"] = is_adult
    out["GroupHasAdult"] = (out.groupby("Group")["_is_adult"].transform("max") > 0).astype(int)

    # 3. OtherCryoRate: 留一法同伴休眠率（无已知同伴或独行时为 NaN）
    cryo_known = out["CryoSleep"].notna().astype(int)
    cryo_true = (out["CryoSleep"] == True).fillna(False).astype(int)
    out["_cryo_known"] = cryo_known
    out["_cryo_true"] = cryo_true
    other_known = out.groupby("Group")["_cryo_known"].transform("sum") - cryo_known
    other_true = out.groupby("Group")["_cryo_true"].transform("sum") - cryo_true
    out["OtherCryoRate"] = np.where(
        other_known > 0,
        other_true / np.maximum(other_known, 1),
        np.nan,
    )

    # 4. OtherTotalSpendLog: 留一法同伴对数总消费 log1p(sum_group_spend - self_spend)
    total_spend = pd.to_numeric(out["TotalSpend"], errors="coerce").fillna(0.0)
    out["_total_spend"] = total_spend
    grp_spend_sum = out.groupby("Group")["_total_spend"].transform("sum")
    other_spend = np.maximum(0.0, grp_spend_sum - total_spend)
    out["OtherTotalSpendLog"] = np.log1p(other_spend)

    # 5. GroupMultiCabin: 同组是否跨越多个非空 Cabin (0/1)
    cabin_nunique = out.groupby("Group")["Cabin"].transform(lambda s: s.dropna().nunique())
    out["GroupMultiCabin"] = (cabin_nunique > 1).astype(int)

    out = out.drop(columns=["_is_child", "_is_adult", "_cryo_known", "_cryo_true", "_total_spend"])
    return out


def add_fold_fit_features(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    严格仅在 X_tr 上拟合折内特征并变换 X_tr / X_va / X_te：
    - CabinNumRelInDeck: 折内统计各 Deck 的 CabinNum 最大值归一化
    - DeckSideFreq, HomeDestFreq: 折内统计高信息组合类别频次（未见类别填 0）
    """
    X_tr, X_va, X_te = X_tr.copy(), X_va.copy(), X_te.copy()

    deck_max = X_tr.groupby("Deck", dropna=True)["CabinNum"].max()
    global_max = float(X_tr["CabinNum"].max())
    assert np.isfinite(global_max) and global_max > 0, "Invalid global CabinNum max"

    deck_side_counts = X_tr["Deck_Side"].astype(str).value_counts()
    home_dest_counts = X_tr["HomePlanet_Destination"].astype(str).value_counts()

    for df in (X_tr, X_va, X_te):
        denom = df["Deck"].map(deck_max).astype(float).fillna(global_max)
        denom = denom.where(denom > 0, global_max)
        df["CabinNumRelInDeck"] = df["CabinNum"] / denom

        df["DeckSideFreq"] = (
            df["Deck_Side"].astype(str).map(deck_side_counts).fillna(0.0).astype(float)
        )
        df["HomeDestFreq"] = (
            df["HomePlanet_Destination"].astype(str).map(home_dest_counts).fillna(0.0).astype(float)
        )

    return X_tr, X_va, X_te


def compute_diagnostics(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    tr_fe: pd.DataFrame,
    p006: np.ndarray | None,
    p007: np.ndarray | None,
    p005c: np.ndarray | None,
) -> dict[str, Any]:
    """计算 Deck G、Deck G & CryoSleep=True、边界带准确率与跨模型相关度。"""
    deck_g_mask = (tr_fe["Deck"] == "G").to_numpy()
    deck_g_cryo_mask = ((tr_fe["Deck"] == "G") & (tr_fe["CryoSleep"] == True)).to_numpy()

    deck_g_acc = float(accuracy_score(y_true[deck_g_mask], oof_probs[deck_g_mask] >= 0.5))
    deck_g_cryo_acc = float(
        accuracy_score(y_true[deck_g_cryo_mask], oof_probs[deck_g_cryo_mask] >= 0.5)
    )

    if p005c is not None:
        boundary_mask = (p005c >= 0.35) & (p005c <= 0.65)
    else:
        boundary_mask = (oof_probs >= 0.35) & (oof_probs <= 0.65)
    boundary_acc = float(accuracy_score(y_true[boundary_mask], oof_probs[boundary_mask] >= 0.5))

    corr_006 = float(np.corrcoef(oof_probs, p006)[0, 1]) if p006 is not None else None
    corr_007 = float(np.corrcoef(oof_probs, p007)[0, 1]) if p007 is not None else None
    return {
        "deck_g_acc": deck_g_acc,
        "deck_g_cryo_acc": deck_g_cryo_acc,
        "boundary_035_065_acc": boundary_acc,
        "oof_corr_vs_exp006": corr_006,
        "oof_corr_vs_exp007": corr_007,
    }


def evaluate_xgb_cv(
    tag: str,
    tr_fe: pd.DataFrame,
    te_fe: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    feature_cols: list[str],
    cat_cols: list[str],
    xgb_params: dict[str, Any],
    seeds: list[int],
    p006: np.ndarray | None,
    p007: np.ndarray | None,
    p005c: np.ndarray | None,
    verbose_folds: bool = False,
) -> dict[str, Any]:
    """执行统一 5-Fold StratifiedGroupKFold 评估并返回完整指标与预测。"""
    active_cats = [c for c in cat_cols if c in feature_cols]
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # 仅保留构建折内特征所需的辅助列与当前特征列
    aux_cols = ["Deck", "CabinNum", "Deck_Side", "HomePlanet_Destination"]
    needed_cols = list(dict.fromkeys(feature_cols + aux_cols))

    oof_probs = np.zeros(len(tr_fe), dtype=float)
    test_probs = np.zeros(len(te_fe), dtype=float)
    fold_scores: list[float] = []
    fold_train_accs: list[float] = []
    fold_best_iters: list[int] = []
    feature_gains = np.zeros(len(feature_cols), dtype=float)

    X_all = tr_fe[needed_cols].copy()
    X_test_base = te_fe[needed_cols].copy()

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_all, y, groups), start=1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "Group leakage detected!"

        X_tr_raw, y_tr = X_all.iloc[tr_idx], y[tr_idx]
        X_va_raw, y_va = X_all.iloc[va_idx], y[va_idx]

        X_tr_f, X_va_f, X_te_f = add_fold_fit_features(X_tr_raw, X_va_raw, X_test_base)
        X_tr_f = X_tr_f[feature_cols]
        X_va_f = X_va_f[feature_cols]
        X_te_f = X_te_f[feature_cols]

        X_tr_f, X_va_f, X_te_f = encode_categoricals_per_fold(
            X_tr_f, X_va_f, X_te_f, active_cats
        )

        tr_prob = np.zeros(len(X_tr_f), dtype=float)
        va_prob = np.zeros(len(X_va_f), dtype=float)
        te_prob = np.zeros(len(X_te_f), dtype=float)
        seed_iters: list[int] = []

        for seed in seeds:
            model = xgb.XGBClassifier(**xgb_params, random_state=seed)
            model.fit(
                X_tr_f,
                y_tr,
                eval_set=[(X_va_f, y_va)],
                verbose=False,
            )
            tr_prob += model.predict_proba(X_tr_f)[:, 1] / len(seeds)
            va_prob += model.predict_proba(X_va_f)[:, 1] / len(seeds)
            te_prob += model.predict_proba(X_te_f)[:, 1] / len(seeds)
            seed_iters.append(int(model.best_iteration))

            gain_dict = model.get_booster().get_score(importance_type="gain")
            for i, col in enumerate(feature_cols):
                feature_gains[i] += gain_dict.get(col, 0.0) / (N_SPLITS * len(seeds))

        oof_probs[va_idx] = va_prob
        test_probs += te_prob / N_SPLITS

        fold_tr_acc = float(accuracy_score(y_tr, tr_prob >= 0.5))
        fold_va_acc = float(accuracy_score(y_va, va_prob >= 0.5))
        fold_va_loss = float(log_loss(y_va, va_prob))
        mean_iter = int(round(float(np.mean(seed_iters))))

        fold_train_accs.append(fold_tr_acc)
        fold_scores.append(fold_va_acc)
        fold_best_iters.append(mean_iter)
        if verbose_folds:
            print(
                f"  Fold {fold} | avg_iter={mean_iter:4d} | "
                f"tr_acc={fold_tr_acc:.5f} | va_acc={fold_va_acc:.5f} | va_loss={fold_va_loss:.5f}"
            )

    train_acc = float(np.mean(fold_train_accs))
    oof_acc = float(accuracy_score(y, oof_probs >= 0.5))
    oof_logloss = float(log_loss(y, oof_probs))
    train_val_gap = float(train_acc - oof_acc)
    fold_mean = float(np.mean(fold_scores))
    fold_std = float(np.std(fold_scores))
    test_pos_rate = float((test_probs >= 0.5).mean())

    diag = compute_diagnostics(y, oof_probs, tr_fe, p006, p007, p005c)

    print(
        f"[{tag}] feats={len(feature_cols):2d} | OOF Acc={oof_acc:.5f} | "
        f"LogLoss={oof_logloss:.5f} | Gap={train_val_gap:.5f} ({'PASS' if train_val_gap <= GAP_LIMIT else 'FAIL'}) | "
        f"DeckG={diag['deck_g_acc']:.5f} | DeckGCryo={diag['deck_g_cryo_acc']:.5f} | "
        f"Bnd={diag['boundary_035_065_acc']:.5f} | r006={diag['oof_corr_vs_exp006']:.5f}"
    )

    return {
        "tag": tag,
        "num_features": len(feature_cols),
        "feature_cols": list(feature_cols),
        "active_cats": active_cats,
        "train_acc": train_acc,
        "oof_acc": oof_acc,
        "oof_logloss": oof_logloss,
        "train_val_gap": train_val_gap,
        "overfitting_gate_passed": bool(train_val_gap <= GAP_LIMIT),
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "fold_scores": fold_scores,
        "fold_best_iters": fold_best_iters,
        "test_pos_rate": test_pos_rate,
        "feature_gains": feature_gains,
        "oof_probs": oof_probs,
        "test_probs": test_probs,
        **diag,
    }


def _summarize_record(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "tag": res["tag"],
        "num_features": res["num_features"],
        "oof_acc": round(res["oof_acc"], 6),
        "oof_logloss": round(res["oof_logloss"], 6),
        "train_acc": round(res["train_acc"], 6),
        "train_val_gap": round(res["train_val_gap"], 6),
        "overfitting_gate_passed": res["overfitting_gate_passed"],
        "deck_g_acc": round(res["deck_g_acc"], 6),
        "deck_g_cryo_acc": round(res["deck_g_cryo_acc"], 6),
        "boundary_035_065_acc": round(res["boundary_035_065_acc"], 6),
        "oof_corr_vs_exp006": round(res["oof_corr_vs_exp006"], 6)
        if res["oof_corr_vs_exp006"] is not None
        else None,
        "oof_corr_vs_exp007": round(res["oof_corr_vs_exp007"], 6)
        if res["oof_corr_vs_exp007"] is not None
        else None,
    }


def main() -> None:
    train_raw, test_raw, _ = load_raw_data()
    tr_fe, te_fe = build_features(train_raw, test_raw, apply_logic_impute=True)

    # 校验 train 与 test 的 Group 零重叠（X-only 组内聚合安全前提）
    tr_groups = get_groups(tr_fe)
    te_groups = get_groups(te_fe)
    assert len(set(tr_groups) & set(te_groups)) == 0, "Train/Test Group overlap detected!"

    # 行级结构与非单调消费特征
    tr_fe = add_row_level_features(tr_fe)
    te_fe = add_row_level_features(te_fe)

    # 严格分别在 train_fe 与 test_fe 内部按 Group 独立聚合 X-only 同组同伴特征
    tr_fe = add_x_only_group_context(tr_fe)
    te_fe = add_x_only_group_context(te_fe)

    base_feats, base_cats = get_feature_sets()["exp005c_plus_spend_ratio"]
    y = tr_fe[TARGET_COL].astype(int).to_numpy()
    groups = tr_groups

    # 读取已有基线 OOF 预测用于相关度与边界带评估
    p006 = np.load(OUT_DIR / "exp006_lgbm_reg_spatial_oof.npy") if (OUT_DIR / "exp006_lgbm_reg_spatial_oof.npy").exists() else None
    p007 = np.load(OUT_DIR / "exp007_catboost_oblivious_oof.npy") if (OUT_DIR / "exp007_catboost_oblivious_oof.npy").exists() else None
    p005c = np.load(OUT_DIR / "exp005c_plus_spend_ratio_oof.npy") if (OUT_DIR / "exp005c_plus_spend_ratio_oof.npy").exists() else None

    # ---------------------------------------------------------
    # 定义 3 组结构差异化正交特征集合用于 Stage 1 受控消融 (L005)
    # ---------------------------------------------------------
    group1_cols = ["GroupNum", "CabinNumRelInDeck", "Deck_Side", "FineAgeStageNum"]
    group2_cols = [
        "RoomServiceRatio",
        "FoodCourtRatio",
        "ShoppingMallRatio",
        "SpaRatio",
        "SpendEntropy",
    ]
    group3_ctx_cols = [
        "GroupNumChildren",
        "GroupHasAdult",
        "OtherCryoRate",
        "OtherTotalSpendLog",
        "GroupMultiCabin",
    ]
    group3_core_ctx_cols = [
        "GroupNumChildren",
        "GroupHasAdult",
        "OtherCryoRate",
        "OtherTotalSpendLog",
    ]
    group3_freq_cols = ["DeckSideFreq", "HomeDestFreq"]

    all_cats = list(base_cats) + ["Deck_Side"]

    ablation_candidates: list[tuple[str, list[str]]] = [
        ("B0_spatial_age", list(base_feats) + group1_cols),
        ("B1_plus_spend_struct", list(base_feats) + group1_cols + group2_cols),
        ("B2a_plus_groupctx", list(base_feats) + group1_cols + group2_cols + group3_ctx_cols),
        ("B2b_plus_freq", list(base_feats) + group1_cols + group2_cols + group3_freq_cols),
        (
            "B2_full_groupctx_freq",
            list(base_feats) + group1_cols + group2_cols + group3_ctx_cols + group3_freq_cols,
        ),
        (
            "B2c_core_ctx_freq",
            list(base_feats) + group1_cols + group2_cols + group3_core_ctx_cols + group3_freq_cols,
        ),
        (
            "B2d_core_ctx_only",
            list(base_feats) + group1_cols + group2_cols + group3_core_ctx_cols,
        ),
    ]

    stage1_base_params: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "grow_policy": "depthwise",
        "enable_categorical": True,
        "max_cat_to_onehot": 12,
        "n_estimators": 3000,
        "learning_rate": 0.02,
        "max_depth": 5,
        "min_child_weight": 10,
        "gamma": 0.10,
        "subsample": 0.80,
        "colsample_bytree": 0.65,
        "colsample_bylevel": 0.75,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
        "early_stopping_rounds": 120,
        "n_jobs": 4,
        "nthread": 4,
    }

    print("=" * 72)
    print("Stage 1: Controlled Feature Ablation on Fixed Moderate-Reg XGBoost Base")
    print("=" * 72)
    ablation_results: list[dict[str, Any]] = []
    for tag, feats in ablation_candidates:
        # 占位确保列存在（CabinNumRelInDeck, DeckSideFreq, HomeDestFreq 在折内覆盖）
        for col in ("CabinNumRelInDeck", "DeckSideFreq", "HomeDestFreq"):
            if col not in tr_fe.columns:
                tr_fe[col] = np.nan
                te_fe[col] = np.nan
        res = evaluate_xgb_cv(
            tag=tag,
            tr_fe=tr_fe,
            te_fe=te_fe,
            y=y,
            groups=groups,
            feature_cols=feats,
            cat_cols=all_cats,
            xgb_params=stage1_base_params,
            seeds=ABLATION_SEEDS,
            p006=p006,
            p007=p007,
            p005c=p005c,
        )
        ablation_results.append(res)

    # 选择阶段1最优特征集：严格合规 (gap <= 0.055)，优先满足 r006 < 0.990 且 OOF LogLoss 最优
    compliant_s1 = [r for r in ablation_results if r["overfitting_gate_passed"]]
    pool_s1 = compliant_s1 if compliant_s1 else ablation_results
    decorr_s1 = [
        r for r in pool_s1 if (r["oof_corr_vs_exp006"] is not None and r["oof_corr_vs_exp006"] < 0.990)
    ]
    select_pool_s1 = decorr_s1 if decorr_s1 else pool_s1
    best_s1 = min(select_pool_s1, key=lambda r: (round(r["oof_logloss"], 6), -round(r["oof_acc"], 6)))

    selected_feats = best_s1["feature_cols"]
    print("-" * 72)
    print(
        f"Stage 1 Winner: {best_s1['tag']} ({best_s1['num_features']} feats) | "
        f"OOF Acc={best_s1['oof_acc']:.5f} | LogLoss={best_s1['oof_logloss']:.5f} | "
        f"r006={best_s1['oof_corr_vs_exp006']:.5f}"
    )

    # ---------------------------------------------------------
    # Stage 2: 结构多样性与容量精调 (G1-G4)
    # ---------------------------------------------------------
    common_s2 = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "enable_categorical": True,
        "max_cat_to_onehot": 12,
        "n_estimators": 3000,
        "learning_rate": 0.02,
        "subsample": 0.80,
        "early_stopping_rounds": 120,
        "n_jobs": 4,
        "nthread": 4,
    }
    stage2_configs: list[tuple[str, dict[str, Any]]] = [
        (
            "G1_depthwise_d5_mcw8",
            {
                **common_s2,
                "grow_policy": "depthwise",
                "max_depth": 5,
                "min_child_weight": 8,
                "gamma": 0.06,
                "reg_alpha": 0.3,
                "reg_lambda": 4.5,
                "colsample_bytree": 0.65,
                "colsample_bylevel": 0.75,
            },
        ),
        (
            "G2_depthwise_d5_mcw12",
            {
                **common_s2,
                "grow_policy": "depthwise",
                "max_depth": 5,
                "min_child_weight": 12,
                "gamma": 0.12,
                "reg_alpha": 0.6,
                "reg_lambda": 6.5,
                "colsample_bytree": 0.60,
                "colsample_bylevel": 0.75,
            },
        ),
        (
            "G3_lossguide_l20_d6",
            {
                **common_s2,
                "grow_policy": "lossguide",
                "max_leaves": 20,
                "max_depth": 6,
                "min_child_weight": 10,
                "gamma": 0.08,
                "reg_alpha": 0.4,
                "reg_lambda": 6.0,
                "colsample_bytree": 0.65,
                "colsample_bylevel": 0.75,
            },
        ),
        (
            "G4_lossguide_l24_d6",
            {
                **common_s2,
                "grow_policy": "lossguide",
                "max_leaves": 24,
                "max_depth": 6,
                "min_child_weight": 12,
                "gamma": 0.10,
                "reg_alpha": 0.5,
                "reg_lambda": 8.0,
                "colsample_bytree": 0.60,
                "colsample_bylevel": 0.70,
            },
        ),
    ]

    print("\n" + "=" * 72)
    print(f"Stage 2: Structural Diversity & Capacity Tuning on {best_s1['tag']}")
    print("=" * 72)
    tuning_results: list[dict[str, Any]] = []
    config_map: dict[str, dict[str, Any]] = {}
    for cfg_name, cfg_params in stage2_configs:
        config_map[cfg_name] = cfg_params
        res = evaluate_xgb_cv(
            tag=cfg_name,
            tr_fe=tr_fe,
            te_fe=te_fe,
            y=y,
            groups=groups,
            feature_cols=selected_feats,
            cat_cols=all_cats,
            xgb_params=cfg_params,
            seeds=ABLATION_SEEDS,
            p006=p006,
            p007=p007,
            p005c=p005c,
        )
        tuning_results.append(res)

    # 筛选合规配置 (gap <= 0.055) 并优先满足 r006 < 0.990，按 LogLoss 最优（Acc 作平局决胜）排序
    compliant_s2 = [r for r in tuning_results if r["overfitting_gate_passed"]]
    assert len(compliant_s2) > 0, "No Stage 2 configuration passed overfitting_gate (gap <= 0.055)!"

    decorr_s2 = [
        r
        for r in compliant_s2
        if (r["oof_corr_vs_exp006"] is not None and r["oof_corr_vs_exp006"] < 0.990)
    ]
    ranked_s2 = sorted(
        decorr_s2 if decorr_s2 else compliant_s2,
        key=lambda r: (round(r["oof_logloss"], 6), -round(r["oof_acc"], 6)),
    )

    # ---------------------------------------------------------
    # Final 5-Seed Run + 二次过拟合门禁校验 (L004)
    # ---------------------------------------------------------
    print("\n" + "=" * 72)
    print("Stage 3: Final 5-Seed Bagging with Automatic Overfitting Gate Check")
    print("=" * 72)

    final_res: dict[str, Any] | None = None
    chosen_cfg_name: str = ""
    for cand in ranked_s2:
        cfg_name = cand["tag"]
        print(f"Running 5-seed final evaluation for candidate: {cfg_name}")
        res_5s = evaluate_xgb_cv(
            tag=f"{cfg_name}_5seed",
            tr_fe=tr_fe,
            te_fe=te_fe,
            y=y,
            groups=groups,
            feature_cols=selected_feats,
            cat_cols=all_cats,
            xgb_params=config_map[cfg_name],
            seeds=FINAL_SEEDS,
            p006=p006,
            p007=p007,
            p005c=p005c,
            verbose_folds=True,
        )
        if res_5s["overfitting_gate_passed"]:
            final_res = res_5s
            chosen_cfg_name = cfg_name
            break
        print(
            f"[GATE REJECT] {cfg_name}_5seed gap={res_5s['train_val_gap']:.5f} > {GAP_LIMIT}, "
            "falling back to next compliant candidate..."
        )

    if final_res is None:
        # 兜底收紧正则确保严格满足 train_val_gap <= 0.055
        fallback_cfg = dict(config_map[ranked_s2[-1]["tag"]])
        fallback_cfg["reg_lambda"] = float(fallback_cfg.get("reg_lambda", 6.0)) * 1.5
        fallback_cfg["min_child_weight"] = int(fallback_cfg.get("min_child_weight", 10)) + 4
        chosen_cfg_name = f"{ranked_s2[-1]['tag']}_tightened"
        final_res = evaluate_xgb_cv(
            tag=f"{chosen_cfg_name}_5seed",
            tr_fe=tr_fe,
            te_fe=te_fe,
            y=y,
            groups=groups,
            feature_cols=selected_feats,
            cat_cols=all_cats,
            xgb_params=fallback_cfg,
            seeds=FINAL_SEEDS,
            p006=p006,
            p007=p007,
            p005c=p005c,
            verbose_folds=True,
        )

    assert final_res["overfitting_gate_passed"], (
        f"Final model failed overfitting gate: gap={final_res['train_val_gap']:.5f}"
    )

    oof_probs = final_res["oof_probs"]
    test_probs = final_res["test_probs"]

    # 输出校验
    assert len(oof_probs) == 8693 and len(oof_probs) == len(train_raw)
    assert len(test_probs) == 4277 and len(test_probs) == len(test_raw)
    assert np.isfinite(oof_probs).all() and (oof_probs >= 0.0).all() and (oof_probs <= 1.0).all()
    assert np.isfinite(test_probs).all() and (test_probs >= 0.0).all() and (test_probs <= 1.0).all()

    print("-" * 72)
    print(f"[{EXP_ID}] Selected Feature Set : {best_s1['tag']} ({len(selected_feats)} features)")
    print(f"[{EXP_ID}] Selected Config      : {chosen_cfg_name} (5-seed bagging)")
    print(f"[{EXP_ID}] Train Accuracy       : {final_res['train_acc']:.5f}")
    print(f"[{EXP_ID}] OOF Accuracy         : {final_res['oof_acc']:.5f}")
    print(f"[{EXP_ID}] OOF LogLoss          : {final_res['oof_logloss']:.5f}")
    print(f"[{EXP_ID}] Train-Val Gap        : {final_res['train_val_gap']:+.5f} (gate <= {GAP_LIMIT})")
    print(f"[{EXP_ID}] Fold Mean±Std        : {final_res['fold_mean']:.5f} ± {final_res['fold_std']:.5f}")
    print(f"[{EXP_ID}] Deck G Acc           : {final_res['deck_g_acc']:.5f}")
    print(f"[{EXP_ID}] Deck G & Cryo Acc    : {final_res['deck_g_cryo_acc']:.5f}")
    print(f"[{EXP_ID}] Boundary [0.35,0.65] : {final_res['boundary_035_065_acc']:.5f}")
    print(f"[{EXP_ID}] Corr vs exp006 (LGBM): {final_res['oof_corr_vs_exp006']:.5f}")
    print(f"[{EXP_ID}] Corr vs exp007 (CB)  : {final_res['oof_corr_vs_exp007']:.5f}")
    print(f"[{EXP_ID}] Test True%           : {final_res['test_pos_rate']:.4f}")

    imp_df = pd.DataFrame(
        {"feature": selected_feats, "gain": final_res["feature_gains"]}
    ).sort_values("gain", ascending=False)
    print("\nTop 15 Features (by mean gain):")
    print(imp_df.head(15).to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PROJECT_DIR / OOF_PATH, oof_probs)
    np.save(PROJECT_DIR / TEST_PATH, test_probs)

    result_payload = {
        "exp_id": EXP_ID,
        "round": ROUND_NUM,
        "script_path": SCRIPT_PATH,
        "model_family": "xgboost",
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
        "oof_corr_vs_exp006": round(final_res["oof_corr_vs_exp006"], 6)
        if final_res["oof_corr_vs_exp006"] is not None
        else None,
        "oof_corr_vs_exp007": round(final_res["oof_corr_vs_exp007"], 6)
        if final_res["oof_corr_vs_exp007"] is not None
        else None,
        "num_features": len(selected_feats),
        "selected_feature_set": best_s1["tag"],
        "selected_config": chosen_cfg_name,
        "selected_features": selected_feats,
        "ablation_summary": [_summarize_record(r) for r in ablation_results],
        "tuning_summary": [_summarize_record(r) for r in tuning_results],
        "notes": (
            f"Diverse XGBoost ({chosen_cfg_name}, max_cat_to_onehot=12, 5-seed bagging) on "
            f"{best_s1['tag']} ({len(selected_feats)} features, raw spend scale preserved). "
            f"Avg best_iter per fold={final_res['fold_best_iters']}."
        ),
        "oof_path": OOF_PATH,
        "test_path": TEST_PATH,
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved OOF -> {OOF_PATH}\nSaved Test -> {TEST_PATH}\nSaved Result -> {RESULT_PATH}")


if __name__ == "__main__":
    main()
