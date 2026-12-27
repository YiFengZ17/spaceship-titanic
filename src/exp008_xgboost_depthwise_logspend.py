"""
exp008_xgboost_depthwise_logspend:
强正则 Depth-wise XGBoost + log1p 消费变换 + 4 个正交空间/消费对比特征 + 折内 5 种子 Bagging。
"""

from __future__ import annotations

import json
import os

# 严格限制底层线程数 <= 4，防止 OpenMP 线程过载 (L000)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

from pathlib import Path
import sys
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
from features import build_features, get_feature_sets

EXP_ID = "exp008_xgboost_depthwise_logspend"
ROUND_NUM = 1
SCRIPT_PATH = f"src/{EXP_ID}.py"
OOF_PATH = f"outputs/{EXP_ID}_oof.npy"
TEST_PATH = f"outputs/{EXP_ID}_test.npy"
RESULT_PATH = PROJECT_DIR / "multi_agent" / "state" / f"round_{ROUND_NUM}_{EXP_ID}_result.json"

LOG_SPEND_COLS = [
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck",
    "TotalSpend",
    "LuxurySpend",
    "BasicSpend",
]
SEEDS = [42, 1024, 2025, 777, 9999]


def add_exp008_static_features(df: pd.DataFrame) -> pd.DataFrame:
    """原位 log1p 压缩右偏金额列，并构建 3 个零泄漏静态正交特征（第 4 个折内计算）。"""
    out = df.copy()

    # 原位 log1p 变换，保留原始 NaN 以复用 XGBoost 原生缺失方向学习
    for col in LOG_SPEND_COLS:
        vals = pd.to_numeric(out[col], errors="coerce").astype(float)
        assert (vals.dropna() >= 0).all(), f"Negative value in {col}"
        out[col] = np.log1p(vals)

    # 1. LogBasicMinusLuxury = log1p(BasicSpend) - log1p(LuxurySpend)
    out["LogBasicMinusLuxury"] = out["BasicSpend"] - out["LuxurySpend"]

    # 2. GroupNum: PassengerId 前缀转整数 (0% 缺失纵向坐标)
    out["GroupNum"] = out["Group"].astype(int)

    # 3. Deck_Side: Deck + '_' + Side 拼接类别特征
    out["Deck_Side"] = (
        out["Deck"].fillna("__MISSING__").astype(str)
        + "_"
        + out["Side"].fillna("__MISSING__").astype(str)
    )
    return out


def add_cabin_rel_in_deck_per_fold(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """在每折 X_tr 内统计各 Deck 的 CabinNum 最大值，再映射到 X_tr / X_va / X_te（零泄漏）。"""
    X_tr, X_va, X_te = X_tr.copy(), X_va.copy(), X_te.copy()

    deck_max = X_tr.groupby("Deck", dropna=True)["CabinNum"].max()
    global_max = float(X_tr["CabinNum"].max())
    assert np.isfinite(global_max) and global_max > 0, "Invalid global CabinNum max"

    for df in (X_tr, X_va, X_te):
        denom = df["Deck"].map(deck_max).astype(float).fillna(global_max)
        denom = denom.where(denom > 0, global_max)
        df["CabinNumRelInDeck"] = df["CabinNum"] / denom

    return X_tr, X_va, X_te


def main() -> None:
    train_raw, test_raw, _ = load_raw_data()
    tr_fe, te_fe = build_features(train_raw, test_raw, apply_logic_impute=True)

    base_feats, base_cats = get_feature_sets()["exp005c_plus_spend_ratio"]
    tr_fe = add_exp008_static_features(tr_fe)
    te_fe = add_exp008_static_features(te_fe)

    new_num_cols = ["LogBasicMinusLuxury", "GroupNum", "CabinNumRelInDeck"]
    new_cat_cols = ["Deck_Side"]
    feature_cols = list(base_feats) + new_num_cols + new_cat_cols
    cat_cols = list(base_cats) + new_cat_cols
    assert len(feature_cols) == 29, f"Expected 29 features, got {len(feature_cols)}"

    # 先预置占位列，确保列顺序一致；CabinNumRelInDeck 会在每折内由 X_tr 覆盖计算
    tr_fe["CabinNumRelInDeck"] = np.nan
    te_fe["CabinNumRelInDeck"] = np.nan

    X = tr_fe[feature_cols].copy()
    y = tr_fe[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(tr_fe)
    X_test_base = te_fe[feature_cols].copy()

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_probs = np.zeros(len(tr_fe), dtype=float)
    test_probs = np.zeros(len(te_fe), dtype=float)
    fold_scores: list[float] = []
    fold_train_accs: list[float] = []
    fold_best_iters: list[int] = []
    feature_gains = np.zeros(len(feature_cols), dtype=float)

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "grow_policy": "depthwise",
        "enable_categorical": True,
        "max_cat_to_onehot": 6,
        "n_estimators": 2500,
        "learning_rate": 0.02,
        "max_depth": 4,
        "min_child_weight": 18,
        "gamma": 0.25,
        "subsample": 0.80,
        "colsample_bytree": 0.70,
        "colsample_bylevel": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "early_stopping_rounds": 100,
        "n_jobs": 4,
    }

    print(
        f"=== Running {EXP_ID} | features={len(feature_cols)} "
        f"(cat={len(cat_cols)}) | seeds={len(SEEDS)} ==="
    )

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "Group leakage detected!"

        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        X_tr, X_va, X_te = add_cabin_rel_in_deck_per_fold(X_tr, X_va, X_test_base)
        X_tr, X_va, X_te = encode_categoricals_per_fold(X_tr, X_va, X_te, cat_cols)

        # 确保按统一的 feature_cols 顺序传入模型
        X_tr = X_tr[feature_cols]
        X_va = X_va[feature_cols]
        X_te = X_te[feature_cols]

        tr_prob = np.zeros(len(X_tr), dtype=float)
        va_prob = np.zeros(len(X_va), dtype=float)
        te_prob = np.zeros(len(X_te), dtype=float)
        seed_iters = []

        for seed in SEEDS:
            model = xgb.XGBClassifier(**xgb_params, random_state=seed)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                verbose=False,
            )
            tr_prob += model.predict_proba(X_tr)[:, 1] / len(SEEDS)
            va_prob += model.predict_proba(X_va)[:, 1] / len(SEEDS)
            te_prob += model.predict_proba(X_te)[:, 1] / len(SEEDS)
            seed_iters.append(int(model.best_iteration))

            gain_dict = model.get_booster().get_score(importance_type="gain")
            for i, col in enumerate(feature_cols):
                feature_gains[i] += gain_dict.get(col, 0.0) / (N_SPLITS * len(SEEDS))

        oof_probs[va_idx] = va_prob
        test_probs += te_prob / N_SPLITS

        fold_tr_acc = float(accuracy_score(y_tr, tr_prob >= 0.5))
        fold_va_acc = float(accuracy_score(y_va, va_prob >= 0.5))
        fold_va_loss = float(log_loss(y_va, va_prob))
        mean_iter = int(round(float(np.mean(seed_iters))))

        fold_train_accs.append(fold_tr_acc)
        fold_scores.append(fold_va_acc)
        fold_best_iters.append(mean_iter)
        print(
            f"Fold {fold} | avg_best_iter={mean_iter:4d} | "
            f"train_acc={fold_tr_acc:.5f} | val_acc={fold_va_acc:.5f} | val_logloss={fold_va_loss:.5f}"
        )

    assert len(oof_probs) == 8693 and len(oof_probs) == len(train_raw)
    assert len(test_probs) == 4277 and len(test_probs) == len(test_raw)
    assert np.isfinite(oof_probs).all(), "oof_probs contains NaN or Inf"
    assert np.isfinite(test_probs).all(), "test_probs contains NaN or Inf"

    train_acc = float(np.mean(fold_train_accs))
    oof_acc = float(accuracy_score(y, oof_probs >= 0.5))
    oof_logloss = float(log_loss(y, oof_probs))
    train_val_gap = float(train_acc - oof_acc)
    fold_mean = float(np.mean(fold_scores))
    fold_std = float(np.std(fold_scores))
    test_pos_rate = float((test_probs >= 0.5).mean())

    print("-" * 64)
    print(f"[{EXP_ID}] Train Accuracy : {train_acc:.5f}")
    print(f"[{EXP_ID}] OOF Accuracy   : {oof_acc:.5f}")
    print(f"[{EXP_ID}] OOF LogLoss    : {oof_logloss:.5f}")
    print(f"[{EXP_ID}] Train-Val Gap  : {train_val_gap:+.5f}")
    print(f"[{EXP_ID}] Fold Mean±Std  : {fold_mean:.5f} ± {fold_std:.5f}")
    print(f"[{EXP_ID}] Test True%     : {test_pos_rate:.4f}")

    imp_df = pd.DataFrame({"feature": feature_cols, "gain": feature_gains}).sort_values(
        "gain", ascending=False
    )
    print("\nTop 10 Features (by mean gain):")
    print(imp_df.head(10).to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PROJECT_DIR / OOF_PATH, oof_probs)
    np.save(PROJECT_DIR / TEST_PATH, test_probs)

    result = {
        "exp_id": EXP_ID,
        "round": ROUND_NUM,
        "script_path": SCRIPT_PATH,
        "model_family": "xgboost",
        "status": "success",
        "oof_acc": round(oof_acc, 6),
        "oof_logloss": round(oof_logloss, 6),
        "train_acc": round(train_acc, 6),
        "train_val_gap": round(train_val_gap, 6),
        "fold_mean": round(fold_mean, 6),
        "fold_std": round(fold_std, 6),
        "fold_scores": [round(s, 6) for s in fold_scores],
        "test_pos_rate": round(test_pos_rate, 6),
        "num_features": len(feature_cols),
        "notes": (
            f"Depth-wise XGBoost (max_depth=4, min_child_weight=18, gamma=0.25, reg_alpha=1.0, reg_lambda=10.0) "
            f"with in-place log1p spend + 4 orthogonal features (LogBasicMinusLuxury, GroupNum, CabinNumRelInDeck, Deck_Side) "
            f"and 5-seed per-fold bagging. Avg best_iter per fold={fold_best_iters}."
        ),
        "oof_path": OOF_PATH,
        "test_path": TEST_PATH,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved OOF to {OOF_PATH}, Test to {TEST_PATH}, Result JSON to {RESULT_PATH}")


if __name__ == "__main__":
    main()
