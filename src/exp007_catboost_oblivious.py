"""
exp007_catboost_oblivious: 对称树 CatBoost + 原生 Ordered CTR + 粗粒度空间/交互特征

假设与设计：
- 复用 src/features.py 的 build_features(..., apply_logic_impute=True) 与 exp005c 25 维基准特征
- 仅新增 4 个行级确定性正交特征（GroupNum, Deck_Side, HomePlanet_Destination, CabinRegion），共 29 维特征
- 所有 9 个类别特征以字符串（缺失填充 '__MISSING__'）直接传入 CatBoost Pool，由原生 Ordered CTR 与自动组合处理
- 严格遵守 StratifiedGroupKFold(5, shuffle=True, random_state=42) 零泄漏切分与折内 3 种子平均
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json
from pathlib import Path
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

EXP_ID = "exp007_catboost_oblivious"
ROUND_NUM = 1
SCRIPT_PATH = "src/exp007_catboost_oblivious.py"
SEEDS = [42, 1024, 2025]
RESULT_PATH = PROJECT_DIR / "multi_agent" / "state" / f"round_{ROUND_NUM}_{EXP_ID}_result.json"

NEW_CAT_COLS = ["Deck_Side", "HomePlanet_Destination", "CabinRegion"]
NEW_NUM_COLS = ["GroupNum"]


def _to_clean_str(series: pd.Series) -> pd.Series:
    return series.where(series.notna(), "__MISSING__").astype(str)


def add_exp007_features(df: pd.DataFrame) -> pd.DataFrame:
    """在 exp005c 特征基础上添加 4 个零泄漏行级正交特征。"""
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


def run_experiment() -> dict:
    train_raw, test_raw, _ = load_raw_data()
    tr_fe, te_fe = build_features(train_raw, test_raw, apply_logic_impute=True)
    tr_fe = add_exp007_features(tr_fe)
    te_fe = add_exp007_features(te_fe)

    base_feats, base_cats = get_feature_sets()["exp005c_plus_spend_ratio"]
    feature_cols = base_feats + NEW_NUM_COLS + NEW_CAT_COLS
    cat_cols = base_cats + NEW_CAT_COLS
    assert len(feature_cols) == 29, f"Expected 29 features, got {len(feature_cols)}"
    assert len(cat_cols) == 9, f"Expected 9 cat features, got {len(cat_cols)}"

    X, X_test = prepare_catboost_frames(tr_fe, te_fe, feature_cols, cat_cols)
    y = tr_fe[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(train_raw)

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_probs = np.zeros(len(tr_fe), dtype=np.float64)
    test_probs = np.zeros(len(te_fe), dtype=np.float64)
    fold_scores: list[float] = []
    fold_train_accs: list[float] = []
    importances = np.zeros(len(feature_cols), dtype=np.float64)

    test_pool = Pool(X_test, cat_features=cat_cols)

    print(
        f"=== Running {EXP_ID} | features={len(feature_cols)} "
        f"(cat={len(cat_cols)}) | seeds={SEEDS} ==="
    )

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "Group leakage detected!"

        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols)
        va_pool = Pool(X_va, y_va, cat_features=cat_cols)

        fold_tr_prob = np.zeros(len(tr_idx), dtype=np.float64)
        fold_va_prob = np.zeros(len(va_idx), dtype=np.float64)
        fold_te_prob = np.zeros(len(X_test), dtype=np.float64)
        best_iters: list[int] = []

        for seed in SEEDS:
            model = CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="Logloss",
                iterations=3000,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=10.0,
                random_strength=2.0,
                bagging_temperature=0.8,
                rsm=0.80,
                one_hot_max_size=10,
                early_stopping_rounds=120,
                thread_count=4,
                allow_writing_files=False,
                verbose=False,
                random_seed=seed,
            )
            model.fit(tr_pool, eval_set=va_pool, use_best_model=True)

            fold_tr_prob += model.predict_proba(tr_pool)[:, 1] / len(SEEDS)
            fold_va_prob += model.predict_proba(va_pool)[:, 1] / len(SEEDS)
            fold_te_prob += model.predict_proba(test_pool)[:, 1] / len(SEEDS)
            best_iters.append(int(model.get_best_iteration()))
            importances += model.get_feature_importance(tr_pool) / (N_SPLITS * len(SEEDS))

        oof_probs[va_idx] = fold_va_prob
        test_probs += fold_te_prob / N_SPLITS

        tr_acc = float(accuracy_score(y_tr, fold_tr_prob >= 0.5))
        va_acc = float(accuracy_score(y_va, fold_va_prob >= 0.5))
        va_ll = float(log_loss(y_va, fold_va_prob))
        fold_train_accs.append(tr_acc)
        fold_scores.append(va_acc)
        print(
            f"Fold {fold} | best_iters={best_iters} | "
            f"train_acc={tr_acc:.5f} | val_acc={va_acc:.5f} | val_logloss={va_ll:.5f}"
        )

    assert len(oof_probs) == 8693, f"Unexpected oof length: {len(oof_probs)}"
    assert len(test_probs) == 4277, f"Unexpected test length: {len(test_probs)}"
    assert np.isfinite(oof_probs).all(), "oof_probs contains NaN/Inf"
    assert np.isfinite(test_probs).all(), "test_probs contains NaN/Inf"

    train_acc = float(np.mean(fold_train_accs))
    oof_acc = float(accuracy_score(y, oof_probs >= 0.5))
    oof_logloss = float(log_loss(y, oof_probs))
    fold_mean = float(np.mean(fold_scores))
    fold_std = float(np.std(fold_scores))
    train_val_gap = float(train_acc - oof_acc)
    test_pos_rate = float((test_probs >= 0.5).mean())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = OUT_DIR / f"{EXP_ID}_oof.npy"
    test_path = OUT_DIR / f"{EXP_ID}_test.npy"
    np.save(oof_path, oof_probs)
    np.save(test_path, test_probs)

    imp_df = pd.DataFrame({"feature": feature_cols, "importance": importances}).sort_values(
        "importance", ascending=False
    )

    print("-" * 64)
    print(f"[{EXP_ID}] OOF Accuracy  : {oof_acc:.5f}")
    print(f"[{EXP_ID}] OOF LogLoss   : {oof_logloss:.5f}")
    print(f"[{EXP_ID}] Train Accuracy: {train_acc:.5f}")
    print(f"[{EXP_ID}] Train-Val Gap : {train_val_gap:+.5f}")
    print(f"[{EXP_ID}] Fold Mean±Std : {fold_mean:.5f} ± {fold_std:.5f}")
    print(f"[{EXP_ID}] Test True%    : {test_pos_rate:.4f}")
    print("\nTop 10 Features (CatBoost PredictionValuesChange):")
    print(imp_df.head(10).to_string(index=False))

    result = {
        "exp_id": EXP_ID,
        "round": ROUND_NUM,
        "script_path": SCRIPT_PATH,
        "model_family": "catboost",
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
            "Oblivious Tree CatBoost (depth=6, l2_leaf_reg=10, rsm=0.8, random_strength=2, "
            "bagging_temperature=0.8, thread_count=4) with 3-seed bagging per fold and "
            "9 native categoricals (including Deck_Side, HomePlanet_Destination, CabinRegion) "
            "+ GroupNum."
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
