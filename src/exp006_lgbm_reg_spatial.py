"""
exp006_lgbm_reg_spatial:
强正则化 Leaf-wise LightGBM + 零泄漏空间相对位置与分段年龄/交互特征 + 折内 5-seed Bagging。
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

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

EXP_ID = "exp006_lgbm_reg_spatial"
ROUND_NUM = 1
SCRIPT_PATH = "src/exp006_lgbm_reg_spatial.py"
MODEL_FAMILY = "lightgbm"
SEEDS = [42, 1024, 2025, 777, 9999]

LGB_PARAMS: dict[str, object] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "n_estimators": 2500,
    "learning_rate": 0.02,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 50,
    "min_child_weight": 5.0,
    "min_split_gain": 0.02,
    "path_smooth": 10.0,
    "subsample": 0.80,
    "subsample_freq": 1,
    "colsample_bytree": 0.70,
    "reg_alpha": 1.0,
    "reg_lambda": 8.0,
    "n_jobs": 4,
    "num_threads": 4,
    "verbose": -1,
}


def add_deterministic_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加纯行级确定性特征: GroupNum, Deck_Side, AgeStage。"""
    out = df.copy()
    out["GroupNum"] = out["PassengerId"].str.split("_").str[0].astype(int)
    out["Deck_Side"] = (
        out["Deck"].fillna("__MISSING__").astype(str)
        + "_"
        + out["Side"].fillna("__MISSING__").astype(str)
    )

    age = out["Age"]
    age_stage = np.full(len(out), np.nan, dtype=float)
    age_stage[age <= 4] = 0.0
    age_stage[(age > 4) & (age <= 12)] = 1.0
    age_stage[(age > 12) & (age <= 18)] = 2.0
    age_stage[(age > 18) & (age <= 35)] = 3.0
    age_stage[age > 35] = 4.0
    out["AgeStage"] = age_stage
    return out


def add_fold_cabin_rel_in_deck(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """折内按 Deck 统计 CabinNum 最大值并计算相对位置 CabinNumRelInDeck（零泄漏）。"""
    X_tr, X_va, X_te = X_tr.copy(), X_va.copy(), X_te.copy()
    global_max = float(X_tr["CabinNum"].max())
    deck_max = X_tr.groupby("Deck")["CabinNum"].max().dropna()
    deck_max = deck_max.where(deck_max > 0, global_max)

    for df in (X_tr, X_va, X_te):
        denom = df["Deck"].map(deck_max).fillna(global_max)
        df["CabinNumRelInDeck"] = df["CabinNum"] / denom
    return X_tr, X_va, X_te


def main() -> None:
    train_raw, test_raw, _ = load_raw_data()
    tr_fe, te_fe = build_features(train_raw, test_raw, apply_logic_impute=True)

    tr_fe = add_deterministic_features(tr_fe)
    te_fe = add_deterministic_features(te_fe)

    base_feats, base_cats = get_feature_sets()["exp005c_plus_spend_ratio"]
    new_feats = ["GroupNum", "CabinNumRelInDeck", "Deck_Side", "AgeStage"]
    feature_cols = base_feats + new_feats
    cat_cols = base_cats + ["Deck_Side"]
    assert len(feature_cols) == 29, f"Expected 29 features, got {len(feature_cols)}"

    y = tr_fe[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(tr_fe)

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_probs = np.zeros(len(tr_fe), dtype=float)
    test_probs = np.zeros(len(te_fe), dtype=float)
    fold_scores: list[float] = []
    fold_train_accs: list[float] = []
    importances = np.zeros(len(feature_cols), dtype=float)

    print(
        f"=== Running {EXP_ID} | features={len(feature_cols)} (cat={len(cat_cols)}) | seeds={SEEDS} ==="
    )

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(tr_fe, y, groups), start=1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "Group leakage detected!"

        X_tr_raw, y_tr = tr_fe.iloc[tr_idx], y[tr_idx]
        X_va_raw, y_va = tr_fe.iloc[va_idx], y[va_idx]

        X_tr_sp, X_va_sp, X_te_sp = add_fold_cabin_rel_in_deck(X_tr_raw, X_va_raw, te_fe)
        X_tr, X_va, X_te = encode_categoricals_per_fold(
            X_tr_sp[feature_cols],
            X_va_sp[feature_cols],
            X_te_sp[feature_cols],
            cat_cols,
        )

        tr_prob = np.zeros(len(X_tr), dtype=float)
        va_prob = np.zeros(len(X_va), dtype=float)
        te_prob = np.zeros(len(X_te), dtype=float)
        best_iters: list[int] = []

        for seed in SEEDS:
            params = dict(LGB_PARAMS, random_state=seed)
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
            )
            tr_prob += model.predict_proba(X_tr)[:, 1] / len(SEEDS)
            va_prob += model.predict_proba(X_va)[:, 1] / len(SEEDS)
            te_prob += model.predict_proba(X_te)[:, 1] / len(SEEDS)
            best_iters.append(int(model.best_iteration_))
            importances += model.booster_.feature_importance(importance_type="gain") / (
                N_SPLITS * len(SEEDS)
            )

        oof_probs[va_idx] = va_prob
        test_probs += te_prob / N_SPLITS

        fold_tr_acc = float(accuracy_score(y_tr, tr_prob >= 0.5))
        fold_va_acc = float(accuracy_score(y_va, va_prob >= 0.5))
        fold_va_loss = float(log_loss(y_va, va_prob))
        fold_train_accs.append(fold_tr_acc)
        fold_scores.append(fold_va_acc)
        print(
            f"Fold {fold} | avg_best_iter={np.mean(best_iters):6.1f} | "
            f"tr_acc={fold_tr_acc:.5f} | va_acc={fold_va_acc:.5f} | va_logloss={fold_va_loss:.5f}"
        )

    assert len(oof_probs) == 8693, f"Invalid OOF length: {len(oof_probs)}"
    assert len(test_probs) == 4277, f"Invalid Test length: {len(test_probs)}"
    assert np.isfinite(oof_probs).all(), "OOF contains NaN or Inf!"
    assert np.isfinite(test_probs).all(), "Test contains NaN or Inf!"

    train_acc = float(np.mean(fold_train_accs))
    oof_acc = float(accuracy_score(y, oof_probs >= 0.5))
    oof_logloss = float(log_loss(y, oof_probs))
    train_val_gap = float(train_acc - oof_acc)
    fold_mean = float(np.mean(fold_scores))
    fold_std = float(np.std(fold_scores))
    test_pos_rate = float((test_probs >= 0.5).mean())

    print("-" * 64)
    print(f"[{EXP_ID}] Train Acc    : {train_acc:.5f}")
    print(f"[{EXP_ID}] OOF Accuracy : {oof_acc:.5f}")
    print(f"[{EXP_ID}] OOF LogLoss  : {oof_logloss:.5f}")
    print(f"[{EXP_ID}] Train-Val Gap: {train_val_gap:+.5f}")
    print(f"[{EXP_ID}] Fold Mean±Std: {fold_mean:.5f} ± {fold_std:.5f}")
    print(f"[{EXP_ID}] Test True%   : {test_pos_rate:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = OUT_DIR / f"{EXP_ID}_oof.npy"
    test_path = OUT_DIR / f"{EXP_ID}_test.npy"
    np.save(oof_path, oof_probs)
    np.save(test_path, test_probs)

    imp_df = pd.DataFrame({"feature": feature_cols, "gain": importances}).sort_values(
        "gain", ascending=False
    )
    print("\nTop 12 Features (by gain):")
    print(imp_df.head(12).to_string(index=False))

    result_path = PROJECT_DIR / "multi_agent" / "state" / f"round_{ROUND_NUM}_{EXP_ID}_result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_payload = {
        "exp_id": EXP_ID,
        "round": ROUND_NUM,
        "script_path": SCRIPT_PATH,
        "model_family": MODEL_FAMILY,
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
            "Strong-regularized Leaf-wise LightGBM (num_leaves=15, max_depth=5, "
            "min_child_samples=50, path_smooth=10.0, L1=1.0, L2=8.0) with 5-seed fold bagging "
            "and 4 orthogonal spatial/age features (GroupNum, fold-fit CabinNumRelInDeck, "
            "Deck_Side, AgeStage)."
        ),
        "oof_path": str(Path("outputs") / f"{EXP_ID}_oof.npy"),
        "test_path": str(Path("outputs") / f"{EXP_ID}_test.npy"),
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved result JSON: {result_path}")


if __name__ == "__main__":
    main()
