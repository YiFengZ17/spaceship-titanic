"""
统一交叉验证与实验评估框架（Single Source of Truth）

所有消融实验必须调用同一份 CV 切分与评估函数，确保对比绝对公平：
- 切分策略：StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)，按 PassengerId 的 Group 分组
- 类别编码：严格在每一折 train 内建词表，防止验证集泄漏
- 模型输出：记录每折 Accuracy、整体 OOF Accuracy、Top 特征重要性，并落盘 OOF/Test 预测概率
"""

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
N_SPLITS = 5

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
SUB_DIR = PROJECT_DIR / "submissions"
OUT_DIR = PROJECT_DIR / "outputs"

TARGET_COL = "Transported"

BASE_NUM_COLS = [
    "Age",
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck",
]
BASE_CAT_COLS = [
    "HomePlanet",
    "CryoSleep",
    "Destination",
    "VIP",
]
BASE_FEATURE_COLS = BASE_NUM_COLS + BASE_CAT_COLS


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")
    sample_sub = pd.read_csv(RAW_DIR / "sample_submission.csv")
    return train, test, sample_sub


def get_groups(df: pd.DataFrame) -> np.ndarray:
    return df["PassengerId"].str.split("_").str[0].to_numpy()


def encode_categoricals_per_fold(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_tr, X_va, X_te = X_tr.copy(), X_va.copy(), X_te.copy()
    for col in cat_cols:
        cats = pd.Index(X_tr[col].dropna().astype(str).unique())
        dtype = pd.CategoricalDtype(categories=cats)
        X_tr[col] = X_tr[col].astype("string").astype(dtype)
        X_va[col] = X_va[col].astype("string").astype(dtype)
        X_te[col] = X_te[col].astype("string").astype(dtype)
    return X_tr, X_va, X_te


def validate_and_save_submission(
    test: pd.DataFrame,
    sample_sub: pd.DataFrame,
    test_probs: np.ndarray,
    output_path: Path,
    threshold: float = 0.5,
) -> float:
    sub = pd.DataFrame(
        {
            "PassengerId": test["PassengerId"],
            "Transported": (test_probs >= threshold),
        }
    )
    assert len(sub) == len(sample_sub), f"行数不匹配: {len(sub)} vs {len(sample_sub)}"
    assert list(sub.columns) == list(sample_sub.columns), f"列名不匹配: {list(sub.columns)}"
    assert (sub["PassengerId"].values == sample_sub["PassengerId"].values).all(), "PassengerId 顺序不一致"
    assert sub.isna().sum().sum() == 0, "提交文件包含缺失值 NaN"
    assert sub["Transported"].dtype == bool, f"目标列应为 bool，当前为 {sub['Transported'].dtype}"

    pos_rate = float(sub["Transported"].mean())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_path, index=False)
    print(f"Sanity Check PASSED | 预测 True 比例: {pos_rate:.4f} | Saved: {output_path}")
    return pos_rate


def evaluate_lgb(
    exp_id: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_sub: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    lgb_params: dict[str, Any] | None = None,
    save_submission: bool = False,
) -> dict[str, Any]:
    X = train_df[feature_cols].copy()
    y = train_df[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(train_df)
    X_test = test_df[feature_cols].copy()

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_probs = np.zeros(len(train_df), dtype=float)
    test_probs = np.zeros(len(test_df), dtype=float)
    fold_scores: list[float] = []
    importances = np.zeros(len(feature_cols), dtype=float)

    base_params: dict[str, Any] = {
        "n_estimators": 1000,
        "learning_rate": 0.03,
        "n_jobs": 4,  # 避免多实验并行时 OpenMP 线程过载自旋锁死 (oversubscription)
        "verbose": -1,
    }
    if lgb_params:
        base_params.update(lgb_params)

    print(f"=== Running {exp_id} | features={len(feature_cols)} (cat={len(cat_cols)}) ===")
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        # 严格校验：确保 train 与 val 之间无 Group 泄漏
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "Group leakage detected!"

        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]
        X_tr, X_va, X_te = encode_categoricals_per_fold(X_tr, X_va, X_test, cat_cols)

        params = dict(base_params, random_state=SEED + fold)
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        va_prob = model.predict_proba(X_va)[:, 1]
        oof_probs[va_idx] = va_prob
        fold_acc = float(accuracy_score(y_va, va_prob >= 0.5))
        fold_scores.append(fold_acc)
        importances += model.booster_.feature_importance(importance_type="gain") / N_SPLITS
        print(f"Fold {fold} | best_iter={model.best_iteration_:4d} | val_acc={fold_acc:.5f}")

        test_probs += model.predict_proba(X_te)[:, 1] / N_SPLITS

    oof_acc = float(accuracy_score(y, oof_probs >= 0.5))
    mean_acc = float(np.mean(fold_scores))
    std_acc = float(np.std(fold_scores))
    print("-" * 56)
    print(f"[{exp_id}] OOF Accuracy : {oof_acc:.5f}")
    print(f"[{exp_id}] Fold Mean±Std: {mean_acc:.5f} ± {std_acc:.5f}")
    print(f"[{exp_id}] Test True%   : {(test_probs >= 0.5).mean():.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / f"{exp_id}_oof.npy", oof_probs)
    np.save(OUT_DIR / f"{exp_id}_test.npy", test_probs)

    imp_df = pd.DataFrame({"feature": feature_cols, "gain": importances}).sort_values(
        "gain", ascending=False
    )
    print("\nTop 10 Features (by gain):")
    print(imp_df.head(10).to_string(index=False))

    if save_submission:
        validate_and_save_submission(test_df, sample_sub, test_probs, SUB_DIR / f"{exp_id}.csv")

    return {
        "exp_id": exp_id,
        "oof_acc": oof_acc,
        "fold_mean": mean_acc,
        "fold_std": std_acc,
        "fold_scores": fold_scores,
        "test_pos_rate": float((test_probs >= 0.5).mean()),
        "top_features": imp_df.head(10).to_dict(orient="records"),
    }
