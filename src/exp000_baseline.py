"""
exp000: 极简端到端 Baseline（仅使用原始基础特征 + 默认 LightGBM + 5-Fold StratifiedKFold）

目标：
1. 打通 数据读取 -> 交叉验证 -> 推理 -> 提交文件合法性校验 全流程
2. 建立后续所有实验对比的“基准地板”（Floor Baseline）
3. 故意暂不拆解 PassengerId / Cabin / Name，留到 Stage 2 EDA 后用受控实验逐项验证
"""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

# -------------------------
# 1. 全局配置（保证可复现）
# -------------------------
EXP_ID = "exp000_baseline_lgb"
SEED = 42
N_SPLITS = 5

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
SUB_DIR = PROJECT_DIR / "submissions"

NUM_COLS = [
    "Age",
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck",
]
CAT_COLS = [
    "HomePlanet",
    "CryoSleep",
    "Destination",
    "VIP",
]
FEATURE_COLS = NUM_COLS + CAT_COLS
TARGET_COL = "Transported"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")
    sample_sub = pd.read_csv(RAW_DIR / "sample_submission.csv")
    return train, test, sample_sub


def encode_categoricals_per_fold(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    严格防泄漏：只在当前 fold 的训练集上收集类别词表，
    再统一映射到 val / test（未见过的类别自动转为 NaN）。
    """
    X_tr, X_va, X_te = X_tr.copy(), X_va.copy(), X_te.copy()
    for col in cat_cols:
        cats = pd.Index(X_tr[col].dropna().astype(str).unique())
        dtype = pd.CategoricalDtype(categories=cats)
        X_tr[col] = X_tr[col].astype("string").astype(dtype)
        X_va[col] = X_va[col].astype("string").astype(dtype)
        X_te[col] = X_te[col].astype("string").astype(dtype)
    return X_tr, X_va, X_te


def run_cv(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    X = train[FEATURE_COLS]
    y = train[TARGET_COL].astype(int).to_numpy()
    X_test = test[FEATURE_COLS]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_probs = np.zeros(len(train), dtype=float)
    test_probs = np.zeros(len(test), dtype=float)
    fold_scores: list[float] = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        X_tr, X_va, X_te = encode_categoricals_per_fold(X_tr, X_va, X_test, CAT_COLS)

        model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.03,
            random_state=SEED + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        va_prob = model.predict_proba(X_va)[:, 1]
        oof_probs[va_idx] = va_prob
        fold_acc = accuracy_score(y_va, va_prob >= 0.5)
        fold_scores.append(fold_acc)
        print(
            f"Fold {fold} | best_iter={model.best_iteration_:4d} | val_acc={fold_acc:.5f}"
        )

        # 测试集采用 5 折预测概率平均（Fold Averaging）
        test_probs += model.predict_proba(X_te)[:, 1] / N_SPLITS

    oof_acc = accuracy_score(y, oof_probs >= 0.5)
    print("-" * 52)
    print(f"OOF Accuracy : {oof_acc:.5f}")
    print(f"Fold Mean±Std: {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")
    return oof_probs, test_probs, fold_scores


def validate_and_save_submission(
    test: pd.DataFrame,
    sample_sub: pd.DataFrame,
    test_probs: np.ndarray,
    output_path: Path,
) -> None:
    sub = pd.DataFrame(
        {
            "PassengerId": test["PassengerId"],
            "Transported": (test_probs >= 0.5),
        }
    )

    # 提交前必须做的 5 项合法性校验（Sanity Checks）
    assert len(sub) == len(sample_sub), f"行数不匹配: {len(sub)} vs {len(sample_sub)}"
    assert list(sub.columns) == list(sample_sub.columns), f"列名不匹配: {list(sub.columns)}"
    assert (sub["PassengerId"].values == sample_sub["PassengerId"].values).all(), "PassengerId 顺序不一致"
    assert sub.isna().sum().sum() == 0, "提交文件包含缺失值 NaN"
    assert sub["Transported"].dtype == bool, f"目标列应为 bool，当前为 {sub['Transported'].dtype}"

    pos_rate = sub["Transported"].mean()
    print(f"Sanity Check PASSED | 预测 True 比例: {pos_rate:.4f} (训练集为 0.5036)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_path, index=False)
    print(f"Saved submission to: {output_path}")


def main() -> None:
    train, test, sample_sub = load_data()
    _, test_probs, _ = run_cv(train, test)
    out_path = SUB_DIR / f"{EXP_ID}.csv"
    validate_and_save_submission(test, sample_sub, test_probs, out_path)


if __name__ == "__main__":
    main()
