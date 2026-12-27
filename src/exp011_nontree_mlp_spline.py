"""
exp011_nontree_mlp_spline:
严格折内无泄漏预处理的连续光滑非树第 4 模型家族（SplineTransformer + QuantileTransformer +
OneHotEncoder + 多架构多种子正则化 MLPClassifier，并以显式低秩空间交互 Spline-LogReg 作对照消融）。
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler

from cv_framework import N_SPLITS, OUT_DIR, PROJECT_DIR, SEED, TARGET_COL, get_groups, load_raw_data
from features import SPEND_COLS, build_features, get_feature_sets

EXP_ID = "exp011_nontree_mlp_spline"
ROUND_NUM = 2
SCRIPT_PATH = "src/exp011_nontree_mlp_spline.py"
MODEL_FAMILY = "mlp"

ARCH_A_SEEDS = [42, 1024, 2025, 777]
ARCH_B_SEEDS = [9999, 1337, 2026, 31415]

GROUP_CTX_COLS = [
    "GroupNumChildren",
    "GroupHasAdult",
    "OtherCryoRate",
    "OtherHasSpend",
    "OtherTotalSpendLog",
    "GroupCryoRate",
]


def add_deterministic_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加纯行级确定性特征与非单调消费结构表征（零跨集混合、零标签接触）。"""
    out = df.copy()
    out["GroupNum"] = out["PassengerId"].str.split("_").str[0].astype(int)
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

    out["LogBasicMinusLuxury"] = np.log1p(out["BasicSpend"]) - np.log1p(out["LuxurySpend"])

    spend_vals = out[SPEND_COLS].fillna(0.0).to_numpy(dtype=float)
    total_s = spend_vals.sum(axis=1, keepdims=True)
    probs = np.divide(spend_vals, total_s, out=np.zeros_like(spend_vals), where=total_s > 0)
    log_p = np.where(probs > 0, np.log(np.maximum(probs, 1e-12)), 0.0)
    out["SpendEntropy"] = -np.sum(probs * log_p, axis=1)

    denom = out["TotalSpend"] + 1e-5
    out["RoomServiceRatio"] = out["RoomService"].fillna(0.0) / denom
    out["FoodCourtRatio"] = out["FoodCourt"].fillna(0.0) / denom
    out["ShoppingMallRatio"] = out["ShoppingMall"].fillna(0.0) / denom
    out["SpaRatio"] = out["Spa"].fillna(0.0) / denom
    return out


def add_xonly_group_context(df: pd.DataFrame) -> pd.DataFrame:
    """严格在单数据集内部按 Group 独立聚合 X-only 同伴上下文特征（绝不拼接 train/test）。"""
    out = df.copy()
    grp = out["Group"]

    is_child = (out["Age"] <= 12).fillna(False).to_numpy(dtype=float)
    out["GroupNumChildren"] = pd.Series(is_child, index=out.index).groupby(grp).transform("sum").to_numpy()

    is_adult = (out["Age"] >= 18).fillna(False).to_numpy(dtype=int)
    out["GroupHasAdult"] = pd.Series(is_adult, index=out.index).groupby(grp).transform("max").to_numpy()

    cryo_known = out["CryoSleep"].notna().to_numpy(dtype=int)
    cryo_true = (out["CryoSleep"] == True).to_numpy(dtype=float)
    grp_known = pd.Series(cryo_known, index=out.index).groupby(grp).transform("sum").to_numpy()
    grp_true = pd.Series(cryo_true, index=out.index).groupby(grp).transform("sum").to_numpy()

    other_known = grp_known - cryo_known
    other_true = grp_true - cryo_true
    out["OtherCryoRate"] = np.where(other_known > 0, other_true / np.maximum(other_known, 1), np.nan)
    out["GroupCryoRate"] = np.where(grp_known > 0, grp_true / np.maximum(grp_known, 1), np.nan)

    has_spend = (out["TotalSpend"] > 0).to_numpy(dtype=int)
    grp_spenders = pd.Series(has_spend, index=out.index).groupby(grp).transform("sum").to_numpy()
    out["OtherHasSpend"] = ((grp_spenders - has_spend) > 0).astype(int)

    total_spend = out["TotalSpend"].to_numpy(dtype=float)
    grp_spend_sum = pd.Series(total_spend, index=out.index).groupby(grp).transform("sum").to_numpy()
    other_spend = np.maximum(0.0, grp_spend_sum - total_spend)
    out["OtherTotalSpendLog"] = np.log1p(other_spend)
    return out


@dataclass
class InFoldPreprocessor:
    """严格折内拟合预处理器：仅在 X_tr 上 fit，再 transform X_va 与 X_te。"""

    use_group_ctx: bool = True

    def __post_init__(self) -> None:
        self.info_missing_cols = [
            "Age",
            "CabinNum",
            "RoomService",
            "FoodCourt",
            "ShoppingMall",
            "Spa",
            "VRDeck",
        ]
        self.heavy_tail_cols = [
            "RoomService",
            "FoodCourt",
            "ShoppingMall",
            "Spa",
            "VRDeck",
            "TotalSpend",
            "LuxurySpend",
            "BasicSpend",
        ]
        self.spline_cols = ["CabinNum", "GroupNum", "Age"]
        self.low_skew_cols = [
            "GroupSize",
            "CabinSize",
            "FamilySize",
            "SameSurnameInGroup",
            "GroupPos",
            "IsAlone",
            "HasSpend",
            "LuxuryRatio",
            "NumSpendCols",
            "RoomServiceRatio",
            "FoodCourtRatio",
            "ShoppingMallRatio",
            "SpaRatio",
            "SpendEntropy",
            "LogBasicMinusLuxury",
        ]
        if self.use_group_ctx:
            self.info_missing_cols.append("OtherCryoRate")
            self.heavy_tail_cols.append("OtherTotalSpendLog")
            self.low_skew_cols.extend(
                ["GroupNumChildren", "GroupHasAdult", "OtherCryoRate", "OtherHasSpend", "GroupCryoRate"]
            )

        self.cat_cols = [
            "HomePlanet",
            "CryoSleep",
            "Destination",
            "VIP",
            "Deck",
            "Side",
            "Deck_Side",
            "HomePlanet_Destination",
        ]

        self.miss_ind = MissingIndicator(features="all")
        self.heavy_imp = SimpleImputer(strategy="median")
        self.heavy_qt = QuantileTransformer(
            n_quantiles=300, output_distribution="normal", random_state=SEED
        )
        self.heavy_scaler = StandardScaler()

        self.spline_imp = SimpleImputer(strategy="median")
        self.spline_scaler = StandardScaler()
        self.spline_tf = SplineTransformer(n_knots=7, degree=3, include_bias=False)

        self.low_imp = SimpleImputer(strategy="median")
        self.low_scaler = StandardScaler()

        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.n_cabin_spline = 0

    def _prepare_cats(self, df: pd.DataFrame) -> pd.DataFrame:
        cat_df = pd.DataFrame(index=df.index)
        for col in self.cat_cols:
            cat_df[col] = df[col].fillna("__MISSING__").astype(str)
        return cat_df

    def _log1p_preserve_nan(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        arr = df[cols].to_numpy(dtype=float)
        return np.where(np.isnan(arr), np.nan, np.log1p(np.maximum(arr, 0.0)))

    def fit_transform(self, df_tr: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        miss_mat = self.miss_ind.fit_transform(df_tr[self.info_missing_cols]).astype(float)

        heavy_log = self._log1p_preserve_nan(df_tr, self.heavy_tail_cols)
        heavy_mat = self.heavy_scaler.fit_transform(
            self.heavy_qt.fit_transform(self.heavy_imp.fit_transform(heavy_log))
        )
        heavy_mat = np.clip(heavy_mat, -5.0, 5.0)

        spline_in = self.spline_scaler.fit_transform(
            self.spline_imp.fit_transform(df_tr[self.spline_cols].to_numpy(dtype=float))
        )
        spline_mat = self.spline_tf.fit_transform(spline_in)
        self.n_cabin_spline = spline_mat.shape[1] // len(self.spline_cols)

        low_mat = self.low_scaler.fit_transform(
            self.low_imp.fit_transform(df_tr[self.low_skew_cols].to_numpy(dtype=float))
        )
        low_mat = np.clip(low_mat, -5.0, 5.0)

        cat_mat = self.ohe.fit_transform(self._prepare_cats(df_tr))

        x_mlp = np.hstack([heavy_mat, spline_mat, low_mat, miss_mat, cat_mat])
        x_lin = self._build_linear_interactions(df_tr, x_mlp, spline_mat)
        assert np.isfinite(x_mlp).all() and np.isfinite(x_lin).all()
        return x_mlp, x_lin

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        miss_mat = self.miss_ind.transform(df[self.info_missing_cols]).astype(float)

        heavy_log = self._log1p_preserve_nan(df, self.heavy_tail_cols)
        heavy_mat = self.heavy_scaler.transform(
            self.heavy_qt.transform(self.heavy_imp.transform(heavy_log))
        )
        heavy_mat = np.clip(heavy_mat, -5.0, 5.0)

        spline_in = self.spline_scaler.transform(
            self.spline_imp.transform(df[self.spline_cols].to_numpy(dtype=float))
        )
        spline_mat = self.spline_tf.transform(spline_in)

        low_mat = self.low_scaler.transform(
            self.low_imp.transform(df[self.low_skew_cols].to_numpy(dtype=float))
        )
        low_mat = np.clip(low_mat, -5.0, 5.0)

        cat_mat = self.ohe.transform(self._prepare_cats(df))

        x_mlp = np.hstack([heavy_mat, spline_mat, low_mat, miss_mat, cat_mat])
        x_lin = self._build_linear_interactions(df, x_mlp, spline_mat)
        assert np.isfinite(x_mlp).all() and np.isfinite(x_lin).all()
        return x_mlp, x_lin

    def _build_linear_interactions(
        self, df: pd.DataFrame, x_mlp: np.ndarray, spline_mat: np.ndarray
    ) -> np.ndarray:
        cabin_spline = spline_mat[:, : self.n_cabin_spline]
        is_deck_g = (df["Deck"] == "G").to_numpy(dtype=float)[:, None]
        is_cryo_true = (df["CryoSleep"] == True).to_numpy(dtype=float)[:, None]
        return np.hstack([x_mlp, is_deck_g * cabin_spline, is_cryo_true * cabin_spline])


def compute_diagnostics(
    df_tr: pd.DataFrame,
    y: np.ndarray,
    oof_probs: np.ndarray,
    fold_train_accs: list[float],
    fold_scores: list[float],
    test_probs: np.ndarray,
    ref_006: np.ndarray | None,
    ref_007: np.ndarray | None,
) -> dict[str, object]:
    train_acc = float(np.mean(fold_train_accs))
    oof_acc = float(accuracy_score(y, oof_probs >= 0.5))
    oof_loss = float(log_loss(y, oof_probs))
    gap = float(train_acc - oof_acc)
    fold_mean = float(np.mean(fold_scores))
    fold_std = float(np.std(fold_scores))
    test_pos_rate = float((test_probs >= 0.5).mean())

    deck_g_mask = (df_tr["Deck"] == "G").to_numpy()
    deck_g_cryo_mask = deck_g_mask & (df_tr["CryoSleep"] == True).to_numpy()
    boundary_mask = (oof_probs >= 0.35) & (oof_probs <= 0.65)

    r006 = float(np.corrcoef(oof_probs, ref_006)[0, 1]) if ref_006 is not None else None
    r007 = float(np.corrcoef(oof_probs, ref_007)[0, 1]) if ref_007 is not None else None

    return {
        "train_acc": train_acc,
        "oof_acc": oof_acc,
        "oof_logloss": oof_loss,
        "train_val_gap": gap,
        "overfitting_gate_passed": bool(gap <= 0.055),
        "strict_mlp_gap_passed": bool(gap <= 0.045),
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "fold_scores": fold_scores,
        "test_pos_rate": test_pos_rate,
        "deck_g_acc": float(accuracy_score(y[deck_g_mask], oof_probs[deck_g_mask] >= 0.5)),
        "deck_g_cryo_acc": float(
            accuracy_score(y[deck_g_cryo_mask], oof_probs[deck_g_cryo_mask] >= 0.5)
        ),
        "boundary_035_065_acc": float(
            accuracy_score(y[boundary_mask], oof_probs[boundary_mask] >= 0.5)
        ),
        "oof_corr_vs_exp006": r006,
        "oof_corr_vs_exp007": r007,
    }


def prepare_fold_matrices(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    use_group_ctx: bool,
) -> list[dict[str, object]]:
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds: list[dict[str, object]] = []
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(tr_df, y, groups), start=1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, "Group leakage detected!"
        prep = InFoldPreprocessor(use_group_ctx=use_group_ctx)
        x_tr_mlp, x_tr_lin = prep.fit_transform(tr_df.iloc[tr_idx])
        x_va_mlp, x_va_lin = prep.transform(tr_df.iloc[va_idx])
        x_te_mlp, x_te_lin = prep.transform(te_df)
        folds.append(
            {
                "fold": fold,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "y_tr": y[tr_idx],
                "y_va": y[va_idx],
                "g_tr": groups[tr_idx],
                "x_tr_mlp": x_tr_mlp,
                "x_va_mlp": x_va_mlp,
                "x_te_mlp": x_te_mlp,
                "x_tr_lin": x_tr_lin,
                "x_va_lin": x_va_lin,
                "x_te_lin": x_te_lin,
            }
        )
    return folds


def run_spline_logreg(
    folds: list[dict[str, object]],
    n_train: int,
    n_test: int,
    c_grid: tuple[float, ...] = (0.05, 0.15, 0.5),
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[float], list[float], list[float]]:
    oof_probs = np.zeros(n_train, dtype=float)
    test_probs = np.zeros(n_test, dtype=float)
    fold_tr_probs: list[np.ndarray] = []
    fold_tr_accs: list[float] = []
    fold_va_accs: list[float] = []
    chosen_cs: list[float] = []

    for f in folds:
        x_tr, y_tr, g_tr = f["x_tr_lin"], f["y_tr"], f["g_tr"]
        x_va, y_va = f["x_va_lin"], f["y_va"]
        x_te = f["x_te_lin"]

        if len(c_grid) > 1:
            inner_sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
            best_c = c_grid[0]
            best_loss = float("inf")
            for c_val in c_grid:
                inner_oof = np.zeros(len(y_tr), dtype=float)
                for itr, iva in inner_sgkf.split(x_tr, y_tr, g_tr):
                    clf = LogisticRegression(solver="lbfgs", max_iter=1500, C=c_val)
                    clf.fit(x_tr[itr], y_tr[itr])
                    inner_oof[iva] = clf.predict_proba(x_tr[iva])[:, 1]
                loss = float(log_loss(y_tr, inner_oof))
                if loss < best_loss:
                    best_loss = loss
                    best_c = c_val
        else:
            best_c = c_grid[0]

        chosen_cs.append(best_c)
        model = LogisticRegression(solver="lbfgs", max_iter=1500, C=best_c)
        model.fit(x_tr, y_tr)
        tr_p = model.predict_proba(x_tr)[:, 1]
        va_p = model.predict_proba(x_va)[:, 1]
        te_p = model.predict_proba(x_te)[:, 1]

        oof_probs[f["va_idx"]] = va_p
        test_probs += te_p / N_SPLITS
        fold_tr_probs.append(tr_p)
        fold_tr_accs.append(float(accuracy_score(y_tr, tr_p >= 0.5)))
        fold_va_accs.append(float(accuracy_score(y_va, va_p >= 0.5)))

    return oof_probs, test_probs, fold_tr_probs, fold_tr_accs, fold_va_accs, chosen_cs


def run_mlp_ensemble(
    folds: list[dict[str, object]],
    n_train: int,
    n_test: int,
    alpha_scale: float = 1.0,
    seeds_a: list[int] | None = None,
    seeds_b: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[float], list[float]]:
    if seeds_a is None:
        seeds_a = ARCH_A_SEEDS
    if seeds_b is None:
        seeds_b = ARCH_B_SEEDS

    specs: list[tuple[tuple[int, int], str, float, int]] = []
    for s in seeds_a:
        specs.append(((128, 64), "relu", 0.20 * alpha_scale, s))
    for s in seeds_b:
        specs.append(((64, 32), "tanh", 0.30 * alpha_scale, s))

    oof_probs = np.zeros(n_train, dtype=float)
    test_probs = np.zeros(n_test, dtype=float)
    fold_tr_probs: list[np.ndarray] = []
    fold_tr_accs: list[float] = []
    fold_va_accs: list[float] = []

    for f in folds:
        x_tr, y_tr = f["x_tr_mlp"], f["y_tr"]
        x_va, y_va = f["x_va_mlp"], f["y_va"]
        x_te = f["x_te_mlp"]

        tr_p = np.zeros(len(y_tr), dtype=float)
        va_p = np.zeros(len(y_va), dtype=float)
        te_p = np.zeros(len(x_te), dtype=float)

        for hidden, act, alpha, seed in specs:
            clf = MLPClassifier(
                hidden_layer_sizes=hidden,
                activation=act,
                alpha=alpha,
                batch_size=64,
                learning_rate="adaptive",
                learning_rate_init=1e-3,
                max_iter=350,
                early_stopping=True,
                validation_fraction=0.12,
                n_iter_no_change=25,
                tol=1e-4,
                random_state=seed,
            )
            clf.fit(x_tr, y_tr)
            tr_p += clf.predict_proba(x_tr)[:, 1] / len(specs)
            va_p += clf.predict_proba(x_va)[:, 1] / len(specs)
            te_p += clf.predict_proba(x_te)[:, 1] / len(specs)

        oof_probs[f["va_idx"]] = va_p
        test_probs += te_p / N_SPLITS
        fold_tr_probs.append(tr_p)
        fold_tr_accs.append(float(accuracy_score(y_tr, tr_p >= 0.5)))
        fold_va_accs.append(float(accuracy_score(y_va, va_p >= 0.5)))

    return oof_probs, test_probs, fold_tr_probs, fold_tr_accs, fold_va_accs


def main() -> None:
    t0 = time.time()
    train_raw, test_raw, _ = load_raw_data()
    tr_base, te_base = build_features(train_raw, test_raw, apply_logic_impute=True)

    # 校验 train / test Group 严格零重叠
    assert len(set(tr_base["Group"]) & set(te_base["Group"])) == 0, "Train/Test Group overlap!"

    tr_det = add_deterministic_features(tr_base)
    te_det = add_deterministic_features(te_base)

    tr_ctx = add_xonly_group_context(tr_det)
    te_ctx = add_xonly_group_context(te_det)

    base_feats, _ = get_feature_sets()["exp005c_plus_spend_ratio"]
    det_new_feats = [
        "GroupNum",
        "Deck_Side",
        "HomePlanet_Destination",
        "LogBasicMinusLuxury",
        "SpendEntropy",
        "RoomServiceRatio",
        "FoodCourtRatio",
        "ShoppingMallRatio",
        "SpaRatio",
    ]
    n_feats_no_ctx = len(base_feats) + len(det_new_feats)
    n_feats_with_ctx = n_feats_no_ctx + len(GROUP_CTX_COLS)

    y = tr_ctx[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(tr_ctx)

    ref_006_path = OUT_DIR / "exp006_lgbm_reg_spatial_oof.npy"
    ref_007_path = OUT_DIR / "exp007_catboost_oblivious_oof.npy"
    ref_006 = np.load(ref_006_path) if ref_006_path.exists() else None
    ref_007 = np.load(ref_007_path) if ref_007_path.exists() else None

    print(f"=== Running {EXP_ID} | n_train={len(tr_ctx)}, n_test={len(te_ctx)} ===")

    # ------------------------------------------------------------------
    # Stage 1: 受控特征消融 (有无 X-only 同组同伴上下文)
    # ------------------------------------------------------------------
    ablation_summary: dict[str, dict[str, object]] = {"stage1_feature_ablation": {}, "stage2_alpha_scan": {}, "stage3_candidate_comparison": {}}

    folds_no_ctx = prepare_fold_matrices(tr_det, te_det, y, groups, use_group_ctx=False)
    folds_with_ctx = prepare_fold_matrices(tr_ctx, te_ctx, y, groups, use_group_ctx=True)
    print(
        f"Preprocessed dims | no_ctx: mlp={folds_no_ctx[0]['x_tr_mlp'].shape[1]}, lin={folds_no_ctx[0]['x_tr_lin'].shape[1]} "
        f"| with_ctx: mlp={folds_with_ctx[0]['x_tr_mlp'].shape[1]}, lin={folds_with_ctx[0]['x_tr_lin'].shape[1]}"
    )

    for tag, fls in [("no_group_ctx", folds_no_ctx), ("with_group_ctx", folds_with_ctx)]:
        lr_oof, lr_te, _, lr_tr_accs, lr_va_accs, _ = run_spline_logreg(
            fls, len(tr_ctx), len(te_ctx), c_grid=(0.15,)
        )
        lr_diag = compute_diagnostics(
            tr_ctx, y, lr_oof, lr_tr_accs, lr_va_accs, lr_te, ref_006, ref_007
        )
        mlp_oof, mlp_te, _, mlp_tr_accs, mlp_va_accs = run_mlp_ensemble(
            fls, len(tr_ctx), len(te_ctx), alpha_scale=1.0, seeds_a=[42, 1024], seeds_b=[9999, 1337]
        )
        mlp_diag = compute_diagnostics(
            tr_ctx, y, mlp_oof, mlp_tr_accs, mlp_va_accs, mlp_te, ref_006, ref_007
        )
        ablation_summary["stage1_feature_ablation"][tag] = {
            "spline_logreg_fixed_c015": {
                "oof_acc": round(lr_diag["oof_acc"], 6),
                "oof_logloss": round(lr_diag["oof_logloss"], 6),
                "deck_g_acc": round(lr_diag["deck_g_acc"], 6),
                "train_val_gap": round(lr_diag["train_val_gap"], 6),
            },
            "mlp_4seed_fixed_alpha10": {
                "oof_acc": round(mlp_diag["oof_acc"], 6),
                "oof_logloss": round(mlp_diag["oof_logloss"], 6),
                "deck_g_acc": round(mlp_diag["deck_g_acc"], 6),
                "train_val_gap": round(mlp_diag["train_val_gap"], 6),
            },
        }
        print(
            f"[Stage 1 {tag}] LogReg Acc={lr_diag['oof_acc']:.5f} Loss={lr_diag['oof_logloss']:.5f} DeckG={lr_diag['deck_g_acc']:.5f} | "
            f"MLP-4s Acc={mlp_diag['oof_acc']:.5f} Loss={mlp_diag['oof_logloss']:.5f} DeckG={mlp_diag['deck_g_acc']:.5f}"
        )

    loss_no_ctx = ablation_summary["stage1_feature_ablation"]["no_group_ctx"]["mlp_4seed_fixed_alpha10"]["oof_logloss"]
    loss_with_ctx = ablation_summary["stage1_feature_ablation"]["with_group_ctx"]["mlp_4seed_fixed_alpha10"]["oof_logloss"]
    use_group_ctx = bool(loss_with_ctx <= loss_no_ctx)
    selected_folds = folds_with_ctx if use_group_ctx else folds_no_ctx
    num_features = n_feats_with_ctx if use_group_ctx else n_feats_no_ctx
    transformed_dim = int(selected_folds[0]["x_tr_mlp"].shape[1])
    print(f"--> Selected feature set: {'with_group_ctx' if use_group_ctx else 'no_group_ctx'} (num_features={num_features}, mlp_dim={transformed_dim})")

    # ------------------------------------------------------------------
    # Stage 2: Spline-LogReg 折内 C 调优对照 + 8-seed MLP alpha 扫描
    # ------------------------------------------------------------------
    lr_oof, lr_te, lr_fold_tr_probs, lr_tr_accs, lr_va_accs, chosen_cs = run_spline_logreg(
        selected_folds, len(tr_ctx), len(te_ctx), c_grid=(0.05, 0.15, 0.5)
    )
    lr_diag = compute_diagnostics(
        tr_ctx, y, lr_oof, lr_tr_accs, lr_va_accs, lr_te, ref_006, ref_007
    )
    print(
        f"[Stage 2 Spline-LogReg (inner C={chosen_cs})] OOF Acc={lr_diag['oof_acc']:.5f} | "
        f"LogLoss={lr_diag['oof_logloss']:.5f} | Gap={lr_diag['train_val_gap']:+.5f} | "
        f"r006={lr_diag['oof_corr_vs_exp006']:.4f} | r007={lr_diag['oof_corr_vs_exp007']:.4f}"
    )

    mlp_candidates: dict[float, dict[str, object]] = {}
    for scale in (0.6, 1.0, 2.0):
        m_oof, m_te, m_fold_tr_probs, m_tr_accs, m_va_accs = run_mlp_ensemble(
            selected_folds, len(tr_ctx), len(te_ctx), alpha_scale=scale
        )
        m_diag = compute_diagnostics(
            tr_ctx, y, m_oof, m_tr_accs, m_va_accs, m_te, ref_006, ref_007
        )
        mlp_candidates[scale] = {
            "oof": m_oof,
            "test": m_te,
            "fold_tr_probs": m_fold_tr_probs,
            "diag": m_diag,
        }
        ablation_summary["stage2_alpha_scan"][f"alpha_scale_{scale}"] = {
            "oof_acc": round(m_diag["oof_acc"], 6),
            "oof_logloss": round(m_diag["oof_logloss"], 6),
            "train_acc": round(m_diag["train_acc"], 6),
            "train_val_gap": round(m_diag["train_val_gap"], 6),
            "strict_mlp_gap_passed": m_diag["strict_mlp_gap_passed"],
            "deck_g_acc": round(m_diag["deck_g_acc"], 6),
            "oof_corr_vs_exp006": round(m_diag["oof_corr_vs_exp006"], 6) if m_diag["oof_corr_vs_exp006"] is not None else None,
            "oof_corr_vs_exp007": round(m_diag["oof_corr_vs_exp007"], 6) if m_diag["oof_corr_vs_exp007"] is not None else None,
        }
        print(
            f"[Stage 2 MLP-8seed alpha_scale={scale}] OOF Acc={m_diag['oof_acc']:.5f} | "
            f"LogLoss={m_diag['oof_logloss']:.5f} | Gap={m_diag['train_val_gap']:+.5f} | "
            f"r006={m_diag['oof_corr_vs_exp006']:.4f} | r007={m_diag['oof_corr_vs_exp007']:.4f}"
        )

    # 选取合规（gap <= 0.045，若均超则 <= 0.055）且 LogLoss 最优的 8-seed MLP
    strict_mlp_scales = [s for s, c in mlp_candidates.items() if c["diag"]["train_val_gap"] <= 0.045]
    gate_mlp_scales = [s for s, c in mlp_candidates.items() if c["diag"]["train_val_gap"] <= 0.055]
    pool_scales = strict_mlp_scales or gate_mlp_scales or list(mlp_candidates.keys())
    best_scale = min(pool_scales, key=lambda s: mlp_candidates[s]["diag"]["oof_logloss"])
    best_mlp = mlp_candidates[best_scale]

    # ------------------------------------------------------------------
    # Stage 3: 三种纯非树候选透明对比与合规择优落盘
    # ------------------------------------------------------------------
    blend_w_mlp = 0.80
    blend_w_lr = 0.20
    blend_oof = blend_w_mlp * best_mlp["oof"] + blend_w_lr * lr_oof
    blend_te = blend_w_mlp * best_mlp["test"] + blend_w_lr * lr_te
    blend_tr_accs: list[float] = []
    blend_va_accs: list[float] = []
    for i, f in enumerate(selected_folds):
        tr_p = blend_w_mlp * best_mlp["fold_tr_probs"][i] + blend_w_lr * lr_fold_tr_probs[i]
        va_p = blend_oof[f["va_idx"]]
        blend_tr_accs.append(float(accuracy_score(f["y_tr"], tr_p >= 0.5)))
        blend_va_accs.append(float(accuracy_score(f["y_va"], va_p >= 0.5)))
    blend_diag = compute_diagnostics(
        tr_ctx, y, blend_oof, blend_tr_accs, blend_va_accs, blend_te, ref_006, ref_007
    )

    candidates = {
        "spline_logreg": {
            "oof": lr_oof,
            "test": lr_te,
            "diag": lr_diag,
            "desc": f"Spline-LogReg (inner C={chosen_cs})",
        },
        f"mlp_8seed_scale_{best_scale}": {
            "oof": best_mlp["oof"],
            "test": best_mlp["test"],
            "diag": best_mlp["diag"],
            "desc": f"8-seed Multi-Arch MLP (alpha_scale={best_scale})",
        },
        f"blend_80mlp_20logreg_scale_{best_scale}": {
            "oof": blend_oof,
            "test": blend_te,
            "diag": blend_diag,
            "desc": f"Non-Tree Blend (0.80*MLP(scale={best_scale}) + 0.20*Spline-LogReg)",
        },
    }

    for cname, cdata in candidates.items():
        d = cdata["diag"]
        ablation_summary["stage3_candidate_comparison"][cname] = {
            "oof_acc": round(d["oof_acc"], 6),
            "oof_logloss": round(d["oof_logloss"], 6),
            "train_acc": round(d["train_acc"], 6),
            "train_val_gap": round(d["train_val_gap"], 6),
            "overfitting_gate_passed": d["overfitting_gate_passed"],
            "strict_mlp_gap_passed": d["strict_mlp_gap_passed"],
            "deck_g_acc": round(d["deck_g_acc"], 6),
            "deck_g_cryo_acc": round(d["deck_g_cryo_acc"], 6),
            "boundary_035_065_acc": round(d["boundary_035_065_acc"], 6),
            "oof_corr_vs_exp006": round(d["oof_corr_vs_exp006"], 6) if d["oof_corr_vs_exp006"] is not None else None,
            "oof_corr_vs_exp007": round(d["oof_corr_vs_exp007"], 6) if d["oof_corr_vs_exp007"] is not None else None,
        }
        print(
            f"[Stage 3 {cname}] OOF Acc={d['oof_acc']:.5f} | LogLoss={d['oof_logloss']:.5f} | "
            f"Gap={d['train_val_gap']:+.5f} | DeckG={d['deck_g_acc']:.5f} | "
            f"DeckGCryo={d['deck_g_cryo_acc']:.5f} | Bound={d['boundary_035_065_acc']:.5f} | "
            f"r006={d['oof_corr_vs_exp006']:.4f} | r007={d['oof_corr_vs_exp007']:.4f}"
        )

    def _is_compliant(d: dict[str, object]) -> bool:
        corr_ok = True
        if d["oof_corr_vs_exp006"] is not None:
            corr_ok = corr_ok and (d["oof_corr_vs_exp006"] < 0.96)
        if d["oof_corr_vs_exp007"] is not None:
            corr_ok = corr_ok and (d["oof_corr_vs_exp007"] < 0.96)
        return bool(d["overfitting_gate_passed"] and d["strict_mlp_gap_passed"] and corr_ok)

    compliant = [k for k, v in candidates.items() if _is_compliant(v["diag"])]
    if not compliant:
        compliant = [k for k, v in candidates.items() if v["diag"]["overfitting_gate_passed"]]
    if not compliant:
        compliant = list(candidates.keys())

    winner_name = min(compliant, key=lambda k: candidates[k]["diag"]["oof_logloss"])
    winner = candidates[winner_name]
    w_diag = winner["diag"]
    oof_probs = winner["oof"]
    test_probs = winner["test"]

    assert len(oof_probs) == 8693, f"Invalid OOF length: {len(oof_probs)}"
    assert len(test_probs) == 4277, f"Invalid Test length: {len(test_probs)}"
    assert np.isfinite(oof_probs).all() and np.isfinite(test_probs).all(), "NaN/Inf detected!"
    assert (oof_probs >= 0.0).all() and (oof_probs <= 1.0).all(), "OOF out of [0,1]!"
    assert (test_probs >= 0.0).all() and (test_probs <= 1.0).all(), "Test out of [0,1]!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = OUT_DIR / f"{EXP_ID}_oof.npy"
    test_path = OUT_DIR / f"{EXP_ID}_test.npy"
    np.save(oof_path, oof_probs)
    np.save(test_path, test_probs)

    elapsed = time.time() - t0
    print("-" * 68)
    print(f"[{EXP_ID}] Winner         : {winner_name} ({winner['desc']})")
    print(f"[{EXP_ID}] Train Acc      : {w_diag['train_acc']:.5f}")
    print(f"[{EXP_ID}] OOF Accuracy   : {w_diag['oof_acc']:.5f}")
    print(f"[{EXP_ID}] OOF LogLoss    : {w_diag['oof_logloss']:.5f}")
    print(f"[{EXP_ID}] Train-Val Gap  : {w_diag['train_val_gap']:+.5f} (gate<=0.055: {w_diag['overfitting_gate_passed']}, <=0.045: {w_diag['strict_mlp_gap_passed']})")
    print(f"[{EXP_ID}] Fold Mean±Std  : {w_diag['fold_mean']:.5f} ± {w_diag['fold_std']:.5f}")
    print(f"[{EXP_ID}] Test True%     : {w_diag['test_pos_rate']:.4f}")
    print(f"[{EXP_ID}] Deck G / Cryo  : {w_diag['deck_g_acc']:.5f} / {w_diag['deck_g_cryo_acc']:.5f}")
    print(f"[{EXP_ID}] Boundary 35-65 : {w_diag['boundary_035_065_acc']:.5f}")
    print(f"[{EXP_ID}] Corr vs 006/007: {w_diag['oof_corr_vs_exp006']:.5f} / {w_diag['oof_corr_vs_exp007']:.5f}")
    print(f"[{EXP_ID}] Elapsed        : {elapsed:.1f}s")

    result_path = PROJECT_DIR / "multi_agent" / "state" / f"round_{ROUND_NUM}_{EXP_ID}_result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_payload = {
        "exp_id": EXP_ID,
        "round": ROUND_NUM,
        "script_path": SCRIPT_PATH,
        "model_family": MODEL_FAMILY,
        "status": "success",
        "winner_candidate": winner_name,
        "oof_acc": round(float(w_diag["oof_acc"]), 6),
        "oof_logloss": round(float(w_diag["oof_logloss"]), 6),
        "train_acc": round(float(w_diag["train_acc"]), 6),
        "train_val_gap": round(float(w_diag["train_val_gap"]), 6),
        "overfitting_gate_passed": bool(w_diag["overfitting_gate_passed"]),
        "fold_mean": round(float(w_diag["fold_mean"]), 6),
        "fold_std": round(float(w_diag["fold_std"]), 6),
        "fold_scores": [round(float(s), 6) for s in w_diag["fold_scores"]],
        "test_pos_rate": round(float(w_diag["test_pos_rate"]), 6),
        "deck_g_acc": round(float(w_diag["deck_g_acc"]), 6),
        "deck_g_cryo_acc": round(float(w_diag["deck_g_cryo_acc"]), 6),
        "boundary_035_065_acc": round(float(w_diag["boundary_035_065_acc"]), 6),
        "oof_corr_vs_exp006": round(float(w_diag["oof_corr_vs_exp006"]), 6)
        if w_diag["oof_corr_vs_exp006"] is not None
        else None,
        "oof_corr_vs_exp007": round(float(w_diag["oof_corr_vs_exp007"]), 6)
        if w_diag["oof_corr_vs_exp007"] is not None
        else None,
        "num_features": num_features,
        "transformed_dim": transformed_dim,
        "notes": (
            f"Pure non-tree family ({winner['desc']}). Strictly in-fold preprocessing "
            f"(log1p+QuantileTransformer(normal)+StandardScaler clipped [-5,5], "
            f"SplineTransformer(n_knots=7,degree=3) on CabinNum/GroupNum/Age, "
            f"MissingIndicator, OneHotEncoder; transformed_dim={transformed_dim}) with "
            f"{'X-only group context' if use_group_ctx else 'row-level deterministic features only'}. "
            f"Selected over Spline-LogReg ({lr_diag['oof_acc']:.5f}/{lr_diag['oof_logloss']:.5f}) "
            f"and pure 8-seed MLP ({best_mlp['diag']['oof_acc']:.5f}/{best_mlp['diag']['oof_logloss']:.5f}) "
            f"vs 80/20 blend ({blend_diag['oof_acc']:.5f}/{blend_diag['oof_logloss']:.5f})."
        ),
        "ablation_summary": ablation_summary,
        "oof_path": str(Path("outputs") / f"{EXP_ID}_oof.npy"),
        "test_path": str(Path("outputs") / f"{EXP_ID}_test.npy"),
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2, ensure_ascii=False)
    print(f"Saved result JSON: {result_path}")


if __name__ == "__main__":
    main()
