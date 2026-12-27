"""Round 3: exp006 spatial features plus GroupA, four settings and five seeds."""

import os
import sys
import time

START = time.monotonic()
sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from cv_framework import (
    N_SPLITS, OUT_DIR, PROJECT_DIR, SEED, TARGET_COL, StratifiedGroupKFold,
    encode_categoricals_per_fold, get_groups, load_raw_data,
)
from features import build_features, get_feature_sets

EXP_ID = "exp015_lgbm_reg_groupa"
OOF_PATH = OUT_DIR / f"{EXP_ID}_oof.npy"
TEST_PATH = OUT_DIR / f"{EXP_ID}_test.npy"
RESULT_PATH = PROJECT_DIR / "multi_agent" / "state" / f"round_3_{EXP_ID}_result.json"
SEEDS = [42, 1024, 2025, 777, 9999]
BASE, CATS = get_feature_sets()["exp005c_plus_spend_ratio"]
FEATURES = BASE + [
    "GroupNum", "CabinNumRelInDeck", "Deck_Side",
    "GroupNumChildren", "GroupHasAdult", "FineAgeStage",
]
CAT_COLS = CATS + ["Deck_Side", "FineAgeStage"]
assert len(set(FEATURES)) == 31 and len(CAT_COLS) == 8

CONFIGS = {
    "L0": dict(num_leaves=15, max_depth=5, min_child_samples=50, min_child_weight=5.0,
               min_split_gain=0.02, path_smooth=10.0, colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=8.0),
    "L1": dict(num_leaves=19, max_depth=5, min_child_samples=35, min_child_weight=5.0,
               min_split_gain=0.01, path_smooth=8.0, colsample_bytree=0.70, reg_alpha=0.8, reg_lambda=6.0),
    "L2": dict(num_leaves=23, max_depth=6, min_child_samples=40, min_child_weight=5.0,
               min_split_gain=0.01, path_smooth=10.0, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=8.0),
    "L3": dict(num_leaves=15, max_depth=5, min_child_samples=35, min_child_weight=3.0,
               min_split_gain=0.005, path_smooth=6.0, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=6.0),
}


def add_groupa(frame):
    group, age = frame["Group"], frame["Age"]
    out = frame[BASE].copy()
    out["GroupNum"] = group.astype(int)
    out["Deck_Side"] = frame["Deck"].fillna("__MISSING__") + "_" + frame["Side"].fillna("__MISSING__")
    out["GroupNumChildren"] = age.le(12).groupby(group).transform("sum").astype(float)
    out["GroupHasAdult"] = age.ge(18).groupby(group).transform("any").astype(int)
    out["FineAgeStage"] = pd.cut(
        age, bins=[-np.inf, 0, 4, 12, 17, 35, np.inf],
        labels=["infant_0", "toddler_1_4", "child_5_12", "teen_13_17", "adult_18_35", "senior_36p"],
    ).astype(object).fillna("__MISSING__")
    return out


def prepare_folds(X, X_test, y, groups):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for tr_idx, va_idx in cv.split(X, y, groups):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        X_tr = X.iloc[tr_idx]
        global_max = X_tr["CabinNum"].max()
        deck_max = X_tr.groupby("Deck")["CabinNum"].max()
        deck_max = deck_max.where(deck_max > 0, global_max)
        frames = []
        for part in (X_tr, X.iloc[va_idx], X_test):
            denom = part["Deck"].map(deck_max).fillna(global_max)
            frames.append(part.assign(CabinNumRelInDeck=part["CabinNum"] / denom)[FEATURES])
        encoded = encode_categoricals_per_fold(*frames, CAT_COLS)
        folds.append((tr_idx, va_idx, encoded))
    assert np.array_equal(np.sort(np.concatenate([f[1] for f in folds])), np.arange(len(y)))
    return folds


def check_time(_env=None):
    # Allow time for writing the last complete checkpoint and exiting Python.
    if time.monotonic() - START >= 140:
        raise TimeoutError("Training budget exhausted")


def fit_seed(name, seed, folds, y):
    predictions = []
    for tr_idx, va_idx, frames in folds:
        check_time()
        X_tr, X_va, _ = frames
        model = lgb.LGBMClassifier(
            objective="binary", metric="binary_logloss", n_estimators=2500,
            learning_rate=0.02, subsample=0.80, subsample_freq=1,
            n_jobs=4, num_threads=4, verbose=-1, random_state=seed, **CONFIGS[name],
        )
        model.fit(
            X_tr, y[tr_idx], eval_set=[(X_va, y[va_idx])],
            callbacks=[check_time, lgb.early_stopping(stopping_rounds=100, verbose=False)],
        )
        predictions.append(tuple(model.predict_proba(df, num_threads=4)[:, 1] for df in frames))
    print(f"{name} seed={seed} completed at {time.monotonic() - START:.1f}s", flush=True)
    return predictions


@dataclass
class Result:
    name: str
    seeds: list
    oof: np.ndarray
    test: np.ndarray
    metrics: dict


def evaluate(name, predictions, folds, y, masks, ref):
    oof = np.full(len(y), np.nan)
    test = np.zeros(4277)
    train_scores, fold_scores = [], []
    for i, (tr_idx, va_idx, _) in enumerate(folds):
        # Average probabilities within each split before applying the threshold.
        tr, va, te = (np.mean(parts, axis=0) for parts in zip(*(p[i] for p in predictions.values())))
        oof[va_idx] = va
        test += te / N_SPLITS
        train_scores.append(float(accuracy_score(y[tr_idx], tr >= 0.5)))
        fold_scores.append(float(accuracy_score(y[va_idx], va >= 0.5)))
    for array, size in [(oof, 8693), (test, 4277)]:
        assert array.shape == (size,) and np.isfinite(array).all()
        assert ((0 <= array) & (array <= 1)).all()

    train_acc = float(np.mean(train_scores))
    oof_acc = float(accuracy_score(y, oof >= 0.5))
    train_val_gap = train_acc - oof_acc
    overfitting_gate_passed = (train_val_gap <= 0.055)
    metrics = dict(
        train_acc=train_acc, oof_acc=oof_acc, oof_logloss=float(log_loss(y, oof)),
        train_val_gap=train_val_gap, overfitting_gate_passed=overfitting_gate_passed,
        fold_scores=fold_scores, fold_train_scores=train_scores,
        fold_mean=float(np.mean(fold_scores)), fold_std=float(np.std(fold_scores)),
        test_pos_rate=float((test >= 0.5).mean()),
        oof_corr_vs_exp006=float(np.corrcoef(oof, ref)[0, 1]),
    )
    for key, mask in masks.items():
        metrics[f"{key}_acc"] = float(accuracy_score(y[mask], oof[mask] >= 0.5))
        metrics[f"{key}_corr_vs_exp006"] = float(np.corrcoef(oof[mask], ref[mask])[0, 1])
    print(f"{name} seeds={list(predictions)} OOF={oof_acc:.6f} gap={train_val_gap:.6f} "
          f"loss={metrics['oof_logloss']:.6f} Deck G={metrics['deck_g_acc']:.6f}", flush=True)
    return Result(name, list(predictions), oof, test, metrics)


def rank_candidates(candidates):
    valid = [r for r in candidates if r.metrics["overfitting_gate_passed"]]
    if not valid:
        return []
    limit = min(r.metrics["oof_logloss"] for r in valid) + 0.0015
    return sorted(
        (r for r in valid if r.metrics["oof_logloss"] <= limit),
        key=lambda r: (r.metrics["oof_acc"] + r.metrics["deck_g_acc"],
                       r.metrics["oof_acc"], -r.metrics["oof_logloss"]),
        reverse=True,
    )


def atomic_write(path, data):
    # Same-directory rename ensures readers never see a partially written file.
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        try:
            if isinstance(data, np.ndarray):
                np.save(tmp, data, allow_pickle=False)
            else:
                tmp.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False).encode())
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def checkpoint(result, stage, summary, fits):
    assert result.metrics["overfitting_gate_passed"]
    payload = dict(
        exp_id=EXP_ID, round=3, script_path=f"src/{EXP_ID}.py", model_family="lightgbm",
        status="success", stage=stage, selected_config=result.name, seeds=result.seeds,
        num_features=len(FEATURES), total_fits=fits, ablation_summary=summary,
        oof_path=str(OOF_PATH.relative_to(PROJECT_DIR)), test_path=str(TEST_PATH.relative_to(PROJECT_DIR)),
        notes=("31 features including GroupA in place of coarse AgeStage. Fold-local deck maxima "
               "and category vocabularies. Rank by OOF Acc + Deck G Acc within 0.0015 of best "
               "compliant LogLoss. Boundary fixed by exp005c OOF [0.35, 0.65]. "
               "L0 uses seed 42 while the historical exp006 reference averages five seeds."),
        **result.metrics,
    )
    atomic_write(OOF_PATH, result.oof)
    atomic_write(TEST_PATH, result.test)
    payload["runtime_seconds"] = round(time.monotonic() - START, 3)
    atomic_write(RESULT_PATH, payload)
    print(f"Saved {stage} ({fits} fits) {result.name} {result.seeds}", flush=True)


def main():
    warnings.filterwarnings("once", message="The argument 'eval_set' is deprecated.*")
    assert (len(CONFIGS) + len(SEEDS) - 1) * N_SPLITS == 40
    train_df, test_df, _ = load_raw_data()
    y = train_df[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(train_df)
    tr_fe, te_fe = build_features(train_df, test_df, apply_logic_impute=True)
    assert len(set(tr_fe["Group"]) & set(te_fe["Group"])) == 0
    X = add_groupa(tr_fe.drop(columns=TARGET_COL))
    X_test = add_groupa(te_fe)
    folds = prepare_folds(X, X_test, y, groups)

    # Historical OOF probabilities are used only for reporting.
    ref = np.load(OUT_DIR / "exp006_lgbm_reg_spatial_oof.npy")
    p005 = np.load(OUT_DIR / "exp005c_plus_spend_ratio_oof.npy")
    deck_g = X["Deck"].eq("G").to_numpy()
    masks = dict(deck_g=deck_g, deck_g_cryo=deck_g & X["CryoSleep"].eq(True).to_numpy(),
                 boundary_035_065=(p005 >= 0.35) & (p005 <= 0.65))
    cached, summary, candidates = {}, {}, []
    fits = 0
    ranked = []
    try:
        for name in CONFIGS:
            cached[name] = fit_seed(name, SEED, folds, y)
            fits += N_SPLITS
            result = evaluate(name, {SEED: cached[name]}, folds, y, masks, ref)
            candidates.append(result)
            summary[name] = result.metrics
            ranked = rank_candidates(candidates)
            if ranked and (name == "L0" or len(candidates) == len(CONFIGS)):
                checkpoint(ranked[0], "stage_0" if name == "L0" else "stage_1", summary, fits)

        if not ranked:
            raise RuntimeError("No seed-42 configuration passed the gap gate")
        winner = ranked[0].name
        predictions = {SEED: cached[winner]}
        for seed in SEEDS[1:]:
            predictions[seed] = fit_seed(winner, seed, folds, y)
            fits += N_SPLITS
        assert fits == 40
        final = evaluate(winner, predictions, folds, y, masks, ref)
        summary[f"{winner}_5seed"] = final.metrics
        stage = "stage_2"
        if not final.metrics["overfitting_gate_passed"]:
            final = ranked[1] if len(ranked) > 1 else ranked[0]
            stage = "stage_2_fallback"
        checkpoint(final, stage, summary, fits)
    except TimeoutError:
        if not ranked:
            raise
        checkpoint(ranked[0], "budget_fallback", summary, fits)


if __name__ == "__main__":
    main()
