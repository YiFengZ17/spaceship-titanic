"""Round 4: depthwise XGBoost with group-disjoint, cross-fitted target means."""
import os
import time

START = time.monotonic()
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "4"

import json
import sys
from tempfile import NamedTemporaryFile

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss

from cv_framework import (
    N_SPLITS, OUT_DIR, PROJECT_DIR, SEED, TARGET_COL, StratifiedGroupKFold,
    encode_categoricals_per_fold, get_groups, load_raw_data,
)
from features import SPEND_COLS, build_features, get_feature_sets

EXP_ID = "exp018_xgb_nested_te_groupa"
RESULT = PROJECT_DIR / "multi_agent" / "state" / f"round_4_{EXP_ID}_result.json"
OOF = OUT_DIR / f"{EXP_ID}_oof.npy"
TEST = OUT_DIR / f"{EXP_ID}_test.npy"
SEEDS = [42, 1024, 2025, 777, 9999]
M = 30.0
BASE, BASE_CATS = get_feature_sets()["exp005c_plus_spend_ratio"]
CAT_COLS = BASE_CATS + ["Deck_Side", "HomePlanet_Destination", "CabinRegion"]
X0_COLS = BASE + [
    "GroupNum", "CabinNumRelInDeck", "Deck_Side", "HomePlanet_Destination", "CabinRegion",
    "GroupNumChildren", "GroupHasAdult", "FineAgeStageNum",
    "MaxSpendShare", "SpendEntropy", "LogBasicMinusLuxury",
]
TE_COLS = ["TE_Deck_Side_Cryo", "TE_Deck_HP_Cryo", "TE_HP_Dest_Cryo",
           "TE_Cab150_Side", "TE_Deck_Cab300", "TE_FineAge_Cryo"]
X1_COLS = X0_COLS + TE_COLS
assert len(X0_COLS) == 36
assert len(X1_COLS) == 42
assert len(CAT_COLS) == 9
assert len(set(X1_COLS)) == 42 and set(CAT_COLS) <= set(X0_COLS)

COMMON = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
              grow_policy="depthwise", enable_categorical=True, max_cat_to_onehot=4,
              n_estimators=2500, learning_rate=0.025, early_stopping_rounds=100,
              n_jobs=4, nthread=4, max_depth=5, subsample=0.80)
CONFIGS = {
    "X0_no_te_d5": (X0_COLS, dict(min_child_weight=10, gamma=0.08, reg_alpha=0.5,
                                  reg_lambda=8., colsample_bytree=0.65, colsample_bynode=0.75)),
    "X1_te_d5_med": (X1_COLS, dict(min_child_weight=10, gamma=0.08, reg_alpha=0.5,
                                   reg_lambda=10., colsample_bytree=0.60, colsample_bynode=0.70)),
    "X2_te_d5_strong": (X1_COLS, dict(min_child_weight=14, gamma=0.12, reg_alpha=0.8,
                                      reg_lambda=14., colsample_bytree=0.55, colsample_bynode=0.70)),
}


def add_features(df):
    """Return interaction keys separately so raw keys never enter the model."""
    assert TARGET_COL not in df
    def key(s):
        return s.astype("string").fillna("__MISSING__")

    df["GroupNum"] = df["Group"].astype(int)
    deck, side, hp, cryo = (key(df[c]) for c in ("Deck", "Side", "HomePlanet", "CryoSleep"))
    df["Deck_Side"] = deck + "_" + side
    df["HomePlanet_Destination"] = hp + "_" + key(df["Destination"])
    df["CabinRegion"] = key((df["CabinNum"] // 150).astype("Int64"))
    age = df["Age"]
    df["GroupNumChildren"] = age.le(12).groupby(df["Group"]).transform("sum").astype(float)
    df["GroupHasAdult"] = age.ge(18).groupby(df["Group"]).transform("any").astype(int)
    df["FineAgeStageNum"] = pd.cut(age, [-np.inf, 0, 4, 12, 17, 35, np.inf], labels=False)
    shares = df[SPEND_COLS].fillna(0).to_numpy() / df["TotalSpend"].clip(lower=1).to_numpy()[:, None]
    df["MaxSpendShare"] = shares.max(axis=1)
    df["SpendEntropy"] = -(shares * np.log(np.where(shares > 0, shares, 1))).sum(axis=1)
    df["LogBasicMinusLuxury"] = np.log1p(df["BasicSpend"]) - np.log1p(df["LuxurySpend"])
    return pd.DataFrame({
        "TE_Deck_Side_Cryo": df["Deck_Side"] + "_" + cryo,
        "TE_Deck_HP_Cryo": deck + "_" + hp + "_" + cryo,
        "TE_HP_Dest_Cryo": df["HomePlanet_Destination"] + "_" + cryo,
        "TE_Cab150_Side": df["CabinRegion"] + "_" + side,
        "TE_Deck_Cab300": deck + "_" + key((df["CabinNum"] // 300).astype("Int64")),
        "TE_FineAge_Cryo": key(df["FineAgeStageNum"].astype("Int64")) + "_" + cryo,
    })


def smoothed(keys, labels, target):
    prior = labels.mean()
    result = np.empty((len(target), len(TE_COLS)))
    for i, col in enumerate(TE_COLS):
        stats = pd.Series(labels, index=keys.index).groupby(keys[col], sort=False).agg(["sum", "size"])
        means = (stats["sum"] + M * prior) / (stats["size"] + M)
        result[:, i] = target[col].map(means).fillna(prior)
    return result


def nested_te(keys, labels, groups, fold):
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + fold)
    out = np.full((len(keys), len(TE_COLS)), np.nan)
    for tr_idx, va_idx in inner.split(keys, labels, groups):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        out[va_idx] = smoothed(keys.iloc[tr_idx], labels[tr_idx], keys.iloc[va_idx])
    assert np.isfinite(out).all()
    return out


def prepare_folds(train, test, y, groups):
    keys, test_keys = add_features(train), add_features(test)
    outer = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for fold, (tr_idx, va_idx) in enumerate(outer.split(train, y, groups), 1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        tr, va, te = train.iloc[tr_idx].copy(), train.iloc[va_idx].copy(), test.copy()
        deck_max = tr.groupby("Deck")["CabinNum"].max()
        overall_max = tr["CabinNum"].max()
        for frame in (tr, va, te):
            denom = frame["Deck"].map(deck_max)
            frame["CabinNumRelInDeck"] = frame["CabinNum"] / denom.where(denom > 0, overall_max)
        tr_keys = keys.iloc[tr_idx]
        tr[TE_COLS] = nested_te(tr_keys, y[tr_idx], groups[tr_idx], fold)
        # Joint mapping only, with all statistics fitted on the outer training rows.
        targets = pd.concat([keys.iloc[va_idx], test_keys], ignore_index=True)
        mapped = smoothed(tr_keys, y[tr_idx], targets)
        va[TE_COLS], te[TE_COLS] = mapped[:len(va)], mapped[len(va):]
        frames = encode_categoricals_per_fold(tr[X1_COLS], va[X1_COLS], te[X1_COLS], CAT_COLS)
        folds.append((tr_idx, va_idx, frames))
    assert np.array_equal(np.sort(np.concatenate([v for _, v, _ in folds])), np.arange(len(y)))
    return folds


class Deadline(xgb.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        if time.monotonic() - START > 145:
            raise TimeoutError("Training budget exhausted")
        return False


def atomic_save(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        try:
            if isinstance(data, dict):
                tmp.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode())
            else:
                np.save(tmp, data, allow_pickle=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)


def metrics(y, folds, train_probs, oof, test, masks):
    for prob in (oof, test, *train_probs):
        assert np.all((prob >= 0) & (prob <= 1))
    correct = (oof >= 0.5) == y
    fold_scores = [float(correct[v].mean()) for _, v, _ in folds]
    train_scores = [float(((prob >= 0.5) == y[t]).mean())
                    for prob, (t, _, _) in zip(train_probs, folds)]
    train_acc, oof_acc = float(np.mean(train_scores)), float(correct.mean())
    train_val_gap = train_acc - oof_acc
    overfitting_gate_passed = (train_val_gap <= 0.055)
    score = dict(train_acc=train_acc, oof_acc=oof_acc, oof_logloss=float(log_loss(y, oof)),
                 oof_brier=float(np.mean((oof - y)**2)), train_val_gap=train_val_gap,
                 overfitting_gate_passed=overfitting_gate_passed, fold_scores=fold_scores,
                 fold_mean=float(np.mean(fold_scores)), fold_std=float(np.std(fold_scores)),
                 test_pos_rate=float((test >= 0.5).mean()))
    for name, mask in masks.items():
        score[name + "_acc"] = float(correct[mask].mean())
    score["composite"] = (0.50 * oof_acc + 0.15 * score["deck_g_acc"] - 0.35 * score["oof_logloss"]
                          - 0.20 * score["oof_brier"] - 0.10 * score["fold_std"])
    score["eligible"] = overfitting_gate_passed and 0.495 <= score["test_pos_rate"] <= 0.520
    return score


def main():
    train_df, test_df, _ = load_raw_data()
    groups = get_groups(train_df)
    y = train_df[TARGET_COL].astype(int).to_numpy()
    tr_fe, te_fe = build_features(train_df, test_df, apply_logic_impute=True)
    assert len(set(tr_fe["Group"]) & set(te_fe["Group"])) == 0
    tr_fe = tr_fe.drop(columns=TARGET_COL)
    deck = tr_fe["Deck"].eq("G").to_numpy()
    ref = np.load(OUT_DIR / "exp005c_plus_spend_ratio_oof.npy")
    boundary = (ref >= 0.35) & (ref <= 0.65)
    assert boundary.sum() == 1910
    masks = dict(deck_g=deck, deck_g_cryo=deck & tr_fe["CryoSleep"].eq(True).to_numpy(),
                 boundary_035_065=boundary)
    refs = {name: np.load(OUT_DIR / f"{name}_{suffix}_oof.npy") for name, suffix in
            [("exp015", "lgbm_reg_groupa"), ("exp012", "catboost_reg_groupa"),
             ("exp006", "lgbm_reg_spatial")]}
    folds = prepare_folds(tr_fe, te_fe, y, groups)
    total_fits = 0
    history = []

    def fit_seeds(name, seeds, previous=None):
        nonlocal total_fits
        cols, params = CONFIGS[name]
        count = len(seeds)
        if previous is None:
            train_probs = [np.zeros(len(t)) for t, _, _ in folds]
            oof, test = np.zeros(len(y)), np.zeros(len(te_fe))
        else:
            old, old_train, old_oof, old_test = previous
            assert old["config"] == name and old["seeds"] == seeds[:-1]
            train_probs = [p * (count - 1) for p in old_train]
            oof, test = old_oof * (count - 1), old_test * (count - 1)
        for i, (t, v, frames) in enumerate(folds):
            tr, va, te = (f[cols] for f in frames)
            for seed in (seeds if previous is None else seeds[-1:]):
                assert total_fits < 45
                model = xgb.XGBClassifier(**COMMON, **params, random_state=seed, callbacks=[Deadline()])
                total_fits += 1
                model.fit(tr, y[t], eval_set=[(va, y[v])], verbose=False)
                train_probs[i] += model.predict_proba(tr)[:, 1]
                oof[v] += model.predict_proba(va)[:, 1]
                test += model.predict_proba(te)[:, 1].astype(float) / N_SPLITS
            train_probs[i] /= count
        oof /= count
        test /= count
        score = metrics(y, folds, train_probs, oof, test, masks)
        score.update(config=name, seeds=seeds, num_features=len(cols), total_fits=total_fits)
        history.append(score)
        print(f"{name} seeds={count} fits={total_fits} acc={score['oof_acc']:.6f} "
              f"LL={score['oof_logloss']:.6f} gap={score['train_val_gap']:.6f} "
              f"pos={score['test_pos_rate']:.6f} elapsed={time.monotonic()-START:.1f}s", flush=True)
        return score, train_probs, oof, test

    def checkpoint(candidate, status="success"):
        score, _, oof, test = candidate
        cols, params = CONFIGS[score["config"]]
        correlations = {}
        for name, p in refs.items():
            for subset, mask in [("oof", slice(None)), ("deck_g", deck), ("boundary_035_065", boundary)]:
                correlations[f"{subset}_corr_vs_{name}"] = float(np.corrcoef(oof[mask], p[mask])[0, 1])
        result = dict(score, **correlations, exp_id=EXP_ID, round=4, status=status,
                      script_path=f"src/{EXP_ID}.py", model_family="xgboost",
                      oof_path=str(OOF.relative_to(PROJECT_DIR)), test_path=str(TEST.relative_to(PROJECT_DIR)),
                      stage=f"seed_{len(score['seeds'])}_of_5", total_fits=total_fits,
                      ablation_summary=history, params={**COMMON, **params}, feature_cols=cols,
                      boundary_035_065_n=int(boundary.sum()), runtime_seconds=time.monotonic()-START,
                      notes="Two-seed screening on outer OOF, then incremental seed averaging. "
                            "X1/X2 use six group-cross-fitted means (m=30). Train accuracy is the "
                            "mean of fold accuracies. Boundary fixed by exp005c OOF [0.35, 0.65].")
        atomic_save(OOF, oof)
        atomic_save(TEST, test)
        atomic_save(RESULT, result)

    candidates = [fit_seeds(name, SEEDS[:2]) for name in CONFIGS]
    eligible = [c for c in candidates if c[0]["eligible"]]
    if not eligible:
        checkpoint(max(candidates, key=lambda c: c[0]["composite"]), status="failed")
        raise RuntimeError("No candidate passed the two-seed screening gates")
    cutoff = min(c[0]["oof_logloss"] for c in eligible) + 0.0015
    winner = max((c for c in eligible if c[0]["oof_logloss"] <= cutoff),
                 key=lambda c: c[0]["composite"])
    checkpoint(winner)
    for count in range(3, len(SEEDS) + 1):
        winner = fit_seeds(winner[0]["config"], SEEDS[:count], winner)
        checkpoint(winner)
    assert total_fits == 45


if __name__ == "__main__":
    main()
