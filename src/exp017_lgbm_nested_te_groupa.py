"""Round 4: compare GroupA LightGBM with and without nested group target encoding."""

import os
import sys
import time

START = time.monotonic()
sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "4"

import json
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

EXP_ID = "exp017_lgbm_nested_te_groupa"
OOF_PATH = OUT_DIR / f"{EXP_ID}_oof.npy"
TEST_PATH = OUT_DIR / f"{EXP_ID}_test.npy"
RESULT_PATH = PROJECT_DIR / "multi_agent" / "state" / f"round_4_{EXP_ID}_result.json"
SEEDS = [42, 1024, 2025, 777, 9999]
SMOOTHING = 25.0
MISSING = "__MISSING__"
BASE, CATS = get_feature_sets()["exp005c_plus_spend_ratio"]
CAT_COLS = CATS + ["Deck_Side", "HomePlanet_Destination", "CabinRegion", "FineAgeStage"]
F0_COLS = BASE + [
    "GroupNum", "CabinNumRelInDeck", "Deck_Side", "HomePlanet_Destination",
    "CabinRegion", "GroupNumChildren", "GroupHasAdult", "FineAgeStage",
]
TE_COLS = [
    "TE_Deck_Side_Cryo", "TE_Deck_HP_Cryo", "TE_HP_Dest_Cryo",
    "TE_Cab150_Side", "TE_Deck_Cab300", "TE_FineAge_Cryo",
]
F1_COLS = F0_COLS + TE_COLS
assert len(F0_COLS) == 33
assert len(F1_COLS) == 39
assert len(CAT_COLS) == 10
assert len(set(F1_COLS)) == 39 and set(CAT_COLS) <= set(F0_COLS)

CONTROL = "T0_no_te_L3"
CONFIGS = {
    CONTROL: dict(min_child_samples=35, min_child_weight=3.0, min_split_gain=0.005,
                  path_smooth=6.0, colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=6.0),
    "T1_te_reg_L3": dict(min_child_samples=35, min_child_weight=3.0, min_split_gain=0.005,
                         path_smooth=6.0, colsample_bytree=0.70, reg_alpha=0.6, reg_lambda=8.0),
    "T2_te_strong_reg": dict(min_child_samples=45, min_child_weight=5.0, min_split_gain=0.01,
                             path_smooth=10.0, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=10.0),
}


def features_and_keys(frame):
    assert TARGET_COL not in frame
    x = frame[BASE].copy()
    group, age = frame["Group"], frame["Age"]
    x["GroupNum"] = group.astype(int)
    x["GroupNumChildren"] = age.le(12).groupby(group).transform("sum").astype(float)
    x["GroupHasAdult"] = age.ge(18).groupby(group).transform("any").astype(int)
    x["FineAgeStage"] = pd.cut(
        age, [-np.inf, 0, 4, 12, 17, 35, np.inf],
        labels=["infant_0", "toddler_1_4", "child_5_12", "teen_13_17", "adult_18_35", "senior_36p"],
    ).astype("string").fillna(MISSING)
    deck, side, hp, dest, cryo = (
        x[c].astype("string").fillna(MISSING)
        for c in ("Deck", "Side", "HomePlanet", "Destination", "CryoSleep")
    )
    x["Deck_Side"] = deck + "_" + side
    x["HomePlanet_Destination"] = hp + "_" + dest
    x["CabinRegion"] = (x["CabinNum"] // 150).astype("Int64").astype("string").fillna(MISSING)
    cab300 = (x["CabinNum"] // 300).astype("Int64").astype("string").fillna(MISSING)
    keys = pd.DataFrame({
        "TE_Deck_Side_Cryo": x["Deck_Side"] + "|" + cryo,
        "TE_Deck_HP_Cryo": deck + "|" + hp + "|" + cryo,
        "TE_HP_Dest_Cryo": x["HomePlanet_Destination"] + "|" + cryo,
        "TE_Cab150_Side": x["CabinRegion"] + "|" + side,
        "TE_Deck_Cab300": deck + "|" + cab300,
        "TE_FineAge_Cryo": x["FineAgeStage"] + "|" + cryo,
    })
    assert keys.columns.tolist() == TE_COLS and not keys.isna().any().any()
    return x, keys


def smooth(keys_fit, labels, keys_out):
    prior = float(labels.mean())
    target = pd.Series(labels, index=keys_fit.index)
    result = np.empty((len(keys_out), len(TE_COLS)))
    for j, col in enumerate(TE_COLS):
        stats = target.groupby(keys_fit[col], sort=False).agg(["sum", "count"])
        rates = (stats["sum"] + SMOOTHING * prior) / (stats["count"] + SMOOTHING)
        result[:, j] = keys_out[col].map(rates).fillna(prior)
    return result


def nested_te(keys_tr, y_tr, groups_tr, keys_va, keys_te, fold):
    inner = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + fold)
    encoded = np.full((len(y_tr), len(TE_COLS)), np.nan)
    for fit, hold in inner.split(keys_tr, y_tr, groups_tr):
        assert len(set(groups_tr[fit]) & set(groups_tr[hold])) == 0
        assert np.isnan(encoded[hold]).all()
        encoded[hold] = smooth(keys_tr.iloc[fit], y_tr[fit], keys_tr.iloc[hold])
    external = smooth(keys_tr, y_tr, pd.concat([keys_va, keys_te], ignore_index=True))
    assert np.isfinite(encoded).all() and np.isfinite(external).all()
    return encoded, external[:len(keys_va)], external[len(keys_va):]


def prepare_folds(x, test, keys, test_keys, y, groups):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for fold, (tr_idx, va_idx) in enumerate(cv.split(x, y, groups), start=1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        train = x.iloc[tr_idx]
        global_max = train["CabinNum"].max()
        maxima = train.groupby("Deck")["CabinNum"].max()
        maxima = maxima.where(maxima > 0, global_max)
        frames = []
        for part in (train, x.iloc[va_idx], test):
            denom = part["Deck"].map(maxima).fillna(global_max)
            frames.append(part.assign(CabinNumRelInDeck=part["CabinNum"] / denom)[F0_COLS])
        base = encode_categoricals_per_fold(*frames, CAT_COLS)
        te = nested_te(keys.iloc[tr_idx], y[tr_idx], groups[tr_idx], keys.iloc[va_idx], test_keys, fold)
        full = tuple(pd.concat([df, pd.DataFrame(values, columns=TE_COLS, index=df.index)], axis=1)
                     for df, values in zip(base, te))
        assert all(df.columns.tolist() == F1_COLS for df in full)
        folds.append((tr_idx, va_idx, base, full))
    assert np.array_equal(np.sort(np.concatenate([f[1] for f in folds])), np.arange(len(y)))
    return folds


def deadline(_env=None):
    if time.monotonic() - START >= 144:
        raise TimeoutError("Training time limit")


@dataclass
class Budget:
    fits: int = 0

    def fit_seed(self, name, seed, folds, y):
        predictions = []
        for tr_idx, va_idx, base, full in folds:
            deadline()
            frames = base if name == CONTROL else full
            model = lgb.LGBMClassifier(
                objective="binary", metric="binary_logloss", n_estimators=2500, learning_rate=0.02,
                num_leaves=15, max_depth=5, subsample=0.80, subsample_freq=1,
                n_jobs=4, num_threads=4, verbose=-1, random_state=seed, **CONFIGS[name],
            )
            assert self.fits < 45
            self.fits += 1
            model.fit(frames[0], y[tr_idx], eval_X=frames[1], eval_y=y[va_idx],
                      callbacks=[deadline, lgb.early_stopping(stopping_rounds=100, verbose=False)])
            predictions.append(tuple(model.predict_proba(df, num_threads=4)[:, 1] for df in frames))
        print(f"{name} seed={seed} fits={self.fits} elapsed={time.monotonic()-START:.2f}s", flush=True)
        return predictions


@dataclass
class Result:
    name: str
    seeds: list
    oof: np.ndarray
    test: np.ndarray
    metrics: dict


def evaluate(name, predictions, folds, y, masks, refs):
    oof = np.full(len(y), np.nan)
    test = np.zeros(len(folds[0][2][2]))
    train_scores, fold_scores = [], []
    for i, (tr_idx, va_idx, _, _) in enumerate(folds):
        tr, va, te = (np.mean(parts, axis=0) for parts in zip(*(p[i] for p in predictions.values())))
        oof[va_idx] = va
        test += te / N_SPLITS
        train_scores.append(float(accuracy_score(y[tr_idx], tr >= 0.5)))
        fold_scores.append(float(accuracy_score(y[va_idx], va >= 0.5)))
    for probs, size in ((oof, 8693), (test, 4277)):
        assert probs.shape == (size,) and np.isfinite(probs).all()
        assert ((0 <= probs) & (probs <= 1)).all()
    train_acc = float(np.mean(train_scores))
    oof_acc = float(accuracy_score(y, oof >= 0.5))
    train_val_gap = train_acc - oof_acc
    overfitting_gate_passed = (train_val_gap <= 0.055)
    m = dict(train_acc=train_acc, oof_acc=oof_acc, oof_logloss=float(log_loss(y, oof)),
             oof_brier=float(np.mean((oof - y)**2)), train_val_gap=train_val_gap,
             overfitting_gate_passed=overfitting_gate_passed, fold_scores=fold_scores,
             fold_train_scores=train_scores, fold_mean=float(np.mean(fold_scores)),
             fold_std=float(np.std(fold_scores)), test_pos_rate=float((test >= 0.5).mean()))
    for key, mask in masks.items():
        m[f"{key}_acc"] = float(accuracy_score(y[mask], oof[mask] >= 0.5))
    for key in ("oof", "deck_g", "boundary_035_065"):
        mask = masks.get(key, slice(None))
        for ref_id, ref in refs.items():
            m[f"{key}_corr_vs_{ref_id}"] = float(np.corrcoef(oof[mask], ref[mask])[0, 1])
    m["composite_score"] = (0.50 * oof_acc + 0.15 * m["deck_g_acc"] - 0.35 * m["oof_logloss"]
                            - 0.20 * m["oof_brier"] - 0.10 * m["fold_std"])
    print(f"{name} seeds={len(predictions)} acc={oof_acc:.6f} gap={train_val_gap:.6f} "
          f"LL={m['oof_logloss']:.6f} G={m['deck_g_acc']:.6f} test={m['test_pos_rate']:.6f}", flush=True)
    return Result(name, list(predictions), oof, test, m)


def eligible(result):
    m = result.metrics
    return m["overfitting_gate_passed"] and 0.495 <= m["test_pos_rate"] <= 0.520


def select(candidates):
    valid = [r for r in candidates if eligible(r)]
    if not valid:
        return None
    limit = min(r.metrics["oof_logloss"] for r in valid) + 0.0015
    return max((r for r in valid if r.metrics["oof_logloss"] <= limit),
               key=lambda r: r.metrics["composite_score"])


def atomic_write(path, data):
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
    assert eligible(result)
    use_te = result.name != CONTROL
    payload = dict(
        exp_id=EXP_ID, round=4, script_path=f"src/{EXP_ID}.py", model_family="lightgbm",
        status="success", stage=stage, selected_config=result.name, seeds=result.seeds,
        num_features=len(F1_COLS if use_te else F0_COLS), total_fits=fits,
        feature_view="F1_plus_nested_te" if use_te else "F0_groupa_cabinreg",
        ablation_summary=summary, boundary_035_065_n=1910,
        oof_path=str(OOF_PATH.relative_to(PROJECT_DIR)), test_path=str(TEST_PATH.relative_to(PROJECT_DIR)),
        notes=("Two-seed screening with gap, test rate and LogLoss filters, then composite ranking. "
               "Fold-local deck maxima and categorical vocabularies. T1/T2 use six group-cross-fitted "
               "target encodings (m=25), T0 uses none. Fixed exp005c OOF boundary [0.35, 0.65]."),
        **result.metrics,
    )
    atomic_write(OOF_PATH, result.oof)
    atomic_write(TEST_PATH, result.test)
    payload["runtime_seconds"] = round(time.monotonic() - START, 3)
    atomic_write(RESULT_PATH, payload)
    print(f"Saved {stage} {result.name} seeds={result.seeds}", flush=True)


def main():
    assert (2 * len(CONFIGS) + len(SEEDS) - 2) * N_SPLITS == 45
    train_df, test_df, _ = load_raw_data()
    groups = get_groups(train_df)
    y = train_df[TARGET_COL].astype(int).to_numpy()
    tr_fe, te_fe = build_features(train_df, test_df, apply_logic_impute=True)
    assert len(set(tr_fe["Group"]) & set(te_fe["Group"])) == 0
    x, keys = features_and_keys(tr_fe.drop(columns=TARGET_COL))
    test, test_keys = features_and_keys(te_fe)
    folds = prepare_folds(x, test, keys, test_keys, y, groups)

    refs = {name.split("_")[0]: np.load(OUT_DIR / f"{name}_oof.npy") for name in (
        "exp015_lgbm_reg_groupa", "exp012_catboost_reg_groupa", "exp006_lgbm_reg_spatial")}
    p005 = np.load(OUT_DIR / "exp005c_plus_spend_ratio_oof.npy")
    boundary = (p005 >= 0.35) & (p005 <= 0.65)
    assert boundary.sum() == 1910
    deck_g = x["Deck"].eq("G").fillna(False).to_numpy(dtype=bool)
    masks = dict(deck_g=deck_g, deck_g_cryo=deck_g & x["CryoSleep"].eq(True).to_numpy(dtype=bool),
                 boundary_035_065=boundary)
    budget = Budget()
    cache, candidates, summary = {}, [], {}
    saved = None
    try:
        for name in CONFIGS:
            cache[name] = {s: budget.fit_seed(name, s, folds, y) for s in SEEDS[:2]}
            result = evaluate(name, cache[name], folds, y, masks, refs)
            candidates.append(result)
            summary[name] = result.metrics
            saved = select(candidates)
            if saved is not None:
                stage = "stage_1" if len(candidates) == len(CONFIGS) else "screening"
                checkpoint(saved, stage, summary, budget.fits)
        if saved is None:
            raise RuntimeError("No eligible two-seed candidate")
        winner = saved.name
        predictions = cache[winner]
        for seed in SEEDS[2:]:
            predictions[seed] = budget.fit_seed(winner, seed, folds, y)
            result = evaluate(winner, predictions, folds, y, masks, refs)
            summary[f"{winner}_{len(predictions)}seed"] = result.metrics
            if eligible(result):
                saved = result
                stage = f"stage_2_seed_{len(predictions)}"
            else:
                stage = "stage_2_compliant_fallback"
            checkpoint(saved, stage, summary, budget.fits)
        assert budget.fits == 45
    except TimeoutError:
        if saved is None:
            raise
        checkpoint(saved, "budget_fallback", summary, budget.fits)


if __name__ == "__main__":
    main()
