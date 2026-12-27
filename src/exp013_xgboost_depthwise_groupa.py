"""Round 3: depthwise XGBoost, GroupA and spend composition. At most 45 fits."""
import os
import sys
import time

START = time.monotonic()
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss

from cv_framework import (
    N_SPLITS, OUT_DIR, PROJECT_DIR, SEED, TARGET_COL, StratifiedGroupKFold,
    encode_categoricals_per_fold, get_groups, load_raw_data,
)
from features import SPEND_COLS, build_features, get_feature_sets

EXP_ID = Path(__file__).stem
RESULT = PROJECT_DIR / "multi_agent" / "state" / f"round_3_{EXP_ID}_result.json"
OOF = OUT_DIR / f"{EXP_ID}_oof.npy"
TEST = OUT_DIR / f"{EXP_ID}_test.npy"
BASE, BASE_CATS = get_feature_sets()["exp005c_plus_spend_ratio"]
CATS = BASE_CATS + ["Deck_Side"]
V1 = BASE + ["GroupNum", "Deck_Side", "CabinNumRelInDeck",
             "GroupNumChildren", "GroupHasAdult", "FineAgeStageNum"]
RATIOS = [col + "Ratio" for col in SPEND_COLS]
V2 = V1 + RATIOS + ["MaxSpendShare", "SpendEntropy"]
V3 = V2 + ["DeckSideFreq", "HomeDestFreq"]
VIEWS = {"V1_base_groupa": V1, "V2_plus_spend_struct": V2, "V3_plus_fold_freq": V3}
COMMON = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
              grow_policy="depthwise", enable_categorical=True, max_cat_to_onehot=4,
              n_estimators=2500, learning_rate=0.025, early_stopping_rounds=100,
              n_jobs=4, nthread=4)
CONFIGS = {
    "D0": dict(max_depth=5, colsample_bytree=0.50, colsample_bynode=0.65,
               subsample=0.80, min_child_weight=10, gamma=0.08, reg_alpha=0.4, reg_lambda=6.0),
    "D1_strong_col": dict(max_depth=5, colsample_bytree=0.45, colsample_bynode=0.60,
                          subsample=0.75, min_child_weight=8, gamma=0.05, reg_alpha=0.2, reg_lambda=8.0),
    "D2_depth4": dict(max_depth=4, colsample_bytree=0.55, colsample_bynode=0.70,
                      subsample=0.85, min_child_weight=8, gamma=0.05, reg_alpha=0.3, reg_lambda=5.0),
}


def add_features(df):
    def pair(a, b):
        return df[a].fillna("__MISSING__") + "_" + df[b].fillna("__MISSING__")

    df["GroupNum"] = df["Group"].astype(int)
    df["Deck_Side"] = pair("Deck", "Side")
    df["HomeDestKey"] = pair("HomePlanet", "Destination")
    age = df["Age"]
    df["GroupNumChildren"] = age.le(12).groupby(df["Group"]).transform("sum").astype(float)
    df["GroupHasAdult"] = age.ge(18).groupby(df["Group"]).transform("any").astype(int)
    df["FineAgeStageNum"] = pd.cut(age, [-np.inf, 0, 4, 12, 17, 35, np.inf], labels=False)
    shares = df[SPEND_COLS].fillna(0).to_numpy() / (df["TotalSpend"].to_numpy()[:, None] + 1e-5)
    df[RATIOS] = shares
    df["MaxSpendShare"] = shares.max(axis=1)
    df["SpendEntropy"] = -(shares * np.log(np.where(shares > 0, shares, 1))).sum(axis=1)


def prepare_folds(tr_fe, te_fe, y, groups):
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for tr_idx, va_idx in splitter.split(tr_fe, y, groups):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        X_tr, X_va, X_te = tr_fe.iloc[tr_idx].copy(), tr_fe.iloc[va_idx].copy(), te_fe.copy()
        deck_max = X_tr.groupby("Deck")["CabinNum"].max()
        overall_max = X_tr["CabinNum"].max()
        deck_freq = X_tr["Deck_Side"].value_counts()
        home_freq = X_tr["HomeDestKey"].value_counts()
        for frame in (X_tr, X_va, X_te):
            denom = frame["Deck"].map(deck_max)
            frame["CabinNumRelInDeck"] = frame["CabinNum"] / denom.where(denom > 0, overall_max)
            frame["DeckSideFreq"] = frame["Deck_Side"].map(deck_freq).fillna(0.0)
            frame["HomeDestFreq"] = frame["HomeDestKey"].map(home_freq).fillna(0.0)
        frames = encode_categoricals_per_fold(X_tr[V3], X_va[V3], X_te[V3], CATS)
        folds.append((tr_idx, va_idx, frames))
    assert np.array_equal(np.sort(np.concatenate([va for _, va, _ in folds])), np.arange(len(y)))
    return folds


class Deadline(xgb.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        if time.monotonic() - START >= 144:
            raise TimeoutError("Fit budget exhausted")
        return False


@dataclass
class Candidate:
    view: str
    config: str
    seeds: list
    train: list
    oof: np.ndarray
    test: np.ndarray
    metrics: dict


def check_probs(p, n):
    assert p.shape == (n,) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def atomic_write(path, data):
    # Stage beside the destination so replacement is atomic on this filesystem.
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as f:
        try:
            if isinstance(data, np.ndarray):
                np.save(f, data, allow_pickle=False)
            else:
                f.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def rank(c):
    m = c.metrics
    return (-m["oof_acc"], m["oof_corr_vs_exp006"], -m["deck_g_acc"], m["oof_logloss"])


def choose_view(candidates):
    base = candidates[0].metrics
    valid = [c for c in candidates if c.metrics["overfitting_gate_passed"]]
    preferred = []
    for c in valid:
        m = c.metrics
        gain = m["oof_acc"] - base["oof_acc"]
        if (gain >= 0.0015 or (gain >= 0.001 and m["deck_g_acc"] > base["deck_g_acc"])) and (
            m["oof_logloss"] <= base["oof_logloss"] + 0.0015
        ):
            preferred.append(c)
    if preferred:
        return min(preferred, key=rank), "L008 improvement over V1"
    if valid:
        return min(valid, key=rank), "No L008 uplift. Ranked eligible views by accuracy then correlation."
    # Only a tuning input. Never promote a failed gate to a successful checkpoint.
    return min(candidates, key=lambda c: c.metrics["train_val_gap"]), "All D0 gaps failed. Retune only."


def choose_configs(candidates):
    valid = [c for c in candidates if c.metrics["overfitting_gate_passed"]]
    if not valid:
        return [], "All configurations failed the gap gate."
    limit = min(c.metrics["oof_logloss"] for c in valid) + 0.001
    near = [c for c in valid if c.metrics["oof_logloss"] <= limit]
    diverse = [c for c in near if c.metrics["oof_corr_vs_exp006"] <= 0.993]
    reason = "Correlation target met." if diverse else "No eligible near-best loss configuration met r <= 0.993."
    return sorted(valid, key=lambda c: (c not in near, c not in diverse, rank(c))), reason


def main():
    train_df, test_df, _ = load_raw_data()
    groups = get_groups(train_df)
    y = train_df[TARGET_COL].astype(int).to_numpy()
    tr_fe, te_fe = build_features(train_df, test_df, apply_logic_impute=True)
    assert len(set(tr_fe["Group"]) & set(te_fe["Group"])) == 0
    tr_fe = tr_fe.drop(columns=TARGET_COL)
    for frame in (tr_fe, te_fe):
        add_features(frame)
    folds = prepare_folds(tr_fe, te_fe, y, groups)
    p006 = np.load(OUT_DIR / "exp006_lgbm_reg_spatial_oof.npy")
    p005c = np.load(OUT_DIR / "exp005c_plus_spend_ratio_oof.npy")
    check_probs(p006, 8693)
    check_probs(p005c, 8693)
    boundary = (p005c >= 0.35) & (p005c <= 0.65)
    deck = tr_fe["Deck"].eq("G").to_numpy()
    cryo = deck & tr_fe["CryoSleep"].eq(True).to_numpy()
    total_fits = 0
    history = []
    notes = ["Named columns give 31/38/40 features (25 + 6 + 7 + 2), one fewer per view than stated.",
             "Boundary fixed by exp005c OOF in [0.35,0.65]. Train accuracy is the mean across folds."]

    def evaluate(view, config, seeds, previous=None):
        nonlocal total_fits
        cols = VIEWS[view]
        all_seeds = (previous.seeds if previous else []) + seeds
        old_n = len(all_seeds) - len(seeds)
        oof = np.full(len(y), np.nan)
        test = np.zeros(len(test_df))
        if previous:
            assert (previous.view, previous.config) == (view, config)
            test += previous.test * old_n
        train_preds, train_scores, fold_scores = [], [], []
        for i, (ti, vi, frames) in enumerate(folds):
            X_tr, X_va, X_te = (frame[cols] for frame in frames)
            tr = previous.train[i] * old_n if previous else np.zeros(len(ti))
            va = previous.oof[vi] * old_n if previous else np.zeros(len(vi))
            for seed in seeds:
                if time.monotonic() - START >= 143:
                    raise TimeoutError("Stop before the next fit")
                assert total_fits < 45
                model = xgb.XGBClassifier(**COMMON, **CONFIGS[config], random_state=seed,
                                          callbacks=[Deadline()])
                total_fits += 1
                model.fit(X_tr, y[ti], eval_set=[(X_va, y[vi])], verbose=False)
                tr += model.predict_proba(X_tr)[:, 1]
                va += model.predict_proba(X_va)[:, 1]
                test += model.predict_proba(X_te)[:, 1].astype(float) / N_SPLITS
            tr /= len(all_seeds)
            train_preds.append(tr)
            oof[vi] = va / len(all_seeds)
            train_scores.append(float(((tr >= 0.5) == y[ti]).mean()))
            fold_scores.append(float(((oof[vi] >= 0.5) == y[vi]).mean()))
        test /= len(all_seeds)
        check_probs(oof, 8693)
        check_probs(test, 4277)
        correct = (oof >= 0.5) == y
        train_acc, oof_acc = float(np.mean(train_scores)), float(correct.mean())
        train_val_gap = train_acc - oof_acc
        overfitting_gate_passed = (train_val_gap <= 0.055)
        metrics = dict(
            view=view, config=config, seeds=all_seeds, num_features=len(cols),
            train_acc=train_acc, oof_acc=oof_acc, oof_logloss=float(log_loss(y, oof)),
            train_val_gap=train_val_gap, overfitting_gate_passed=overfitting_gate_passed,
            fold_scores=fold_scores, fold_mean=float(np.mean(fold_scores)), fold_std=float(np.std(fold_scores)),
            test_pos_rate=float((test >= 0.5).mean()), deck_g_acc=float(correct[deck].mean()),
            deck_g_cryo_acc=float(correct[cryo].mean()), boundary_035_065_acc=float(correct[boundary].mean()),
            oof_corr_vs_exp006=float(np.corrcoef(oof, p006)[0, 1]),
            boundary_035_065_corr_vs_exp006=float(np.corrcoef(oof[boundary], p006[boundary])[0, 1]),
            deck_g_corr_vs_exp006=float(np.corrcoef(oof[deck], p006[deck])[0, 1]),
        )
        history.append(metrics)
        print(f"{total_fits} fits {time.monotonic()-START:.2f}s", json.dumps(metrics), flush=True)
        return Candidate(view, config, all_seeds, train_preds, oof, test, metrics)

    def save(c, stage):
        atomic_write(OOF, c.oof)
        atomic_write(TEST, c.test)
        report = dict(exp_id=EXP_ID, round=3, script_path=f"src/{EXP_ID}.py", model_family="xgboost",
                      status="success" if c.metrics["overfitting_gate_passed"] else "failed",
                      **c.metrics, notes=" ".join(notes), stage=stage, total_fits=total_fits,
                      runtime_seconds=round(time.monotonic() - START, 3), ablation_summary=history,
                      features=VIEWS[c.view], params={**COMMON, **CONFIGS[c.config]},
                      oof_path=str(OOF.relative_to(PROJECT_DIR)), test_path=str(TEST.relative_to(PROJECT_DIR)))
        atomic_write(RESULT, report)
        print(f"Saved {stage}: {c.view} {c.config} {c.seeds} | {notes[-1]}", flush=True)

    best = None
    try:
        views = [evaluate(v, "D0", [SEED]) for v in VIEWS]
        best, reason = choose_view(views)
        notes.append(reason)
        save(best, "stage1")
        configs = [best] + [evaluate(best.view, k, [SEED]) for k in ("D1_strong_col", "D2_depth4")]
        ranked, reason = choose_configs(configs)
        notes.append(reason)
        if not ranked:
            save(best, "failed_gate")
            return
        best = ranked[0]
        save(best, "stage2")
        ensemble = evaluate(best.view, best.config, [1024, 2025, 777, 9999], previous=best)
        assert total_fits == 45
        if ensemble.metrics["overfitting_gate_passed"]:
            best = ensemble
        else:
            notes.append("Ensemble gap failed. Used next eligible single-seed configuration if available.")
            best = ranked[1] if len(ranked) > 1 else best
        save(best, "stage3")
    except TimeoutError:
        if best is None:
            raise
        notes.append("Time limit reached. Retained last complete checkpoint.")
        save(best, "time_limit")


if __name__ == "__main__":
    main()
