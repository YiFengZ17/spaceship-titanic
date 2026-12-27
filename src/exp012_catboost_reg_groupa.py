"""Round 3: CatBoost + GroupA, four regularization settings and five seeds."""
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
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import log_loss

from cv_framework import (
    N_SPLITS, OUT_DIR, PROJECT_DIR, SEED, TARGET_COL, StratifiedGroupKFold,
    get_groups, load_raw_data,
)
from features import build_features, get_feature_sets

EXP_ID = "exp012_catboost_reg_groupa"
OOF_PATH = OUT_DIR / f"{EXP_ID}_oof.npy"
TEST_PATH = OUT_DIR / f"{EXP_ID}_test.npy"
RESULT_PATH = PROJECT_DIR / "multi_agent" / "state" / f"round_3_{EXP_ID}_result.json"
BASE, CATS = get_feature_sets()["exp005c_plus_spend_ratio"]
ROW_CATS = ["Deck_Side", "HomePlanet_Destination", "CabinRegion"]
FEATURES = BASE + ["GroupNum", *ROW_CATS, "GroupNumChildren", "GroupHasAdult", "FineAgeStage"]
CAT_COLS = CATS + ROW_CATS + ["FineAgeStage"]
SEEDS = [42, 1024, 2025, 777, 9999]
COMMON = dict(
    loss_function="Logloss", eval_metric="Logloss", iterations=2500, learning_rate=0.03,
    early_stopping_rounds=120, thread_count=4, allow_writing_files=False, verbose=False,
    depth=5, max_ctr_complexity=2, one_hot_max_size=12, grow_policy="SymmetricTree",
)
CONFIGS = {
    "R0": dict(l2_leaf_reg=20.0, rsm=0.80, random_strength=2.5, bagging_temperature=0.9),
    "R1": dict(l2_leaf_reg=18.0, rsm=0.80, random_strength=2.0, bagging_temperature=0.8),
    "R2": dict(l2_leaf_reg=22.0, rsm=0.75, random_strength=2.5, bagging_temperature=0.9),
    "R3": dict(l2_leaf_reg=26.0, rsm=0.75, random_strength=3.0, bagging_temperature=0.9),
}


def make_features(df):
    x = df[BASE].copy()
    for col in CATS:
        x[col] = x[col].where(x[col].notna(), "__MISSING__").astype(str)
    group = df["Group"]
    x["GroupNum"] = group.astype(int)
    x["Deck_Side"] = x["Deck"] + "_" + x["Side"]
    x["HomePlanet_Destination"] = x["HomePlanet"] + "_" + x["Destination"]
    x["CabinRegion"] = (x["CabinNum"] // 150).astype("Int64").astype("string").fillna("__MISSING__").astype(str)
    age = x["Age"]
    x["GroupNumChildren"] = age.le(12).groupby(group).transform("sum").astype(float)
    x["GroupHasAdult"] = age.ge(18).groupby(group).transform("any").astype(int)
    x["FineAgeStage"] = np.select(
        [age.eq(0), age.le(4), age.le(12), age.le(17), age.le(35), age.gt(35)],
        ["infant_0", "toddler_1_4", "child_5_12", "teen_13_17", "adult_18_35", "senior_36p"],
        default="__MISSING__",
    )
    assert list(x) == FEATURES and len(FEATURES) == 32 and len(CAT_COLS) == 10
    assert not x[CAT_COLS].isna().any().any()
    return x


def elapsed():
    return time.monotonic() - START


class Deadline:
    # Leave time for model cleanup, checkpoint publication and interpreter exit.
    def after_iteration(self, info):
        return elapsed() < 144


def atomic_write(path, value):
    # Same-directory staging keeps each replacement atomic. Publish JSON last.
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        tmp = Path(f.name)
        try:
            if isinstance(value, np.ndarray):
                np.save(f, value, allow_pickle=False)
            else:
                f.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def summarize(runs, splits, y, masks, references):
    # runs[seed][fold] contains training, validation and test probabilities.
    oof = np.full(len(y), np.nan)
    test = np.zeros(4277)
    train_scores, fold_scores = [], []
    for i, (tr, va) in enumerate(splits):
        p_tr, p_va, p_te = (
            np.mean([run[i][j] for run in runs], axis=0) for j in range(3)
        )
        train_scores.append(float(np.mean((p_tr >= 0.5) == y[tr])))
        fold_scores.append(float(np.mean((p_va >= 0.5) == y[va])))
        oof[va] = p_va
        test += p_te / N_SPLITS
    for p, size in [(oof, 8693), (test, 4277)]:
        assert p.shape == (size,) and np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
    correct = (oof >= 0.5) == y
    train_acc, oof_acc = float(np.mean(train_scores)), float(correct.mean())
    train_val_gap = train_acc - oof_acc
    overfitting_gate_passed = (train_val_gap <= 0.055)
    metrics = dict(
        train_acc=train_acc, oof_acc=oof_acc, oof_logloss=float(log_loss(y, oof)),
        train_val_gap=train_val_gap, overfitting_gate_passed=overfitting_gate_passed,
        fold_mean=float(np.mean(fold_scores)), fold_std=float(np.std(fold_scores)),
        fold_scores=fold_scores, test_pos_rate=float(np.mean(test >= 0.5)),
    )
    for name, mask in masks.items():
        metrics[f"{name}_acc"] = float(correct[mask].mean())
    for name, ref in references.items():
        metrics[f"oof_corr_vs_{name}"] = float(np.corrcoef(oof, ref)[0, 1])
        for subset in ("boundary_035_065", "deck_g"):
            mask = masks[subset]
            metrics[f"{subset}_corr_vs_{name}"] = float(np.corrcoef(oof[mask], ref[mask])[0, 1])
    return metrics, oof, test


def select_config(candidates):
    eligible = {k: v for k, v in candidates.items() if v["overfitting_gate_passed"]}
    if not eligible:
        return None
    limit = min(m["oof_logloss"] for m in eligible.values()) + 0.0015

    def rank(k):
        m = eligible[k]
        return (0.8 * m["oof_acc"] + 0.2 * m["deck_g_acc"], m["oof_acc"], -m["oof_logloss"])

    return max((k for k, m in eligible.items() if m["oof_logloss"] <= limit), key=rank)


def main():
    train_df, test_df, _ = load_raw_data()
    tr_fe, te_fe = build_features(train_df, test_df, apply_logic_impute=True)
    assert len(set(tr_fe["Group"]) & set(te_fe["Group"])) == 0
    x, x_test = make_features(tr_fe.drop(columns=TARGET_COL)), make_features(te_fe)
    y = train_df[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(train_df)
    assert (N_SPLITS, SEED) == (5, 42)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(cv.split(x, y, groups))
    pools = []
    for tr_idx, va_idx in splits:
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        pools.append((
            Pool(x.iloc[tr_idx], y[tr_idx], cat_features=CAT_COLS, thread_count=4),
            Pool(x.iloc[va_idx], y[va_idx], cat_features=CAT_COLS, thread_count=4),
        ))
    test_pool = Pool(x_test, cat_features=CAT_COLS, thread_count=4)
    # Historical probabilities are diagnostics only. Use exp009's fixed boundary.
    p005 = np.load(OUT_DIR / "exp005c_plus_spend_ratio_oof.npy")
    deck_g = x["Deck"].eq("G").to_numpy()
    masks = dict(deck_g=deck_g, deck_g_cryo=deck_g & x["CryoSleep"].eq("True").to_numpy(),
                 boundary_035_065=(p005 >= 0.35) & (p005 <= 0.65))
    references = {"exp006": np.load(OUT_DIR / "exp006_lgbm_reg_spatial_oof.npy")}
    p007 = OUT_DIR / "exp007_catboost_oblivious_oof.npy"
    if p007.exists():
        references["exp007"] = np.load(p007)

    total_fits = 0
    history = []
    candidates, cache = {}, {}

    def fit_seed(config, seed):
        nonlocal total_fits
        predictions = []
        for tr, va in pools:
            if elapsed() >= 144:
                raise TimeoutError
            assert total_fits < 40
            model = CatBoostClassifier(**COMMON, **CONFIGS[config], random_seed=seed)
            total_fits += 1
            model.fit(tr, eval_set=va, use_best_model=True, callbacks=[Deadline()])
            if elapsed() >= 144:
                raise TimeoutError
            predictions.append(tuple(
                model.predict_proba(pool, thread_count=4)[:, 1] for pool in (tr, va, test_pool)
            ))
        return predictions

    def evaluate(config, runs):
        result = summarize(runs, splits, y, masks, references)
        m = result[0]
        history.append(dict(config=config, seeds=SEEDS[:len(runs)], params=CONFIGS[config], **m))
        print(f"{elapsed():.1f}s | fits={total_fits} {config} x{len(runs)} | "
              f"OOF={m['oof_acc']:.6f} LL={m['oof_logloss']:.6f} "
              f"gap={m['train_val_gap']:.6f} Deck G={m['deck_g_acc']:.6f}", flush=True)
        return result

    def save(config, n_seeds, result, stage):
        metrics, oof, test = result
        assert metrics["overfitting_gate_passed"]
        report = dict(
            exp_id=EXP_ID, round=3, script_path=f"src/{EXP_ID}.py", model_family="catboost",
            status="success", stage=stage, selected_config=config, seeds=SEEDS[:n_seeds],
            params={**COMMON, **CONFIGS[config]}, num_features=len(FEATURES),
            notes="GroupA, 10 native categoricals. Rank by 80% OOF + 20% Deck G accuracy "
                  "within 0.0015 of best eligible LogLoss. Boundary fixed by exp005c.",
            oof_path=str(OOF_PATH.relative_to(PROJECT_DIR)), test_path=str(TEST_PATH.relative_to(PROJECT_DIR)),
            ablation_summary=history, runtime_seconds=round(elapsed(), 3), total_fits=total_fits,
            **metrics,
        )
        atomic_write(OOF_PATH, oof)
        atomic_write(TEST_PATH, test)
        atomic_write(RESULT_PATH, report)
        print(f"Saved {stage}: {config} x{n_seeds}", flush=True)
        return report

    checkpoint = None
    try:
        for config in CONFIGS:
            run = fit_seed(config, SEED)
            result = evaluate(config, [run])
            candidates[config] = result[0]
            cache[config] = run, result
            if config == "R0" and result[0]["overfitting_gate_passed"]:
                checkpoint = save(config, 1, result, "stage_0")

        winner = select_config(candidates)
        if winner is None:
            raise RuntimeError("No candidate passed the overfitting gate")
        first, single = cache[winner]
        checkpoint = save(winner, 1, single, "stage_1")
        runs = [first]
        for seed in SEEDS[1:]:
            runs.append(fit_seed(winner, seed))
        assert total_fits == 40
        ensemble = evaluate(winner, runs)
        if ensemble[0]["overfitting_gate_passed"]:
            checkpoint = save(winner, len(runs), ensemble, "stage_2")
        else:
            checkpoint = save(winner, 1, single, "ensemble_gap_fallback")
    except TimeoutError:
        if checkpoint is None:
            raise
        checkpoint.update(stage="budget_fallback", total_fits=total_fits,
                          runtime_seconds=round(elapsed(), 3), ablation_summary=history)
        atomic_write(RESULT_PATH, checkpoint)
    print(json.dumps(checkpoint, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
