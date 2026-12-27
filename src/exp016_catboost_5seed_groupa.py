"""Round 4 CatBoost. One fixed GroupA configuration, five cumulative seed averages."""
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
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import log_loss

from cv_framework import (
    N_SPLITS, OUT_DIR, PROJECT_DIR, SEED, TARGET_COL, StratifiedGroupKFold,
    get_groups, load_raw_data,
)
from features import build_features, get_feature_sets

EXP_ID = "exp016_catboost_5seed_groupa"
OOF_PATH = OUT_DIR / f"{EXP_ID}_oof.npy"
TEST_PATH = OUT_DIR / f"{EXP_ID}_test.npy"
RESULT_PATH = PROJECT_DIR / "multi_agent" / "state" / f"round_4_{EXP_ID}_result.json"
BASE, CATS = get_feature_sets()["exp005c_plus_spend_ratio"]
ROW_CATS = ["Deck_Side", "HomePlanet_Destination", "CabinRegion"]
FEATURES = BASE + ["GroupNum", *ROW_CATS, "GroupNumChildren", "GroupHasAdult", "FineAgeStage"]
CAT_COLS = CATS + ROW_CATS + ["FineAgeStage"]
SEEDS = [42, 1024, 2025, 777, 9999]
PARAMS = dict(
    loss_function="Logloss", eval_metric="Logloss", iterations=2500, learning_rate=0.03,
    early_stopping_rounds=120, thread_count=4, allow_writing_files=False, verbose=False,
    depth=5, max_ctr_complexity=2, one_hot_max_size=12, grow_policy="SymmetricTree",
    l2_leaf_reg=22.0, rsm=0.78, random_strength=2.2, bagging_temperature=0.88,
)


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
    # The 150 s process budget takes precedence over the proposal's 240 s timeout.
    expired = False

    def after_iteration(self, info):
        self.expired = elapsed() >= 148
        return not self.expired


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


def summarize(train_sums, oof_sum, test_sum, k, splits, y, masks, references):
    oof = oof_sum / k
    test = test_sum / (k * N_SPLITS)
    for p in (oof, test):
        assert np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
    correct = (oof >= 0.5) == y
    train_scores, fold_scores = [], []
    for tr_sum, (tr, va) in zip(train_sums, splits):
        train_scores.append(float(((tr_sum / k >= 0.5) == y[tr]).mean()))
        fold_scores.append(float(correct[va].mean()))
    train_acc, oof_acc = float(np.mean(train_scores)), float(correct.mean())
    train_val_gap = train_acc - oof_acc
    overfitting_gate_passed = (train_val_gap <= 0.055)
    metrics = dict(
        train_acc=train_acc, oof_acc=oof_acc, oof_logloss=float(log_loss(y, oof)),
        oof_brier=float(np.mean((y - oof) ** 2)), train_fold_scores=train_scores,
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

    # Reference OOF arrays enter diagnostics only, never a CatBoost pool.
    p005 = np.load(OUT_DIR / "exp005c_plus_spend_ratio_oof.npy")
    boundary = (p005 >= 0.35) & (p005 <= 0.65)
    assert boundary.shape == y.shape and boundary.sum() == 1910
    deck_g = x["Deck"].eq("G").to_numpy()
    masks = dict(deck_g=deck_g, deck_g_cryo=deck_g & x["CryoSleep"].eq("True").to_numpy(),
                 boundary_035_065=boundary)
    references = {
        "exp015": np.load(OUT_DIR / "exp015_lgbm_reg_groupa_oof.npy"),
        "exp012": np.load(OUT_DIR / "exp012_catboost_reg_groupa_oof.npy"),
        "exp006": np.load(OUT_DIR / "exp006_lgbm_reg_spatial_oof.npy"),
    }
    assert all(p.shape == y.shape and np.isfinite(p).all() for p in references.values())
    assert np.array_equal(np.sort(np.concatenate([va for _, va in splits])), np.arange(len(y)))
    assert len(SEEDS) * len(splits) == 25

    train_sums = [np.zeros(len(tr)) for tr, _ in splits]
    oof_sum, test_sum = np.zeros(len(y)), np.zeros(len(x_test))
    history = []
    total_fits = 0
    deadline = Deadline()
    for k, seed in enumerate(SEEDS, 1):
        best_iterations = []
        for i, (tr, va) in enumerate(pools):
            assert total_fits < 25
            if elapsed() >= 148:
                raise TimeoutError("Budget exhausted before fit. Last complete seed retained.")
            model = CatBoostClassifier(**PARAMS, random_seed=seed)
            total_fits += 1
            model.fit(tr, eval_set=va, use_best_model=True, callbacks=[deadline])
            if deadline.expired:
                raise TimeoutError("Incomplete fit excluded. Last complete seed retained.")
            best_iterations.append(model.get_best_iteration())
            train_sums[i] += model.predict_proba(tr, thread_count=4)[:, 1]
            va_idx = splits[i][1]
            oof_sum[va_idx] += model.predict_proba(va, thread_count=4)[:, 1]
            test_sum += model.predict_proba(test_pool, thread_count=4)[:, 1]
            print(f"{elapsed():.1f}s | fit {total_fits}/25 | seed={seed} fold={i+1} "
                  f"best_iter={best_iterations[-1]}", flush=True)

        metrics, oof, test = summarize(
            train_sums, oof_sum, test_sum, k, splits, y, masks, references
        )
        row = dict(stage=f"seed_{k}_of_5", seeds=SEEDS[:k], total_fits=total_fits,
                   runtime_seconds=round(elapsed(), 3), **metrics)
        history.append(dict(**row, new_seed_best_iterations=best_iterations))
        report = dict(
            exp_id=EXP_ID, round=4, script_path=f"src/{EXP_ID}.py", model_family="catboost",
            status="success" if k == len(SEEDS) else "failed", params=PARAMS,
            num_features=len(FEATURES), features=FEATURES, cat_features=CAT_COLS,
            notes=f"Completed {k}/5 seeds. Fixed GroupA, native CatBoost categoricals, "
                  "equal seed weights within each fold. Fixed exp005c boundary [0.35, 0.65].",
            boundary_035_065_n=int(boundary.sum()), ablation_summary=history,
            oof_path=str(OOF_PATH.relative_to(PROJECT_DIR)),
            test_path=str(TEST_PATH.relative_to(PROJECT_DIR)), **row,
        )
        atomic_write(OOF_PATH, oof)
        atomic_write(TEST_PATH, test)
        atomic_write(RESULT_PATH, report)
        print(f"Saved {row['stage']} | OOF={row['oof_acc']:.6f} LL={row['oof_logloss']:.6f} "
              f"gap={row['train_val_gap']:.6f} Deck G={row['deck_g_acc']:.6f}", flush=True)
    assert total_fits == 25


if __name__ == "__main__":
    main()
