"""Round 4. Grouped spline MLP with nested encoding and optional intercept correction."""
import json
import os
import signal
import sys
import time
from dataclasses import dataclass
from tempfile import NamedTemporaryFile

START = time.monotonic()
sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "4"

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer, OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler,
)
from threadpoolctl import threadpool_limits

from cv_framework import (
    N_SPLITS, OUT_DIR, PROJECT_DIR, SEED, TARGET_COL, StratifiedGroupKFold,
    get_groups, load_raw_data,
)
from features import SPEND_COLS, build_features, get_feature_sets

EXP = "exp019_nontree_mlp_calibrated_groupa"
OOF = OUT_DIR / f"{EXP}_oof.npy"
TEST = OUT_DIR / f"{EXP}_test.npy"
RESULT = PROJECT_DIR / "multi_agent" / "state" / f"round_4_{EXP}_result.json"
BASE, BASE_CATS = get_feature_sets()["exp005c_plus_spend_ratio"]
HEAVY = SPEND_COLS + ["TotalSpend", "LuxurySpend", "BasicSpend"]
SMOOTH = ["CabinNum", "GroupNum", "Age"]
STRUCT = [
    "GroupSize", "CabinSize", "FamilySize", "SameSurnameInGroup", "GroupPos",
    "IsAlone", "HasSpend", "LuxuryRatio", "NumSpendCols", "RoomServiceRatio",
    "FoodCourtRatio", "ShoppingMallRatio", "SpaRatio", "SpendEntropy",
    "LogBasicMinusLuxury", "GroupNumChildren", "GroupHasAdult",
]
CATS = BASE_CATS + ["Deck_Side", "HomePlanet_Destination", "CabinRegion", "FineAgeStage"]
TE_KEYS = {
    "TE_Deck_Side_Cryo": ["Deck_Side", "CryoSleep"],
    "TE_Deck_HP_Cryo": ["Deck", "HomePlanet", "CryoSleep"],
    "TE_Cab150_Side": ["CabinRegion", "Side"],
    "TE_FineAge_Cryo": ["FineAgeStage", "CryoSleep"],
}
V_PURE_COLS = HEAVY + SMOOTH + STRUCT + CATS
V_TE4_COLS = V_PURE_COLS + list(TE_KEYS)
assert len(V_PURE_COLS) == 38
assert len(V_TE4_COLS) == 42
PURE, PLUS = "V_pure_cabinreg", "V_plus_4te"
CONFIGS = {
    "C1_pure_a005": (PURE, (128, 64), 0.05, 64),
    "C2_te_a008": (PLUS, (128, 64), 0.08, 64),
    "C3_te_a015_wide": (PLUS, (160, 80), 0.15, 128),
}
SEEDS = [42, 1024, 2025, 777, 9999]


def scoped_names(raw):
    surname = raw.Name.str.split().str.get(-1)
    return raw.assign(Name=raw.PassengerId.str.split("_").str[0] + "_" + surname), surname


def augment(frame, surname):
    x = frame[BASE + ["Group"]].copy()
    x["Surname"] = surname
    group, age = x.Group, x.Age
    x["GroupNum"] = group.astype(int)
    x["GroupNumChildren"] = age.le(12).groupby(group).transform("sum")
    x["GroupHasAdult"] = age.ge(18).groupby(group).transform("max").astype(int)
    x["CabinRegion"] = (x.CabinNum // 150).astype("Int64").astype("string")
    x["FineAgeStage"] = pd.cut(
        age, [-np.inf, 0, 4, 12, 17, 35, np.inf],
        labels=["infant_0", "toddler_1_4", "child_5_12", "teen_13_17", "adult_18_35", "senior_36p"],
    ).astype("string")
    shares = x[SPEND_COLS].fillna(0).div(x.TotalSpend.replace(0, 1), axis=0)
    for col in SPEND_COLS[:4]:
        x[col + "Ratio"] = shares[col]
    x["SpendEntropy"] = -(shares * np.log(shares.clip(lower=1e-12))).sum(axis=1)
    x[HEAVY] = np.log1p(x[HEAVY])
    x["LogBasicMinusLuxury"] = x.BasicSpend - x.LuxurySpend
    return x


def fold_frames(tr, va, te):
    counts = tr.Surname.value_counts()
    planets = tr.groupby("Surname").HomePlanet.first()
    for i, frame in enumerate((tr, va, te)):
        x = frame.reset_index(drop=True).copy()
        family = x.Surname.map(counts).fillna(0)
        if i:
            family += x.SameSurnameInGroup
        x["FamilySize"] = family.where(x.Surname.notna())
        x["HomePlanet"] = x.HomePlanet.fillna(x.Surname.map(planets))
        x.loc[x.HomePlanet.eq("Earth") & x.VIP.isna(), "VIP"] = False
        cols = BASE_CATS + ["CabinRegion", "FineAgeStage"]
        x[cols] = x[cols].astype("string").fillna("__MISSING__")
        x["Deck_Side"] = x.Deck + "_" + x.Side
        x["HomePlanet_Destination"] = x.HomePlanet + "_" + x.Destination
        yield x


def nested_te(parts, y_tr, g_tr, fold):
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + fold)
    splits = list(inner.split(parts[0], y_tr, g_tr))
    for fit, hold in splits:
        assert set(g_tr[fit]).isdisjoint(g_tr[hold])

    def mapping(keys, target):
        prior = target.mean()
        stats = pd.Series(target).groupby(keys.to_numpy(), sort=False).agg(["sum", "size"])
        return (stats["sum"] + 30.0 * prior) / (stats["size"] + 30.0), prior

    for name, cols in TE_KEYS.items():
        keys = [x[cols[0]].str.cat([x[c] for c in cols[1:]], sep="|") for x in parts]
        encoded = np.full(len(y_tr), np.nan)
        for fit, hold in splits:
            table, prior = mapping(keys[0].iloc[fit], y_tr[fit])
            encoded[hold] = keys[0].iloc[hold].map(table).fillna(prior)
        assert np.isfinite(encoded).all()
        parts[0][name] = encoded
        table, prior = mapping(keys[0], y_tr)
        for x, k in zip(parts[1:], keys[1:]):
            x[name] = k.map(table).fillna(prior)


def transformer():
    def median():
        return SimpleImputer(strategy="median")

    def clip():
        return FunctionTransformer(np.clip, kw_args={"a_min": -5, "a_max": 5})

    # Independent branches. Drop the final four output columns for the pure control.
    return ColumnTransformer([
        ("spend", make_pipeline(median(), QuantileTransformer(
            n_quantiles=300, output_distribution="normal", random_state=SEED,
        ), StandardScaler(), clip()), HEAVY),
        ("smooth", make_pipeline(median(), StandardScaler(), SplineTransformer(
            n_knots=6, degree=3, include_bias=False,
        )), SMOOTH),
        ("struct", make_pipeline(median(), StandardScaler(), clip()), STRUCT),
        ("missing", MissingIndicator(features="all"), ["Age", "CabinNum"] + SPEND_COLS),
        ("cats", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS),
        ("te", make_pipeline(median(), StandardScaler(), clip()), list(TE_KEYS)),
    ], n_jobs=1)


def prepare():
    train_df, test_df, _ = load_raw_data()
    y = train_df[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(train_df)
    train, surnames = scoped_names(train_df.drop(columns=TARGET_COL))
    test, test_names = scoped_names(test_df)
    # The shared builder only sees group-scoped surnames and a dummy label.
    assert set(groups).isdisjoint(get_groups(test))
    assert set(train.Cabin.dropna()).isdisjoint(test.Cabin.dropna())
    tr, te = build_features(train.assign(Transported=False), test, apply_logic_impute=True)
    for frame in (tr, te):
        assert frame.groupby("Cabin").Group.nunique().max() == 1
    assert np.array_equal(groups, tr.Group)
    x, xt = augment(tr, surnames), augment(te, test_names)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for fold, (tr_idx, va_idx) in enumerate(cv.split(x, y, groups), 1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        parts = list(fold_frames(x.iloc[tr_idx], x.iloc[va_idx], xt))
        nested_te(parts, y[tr_idx], groups[tr_idx], fold)
        prep = transformer().fit(parts[0])
        full = tuple(np.ascontiguousarray(prep.transform(p), dtype=np.float32) for p in parts)
        assert all(np.isfinite(m).all() for m in full)
        split = prep.output_indices_["te"].start
        assert split == full[0].shape[1] - 4
        pure = tuple(np.ascontiguousarray(m[:, :split]) for m in full)
        folds.append((tr_idx, va_idx, {PURE: pure, PLUS: full}))
    deck = x.Deck.eq("G").to_numpy()
    cryo = deck & x.CryoSleep.eq(True).to_numpy(dtype=bool, na_value=False)
    return y, folds, deck, cryo


@dataclass
class Run:
    config: str
    seeds: list
    predictions: list  # Per-fold train, validation and test means across seeds.
    oof: np.ndarray
    test: np.ndarray
    metrics: dict


def in_range(rate):
    return 0.495 <= rate <= 0.518


def compliant(run):
    return run.metrics["overfitting_gate_passed"] and run.metrics["diversity_gate_passed"]


def rank(run):
    m = run.metrics
    healthy = 0.020 <= m["train_val_gap"] <= 0.045 and in_range(m["test_pos_rate"])
    return healthy, m["composite_score"]


def atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=path.name, delete=False) as tmp:
        try:
            if isinstance(data, np.ndarray):
                np.save(tmp, data, allow_pickle=False)
            else:
                tmp.write(data)
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)


class Experiment:
    def __init__(self):
        self.y, self.folds, self.deck, self.cryo = prepare()
        self.fits = 0
        self.history = {}
        self.saved = None
        self.biases = []

        def load(name):
            p = np.load(OUT_DIR / f"{name}_oof.npy", allow_pickle=False)
            assert p.shape == self.y.shape and np.isfinite(p).all()
            return p

        base = load("exp005c_plus_spend_ratio")
        self.boundary = (base >= 0.35) & (base <= 0.65)
        assert self.boundary.sum() == 1910
        self.refs = {name[:6]: load(name) for name in (
            "exp015_lgbm_reg_groupa", "exp012_catboost_reg_groupa", "exp006_lgbm_reg_spatial",
        )}

    def fit_seeds(self, config, seeds, previous=None):
        view, layers, alpha, batch = CONFIGS[config]
        if previous:
            assert previous.config == config and not set(previous.seeds).intersection(seeds)
        old = previous.seeds if previous else []
        means = []
        for i, (tr, _, views) in enumerate(self.folds):
            matrices = views[view]
            sums = [np.zeros(len(m)) for m in matrices]
            if previous:
                sums = [p * len(old) for p in previous.predictions[i]]
            for seed in seeds:
                assert self.fits < 45
                model = MLPClassifier(
                    hidden_layer_sizes=layers, alpha=alpha, batch_size=batch,
                    activation="relu", learning_rate="adaptive", learning_rate_init=1e-3,
                    early_stopping=True, validation_fraction=0.12, n_iter_no_change=20,
                    max_iter=300, tol=1e-4, random_state=seed,
                )
                self.fits += 1
                model.fit(matrices[0], self.y[tr])
                for total, matrix in zip(sums, matrices):
                    total += model.predict_proba(matrix)[:, 1]
            means.append(tuple(p / (len(old) + len(seeds)) for p in sums))
        return self.evaluate(config, old + seeds, means)

    def evaluate(self, config, seeds, predictions, suffix=""):
        oof = np.full(len(self.y), np.nan)
        train_scores, scores = [], []
        for (tr, va, _), (p_tr, p_va, _) in zip(self.folds, predictions):
            oof[va] = p_va
            train_scores.append(((p_tr >= 0.5) == self.y[tr]).mean())
            scores.append(float(((p_va >= 0.5) == self.y[va]).mean()))
        test = np.mean([p[2] for p in predictions], axis=0)
        for p, size in ((oof, 8693), (test, 4277)):
            assert p.shape == (size,) and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
        correct = (oof >= 0.5) == self.y
        train_acc, oof_acc = float(np.mean(train_scores)), float(correct.mean())
        train_val_gap = train_acc - oof_acc
        overfitting_gate_passed = (train_val_gap <= 0.055)
        loss = float(log_loss(self.y, oof))
        brier = float(np.mean((oof - self.y) ** 2))
        deck_acc, std = float(correct[self.deck].mean()), float(np.std(scores))
        corr = {}
        diverse = True
        for ref, p in self.refs.items():
            for label, mask, limit in (
                ("oof", slice(None), 0.980), ("deck_g", self.deck, 0.95),
                ("boundary_035_065", self.boundary, 0.95),
            ):
                r = float(np.corrcoef(oof[mask], p[mask])[0, 1])
                corr[f"{label}_corr_vs_{ref}"] = r
                if ref in ("exp015", "exp006") and r >= limit:
                    diverse = False
        m = dict(
            oof_acc=oof_acc, oof_logloss=loss, oof_brier=brier, train_acc=train_acc,
            train_val_gap=train_val_gap, overfitting_gate_passed=overfitting_gate_passed,
            fold_mean=float(np.mean(scores)), fold_std=std, fold_scores=scores,
            test_pos_rate=float((test >= 0.5).mean()), oof_mean=float(oof.mean()),
            deck_g_acc=deck_acc, deck_g_cryo_acc=float(correct[self.cryo].mean()),
            boundary_035_065_acc=float(correct[self.boundary].mean()),
            boundary_035_065_n=int(self.boundary.sum()), diversity_gate_passed=diverse,
            composite_score=0.45*oof_acc + 0.10*deck_acc - 0.45*loss - 0.25*brier - 0.10*std,
            **corr,
        )
        name = f"{config}_{len(seeds)}seed{suffix}"
        self.history[name] = m
        print(f"{name} {self.fits} fits {time.monotonic()-START:.1f}s "
              f"acc={oof_acc:.6f} loss={loss:.6f} gap={train_val_gap:.6f} "
              f"test_pos={m['test_pos_rate']:.6f} diversity={diverse}", flush=True)
        return Run(config, seeds, predictions, oof, test, m)

    def calibrate(self, run):
        # Define substantial prior drift as an absolute difference of one percentage point.
        m = run.metrics
        if in_range(m["test_pos_rate"]) and abs(m["oof_mean"] - self.y.mean()) <= 0.01:
            return run
        adjusted = []
        for (tr, _, _), preds in zip(self.folds, run.predictions):
            logits = [logit(np.clip(p, 1e-12, 1 - 1e-12)) for p in preds]
            prior = self.y[tr].mean()
            b = brentq(lambda shift: expit(logits[0] + shift).mean() - prior, -40, 40)
            self.biases.append(b)
            adjusted.append(tuple(expit(z + b) for z in logits))
        candidate = self.evaluate(run.config, run.seeds, adjusted, "_calibrated")
        if (compliant(candidate) and in_range(candidate.metrics["test_pos_rate"])
                and candidate.metrics["oof_logloss"] < m["oof_logloss"]):
            return candidate
        return run

    def save(self, run, stage, calibrated=False):
        assert compliant(run)
        view, layers, alpha, batch = CONFIGS[run.config]
        report = dict(
            exp_id=EXP, round=4, script_path=f"src/{EXP}.py", model_family="mlp",
            status="success", **run.metrics, stage=stage, seeds=run.seeds, config=run.config,
            feature_view=view, hidden_layer_sizes=layers, alpha=alpha, batch_size=batch,
            num_features=len(V_PURE_COLS if view == PURE else V_TE4_COLS),
            transformed_dims=[v[view][0].shape[1] for _, _, v in self.folds],
            total_fits=self.fits, mlp_fits=self.fits, runtime_seconds=round(time.monotonic()-START, 3),
            calibration_applied=calibrated, attempted_logit_offsets=self.biases,
            notes=(f"{stage}. Fold-local spline MLP. Two-seed composite selection. "
                   "Fixed exp005c boundary. Calibration trigger uses test rate or >0.01 prior drift."),
            oof_path=str(OOF.relative_to(PROJECT_DIR)), test_path=str(TEST.relative_to(PROJECT_DIR)),
            ablation_summary=self.history,
        )
        payload = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        atomic_write(OOF, run.oof)
        atomic_write(TEST, run.test)
        atomic_write(RESULT, payload)
        self.saved = run
        print("Saved", stage, run.config, run.seeds, flush=True)


def timeout(signum, frame):
    raise TimeoutError("145 second safety limit")


def main():
    exp = Experiment()
    try:
        candidates = []
        for config in CONFIGS:
            candidate = exp.fit_seeds(config, SEEDS[:2])
            if compliant(candidate):
                candidates.append(candidate)
            if candidates:
                winner = max(candidates, key=rank)
                exp.save(winner, f"screen_{exp.fits // 10}_of_3")
        if not candidates:
            raise RuntimeError("No two-seed candidate passed both gates")
        for seed in SEEDS[2:]:
            winner = exp.fit_seeds(winner.config, [seed], previous=winner)
            if compliant(winner):
                exp.save(winner, f"seed_{len(winner.seeds)}_of_5")
        assert exp.fits == 45 and winner.seeds == SEEDS
        selected = exp.calibrate(winner)
        if compliant(selected):
            exp.save(selected, "complete", calibrated=selected is not winner)
        else:
            exp.save(exp.saved, "retained_last_compliant")
    except TimeoutError:
        if exp.saved is None:
            raise
        exp.save(exp.saved, "budget_stop")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(0.1, 145 - (time.monotonic() - START)))
    # MLPClassifier has no n_jobs parameter. Restrict BLAS and OpenMP directly.
    with threadpool_limits(limits=1):
        main()
