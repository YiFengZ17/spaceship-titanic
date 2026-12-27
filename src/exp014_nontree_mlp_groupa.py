"""Round 3: grouped OOF evaluation of spline / GroupA MLPs."""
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
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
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

EXP = "exp014_nontree_mlp_groupa"
OOF = OUT_DIR / f"{EXP}_oof.npy"
TEST = OUT_DIR / f"{EXP}_test.npy"
RESULT = PROJECT_DIR / "multi_agent" / "state" / f"round_3_{EXP}_result.json"
BASE, BASE_CATS = get_feature_sets()["exp005c_plus_spend_ratio"]
HEAVY = SPEND_COLS + ["TotalSpend", "LuxurySpend", "BasicSpend"]
SMOOTH = ["CabinNum", "GroupNum", "Age"]
STRUCT = [
    "GroupSize", "CabinSize", "FamilySize", "SameSurnameInGroup", "GroupPos",
    "IsAlone", "HasSpend", "LuxuryRatio", "NumSpendCols", "RoomServiceRatio",
    "FoodCourtRatio", "ShoppingMallRatio", "SpaRatio", "SpendEntropy",
    "LogBasicMinusLuxury", "GroupNumChildren", "GroupHasAdult",
]
CATS = BASE_CATS + ["Deck_Side", "HomePlanet_Destination", "FineAgeStage"]
M1, M2 = "M1_groupa_only", "M2_groupa_plus_min_ctx"
EXTRA = {M1: [], M2: ["OtherHasSpend", "GroupCryoRate"]}
ARCH = {
    "A1": ((128, 64), "relu", 0.60),
    "A2": ((96, 48), "relu", 0.35),
    "A3": ((96, 48), "tanh", 0.35),
}
MISSING = "__MISSING__"


def group_features(raw):
    # The shared builder concatenates its inputs. Scope surname keys to Group
    # and pass a dummy target so it only sees X and cannot pool unrelated names.
    surname = raw["Name"].str.split().str.get(-1)
    scoped = raw.assign(Name=raw["PassengerId"].str[:4] + "_" + surname)
    return scoped, surname


def augment(frame, surname):
    x = frame[BASE + ["Group"]].copy()
    x["Surname"] = surname
    group, age = x["Group"], x["Age"]
    x["GroupNum"] = group.astype(int)
    x["GroupNumChildren"] = age.le(12).groupby(group).transform("sum")
    x["GroupHasAdult"] = age.ge(18).groupby(group).transform("max").astype(int)
    x["FineAgeStage"] = pd.cut(
        age, [-np.inf, 0, 4, 12, 17, 35, np.inf],
        labels=["infant_0", "toddler_1_4", "child_5_12", "teen_13_17", "adult_18_35", "senior_36p"],
    ).astype("string")
    x["OtherHasSpend"] = (x["HasSpend"].groupby(group).transform("sum") > x["HasSpend"]).astype(int)
    x["GroupCryoRate"] = x["CryoSleep"].astype(float).groupby(group).transform("mean")
    shares = x[SPEND_COLS].fillna(0).div(x["TotalSpend"].replace(0, 1), axis=0)
    for col in SPEND_COLS[:4]:
        x[col + "Ratio"] = shares[col]
    x["SpendEntropy"] = -(shares * np.log(shares.clip(lower=1e-12))).sum(axis=1)
    x[HEAVY] = np.log1p(x[HEAVY])
    x["LogBasicMinusLuxury"] = x["BasicSpend"] - x["LuxurySpend"]
    return x


def fold_frames(tr, va, te):
    # Only training surnames supply evidence outside the passenger's own group.
    counts = tr["Surname"].value_counts()
    planets = tr.groupby("Surname")["HomePlanet"].first()
    for i, part in enumerate((tr, va, te)):
        x = part.copy()
        family = x["Surname"].map(counts).fillna(0)
        if i:
            family += x["SameSurnameInGroup"]
        x["FamilySize"] = family.where(x["Surname"].notna())
        x["HomePlanet"] = x["HomePlanet"].fillna(x["Surname"].map(planets))
        x.loc[x["HomePlanet"].eq("Earth") & x["VIP"].isna(), "VIP"] = False
        x[CATS[:6] + ["FineAgeStage"]] = x[BASE_CATS + ["FineAgeStage"]].astype("string").fillna(MISSING)
        x["Deck_Side"] = x["Deck"] + "_" + x["Side"]
        x["HomePlanet_Destination"] = x["HomePlanet"] + "_" + x["Destination"]
        yield x


def preprocessor(view):
    median = lambda: SimpleImputer(strategy="median")
    clip = lambda: FunctionTransformer(np.clip, kw_args={"a_min": -5, "a_max": 5})
    missing = ["Age", "CabinNum"] + SPEND_COLS + (["GroupCryoRate"] if view == M2 else [])
    return ColumnTransformer([
        ("spend", make_pipeline(median(), QuantileTransformer(
            n_quantiles=300, output_distribution="normal", random_state=SEED,
        ), StandardScaler(), clip()), HEAVY),
        ("smooth", make_pipeline(median(), StandardScaler(), SplineTransformer(
            n_knots=6, degree=3, include_bias=False,
        )), SMOOTH),
        ("struct", make_pipeline(median(), StandardScaler(), clip()), STRUCT + EXTRA[view]),
        ("missing", MissingIndicator(features="all"), missing),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS),
    ], n_jobs=1)


def prepare():
    train_df, test_df, _ = load_raw_data()
    y = train_df[TARGET_COL].astype(int).to_numpy()
    groups = get_groups(train_df)
    train, tr_names = group_features(train_df.drop(columns=TARGET_COL))
    test, te_names = group_features(test_df)
    tr_fe, te_fe = build_features(train.assign(Transported=False), test, apply_logic_impute=True)
    assert len(set(tr_fe["Group"]) & set(te_fe["Group"])) == 0
    assert np.array_equal(groups, tr_fe["Group"])
    # Cabin counts, like group sizes, are confined to one unsplit group.
    assert set(train.Cabin.dropna()).isdisjoint(test.Cabin.dropna())
    for frame in (tr_fe, te_fe):
        assert frame.groupby("Cabin")["Group"].nunique().max() == 1
    x, te = augment(tr_fe, tr_names), augment(te_fe, te_names)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = {M1: [], M2: []}
    for tr_idx, va_idx in cv.split(x, y, groups):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0
        X_tr, X_va, X_te = fold_frames(x.iloc[tr_idx], x.iloc[va_idx], te)
        for view in folds:
            transformer = preprocessor(view)
            transformer.fit(X_tr)
            matrices = tuple(np.ascontiguousarray(transformer.transform(part), dtype=np.float32)
                             for part in (X_tr, X_va, X_te))
            assert all(np.isfinite(m).all() for m in matrices)
            folds[view].append((tr_idx, va_idx, matrices))
    deck = x["Deck"].eq("G").to_numpy()
    cryo = deck & x["CryoSleep"].eq(True).to_numpy()
    ref = np.load(OUT_DIR / "exp006_lgbm_reg_spatial_oof.npy")
    assert ref.shape == y.shape and np.isfinite(ref).all()
    return folds, y, deck, cryo, ref


@dataclass
class Prediction:
    view: str
    arch: str
    seeds: list
    train: list
    oof: np.ndarray
    test: np.ndarray
    metrics: dict


def model_for(arch, seed):
    if arch == "LogReg":
        return LogisticRegression(C=0.15, max_iter=500, solver="lbfgs", n_jobs=1, random_state=seed)
    hidden, activation, alpha = ARCH[arch]
    return MLPClassifier(
        hidden_layer_sizes=hidden, activation=activation, alpha=alpha,
        early_stopping=True, validation_fraction=0.12, batch_size=64,
        learning_rate="adaptive", learning_rate_init=1e-3, n_iter_no_change=15,
        max_iter=150, tol=1e-4, random_state=seed,
    )


def validate_probs(p, size):
    assert p.shape == (size,) and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()


class Experiment:
    def __init__(self):
        self.folds, self.y, self.deck, self.cryo, self.ref = prepare()
        self.fits = self.mlp_fits = 0
        self.history = {}
        self.saved = None

    def run(self, view, arch, seeds, previous=None):
        folds = self.folds[view]
        oof = np.full(len(self.y), np.nan)
        test = np.zeros(4277)
        train = []
        for i, (tr_idx, va_idx, matrices) in enumerate(folds):
            preds = []
            if previous is not None:
                # Reuse the single-seed member, including its fold-local training probabilities.
                assert previous.seeds == [SEED] and (previous.view, previous.arch) == (view, arch)
                preds.append((previous.train[i], previous.oof[va_idx], previous.test))
            for seed in seeds:
                self.fits += 1
                self.mlp_fits += int(arch != "LogReg")
                assert self.fits <= 45 and self.mlp_fits <= 35
                model = model_for(arch, seed)
                model.fit(matrices[0], self.y[tr_idx])
                preds.append(tuple(model.predict_proba(m)[:, 1] for m in matrices))
            tr, va, te = (np.mean(block, axis=0, dtype=float) for block in zip(*preds))
            train.append(tr)
            oof[va_idx] = va
            test += te / N_SPLITS
        validate_probs(oof, 8693)
        validate_probs(test, 4277)
        all_seeds = (previous.seeds if previous else []) + seeds
        metrics = self.evaluate(folds, train, oof, test)
        name = f"{view}/{arch}/{len(all_seeds)}seed"
        self.history[name] = metrics
        print(f"{name} ({self.fits} fits, {time.monotonic()-START:.1f}s) "
              f"acc={metrics['oof_acc']:.5f} loss={metrics['oof_logloss']:.5f} "
              f"gap={metrics['train_val_gap']:.5f} DeckG={metrics['deck_g_acc']:.5f} "
              f"r={metrics['oof_corr_vs_exp006']:.5f}", flush=True)
        return Prediction(view, arch, all_seeds, train, oof, test, metrics)

    def evaluate(self, folds, train, oof, test):
        correct = (oof >= 0.5) == self.y
        scores = [float(correct[va].mean()) for _, va, _ in folds]
        train_acc = float(np.mean([((p >= 0.5) == self.y[tr]).mean()
                                   for p, (tr, _, _) in zip(train, folds)]))
        oof_acc = float(correct.mean())
        train_val_gap = train_acc - oof_acc
        overfitting_gate_passed = (train_val_gap <= 0.055)
        boundary = (oof >= 0.35) & (oof <= 0.65)
        def corr(mask):
            return float(np.corrcoef(oof[mask], self.ref[mask])[0, 1])
        global_r, boundary_r, deck_r = corr(slice(None)), corr(boundary), corr(self.deck)
        return dict(
            oof_acc=oof_acc, oof_logloss=float(log_loss(self.y, oof)), train_acc=train_acc,
            train_val_gap=train_val_gap, overfitting_gate_passed=overfitting_gate_passed,
            fold_mean=float(np.mean(scores)), fold_std=float(np.std(scores)), fold_scores=scores,
            test_pos_rate=float((test >= 0.5).mean()), deck_g_acc=float(correct[self.deck].mean()),
            deck_g_cryo_acc=float(correct[self.cryo].mean()), boundary_035_065_acc=float(correct[boundary].mean()),
            oof_corr_vs_exp006=global_r, boundary_035_065_corr_vs_exp006=boundary_r,
            deck_g_corr_vs_exp006=deck_r, diversity_gate_passed=global_r < 0.980,
            boundary_corr_below_095=boundary_r < 0.95, deck_g_corr_below_095=deck_r < 0.95,
        )

    def save(self, p, stage, note):
        assert p.arch in ARCH and compliant(p)
        report = dict(
            exp_id=EXP, round=3, script_path=f"src/{EXP}.py", model_family="mlp", status="success",
            **p.metrics, stage=stage, feature_view=p.view, architecture=p.arch, seeds=p.seeds,
            num_features=len(HEAVY + SMOOTH + STRUCT + EXTRA[p.view] + CATS),
            transformed_dims=[m[0].shape[1] for _, _, m in self.folds[p.view]],
            notes=note, oof_path=str(OOF.relative_to(PROJECT_DIR)), test_path=str(TEST.relative_to(PROJECT_DIR)),
            total_fits=self.fits, mlp_fits=self.mlp_fits, runtime_seconds=round(time.monotonic()-START, 3),
            ablation_summary=self.history,
        )
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        # Commit JSON last. Temporary siblings are removed even on serialization failure.
        for dest, data in ((OOF, p.oof), (TEST, p.test), (RESULT, payload)):
            with NamedTemporaryFile(dir=dest.parent, prefix=dest.name, delete=False) as tmp:
                try:
                    if dest == RESULT:
                        tmp.write((data + "\n").encode())
                    else:
                        np.save(tmp, data, allow_pickle=False)
                    tmp.flush()
                    os.replace(tmp.name, dest)
                finally:
                    if os.path.exists(tmp.name):
                        os.unlink(tmp.name)
        self.saved = p
        print("Saved", stage, p.view, p.arch, p.seeds, flush=True)


def compliant(p, gap=0.055):
    return p.metrics["train_val_gap"] <= gap and p.metrics["diversity_gate_passed"]


def choose_view(base, extended):
    if not compliant(extended, 0.045):
        assert compliant(base, 0.045)
        return base
    if not compliant(base, 0.045):
        return extended
    a, b = base.metrics, extended.metrics
    if (b["oof_acc"] >= a["oof_acc"] + 0.001 and b["deck_g_acc"] > a["deck_g_acc"]
            and b["oof_logloss"] <= a["oof_logloss"] + 0.002):
        return extended
    return base


def rank(p):
    m = p.metrics
    return m["train_val_gap"] <= 0.040, m["oof_acc"] - 0.5 * m["oof_logloss"]


def budget_expired(signum, frame):
    raise TimeoutError("Training budget reached")


def main():
    exp = Experiment()
    signal.signal(signal.SIGALRM, budget_expired)
    signal.setitimer(signal.ITIMER_REAL, max(0.1, 142 - (time.monotonic() - START)))
    try:
        base = exp.run(M1, "A1", [SEED])
        if compliant(base, 0.045):
            exp.save(base, "M1", "First complete 5-fold MLP.")
        extended = exp.run(M2, "A1", [SEED])
        chosen = choose_view(base, extended)
        exp.save(chosen, "stage1", "Feature comparison complete.")
        exp.run(chosen.view, "LogReg", [SEED])  # Diagnostic only.
        candidates = [chosen] + [exp.run(chosen.view, arch, [SEED]) for arch in ("A2", "A3")]
        best = max(filter(compliant, candidates), key=rank)
        exp.save(best, "stage2", "Architecture selection by gap, accuracy and log loss.")
        final = exp.run(best.view, best.arch, [1024, 2025, 777], previous=best)
        assert exp.fits == 40 and exp.mlp_fits == 35
        signal.setitimer(signal.ITIMER_REAL, 0)
        if compliant(final):
            exp.save(final, "stage3", "Four-seed mean. Fold-local preprocessing. LogReg diagnostic only.")
        else:
            exp.save(best, "stage2", "Four-seed mean failed gap or correlation gate. Retained stage 2.")
    except TimeoutError:
        if exp.saved is None:
            raise
        exp.save(exp.saved, "budget_stop", "Time limit near. Retained latest complete, compliant MLP.")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    print(RESULT.read_text())


if __name__ == "__main__":
    # Small batches are faster with a single BLAS worker. MLPClassifier has no n_jobs.
    with threadpool_limits(limits=1):
        main()
