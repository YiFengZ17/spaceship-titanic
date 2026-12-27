"""
Stage 4 诊断脚本：
1. Adversarial Validation（检测 Train vs Test 是否存在分布偏移或特征泄漏）
2. Confusion Matrix & OOF vs Test 预测比例校准检查
3. Error Analysis（按特征分桶定位 exp005c 的主要错误来源）
4. 检查 Group/CabinNum 在 Train vs Test 中的分布形态
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from cv_framework import OUT_DIR, TARGET_COL, load_raw_data
from features import build_features, get_feature_sets


def main() -> None:
    train, test, _ = load_raw_data()
    tr_fe, te_fe = build_features(train, test, apply_logic_impute=True)
    feat_cols, cat_cols = get_feature_sets()["exp005c_plus_spend_ratio"]

    oof = np.load(OUT_DIR / "exp005c_plus_spend_ratio_oof.npy")
    test_p = np.load(OUT_DIR / "exp005c_plus_spend_ratio_test.npy")
    y = train[TARGET_COL].astype(int).to_numpy()
    pred = (oof >= 0.5).astype(int)

    print("=" * 68)
    print("1. Confusion Matrix & 预测比例诊断 (exp005c)")
    print("=" * 68)
    cm = confusion_matrix(y, pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"OOF Acc      : {accuracy_score(y, pred):.5f}")
    print(f"Train True%  : {y.mean():.4f}")
    print(f"OOF   Pred 1%: {pred.mean():.4f}  (FP={fp}, FN={fn}, FP-FN={fp-fn:+d})")
    print(f"Test  Pred 1%: {(test_p >= 0.5).mean():.4f}")
    print(f"Confusion Matrix:\n  TN={tn:4d}  FP={fp:4d}\n  FN={fn:4d}  TP={tp:4d}")

    # 简单检查 OOF 概率分位 & 阈值敏感度（注意：仅用于观察偏置，不直接过拟合阈值）
    print("\nOOF Accuracy by threshold (diagnostic only):")
    for th in [0.46, 0.48, 0.50, 0.52, 0.54, 0.56]:
        print(f"  th={th:.2f} | oof_acc={accuracy_score(y, oof >= th):.5f} | oof_pos%={(oof>=th).mean():.4f} | test_pos%={(test_p>=th).mean():.4f}")

    print("\n" + "=" * 68)
    print("2. Adversarial Validation (Train vs Test 分布偏移检测)")
    print("=" * 68)
    X_adv = pd.concat([tr_fe[feat_cols], te_fe[feat_cols]], ignore_index=True)
    y_adv = np.array([0] * len(tr_fe) + [1] * len(te_fe))
    for c in cat_cols:
        X_adv[c] = X_adv[c].astype("string").astype("category")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    adv_oof = np.zeros(len(X_adv))
    adv_imp = np.zeros(len(feat_cols))
    for tr_i, va_i in skf.split(X_adv, y_adv):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, n_jobs=4, random_state=42, verbose=-1)
        m.fit(X_adv.iloc[tr_i], y_adv[tr_i])
        adv_oof[va_i] = m.predict_proba(X_adv.iloc[va_i])[:, 1]
        adv_imp += m.booster_.feature_importance(importance_type="gain") / 5

    adv_auc = roc_auc_score(y_adv, adv_oof)
    print(f"Adversarial Validation AUC (Train vs Test): {adv_auc:.5f} (0.50 = 完全同分布)")
    adv_df = pd.DataFrame({"feature": feat_cols, "gain": adv_imp}).sort_values("gain", ascending=False)
    print("Top 8 features separating Train vs Test:")
    print(adv_df.head(8).to_string(index=False))

    # 额外检查 Group 编号与 CabinNum 在 Train vs Test 的分布
    tr_gnum = train["PassengerId"].str.split("_").str[0].astype(int)
    te_gnum = test["PassengerId"].str.split("_").str[0].astype(int)
    print(f"\nGroupNum quantiles Train: {np.quantile(tr_gnum, [0, .25, .5, .75, 1]).round(1)}")
    print(f"GroupNum quantiles Test : {np.quantile(te_gnum, [0, .25, .5, .75, 1]).round(1)}")
    print(f"CabinNum quantiles Train: {np.nanquantile(tr_fe['CabinNum'], [0, .25, .5, .75, 1]).round(1)}")
    print(f"CabinNum quantiles Test : {np.nanquantile(te_fe['CabinNum'], [0, .25, .5, .75, 1]).round(1)}")

    print("\n" + "=" * 68)
    print("3. Error Analysis (exp005c 在哪些子群体上错得最多？)")
    print("=" * 68)
    err_df = tr_fe.copy()
    err_df["y"] = y
    err_df["prob"] = oof
    err_df["pred"] = pred
    err_df["err"] = (pred != y).astype(int)
    err_df["abs_margin"] = np.abs(oof - 0.5)

    for col in ["CryoSleep", "HomePlanet", "Deck", "Side", "HasSpend", "IsAlone"]:
        grp = err_df.groupby(col, dropna=False).agg(
            n=("err", "count"),
            err_rate=("err", "mean"),
            err_cnt=("err", "sum"),
            true_rate=("y", "mean"),
            pred_rate=("pred", "mean"),
        )
        print(f"\n[By {col}]")
        print(grp.round(4).to_string())

    # 高置信度错判案例数量
    high_conf_err = err_df[(err_df["err"] == 1) & (err_df["abs_margin"] > 0.35)]
    print(f"\n高置信度错判 (|prob-0.5| > 0.35): {len(high_conf_err)} / {err_df['err'].sum()} ({len(high_conf_err)/err_df['err'].sum():.1%})")
    print("不确定边界错判 (|prob-0.5| <= 0.15):", len(err_df[(err_df["err"] == 1) & (err_df["abs_margin"] <= 0.15)]), f"({len(err_df[(err_df['err'] == 1) & (err_df['abs_margin'] <= 0.15)])/err_df['err'].sum():.1%})")


if __name__ == "__main__":
    main()
