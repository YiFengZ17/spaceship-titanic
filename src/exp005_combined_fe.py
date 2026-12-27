"""
exp005: 合并验证有效特征 (exp002 结构化 + exp003 100%确定性补全) + 精简消费特征消融
自动选出 Local CV 最高组合并生成第二份合法 Kaggle 提交文件。
"""

from __future__ import annotations

import numpy as np

from cv_framework import (
    OUT_DIR,
    SUB_DIR,
    evaluate_lgb,
    load_raw_data,
    validate_and_save_submission,
)
from features import build_features, get_feature_sets

BASELINE_OOF = 0.79754
PREV_BEST_OOF = 0.81180


def main() -> None:
    train, test, sample_sub = load_raw_data()
    tr_fe, te_fe = build_features(train, test, apply_logic_impute=True)

    results = []
    for exp_id, (feat_cols, cat_cols) in get_feature_sets().items():
        res = evaluate_lgb(
            exp_id=exp_id,
            train_df=tr_fe,
            test_df=te_fe,
            sample_sub=sample_sub,
            feature_cols=feat_cols,
            cat_cols=cat_cols,
            save_submission=False,
        )
        results.append(res)
        print("\n" + "=" * 64 + "\n")

    print("=" * 74)
    print(f"EXP005 SUMMARY (vs exp001={BASELINE_OOF:.5f}, exp002={PREV_BEST_OOF:.5f})")
    print("=" * 74)
    for res in results:
        d1 = res["oof_acc"] - BASELINE_OOF
        d2 = res["oof_acc"] - PREV_BEST_OOF
        print(
            f"  {res['exp_id']:28s} | OOF={res['oof_acc']:.5f} "
            f"(vs001 {d1:+.5f}, vs002 {d2:+.5f}) | Std={res['fold_std']:.5f}"
        )

    best = max(results, key=lambda r: r["oof_acc"])
    best_id = best["exp_id"]
    best_test_probs = np.load(OUT_DIR / f"{best_id}_test.npy")
    sub_path = SUB_DIR / f"{best_id}_lgb.csv"
    print(f"\n>>> Best variant: {best_id} (OOF={best['oof_acc']:.5f})")
    validate_and_save_submission(test, sample_sub, best_test_probs, sub_path)


if __name__ == "__main__":
    main()
