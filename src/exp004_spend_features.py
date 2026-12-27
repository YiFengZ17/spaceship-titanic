"""
exp004: 消费结构与年龄/组内消费交互特征消融实验

严格隔离原则：
- 在 BASE_FEATURE_COLS (10个原始特征，保留原始 NaN) 之上构建特征
- 不引入 Cabin/Deck/Side/GroupSize (exp002)
- 不对原始特征做逻辑插补 (exp003)

分两层消融：
- Tier 1 (exp004a_ind_spend): 个体消费结构 + IsChild
- Tier 2 (exp004_spend_features): Tier 1 + 组级消费上下文 (Group 在 train/test 间 0 重叠，无泄漏)
"""

import numpy as np
import pandas as pd

from cv_framework import (
    BASE_CAT_COLS,
    BASE_FEATURE_COLS,
    evaluate_lgb,
    load_raw_data,
)

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
LUXURY_COLS = ["RoomService", "Spa", "VRDeck"]
BASIC_COLS = ["FoodCourt", "ShoppingMall"]
EPS = 1e-5

TIER1_FEATURES = [
    "TotalSpend",
    "LogTotalSpend",
    "HasSpend",
    "LuxurySpend",
    "BasicSpend",
    "LuxuryRatio",
    "BasicRatio",
    "LuxuryMinusBasic",
    "NumSpendCols",
    "MaxSpend",
    "SpendStd",
    "RoomServiceShare",
    "FoodCourtShare",
    "ShoppingMallShare",
    "SpaShare",
    "VRDeckShare",
    "IsChild",
]

TIER2_GROUP_FEATURES = [
    "GroupTotalSpend",
    "GroupMeanSpend",
    "GroupLuxurySpend",
    "GroupBasicSpend",
    "SpendMinusGroupMean",
    "SpendShareOfGroup",
]


def add_spend_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    spend_filled = out[SPEND_COLS].fillna(0.0)

    # Tier 1: 个体消费结构特征（不修改原始 SPEND_COLS 中的 NaN）
    out["TotalSpend"] = spend_filled.sum(axis=1)
    out["LogTotalSpend"] = np.log1p(out["TotalSpend"])
    out["HasSpend"] = (out["TotalSpend"] > 0).astype(int)

    out["LuxurySpend"] = spend_filled[LUXURY_COLS].sum(axis=1)
    out["BasicSpend"] = spend_filled[BASIC_COLS].sum(axis=1)
    out["LuxuryRatio"] = out["LuxurySpend"] / (out["TotalSpend"] + EPS)
    out["BasicRatio"] = out["BasicSpend"] / (out["TotalSpend"] + EPS)
    out["LuxuryMinusBasic"] = out["LuxurySpend"] - out["BasicSpend"]

    out["NumSpendCols"] = (spend_filled > 0).sum(axis=1).astype(int)
    out["MaxSpend"] = spend_filled.max(axis=1)
    out["SpendStd"] = spend_filled.std(axis=1)

    for col in SPEND_COLS:
        out[f"{col}Share"] = spend_filled[col] / (out["TotalSpend"] + EPS)

    out["IsChild"] = np.where(out["Age"].isna(), np.nan, (out["Age"] <= 12).astype(float))

    # Tier 2: 组级消费上下文特征（不加入 Group 或 GroupSize 本身）
    group_key = out["PassengerId"].str.split("_").str[0]
    out["GroupTotalSpend"] = out.groupby(group_key)["TotalSpend"].transform("sum")
    out["GroupMeanSpend"] = out.groupby(group_key)["TotalSpend"].transform("mean")
    out["GroupLuxurySpend"] = out.groupby(group_key)["LuxurySpend"].transform("sum")
    out["GroupBasicSpend"] = out.groupby(group_key)["BasicSpend"].transform("sum")
    out["SpendMinusGroupMean"] = out["TotalSpend"] - out["GroupMeanSpend"]
    out["SpendShareOfGroup"] = out["TotalSpend"] / (out["GroupTotalSpend"] + EPS)

    return out


def main() -> None:
    train, test, sample_sub = load_raw_data()

    # 校验 train 与 test 之间 Group 0 重叠
    train_groups = set(train["PassengerId"].str.split("_").str[0])
    test_groups = set(test["PassengerId"].str.split("_").str[0])
    assert len(train_groups & test_groups) == 0, "Unexpected Group overlap between train and test!"

    train_fe = add_spend_features(train)
    test_fe = add_spend_features(test)

    tier1_cols = BASE_FEATURE_COLS + TIER1_FEATURES
    res_t1 = evaluate_lgb(
        exp_id="exp004a_ind_spend",
        train_df=train_fe,
        test_df=test_fe,
        sample_sub=sample_sub,
        feature_cols=tier1_cols,
        cat_cols=BASE_CAT_COLS,
        save_submission=False,
    )

    print("\n" + "=" * 60 + "\n")

    tier2_cols = BASE_FEATURE_COLS + TIER1_FEATURES + TIER2_GROUP_FEATURES
    res_t2 = evaluate_lgb(
        exp_id="exp004_spend_features",
        train_df=train_fe,
        test_df=test_fe,
        sample_sub=sample_sub,
        feature_cols=tier2_cols,
        cat_cols=BASE_CAT_COLS,
        save_submission=False,
    )

    baseline_oof = 0.79754
    print("\n" + "=" * 60)
    print("SUMMARY vs exp001_sgkf_baseline (OOF=0.79754):")
    for res in (res_t1, res_t2):
        delta = res["oof_acc"] - baseline_oof
        print(
            f"  {res['exp_id']:24s} | OOF={res['oof_acc']:.5f} ({delta:+.5f}) "
            f"| Mean±Std={res['fold_mean']:.5f} ± {res['fold_std']:.5f}"
        )


if __name__ == "__main__":
    main()