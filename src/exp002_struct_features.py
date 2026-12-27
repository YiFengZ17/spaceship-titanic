"""
exp002: 结构化字符串字段拆解消融实验 (PassengerId / Cabin / Name)

严格隔离原则：
- 在 BASE_FEATURE_COLS (10个原始特征，保留原始 NaN) 之上构建结构化特征
- 不做确定性逻辑填补 (exp003)，不做消费汇总特征 (exp004)
- 拆分 3 组子实验，定位具体收益来源：
  - exp002a_cabin_only: 仅 Cabin 拆解 (Deck, CabinNum, Side, CabinSize)
  - exp002b_group_only: 仅 PassengerId/Name 拆解 (GroupSize, GroupPos, IsAlone, FamilySize, SameSurnameInGroup)
  - exp002_struct_features: 合并全部结构化特征
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cv_framework import (
    BASE_CAT_COLS,
    BASE_FEATURE_COLS,
    TARGET_COL,
    evaluate_lgb,
    load_raw_data,
)

BASELINE_OOF = 0.79754

CABIN_NUM_COLS = ["CabinNum", "CabinSize"]
CABIN_CAT_COLS = ["Deck", "Side"]
GROUP_NUM_COLS = ["GroupSize", "GroupPos", "IsAlone", "FamilySize", "SameSurnameInGroup"]


def add_struct_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 仅使用特征 X 计算频次（绝不碰标签）
    full = pd.concat(
        [train_df.drop(columns=[TARGET_COL]), test_df],
        ignore_index=True,
    )

    # 1. PassengerId -> Group / GroupPos / GroupSize / IsAlone
    full["Group"] = full["PassengerId"].str.split("_").str[0]
    full["GroupPos"] = full["PassengerId"].str.split("_").str[1].astype(int)
    group_counts = full["Group"].value_counts()
    full["GroupSize"] = full["Group"].map(group_counts).astype(float)
    full["IsAlone"] = (full["GroupSize"] == 1).astype(int)

    # 2. Cabin -> Deck / CabinNum / Side / CabinSize
    cabin_parts = full["Cabin"].str.split("/", expand=True)
    full["Deck"] = cabin_parts[0]
    full["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
    full["Side"] = cabin_parts[2]
    cabin_counts = full["Cabin"].value_counts()  # 自动忽略 NaN
    full["CabinSize"] = full["Cabin"].map(cabin_counts).astype(float)

    # 3. Name -> Surname -> FamilySize (全船同姓人数) & SameSurnameInGroup (同组同姓人数)
    full["Surname"] = full["Name"].str.split().str[-1]
    surname_counts = full["Surname"].value_counts()
    full["FamilySize"] = full["Surname"].map(surname_counts).astype(float)

    gs_key = full["Group"] + "_" + full["Surname"].fillna("__MISSING__")
    gs_counts = gs_key.value_counts()
    full["SameSurnameInGroup"] = np.where(
        full["Surname"].notna(), gs_key.map(gs_counts), np.nan
    )

    n_train = len(train_df)
    tr_out = full.iloc[:n_train].copy()
    tr_out[TARGET_COL] = train_df[TARGET_COL].values
    te_out = full.iloc[n_train:].copy().reset_index(drop=True)
    return tr_out, te_out


def main() -> None:
    train, test, sample_sub = load_raw_data()
    tr_fe, te_fe = add_struct_features(train, test)

    res_a = evaluate_lgb(
        exp_id="exp002a_cabin_only",
        train_df=tr_fe,
        test_df=te_fe,
        sample_sub=sample_sub,
        feature_cols=BASE_FEATURE_COLS + CABIN_CAT_COLS + CABIN_NUM_COLS,
        cat_cols=BASE_CAT_COLS + CABIN_CAT_COLS,
        save_submission=False,
    )
    print("\n" + "=" * 60 + "\n")
    res_b = evaluate_lgb(
        exp_id="exp002b_group_only",
        train_df=tr_fe,
        test_df=te_fe,
        sample_sub=sample_sub,
        feature_cols=BASE_FEATURE_COLS + GROUP_NUM_COLS,
        cat_cols=BASE_CAT_COLS,
        save_submission=False,
    )
    print("\n" + "=" * 60 + "\n")
    res_all = evaluate_lgb(
        exp_id="exp002_struct_features",
        train_df=tr_fe,
        test_df=te_fe,
        sample_sub=sample_sub,
        feature_cols=BASE_FEATURE_COLS + CABIN_CAT_COLS + CABIN_NUM_COLS + GROUP_NUM_COLS,
        cat_cols=BASE_CAT_COLS + CABIN_CAT_COLS,
        save_submission=False,
    )

    print("\n" + "=" * 68)
    print(f"SUMMARY vs exp001_sgkf_baseline (OOF={BASELINE_OOF:.5f}):")
    for res in (res_a, res_b, res_all):
        delta = res["oof_acc"] - BASELINE_OOF
        print(
            f"  {res['exp_id']:24s} | OOF={res['oof_acc']:.5f} ({delta:+.5f}) "
            f"| Mean±Std={res['fold_mean']:.5f} ± {res['fold_std']:.5f}"
        )


if __name__ == "__main__":
    main()
