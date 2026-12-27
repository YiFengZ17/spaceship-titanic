"""
exp003: 确定性逻辑推理缺失值填补（Controlled Ablation）

严格控制变量：
- 在完全相同的 10 个原始基础特征 (BASE_FEATURE_COLS) 上，测试 100% 物理/业务确定性规则填补
  是否优于 LightGBM 原生 NaN 处理（基线 exp001_sgkf_baseline: OOF = 0.79754, Mean±Std = 0.79754 ± 0.00370）。
- 仅将 PassengerId / Cabin / Name 作为内部辅助查表键用于填补 10 个原始特征的缺失值，
  不引入 Deck/CabinNum/Side/GroupSize 等任何新特征，也不引入消费汇总特征。
- 额外对比两个子消融变体：
  - exp003b_logic_impute_plus_cryo_zero: 在 exp003 基础上追加高置信度规则（Age > 12 且 5 项消费全非空为 0 -> CryoSleep = True）
  - exp003c_logic_impute_with_na_count : 在 exp003 基础上仅追加 1 个特征 MissingCountBeforeImpute（检验缺失本身是否携带信号）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cv_framework import (
    BASE_CAT_COLS,
    BASE_FEATURE_COLS,
    evaluate_lgb,
    load_raw_data,
)

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
DECK_TO_HOMEPLANET = {
    "A": "Europa",
    "B": "Europa",
    "C": "Europa",
    "T": "Europa",
    "G": "Earth",
}
BASELINE_OOF = 0.79754


def _extract_aux_keys(df: pd.DataFrame) -> pd.DataFrame:
    aux = pd.DataFrame(index=df.index)
    aux["Group"] = df["PassengerId"].str.split("_").str[0]
    aux["Deck"] = df["Cabin"].str.split("/").str[0]
    aux["Surname"] = df["Name"].str.split().str[-1]
    return aux


def verify_rules_on_x(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """仅使用 X 特征（绝不接触标签）校验 7 条确定性规则的 100% 一致性，并报告规则 8 的经验概率。"""
    full_x = pd.concat(
        [
            train_df.drop(columns=["Transported"]).assign(_is_train=1),
            test_df.assign(_is_train=0),
        ],
        ignore_index=True,
    )
    aux = _extract_aux_keys(full_x)
    spend_sum_zero_fill = full_x[SPEND_COLS].fillna(0.0).sum(axis=1)

    # Rule 1: CryoSleep == True -> all known spend == 0
    r1_conflicts = int(((full_x["CryoSleep"] == True) & (spend_sum_zero_fill > 0)).sum())
    # Rule 2: Age <= 12 -> all known spend == 0 & VIP == False
    r2_spend_conflicts = int(((full_x["Age"] <= 12) & (spend_sum_zero_fill > 0)).sum())
    r2_vip_conflicts = int(((full_x["Age"] <= 12) & (full_x["VIP"] == True)).sum())
    # Rule 3: any known spend > 0 -> CryoSleep == False
    r3_conflicts = int(((spend_sum_zero_fill > 0) & (full_x["CryoSleep"] == True)).sum())
    # Rule 4: Same Group -> same HomePlanet
    g_nunique = (
        pd.DataFrame({"Group": aux["Group"], "HomePlanet": full_x["HomePlanet"]})
        .dropna()
        .groupby("Group")["HomePlanet"]
        .nunique()
    )
    r4_conflicts = int((g_nunique > 1).sum())
    # Rule 5: Deck in {A,B,C,T} -> Europa; Deck == G -> Earth
    deck_hp = pd.DataFrame({"Deck": aux["Deck"], "HomePlanet": full_x["HomePlanet"]}).dropna()
    expected_hp = deck_hp["Deck"].map(DECK_TO_HOMEPLANET)
    r5_conflicts = int((expected_hp.notna() & (deck_hp["HomePlanet"] != expected_hp)).sum())
    # Rule 6: Same Surname -> same HomePlanet
    s_nunique = (
        pd.DataFrame({"Surname": aux["Surname"], "HomePlanet": full_x["HomePlanet"]})
        .dropna()
        .groupby("Surname")["HomePlanet"]
        .nunique()
    )
    r6_conflicts = int((s_nunique > 1).sum())
    # Rule 7: HomePlanet == Earth -> VIP == False
    r7_conflicts = int(((full_x["HomePlanet"] == "Earth") & (full_x["VIP"] == True)).sum())

    print("=" * 72)
    print("Deterministic Rule Verification on Full X (train+test, zero label use)")
    print("=" * 72)
    print(f"Rule 1 (CryoSleep==True -> Spend==0)         conflicts: {r1_conflicts}")
    print(f"Rule 2a (Age<=12 -> Spend==0)                conflicts: {r2_spend_conflicts}")
    print(f"Rule 2b (Age<=12 -> VIP==False)              conflicts: {r2_vip_conflicts}")
    print(f"Rule 3 (Any Spend>0 -> CryoSleep==False)     conflicts: {r3_conflicts}")
    print(f"Rule 4 (Same Group -> HomePlanet)            conflicts: {r4_conflicts} / {len(g_nunique)} groups")
    print(f"Rule 5 (Deck A/B/C/T->Europa, G->Earth)      conflicts: {r5_conflicts}")
    print(f"Rule 6 (Same Surname -> HomePlanet)          conflicts: {r6_conflicts} / {len(s_nunique)} surnames")
    print(f"Rule 7 (HomePlanet==Earth -> VIP==False)     conflicts: {r7_conflicts}")

    assert all(
        c == 0
        for c in (
            r1_conflicts,
            r2_spend_conflicts,
            r2_vip_conflicts,
            r3_conflicts,
            r4_conflicts,
            r5_conflicts,
            r6_conflicts,
            r7_conflicts,
        )
    ), "Deterministic rule conflict detected!"

    # Check empirical rate for Rule 8 (probabilistic / high-confidence rule)
    all5_known_zero = full_x[SPEND_COLS].notna().all(axis=1) & (full_x[SPEND_COLS].sum(axis=1) == 0.0)
    adult_zero_full = full_x[all5_known_zero & (full_x["Age"] > 12) & full_x["CryoSleep"].notna()]
    adult_zero_tr = adult_zero_full[adult_zero_full["_is_train"] == 1]
    adult_zero_na_tr = int(
        (all5_known_zero & (full_x["Age"] > 12) & full_x["CryoSleep"].isna() & (full_x["_is_train"] == 1)).sum()
    )
    adult_zero_na_te = int(
        (all5_known_zero & (full_x["Age"] > 12) & full_x["CryoSleep"].isna() & (full_x["_is_train"] == 0)).sum()
    )
    print("-" * 72)
    print(
        f"Rule 8 Empirical Check (all 5 spend known==0 & Age>12 -> CryoSleep==True):\n"
        f"  Full X : {(adult_zero_full['CryoSleep'] == True).mean():.5f} "
        f"({int((adult_zero_full['CryoSleep'] == True).sum())}/{len(adult_zero_full)})\n"
        f"  Train  : {(adult_zero_tr['CryoSleep'] == True).mean():.5f} "
        f"({int((adult_zero_tr['CryoSleep'] == True).sum())}/{len(adult_zero_tr)})\n"
        f"  Missing CryoSleep rows matching Rule 8: train={adult_zero_na_tr}, test={adult_zero_na_te}"
    )


def apply_logic_imputation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    impute_cryo_zero_adult: bool = False,
    surname_map_source: str = "full_x",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    对 train 和 test 执行基于逻辑规则的缺失值填补（仅使用 X 特征，无标签泄漏）。
    返回新的 train_imp, test_imp（保留原始列及额外一列 MissingCountBeforeImpute 供 exp003c 使用）。
    """
    tr = train_df.copy()
    te = test_df.copy()

    # 记录填补前在 10 个原始基础特征上的缺失数量
    tr["MissingCountBeforeImpute"] = tr[BASE_FEATURE_COLS].isna().sum(axis=1).astype(int)
    te["MissingCountBeforeImpute"] = te[BASE_FEATURE_COLS].isna().sum(axis=1).astype(int)

    tr_aux = _extract_aux_keys(tr)
    te_aux = _extract_aux_keys(te)

    # 构建 Group -> HomePlanet 映射（Group 在 train/test 间 0 重叠，full_x 与分集构建完全等价）
    full_group_hp = pd.concat(
        [
            pd.DataFrame({"Group": tr_aux["Group"], "HomePlanet": tr["HomePlanet"]}),
            pd.DataFrame({"Group": te_aux["Group"], "HomePlanet": te["HomePlanet"]}),
        ],
        ignore_index=True,
    ).dropna()
    group_hp_map = full_group_hp.groupby("Group")["HomePlanet"].first()

    # 构建 Surname -> HomePlanet 映射（纯 X 特征无标签；支持对比 full_x vs train_only）
    if surname_map_source == "full_x":
        surname_hp_df = pd.concat(
            [
                pd.DataFrame({"Surname": tr_aux["Surname"], "HomePlanet": tr["HomePlanet"]}),
                pd.DataFrame({"Surname": te_aux["Surname"], "HomePlanet": te["HomePlanet"]}),
            ],
            ignore_index=True,
        ).dropna()
    elif surname_map_source == "train_only":
        surname_hp_df = pd.DataFrame(
            {"Surname": tr_aux["Surname"], "HomePlanet": tr["HomePlanet"]}
        ).dropna()
    else:
        raise ValueError(f"Unknown surname_map_source: {surname_map_source}")
    surname_hp_map = surname_hp_df.groupby("Surname")["HomePlanet"].first()

    def _impute_single(df: pd.DataFrame, aux: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        # Rule 1: CryoSleep == True -> fill missing 5 spending cols with 0.0
        cryo_true = out["CryoSleep"] == True
        for col in SPEND_COLS:
            out.loc[cryo_true & out[col].isna(), col] = 0.0

        # Rule 2: Age <= 12 -> fill missing 5 spending cols with 0.0, and fill missing VIP with False
        is_child = out["Age"] <= 12
        for col in SPEND_COLS:
            out.loc[is_child & out[col].isna(), col] = 0.0
        out.loc[is_child & out["VIP"].isna(), "VIP"] = False

        # Rule 3: Any spending col > 0 (sum of known spend > 0) -> fill missing CryoSleep with False
        known_spend_pos = out[SPEND_COLS].fillna(0.0).sum(axis=1) > 0.0
        out.loc[known_spend_pos & out["CryoSleep"].isna(), "CryoSleep"] = False

        # Rule 4: Same Group -> fill missing HomePlanet
        out["HomePlanet"] = out["HomePlanet"].fillna(aux["Group"].map(group_hp_map))

        # Rule 5: Deck in {A, B, C, T} -> Europa; Deck == G -> Earth
        out["HomePlanet"] = out["HomePlanet"].fillna(aux["Deck"].map(DECK_TO_HOMEPLANET))

        # Rule 6: Same Surname -> fill missing HomePlanet
        out["HomePlanet"] = out["HomePlanet"].fillna(aux["Surname"].map(surname_hp_map))

        # Rule 7: HomePlanet == 'Earth' -> fill missing VIP with False (runs AFTER HomePlanet imputation)
        is_earth = out["HomePlanet"] == "Earth"
        out.loc[is_earth & out["VIP"].isna(), "VIP"] = False

        # Rule 8 (Optional, exp003b): all 5 spend cols known & == 0 and Age > 12 -> CryoSleep = True
        if impute_cryo_zero_adult:
            all5_known_zero = (
                out[SPEND_COLS].notna().all(axis=1) & (out[SPEND_COLS].sum(axis=1) == 0.0)
            )
            out.loc[all5_known_zero & (out["Age"] > 12) & out["CryoSleep"].isna(), "CryoSleep"] = True

        return out

    tr_imp = _impute_single(tr, tr_aux)
    te_imp = _impute_single(te, te_aux)

    # 防御性检查：确保类别列的字符串取值集合未引入任何异常格式
    for col in BASE_CAT_COLS:
        raw_vals = set(train_df[col].dropna().astype(str).unique())
        imp_tr_vals = set(tr_imp[col].dropna().astype(str).unique())
        imp_te_vals = set(te_imp[col].dropna().astype(str).unique())
        assert imp_tr_vals.issubset(raw_vals), f"{col} train unexpected values: {imp_tr_vals - raw_vals}"
        assert imp_te_vals.issubset(raw_vals), f"{col} test unexpected values: {imp_te_vals - raw_vals}"

    return tr_imp, te_imp


def print_missing_summary(
    raw_train: pd.DataFrame,
    raw_test: pd.DataFrame,
    imp_train: pd.DataFrame,
    imp_test: pd.DataFrame,
    title: str,
) -> None:
    rows = []
    for col in BASE_FEATURE_COLS:
        tr_b = int(raw_train[col].isna().sum())
        tr_a = int(imp_train[col].isna().sum())
        te_b = int(raw_test[col].isna().sum())
        te_a = int(imp_test[col].isna().sum())
        rows.append(
            {
                "Feature": col,
                "Train_Before": tr_b,
                "Train_After": tr_a,
                "Train_Filled": tr_b - tr_a,
                "Test_Before": te_b,
                "Test_After": te_a,
                "Test_Filled": te_b - te_a,
            }
        )
    summary_df = pd.DataFrame(rows)
    tot_tr_b = int(summary_df["Train_Before"].sum())
    tot_tr_a = int(summary_df["Train_After"].sum())
    tot_te_b = int(summary_df["Test_Before"].sum())
    tot_te_a = int(summary_df["Test_After"].sum())
    total_row = pd.DataFrame(
        [
            {
                "Feature": "TOTAL",
                "Train_Before": tot_tr_b,
                "Train_After": tot_tr_a,
                "Train_Filled": tot_tr_b - tot_tr_a,
                "Test_Before": tot_te_b,
                "Test_After": tot_te_a,
                "Test_Filled": tot_te_b - tot_te_a,
            }
        ]
    )
    summary_df = pd.concat([summary_df, total_row], ignore_index=True)

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print(
        f"Reduction Rate | Train: {(tot_tr_b - tot_tr_a) / tot_tr_b * 100:.2f}% "
        f"({tot_tr_b} -> {tot_tr_a}) | "
        f"Test: {(tot_te_b - tot_te_a) / tot_te_b * 100:.2f}% ({tot_te_b} -> {tot_te_a})"
    )


def main() -> None:
    train_raw, test_raw, sample_sub = load_raw_data()

    # 1. 校验 7 条 100% 确定性规则 + 规则 8 经验概率
    verify_rules_on_x(train_raw, test_raw)

    # 2. 对比 Surname->HomePlanet 使用 full_x vs train_only 的填补行数差异
    tr_imp_full, te_imp_full = apply_logic_imputation(
        train_raw, test_raw, impute_cryo_zero_adult=False, surname_map_source="full_x"
    )
    tr_imp_tronly, te_imp_tronly = apply_logic_imputation(
        train_raw, test_raw, impute_cryo_zero_adult=False, surname_map_source="train_only"
    )
    diff_tr_hp = int((tr_imp_full["HomePlanet"].isna() != tr_imp_tronly["HomePlanet"].isna()).sum())
    diff_te_hp = int((te_imp_full["HomePlanet"].isna() != te_imp_tronly["HomePlanet"].isna()).sum())
    diff_tr_vip = int((tr_imp_full["VIP"].isna() != tr_imp_tronly["VIP"].isna()).sum())
    diff_te_vip = int((te_imp_full["VIP"].isna() != te_imp_tronly["VIP"].isna()).sum())
    print("-" * 72)
    print(
        f"Surname->HomePlanet map diff (full_x vs train_only): "
        f"HomePlanet(train={diff_tr_hp}, test={diff_te_hp}), "
        f"cascaded VIP(train={diff_tr_vip}, test={diff_te_vip})"
    )

    # 打印 exp003 (100% 确定性规则，full_x Surname 映射) 的缺失值对比
    print_missing_summary(
        train_raw,
        test_raw,
        tr_imp_full,
        te_imp_full,
        title="Missing Value Summary: exp003_logic_impute (Rules 1-7, 100% Deterministic)",
    )

    # 构建 exp003b (Rules 1-7 + Rule 8)
    tr_imp_b, te_imp_b = apply_logic_imputation(
        train_raw, test_raw, impute_cryo_zero_adult=True, surname_map_source="full_x"
    )
    print_missing_summary(
        train_raw,
        test_raw,
        tr_imp_b,
        te_imp_b,
        title="Missing Value Summary: exp003b_logic_impute_plus_cryo_zero (Rules 1-7 + Rule 8)",
    )

    # 3. 运行受控消融评估
    print("\n" + "=" * 72)
    print("Running Controlled CV Evaluations")
    print("=" * 72)

    res_003 = evaluate_lgb(
        exp_id="exp003_logic_impute",
        train_df=tr_imp_full,
        test_df=te_imp_full,
        sample_sub=sample_sub,
        feature_cols=BASE_FEATURE_COLS,
        cat_cols=BASE_CAT_COLS,
        save_submission=False,
    )

    # 额外核验 train_only Surname 映射对 CV 的影响（不覆盖主实验文件）
    res_003_tronly = evaluate_lgb(
        exp_id="exp003_logic_impute_trainonly_surname",
        train_df=tr_imp_tronly,
        test_df=te_imp_tronly,
        sample_sub=sample_sub,
        feature_cols=BASE_FEATURE_COLS,
        cat_cols=BASE_CAT_COLS,
        save_submission=False,
    )

    res_003b = evaluate_lgb(
        exp_id="exp003b_logic_impute_plus_cryo_zero",
        train_df=tr_imp_b,
        test_df=te_imp_b,
        sample_sub=sample_sub,
        feature_cols=BASE_FEATURE_COLS,
        cat_cols=BASE_CAT_COLS,
        save_submission=False,
    )

    res_003c = evaluate_lgb(
        exp_id="exp003c_logic_impute_with_na_count",
        train_df=tr_imp_full,
        test_df=te_imp_full,
        sample_sub=sample_sub,
        feature_cols=BASE_FEATURE_COLS + ["MissingCountBeforeImpute"],
        cat_cols=BASE_CAT_COLS,
        save_submission=False,
    )

    # 4. 汇总对比表
    print("\n" + "=" * 72)
    print(f"Ablation Summary vs exp001_sgkf_baseline (OOF={BASELINE_OOF:.5f})")
    print("=" * 72)
    for res in (res_003, res_003_tronly, res_003b, res_003c):
        delta = res["oof_acc"] - BASELINE_OOF
        folds_str = ", ".join(f"{s:.5f}" for s in res["fold_scores"])
        print(
            f"{res['exp_id']:38s} | OOF={res['oof_acc']:.5f} ({delta:+.5f}) | "
            f"Mean±Std={res['fold_mean']:.5f} ± {res['fold_std']:.5f} | Folds=[{folds_str}]"
        )


if __name__ == "__main__":
    main()