"""
可复用特征工程与确定性清洗模块（Stage 3/4 共享）

设计原则：
1. 只使用输入特征 X，绝不接触目标列 Transported（零标签泄漏）
2. 确定性缺失值填补仅使用 100% 零冲突物理/业务硬规则，并在运行时做断言校验
3. 模块化分层开关，方便后续 LightGBM / CatBoost / XGBoost / NN 共享同一套特征视图
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cv_framework import BASE_CAT_COLS, BASE_FEATURE_COLS, TARGET_COL

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
LUXURY_COLS = ["RoomService", "Spa", "VRDeck"]
BASIC_COLS = ["FoodCourt", "ShoppingMall"]
DECK_TO_HOMEPLANET = {
    "A": "Europa",
    "B": "Europa",
    "C": "Europa",
    "T": "Europa",
    "G": "Earth",
}

STRUCT_CAT_COLS = ["Deck", "Side"]
STRUCT_NUM_COLS = [
    "CabinNum",
    "CabinSize",
    "GroupSize",
    "GroupPos",
    "IsAlone",
    "FamilySize",
    "SameSurnameInGroup",
]
MIN_SPEND_COLS = ["TotalSpend", "HasSpend", "LuxurySpend", "BasicSpend"]
RATIO_SPEND_COLS = ["LuxuryRatio", "NumSpendCols"]


def build_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    apply_logic_impute: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """构建结构化字段 + 100% 确定性逻辑填补 + 精简消费特征（全量返回，按需选列）。"""
    n_train = len(train_df)
    full = pd.concat(
        [train_df.drop(columns=[TARGET_COL]), test_df],
        ignore_index=True,
    )

    # -------------------------------------------------
    # 1. 结构化字段拆解 (PassengerId / Cabin / Name)
    # -------------------------------------------------
    full["Group"] = full["PassengerId"].str.split("_").str[0]
    full["GroupPos"] = full["PassengerId"].str.split("_").str[1].astype(int)
    group_counts = full["Group"].value_counts()
    full["GroupSize"] = full["Group"].map(group_counts).astype(float)
    full["IsAlone"] = (full["GroupSize"] == 1).astype(int)

    cabin_parts = full["Cabin"].str.split("/", expand=True)
    full["Deck"] = cabin_parts[0]
    full["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
    full["Side"] = cabin_parts[2]
    cabin_counts = full["Cabin"].value_counts()
    full["CabinSize"] = full["Cabin"].map(cabin_counts).astype(float)

    full["Surname"] = full["Name"].str.split().str[-1]
    surname_counts = full["Surname"].value_counts()
    full["FamilySize"] = full["Surname"].map(surname_counts).astype(float)

    gs_key = full["Group"] + "_" + full["Surname"].fillna("__MISSING__")
    gs_counts = gs_key.value_counts()
    full["SameSurnameInGroup"] = np.where(
        full["Surname"].notna(), gs_key.map(gs_counts), np.nan
    )

    # -------------------------------------------------
    # 2. 100% 确定性物理/同组逻辑填补 (仅用 X，零冲突)
    # -------------------------------------------------
    if apply_logic_impute:
        # 2a. 同 Group -> HomePlanet & Side (100% 一致)
        for col in ("HomePlanet", "Side"):
            valid = full.dropna(subset=[col])
            assert (valid.groupby("Group")[col].nunique() <= 1).all(), f"Conflict in Group->{col}"
            g_map = valid.groupby("Group")[col].first()
            full[col] = full[col].fillna(full["Group"].map(g_map))

        # 2b. Deck -> HomePlanet (A/B/C/T -> Europa, G -> Earth)
        full["HomePlanet"] = full["HomePlanet"].fillna(full["Deck"].map(DECK_TO_HOMEPLANET))

        # 2c. 同 Surname -> HomePlanet (100% 一致)
        valid_s = full.dropna(subset=["Surname", "HomePlanet"])
        assert (valid_s.groupby("Surname")["HomePlanet"].nunique() <= 1).all(), "Conflict in Surname->HomePlanet"
        s_map = valid_s.groupby("Surname")["HomePlanet"].first()
        full["HomePlanet"] = full["HomePlanet"].fillna(full["Surname"].map(s_map))

        # 2d. CryoSleep == True -> 5 项消费全为 0
        cryo_mask = full["CryoSleep"] == True
        for col in SPEND_COLS:
            full.loc[cryo_mask & full[col].isna(), col] = 0.0

        # 2e. Age <= 12 -> 5 项消费全为 0，且 VIP = False
        kid_mask = full["Age"] <= 12
        for col in SPEND_COLS:
            full.loc[kid_mask & full[col].isna(), col] = 0.0
        full.loc[kid_mask & full["VIP"].isna(), "VIP"] = False

        # 2f. 任意已知消费 > 0 -> CryoSleep = False
        known_spend_sum = full[SPEND_COLS].fillna(0.0).sum(axis=1)
        full.loc[(known_spend_sum > 0) & full["CryoSleep"].isna(), "CryoSleep"] = False

        # 2g. HomePlanet == Earth -> VIP = False
        full.loc[(full["HomePlanet"] == "Earth") & full["VIP"].isna(), "VIP"] = False

    # -------------------------------------------------
    # 3. 精简消费聚合特征（避免冗余共线）
    # -------------------------------------------------
    spend_zero = full[SPEND_COLS].fillna(0.0)
    full["TotalSpend"] = spend_zero.sum(axis=1)
    full["HasSpend"] = (full["TotalSpend"] > 0).astype(int)
    full["LuxurySpend"] = spend_zero[LUXURY_COLS].sum(axis=1)
    full["BasicSpend"] = spend_zero[BASIC_COLS].sum(axis=1)
    full["LuxuryRatio"] = full["LuxurySpend"] / (full["TotalSpend"] + 1e-5)
    full["NumSpendCols"] = (spend_zero > 0).sum(axis=1)

    tr_out = full.iloc[:n_train].copy()
    tr_out[TARGET_COL] = train_df[TARGET_COL].values
    te_out = full.iloc[n_train:].copy().reset_index(drop=True)
    return tr_out, te_out


def get_feature_sets() -> dict[str, tuple[list[str], list[str]]]:
    struct_feats = BASE_FEATURE_COLS + STRUCT_CAT_COLS + STRUCT_NUM_COLS
    struct_cats = BASE_CAT_COLS + STRUCT_CAT_COLS
    return {
        "exp005a_struct_plus_impute": (struct_feats, struct_cats),
        "exp005b_plus_min_spend": (struct_feats + MIN_SPEND_COLS, struct_cats),
        "exp005c_plus_spend_ratio": (
            struct_feats + MIN_SPEND_COLS + RATIO_SPEND_COLS,
            struct_cats,
        ),
    }
