"""
Stage 2 深度 EDA 诊断脚本：带着 4 个侦探视角审问 Spaceship Titanic 数据
"""
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
train = pd.read_csv(RAW_DIR / "train.csv")
test = pd.read_csv(RAW_DIR / "test.csv")
full = pd.concat([train.assign(_is_train=1), test.assign(_is_train=0)], ignore_index=True)

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

print("=" * 64)
print("视角 A: 结构化字符串字段 (PassengerId / Cabin / Name)")
print("=" * 64)
for df in (train, test, full):
    df["Group"] = df["PassengerId"].str.split("_").str[0]
    df["GroupPos"] = df["PassengerId"].str.split("_").str[1].astype(int)
    cabin_parts = df["Cabin"].str.split("/", expand=True)
    df["Deck"] = cabin_parts[0]
    df["CabinNum"] = pd.to_numeric(cabin_parts[1], errors="coerce")
    df["Side"] = cabin_parts[2]
    df["Surname"] = df["Name"].str.split().str[-1]

# Group overlap between train and test
train_groups = set(train["Group"])
test_groups = set(test["Group"])
print(f"Train unique Groups: {len(train_groups)}, Test unique Groups: {len(test_groups)}")
print(f"Group overlap between Train & Test: {len(train_groups & test_groups)}")
print(f"Cabin overlap between Train & Test: {len(set(train['Cabin'].dropna()) & set(test['Cabin'].dropna()))}")
print(f"Surname overlap between Train & Test: {len(set(train['Surname'].dropna()) & set(test['Surname'].dropna()))}")

# GroupSize (computed on train+test vs train-only; since groups don't overlap, check!)
group_sizes = full.groupby("Group")["PassengerId"].transform("count")
full["GroupSize"] = group_sizes
train["GroupSize"] = full.loc[full["_is_train"] == 1, "GroupSize"].values

print("\n[Deck vs Transported]")
print(train.groupby("Deck", dropna=False)["Transported"].agg(["count", "mean"]).to_string())

print("\n[Side vs Transported]")
print(train.groupby("Side", dropna=False)["Transported"].agg(["count", "mean"]).to_string())

print("\n[GroupSize vs Transported]")
print(train.groupby("GroupSize")["Transported"].agg(["count", "mean"]).to_string())

print("\n[CabinNum 分箱 vs Transported]")
train["CabinNumBin"] = pd.cut(train["CabinNum"], bins=[-1, 300, 600, 900, 1200, 1500, 2000])
print(train.groupby("CabinNumBin", observed=False)["Transported"].agg(["count", "mean"]).to_string())

print("\n" + "=" * 64)
print("视角 B: 物理 / 业务约束检验（缺失值能否精准逻辑推理？）")
print("=" * 64)
full["TotalSpend"] = full[SPEND_COLS].sum(axis=1, min_count=1)
full["TotalSpendZeroFill"] = full[SPEND_COLS].fillna(0).sum(axis=1)

# 1. CryoSleep == True -> 消费是否为 0？
cryo_true = full[full["CryoSleep"] == True]
print(f"1) CryoSleep==True 样本数: {len(cryo_true)}, 其中消费总和 > 0 的人数: {(cryo_true['TotalSpendZeroFill'] > 0).sum()}")
# 反向：消费 > 0 -> CryoSleep 一定为 False 吗？
spend_pos = full[(full["TotalSpendZeroFill"] > 0) & (full["CryoSleep"].notna())]
print(f"   消费 > 0 且 CryoSleep 非空样本数: {len(spend_pos)}, 其中 CryoSleep==False 比例: {(spend_pos['CryoSleep'] == False).mean():.5f}")

# 2. Age <= 12 -> 消费是否为 0？VIP 是否为 False？
kids = full[full["Age"] <= 12]
print(f"2) Age <= 12 样本数: {len(kids)}, 消费 > 0 人数: {(kids['TotalSpendZeroFill'] > 0).sum()}, VIP==True 人数: {(kids['VIP'] == True).sum()}")
age_13 = full[full["Age"] == 13]
print(f"   Age == 13 样本数: {len(age_13)}, 消费 > 0 人数: {(age_13['TotalSpendZeroFill'] > 0).sum()}")

# 3. 同一 Group 内，HomePlanet / Cabin / Surname / Destination 一致性
def group_consistency(col_name: str, group_col: str = "Group") -> tuple[int, float]:
    g = full.dropna(subset=[col_name, group_col]).groupby(group_col)[col_name].nunique()
    multi = full.dropna(subset=[col_name, group_col]).groupby(group_col)[col_name].count()
    multi_groups = g[multi >= 2]
    return len(multi_groups), (multi_groups == 1).mean()

for col in ["HomePlanet", "Cabin", "Deck", "Side", "Destination", "Surname"]:
    n_g, rate = group_consistency(col, "Group")
    print(f"3) 同 Group (>=2非空) 中 {col:11s} 完全一致的组比例: {rate:.4f} (基于 {n_g} 组)")

# 4. Deck -> HomePlanet 映射关系
print("\n4) Deck vs HomePlanet 交叉表 (Train+Test):")
print(pd.crosstab(full["Deck"], full["HomePlanet"], dropna=True).to_string())

# 5. 同 Surname -> HomePlanet 一致性
n_s, rate_s = group_consistency("HomePlanet", "Surname")
print(f"\n5) 同 Surname (>=2非空) 中 HomePlanet 完全一致比例: {rate_s:.4f} (基于 {n_s} 个姓氏)")

# 6. HomePlanet == Earth -> VIP 是否全为 False？
earth = full[(full["HomePlanet"] == "Earth") & (full["VIP"].notna())]
print(f"6) HomePlanet==Earth 中 VIP==True 人数: {(earth['VIP'] == True).sum()} / {len(earth)}")

print("\n" + "=" * 64)
print("视角 C: 消费特征与核心特征对 Transported 的方向与强度")
print("=" * 64)
train["TotalSpend"] = train[SPEND_COLS].fillna(0).sum(axis=1)
train["HasSpend"] = train["TotalSpend"] > 0

print("[CryoSleep vs Transported]")
print(train.groupby("CryoSleep", dropna=False)["Transported"].agg(["count", "mean"]).to_string())

print("\n[HasSpend (总消费>0) vs Transported]")
print(train.groupby("HasSpend")["Transported"].agg(["count", "mean"]).to_string())

print("\n[各消费项 > 0 vs == 0 时的 Transported 比例对比]")
rows = []
for c in SPEND_COLS:
    r0 = train.loc[train[c] == 0, "Transported"].mean()
    r1 = train.loc[train[c] > 0, "Transported"].mean()
    corr_log = np.corrcoef(np.log1p(train[c].fillna(0)), train["Transported"].astype(int))[0, 1]
    rows.append({"col": c, "zero_rate%": round((train[c] == 0).mean() * 100, 1), "trans_when_0": round(r0, 4), "trans_when_>0": round(r1, 4), "log1p_corr": round(corr_log, 4)})
print(pd.DataFrame(rows).to_string(index=False))

print("\n[Age 分箱 vs Transported]")
train["AgeBin"] = pd.cut(train["Age"], bins=[-1, 12, 18, 25, 40, 60, 100])
print(train.groupby("AgeBin", observed=False)["Transported"].agg(["count", "mean"]).to_string())

print("\n[HomePlanet vs Transported]")
print(train.groupby("HomePlanet", dropna=False)["Transported"].agg(["count", "mean"]).to_string())

print("\n" + "=" * 64)
print("视角 D: Train vs Test 分布一致性简要体检")
print("=" * 64)
for c in ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]:
    tr_d = train[c].value_counts(normalize=True).round(3).to_dict()
    te_d = test[c].value_counts(normalize=True).round(3).to_dict()
    print(f"{c:11s} | train={tr_d} | test={te_d}")
