"""Feature engineering for Spaceship Titanic."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CAT_COLS = [
    "HomePlanet",
    "CryoSleep",
    "Destination",
    "VIP",
    "Deck",
    "Side",
    "CabinSector",
    "Solo",
    "HasExpenses",
    "AgeBin",
    "HomeDest",
    "DeckSide",
    "NoSpend",
]


def _split_cabin(s: pd.Series) -> pd.DataFrame:
    parts = s.fillna("Unknown/-1/Unknown").astype(str).str.split("/", expand=True)
    # some rows may not split cleanly
    while parts.shape[1] < 3:
        parts[parts.shape[1]] = "Unknown"
    parts = parts.iloc[:, :3]
    parts.columns = ["Deck", "CabinNum", "Side"]
    parts["CabinNum"] = pd.to_numeric(parts["CabinNum"], errors="coerce")
    return parts


def _impute(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Soft CryoSleep fill: prefer group consensus, then spend heuristic as last resort.
    # Hard-forcing every zero-spend row to CryoSleep=True hurt CV/LB (false cryos exist).
    cryo_counts = (
        out.dropna(subset=["CryoSleep"])
        .groupby(["Group", "CryoSleep"])
        .size()
        .reset_index(name="n")
        .sort_values(["Group", "n"], ascending=[True, False])
        .drop_duplicates("Group")
        .set_index("Group")["CryoSleep"]
    )
    out["CryoSleep"] = out["CryoSleep"].fillna(out["Group"].map(cryo_counts))
    spend_na_zero = out[SPEND_COLS].fillna(0).sum(axis=1) == 0
    out.loc[out["CryoSleep"].isna() & spend_na_zero, "CryoSleep"] = True
    out.loc[out["CryoSleep"].isna() & ~spend_na_zero, "CryoSleep"] = False

    cryo = out["CryoSleep"] == True  # noqa: E712
    for c in SPEND_COLS:
        out.loc[cryo & out[c].isna(), c] = 0.0

    # Fill HomePlanet / Destination / VIP / Cabin fields from same group (vectorized mode).
    for col in ["HomePlanet", "Destination", "VIP", "Deck", "Side"]:
        counts = (
            out.dropna(subset=[col])
            .groupby(["Group", col], sort=False)
            .size()
            .reset_index(name="n")
            .sort_values(["Group", "n"], ascending=[True, False])
            .drop_duplicates("Group")
            .set_index("Group")[col]
        )
        out[col] = out[col].fillna(out["Group"].map(counts))
        mode = out[col].mode(dropna=True)
        out[col] = out[col].fillna(mode.iloc[0] if len(mode) else "Unknown")

    # CabinNum from group median then global
    out["CabinNum"] = out["CabinNum"].fillna(
        out.groupby("Group")["CabinNum"].transform("median")
    )
    out["CabinNum"] = out["CabinNum"].fillna(out["CabinNum"].median())

    out["Age"] = out["Age"].fillna(out.groupby("HomePlanet")["Age"].transform("median"))
    out["Age"] = out["Age"].fillna(out["Age"].median())

    for c in SPEND_COLS:
        # median spend by HomePlanet + CryoSleep for remaining missing
        out[c] = out[c].fillna(
            out.groupby(["HomePlanet", "CryoSleep"])[c].transform("median")
        )
        out[c] = out[c].fillna(0.0)

    out["Deck"] = out["Deck"].fillna("Unknown")
    out["Side"] = out["Side"].fillna("Unknown")
    return out


def engineer(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Build model-ready frames. Returns X_train, X_test, y_train."""
    y = train["Transported"].astype(int)
    tr = train.drop(columns=["Transported"]).copy()
    te = test.copy()
    n_tr = len(tr)

    full = pd.concat([tr, te], axis=0, ignore_index=True)

    full["Group"] = full["PassengerId"].str.split("_").str[0]
    full["GroupNum"] = full["PassengerId"].str.split("_").str[1].astype(int)
    cabin = _split_cabin(full["Cabin"])
    full = pd.concat([full.drop(columns=["Cabin"]), cabin], axis=1)

    full["Surname"] = (
        full["Name"].fillna("Unknown Unknown").astype(str).str.split().str[-1]
    )

    # Optional missingness flags (FE65). Default OFF — FE52 blend holds best public 0.80780.
    if os.environ.get("SPACESHIP_MISS_FE", "0") == "1":
        for col in [
            "HomePlanet",
            "CryoSleep",
            "Destination",
            "Age",
            "VIP",
            "Cabin",
            "Name",
            *SPEND_COLS,
        ]:
            if col in full.columns:
                full[f"Miss_{col}"] = full[col].isna().astype(int)
        miss_cols = [c for c in full.columns if c.startswith("Miss_")]
        full["MissCount"] = full[miss_cols].sum(axis=1)
        full["MissSpendAny"] = (
            full[[f"Miss_{c}" for c in SPEND_COLS if f"Miss_{c}" in full.columns]].sum(axis=1) > 0
        ).astype(int)

    full = _impute(full)

    # Spending features
    full["TotalSpend"] = full[SPEND_COLS].sum(axis=1)
    full["HasExpenses"] = (full["TotalSpend"] > 0).astype(int)
    full["NoSpend"] = (full["TotalSpend"] == 0).astype(int)
    full["SpendStd"] = full[SPEND_COLS].std(axis=1).fillna(0.0)
    full["LuxurySpend"] = full["Spa"] + full["VRDeck"] + full["RoomService"]
    full["BasicSpend"] = full["FoodCourt"] + full["ShoppingMall"]
    full["LuxuryRatio"] = full["LuxurySpend"] / (full["TotalSpend"] + 1.0)
    full["SpendPerAge"] = full["TotalSpend"] / (full["Age"] + 1.0)
    for c in SPEND_COLS:
        full[f"Log{c}"] = np.log1p(full[c])
    full["LogTotalSpend"] = np.log1p(full["TotalSpend"])

    # Max spend category one-hot-ish index
    full["MaxSpendIdx"] = full[SPEND_COLS].to_numpy().argmax(axis=1)

    # Group / family stats (train+test counts — no target leakage)
    full["GroupSize"] = full.groupby("Group")["PassengerId"].transform("count")
    full["Solo"] = (full["GroupSize"] == 1).astype(int)
    full["FamilySize"] = full.groupby("Surname")["PassengerId"].transform("count")

    full["GroupSpendMean"] = full.groupby("Group")["TotalSpend"].transform("mean")
    full["GroupSpendMax"] = full.groupby("Group")["TotalSpend"].transform("max")
    full["GroupSpendSum"] = full.groupby("Group")["TotalSpend"].transform("sum")
    full["GroupAgeMean"] = full.groupby("Group")["Age"].transform("mean")
    full["GroupAgeStd"] = full.groupby("Group")["Age"].transform("std").fillna(0.0)
    cryo_f = full["CryoSleep"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)
    vip_f = full["VIP"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)
    full["GroupCryoMean"] = cryo_f.groupby(full["Group"]).transform("mean")
    full["GroupVIPMean"] = vip_f.groupby(full["Group"]).transform("mean")

    # Cabin sector binning
    full["CabinSector"] = pd.cut(
        full["CabinNum"],
        bins=[-1, 300, 600, 900, 1200, 1500, 10_000],
        labels=["s0", "s1", "s2", "s3", "s4", "s5"],
    ).astype(str)

    full["AgeBin"] = pd.cut(
        full["Age"],
        bins=[-1, 12, 18, 25, 35, 50, 65, 200],
        labels=["child", "teen", "yadult", "adult", "mid", "senior", "elder"],
    ).astype(str)

    full["HomeDest"] = full["HomePlanet"].astype(str) + "_" + full["Destination"].astype(str)
    full["DeckSide"] = full["Deck"].astype(str) + "_" + full["Side"].astype(str)

    # Extra non-leaky structure: spend shares + cabin/group alignment
    for c in SPEND_COLS:
        full[f"{c}Share"] = full[c] / (full["TotalSpend"] + 1.0)
    deck_max = full.groupby("Deck")["CabinNum"].transform("max").clip(lower=0)
    full["CabinNumRel"] = full["CabinNum"] / (deck_max + 1.0)
    full["CabinNumRel"] = full["CabinNumRel"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # Fast group-deck mode via value counts (avoid slow Python mode lambda)
    deck_counts = full.groupby(["Group", "Deck"]).size().reset_index(name="n")
    deck_counts = deck_counts.sort_values(["Group", "n"], ascending=[True, False])
    deck_mode_map = deck_counts.drop_duplicates("Group").set_index("Group")["Deck"]
    full["SameDeckGroup"] = (full["Deck"].to_numpy() == full["Group"].map(deck_mode_map).to_numpy()).astype(int)
    full["GroupUniqueDecks"] = full.groupby("Group")["Deck"].transform("nunique")
    full["CryoXNoSpend"] = ((full["CryoSleep"] == True) & (full["TotalSpend"] == 0)).astype(int)  # noqa: E712

    for col in ["CryoSleep", "VIP"]:
        full[col] = (
            full[col]
            .map({True: 1, False: 0, "True": 1, "False": 0})
            .fillna(0)
            .astype(int)
        )

    # Keep CabinNum as numeric signal; Group/Surname used only for aggregates
    drop_cols = ["PassengerId", "Name", "Group", "Surname"]
    feats = full.drop(columns=[c for c in drop_cols if c in full.columns])

    for c in CAT_COLS:
        if c in feats.columns:
            feats[c] = feats[c].astype(object).where(feats[c].notna(), "Unknown").astype(str)
            feats[c] = feats[c].replace({"nan": "Unknown", "None": "Unknown", "<NA>": "Unknown"})

    num_cols = feats.select_dtypes(include=[np.number]).columns
    feats[num_cols] = feats[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    X_tr = feats.iloc[:n_tr].reset_index(drop=True)
    X_te = feats.iloc[n_tr:].reset_index(drop=True)
    return X_tr, X_te, y
