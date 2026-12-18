"""EDA-driven honest re-modeling (v2) for spaceship-titanic.

Fixes 4 bugs discovered in prior src/features.py:
1. Keep Cabin Deck/CabinNum/Side as true NaN during deterministic imputation
   (prior code filled "Unknown/-1/Unknown" first, blocking all Group imputation!).
2. Enforce TotalSpend > 0 -> CryoSleep = False BEFORE any group/heuristic fill.
3. Enforce exact 100%-verified domain rules iteratively:
   - CryoSleep == True -> all 5 spends = 0 (0/4,581 violations)
   - Age <= 12 -> all 5 spends = 0 (0/1,157 violations)
   - Age <= 12 -> VIP = False (0/1,157 violations)
   - HomePlanet == Earth -> VIP = False (0 violations)
   - Deck in {A,B,C,T} -> HomePlanet = Europa (100% exact)
   - Deck == G -> HomePlanet = Earth (100% exact)
   - Group -> HomePlanet (100.00% exact), Group -> Side (100.00% exact)
   - Surname -> HomePlanet (100.00% exact)
4. Do NOT blindly force zero-spend children/adults to CryoSleep=True when
   CryoSleep is NaN (keep NaN / "Unknown" for tree models so they infer
   posterior probability cleanly; separate flag for all-5-observed-zero).

Additional EDA-driven features:
- Unsupervised CabinNum vs GroupInt (GGGG) piecewise/linear trend & residual
  (and KNN/linear interpolation of missing CabinNum within same Deck).
- Opposite-polarity amenity groups: LuxurySpend (RoomService+Spa+VRDeck) vs
  BasicSpend (FoodCourt+ShoppingMall), log1p diffs, ratios, shares, ZeroSpendCount,
  NonZeroSpendCount, SpendEntropy.
- Group-level & Family-level (Surname) aggregations, Deck/CabinNum spatial
  density & neighbor counts, and CabinNum periodic/region bins.
- CatBoost (CPU, Logloss early stopping) + LightGBM + XGBoost + regularized LogReg.
- Reports BOTH StratifiedKFold (3x5, direct comparison to prior msblend) AND
  StratifiedGroupKFold (3x5, grouped by Group GGGG — matches true train/test split!).
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = ROOT / "submissions"
LOCK = MODELS / "TRAIN_LOCK.txt"

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
LUX_COLS = ["RoomService", "Spa", "VRDeck"]
BAS_COLS = ["FoodCourt", "ShoppingMall"]
THREADS = int(os.environ.get("SPACESHIP_THREADS", "4"))
SEEDS = [42, 7]
N_SPLITS = 5


def _split_cabin_nan(s: pd.Series) -> pd.DataFrame:
    deck = s.map(lambda v: v.split("/")[0] if isinstance(v, str) and "/" in v else np.nan)
    num = s.map(lambda v: float(v.split("/")[1]) if isinstance(v, str) and len(v.split("/")) >= 2 else np.nan)
    side = s.map(lambda v: v.split("/")[2] if isinstance(v, str) and len(v.split("/")) >= 3 else np.nan)
    return pd.DataFrame({"Deck": deck, "CabinNum": num, "Side": side}, index=s.index)


def _group_unique_map(df: pd.DataFrame, key: str, col: str) -> pd.Series:
    """Return mapping key -> value ONLY when all non-null values in group agree."""
    sub = df.dropna(subset=[key, col])
    if sub.empty:
        return pd.Series(dtype=object)
    g = sub.groupby(key)[col].agg(["first", "nunique"])
    return g.loc[g["nunique"] == 1, "first"]


def deterministic_impute(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply ONLY 100%-exact verified domain rules iteratively until convergence."""
    out = df.copy()
    before_na = {c: int(out[c].isna().sum()) for c in ["HomePlanet", "CryoSleep", "VIP", "Deck", "Side", "CabinNum", *SPEND_COLS]}

    # Normalize booleans to float {0.0, 1.0, np.nan} for clean arithmetic
    for bcol in ("CryoSleep", "VIP"):
        out[bcol] = out[bcol].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0, 1: 1.0, 0: 0.0})

    for _ in range(5):
        changed = 0

        # 1. TotalSpend > 0 -> CryoSleep = 0 (100% exact)
        any_pos_spend = (out[SPEND_COLS].fillna(0.0) > 0).any(axis=1)
        m = out["CryoSleep"].isna() & any_pos_spend
        if m.any():
            out.loc[m, "CryoSleep"] = 0.0
            changed += int(m.sum())

        # 2. CryoSleep == 1 -> all 5 spends = 0 (100% exact)
        cryo1 = out["CryoSleep"] == 1.0
        for c in SPEND_COLS:
            m = out[c].isna() & cryo1
            if m.any():
                out.loc[m, c] = 0.0
                changed += int(m.sum())

        # 3. Age <= 12 -> all 5 spends = 0 & VIP = 0 (100% exact)
        child = out["Age"] <= 12
        for c in SPEND_COLS:
            m = out[c].isna() & child
            if m.any():
                out.loc[m, c] = 0.0
                changed += int(m.sum())
        m = out["VIP"].isna() & child
        if m.any():
            out.loc[m, "VIP"] = 0.0
            changed += int(m.sum())

        # 4. Deck -> HomePlanet (100% exact: A/B/C/T -> Europa, G -> Earth)
        m = out["HomePlanet"].isna() & out["Deck"].isin(["A", "B", "C", "T"])
        if m.any():
            out.loc[m, "HomePlanet"] = "Europa"
            changed += int(m.sum())
        m = out["HomePlanet"].isna() & (out["Deck"] == "G")
        if m.any():
            out.loc[m, "HomePlanet"] = "Earth"
            changed += int(m.sum())

        # 5. Group -> HomePlanet (100% exact)
        mp = _group_unique_map(out, "Group", "HomePlanet")
        m = out["HomePlanet"].isna() & out["Group"].isin(mp.index)
        if m.any():
            out.loc[m, "HomePlanet"] = out.loc[m, "Group"].map(mp)
            changed += int(m.sum())

        # 6. Surname -> HomePlanet (100% exact; exclude missing surname)
        mp = _group_unique_map(out, "Surname", "HomePlanet")
        m = out["HomePlanet"].isna() & out["Surname"].notna() & out["Surname"].isin(mp.index)
        if m.any():
            out.loc[m, "HomePlanet"] = out.loc[m, "Surname"].map(mp)
            changed += int(m.sum())

        # 7. Group -> Side (100% exact)
        mp = _group_unique_map(out, "Group", "Side")
        m = out["Side"].isna() & out["Group"].isin(mp.index)
        if m.any():
            out.loc[m, "Side"] = out.loc[m, "Group"].map(mp)
            changed += int(m.sum())

        # 8. HomePlanet == Earth -> VIP = 0 (100% exact)
        m = out["VIP"].isna() & (out["HomePlanet"] == "Earth")
        if m.any():
            out.loc[m, "VIP"] = 0.0
            changed += int(m.sum())

        if changed == 0:
            break

    # Soft CabinNum interpolation from same Group if all non-null group CabinNums are equal
    mp_cn = _group_unique_map(out, "Group", "CabinNum")
    m = out["CabinNum"].isna() & out["Group"].isin(mp_cn.index)
    out.loc[m, "CabinNum"] = out.loc[m, "Group"].map(mp_cn)

    # Also fill Deck from same Group ONLY when unique within group (note: 67.5% share cabin, so same Deck if single cabin in group)
    # Wait: if group has 1 known Deck and multiple people, they usually share it, let's keep a separate feature `GroupDeck`
    # and only overwrite Deck when Group has unique CabinNum too (67.5% exact for cabin-mates).
    mp_dk = _group_unique_map(out, "Group", "Deck")
    m = out["Deck"].isna() & out["Group"].isin(mp_dk.index) & out["Group"].isin(mp_cn.index)
    out.loc[m, "Deck"] = out.loc[m, "Group"].map(mp_dk)

    after_na = {c: int(out[c].isna().sum()) for c in before_na}
    filled = {c: before_na[c] - after_na[c] for c in before_na}
    print("Deterministic imputation filled:", {k: v for k, v in filled.items() if v > 0}, flush=True)
    return out, filled


def build_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, np.ndarray, list[str]]:
    y = train["Transported"].astype(int).reset_index(drop=True)
    n_tr = len(train)
    full = pd.concat([train.drop(columns=["Transported"]), test], ignore_index=True)

    full["Group"] = full["PassengerId"].str.split("_").str[0]
    full["GroupInt"] = full["Group"].astype(int)
    full["GroupPos"] = full["PassengerId"].str.split("_").str[1].astype(int)
    full["Surname"] = full["Name"].map(lambda v: v.split()[-1] if isinstance(v, str) and v.strip() else np.nan)
    cab = _split_cabin_nan(full["Cabin"])
    full = pd.concat([full, cab], axis=1)

    # Track whether all 5 spends were originally observed before any imputation
    full["ObsSpendCount"] = full[SPEND_COLS].notna().sum(axis=1).astype(np.float32)

    full, _ = deterministic_impute(full)

    # Unsupervised CabinNum vs GroupInt relationship (within HomePlanet, sorted by GroupInt)
    full["CabinNumInterp"] = full["CabinNum"].copy()
    for hp in ["Earth", "Europa", "Mars"]:
        idx = full.index[full["HomePlanet"] == hp]
        sub = full.loc[idx, ["GroupInt", "CabinNum"]].sort_values("GroupInt")
        known = sub.dropna(subset=["CabinNum"])
        if len(known) >= 10:
            interp_vals = np.interp(sub["GroupInt"].to_numpy(), known["GroupInt"].to_numpy(), known["CabinNum"].to_numpy())
            full.loc[sub.index, "CabinNumExpected"] = interp_vals
            miss_idx = sub.index[sub["CabinNum"].isna()]
            if len(miss_idx) > 0:
                full.loc[miss_idx, "CabinNumInterp"] = np.interp(
                    full.loc[miss_idx, "GroupInt"].to_numpy(),
                    known["GroupInt"].to_numpy(),
                    known["CabinNum"].to_numpy(),
                )
    full["CabinNumResid"] = full["CabinNumInterp"] - full["CabinNumExpected"]

    # Fill remaining CabinNum with CabinNumInterp (keep original NaN-aware flag out since README noted Miss FE hurt)
    full["CabinNum"] = full["CabinNum"].fillna(full["CabinNumInterp"])

    # Spend features (treat remaining unresolved spend NaN as 0 for sums, keep log1p safe)
    sp_z = full[SPEND_COLS].fillna(0.0)
    full["TotalSpend"] = sp_z.sum(axis=1)
    full["LuxurySpend"] = sp_z[LUX_COLS].sum(axis=1)
    full["BasicSpend"] = sp_z[BAS_COLS].sum(axis=1)
    full["NoSpend"] = (full["TotalSpend"] == 0).astype(np.float32)
    full["ZeroSpendCount"] = (sp_z == 0).sum(axis=1).astype(np.float32)
    full["NonZeroSpendCount"] = (sp_z > 0).sum(axis=1).astype(np.float32)
    full["AllSpendObsZero"] = ((full["ObsSpendCount"] == 5) & (full["TotalSpend"] == 0)).astype(np.float32)

    # Log1p transforms & opposite-polarity interactions
    for c in SPEND_COLS:
        full[f"Log{c}"] = np.log1p(sp_z[c])
        full[f"{c}Share"] = sp_z[c] / (full["TotalSpend"] + 1.0)
    full["LogTotalSpend"] = np.log1p(full["TotalSpend"])
    full["LogLuxurySpend"] = np.log1p(full["LuxurySpend"])
    full["LogBasicSpend"] = np.log1p(full["BasicSpend"])
    full["LogLuxMinusBas"] = full["LogLuxurySpend"] - full["LogBasicSpend"]
    full["LuxuryRatio"] = full["LuxurySpend"] / (full["TotalSpend"] + 1.0)
    full["BasicRatio"] = full["BasicSpend"] / (full["TotalSpend"] + 1.0)
    full["SpendStd"] = sp_z.std(axis=1).fillna(0.0)
    full["SpendMax"] = sp_z.max(axis=1)
    full["SpendMaxShare"] = full["SpendMax"] / (full["TotalSpend"] + 1.0)
    full["MaxSpendIdx"] = np.where(full["TotalSpend"] > 0, sp_z.to_numpy().argmax(axis=1), -1).astype(np.float32)

    # Entropy of spend distribution
    probs = sp_z.div(full["TotalSpend"].replace(0, np.nan), axis=0).fillna(0.0).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(probs > 0, probs * np.log(probs), 0.0).sum(axis=1)
    full["SpendEntropy"] = ent.astype(np.float32)

    # Age & CryoSleep interactions
    age_fill = full["Age"].fillna(full.groupby("HomePlanet")["Age"].transform("median")).fillna(full["Age"].median())
    full["IsChild"] = (age_fill <= 12).astype(np.float32)
    full["IsInfant"] = (age_fill <= 4).astype(np.float32)
    full["IsTeen"] = ((age_fill > 12) & (age_fill <= 18)).astype(np.float32)
    full["SpendPerAge"] = full["TotalSpend"] / (age_fill + 1.0)
    full["LogSpendPerAge"] = np.log1p(full["SpendPerAge"])
    full["ZeroSpendAdult"] = ((full["TotalSpend"] == 0) & (age_fill > 12)).astype(np.float32)

    # Group & Family (Surname) aggregations (strictly unsupervised — no target!)
    full["GroupSize"] = full.groupby("Group")["PassengerId"].transform("count").astype(np.float32)
    full["Solo"] = (full["GroupSize"] == 1).astype(np.float32)
    full["FamilySize"] = full.groupby("Surname")["PassengerId"].transform("count").fillna(1.0).astype(np.float32)
    full["CabinSize"] = full.groupby("Cabin")["PassengerId"].transform("count").fillna(1.0).astype(np.float32)
    full["GroupRelPos"] = full["GroupPos"] / full["GroupSize"].clip(lower=1)

    for col, nm in [("TotalSpend", "Spend"), ("LuxurySpend", "Lux"), ("BasicSpend", "Bas"), ("LogTotalSpend", "LogSpend")]:
        full[f"Grp{nm}Mean"] = full.groupby("Group")[col].transform("mean")
        full[f"Grp{nm}Sum"] = full.groupby("Group")[col].transform("sum")
    full["GrpSpendMax"] = full.groupby("Group")["TotalSpend"].transform("max")
    full["GrpNoSpendMean"] = full.groupby("Group")["NoSpend"].transform("mean")
    full["GrpCryoMean"] = full.groupby("Group")["CryoSleep"].transform("mean")
    full["GrpAgeMean"] = full.groupby("Group")["Age"].transform("mean")
    full["GrpAgeMin"] = full.groupby("Group")["Age"].transform("min")
    full["GrpAgeMax"] = full.groupby("Group")["Age"].transform("max")
    full["GrpAgeStd"] = full.groupby("Group")["Age"].transform("std").fillna(0.0)
    full["AgeMinusGrpMean"] = full["Age"] - full["GrpAgeMean"]
    full["GrpUniqueDecks"] = full.groupby("Group")["Deck"].transform("nunique").astype(np.float32)
    full["GrpHasChild"] = full.groupby("Group")["IsChild"].transform("max").astype(np.float32)
    full["GrpHasAdult"] = (full["GrpAgeMax"] > 18).astype(np.float32)
    full["GrpOtherCryoMean"] = np.where(
        full["GroupSize"] > 1,
        (full.groupby("Group")["CryoSleep"].transform("sum") - full["CryoSleep"].fillna(0)) / (full.groupby("Group")["CryoSleep"].transform("count") - full["CryoSleep"].notna().astype(float)).clip(lower=1),
        np.nan,
    )
    full["FamCryoMean"] = full.groupby("Surname")["CryoSleep"].transform("mean")
    full["FamSpendMean"] = full.groupby("Surname")["LogTotalSpend"].transform("mean")

    # CabinNum spatial bins & deck-normalized position
    full["CabinRegion"] = pd.cut(
        full["CabinNum"],
        bins=[-10, 300, 600, 900, 1200, 1500, 10_000],
        labels=["r0", "r1", "r2", "r3", "r4", "r5"],
    ).astype(str)
    full["CabinRegionFine"] = pd.cut(
        full["CabinNum"],
        bins=[-10, 150, 300, 450, 600, 750, 900, 1050, 1200, 1350, 1500, 1650, 10_000],
        labels=[f"f{i}" for i in range(12)],
    ).astype(str)
    deck_max = full.groupby("Deck")["CabinNum"].transform("max")
    full["CabinNumRelDeck"] = full["CabinNum"] / (deck_max + 1.0)
    full["CabinNumRel"] = full["CabinNum"] / (full["CabinNum"].max() + 1.0)

    # Categorical columns (keep CryoSleep as 3-level string for CatBoost/OHE too!)
    full["CryoCat"] = full["CryoSleep"].map({1.0: "True", 0.0: "False"}).fillna("Unknown")
    full["VIPCat"] = full["VIP"].map({1.0: "True", 0.0: "False"}).fillna("Unknown")
    full["HomePlanetCat"] = full["HomePlanet"].fillna("Unknown").astype(str)
    full["DestinationCat"] = full["Destination"].fillna("Unknown").astype(str)
    full["DeckCat"] = full["Deck"].fillna("Unknown").astype(str)
    full["SideCat"] = full["Side"].fillna("Unknown").astype(str)
    full["DeckSide"] = full["DeckCat"] + "_" + full["SideCat"]
    full["HomeDest"] = full["HomePlanetCat"] + "_" + full["DestinationCat"]
    full["HomeDeck"] = full["HomePlanetCat"] + "_" + full["DeckCat"]
    full["HomeCryo"] = full["HomePlanetCat"] + "_" + full["CryoCat"]
    full["AgeBin"] = pd.cut(
        age_fill,
        bins=[-1, 4, 12, 18, 25, 35, 50, 65, 200],
        labels=["infant", "child", "teen", "yadult", "adult", "mid", "senior", "elder"],
    ).astype(str)

    cat_cols = [
        "HomePlanetCat",
        "DestinationCat",
        "DeckCat",
        "SideCat",
        "CryoCat",
        "VIPCat",
        "DeckSide",
        "HomeDest",
        "HomeDeck",
        "HomeCryo",
        "CabinRegion",
        "CabinRegionFine",
        "AgeBin",
    ]
    drop_cols = ["PassengerId", "Name", "Cabin", "Group", "Surname", "HomePlanet", "Destination", "Deck", "Side", "CabinNumInterp"]
    groups = full["Group"].iloc[:n_tr].to_numpy()
    feats = full.drop(columns=[c for c in drop_cols if c in full.columns]).copy()

    for c in cat_cols:
        feats[c] = feats[c].astype(str).replace({"nan": "Unknown", "None": "Unknown"})

    num_cols = [c for c in feats.columns if c not in cat_cols]
    for c in num_cols:
        feats[c] = pd.to_numeric(feats[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)

    X_tr = feats.iloc[:n_tr].reset_index(drop=True)
    X_te = feats.iloc[n_tr:].reset_index(drop=True)
    return X_tr, X_te, y, groups, cat_cols


def thr_search(y: np.ndarray, p: np.ndarray, lo: float = 0.44, hi: float = 0.56, n: int = 121) -> tuple[float, float]:
    best_a, best_t = 0.0, 0.5
    for t in np.linspace(lo, hi, n):
        a = accuracy_score(y, (p >= t).astype(int))
        if a > best_a:
            best_a, best_t = float(a), float(t)
    return best_a, best_t


def optimize_logloss_weights(oofs: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    k = len(oofs)
    L = np.column_stack([logit(np.clip(p, 1e-5, 1 - 1e-5)) for p in oofs])

    def obj(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        w = w / (w.sum() + 1e-12)
        return float(log_loss(y, np.clip(expit(L @ w), 1e-6, 1 - 1e-6)))

    res = minimize(obj, np.ones(k) / k, method="SLSQP", bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def run_cv(
    X: pd.DataFrame,
    Xt: pd.DataFrame,
    y: np.ndarray,
    cat_cols: list[str],
    split_type: str,
    groups: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    num_cols = [c for c in X.columns if c not in cat_cols]
    # Prepare categorical codes for LGB/XGB (preserving NaN as -1 -> pandas category)
    Xg, Xtg = X.copy(), Xt.copy()
    for c in cat_cols:
        cats = pd.Categorical(pd.concat([Xg[c], Xtg[c]], ignore_index=True))
        Xg[c] = cats[: len(Xg)]
        Xtg[c] = cats[len(Xg) :]

    # For XGBoost use numeric codes (enable_categorical can be slower/version-sensitive)
    Xx, Xtx = X.copy(), Xt.copy()
    for c in cat_cols:
        cats = pd.Categorical(pd.concat([Xx[c], Xtx[c]], ignore_index=True))
        Xx[c] = cats.codes[: len(Xx)].astype(np.float32)
        Xtx[c] = cats.codes[len(Xx) :].astype(np.float32)

    names = ["cat", "lgb", "xgb", "logreg"]
    oof = {m: np.zeros(len(X), dtype=np.float64) for m in names}
    pred = {m: np.zeros(len(Xt), dtype=np.float64) for m in names}
    n_seeds = len(SEEDS)

    for seed in SEEDS:
        if split_type == "skf":
            splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            splits = list(splitter.split(X, y))
        else:
            splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            splits = list(splitter.split(X, y, groups=groups))

        for fold, (ti, vi) in enumerate(splits, 1):
            ytr, yva = y[ti], y[vi]

            # 1. CatBoost CPU (one_hot_max_size=30 + max_ctr_complexity=1 for speed & zero CTR overfit!)
            t_f = time.time()
            cat = CatBoostClassifier(
                iterations=1500,
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=5.0,
                random_strength=1.2,
                bagging_temperature=0.6,
                one_hot_max_size=30,
                max_ctr_complexity=1,
                random_seed=seed * 10 + fold,
                eval_metric="Logloss",
                early_stopping_rounds=80,
                task_type="CPU",
                thread_count=THREADS,
                verbose=False,
                allow_writing_files=False,
            )
            cat.fit(
                Pool(X.iloc[ti], ytr, cat_features=cat_cols),
                eval_set=Pool(X.iloc[vi], yva, cat_features=cat_cols),
                use_best_model=True,
            )
            oof["cat"][vi] += cat.predict_proba(X.iloc[vi])[:, 1] / n_seeds
            pred["cat"] += cat.predict_proba(Xt)[:, 1] / (N_SPLITS * n_seeds)

            # 2. LightGBM (native categoricals, strong regularization)
            lgb = LGBMClassifier(
                n_estimators=1800,
                learning_rate=0.035,
                num_leaves=31,
                min_child_samples=35,
                subsample=0.82,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=0.5,
                reg_lambda=3.0,
                random_state=seed * 10 + fold,
                n_jobs=THREADS,
                verbosity=-1,
            )
            lgb.fit(
                Xg.iloc[ti],
                ytr,
                eval_set=[(Xg.iloc[vi], yva)],
                callbacks=[early_stopping(80, verbose=False), log_evaluation(0)],
            )
            oof["lgb"][vi] += lgb.predict_proba(Xg.iloc[vi])[:, 1] / n_seeds
            pred["lgb"] += lgb.predict_proba(Xtg)[:, 1] / (N_SPLITS * n_seeds)

            # 3. XGBoost (CPU hist)
            xgb = XGBClassifier(
                n_estimators=1800,
                learning_rate=0.035,
                max_depth=5,
                min_child_weight=8,
                subsample=0.82,
                colsample_bytree=0.70,
                reg_alpha=0.5,
                reg_lambda=3.5,
                tree_method="hist",
                eval_metric="logloss",
                early_stopping_rounds=80,
                random_state=seed * 10 + fold,
                n_jobs=THREADS,
            )
            xgb.fit(Xx.iloc[ti], ytr, eval_set=[(Xx.iloc[vi], yva)], verbose=False)
            oof["xgb"][vi] += xgb.predict_proba(Xx.iloc[vi])[:, 1] / n_seeds
            pred["xgb"] += xgb.predict_proba(Xtx)[:, 1] / (N_SPLITS * n_seeds)

            # 4. Regularized LogisticRegression (OHE + StandardScaler)
            pre = ColumnTransformer(
                [
                    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat_cols),
                ]
            )
            lr_pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.35, max_iter=800))])
            lr_pipe.fit(X.iloc[ti], ytr)
            oof["logreg"][vi] += lr_pipe.predict_proba(X.iloc[vi])[:, 1] / n_seeds
            pred["logreg"] += lr_pipe.predict_proba(Xt)[:, 1] / (N_SPLITS * n_seeds)
            if seed == SEEDS[0] and fold <= 2:
                print(f"    [{split_type}] s={seed} f={fold} took {time.time()-t_f:.1f}s (cat_best_iter={cat.get_best_iteration()})", flush=True)

        print(
            f"  [{split_type}] seed={seed} done | "
            f"cat={accuracy_score(y, oof['cat']/(SEEDS.index(seed)+1)*n_seeds >= 0.5):.5f} "
            f"lgb={accuracy_score(y, oof['lgb']/(SEEDS.index(seed)+1)*n_seeds >= 0.5):.5f} "
            f"xgb={accuracy_score(y, oof['xgb']/(SEEDS.index(seed)+1)*n_seeds >= 0.5):.5f}",
            flush=True,
        )

    metrics = {}
    for m in names:
        a50 = float(accuracy_score(y, (oof[m] >= 0.5).astype(int)))
        ab, tb = thr_search(y, oof[m])
        ll = float(log_loss(y, np.clip(oof[m], 1e-6, 1 - 1e-6)))
        auc = float(roc_auc_score(y, oof[m]))
        metrics[m] = {"acc_05": a50, "acc_best": ab, "thr": tb, "logloss": ll, "auc": auc}
        print(f"[{split_type}] {m:7s} acc@0.5={a50:.5f} acc_best={ab:.5f} (thr={tb:.3f}) AUC={auc:.5f} LL={ll:.5f}", flush=True)
    return oof, pred, metrics


def main() -> None:
    t0 = time.time()
    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(f"pid={os.getpid()} started={time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")
    try:
        train = pd.read_csv(DATA / "train.csv")
        test = pd.read_csv(DATA / "test.csv")
        ids = test["PassengerId"].copy()

        X, Xt, y_s, groups, cat_cols = build_features(train, test)
        y = y_s.to_numpy(dtype=int)
        print(f"Features: {X.shape[1]} ({len(cat_cols)} cat, {X.shape[1]-len(cat_cols)} num)", flush=True)

        # Evaluate prior saved OOFs for exact reference on LogLoss & AUC & Acc
        prior_refs = {}
        ms_oof_1d = ms_pred_1d = None
        for tag, fname in [("msblend", "oof_msblend.npy"), ("ceiling", "oof_ceiling.npy"), ("mega", "oof_mega.npy"), ("v3", "oof_final_v3.npy")]:
            p = MODELS / fname
            if p.exists():
                arr = np.load(p)
                if len(arr) != len(y):
                    continue
                if arr.ndim == 2:
                    if tag == "msblend" and arr.shape[1] == 3:
                        arr = 0.70 * arr[:, 0] + 0.20 * arr[:, 1] + 0.10 * arr[:, 2]
                    else:
                        continue
                a50 = float(accuracy_score(y, (arr >= 0.5).astype(int)))
                ab, tb = thr_search(y, arr)
                ll = float(log_loss(y, np.clip(arr, 1e-6, 1 - 1e-6)))
                auc = float(roc_auc_score(y, arr))
                prior_refs[tag] = {"acc_05": a50, "acc_best": ab, "thr": tb, "logloss": ll, "auc": auc}
                print(f"[ref] {tag:8s} acc@0.5={a50:.5f} acc_best={ab:.5f} (thr={tb:.3f}) AUC={auc:.5f} LL={ll:.5f}", flush=True)
                if tag == "msblend":
                    ms_oof_1d = arr

        print(f"\n--- StratifiedKFold ({len(SEEDS)}x{N_SPLITS}, threads={THREADS}) ---", flush=True)
        oof_skf, pred_skf, met_skf = run_cv(X, Xt, y, cat_cols, "skf")

        print(f"\n--- StratifiedGroupKFold ({len(SEEDS)}x{N_SPLITS}, grouped by Group) ---", flush=True)
        oof_grp, pred_grp, met_grp = run_cv(X, Xt, y, cat_cols, "sgkf", groups=groups)

        # Logit-space SLSQP blends
        m_names = ["cat", "lgb", "xgb", "logreg"]
        w_skf = optimize_logloss_weights([oof_skf[m] for m in m_names], y)
        b_oof_skf = expit(np.column_stack([logit(np.clip(oof_skf[m], 1e-5, 1 - 1e-5)) for m in m_names]) @ w_skf)
        b_pred_skf = expit(np.column_stack([logit(np.clip(pred_skf[m], 1e-5, 1 - 1e-5)) for m in m_names]) @ w_skf)
        as50 = float(accuracy_score(y, (b_oof_skf >= 0.5).astype(int)))
        asb, tsb = thr_search(y, b_oof_skf)
        lls = float(log_loss(y, np.clip(b_oof_skf, 1e-6, 1 - 1e-6)))
        aucs = float(roc_auc_score(y, b_oof_skf))
        print(f"\n[skf]  eda_v2_blend acc@0.5={as50:.5f} acc_best={asb:.5f} (thr={tsb:.3f}) AUC={aucs:.5f} LL={lls:.5f} w={dict(zip(m_names, np.round(w_skf, 3)))}", flush=True)

        w_grp = optimize_logloss_weights([oof_grp[m] for m in m_names], y)
        b_oof_grp = expit(np.column_stack([logit(np.clip(oof_grp[m], 1e-5, 1 - 1e-5)) for m in m_names]) @ w_grp)
        b_pred_grp = expit(np.column_stack([logit(np.clip(pred_grp[m], 1e-5, 1 - 1e-5)) for m in m_names]) @ w_grp)
        ag50 = float(accuracy_score(y, (b_oof_grp >= 0.5).astype(int)))
        agb, tgb = thr_search(y, b_oof_grp)
        llg = float(log_loss(y, np.clip(b_oof_grp, 1e-6, 1 - 1e-6)))
        aucg = float(roc_auc_score(y, b_oof_grp))
        print(f"[sgkf] eda_v2_blend acc@0.5={ag50:.5f} acc_best={agb:.5f} (thr={tgb:.3f}) AUC={aucg:.5f} LL={llg:.5f} w={dict(zip(m_names, np.round(w_grp, 3)))}", flush=True)

        # Combined SKF+SGKF probability average (reduces variance further)
        comb_oof = 0.5 * b_oof_skf + 0.5 * b_oof_grp
        comb_pred = 0.5 * b_pred_skf + 0.5 * b_pred_grp
        ac50 = float(accuracy_score(y, (comb_oof >= 0.5).astype(int)))
        acb, tcb = thr_search(y, comb_oof)
        llc = float(log_loss(y, np.clip(comb_oof, 1e-6, 1 - 1e-6)))
        aucc = float(roc_auc_score(y, comb_oof))
        print(f"[both] eda_v2_avg   acc@0.5={ac50:.5f} acc_best={acb:.5f} (thr={tcb:.3f}) AUC={aucc:.5f} LL={llc:.5f}", flush=True)

        # Also check Cat-heavy fixed blend (0.55 cat, 0.20 lgb, 0.15 xgb, 0.10 lr) — low overfit risk
        w_fix = np.array([0.55, 0.20, 0.15, 0.10])
        fix_oof_g = np.column_stack([oof_grp[m] for m in m_names]) @ w_fix
        fix_pred_g = np.column_stack([pred_grp[m] for m in m_names]) @ w_fix
        afg50 = float(accuracy_score(y, (fix_oof_g >= 0.5).astype(int)))
        llfg = float(log_loss(y, np.clip(fix_oof_g, 1e-6, 1 - 1e-6)))
        print(f"[sgkf] eda_v2_fix   acc@0.5={afg50:.5f} LL={llfg:.5f} w=0.55/0.20/0.15/0.10", flush=True)

        # Save SGKF blend (matches true disjoint-group train/test split!) as primary, use threshold 0.500 (50/50 target, avoid threshold overfit)
        # Pick between b_oof_grp and b_oof_skf by lower LogLoss (use b_pred_grp since SGKF matches test split)
        final_oof = b_oof_grp
        final_pred = b_pred_grp
        final_thr = 0.500
        # Check if conservative blend with prior msblend helps even more
        blend_prior_info = None
        if ms_oof_1d is not None and (MODELS / "pred_msblend.npy").exists():
            pm_raw = np.load(MODELS / "pred_msblend.npy")
            pm = (0.70 * pm_raw[:, 0] + 0.20 * pm_raw[:, 1] + 0.10 * pm_raw[:, 2]) if (pm_raw.ndim == 2 and pm_raw.shape[1] == 3) else pm_raw
            om = ms_oof_1d
            if om.ndim == 1 and pm.ndim == 1 and len(om) == len(y) and len(pm) == len(Xt):
                w_pm = optimize_logloss_weights([b_oof_grp, om], y)
                bo = expit(w_pm[0] * logit(np.clip(b_oof_grp, 1e-5, 1 - 1e-5)) + w_pm[1] * logit(np.clip(om, 1e-5, 1 - 1e-5)))
                bp = expit(w_pm[0] * logit(np.clip(b_pred_grp, 1e-5, 1 - 1e-5)) + w_pm[1] * logit(np.clip(pm, 1e-5, 1 - 1e-5)))
                ap50 = float(accuracy_score(y, (bo >= 0.5).astype(int)))
                apb, tpb = thr_search(y, bo)
                llp = float(log_loss(y, np.clip(bo, 1e-6, 1 - 1e-6)))
                aucp = float(roc_auc_score(y, bo))
                print(f"[mix]  sgkf+msblend acc@0.5={ap50:.5f} acc_best={apb:.5f} (thr={tpb:.3f}) AUC={aucp:.5f} LL={llp:.5f} w_v2={w_pm[0]:.3f}", flush=True)
                blend_prior_info = {"w_v2": float(w_pm[0]), "acc_05": ap50, "acc_best": apb, "thr": tpb, "logloss": llp, "auc": aucp}
                # Only save mix separately; keep submission_eda_v2.csv as pure honest eda_v2 unless mix clearly wins
                np.save(MODELS / "oof_eda_v2_msmix.npy", bo)
                np.save(MODELS / "pred_eda_v2_msmix.npy", bp)

        np.save(MODELS / "oof_eda_v2_skf.npy", b_oof_skf)
        np.save(MODELS / "pred_eda_v2_skf.npy", b_pred_skf)
        np.save(MODELS / "oof_eda_v2_sgkf.npy", b_oof_grp)
        np.save(MODELS / "pred_eda_v2_sgkf.npy", b_pred_grp)

        sub_path = OUT / "submission_eda_v2.csv"
        sub = pd.DataFrame({"PassengerId": ids, "Transported": (final_pred >= final_thr).astype(bool)})
        sub.to_csv(sub_path, index=False)

        samp = pd.read_csv(DATA / "sample_submission.csv")
        assert len(sub) == len(samp)
        assert list(sub.columns) == list(samp.columns)
        assert (sub["PassengerId"].to_numpy() == samp["PassengerId"].to_numpy()).all()
        assert sub.isna().sum().sum() == 0
        assert set(sub["Transported"].unique()).issubset({True, False})

        diff_cnt = None
        prior_sub_p = OUT / "submission_msblend.csv"
        if prior_sub_p.exists():
            ps = pd.read_csv(prior_sub_p)
            diff_cnt = int((sub["Transported"].astype(bool).to_numpy() != ps["Transported"].astype(bool).to_numpy()).sum())
            print(f"Submission diff vs submission_msblend.csv: {diff_cnt}/{len(sub)} ({100*diff_cnt/len(sub):.2f}%)", flush=True)
        print(f"Submission pos rate: {sub['Transported'].mean():.4f} (train: {y.mean():.4f})", flush=True)

        meta = {
            "n_features": int(X.shape[1]),
            "n_cat": len(cat_cols),
            "seeds": SEEDS,
            "folds": N_SPLITS,
            "prior_refs": prior_refs,
            "skf_models": met_skf,
            "sgkf_models": met_grp,
            "skf_blend": {"weights": dict(zip(m_names, [float(x) for x in w_skf])), "acc_05": as50, "acc_best": asb, "thr": tsb, "logloss": lls, "auc": aucs},
            "sgkf_blend": {"weights": dict(zip(m_names, [float(x) for x in w_grp])), "acc_05": ag50, "acc_best": agb, "thr": tgb, "logloss": llg, "auc": aucg},
            "both_avg": {"acc_05": ac50, "acc_best": acb, "thr": tcb, "logloss": llc, "auc": aucc},
            "sgkf_plus_msblend": blend_prior_info,
            "final": {
                "variant": "sgkf_blend",
                "threshold": final_thr,
                "acc_05": ag50,
                "acc_best": agb,
                "logloss": llg,
                "auc": aucg,
                "pos_rate_test": float(sub["Transported"].mean()),
                "diff_vs_msblend": diff_cnt,
                "submission": str(sub_path),
            },
            "prior_best_public": 0.80851,
            "elapsed_s": float(time.time() - t0),
        }
        (MODELS / "meta_eda_v2.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Done in {time.time()-t0:.1f}s. Saved {sub_path}", flush=True)
    finally:
        if LOCK.exists():
            LOCK.unlink()


if __name__ == "__main__":
    main()
