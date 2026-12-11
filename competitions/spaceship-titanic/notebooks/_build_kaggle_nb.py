"""Build an upvote-friendly Kaggle notebook for Spaceship Titanic."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).with_name("spaceship_titanic_catboost_heavy_blend.ipynb")

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"},
}
cells: list = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(
    """
# Spaceship Titanic — Clean FE + CatBoost-Heavy Blend (LB ~0.8085)

A practical end-to-end notebook for [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic).

**What this notebook does**
- Clear EDA with a few high-signal plots
- Leakage-safe feature engineering (cabin / group / spend)
- CatBoost + LightGBM + XGBoost multi-seed CV ensemble
- OOF weight + threshold tuning
- Ready-to-submit `submission.csv`

**What this notebook avoids**
- CatBoost `task_type=GPU` (unstable on small GPUs)
- Hard group-label postprocessing (hurt public LB badly)
- Bloated feature sets that looked good in CV and worse on LB

If this helps you, an **upvote** is appreciated — it helps others find a clean baseline.
"""
)

md("## 1. Setup")

code(
    """
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from xgboost import XGBClassifier

RANDOM_STATE = 42
N_SPLITS = 5
SEEDS = [42, 7, 2024]

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (8, 4.5)

# Kaggle competition paths (with local fallback for offline editing)
KAGGLE_TRAIN = Path("/kaggle/input/competitions/spaceship-titanic/train.csv")
KAGGLE_TEST = Path("/kaggle/input/competitions/spaceship-titanic/test.csv")
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

if KAGGLE_TRAIN.exists():
    train = pd.read_csv(KAGGLE_TRAIN)
    test = pd.read_csv(KAGGLE_TEST)
else:
    train = pd.read_csv("../data/train.csv")
    test = pd.read_csv("../data/test.csv")

print("train", train.shape, "| test", test.shape)
print("transport rate", round(float(train["Transported"].mean()), 4))
train.head()
"""
)

md(
    """
## 2. Quick EDA — high-signal views only

Keep EDA short: missingness, CryoSleep, Cabin deck, and spending. These drive most of the lift.
"""
)

code(
    """
miss = pd.DataFrame({
    "train_missing_%": train.isna().mean().mul(100).round(2),
    "test_missing_%": test.reindex(columns=train.columns).isna().mean().mul(100).round(2),
}).sort_values("train_missing_%", ascending=False)
miss.head(12)
"""
)

code(
    """
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

train["Transported"].value_counts(normalize=True).plot(
    kind="bar", ax=axes[0], color=["#4C78A8", "#F58518"], rot=0
)
axes[0].set_title("Target balance")
axes[0].set_ylabel("Share")

pd.crosstab(train["CryoSleep"], train["Transported"], normalize="index").plot(
    kind="bar", ax=axes[1], rot=0
)
axes[1].set_title("CryoSleep → Transported rate")
axes[1].set_ylabel("Rate")

deck = train["Cabin"].fillna("Unknown/ /Unknown").astype(str).str.split("/", expand=True)[0]
tmp = train.assign(Deck=deck)
pd.crosstab(tmp["Deck"], tmp["Transported"], normalize="index").plot(
    kind="bar", ax=axes[2], rot=0, legend=False
)
axes[2].set_title("Deck → Transported rate")

plt.tight_layout()
plt.show()
"""
)

code(
    """
spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
sp = train.copy()
sp["TotalSpend"] = sp[spend_cols].fillna(0).sum(axis=1)
sp["HasExpenses"] = (sp["TotalSpend"] > 0).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
pd.crosstab(sp["HasExpenses"], sp["Transported"], normalize="index").plot(
    kind="bar", ax=axes[0], rot=0
)
axes[0].set_title("Any expenses → Transported")

sns.kdeplot(data=sp, x="TotalSpend", hue="Transported", common_norm=False, ax=axes[1])
axes[1].set_xlim(0, sp["TotalSpend"].quantile(0.95))
axes[1].set_title("TotalSpend density (clipped to 95th pct)")
plt.tight_layout()
plt.show()
"""
)

md(
    """
## 3. Feature engineering

Design goals:
1. Split `Cabin` into Deck / CabinNum / Side
2. Build group + surname aggregates (**no target leakage**)
3. Soft-impute `CryoSleep` from group consensus, then spend heuristic
4. Keep ~50 features — expanding further did not help LB in our tests
"""
)

code(
    r"""
SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CAT_COLS = [
    "HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side",
    "CabinSector", "Solo", "HasExpenses", "AgeBin", "HomeDest", "DeckSide", "NoSpend",
]
STRING_CATS = [
    "HomePlanet", "Destination", "Deck", "Side", "CabinSector", "AgeBin", "HomeDest", "DeckSide",
]


def split_cabin(s: pd.Series) -> pd.DataFrame:
    parts = s.fillna("Unknown/-1/Unknown").astype(str).str.split("/", expand=True)
    while parts.shape[1] < 3:
        parts[parts.shape[1]] = "Unknown"
    parts = parts.iloc[:, :3]
    parts.columns = ["Deck", "CabinNum", "Side"]
    parts["CabinNum"] = pd.to_numeric(parts["CabinNum"], errors="coerce")
    return parts


def impute(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    cryo_counts = (
        out.dropna(subset=["CryoSleep"])
        .groupby(["Group", "CryoSleep"]).size().reset_index(name="n")
        .sort_values(["Group", "n"], ascending=[True, False])
        .drop_duplicates("Group").set_index("Group")["CryoSleep"]
    )
    out["CryoSleep"] = out["CryoSleep"].fillna(out["Group"].map(cryo_counts))
    spend0 = out[SPEND_COLS].fillna(0).sum(axis=1) == 0
    out.loc[out["CryoSleep"].isna() & spend0, "CryoSleep"] = True
    out.loc[out["CryoSleep"].isna() & ~spend0, "CryoSleep"] = False

    cryo = out["CryoSleep"] == True
    for c in SPEND_COLS:
        out.loc[cryo & out[c].isna(), c] = 0.0

    for col in ["HomePlanet", "Destination", "VIP", "Deck", "Side"]:
        counts = (
            out.dropna(subset=[col]).groupby(["Group", col]).size().reset_index(name="n")
            .sort_values(["Group", "n"], ascending=[True, False])
            .drop_duplicates("Group").set_index("Group")[col]
        )
        out[col] = out[col].fillna(out["Group"].map(counts))
        mode = out[col].mode(dropna=True)
        out[col] = out[col].fillna(mode.iloc[0] if len(mode) else "Unknown")

    out["CabinNum"] = out["CabinNum"].fillna(out.groupby("Group")["CabinNum"].transform("median"))
    out["CabinNum"] = out["CabinNum"].fillna(out["CabinNum"].median())
    out["Age"] = out["Age"].fillna(out.groupby("HomePlanet")["Age"].transform("median"))
    out["Age"] = out["Age"].fillna(out["Age"].median())

    for c in SPEND_COLS:
        out[c] = out[c].fillna(out.groupby(["HomePlanet", "CryoSleep"])[c].transform("median")).fillna(0.0)

    out["Deck"] = out["Deck"].fillna("Unknown")
    out["Side"] = out["Side"].fillna("Unknown")
    return out


def engineer(train_df: pd.DataFrame, test_df: pd.DataFrame):
    y = train_df["Transported"].astype(int)
    tr = train_df.drop(columns=["Transported"]).copy()
    te = test_df.copy()
    n_tr = len(tr)
    full = pd.concat([tr, te], ignore_index=True)

    full["Group"] = full["PassengerId"].str.split("_").str[0]
    full["GroupNum"] = full["PassengerId"].str.split("_").str[1].astype(int)
    cabin = split_cabin(full["Cabin"])
    full = pd.concat([full.drop(columns=["Cabin"]), cabin], axis=1)
    full["Surname"] = full["Name"].fillna("Unknown Unknown").astype(str).str.split().str[-1]
    full = impute(full)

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
    full["MaxSpendIdx"] = full[SPEND_COLS].to_numpy().argmax(axis=1)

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

    full["CabinSector"] = pd.cut(
        full["CabinNum"], bins=[-1, 300, 600, 900, 1200, 1500, 10_000],
        labels=["s0", "s1", "s2", "s3", "s4", "s5"],
    ).astype(str)
    full["AgeBin"] = pd.cut(
        full["Age"], bins=[-1, 12, 18, 25, 35, 50, 65, 200],
        labels=["child", "teen", "yadult", "adult", "mid", "senior", "elder"],
    ).astype(str)
    full["HomeDest"] = full["HomePlanet"].astype(str) + "_" + full["Destination"].astype(str)
    full["DeckSide"] = full["Deck"].astype(str) + "_" + full["Side"].astype(str)

    for c in SPEND_COLS:
        full[f"{c}Share"] = full[c] / (full["TotalSpend"] + 1.0)
    deck_max = full.groupby("Deck")["CabinNum"].transform("max").clip(lower=0)
    full["CabinNumRel"] = (full["CabinNum"] / (deck_max + 1.0)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    deck_counts = full.groupby(["Group", "Deck"]).size().reset_index(name="n")
    deck_counts = deck_counts.sort_values(["Group", "n"], ascending=[True, False])
    deck_mode = deck_counts.drop_duplicates("Group").set_index("Group")["Deck"]
    full["SameDeckGroup"] = (full["Deck"].to_numpy() == full["Group"].map(deck_mode).to_numpy()).astype(int)
    full["GroupUniqueDecks"] = full.groupby("Group")["Deck"].transform("nunique")
    full["CryoXNoSpend"] = ((full["CryoSleep"] == True) & (full["TotalSpend"] == 0)).astype(int)

    for col in ["CryoSleep", "VIP"]:
        full[col] = full[col].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype(int)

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


X, X_test, y = engineer(train, test)
print("features", X.shape[1])
X.head()
"""
)

md(
    """
## 4. Encode matrices for LightGBM / XGBoost

CatBoost keeps native categoricals. LGBM/XGB get integer-coded cats.
"""
)

code(
    """
def prepare_matrix(X_df, X_te_df):
    Xc, Xtc = X_df.copy(), X_te_df.copy()
    for c in [c for c in CAT_COLS if c in Xc.columns]:
        vals = pd.Categorical(pd.concat([Xc[c], Xtc[c]], ignore_index=True))
        codes = vals.codes.astype(np.float32)
        Xc[c] = codes[: len(Xc)]
        Xtc[c] = codes[len(Xc) :]
    for c in Xc.columns:
        if c not in CAT_COLS:
            Xc[c] = pd.to_numeric(Xc[c], errors="coerce").fillna(0).astype(np.float32)
            Xtc[c] = pd.to_numeric(Xtc[c], errors="coerce").fillna(0).astype(np.float32)
    return Xc, Xtc

Xc, Xtc = prepare_matrix(X, X_test)
string_cats = [c for c in STRING_CATS if c in X.columns]
print("string cats for CatBoost:", string_cats)
"""
)

md(
    """
## 5. Multi-seed CatBoost + LightGBM + XGBoost

**Important:** use CatBoost on **CPU**. GPU CatBoost can hard-kill sessions on small VRAM cards.
"""
)

code(
    """
oof = np.zeros((len(X), 3))   # cat, lgb, xgb
pred = np.zeros((len(X_test), 3))
n_seeds = len(SEEDS)

for seed in SEEDS:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        ytr, yva = y.iloc[tr], y.iloc[va]

        cat = CatBoostClassifier(
            iterations=3500,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=4,
            random_seed=seed + fold,
            verbose=False,
            early_stopping_rounds=180,
            allow_writing_files=False,
            eval_metric="Accuracy",
            task_type="CPU",
            thread_count=4,
        )
        cat.fit(
            Pool(X.iloc[tr], ytr, cat_features=string_cats),
            eval_set=Pool(X.iloc[va], yva, cat_features=string_cats),
            use_best_model=True,
        )
        oof[va, 0] += cat.predict_proba(X.iloc[va])[:, 1] / n_seeds
        pred[:, 0] += cat.predict_proba(X_test)[:, 1] / (N_SPLITS * n_seeds)

        lgb = LGBMClassifier(
            n_estimators=4000,
            learning_rate=0.02,
            num_leaves=48,
            min_child_samples=30,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.2,
            reg_lambda=1.5,
            random_state=seed + fold,
            n_jobs=4,
            verbosity=-1,
        )
        lgb.fit(
            Xc.iloc[tr], ytr,
            eval_set=[(Xc.iloc[va], yva)],
            callbacks=[early_stopping(180), log_evaluation(0)],
        )
        oof[va, 1] += lgb.predict_proba(Xc.iloc[va])[:, 1] / n_seeds
        pred[:, 1] += lgb.predict_proba(Xtc)[:, 1] / (N_SPLITS * n_seeds)

        xgb = XGBClassifier(
            n_estimators=4000,
            learning_rate=0.02,
            max_depth=5,
            min_child_weight=4,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.2,
            reg_lambda=1.5,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed + fold,
            n_jobs=4,
            tree_method="hist",
            early_stopping_rounds=180,
            device="cpu",
        )
        xgb.fit(Xc.iloc[tr], ytr, eval_set=[(Xc.iloc[va], yva)], verbose=False)
        oof[va, 2] += xgb.predict_proba(Xc.iloc[va])[:, 1] / n_seeds
        pred[:, 2] += xgb.predict_proba(Xtc)[:, 1] / (N_SPLITS * n_seeds)

        print(
            f"seed={seed} fold={fold} "
            f"cat={accuracy_score(yva, (cat.predict_proba(X.iloc[va])[:,1] >= 0.5).astype(int)):.4f} "
            f"lgb={accuracy_score(yva, (lgb.predict_proba(Xc.iloc[va])[:,1] >= 0.5).astype(int)):.4f} "
            f"xgb={accuracy_score(yva, (xgb.predict_proba(Xc.iloc[va])[:,1] >= 0.5).astype(int)):.4f}"
        )

print("\\nSingle-model OOF @0.5")
for i, name in enumerate(["cat", "lgb", "xgb"]):
    print(name, round(accuracy_score(y, (oof[:, i] >= 0.5).astype(int)), 5))
"""
)

md(
    """
## 6. Blend weights + threshold (OOF search)

In our runs, **CatBoost-heavy** weights generalized best on public LB  
(roughly `cat=0.70, lgb=0.20, xgb=0.10`, threshold `0.495`).
"""
)

code(
    """
best = {"acc": 0.0, "w": (0.7, 0.2, 0.1), "thr": 0.5}
for wc in np.linspace(0.45, 0.80, 8):
    for wl in np.linspace(0.05, 0.40, 8):
        wx = 1.0 - wc - wl
        if wx < 0.03 or wx > 0.35:
            continue
        blend = wc * oof[:, 0] + wl * oof[:, 1] + wx * oof[:, 2]
        for thr in np.linspace(0.47, 0.53, 13):
            acc = accuracy_score(y, (blend >= thr).astype(int))
            if acc > best["acc"]:
                best = {"acc": float(acc), "w": (float(wc), float(wl), float(wx)), "thr": float(thr)}

wc, wl, wx = best["w"]
thr = best["thr"]
print("best OOF", round(best["acc"], 5), "weights", best["w"], "thr", thr)

# Prefer the LB-validated Cat-heavy recipe if OOF is close
lb_w = (0.70, 0.20, 0.10)
lb_thr = 0.495
lb_blend = lb_w[0] * oof[:, 0] + lb_w[1] * oof[:, 1] + lb_w[2] * oof[:, 2]
lb_oof = accuracy_score(y, (lb_blend >= lb_thr).astype(int))
print("lb-recipe OOF", round(lb_oof, 5))
if lb_oof + 0.001 >= best["acc"]:
    wc, wl, wx, thr = lb_w[0], lb_w[1], lb_w[2], lb_thr
    print("using LB-validated weights")

test_p = wc * pred[:, 0] + wl * pred[:, 1] + wx * pred[:, 2]
labels = (test_p >= thr).astype(bool)
print("positive rate", round(float(labels.mean()), 4))
"""
)

md("## 7. Submission")

code(
    """
sub = pd.DataFrame({"PassengerId": test["PassengerId"], "Transported": labels})
sub_path = OUT_DIR / "submission.csv"
sub.to_csv(sub_path, index=False)
print("wrote", sub_path)
sub.head()
"""
)

md(
    """
## 8. Lessons from iterating on the leaderboard

| Idea | Result |
|------|--------|
| CatBoost-heavy blend | Best public (~0.8085 in our runs) |
| Extra missingness flags | Slightly worse LB |
| Hard group majority fix | Large drop (~0.779) |
| Bigger OOF-optimized stacks | Often overfit public noise |
| CatBoost GPU on 6GB VRAM | Process kills / instability |

**Takeaway:** clean FE + a stable CatBoost-led ensemble beats clever post-processing. Public LB is noisy — trust CV, change one thing at a time.

---

Thanks for reading. If this notebook saved you time, please **upvote** and comment with your score.
"""
)

nb.cells = cells
OUT.write_text(nbf.writes(nb), encoding="utf-8")
print(f"wrote {OUT} ({len(cells)} cells)")
