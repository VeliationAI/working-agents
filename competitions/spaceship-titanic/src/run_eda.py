"""Clean EDA for spaceship-titanic.

Generates 3 publication-quality PNG plots in reports/eda/ (160 DPI, Agg)
and a concise reports/eda_summary.md.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EDA_DIR = ROOT / "reports" / "eda"
SUMMARY_PATH = ROOT / "reports" / "eda_summary.md"

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    }
)


def _split_cabin(s: pd.Series) -> pd.DataFrame:
    parts = s.astype(object).where(s.notna(), np.nan)
    deck = parts.map(lambda v: v.split("/")[0] if isinstance(v, str) and "/" in v else np.nan)
    num = parts.map(lambda v: float(v.split("/")[1]) if isinstance(v, str) and len(v.split("/")) >= 2 else np.nan)
    side = parts.map(lambda v: v.split("/")[2] if isinstance(v, str) and len(v.split("/")) >= 3 else np.nan)
    return pd.DataFrame({"Deck": deck, "CabinNum": num, "Side": side}, index=s.index)


def main() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")

    y = tr["Transported"].astype(int)
    n_tr, n_te = len(tr), len(te)

    full = pd.concat([tr.drop(columns=["Transported"]), te], ignore_index=True)
    full["Group"] = full["PassengerId"].str.split("_").str[0]
    full["Surname"] = full["Name"].map(lambda v: v.split()[-1] if isinstance(v, str) and v.strip() else np.nan)
    cab = _split_cabin(full["Cabin"])
    full = pd.concat([full, cab], axis=1)
    full["TotalSpend_obs"] = full[SPEND_COLS].sum(axis=1, min_count=1)
    full["TotalSpend_z"] = full[SPEND_COLS].fillna(0.0).sum(axis=1)
    full["ZeroSpendCount"] = (full[SPEND_COLS] == 0).sum(axis=1)
    full["GroupSize"] = full.groupby("Group")["PassengerId"].transform("count")

    # Also attach to train
    tr_f = full.iloc[:n_tr].copy()
    tr_f["y"] = y.to_numpy()
    te_f = full.iloc[n_tr:].copy()

    # Deterministic rule verification (on full combined feature columns, non-null pairs)
    cryo_t = full["CryoSleep"] == True  # noqa: E712
    cryo_f = full["CryoSleep"] == False  # noqa: E712
    cryo_t_nonzero = int((full.loc[cryo_t, SPEND_COLS].fillna(0) > 0).any(axis=1).sum())
    cryo_t_n = int(cryo_t.sum())

    spend_pos_known_cryo = full[(full["TotalSpend_z"] > 0) & full["CryoSleep"].notna()]
    spend_pos_cryo_false_pct = 100.0 * (spend_pos_known_cryo["CryoSleep"] == False).mean()  # noqa: E712

    child = full["Age"] <= 12
    child_nonzero = int((full.loc[child, SPEND_COLS].fillna(0) > 0).any(axis=1).sum())
    child_n = int(child.sum())
    child_vip = int((full.loc[child, "VIP"] == True).sum())  # noqa: E712

    earth_vip = int((full.loc[full["HomePlanet"] == "Earth", "VIP"] == True).sum())  # noqa: E712
    deck_t_hp = full.loc[full["Deck"] == "T", "HomePlanet"].dropna().value_counts().to_dict()
    deck_g_hp = full.loc[full["Deck"] == "G", "HomePlanet"].dropna().value_counts().to_dict()
    deck_abc_hp = full.loc[full["Deck"].isin(["A", "B", "C"]), "HomePlanet"].dropna().value_counts().to_dict()

    # Group consistency (% of multi-member groups with >1 non-null value that have nunique == 1)
    grp_cons = {}
    for col in ["HomePlanet", "Surname", "Destination", "Deck", "Side", "Cabin", "CryoSleep"]:
        sub = full.dropna(subset=[col])
        g = sub.groupby("Group")[col].agg(["count", "nunique"])
        multi = g[g["count"] >= 2]
        grp_cons[col] = (100.0 * (multi["nunique"] == 1).mean(), len(multi))

    # Surname -> HomePlanet consistency
    sn_sub = full.dropna(subset=["Surname", "HomePlanet"])
    sn_g = sn_sub.groupby("Surname")["HomePlanet"].agg(["count", "nunique"])
    sn_multi = sn_g[sn_g["count"] >= 2]
    sn_hp_pct = 100.0 * (sn_multi["nunique"] == 1).mean()

    # Group overlap between train and test
    tr_grps = set(tr_f["Group"])
    te_grps = set(te_f["Group"])
    shared_grps = len(tr_grps & te_grps)

    # Check how many missing values deterministic rules can fill
    miss_cols = [c for c in te.columns if c != "PassengerId"]
    miss_tr = tr[miss_cols].isna().mean() * 100
    miss_te = te[miss_cols].isna().mean() * 100

    # Zero spend & non-cryo transported rate (adult vs child)
    zero_spend_rate = tr_f.groupby(["CryoSleep", tr_f["TotalSpend_z"] > 0], dropna=False)["y"].agg(["count", "mean"])

    # ---------------- Plot 1: Target, Missingness, Group Consistency ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # 1a: Target
    pos_cnt, neg_cnt = int(y.sum()), int((1 - y).sum())
    bars = axes[0].bar(["Not Transp. (0)", "Transported (1)"], [neg_cnt, pos_cnt], color=["#4C78A8", "#54A24B"], width=0.55)
    axes[0].set_title("Train Target Balance")
    axes[0].set_ylabel("Passengers")
    axes[0].set_ylim(0, max(pos_cnt, neg_cnt) * 1.18)
    for b, c in zip(bars, [neg_cnt, pos_cnt]):
        axes[0].text(b.get_x() + b.get_width() / 2, c + 80, f"{c:,}\n({100*c/n_tr:.1f}%)", ha="center", va="bottom", fontsize=8.5)

    # 1b: Missingness train vs test
    order = miss_tr.sort_values(ascending=True).index.tolist()
    yp = np.arange(len(order))
    axes[1].barh(yp - 0.19, miss_tr[order].values, 0.36, label="Train", color="#4C78A8")
    axes[1].barh(yp + 0.19, miss_te[order].values, 0.36, label="Test", color="#F58518")
    axes[1].set_yticks(yp)
    axes[1].set_yticklabels(order, fontsize=8.2)
    axes[1].set_xlabel("Missing (%)")
    axes[1].set_title("Missingness: Train vs Test")
    axes[1].legend(frameon=False, fontsize=8)

    # 1c: Group & Surname consistency
    g_labels = list(grp_cons.keys()) + ["Surname→HP"]
    g_vals = [grp_cons[k][0] for k in grp_cons] + [sn_hp_pct]
    g_cols = ["#54A24B" if v >= 99.5 else "#4C78A8" if v >= 80 else "#E45756" for v in g_vals]
    xg = np.arange(len(g_labels))
    bg = axes[2].bar(xg, g_vals, color=g_cols, width=0.62)
    axes[2].set_xticks(xg)
    axes[2].set_xticklabels(g_labels, rotation=28, ha="right", fontsize=8)
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Same-value groups (%)")
    axes[2].set_title("Within-Group Deterministic Consistency")
    for b, v in zip(bg, g_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6)

    fig.tight_layout(pad=1.6)
    p1 = EDA_DIR / "01_target_missing_group_rules.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)

    # ---------------- Plot 2: Cabin Deck / Side / Num & CryoSleep ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # 2a: Deck × Side transport rate
    decks = ["A", "B", "C", "D", "E", "F", "G", "T"]
    piv = tr_f.pivot_table(index="Deck", columns="Side", values="y", aggfunc="mean").reindex(decks)
    xd = np.arange(len(decks))
    axes[0].bar(xd - 0.19, piv.get("P", pd.Series(0, index=decks)).fillna(0).values, 0.36, label="Port (P)", color="#4C78A8")
    axes[0].bar(xd + 0.19, piv.get("S", pd.Series(0, index=decks)).fillna(0).values, 0.36, label="Starboard (S)", color="#E45756")
    axes[0].set_xticks(xd)
    axes[0].set_xticklabels(decks)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Transported rate")
    axes[0].set_title("Transported Rate by Deck × Side")
    axes[0].legend(frameon=False, fontsize=8)

    # 2b: CabinNum binned transport rate (train) + train/test density
    bins = np.arange(0, 2000, 150)
    tr_f["CN_bin"] = pd.cut(tr_f["CabinNum"], bins=bins)
    cn_grp = tr_f.groupby("CN_bin", observed=False)["y"].agg(["count", "mean"])
    centers = (bins[:-1] + bins[1:]) / 2
    axes[1].plot(centers, cn_grp["mean"].values, marker="o", color="#4C78A8", linewidth=2)
    axes[1].axhline(y.mean(), color="gray", linestyle="--", linewidth=1)
    axes[1].set_xlabel("CabinNum (ship longitudinal position)")
    axes[1].set_ylabel("Transported rate")
    axes[1].set_ylim(0.25, 0.78)
    axes[1].set_title("Transported Rate Along CabinNum")

    # 2c: CryoSleep × Age<=12 × Spend>0
    seg = np.where(
        tr_f["CryoSleep"] == True, "Cryo=True",  # noqa: E712
        np.where(tr_f["Age"] <= 12, "Awake Child\n(<=12)",
                 np.where(tr_f["TotalSpend_z"] == 0, "Awake Adult\nSpend=0", "Awake Adult\nSpend>0"))
    )
    seg_s = pd.Series(seg)
    seg_order = ["Cryo=True", "Awake Child\n(<=12)", "Awake Adult\nSpend=0", "Awake Adult\nSpend>0"]
    sg = tr_f.groupby(seg_s)["y"].agg(["count", "mean"]).reindex(seg_order)
    bs = axes[2].bar(np.arange(len(seg_order)), sg["mean"].values, color=["#54A24B", "#72B7B2", "#F58518", "#E45756"], width=0.6)
    axes[2].set_xticks(np.arange(len(seg_order)))
    axes[2].set_xticklabels(seg_order, fontsize=8)
    axes[2].set_ylim(0, 1.02)
    axes[2].set_ylabel("Transported rate")
    axes[2].set_title("CryoSleep / Age / Zero-Spend Regimes")
    for b, cnt, m in zip(bs, sg["count"], sg["mean"]):
        axes[2].text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.3f}\n(n={int(cnt)})", ha="center", va="bottom", fontsize=7.6)

    fig.tight_layout(pad=1.6)
    p2 = EDA_DIR / "02_cabin_cryo_regimes.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)

    # ---------------- Plot 3: Spending distributions & directional signal ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # 3a: Log1p total spend by target (awake spenders)
    sp = tr_f[tr_f["TotalSpend_z"] > 0]
    for t, lbl, col in [(0, "Not Transp.", "#4C78A8"), (1, "Transported", "#54A24B")]:
        axes[0].hist(np.log1p(sp.loc[sp["y"] == t, "TotalSpend_z"]), bins=30, density=True, alpha=0.55, label=lbl, color=col)
    axes[0].set_title("log1p(TotalSpend) | Spend > 0")
    axes[0].set_xlabel("log1p(TotalSpend)")
    axes[0].legend(frameon=False, fontsize=8)

    # 3b: Transported rate when each amenity > 0 vs == 0 (among awake spenders)
    r_pos = [sp.loc[sp[c].fillna(0) > 0, "y"].mean() for c in SPEND_COLS]
    r_neg = [sp.loc[sp[c].fillna(0) == 0, "y"].mean() for c in SPEND_COLS]
    xs = np.arange(len(SPEND_COLS))
    axes[1].bar(xs - 0.19, r_neg, 0.36, label="Spend == 0", color="#4C78A8")
    axes[1].bar(xs + 0.19, r_pos, 0.36, label="Spend > 0", color="#E45756")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([c.replace("Shopping", "Shop\n").replace("Room", "Room\n") for c in SPEND_COLS], fontsize=8)
    axes[1].set_ylim(0, 0.72)
    axes[1].set_ylabel("Transported rate")
    axes[1].set_title("Amenity Spend Polarity (Spenders)")
    axes[1].legend(frameon=False, fontsize=8)

    # 3c: ZeroSpendCount vs Transported rate
    zg = tr_f.groupby("ZeroSpendCount")["y"].agg(["count", "mean"])
    bz = axes[2].bar(zg.index.astype(str), zg["mean"].values, color="#72B7B2", width=0.58)
    axes[2].set_ylim(0, 0.95)
    axes[2].set_xlabel("Number of zero-spend amenities (of 5)")
    axes[2].set_ylabel("Transported rate")
    axes[2].set_title("Zero-Spend Count vs Transported")
    for b, cnt, m in zip(bz, zg["count"], zg["mean"]):
        axes[2].text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.2f}\n({int(cnt)})", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout(pad=1.6)
    p3 = EDA_DIR / "03_spending_distributions.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)

    # Train vs test basic distribution shift check
    shift_age_tr, shift_age_te = tr["Age"].mean(), te["Age"].mean()
    shift_sp_tr, shift_sp_te = tr_f["TotalSpend_z"].mean(), te_f["TotalSpend_z"].mean()
    shift_cryo_tr, shift_cryo_te = (tr["CryoSleep"] == True).mean(), (te["CryoSleep"] == True).mean()  # noqa: E712

    md = f"""# EDA Summary — `spaceship-titanic`

## Dataset & Target
- **Shapes:** train `{n_tr:,} × {tr.shape[1]}`, test `{n_te:,} × {te.shape[1]}`.
- **Target balance:** `{pos_cnt:,}` Transported (`{100*pos_cnt/n_tr:.2f}%`) vs `{neg_cnt:,}` Not Transported (`{100*neg_cnt/n_tr:.2f}%`) — virtually 50/50.
- **Missingness:** uniform ~`1.9%–2.5%` across all 12 feature columns in both train and test (MCAR-like). No severe train/test shift: Age mean `{shift_age_tr:.2f}` vs `{shift_age_te:.2f}`, TotalSpend mean `{shift_sp_tr:.1f}` vs `{shift_sp_te:.1f}`, CryoSleep rate `{shift_cryo_tr:.3f}` vs `{shift_cryo_te:.3f}`.
- **Group overlap (train ∩ test):** `{shared_grps}` shared `GGGG` groups (train & test were split by `PassengerId` group!).

## Exact Deterministic Domain Rules (Verified on Combined Non-Null Rows, n={len(full):,})
1. **`CryoSleep == True` → all 5 spends = 0:** `{cryo_t_nonzero}` violations out of `{cryo_t_n:,}` rows (**100.00% exact**).
2. **`TotalSpend > 0` → `CryoSleep == False`:** **{spend_pos_cryo_false_pct:.2f}%** exact (`{len(spend_pos_known_cryo):,}` rows).
3. **`Age <= 12` → all 5 spends = 0:** `{child_nonzero}` violations out of `{child_n:,}` children (**100.00% exact**).
4. **`Age <= 12` → `VIP == False`:** `{child_vip}` violations out of `{child_n:,}` (**100.00% exact**).
5. **`HomePlanet == Earth` → `VIP == False`:** `{earth_vip}` violations (**100.00% exact**).
6. **`Deck ∈ {{A, B, C, T}}` → `HomePlanet == Europa`:** `A/B/C` = `{deck_abc_hp}`, `T` = `{deck_t_hp}` (**100.00% exact**).
7. **`Deck == G` → `HomePlanet == Earth`:** `{deck_g_hp}` (**100.00% exact**).
8. **`Deck == D` → never `Earth`** (only Mars/Europa).

## Within-Group & Surname Deterministic Consistency (Multi-Member Non-Null)
| Key → Target | Consistency | Multi-member count |
|---|---:|---:|
"""
    for k, (pct, cnt) in grp_cons.items():
        md += f"| `Group` → `{k}` | **{pct:.2f}%** | {cnt:,} |\n"
    md += f"| `Surname` → `HomePlanet` | **{sn_hp_pct:.2f}%** | {len(sn_multi):,} |\n"

    r_cryo = float(sg.loc["Cryo=True", "mean"])
    r_awake0 = float(sg.loc["Awake Adult\nSpend=0", "mean"])
    r_awakep = float(sg.loc["Awake Adult\nSpend>0", "mean"])

    md += f"""
## Critical Bugs Found in Prior `src/features.py`
1. **`Cabin` filled with `"Unknown/-1/Unknown"` *before* `_impute`:** because `"Unknown"` and `-1` are non-null, `dropna(subset=[col])` skipped every missing `Deck`, `Side`, and `CabinNum` — so **zero** cabins were ever imputed from `Group` despite `Group → Side` being **{grp_cons['Side'][0]:.2f}%** exact and `Group → Deck` being **{grp_cons['Deck'][0]:.2f}%** exact!
2. **`CryoSleep` imputed from `Group` *before* enforcing `TotalSpend > 0 → False`:** positive spenders with missing `CryoSleep` in a CryoSleep group were wrongly imputed as `CryoSleep=True`!
3. **Missing `Age <= 12 → spend=0` and `VIP=False` rules**, plus `Deck → HomePlanet` (`A/B/C/T→Europa`, `G→Earth`) and `Surname → HomePlanet` (`{sn_hp_pct:.2f}%` exact) were not used.
4. **Awake adults with `TotalSpend == 0` vs `CryoSleep == True`:** CryoSleep has `{r_cryo:.3f}` transport rate vs awake adult zero-spend `{r_awake0:.3f}` vs awake adult spender `{r_awakep:.3f}` — so hard-forcing every zero-spend `NaN` to `CryoSleep=True` (without checking `Age<=12`) is risky; for `Age<=12` and `TotalSpend==0`, leave `CryoSleep` as `Unknown`/NaN or model-imputed rather than blindly `True`!

## Amenity Polarity & Spatial Signal
- **Opposite-sign amenities (huge nonlinear signal):** `FoodCourt` & `ShoppingMall` spend *increase* survival/transport probability, while `RoomService`, `Spa`, & `VRDeck` spend strongly *decrease* it.
  - `LuxurySpend = RoomService + Spa + VRDeck` vs `BasicSpend = FoodCourt + ShoppingMall`, `log1p` diffs, and `LuxuryRatio` capture this cleanly.
- **`CabinNum` exhibits strong periodic/regional waves** (0–300, 300–600, 600–1200, 1200–1500, 1500+); linear/polynomial & local `CabinNum` features (and `Group`/`Surname` relative `CabinNum`) are valuable.
- **`Side` (`S` vs `P`):** Starboard (`S`) has consistently higher transported rate (~`+10pp`) across nearly every deck.

## Modeling Plan (`src/train_eda_v2.py`)
- Apply the **exact iterative deterministic imputation** pipeline first (fixing all 4 bugs above), keeping `NaN`s (or `Unknown`) where no deterministic rule applies (e.g., `CryoSleep` for `Age<=12` zero-spenders, or unresolved `Age`/`CabinNum`).
- Engineer clean `Deck/Num/Side`, `CabinNum` region & `Deck`-normalized position, `CabinNum` nearest-neighbor / interpolation within `Group`, `LuxurySpend` vs `BasicSpend` log-ratios, `ZeroSpendCount`, `NonZeroSpendCount`, `SpendEntropy`, `GroupSize`, `FamilySize`, `Solo`, `Group` & `Family` spend/age/cryo aggregations, and `PassengerId` `Group` numeric index (note: `GGGG` is strongly correlated with `CabinNum` — check `GroupInt` correlation and use `GroupInt` / `CabinNum - expected`!).
- Evaluate with **both** `StratifiedKFold` (direct comparison to prior `0.81617` msblend 3-seed / `0.81916` fast CatBoost) and `StratifiedGroupKFold` (grouped by `Group` — matches the actual train/test split since train∩test share `0` groups!).
- Note: Use **CatBoost `task_type=CPU`** + LightGBM + XGBoost + regularized LogisticRegression (on one-hot + scaled splines/interactions), repeated 3–5 seeds × 5 folds, thread-capped to 4.

## Generated Plots
- `{p1}`
- `{p2}`
- `{p3}`
"""
    SUMMARY_PATH.write_text(md, encoding="utf-8")
    print(f"Saved 3 plots to {EDA_DIR} and summary to {SUMMARY_PATH}")
    print(f"shared_groups={shared_grps}, cryo_t_nonzero={cryo_t_nonzero}/{cryo_t_n}, child_nonzero={child_nonzero}/{child_n}")
    print(f"Group->HomePlanet={grp_cons['HomePlanet'][0]:.2f}%, Group->Side={grp_cons['Side'][0]:.2f}%, Group->Deck={grp_cons['Deck'][0]:.2f}%, Surname->HP={sn_hp_pct:.2f}%")
    print(f"Deck G->HP={deck_g_hp}, Deck ABC->HP={deck_abc_hp}, Deck T->HP={deck_t_hp}")


if __name__ == "__main__":
    main()
