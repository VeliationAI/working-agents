"""Clean EDA for titanic.

Generates 3 publication-quality PNG plots in reports/eda/ (160 DPI, Agg)
and a concise reports/eda_summary.md.
Strict honesty: competition train/test only, no external survival lookups.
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


def extract_title(name: str) -> str:
    try:
        raw = name.split(",")[1].split(".")[0].strip()
    except Exception:
        return "Rare"
    raw = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}.get(raw, raw)
    if raw in {"Mr", "Miss", "Mrs", "Master"}:
        return raw
    if raw in {"Dr", "Rev", "Col", "Major", "Capt"}:
        return "Officer"
    return "Royalty/Rare"


def main() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    y = tr["Survived"].astype(int)
    n_tr, n_te = len(tr), len(te)

    full = pd.concat([tr.drop(columns=["Survived"]), te], ignore_index=True)
    full["Title"] = full["Name"].map(extract_title)
    full["Surname"] = full["Name"].str.split(",").str[0].str.strip()
    full["FamilySize"] = full["SibSp"] + full["Parch"] + 1
    full["TicketGroupSize"] = full.groupby("Ticket")["PassengerId"].transform("count")
    full["FarePerPerson"] = full["Fare"] / full["TicketGroupSize"].clip(lower=1)
    full["Deck"] = full["Cabin"].fillna("Unknown").astype(str).str[0]
    full.loc[full["Cabin"].isna(), "Deck"] = "Missing"
    full["HasCabin"] = full["Cabin"].notna().astype(int)

    tr_f = full.iloc[:n_tr].copy()
    tr_f["y"] = y.to_numpy()
    te_f = full.iloc[n_tr:].copy()

    # Missingness
    cols = [c for c in te.columns if c != "PassengerId"]
    miss_tr = tr[cols].isna().mean() * 100
    miss_te = te[cols].isna().mean() * 100
    miss_any = sorted(set(miss_tr[miss_tr > 0].index) | set(miss_te[miss_te > 0].index))

    # Ticket / Surname overlap between train and test
    tr_tickets = set(tr["Ticket"])
    te_tickets = set(te["Ticket"])
    shared_tickets = len(tr_tickets & te_tickets)
    te_in_tr_ticket = int(te["Ticket"].isin(tr_tickets).sum())

    tr_surnames = set(tr_f["Surname"])
    te_surnames = set(te_f["Surname"])
    shared_surnames = len(tr_surnames & te_surnames)
    te_in_tr_surname = int(te_f["Surname"].isin(tr_surnames).sum())

    # Ticket-group homogeneity for women+boys in train
    tr_wc = tr_f[(tr_f["Sex"] == "female") | (tr_f["Title"] == "Master")]
    tg = tr_wc.groupby("Ticket")["y"].agg(["count", "nunique", "mean"])
    tg_multi = tg[tg["count"] >= 2]
    tg_homog_pct = 100.0 * (tg_multi["nunique"] == 1).mean()

    # Discrepancy between TicketGroupSize and FamilySize
    diff_t_f = int((full["TicketGroupSize"] != full["FamilySize"]).sum())

    # ---------------- Plot 1: Target, Missingness, Title survival ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    pos_cnt, neg_cnt = int(y.sum()), int((1 - y).sum())
    bars = axes[0].bar(["Died (0)", "Survived (1)"], [neg_cnt, pos_cnt], color=["#E45756", "#54A24B"], width=0.55)
    axes[0].set_title("Train Target Balance")
    axes[0].set_ylabel("Passengers")
    axes[0].set_ylim(0, neg_cnt * 1.18)
    for b, c in zip(bars, [neg_cnt, pos_cnt]):
        axes[0].text(b.get_x() + b.get_width() / 2, c + 12, f"{c}\n({100*c/n_tr:.1f}%)", ha="center", va="bottom", fontsize=8.5)

    xm = np.arange(len(miss_any))
    axes[1].bar(xm - 0.19, miss_tr[miss_any].values, 0.36, label="Train", color="#4C78A8")
    axes[1].bar(xm + 0.19, miss_te[miss_any].values, 0.36, label="Test", color="#F58518")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(miss_any)
    axes[1].set_ylabel("Missing (%)")
    axes[1].set_title("Missingness: Train vs Test")
    axes[1].legend(frameon=False, fontsize=8)
    for i, c in enumerate(miss_any):
        axes[1].text(i - 0.19, miss_tr[c] + 1.2, f"{miss_tr[c]:.1f}%", ha="center", fontsize=7.5)
        axes[1].text(i + 0.19, miss_te[c] + 1.2, f"{miss_te[c]:.1f}%", ha="center", fontsize=7.5)
    axes[1].set_ylim(0, 92)

    t_grp = tr_f.groupby("Title")["y"].agg(["count", "mean"]).sort_values("mean")
    yt = np.arange(len(t_grp))
    bt = axes[2].barh(yt, t_grp["mean"].values, color="#4C78A8", height=0.62)
    axes[2].set_yticks(yt)
    axes[2].set_yticklabels([f"{k} (n={int(n)})" for k, n in zip(t_grp.index, t_grp["count"])], fontsize=8.5)
    axes[2].set_xlim(0, 1.05)
    axes[2].set_xlabel("Survival rate")
    axes[2].set_title("Survival Rate by Title")
    for b, m in zip(bt, t_grp["mean"]):
        axes[2].text(m + 0.02, b.get_y() + b.get_height() / 2, f"{m:.2f}", va="center", fontsize=8)

    fig.tight_layout(pad=1.6)
    p1 = EDA_DIR / "01_target_missing_title.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)

    # ---------------- Plot 2: Sex × Pclass × Group/Age survival ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # 2a: Sex/Master × Pclass
    role = np.where(tr_f["Title"] == "Master", "Boy (Master)", np.where(tr_f["Sex"] == "female", "Female", "Adult Male"))
    tr_f["Role"] = role
    piv = tr_f.pivot_table(index="Role", columns="Pclass", values="y", aggfunc="mean").reindex(["Female", "Boy (Master)", "Adult Male"])
    piv_n = tr_f.pivot_table(index="Role", columns="Pclass", values="y", aggfunc="count").reindex(["Female", "Boy (Master)", "Adult Male"])
    xr = np.arange(3)
    w = 0.26
    for idx, (pc, col) in enumerate([(1, "#54A24B"), (2, "#4C78A8"), (3, "#E45756")]):
        vals = piv[pc].fillna(0).values
        bs = axes[0].bar(xr + (idx - 1) * w, vals, w, label=f"Pclass {pc}", color=col)
        for b, v, cnt in zip(bs, vals, piv_n[pc].fillna(0).values):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}\n({int(cnt)})", ha="center", va="bottom", fontsize=6.5)
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels(["Female", "Boy\n(Master)", "Adult\nMale"])
    axes[0].set_ylim(0, 1.18)
    axes[0].set_ylabel("Survival rate")
    axes[0].set_title("Survival: Role × Pclass")
    axes[0].legend(frameon=False, fontsize=7.8)

    # 2b: TicketGroupSize vs FamilySize survival
    tr_f["TG_c"] = tr_f["TicketGroupSize"].clip(upper=7)
    tr_f["FS_c"] = tr_f["FamilySize"].clip(upper=7)
    gtg = tr_f.groupby("TG_c")["y"].mean()
    gfs = tr_f.groupby("FS_c")["y"].mean()
    axes[1].plot(gtg.index, gtg.values, marker="o", linewidth=2, label="TicketGroupSize", color="#4C78A8")
    axes[1].plot(gfs.index, gfs.values, marker="s", linewidth=2, linestyle="--", label="FamilySize (SibSp+Parch+1)", color="#F58518")
    axes[1].set_xticks(range(1, 8))
    axes[1].set_xticklabels([str(i) if i < 7 else "7+" for i in range(1, 8)])
    axes[1].set_ylim(0, 0.9)
    axes[1].set_xlabel("Group size")
    axes[1].set_ylabel("Survival rate")
    axes[1].set_title("Survival vs Group Size")
    axes[1].legend(frameon=False, fontsize=8)

    # 2c: Age distribution (train vs test)
    axes[2].hist(tr["Age"].dropna(), bins=25, density=True, alpha=0.55, label="Train", color="#4C78A8")
    axes[2].hist(te["Age"].dropna(), bins=25, density=True, alpha=0.55, label="Test", color="#F58518")
    axes[2].set_xlabel("Age")
    axes[2].set_ylabel("Density")
    axes[2].set_title("Age Distribution: Train vs Test")
    axes[2].legend(frameon=False, fontsize=8)

    fig.tight_layout(pad=1.6)
    p2 = EDA_DIR / "02_role_pclass_groups_age.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)

    # ---------------- Plot 3: Cabin Deck & Fare per person ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    decks = ["A", "B", "C", "D", "E", "F", "G", "T", "Missing"]
    dg = tr_f.groupby("Deck")["y"].agg(["count", "mean"]).reindex(decks).dropna(subset=["count"])
    xd = np.arange(len(dg))
    bd = axes[0].bar(xd, dg["mean"].values, color=["#E45756" if k == "Missing" else "#54A24B" for k in dg.index], width=0.62)
    axes[0].set_xticks(xd)
    axes[0].set_xticklabels(dg.index, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Survival rate")
    axes[0].set_title("Survival by Cabin Deck")
    for b, cnt, m in zip(bd, dg["count"], dg["mean"]):
        axes[0].text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.2f}\n({int(cnt)})", ha="center", va="bottom", fontsize=6.8)

    # 3b: FarePerPerson log1p by survival
    for t, lbl, col in [(0, "Died", "#E45756"), (1, "Survived", "#54A24B")]:
        axes[1].hist(np.log1p(tr_f.loc[tr_f["y"] == t, "FarePerPerson"].fillna(0)), bins=25, density=True, alpha=0.55, label=lbl, color=col)
    axes[1].set_xlabel("log1p(Fare / TicketGroupSize)")
    axes[1].set_title("Fare Per Person by Survival")
    axes[1].legend(frameon=False, fontsize=8)

    # 3c: FarePerPerson vs Fare/FamilySize for Pclass 3
    p3_tr = tr_f[tr_f["Pclass"] == 3].copy()
    p3_tr["FPP_bin"] = pd.qcut(p3_tr["FarePerPerson"], q=5, duplicates="drop")
    fg = p3_tr.groupby("FPP_bin", observed=False)["y"].agg(["count", "mean"])
    xf = np.arange(len(fg))
    bf = axes[2].bar(xf, fg["mean"].values, color="#4C78A8", width=0.58)
    axes[2].set_xticks(xf)
    axes[2].set_xticklabels([f"Q{i+1}" for i in range(len(fg))])
    axes[2].set_ylim(0, 0.55)
    axes[2].set_xlabel("FarePerPerson quintile (Pclass 3)")
    axes[2].set_ylabel("Survival rate")
    axes[2].set_title("Pclass 3: Fare/Person vs Survival")
    for b, cnt, m in zip(bf, fg["count"], fg["mean"]):
        axes[2].text(b.get_x() + b.get_width() / 2, m + 0.015, f"{m:.2f}\n({int(cnt)})", ha="center", va="bottom", fontsize=7.8)

    fig.tight_layout(pad=1.6)
    p3 = EDA_DIR / "03_cabin_deck_fare_per_person.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)

    # Gender & shift stats
    fem_tr, fem_te = (tr["Sex"] == "female").mean(), (te["Sex"] == "female").mean()
    pc3_tr, pc3_te = (tr["Pclass"] == 3).mean(), (te["Pclass"] == 3).mean()
    hc_1 = tr_f.loc[tr_f["HasCabin"] == 1, "y"].mean()
    hc_0 = tr_f.loc[tr_f["HasCabin"] == 0, "y"].mean()
    gender_acc = ((tr["Sex"] == "female").astype(int) == y).mean()

    md = f"""# EDA Summary — `titanic` (Honest, Competition Data Only)

## Dataset & Target
- **Shapes:** train `{n_tr} × {tr.shape[1]}`, test `{n_te} × {te.shape[1]}`. Very small dataset — high risk of overfitting to CV/threshold/blend weights!
- **Target balance:** `{pos_cnt}` survived (`{100*pos_cnt/n_tr:.2f}%`) vs `{neg_cnt}` died (`{100*neg_cnt/n_tr:.2f}%`). Gender baseline accuracy = `{gender_acc:.5f}`.
- **Train vs test shift:** minor — female share `{fem_tr:.3f}` vs `{fem_te:.3f}`, Pclass 3 share `{pc3_tr:.3f}` vs `{pc3_te:.3f}`, mean Age `{tr['Age'].mean():.2f}` vs `{te['Age'].mean():.2f}`, mean Fare `{tr['Fare'].mean():.2f}` vs `{te['Fare'].mean():.2f}`.
- **Missingness (train vs test):** `Cabin` `{miss_tr['Cabin']:.1f}%` vs `{miss_te['Cabin']:.1f}%`, `Age` `{miss_tr['Age']:.1f}%` vs `{miss_te['Age']:.1f}%`, `Embarked` `{miss_tr['Embarked']:.2f}%` vs `0.0%`, `Fare` `0.0%` vs `{miss_te['Fare']:.2f}%` (1 test row).

## Key Survival Signals
- **Role × Pclass (dominant hierarchy):**
  - `Female`: Pclass 1 = `{piv.loc['Female',1]:.3f}`, Pclass 2 = `{piv.loc['Female',2]:.3f}`, Pclass 3 = `{piv.loc['Female',3]:.3f}` (the uncertain core!).
  - `Boy (Master)`: Pclass 1 = `{piv.loc['Boy (Master)',1]:.3f}`, Pclass 2 = `{piv.loc['Boy (Master)',2]:.3f}`, Pclass 3 = `{piv.loc['Boy (Master)',3]:.3f}` (100% survival in Pclass 1–2!).
  - `Adult Male`: Pclass 1 = `{piv.loc['Adult Male',1]:.3f}`, Pclass 2 = `{piv.loc['Adult Male',2]:.3f}`, Pclass 3 = `{piv.loc['Adult Male',3]:.3f}`.
- **Title:** separates `Master` (boys) and `Mr` (adult men) cleanly even when `Age` is missing (`~20%` of rows).
- **Cabin missingness & Deck:** `HasCabin == 1` survival = `{hc_1:.3f}` vs `HasCabin == 0` = `{hc_0:.3f}` (`{hc_1-hc_0:+.3f}`). Decks `B, D, E` exceed `0.73`.
- **Ticket group vs FamilySize:** `TicketGroupSize != FamilySize` for **`{diff_t_f}`** passengers out of `{len(full)}` (`{100*diff_t_f/len(full):.1f}%`) because shared tickets include friends/servants/nannies, and some families split tickets.
  - Therefore `FarePerPerson = Fare / TicketGroupSize` is far more accurate than `Fare / FamilySize` (which was used in prior `train_v3.py`!).
- **Group size non-linearity:** solo (`1`) and large groups (`5+`) suffer sharp survival drops; small groups (`2–4`) peak near `0.58–0.72`.

## Woman-Child-Group (WCG) Structure (Honest Train-Only)
- **Train ∩ Test overlap:** `{shared_tickets}` shared `Ticket`s covering `{te_in_tr_ticket}` test rows (`{100*te_in_tr_ticket/n_te:.1f}%`); `{shared_surnames}` shared `Surname`s covering `{te_in_tr_surname}` test rows (`{100*te_in_tr_surname/n_te:.1f}%`).
- **Within-ticket homogeneity (women & boys, `n >= 2` in train):** **`{tg_homog_pct:.2f}%`** of multi-WC-member tickets (`{len(tg_multi)}` tickets) either *all survived* or *all died*! This explains why Deotte-style WCG dominates pure tabular ML on Titanic.
- **CV caveat:** Because `{100*te_in_tr_ticket/n_te:.1f}%` of test passengers share a ticket with train passengers, `StratifiedGroupKFold` (grouped by ticket) slightly *underestimates* WCG performance on the actual test set, while standard `StratifiedKFold` can slightly *overestimate* ML models that overfit ticket/fare. We report **both** repeated `10×5-fold StratifiedKFold` and `StratifiedGroupKFold(5)`!

## Modeling Plan (`src/train_eda_v2.py`)
1. Fix `FarePerPerson = Fare / TicketGroupSize` (plus keep `Fare / FamilySize` and `LogFarePerPerson`).
2. Group-based `Age` imputation (`Title × Pclass` median fitted strictly inside train fold).
3. Clean WCG (Woman-Child-Group) group ID (`Surname` + `Pclass` + `Ticket[:-1]` + `Fare` + `Embarked` + exact shared `Ticket` for non-family companions) — compute WCG group survival rates **strictly from training folds only** (with LOO inside train).
4. Heavily regularized ensemble (`LogReg`, `SVC(RBF)`, `CatBoost(CPU)`, `LightGBM`, `RandomForest`, `ExtraTrees`) evaluated with **repeated 10×5-fold StratifiedKFold** AND `StratifiedGroupKFold(5)`.
5. Compare pure ML ensemble vs pure WCG vs honest Deotte-style WCG+ML hybrid (using ML only for uncertain Pclass 3 women/boys without homogeneous WCG evidence, with fixed conservative threshold — no greedy simplex search on 891 rows!).
6. Compare directly to prior best local CV (`0.84736` WCG LOO / `0.84848` p23+boyfam / `0.85297` ensemble OOF) and prior best public LB (`0.81339`).

## Generated Plots
- `{p1}`
- `{p2}`
- `{p3}`
"""
    SUMMARY_PATH.write_text(md, encoding="utf-8")
    print(f"Saved 3 plots to {EDA_DIR} and summary to {SUMMARY_PATH}")
    print(f"shared_tickets={shared_tickets} ({te_in_tr_ticket} test rows), wc_ticket_homog={tg_homog_pct:.2f}% ({len(tg_multi)} tickets)")
    print(f"diff(TicketGroupSize, FamilySize)={diff_t_f}/{len(full)}")


if __name__ == "__main__":
    main()
