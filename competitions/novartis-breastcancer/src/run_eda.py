"""Comprehensive, reproducible EDA for Novartis Breast Cancer Progression Prediction.

Generates:
  - competitions/novartis-breastcancer/reports/eda/01_survival_overview.png
  - competitions/novartis-breastcancer/reports/eda/02_missingness_and_tables.png
  - competitions/novartis-breastcancer/reports/eda/03_univariate_cindex.png
  - competitions/novartis-breastcancer/reports/eda/04_study_shift_and_recording.png
  - competitions/novartis-breastcancer/reports/eda/05_longitudinal_coverage.png
  - competitions/novartis-breastcancer/reports/eda_summary.md
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_DIR = ROOT / "reports" / "eda"
OUT_MD = ROOT / "reports" / "eda_summary.md"

sys.path.insert(0, str(ROOT / "src"))
from metrics import concordance_index  # noqa: E402

# Styling
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#e4e4e4",
        "grid.linewidth": 0.6,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#dddddd",
        "legend.fontsize": 8.5,
    }
)

PAL = {
    "blue": "#1f5a96",
    "teal": "#1b9e77",
    "orange": "#d95f02",
    "red": "#c0392b",
    "purple": "#7570b3",
    "slate": "#5c6b73",
    "gold": "#c99700",
    "pink": "#c44569",
}

SPARSE_PREFIXES = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
SUB_TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
DAY_COLS = {
    "VS": ["VSTESTDAY"],
    "ECOG": ["ECOGDAY"],
    "ECG": ["ECGDAY"],
    "QS1": ["QSDAY"],
    "QS2": ["QSDAY"],
    "PriorMED": ["PTMEDSTARTDAY", "PTMEDENDDAY"],
    "PriorRAD": ["RADIOSTARTDAY", "RADIOENDDAY"],
    "PriorSUR": ["SURGERYDAY"],
}


def km_curve(times: np.ndarray, events: np.ndarray):
    """Return step arrays (t, s, lo, hi, n_at_risk) using Greenwood 95% CI."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    order = np.argsort(t)
    t, e = t[order], e[order]
    uniq = np.unique(t)
    ts = [99.0]
    ss = [1.0]
    los = [1.0]
    his = [1.0]
    ns = [len(t)]
    s = 1.0
    var_sum = 0.0
    for ut in uniq:
        at_risk = int(np.sum(t >= ut))
        d = int(np.sum((t == ut) & (e == 1)))
        if d > 0 and at_risk > 0:
            s *= 1.0 - d / at_risk
            if at_risk > d:
                var_sum += d / (at_risk * (at_risk - d))
            se = s * np.sqrt(var_sum)
            ts.append(float(ut))
            ss.append(s)
            los.append(max(0.0, s - 1.96 * se))
            his.append(min(1.0, s + 1.96 * se))
            ns.append(at_risk)
    # extend to max observed time
    if len(t) > 0 and ts[-1] < t.max():
        ts.append(float(t.max()))
        ss.append(ss[-1])
        los.append(los[-1])
        his.append(his[-1])
        ns.append(int(np.sum(t >= t.max())))
    return np.array(ts), np.array(ss), np.array(los), np.array(his), np.array(ns)


def km_median(times: np.ndarray, events: np.ndarray) -> float | None:
    ts, ss, _, _, _ = km_curve(times, events)
    idx = np.where(ss <= 0.5)[0]
    return float(ts[idx[0]]) if len(idx) > 0 else None


def km_at(times: np.ndarray, events: np.ndarray, horizon: float) -> float:
    ts, ss, _, _, _ = km_curve(times, events)
    idx = np.where(ts <= horizon)[0]
    return float(ss[idx[-1]]) if len(idx) > 0 else 1.0


def cindex_obs(times: np.ndarray, events: np.ndarray, vals: np.ndarray) -> float:
    m = np.isfinite(vals)
    if m.sum() < 10 or events[m].sum() < 5 or np.std(vals[m]) < 1e-12:
        return 0.5
    return float(concordance_index(times[m], events[m], vals[m]))


def plot_01_survival(tr: pd.DataFrame, stats: dict) -> None:
    T = tr["PROGRESSDAY"].values.astype(float)
    E = tr["PROGRESS"].values.astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=180)
    fig.suptitle(
        "Novartis Breast Cancer — Survival & Censoring Overview (Train n = 1,146, Day-99 Landmark)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Event vs Censored histogram
    ax = axes[0, 0]
    bins = np.linspace(100, 2600, 26)
    ax.hist(T[E == 1], bins=bins, alpha=0.72, color=PAL["red"], label=f"Progressed (n={E.sum()}, {E.mean():.1%})")
    ax.hist(
        T[E == 0],
        bins=bins,
        alpha=0.58,
        color=PAL["blue"],
        label=f"Censored (n={(E == 0).sum()}, {(1 - E.mean()):.1%})",
    )
    ax.axvline(np.median(T[E == 1]), color=PAL["red"], ls="--", lw=1.4, label=f"Event med = {np.median(T[E == 1]):.0f}d")
    ax.axvline(
        np.median(T[E == 0]), color=PAL["blue"], ls="--", lw=1.4, label=f"Cens med = {np.median(T[E == 0]):.0f}d"
    )
    ax.axvline(99, color="#333333", ls=":", lw=1.2)
    ax.set_title("A. PROGRESSDAY Distribution: Events vs Censored")
    ax.set_xlabel("Days from Treatment Start (min observed = 100)")
    ax.set_ylabel("Patients")
    ax.legend(loc="upper right", fontsize=8)

    # Panel B: Overall KM with 95% CI + Reverse KM (follow-up)
    ax = axes[0, 1]
    ts, ss, lo, hi, _ = km_curve(T, E)
    ax.step(ts, ss, where="post", color=PAL["blue"], lw=2.2, label="PFS KM (95% CI)")
    ax.fill_between(ts, lo, hi, step="post", color=PAL["blue"], alpha=0.18)

    cts, css, _, _, _ = km_curve(T, 1 - E)
    ax.step(cts, css, where="post", color=PAL["slate"], lw=1.5, ls="--", label="Reverse KM (follow-up)")

    med_pfs = km_median(T, E)
    med_fu = km_median(T, 1 - E)
    stats["km_median_pfs"] = med_pfs
    stats["km_median_fu"] = med_fu
    stats["km_1y"] = km_at(T, E, 365)
    stats["km_2y"] = km_at(T, E, 730)
    stats["km_3y"] = km_at(T, E, 1095)
    stats["km_5y"] = km_at(T, E, 1825)

    if med_pfs is not None:
        ax.axhline(0.5, color="#888888", ls=":", lw=1)
        ax.axvline(med_pfs, color=PAL["blue"], ls=":", lw=1.2)
        ax.annotate(
            f"Med PFS = {med_pfs:.0f}d\n({med_pfs/30.44:.1f} mo)",
            xy=(med_pfs, 0.5),
            xytext=(med_pfs + 160, 0.58),
            arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=1),
            fontsize=8.5,
            color=PAL["blue"],
            fontweight="bold",
        )
    # Number at risk strip along bottom
    risk_days = [100, 365, 730, 1095, 1460, 1825, 2190]
    risk_counts = [int(np.sum(T >= d)) for d in risk_days]
    stats["at_risk"] = dict(zip(risk_days, risk_counts))
    ax.text(
        0.02,
        0.03,
        "At risk: " + " | ".join(f"{d}d:{c}" for d, c in zip(risk_days, risk_counts)),
        transform=ax.transAxes,
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9),
    )
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlim(80, 2580)
    ax.set_title(f"B. Overall Kaplan–Meier PFS (Med Follow-up = {med_fu:.0f}d)")
    ax.set_xlabel("Days from Treatment Start")
    ax.set_ylabel("Survival / Follow-up Probability")
    ax.legend(loc="upper right")

    # Panel C: Stratified KM by top metastatic site indicator (METALOC4) vs single-site METALOC2
    ax = axes[1, 0]
    n_meta = tr[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1)
    pheno = np.where(
        tr["METALOC4"] == 1,
        "METALOC4 = 1 (highest-risk site)",
        np.where((tr["METALOC2"] == 1) & (n_meta == 1), "METALOC2 only (single site)", "Other"),
    )
    for label, col in [
        ("METALOC2 only (single site)", PAL["teal"]),
        ("Other", PAL["blue"]),
        ("METALOC4 = 1 (highest-risk site)", PAL["red"]),
    ]:
        m = pheno == label
        ts_g, ss_g, _, _, _ = km_curve(T[m], E[m])
        med_g = km_median(T[m], E[m])
        med_txt = f"{med_g:.0f}d" if med_g else ">max"
        ax.step(ts_g, ss_g, where="post", lw=2.0, color=col, label=f"{label} (n={m.sum()}, med={med_txt})")
    ax.set_ylim(0, 1.04)
    ax.set_xlim(80, 2580)
    ax.set_title("C. KM by Metastatic Site (METALOC4 vs METALOC2-Only)")
    ax.set_xlabel("Days from Treatment Start")
    ax.set_ylabel("Progression-Free Probability")
    ax.legend(loc="upper right", fontsize=8)

    # Panel D: Stratified KM by MENOSTAT & Therapy backbone (RCT-relevant cohorts)
    ax = axes[1, 1]
    groups = [
        ("Postmeno (MENOSTAT=2)", tr["MENOSTAT"] == 2, PAL["blue"], "-"),
        ("Premeno (MENOSTAT=1)", tr["MENOSTAT"] == 1, PAL["orange"], "-"),
        ("De novo (STAGEINIT=8)", tr["STAGEINIT"] == 8, PAL["teal"], "--"),
        ("Recurrent (STAGEINIT<8)", tr["STAGEINIT"].notna() & (tr["STAGEINIT"] < 8), PAL["purple"], "--"),
    ]
    for label, mask, col, ls in groups:
        m = mask.values
        ts_g, ss_g, _, _, _ = km_curve(T[m], E[m])
        med_g = km_median(T[m], E[m])
        med_txt = f"{med_g:.0f}d" if med_g else ">max"
        ax.step(ts_g, ss_g, where="post", lw=1.9, color=col, ls=ls, label=f"{label} (n={m.sum()}, med={med_txt})")
    ax.set_ylim(0, 1.04)
    ax.set_xlim(80, 2580)
    ax.set_title("D. KM by Menopausal Status & De Novo vs Recurrent")
    ax.set_xlabel("Days from Treatment Start")
    ax.set_ylabel("Progression-Free Probability")
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_DIR / "01_survival_overview.png")
    plt.close(fig)


def plot_02_missingness(tr: pd.DataFrame, tables: dict[str, pd.DataFrame], stats: dict) -> None:
    n_tr = len(tr)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.6), dpi=180, gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})
    fig.suptitle(
        "Table Coverage, Baseline Missingness & Sparse MedDRA/ATC Groups (Train n = 1,146)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Sub-table patient coverage & row counts
    ax = axes[0]
    tbl_names = list(SUB_TABLES)
    cov = [tables[t]["USUBJID"].nunique() / n_tr * 100 for t in tbl_names]
    rows = [len(tables[t]) for t in tbl_names]
    colors = [PAL["blue"] if not t.startswith("Prior") else PAL["orange"] for t in tbl_names]
    y = np.arange(len(tbl_names))[::-1]
    bars = ax.barh(y, cov, color=colors, alpha=0.88, height=0.68)
    ax.set_yticks(y)
    ax.set_yticklabels(tbl_names)
    ax.set_xlim(0, 148)
    ax.set_xlabel("Unique Train Patients Covered (%)")
    ax.set_title("A. Sub-Table Coverage & Row Count")
    for yi, c, r in zip(y, cov, rows):
        ax.text(c + 2.0, yi, f"{c:.1f}% ({r:,})", va="center", fontsize=8.0)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=PAL["blue"], alpha=0.88, label="On-study (<=Day 99)"),
            Patch(facecolor=PAL["orange"], alpha=0.88, label="Prior history"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=7.4,
    )

    # Panel B: Core baseline column missingness (all with >0% + a few key 0% columns)
    ax = axes[1]
    feat_cols = [c for c in tr.columns if c not in ("USUBJID", "PROGRESS", "PROGRESSDAY")]
    core = [c for c in feat_cols if not c.startswith(SPARSE_PREFIXES)]
    na_core = tr[core].isna().mean() * 100
    na_nonzero = na_core[na_core > 0].sort_values(ascending=True)
    # Append 3 key complete columns for contrast
    show = pd.concat([pd.Series({"STAGEINITDAY": 0.0, "AGEGROUP": 0.0, "METALOC5": 0.0}), na_nonzero])
    cols_bar = [PAL["teal"] if v == 0 else (PAL["red"] if v > 15 else PAL["blue"]) for v in show.values]
    y2 = np.arange(len(show))
    ax.barh(y2, show.values, color=cols_bar, alpha=0.88, height=0.7)
    ax.set_yticks(y2)
    ax.set_yticklabels(show.index, fontsize=8.5)
    ax.set_xlim(0, max(show.values) * 1.22)
    ax.set_xlabel("Missing Rate in Train (%)")
    ax.set_title("B. Core Baseline Column Missingness")
    for yi, v in zip(y2, show.values):
        ax.text(v + 0.9, yi, f"{v:.1f}%", va="center", fontsize=8)
    stats["core_na"] = {k: round(float(v), 2) for k, v in na_nonzero.sort_values(ascending=False).items()}

    # Panel C: Sparse MedDRA/ATC group summary (total vs active vs >=20 pos)
    ax = axes[2]
    grp_names = [p.rstrip("_") for p in SPARSE_PREFIXES]
    totals, actives, ge20, na_means = [], [], [], []
    grp_records = []
    for p in SPARSE_PREFIXES:
        cols = [c for c in feat_cols if c.startswith(p)]
        nnz = (tr[cols].fillna(0) > 0).sum()
        tot = len(cols)
        act = int((nnz > 0).sum())
        g20 = int((nnz >= 20).sum())
        nm = float(tr[cols].isna().mean().mean() * 100)
        totals.append(tot)
        actives.append(act)
        ge20.append(g20)
        na_means.append(nm)
        grp_records.append((p.rstrip("_"), tot, act, g20, int((nnz >= 50).sum()), nm))
    stats["sparse_groups"] = grp_records
    x = np.arange(len(grp_names))
    w = 0.27
    ax.bar(x - w, totals, width=w, color="#cfd8dc", edgecolor="#78909c", label="Total cols")
    ax.bar(x, actives, width=w, color=PAL["blue"], label="Active (>0 pos)")
    ax.bar(x + w, ge20, width=w, color=PAL["teal"], label=">=20 positives")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n{nm:.0f}%\nNA" for g, nm in zip(grp_names, na_means)], fontsize=7.2)
    ax.set_ylabel("Number of Columns")
    ax.set_title("C. Sparse MedDRA / ATC (263 cols)")
    ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout(rect=[0, 0, 0.99, 0.94])
    fig.savefig(OUT_DIR / "02_missingness_and_tables.png")
    plt.close(fig)


def plot_03_univariate_cindex(tr: pd.DataFrame, tables: dict[str, pd.DataFrame], stats: dict) -> None:
    T = tr["PROGRESSDAY"].values.astype(float)
    E = tr["PROGRESS"].values.astype(int)

    # Combine raw train.csv features + simple interpretable engineered summaries
    df_eval = tr.drop(columns=["USUBJID", "PROGRESS", "PROGRESSDAY"]).copy()
    n_meta = tr[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1)
    df_eval["*n_meta_sites"] = n_meta
    df_eval["*bone_only_meta2"] = ((tr["METALOC2"] == 1) & (n_meta == 1)).astype(float)
    df_eval["*de_novo_stage8"] = (tr["STAGEINIT"] == 8).astype(float)
    df_eval["*histgrad_ge3"] = tr["HISTGRAD"].isin([3.0, 4.0]).astype(float)
    df_eval["*aeacnrib_any"] = tr["AEACNRIB"].notna().astype(float)

    # Simple sub-table summaries (mean/last/max)
    ecog = tables["ECOG"].sort_values("ECOGDAY")
    ecog_last = ecog.groupby("USUBJID")["ECOG"].last()
    ecog_max = ecog.groupby("USUBJID")["ECOG"].max()
    df_eval["*ECOG_last"] = tr["USUBJID"].map(ecog_last)
    df_eval["*ECOG_max"] = tr["USUBJID"].map(ecog_max)

    vs = tables["VS"].sort_values("VSTESTDAY")
    df_eval["*VS_HR_mean"] = tr["USUBJID"].map(vs.groupby("USUBJID")["HRTRATE"].mean())
    wt_first = vs.dropna(subset=["WEIGHT"]).groupby("USUBJID").first()
    wt_last = vs.dropna(subset=["WEIGHT"]).groupby("USUBJID").last()
    wt_pct = (wt_last["WEIGHT"] - wt_first["WEIGHT"]) / wt_first["WEIGHT"] * 100
    wt_pct = wt_pct.where((wt_last["VSTESTDAY"] - wt_first["VSTESTDAY"]) >= 28)
    df_eval["*VS_wt_pct_chg"] = tr["USUBJID"].map(wt_pct)

    ecg = tables["ECG"]
    df_eval["*ECG_HR_mean"] = tr["USUBJID"].map(ecg.groupby("USUBJID")["EGHEARTRAT"].mean())
    df_eval["*ECG_RR_mean"] = tr["USUBJID"].map(ecg.groupby("USUBJID")["RRINTERV"].mean())

    qs1 = tables["QS1"].sort_values("QSDAY")
    df_eval["*QS1_SCORE1_last"] = tr["USUBJID"].map(qs1.groupby("USUBJID")["SCORE1"].last())
    df_eval["*QS1_SCORE2_last"] = tr["USUBJID"].map(qs1.groupby("USUBJID")["SCORE2"].last())
    df_eval["*QS1_SCORE3_last"] = tr["USUBJID"].map(qs1.groupby("USUBJID")["SCORE3"].last())
    qs2 = tables["QS2"].sort_values("QSDAY")
    df_eval["*QS2_SCORE4_last"] = tr["USUBJID"].map(qs2.groupby("USUBJID")["SCORE4"].last())
    df_eval["*n_PriorMED"] = tr["USUBJID"].map(tables["PriorMED"].groupby("USUBJID").size()).fillna(0.0)
    df_eval["*n_PriorRAD"] = tr["USUBJID"].map(tables["PriorRAD"].groupby("USUBJID").size()).fillna(0.0)

    rows_raw = []
    for c in df_eval.columns:
        vals = df_eval[c].values.astype(float)
        if np.nanstd(vals) < 1e-12:
            continue
        obs_pct = float(np.isfinite(vals).mean() * 100)
        # For sparse MedDRA/ATC flags (NaN when count==0), evaluate fillna(0) too
        is_sparse = c.startswith(SPARSE_PREFIXES)
        ci = cindex_obs(T, E, np.nan_to_num(vals, nan=0.0)) if is_sparse else cindex_obs(T, E, vals)
        rows_raw.append(
            {
                "feature": c,
                "c_index": ci,
                "delta": ci - 0.5,
                "abs_delta": abs(ci - 0.5),
                "obs_pct": obs_pct,
                "is_derived": c.startswith("*"),
                "is_sparse": is_sparse,
            }
        )
    df_ci = pd.DataFrame(rows_raw).sort_values("abs_delta", ascending=False)
    stats["top_univariate_all"] = df_ci.head(25).to_dict(orient="records")
    stats["top_univariate_raw"] = df_ci[~df_ci["is_derived"]].head(20).to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 7.0), dpi=180)
    fig.suptitle(
        "Univariate Harrell's C-index (C > 0.5 = Higher Risk / Faster Progression; C < 0.5 = Protective)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    for ax, sub_df, title in [
        (axes[0], df_ci[~df_ci["is_derived"]].head(20).iloc[::-1], "A. Top 20 Raw train.csv Features"),
        (axes[1], df_ci.head(22).iloc[::-1], "B. Top 22 Overall (Incl. *Sub-Table Summaries)"),
    ]:
        y = np.arange(len(sub_df))
        colors = [PAL["red"] if d > 0 else PAL["teal"] for d in sub_df["delta"]]
        ax.barh(y, sub_df["delta"], color=colors, alpha=0.86, height=0.72)
        ax.axvline(0, color="#333333", lw=1.0)
        labels = [
            f"{f} ({p:.0f}%)" if (not sp and p < 99.5) else f
            for f, p, sp in zip(sub_df["feature"], sub_df["obs_pct"], sub_df["is_sparse"])
        ]
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.3)
        lim = max(0.11, float(sub_df["abs_delta"].max()) * 1.32)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("C-index - 0.50")
        ax.set_title(title)
        for yi, d, ci in zip(y, sub_df["delta"], sub_df["c_index"]):
            ha = "left" if d >= 0 else "right"
            off = 0.0025 if d >= 0 else -0.0025
            ax.text(d + off, yi, f"{ci:.3f}", va="center", ha=ha, fontsize=7.6)

    fig.text(
        0.5,
        0.008,
        "Red = risk (higher -> worse PFS)   |   Teal = protective (higher -> better PFS)   |   (%) = non-null coverage when <100%",
        ha="center",
        fontsize=8.3,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.028, 1, 0.945])
    fig.savefig(OUT_DIR / "03_univariate_cindex.png")
    plt.close(fig)


def plot_04_shift_and_recording(tr: pd.DataFrame, te: pd.DataFrame, tables: dict[str, pd.DataFrame], stats: dict) -> None:
    T = tr["PROGRESSDAY"].values.astype(float)
    E = tr["PROGRESS"].values.astype(int)

    # Build per-patient recording counts & presence
    rec = pd.DataFrame({"USUBJID": tr["USUBJID"]})
    for c in ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]:
        rec[c] = tr[c].fillna(0).values
    dup_info = {}
    for t in SUB_TABLES:
        df = tables[t]
        cnt = tr["USUBJID"].map(df.groupby("USUBJID").size()).fillna(0)
        rec[f"n_{t}"] = cnt.values
        dcol = DAY_COLS[t][0]
        if not t.startswith("Prior"):
            same_day = int(df.duplicated(subset=["USUBJID", dcol]).sum())
            n_sub_dup = int(df[df.duplicated(subset=["USUBJID", dcol], keep=False)]["USUBJID"].nunique())
            dup_info[t] = (same_day, n_sub_dup)
    stats["same_day_dups"] = dup_info

    # Modality completeness across 5 on-study tables
    on_study = ["VS", "ECOG", "ECG", "QS1", "QS2"]
    rec["n_modalities"] = sum((rec[f"n_{t}"] > 0).astype(int) for t in on_study)
    stats["modality_counts"] = rec["n_modalities"].value_counts().sort_index().to_dict()
    stats["complete_5_mod"] = int((rec["n_modalities"] == 5).sum())

    # Structural NaN checks
    sae_cols = [c for c in tr.columns if c.startswith("SAESOC_")]
    ctc_cols = [c for c in tr.columns if c.startswith("CTCSOC_")]
    mh_cols = [c for c in tr.columns if c.startswith("MHSOC_")]
    stats["struct_nan_sae0"] = float(tr.loc[tr["SAECOUNT"] == 0, sae_cols].isna().mean().mean() * 100)
    stats["struct_nan_sae_pos"] = float(tr.loc[tr["SAECOUNT"] > 0, sae_cols].isna().mean().mean() * 100)
    stats["struct_nan_ctc0"] = float(tr.loc[tr["CTCCOUNT"] == 0, ctc_cols].isna().mean().mean() * 100)
    stats["struct_nan_ctc_pos"] = float(tr.loc[tr["CTCCOUNT"] > 0, ctc_cols].isna().mean().mean() * 100)
    stats["struct_nan_mh0"] = float(tr.loc[tr["MHCOUNT"] == 0, mh_cols].isna().mean().mean() * 100)
    stats["struct_nan_mh_pos"] = float(tr.loc[tr["MHCOUNT"] > 0, mh_cols].isna().mean().mean() * 100)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=180)
    fig.suptitle(
        "Recording-Intensity & STUDYTYPE=1 (RCT) Domain-Shift Diagnostics (Train = 100% Registry)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Rows per patient across sub-tables (boxplot-like percentile summary, incl zeros)
    ax = axes[0, 0]
    data_box = [rec[f"n_{t}"].values for t in SUB_TABLES]
    bp = ax.boxplot(
        data_box,
        orientation="horizontal",
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111", lw=1.8),
    )
    for patch, t in zip(bp["boxes"], SUB_TABLES):
        patch.set_facecolor(PAL["blue"] if not t.startswith("Prior") else PAL["orange"])
        patch.set_alpha(0.7)
    ax.set_yticks(np.arange(1, len(SUB_TABLES) + 1))
    ax.set_yticklabels(SUB_TABLES)
    ax.invert_yaxis()
    ax.set_xlabel("Rows per Patient (All 1,146 Patients, Incl. 0; Fliers Hidden)")
    ax.set_title("A. Per-Patient Row Count Distributions (Sub-Tables)")
    for i, t in enumerate(SUB_TABLES, start=1):
        vals = rec[f"n_{t}"].values
        ax.text(8.25, i, f"med={np.median(vals):.0f}, max={vals.max():.0f}", va="center", fontsize=7.6, color="#222")
    ax.set_xlim(-0.3, 10.9)

    # Panel B: C-index of recording-intensity/count features for Progression vs Censoring
    ax = axes[0, 1]
    cnt_cols = ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT", "n_VS", "n_ECOG", "n_ECG", "n_QS1", "n_QS2", "n_PriorMED", "n_PriorRAD", "n_PriorSUR", "n_modalities"]
    ci_ev = []
    ci_ce = []
    rec_rows = []
    for c in cnt_cols:
        v = rec[c].values.astype(float)
        ce_v = cindex_obs(T, 1 - E, v)
        ev_v = cindex_obs(T, E, v)
        rho_e, _ = spearmanr(v, E)
        rho_t, _ = spearmanr(v, T)
        ci_ev.append(ev_v - 0.5)
        ci_ce.append(ce_v - 0.5)
        rec_rows.append((c, ev_v, ce_v, float(rho_e), float(rho_t)))
    stats["recording_cindex"] = rec_rows
    y = np.arange(len(cnt_cols))[::-1]
    h = 0.36
    ax.barh(y + h / 2, ci_ev, height=h, color=PAL["red"], alpha=0.85, label="Progression C - 0.5")
    ax.barh(y - h / 2, ci_ce, height=h, color=PAL["slate"], alpha=0.8, label="Censoring (early dropout) C - 0.5")
    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(cnt_cols, fontsize=8.3)
    ax.set_xlabel("C-index - 0.50 (Watch Censoring Confounding!)")
    ax.set_title("B. Count Features: Progression vs Censoring Association")
    ax.legend(loc="lower right", fontsize=8)

    # Panel C: On-study modality completeness distribution & event rate
    ax = axes[1, 0]
    mc = rec["n_modalities"].value_counts().sort_index()
    ev_rates = [E[rec["n_modalities"].values == k].mean() * 100 for k in mc.index]
    med_ts = [np.median(T[rec["n_modalities"].values == k]) for k in mc.index]
    bars = ax.bar(mc.index, mc.values, color=PAL["blue"], alpha=0.85, width=0.6)
    ax.set_xticks(mc.index)
    ax.set_xticklabels([f"{k}/5" for k in mc.index])
    ax.set_xlabel("On-Study Tables Present (VS, ECOG, ECG, QS1, QS2)")
    ax.set_ylabel("Number of Patients", color=PAL["blue"])
    ax.set_title("C. On-Study Modality Completeness vs Event Rate")
    for k, v in zip(mc.index, mc.values):
        ax.text(k, v + 12, f"{v}\n({v/len(tr):.0%})", ha="center", va="bottom", fontsize=7.6)
    ax.set_ylim(0, mc.max() * 1.18)
    ax2 = ax.twinx()
    ax2.plot(mc.index, ev_rates, color=PAL["red"], marker="o", lw=2.0, label="Event rate (%)")
    ax2.set_ylabel("Progression Event Rate (%)", color=PAL["red"])
    ax2.set_ylim(0, 114)
    ax2.grid(False)
    for k, er, mt in zip(mc.index, ev_rates, med_ts):
        ax2.text(k, er + 3.5, f"{er:.0f}%", color=PAL["red"], ha="center", fontsize=7.8, fontweight="bold")

    # Panel D: RCT-proxy cohort share & event rate (MONALEESA-style eligibility shift)
    ax = axes[1, 1]
    ecog_max = tr["USUBJID"].map(tables["ECOG"].groupby("USUBJID")["ECOG"].max())
    cohorts = [
        ("All train (S2)", np.ones(len(tr), dtype=bool)),
        ("ECOG <= 1", (ecog_max <= 1).fillna(False).values),
        ("Complete 5/5 mod", (rec["n_modalities"] == 5).values),
        ("THERAPY2=1 (NSAI)", (tr["THERAPY2"] == 1).values),
        ("THERAPY1=1 (Fulv)", (tr["THERAPY1"] == 1).values),
        ("MENOSTAT=1 (Pre)", (tr["MENOSTAT"] == 1).values),
        ("AGEGROUP in {1,2}", tr["AGEGROUP"].isin([1, 2]).values),
        ("ETHNIC != 1", (tr["ETHNIC"] != 1).values),
        ("STAGEINIT=8 (de novo)", (tr["STAGEINIT"] == 8).values),
    ]
    c_labels, c_shares, c_evs = [], [], []
    cohort_rows = []
    for name, m in cohorts:
        c_labels.append(name)
        sh = float(m.mean() * 100)
        er = float(E[m].mean() * 100)
        c_shares.append(sh)
        c_evs.append(er)
        cohort_rows.append((name, int(m.sum()), sh, er))
    stats["cohorts"] = cohort_rows
    yc = np.arange(len(c_labels))[::-1]
    ax.barh(yc + 0.18, c_shares, height=0.35, color=PAL["purple"], alpha=0.82, label="Share of train (%)")
    ax.barh(yc - 0.18, c_evs, height=0.35, color=PAL["orange"], alpha=0.82, label="Event rate (%)")
    ax.set_yticks(yc)
    ax.set_yticklabels(c_labels, fontsize=8.3)
    ax.set_xlim(0, 114)
    ax.set_xlabel("Percentage (%)")
    ax.set_title("D. RCT-Relevant Subgroup Prevalence & Event Rate")
    ax.legend(loc="lower right", fontsize=8)
    for yi, sh, er in zip(yc, c_shares, c_evs):
        ax.text(sh + 1.0, yi + 0.18, f"{sh:.1f}%", va="center", fontsize=7.1)
        ax.text(er + 1.0, yi - 0.18, f"{er:.1f}%", va="center", fontsize=7.1)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_DIR / "04_study_shift_and_recording.png")
    plt.close(fig)


def plot_05_longitudinal(tr: pd.DataFrame, tables: dict[str, pd.DataFrame], stats: dict) -> None:
    T = tr["PROGRESSDAY"].values.astype(float)
    E = tr["PROGRESS"].values.astype(int)
    early_ev = set(tr.loc[(tr["PROGRESS"] == 1) & (tr["PROGRESSDAY"] <= 365), "USUBJID"])
    late_ok = set(tr.loc[tr["PROGRESSDAY"] > 1095, "USUBJID"])

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=180)
    fig.suptitle(
        "Longitudinal Timing & On-Treatment Trajectories (Day-99 Landmark Window)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Visit-day histograms for on-study tables (Day -30 to 105)
    ax = axes[0, 0]
    bins = np.arange(-28, 105, 4)
    for t, col in [("VS", PAL["blue"]), ("ECOG", PAL["teal"]), ("ECG", PAL["orange"]), ("QS1", PAL["purple"])]:
        dcol = DAY_COLS[t][0]
        vals = tables[t][dcol].dropna().values
        vals_clip = vals[(vals >= -28) & (vals <= 105)]
        ax.hist(vals_clip, bins=bins, histtype="step", lw=1.9, color=col, label=f"{t} (n={len(vals):,})")
    ax.axvline(0, color="#333333", ls="--", lw=1.1, label="Day 0 (Tx start)")
    ax.axvline(99, color=PAL["red"], ls=":", lw=1.5, label="Day 99 landmark")
    for cyc in [28, 56, 84]:
        ax.axvline(cyc, color="#bbbbbb", ls=":", lw=0.8)
    ax.set_title("A. On-Study Measurement Days (28-Day Cycle Cadence)")
    ax.set_xlabel("Study Day (clipped display to [-28, 100])")
    ax.set_ylabel("Row Count per 4-Day Bin")
    ax.legend(loc="upper right", fontsize=8)

    # Panel B: Day window coverage (pre-baseline <0, Day 0-14, Day 15-44, Day 45-99, >99)
    ax = axes[0, 1]
    on_study = ["VS", "ECOG", "ECG", "QS1", "QS2"]
    windows = [("<0 (Pre)", -1e9, -1), ("0-14", 0, 14), ("15-44", 15, 44), ("45-99", 45, 99), (">99", 100, 1e9)]
    mat = np.zeros((len(on_study), len(windows)))
    post99_counts = {}
    for i, t in enumerate(on_study):
        df = tables[t]
        dcol = DAY_COLS[t][0]
        for j, (_, lo, hi) in enumerate(windows):
            m = (df[dcol] >= lo) & (df[dcol] <= hi)
            mat[i, j] = df.loc[m, "USUBJID"].nunique() / len(tr) * 100
        post99_counts[t] = int((df[dcol] > 99).sum())
    # Also check prior tables for >99
    for t in ["PriorMED", "PriorRAD", "PriorSUR"]:
        df = tables[t]
        post99_counts[t] = sum(int((df[c] > 99).sum()) for c in DAY_COLS[t])
    stats["post99_counts"] = post99_counts

    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(windows)))
    ax.set_xticklabels([w[0] for w in windows])
    ax.set_yticks(np.arange(len(on_study)))
    ax.set_yticklabels(on_study)
    ax.set_title("B. % of Train Patients with >=1 Row per Window")
    for i in range(len(on_study)):
        for j in range(len(windows)):
            val = mat[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color="white" if val > 55 else "#111", fontsize=8.8, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% patients")

    # Panel C: Weight % change trajectory from baseline (Day <= 14) for early progressors vs durable (>3y)
    ax = axes[1, 0]
    vs = tables["VS"].dropna(subset=["WEIGHT"]).sort_values("VSTESTDAY")
    bsl_w = vs[vs["VSTESTDAY"] <= 14].groupby("USUBJID")["WEIGHT"].first()
    vs_m = vs[vs["USUBJID"].isin(bsl_w.index)].copy()
    vs_m["w_pct"] = (vs_m["WEIGHT"] - vs_m["USUBJID"].map(bsl_w)) / vs_m["USUBJID"].map(bsl_w) * 100
    vs_m = vs_m[(vs_m["VSTESTDAY"] >= 0) & (vs_m["VSTESTDAY"] <= 99)]
    w_bins = [-1, 14, 35, 63, 99]
    w_labels = ["0-14", "15-35", "36-63", "64-99"]
    vs_m["wbin"] = pd.cut(vs_m["VSTESTDAY"], bins=w_bins, labels=w_labels)
    for label, idset, col in [
        (f"Early progressor <=1y (n={len(early_ev)})", early_ev, PAL["red"]),
        (f"Durable PFS >3y (n={len(late_ok)})", late_ok, PAL["teal"]),
    ]:
        sub = vs_m[vs_m["USUBJID"].isin(idset)]
        g = sub.groupby("wbin", observed=False)["w_pct"].agg(["mean", "sem"])
        xs = np.arange(len(w_labels))
        ax.errorbar(xs, g["mean"], yerr=1.96 * g["sem"], marker="o", lw=2.0, capsize=4, color=col, label=label)
    ax.axhline(0, color="#666666", ls="--", lw=1)
    ax.set_xticks(np.arange(len(w_labels)))
    ax.set_xticklabels(w_labels)
    ax.set_xlabel("Study Day Window")
    ax.set_ylabel("Mean Weight Change vs Baseline (%) +/- 95% CI")
    ax.set_title("C. On-Treatment Weight Trajectory by Outcome")
    ax.legend(loc="lower left", fontsize=8)

    # Panel D: Mean ECOG & Heart Rate trajectory
    ax = axes[1, 1]
    ec = tables["ECOG"].copy()
    ec["wbin"] = pd.cut(ec["ECOGDAY"], bins=w_bins, labels=w_labels)
    for label, idset, col in [
        ("ECOG — Early prog <=1y", early_ev, PAL["red"]),
        ("ECOG — Durable >3y", late_ok, PAL["teal"]),
    ]:
        sub = ec[ec["USUBJID"].isin(idset)]
        g = sub.groupby("wbin", observed=False)["ECOG"].agg(["mean", "sem"])
        xs = np.arange(len(w_labels))
        ax.errorbar(xs, g["mean"], yerr=1.96 * g["sem"], marker="s", lw=2.0, capsize=4, color=col, label=label)
    ax.set_xticks(np.arange(len(w_labels)))
    ax.set_xticklabels(w_labels)
    ax.set_xlabel("Study Day Window")
    ax.set_ylabel("Mean ECOG Performance Status +/- 95% CI")
    ax.set_title("D. On-Treatment ECOG Trajectory by Outcome")
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_DIR / "05_longitudinal_coverage.png")
    plt.close(fig)


def compute_quality_checks(tr: pd.DataFrame, te: pd.DataFrame, tables: dict[str, pd.DataFrame], stats: dict) -> None:
    feat_cols = [c for c in tr.columns if c not in ("USUBJID", "PROGRESS", "PROGRESSDAY")]
    all_zero = [c for c in feat_cols if (tr[c].fillna(0) == 0).all()]
    const_cols = [c for c in feat_cols if tr[c].nunique(dropna=False) <= 1]
    nz_in_te = [c for c in all_zero if (te[c].fillna(0) != 0).any()]
    stats["n_train"] = len(tr)
    stats["n_cols"] = tr.shape[1]
    stats["n_test_placeholder"] = len(te)
    stats["dup_usubjid"] = int(tr["USUBJID"].duplicated().sum())
    stats["all_zero_train"] = len(all_zero)
    stats["const_train"] = len(const_cols)
    stats["zero_train_nz_test"] = nz_in_te
    stats["n_events"] = int(tr["PROGRESS"].sum())
    stats["n_censored"] = int((tr["PROGRESS"] == 0).sum())
    stats["event_rate"] = float(tr["PROGRESS"].mean())
    stats["t_min"] = float(tr["PROGRESSDAY"].min())
    stats["t_max"] = float(tr["PROGRESSDAY"].max())
    stats["t_med"] = float(tr["PROGRESSDAY"].median())
    stats["t_ev_med"] = float(tr.loc[tr["PROGRESS"] == 1, "PROGRESSDAY"].median())
    stats["t_ce_med"] = float(tr.loc[tr["PROGRESS"] == 0, "PROGRESSDAY"].median())
    stats["early_cens_lt180"] = int(((tr["PROGRESS"] == 0) & (tr["PROGRESSDAY"] < 180)).sum())
    stats["early_ev_le365"] = int(((tr["PROGRESS"] == 1) & (tr["PROGRESSDAY"] <= 365)).sum())
    stats["stageinitday_na_tr"] = int(tr["STAGEINITDAY"].isna().sum())
    stats["stageinitday_na_te"] = int(te["STAGEINITDAY"].isna().sum())

    # Exact duplicate rows in sub-tables & orphan USUBJIDs
    tr_ids = set(tr["USUBJID"])
    tbl_stats = []
    for t in SUB_TABLES:
        df = tables[t]
        exact_dup = int(df.duplicated().sum())
        orphan = int((~df["USUBJID"].isin(tr_ids)).sum())
        nsubj = int(df["USUBJID"].nunique())
        rps = df.groupby("USUBJID").size()
        tbl_stats.append((t, len(df), df.shape[1], nsubj, nsubj / len(tr) * 100, float(rps.median()), int(rps.max()), exact_dup, orphan))
    stats["tbl_stats"] = tbl_stats

    # Rare binary columns in train (0 < pos < 20)
    rare_bin = []
    for c in feat_cols:
        if c.startswith(SPARSE_PREFIXES):
            continue
        vals = tr[c].dropna().unique()
        if set(vals).issubset({0, 1, 0.0, 1.0}):
            pos = int((tr[c] == 1).sum())
            neg = int((tr[c] == 0).sum())
            if 0 < min(pos, neg) <= 40:
                rare_bin.append((c, pos, neg, min(pos, neg) / len(tr) * 100))
    stats["rare_core_bin"] = sorted(rare_bin, key=lambda x: x[3])

    # ECG extreme physiological outliers
    ecg = tables["ECG"]
    stats["ecg_outliers"] = {
        "QTCFTIME > 550": int((ecg["QTCFTIME"] > 550).sum()),
        "QTCFTIME max": float(ecg["QTCFTIME"].max()),
        "QRSINTERV < 40 or > 200": int(((ecg["QRSINTERV"] < 40) | (ecg["QRSINTERV"] > 200)).sum()),
        "PRINTERV > 300": int((ecg["PRINTERV"] > 300).sum()),
        "RRINTERV < 300 or > 1500": int(((ecg["RRINTERV"] < 300) | (ecg["RRINTERV"] > 1500)).sum()),
    }

    # Prior date inversions (end < start)
    pm = tables["PriorMED"]
    pr = tables["PriorRAD"]
    stats["pm_end_lt_start"] = int((pm["PTMEDENDDAY"] < pm["PTMEDSTARTDAY"]).sum())
    stats["pr_end_lt_start"] = int((pr["RADIOENDDAY"] < pr["RADIOSTARTDAY"]).sum())
    stats["pm_end_gt0"] = int((pm["PTMEDENDDAY"] > 0).sum())
    stats["pr_start_gt0"] = int((pr["RADIOSTARTDAY"] > 0).sum())
    stats["pr_end_gt0"] = int((pr["RADIOENDDAY"] > 0).sum())

    # Place-holder test RECSTATUS3 note
    stats["rec3_tr_zero"] = int((tr["RECSTATUS3"] == 0).sum())
    stats["rec3_tr_one"] = int((tr["RECSTATUS3"] == 1).sum())
    stats["rec3_te_zero"] = int((te["RECSTATUS3"] == 0).sum())


def write_summary(stats: dict) -> None:
    lines = [
        "# EDA Summary — Novartis Breast Cancer Progression Prediction",
        "",
        "Generated reproducibly by `src/run_eda.py`. All figures live under `reports/eda/`.",
        "",
        "## 1. Dataset Inventory & Landmark Integrity",
        f"- **`train.csv`**: **{stats['n_train']:,} patients × {stats['n_cols']} columns** (29 core baseline + 263 sparse MedDRA/ATC + `USUBJID`, `PROGRESS`, `PROGRESSDAY`). Duplicate `USUBJID`: **{stats['dup_usubjid']}**.",
        f"- **`STUDYTYPE`**: **100% `STUDYTYPE=2` (registry)** in train; placeholder `test.csv` has **{stats['n_test_placeholder']} rows** (3 `STUDYTYPE=1`, 3 `STUDYTYPE=2`). Hidden test is ~920 patients (~346 `S1`, ~574 `S2`).",
        f"- **Post-landmark rows (`day > 99`)**: **{sum(stats['post99_counts'].values())}** across all 8 sub-tables (strict Day-99 landmark enforced).",
        f"- **No lab tables**: only `VS`, `ECOG`, `ECG`, `QS1`, `QS2`, `PriorMED`, `PriorRAD`, `PriorSUR`.",
        "",
        "| Table | Rows | Cols | Unique Pts | Coverage | Med Rows/Pt* | Max Rows/Pt | Exact Dups | Orphans |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t, r, c, ns, cov, med, mx, ed, orp in stats["tbl_stats"]:
        lines.append(f"| `{t}` | {r:,} | {c} | {ns:,} | {cov:.1f}% | {med:.0f} | {mx} | {ed} | {orp} |")
    lines += [
        "",
        "*Among patients present in the table.",
        "",
        "## 2. Survival & Censoring (`01_survival_overview.png`)",
        f"- **Events / Censored**: **{stats['n_events']} progressed ({stats['event_rate']:.2%})**, **{stats['n_censored']} censored ({1 - stats['event_rate']:.2%})**.",
        f"- **Observed `PROGRESSDAY`**: range **{stats['t_min']:.0f}–{stats['t_max']:.0f} days**, overall median **{stats['t_med']:.0f}d** (events **{stats['t_ev_med']:.0f}d**, censored **{stats['t_ce_med']:.0f}d**).",
        f"- **Kaplan–Meier median PFS**: **{stats['km_median_pfs']:.0f} days ({stats['km_median_pfs']/30.44:.1f} mo)**; **reverse-KM median follow-up**: **{stats['km_median_fu']:.0f} days ({stats['km_median_fu']/30.44:.1f} mo)**.",
        f"- **Milestone PFS**: 1y **{stats['km_1y']:.1%}** · 2y **{stats['km_2y']:.1%}** · 3y **{stats['km_3y']:.1%}** · 5y **{stats['km_5y']:.1%}**.",
        f"- **Early censoring (`PROGRESS=0`, `t < 180d`)**: **{stats['early_cens_lt180']}** patients; **early progressions (`t <= 365d`)**: **{stats['early_ev_le365']}** patients.",
        "",
        "## 3. Missingness & Data Quality Anomalies (`02_missingness_and_tables.png`)",
        f"- **Zero/constant train columns**: **{stats['all_zero_train']}** all-zero (after `fillna(0)`), **{stats['const_train']}** constant (incl. NaN). **4 columns are all-zero in train yet non-zero in placeholder test**: `{'`, `'.join(stats['zero_train_nz_test'])}` — guard against unseen levels / zero-variance division.",
        f"- **`STAGEINITDAY` missingness**: **{stats['stageinitday_na_tr']}** NaN in train, **{stats['stageinitday_na_te']}/{stats['n_test_placeholder']}** NaN in placeholder test — **must impute safely at inference**.",
        f"- **Structural NaNs in sparse MedDRA groups**: `SAESOC_` is **{stats['struct_nan_sae0']:.1f}% NaN** when `SAECOUNT==0` vs **{stats['struct_nan_sae_pos']:.1f}%** when `>0`; `CTCSOC_` is **{stats['struct_nan_ctc0']:.1f}%** vs **{stats['struct_nan_ctc_pos']:.1f}%**; `MHSOC_` is **{stats['struct_nan_mh0']:.1f}%** vs **{stats['struct_nan_mh_pos']:.1f}%**. Treat `SAESOC/SAEHLG/CTCSOC/CTCHLG/MHSOC/MHHLG` NaNs as structural 0s, not missingness.",
        f"- **Core baseline missingness (>0%)**: " + ", ".join(f"`{k}` {v:.1f}%" for k, v in stats["core_na"].items()) + ".",
        "- **Rare core binary columns (`minority <= 40` pts)** — vulnerable to blind quantile/z-clipping: "
        + ", ".join(f"`{c}` (pos={p}, neg={n}, {pct:.2f}%)" for c, p, n, pct in stats["rare_core_bin"])
        + ".",
        "- **ECG physiological outliers** (unit/decimal/artifact errors — require continuous-only clipping/winsorization): "
        + ", ".join(f"{k}: **{v:g}**" for k, v in stats["ecg_outliers"].items())
        + ".",
        f"- **Prior-therapy dates**: `PriorMED` end < start: **{stats['pm_end_lt_start']}**; `PriorRAD` end < start: **{stats['pr_end_lt_start']}**. Rows extending into Day 1–99: `PriorMED` end>0 = **{stats['pm_end_gt0']}**, `PriorRAD` start>0 = **{stats['pr_start_gt0']}**, end>0 = **{stats['pr_end_gt0']}**.",
        f"- **Same-day duplicate rows (on-study)**: "
        + ", ".join(f"`{t}`={d} rows ({s} pts)" for t, (d, s) in stats["same_day_dups"].items())
        + " (RCTs frequently record triplicate ECGs, so same-day deduplication is essential).",
        f"- **Placeholder test quirk**: `RECSTATUS3==0` in **{stats['rec3_te_zero']}/{stats['n_test_placeholder']}** placeholder rows vs **{stats['rec3_tr_zero']}** (`==1` in {stats['rec3_tr_one']}) in train — synthetic placeholder artifact, do not assume `RECSTATUS3` flipped in hidden test.",
        "",
        "## 4. Top Univariate Predictors (`03_univariate_cindex.png`)",
        "| Rank | Feature | C-index | Direction | Non-null % |",
        "|---:|---|---:|---|---:|",
    ]
    for i, r in enumerate(stats["top_univariate_all"][:18], start=1):
        direction = "Risk (↑ worse)" if r["delta"] > 0 else "Protective (↑ better)"
        lines.append(f"| {i} | `{r['feature']}` | **{r['c_index']:.4f}** | {direction} | {r['obs_pct']:.1f}% |")

    lines += [
        "",
        "## 5. Recording-Intensity & `STUDYTYPE=1` Shift (`04_study_shift_and_recording.png`)",
        f"- **Complete 5/5 on-study modalities**: **{stats['complete_5_mod']}/{stats['n_train']} ({stats['complete_5_mod']/stats['n_train']:.1%})** of train patients.",
        "- **No `STUDYID` column** in train; proxy shift via subgroup stratification and recording-intensity correlations:",
        "",
        "| Count / Intensity Feature | Progression C | Censoring C | Spearman(E) | Spearman(T) |",
        "|---|---:|---:|---:|---:|",
    ]
    for c, cev, cce, re_, rt_ in stats["recording_cindex"]:
        lines.append(f"| `{c}` | {cev:.4f} | {cce:.4f} | {re_:+.3f} | {rt_:+.3f} |")

    lines += [
        "",
        "## 6. Longitudinal Window & Trajectory Insights (`05_longitudinal_coverage.png`)",
        "- Clear **28-day treatment cycle cadence** in `VS`, `ECOG`, and `ECG` (Days 0, 14/15, 28, 56, 84); `QS1`/`QS2` are mostly baseline + Day ~84–99 (median 1 row/patient).",
        "- Early progressors (`<= 1y`) show visibly worse on-treatment **weight loss** and **higher/worsening ECOG** within Days 0–99 compared to durable responders (`> 3y`).",
        "",
        "## 7. Modeling Implications (Grounded in EDA)",
        "1. **Protect rare binary flags during scaling**: `METALOC3` (1.0%), `THERAPY4` (1.3%), `RECSTATUS3=0` (1.4%), `META=0` (1.9%), `RECSTATUS1=1` (2.6%) — clip continuous columns only (already validated in V5 `cont_only_clip`).",
        "2. **Winsorize continuous ECG/vital outliers** (`QTCFTIME` max `952.9`, `QRSINTERV` `7–456`, `PRINTERV` max `882`) and **deduplicate same-day measurements** to survive triplicate RCT ECGs.",
        "3. **Treat `SAE/CTC/MH` MedDRA NaNs as 0**, never drop patients with missing counts, and **ablate raw visit/MedDRA counts** on the `STUDYTYPE=1` head where protocol-driven recording intensity differs sharply from registry care.",
        "4. **Impute all baseline columns** including `STAGEINITDAY` (0 NaN in train, NaN in placeholder test) and **handle zero-variance train columns** (`THERAPY5`, `CMATC_2/3`, `SAEHLG_10`) cleanly.",
        "5. **Leverage on-treatment longitudinal trajectories** (weight % change, ECOG last/max, heart rate/RR, QoL scores) — some of the strongest univariate signals exceed single baseline columns.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    tables = {t: pd.read_csv(DATA / "train" / f"{t}.csv") for t in SUB_TABLES}

    stats: dict = {}
    compute_quality_checks(tr, te, tables, stats)
    plot_01_survival(tr, stats)
    plot_02_missingness(tr, tables, stats)
    plot_03_univariate_cindex(tr, tables, stats)
    plot_04_shift_and_recording(tr, te, tables, stats)
    plot_05_longitudinal(tr, tables, stats)
    write_summary(stats)

    print("EDA complete.")
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"  {p} ({p.stat().st_size:,} bytes)")
    print(f"  {OUT_MD} ({OUT_MD.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
