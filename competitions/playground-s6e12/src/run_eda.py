"""Comprehensive EDA for Playground Series S6E12 (Employee Attrition, ROC AUC).

Generates:
  - reports/eda/01_target_and_distributions.png
  - reports/eda/02_missingness_and_cardinality.png
  - reports/eda/03_univariate_auc_and_corr.png
  - reports/eda/04_interactions_and_artifacts.png
  - reports/eda_summary.md
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EDA_DIR = ROOT / "reports" / "eda"
SUMMARY_PATH = ROOT / "reports" / "eda_summary.md"
STATS_PATH = EDA_DIR / "eda_stats.json"

DPI = 170
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
    }
)

CAT_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]


def _fmt_int(n: int) -> str:
    return f"{int(n):,}"


def compute_oof_te_auc(series: pd.Series, y: np.ndarray, smooth: float = 20.0) -> float:
    """5-fold OOF smoothed target-encoding AUC (captures non-monotonicity & categoricals)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.empty(len(y), dtype=np.float64)
    global_mean = float(y.mean())
    codes, uniques = pd.factorize(series.astype(str), sort=False)
    n_u = len(uniques)
    for tr, va in skf.split(codes, y):
        c_tr = np.bincount(codes[tr], minlength=n_u).astype(np.float64)
        s_tr = np.bincount(codes[tr], weights=y[tr], minlength=n_u).astype(np.float64)
        te = (s_tr + smooth * global_mean) / (c_tr + smooth)
        oof[va] = te[codes[va]]
    return float(roc_auc_score(y, oof))


def run() -> None:
    t0 = time.time()
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    orig_path = DATA / "original_2026" / "employee_attrition_hr_2026.csv"
    orig = pd.read_csv(orig_path) if orig_path.exists() else None

    y = (train["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int32)
    yo = (orig["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int32) if orig is not None else None

    feat_cols = [c for c in test.columns if c != "id"]
    num_cols = [c for c in feat_cols if c not in CAT_COLS]
    low_card_num = [c for c in num_cols if train[c].nunique() <= 15]
    mid_card_num = [c for c in num_cols if 15 < train[c].nunique() <= 500]
    high_card_num = [c for c in num_cols if train[c].nunique() > 500]

    print(
        f"Loaded train={train.shape}, test={test.shape}, orig={None if orig is None else orig.shape}",
        flush=True,
    )

    stats: dict = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_orig": int(len(orig)) if orig is not None else 0,
        "n_features": int(len(feat_cols)),
        "n_cat": int(len(CAT_COLS)),
        "n_num": int(len(num_cols)),
        "target_pos_rate_train": float(y.mean()),
        "target_pos_count_train": int(y.sum()),
        "target_pos_rate_orig": float(yo.mean()) if yo is not None else None,
        "train_nulls": int(train.isna().sum().sum()),
        "test_nulls": int(test.isna().sum().sum()),
        "orig_nulls": int(orig.isna().sum().sum()) if orig is not None else 0,
    }

    # ------------------------------------------------------------------
    # Compute univariate stats (raw AUC, OOF-TE AUC, KS, skewness, cardinality)
    # ------------------------------------------------------------------
    feat_rows = []
    for c in feat_cols:
        is_cat = c in CAT_COLS
        tr_s = train[c]
        te_s = test[c]
        or_s = orig[c] if (orig is not None and c in orig.columns) else None

        tr_nu = int(tr_s.nunique(dropna=True))
        te_nu = int(te_s.nunique(dropna=True))
        or_nu = int(or_s.nunique(dropna=True)) if or_s is not None else 0

        tr_set = set(tr_s.astype(str).unique())
        te_set = set(te_s.astype(str).unique())
        or_set = set(or_s.astype(str).unique()) if or_s is not None else set()

        unseen_in_train = len(te_set - tr_set)
        unseen_in_orig_tr = len(tr_set - or_set) if or_s is not None else 0
        unseen_in_orig_tr_row_pct = (
            float((~tr_s.astype(str).isin(or_set)).mean() * 100.0) if or_s is not None else 0.0
        )
        vc = tr_s.astype(str).value_counts()
        rare_lt10 = int((vc < 10).sum())
        rare_lt100 = int((vc < 100).sum())

        if not is_cat:
            vals = tr_s.to_numpy(dtype=np.float64)
            raw_auc = float(roc_auc_score(y, vals))
            raw_auc_sym = max(raw_auc, 1.0 - raw_auc)
            ks_stat = float(ks_2samp(vals, te_s.to_numpy(dtype=np.float64)).statistic)
            skew = float(pd.Series(vals).skew())
            vmin, vmax, vmed, vmean, vstd = (
                float(vals.min()),
                float(vals.max()),
                float(np.median(vals)),
                float(vals.mean()),
                float(vals.std()),
            )
            # Check decimal precision / step
            frac = np.abs(vals - np.round(vals))
            is_int_like = bool(np.all(frac < 1e-9))
            frac1 = np.abs(vals * 10 - np.round(vals * 10))
            is_1dec = bool(np.all(frac1 < 1e-6))
            corr_y = float(np.corrcoef(vals, y)[0, 1])
        else:
            raw_auc = np.nan
            raw_auc_sym = np.nan
            ks_stat = np.nan
            skew = np.nan
            vmin = vmax = vmed = vmean = vstd = np.nan
            is_int_like = False
            is_1dec = False
            corr_y = np.nan

        te_auc = compute_oof_te_auc(tr_s, y, smooth=20.0)

        feat_rows.append(
            {
                "feature": c,
                "kind": "cat"
                if is_cat
                else ("num_low" if tr_nu <= 15 else ("num_mid" if tr_nu <= 500 else "num_high")),
                "dtype": str(tr_s.dtype),
                "train_null": int(tr_s.isna().sum()),
                "test_null": int(te_s.isna().sum()),
                "train_nunique": tr_nu,
                "test_nunique": te_nu,
                "orig_nunique": or_nu,
                "unseen_test_vals": unseen_in_train,
                "tr_vals_not_in_orig": unseen_in_orig_tr,
                "tr_rows_not_in_orig_pct": unseen_in_orig_tr_row_pct,
                "rare_vals_lt10": rare_lt10,
                "rare_vals_lt100": rare_lt100,
                "raw_auc": raw_auc,
                "raw_auc_abs": abs(raw_auc - 0.5) if np.isfinite(raw_auc) else np.nan,
                "raw_auc_sym": raw_auc_sym,
                "oof_te_auc": te_auc,
                "nonmono_gain": (te_auc - raw_auc_sym) if np.isfinite(raw_auc_sym) else np.nan,
                "corr_y": corr_y,
                "ks_tr_te": ks_stat,
                "skew": skew,
                "min": vmin,
                "max": vmax,
                "mean": vmean,
                "std": vstd,
                "median": vmed,
                "is_int": is_int_like,
                "is_1dec": is_1dec,
            }
        )

    fdf = pd.DataFrame(feat_rows)
    stats["features"] = fdf.to_dict(orient="records")
    print(f"Computed univariate stats in {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Playground-specific artifact checks
    # ------------------------------------------------------------------
    # 1. Exact duplicate rows (features only)
    tr_hash = pd.util.hash_pandas_object(train[feat_cols], index=False).to_numpy(dtype=np.uint64)
    te_hash = pd.util.hash_pandas_object(test[feat_cols], index=False).to_numpy(dtype=np.uint64)
    tr_dup_mask = pd.Series(tr_hash).duplicated(keep=False).to_numpy()
    n_tr_dup_rows = int(tr_dup_mask.sum())
    n_tr_dup_extra = int(len(tr_hash) - len(np.unique(tr_hash)))
    # Check conflicting labels among exact duplicates
    n_conflict_groups = 0
    if n_tr_dup_extra > 0:
        dup_df = pd.DataFrame({"h": tr_hash[tr_dup_mask], "y": y[tr_dup_mask]})
        g = dup_df.groupby("h")["y"].nunique()
        n_conflict_groups = int((g > 1).sum())
    n_te_dup_extra = int(len(te_hash) - len(np.unique(te_hash)))
    n_tr_te_overlap = int(np.isin(te_hash, tr_hash).sum())

    # 2. Check id trend vs target
    id_auc = float(roc_auc_score(y, train["id"].to_numpy()))
    id_bins = pd.qcut(train["id"], 20)
    id_rate = train.assign(y=y).groupby(id_bins, observed=False)["y"].mean().to_numpy()

    # 3. Check original_2026 row overlap & target rate alignment on exact values
    n_tr_orig_overlap = 0
    if orig is not None:
        or_aligned = orig[feat_cols].copy()
        for c in feat_cols:
            if or_aligned[c].dtype != train[c].dtype:
                try:
                    or_aligned[c] = or_aligned[c].astype(train[c].dtype)
                except Exception:
                    pass
        or_hash = pd.util.hash_pandas_object(or_aligned, index=False).to_numpy(dtype=np.uint64)
        n_tr_orig_overlap = int(np.isin(tr_hash, or_hash).sum())

    # 4. Modulo / rounding spikes on monthly_income and discrete numerics
    mi = train["monthly_income"].to_numpy()
    mi_mod10_0 = float((mi % 10 == 0).mean() * 100.0)
    mi_mod100_0 = float((mi % 100 == 0).mean() * 100.0)
    mi_mod500_0 = float((mi % 500 == 0).mean() * 100.0)
    mi_top5 = train["monthly_income"].value_counts().head(5).to_dict()
    mi_at_min = int((mi == mi.min()).sum())
    mi_at_max = int((mi == mi.max()).sum())

    # 5. Adversarial validation (train vs test) — 5-fold LightGBM on subsample (200k + 200k)
    rng = np.random.default_rng(42)
    idx_tr = rng.choice(len(train), size=min(150_000, len(train)), replace=False)
    idx_te = rng.choice(len(test), size=min(150_000, len(test)), replace=False)
    adv_X = pd.concat(
        [train.iloc[idx_tr][feat_cols], test.iloc[idx_te][feat_cols]], ignore_index=True
    )
    adv_y = np.concatenate([np.zeros(len(idx_tr), dtype=np.int32), np.ones(len(idx_te), dtype=np.int32)])
    for c in CAT_COLS:
        adv_X[c] = pd.Categorical(adv_X[c].astype(str)).codes.astype(np.int32)
    adv_oof = np.zeros(len(adv_y))
    adv_imp = np.zeros(len(feat_cols))
    skf_adv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for tr_i, va_i in skf_adv.split(adv_X, adv_y):
        m = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=8,
            verbosity=-1,
        )
        m.fit(adv_X.iloc[tr_i], adv_y[tr_i])
        adv_oof[va_i] = m.predict_proba(adv_X.iloc[va_i])[:, 1]
        adv_imp += m.feature_importances_ / 3.0
    adv_auc = float(roc_auc_score(adv_y, adv_oof))
    adv_imp_s = pd.Series(adv_imp, index=feat_cols).sort_values(ascending=False)

    # 6. Pairwise interaction scan (top 12 features by oof_te_auc)
    # Compare joint OOF-TE AUC vs logistic/sum of individual OOF-TE logits
    top12 = fdf.sort_values("oof_te_auc", ascending=False)["feature"].head(12).tolist()
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    splits3 = list(skf3.split(train, y))
    gmean = float(y.mean())

    def fast_oof_te(codes: np.ndarray, n_u: int, smooth: float = 30.0) -> np.ndarray:
        oof = np.empty(len(y), dtype=np.float64)
        for tr_i, va_i in splits3:
            c_tr = np.bincount(codes[tr_i], minlength=n_u).astype(np.float64)
            s_tr = np.bincount(codes[tr_i], weights=y[tr_i], minlength=n_u).astype(np.float64)
            te = (s_tr + smooth * gmean) / (c_tr + smooth)
            oof[va_i] = te[codes[va_i]]
        return oof

    def to_logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-5, 1 - 1e-5)
        return np.log(p / (1 - p))

    # Bin high-card monthly_income into 40 quantiles for 2D interaction stability
    binned_codes = {}
    binned_nu = {}
    single_logit = {}
    for c in top12:
        if train[c].nunique() > 100:
            s = pd.qcut(train[c], q=30, duplicates="drop").astype(str)
        else:
            s = train[c].astype(str)
        codes, uniq = pd.factorize(s, sort=False)
        binned_codes[c] = codes.astype(np.int32)
        binned_nu[c] = len(uniq)
        single_logit[c] = to_logit(fast_oof_te(binned_codes[c], binned_nu[c], smooth=30.0))

    pair_rows = []
    for i in range(len(top12)):
        for j in range(i + 1, len(top12)):
            a, b = top12[i], top12[j]
            add_auc = float(roc_auc_score(y, single_logit[a] + single_logit[b]))
            pair_code = binned_codes[a].astype(np.int64) * binned_nu[b] + binned_codes[b]
            p_codes, p_uniq = pd.factorize(pair_code, sort=False)
            joint_auc = float(roc_auc_score(y, fast_oof_te(p_codes, len(p_uniq), smooth=50.0)))
            pair_rows.append(
                {
                    "a": a,
                    "b": b,
                    "pair": f"{a} × {b}",
                    "add_auc": add_auc,
                    "joint_auc": joint_auc,
                    "uplift": joint_auc - add_auc,
                    "n_cells": len(p_uniq),
                }
            )
    pdf = pd.DataFrame(pair_rows).sort_values("uplift", ascending=False).reset_index(drop=True)

    # 7. Exact impossible / domain-consistency anomalies
    anomalies = {
        "years_at_co_gt_total_working": int((train["years_at_company"] > train["total_working_years"]).sum()),
        "years_since_promo_gt_years_at_co": int(
            (train["years_since_promotion"] > train["years_at_company"]).sum()
        ),
        "total_working_gt_age_minus_18": int((train["total_working_years"] > (train["age"] - 18)).sum()),
        "total_working_gt_age": int((train["total_working_years"] > train["age"]).sum()),
        "remote_with_commute_gt_0": int(
            ((train["work_mode"] == "Remote") & (train["commute_minutes"] > 0)).sum()
        ),
    }

    # Check if synthetic-impossible flags carry target signal
    anomaly_rates = {}
    for k, mask in [
        ("years_at_co_gt_total_working", train["years_at_company"] > train["total_working_years"]),
        ("years_since_promo_gt_years_at_co", train["years_since_promotion"] > train["years_at_company"]),
        ("total_working_gt_age_minus_18", train["total_working_years"] > (train["age"] - 18)),
        ("remote_with_commute_gt_0", (train["work_mode"] == "Remote") & (train["commute_minutes"] > 0)),
    ]:
        m = mask.to_numpy()
        anomaly_rates[k] = {
            "count": int(m.sum()),
            "pct": float(m.mean() * 100.0),
            "pos_rate_true": float(y[m].mean()) if m.sum() > 0 else None,
            "pos_rate_false": float(y[~m].mean()) if (~m).sum() > 0 else None,
        }

    # 8. Also check correlation between train attrition rate per feature value vs orig attrition rate
    orig_align = []
    if orig is not None:
        for c in feat_cols:
            if train[c].nunique() > 400:
                continue
            tr_g = pd.DataFrame({"k": train[c].astype(str), "y": y}).groupby("k")["y"].agg(["mean", "count"])
            or_g = pd.DataFrame({"k": orig[c].astype(str), "y": yo}).groupby("k")["y"].agg(["mean", "count"])
            m = tr_g.join(or_g, lsuffix="_tr", rsuffix="_or", how="inner")
            m = m[(m["count_tr"] >= 20) & (m["count_or"] >= 5)]
            if len(m) >= 3:
                corr = float(np.corrcoef(m["mean_tr"], m["mean_or"])[0, 1])
                orig_align.append({"feature": c, "n_shared_vals": int(len(m)), "rate_corr": corr})
    oadf = pd.DataFrame(orig_align).sort_values("rate_corr", ascending=False)

    # 9. Check train vs orig_2026 adversarial validation / distribution check
    stats["artifacts"] = {
        "n_tr_dup_rows": n_tr_dup_rows,
        "n_tr_dup_extra": n_tr_dup_extra,
        "n_tr_dup_conflict_groups": n_conflict_groups,
        "n_te_dup_extra": n_te_dup_extra,
        "n_tr_te_exact_overlap": n_tr_te_overlap,
        "n_tr_orig_exact_overlap": n_tr_orig_overlap,
        "id_auc": id_auc,
        "id_rate_min": float(id_rate.min()),
        "id_rate_max": float(id_rate.max()),
        "adv_val_auc": adv_auc,
        "adv_top5": adv_imp_s.head(5).to_dict(),
        "mi_mod10_pct": mi_mod10_0,
        "mi_mod100_pct": mi_mod100_0,
        "mi_mod500_pct": mi_mod500_0,
        "mi_at_min": mi_at_min,
        "mi_at_max": mi_at_max,
        "mi_top5": {str(k): int(v) for k, v in mi_top5.items()},
        "anomalies": anomaly_rates,
        "top_pairs": pdf.head(15).to_dict(orient="records"),
        "orig_rate_corr": oadf.to_dict(orient="records"),
    }

    STATS_PATH.write_text(json.dumps(stats, indent=2))
    print(f"Computed artifacts & interactions in {time.time() - t0:.1f}s", flush=True)

    # ==================================================================
    # PLOT 1: Target balance + key numeric distributions (train vs test)
    # ==================================================================
    fig = plt.figure(figsize=(16, 11.5), dpi=DPI)
    gs = fig.add_gridspec(4, 4, hspace=0.46, wspace=0.28)

    # Target balance panel
    ax = fig.add_subplot(gs[0, 0])
    labels = ["Train\n(n=699,689)", "Orig 2026\n(n=5,000)"]
    pos_rates = [y.mean() * 100, yo.mean() * 100 if yo is not None else 0]
    neg_rates = [100 - r for r in pos_rates]
    x = np.arange(len(labels))
    ax.bar(x, neg_rates, color="#4C72B0", label="No (Retained)", width=0.55)
    ax.bar(x, pos_rates, bottom=neg_rates, color="#DD514C", label="Yes (Attrition)", width=0.55)
    for i, (pr, nr) in enumerate(zip(pos_rates, neg_rates)):
        ax.text(i, nr / 2, f"{nr:.2f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8)
        ax.text(i, nr + pr / 2, f"{pr:.2f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Share (%)")
    ax.set_title("Target Balance (attrition)")
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.8)

    # Pick top 15 numeric features by oof_te_auc (or most informative)
    top_num = (
        fdf[fdf["kind"] != "cat"]
        .sort_values("oof_te_auc", ascending=False)["feature"]
        .head(15)
        .tolist()
    )
    for idx, c in enumerate(top_num, start=1):
        r, col = divmod(idx, 4)
        ax = fig.add_subplot(gs[r, col])
        tr_v = train[c].to_numpy(dtype=np.float64)
        te_v = test[c].to_numpy(dtype=np.float64)
        skew = float(fdf.loc[fdf["feature"] == c, "skew"].iloc[0])
        nu = int(fdf.loc[fdf["feature"] == c, "train_nunique"].iloc[0])
        ks = float(fdf.loc[fdf["feature"] == c, "ks_tr_te"].iloc[0])
        use_log = abs(skew) > 1.2 and tr_v.min() >= 0 and nu > 15
        if use_log:
            tr_p, te_p = np.log1p(tr_v), np.log1p(te_v)
            xlab = f"log1p({c})"
        else:
            tr_p, te_p = tr_v, te_v
            xlab = c
        bins = np.linspace(min(tr_p.min(), te_p.min()), max(tr_p.max(), te_p.max()), min(nu, 35) + 1)
        ax.hist(tr_p, bins=bins, density=True, alpha=0.45, color="#4C72B0", label="Train")
        ax.hist(te_p, bins=bins, density=True, histtype="step", linewidth=1.3, color="#DD514C", label="Test")
        ax.set_title(f"{c} (nu={nu}, KS={ks:.4f})", fontsize=8.3)
        ax.set_xlabel(xlab, fontsize=7.5)
        if col == 0:
            ax.set_ylabel("Density")
        if idx == 1:
            ax.legend(frameon=False, fontsize=7)

    fig.suptitle(
        "S6E12 EDA (1/4) — Target Balance & Top-15 Numeric Distributions (Train vs Test)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(EDA_DIR / "01_target_and_distributions.png", bbox_inches="tight", dpi=DPI)
    plt.close(fig)

    # ==================================================================
    # PLOT 2: Missingness, cardinality & train/test/orig vocabulary overlap
    # ==================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=DPI)
    fig.subplots_adjust(hspace=0.38, wspace=0.30)

    # (0,0) Cardinality (log scale) train vs test vs orig
    ax = axes[0, 0]
    s_card = fdf.sort_values("train_nunique", ascending=True)
    y_pos = np.arange(len(s_card))
    ax.barh(y_pos - 0.2, s_card["train_nunique"], height=0.38, color="#4C72B0", label="Train")
    ax.barh(y_pos + 0.2, s_card["orig_nunique"], height=0.38, color="#55A868", label="Orig 2026")
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(s_card["feature"], fontsize=7.2)
    ax.set_xlabel("Unique Values (log scale)")
    ax.set_title("Cardinality: Train (700k) vs Orig 2026 (5k)")
    ax.legend(frameon=False, loc="lower right")
    for i, v in enumerate(s_card["train_nunique"]):
        ax.text(v * 1.12, i - 0.2, f"{v}", va="center", fontsize=6.5, color="#333")

    # (0,1) Feature type breakdown + missingness summary box
    ax = axes[0, 1]
    kind_counts = fdf["kind"].value_counts()
    kind_map = {
        "cat": "Categorical\n(str/bool)",
        "num_low": "Numeric Low-Card\n(≤15 uniq)",
        "num_mid": "Numeric Mid-Card\n(16–500 uniq)",
        "num_high": "Numeric High-Card\n(>500 uniq)",
    }
    keys = ["cat", "num_low", "num_mid", "num_high"]
    vals = [int(kind_counts.get(k, 0)) for k in keys]
    colors = ["#8172B3", "#55A868", "#4C72B0", "#DD514C"]
    bars = ax.bar([kind_map[k] for k in keys], vals, color=colors, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, str(v), ha="center", fontweight="bold", fontsize=10)
    ax.set_ylim(0, max(vals) + 6.5)
    ax.set_ylabel("Number of Features")
    ax.set_title("Feature Taxonomy (27 Total Features)")
    ax.text(
        0.5,
        0.90,
        f"Missing values: Train = {stats['train_nulls']}  |  Test = {stats['test_nulls']}  |  Orig = {stats['orig_nulls']}\n"
        f"Numeric precision: {int(fdf['is_int'].sum())} exact-int, {int((fdf['is_1dec'] & ~fdf['is_int']).sum())} exact 1-decimal, "
        f"{int((~fdf['is_1dec'] & (fdf['kind'] != 'cat')).sum())} finer",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef3fa", edgecolor="#9ab0d1"),
    )

    # (1,0) Unseen test values & rare train values (<10 rows)
    ax = axes[1, 0]
    s_rare = fdf[(fdf["rare_vals_lt10"] > 0) | (fdf["unseen_test_vals"] > 0)].sort_values(
        "rare_vals_lt10", ascending=True
    )
    if len(s_rare) > 0:
        yp = np.arange(len(s_rare))
        ax.barh(yp - 0.18, s_rare["rare_vals_lt10"], height=0.35, color="#CCB974", label="Rare train vals (<10 rows)")
        ax.barh(yp + 0.18, s_rare["unseen_test_vals"], height=0.35, color="#DD514C", label="Test vals unseen in train")
        ax.set_yticks(yp)
        ax.set_yticklabels(s_rare["feature"], fontsize=7.5)
        ax.set_xscale("symlog", linthresh=5)
        ax.set_xlabel("Count of Distinct Values (symlog)")
        ax.set_title("Rare Train Values (<10) & Unseen Test Values")
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "No rare (<10) or unseen test values", ha="center", va="center")
        ax.set_title("Rare Train Values & Unseen Test Values")

    # (1,1) % of train rows whose exact value is NOT in orig_2026
    ax = axes[1, 1]
    s_un = fdf[fdf["tr_rows_not_in_orig_pct"] > 0].sort_values("tr_rows_not_in_orig_pct", ascending=True)
    if len(s_un) > 0:
        yp = np.arange(len(s_un))
        ax.barh(yp, s_un["tr_rows_not_in_orig_pct"], color="#C44E52", height=0.62)
        ax.set_yticks(yp)
        ax.set_yticklabels(s_un["feature"], fontsize=7.5)
        ax.set_xlabel("% of Train Rows with Value Absent in Orig 2026")
        ax.set_title("Synthetic Vocabulary Novelty (Train vs Orig 2026)")
        for i, v in enumerate(s_un["tr_rows_not_in_orig_pct"]):
            ax.text(v + 0.04, i, f"{v:.2f}%", va="center", fontsize=6.8)
        ax.set_xlim(0, s_un["tr_rows_not_in_orig_pct"].max() * 1.18)
    else:
        ax.text(0.5, 0.5, "All train values appear in orig_2026", ha="center", va="center")
        ax.set_title("Synthetic Vocabulary Novelty")

    fig.suptitle(
        "S6E12 EDA (2/4) — Missingness, Cardinality & Vocabulary Overlap",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(EDA_DIR / "02_missingness_and_cardinality.png", bbox_inches="tight", dpi=DPI)
    plt.close(fig)

    # ==================================================================
    # PLOT 3: Univariate ROC AUC (raw vs OOF-TE) & correlation heatmap
    # ==================================================================
    fig = plt.figure(figsize=(16.5, 8.8), dpi=DPI)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.30)

    # Left: Univariate AUC (|AUC-0.5| for raw numeric vs OOF-TE)
    ax = fig.add_subplot(gs[0, 0])
    s_auc = fdf.sort_values("oof_te_auc", ascending=True)
    yp = np.arange(len(s_auc))
    ax.barh(yp + 0.18, s_auc["oof_te_auc"] - 0.5, height=0.35, color="#4C72B0", label="OOF-TE |AUC − 0.5| (all)")
    raw_diff = s_auc["raw_auc_abs"].fillna(0.0)
    ax.barh(yp - 0.18, raw_diff, height=0.35, color="#DD8452", label="Raw |AUC − 0.5| (numeric)")
    ax.set_yticks(yp)
    ax.set_yticklabels(s_auc["feature"], fontsize=7.4)
    ax.set_xlabel("|ROC AUC − 0.5|")
    ax.set_title("Univariate Predictive Power (OOF-TE vs Monotonic Raw)")
    ax.legend(frameon=False, loc="lower right")
    for i, (te_v, rd_v) in enumerate(zip(s_auc["oof_te_auc"], raw_diff)):
        ax.text(max(te_v - 0.5, rd_v) + 0.002, i, f"{te_v:.4f}", va="center", fontsize=6.4)
    ax.set_xlim(0, (s_auc["oof_te_auc"].max() - 0.5) * 1.22)

    # Right: Correlation heatmap of numeric features + target
    ax = fig.add_subplot(gs[0, 1])
    corr_df = train[num_cols].copy()
    corr_df["attrition"] = y
    corr = corr_df.corr().to_numpy()
    labels_c = [c.replace("_per_week", "/wk").replace("_per_year", "/yr").replace("_score", "") for c in corr_df.columns]
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(labels_c)))
    ax.set_yticks(np.arange(len(labels_c)))
    ax.set_xticklabels(labels_c, rotation=55, ha="right", fontsize=6.9)
    ax.set_yticklabels(labels_c, fontsize=6.9)
    for i in range(len(labels_c)):
        for j in range(len(labels_c)):
            v = corr[i, j]
            if abs(v) >= 0.15 and i != j:
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.6,
                    color="white" if abs(v) > 0.5 else "black",
                )
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Pearson r")
    ax.set_title("Numeric Correlation Matrix + Target (|r| ≥ 0.15 labeled)")

    fig.suptitle(
        "S6E12 EDA (3/4) — Univariate ROC AUC & Feature Correlations",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )
    fig.savefig(EDA_DIR / "03_univariate_auc_and_corr.png", bbox_inches="tight", dpi=DPI)
    plt.close(fig)

    # ==================================================================
    # PLOT 4: Pairwise interactions, adversarial validation & artifacts
    # ==================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0), dpi=DPI)
    fig.subplots_adjust(hspace=0.40, wspace=0.28)

    # (0,0) Top-12 pairwise interaction uplifts
    ax = axes[0, 0]
    top_p = pdf.head(12).iloc[::-1]
    colors_p = ["#DD514C" if u > 0.001 else "#4C72B0" for u in top_p["uplift"]]
    ax.barh(np.arange(len(top_p)), top_p["uplift"] * 1000, color=colors_p, height=0.65)
    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_yticks(np.arange(len(top_p)))
    ax.set_yticklabels(top_p["pair"], fontsize=7.0)
    ax.set_xlabel("AUC Uplift over Additive Logit Sum (× 1e-3)")
    ax.set_title("Top Pairwise 2D Interaction Uplifts (OOF-TE)")
    for i, u in enumerate(top_p["uplift"] * 1000):
        ax.text(u + (0.04 if u >= 0 else -0.04), i, f"{u:+.3f}", va="center", ha="left" if u >= 0 else "right", fontsize=6.6)

    # (0,1) 2D target-rate heatmap of the #1 interaction pair (or top 2 features)
    ax = axes[0, 1]
    p0_a, p0_b = pdf.iloc[0]["a"], pdf.iloc[0]["b"]
    def _bin_for_plot(col: str, q: int = 10) -> pd.Series:
        if train[col].nunique() <= 12:
            return train[col].astype(str)
        return pd.qcut(train[col], q=q, duplicates="drop").astype(str)
    ba, bb = _bin_for_plot(p0_a, 10), _bin_for_plot(p0_b, 10)
    piv = pd.DataFrame({"a": ba, "b": bb, "y": y}).pivot_table(index="a", columns="b", values="y", aggfunc="mean")
    im2 = ax.imshow(piv.to_numpy() * 100, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_xticklabels([str(x)[:11] for x in piv.columns], rotation=40, ha="right", fontsize=6.6)
    ax.set_yticklabels([str(x)[:11] for x in piv.index], fontsize=6.6)
    ax.set_xlabel(p0_b)
    ax.set_ylabel(p0_a)
    ax.set_title(f"Attrition Rate (%) Heatmap: {p0_a} × {p0_b}")
    fig.colorbar(im2, ax=ax, fraction=0.042, pad=0.02, label="Attrition %")

    # (1,0) Adversarial validation feature importances + AUC banner
    ax = axes[1, 0]
    top_adv = adv_imp_s.head(12).iloc[::-1]
    ax.barh(np.arange(len(top_adv)), top_adv.to_numpy(), color="#8172B3", height=0.65)
    ax.set_yticks(np.arange(len(top_adv)))
    ax.set_yticklabels(top_adv.index, fontsize=7.6)
    ax.set_xlabel("LightGBM Split Importance (3-fold avg)")
    ax.set_title(f"Adversarial Validation (Train vs Test): AUC = {adv_auc:.5f}")
    verdict = "No meaningful train-test shift (random split)" if adv_auc < 0.505 else "Notable train-test shift detected!"
    ax.text(
        0.97,
        0.10,
        verdict,
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef3fa", edgecolor="#9ab0d1"),
    )

    # (1,1) Staircase / non-monotonicity: top numeric feature attrition rate + id trend inset
    ax = axes[1, 1]
    top_nm = fdf[fdf["kind"] == "num_mid"].sort_values("nonmono_gain", ascending=False).iloc[0]
    nm_col = str(top_nm["feature"])
    nm_g = pd.DataFrame({"v": train[nm_col], "y": y}).groupby("v")["y"].agg(["mean", "count"]).reset_index()
    nm_g = nm_g[nm_g["count"] >= 50]
    ax.plot(nm_g["v"], nm_g["mean"] * 100, color="#4C72B0", linewidth=1.2, marker=".", markersize=3, label=f"{nm_col} rate")
    if orig is not None:
        onm_g = pd.DataFrame({"v": orig[nm_col], "y": yo}).groupby("v")["y"].agg(["mean", "count"]).reset_index()
        onm_g = onm_g[onm_g["count"] >= 5]
        ax.scatter(onm_g["v"], onm_g["mean"] * 100, color="#DD514C", s=10, alpha=0.55, label="Orig 2026 (n≥5)")
    ax.set_xlabel(nm_col)
    ax.set_ylabel("Attrition Rate (%)")
    ax.set_title(f"Staircase / Non-Monotonic Signal: {nm_col} (ΔAUC={top_nm['nonmono_gain']:+.4f})")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    # Inset: id trend
    ins = ax.inset_axes([0.56, 0.09, 0.41, 0.34])
    ins.plot(np.arange(1, 21), id_rate * 100, color="#333", linewidth=1.1)
    ins.axhline(y.mean() * 100, color="#DD514C", linestyle="--", linewidth=0.8)
    ins.set_title(f"ID trend (AUC={id_auc:.4f})", fontsize=6.8)
    ins.set_xticks([1, 10, 20])
    ins.set_ylim(y.mean() * 100 - 0.8, y.mean() * 100 + 0.8)
    ins.tick_params(labelsize=6)

    fig.suptitle(
        "S6E12 EDA (4/4) — Interactions, Adversarial Validation & Synthetic Artifacts",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(EDA_DIR / "04_interactions_and_artifacts.png", bbox_inches="tight", dpi=DPI)
    plt.close(fig)

    # ==================================================================
    # Write concise quantitative markdown summary
    # ==================================================================
    top10_auc = fdf.sort_values("oof_te_auc", ascending=False).head(10)
    top5_nm = fdf[fdf["kind"] != "cat"].sort_values("nonmono_gain", ascending=False).head(6)
    top_corr_y = fdf[fdf["kind"] != "cat"].reindex(
        fdf[fdf["kind"] != "cat"]["corr_y"].abs().sort_values(ascending=False).index
    ).head(8)

    lines = [
        "# Playground Series S6E12 — EDA Summary",
        "",
        "## 1. Dataset Overview & Target",
        f"- **Shape:** `train.csv` = **{_fmt_int(len(train))} × {train.shape[1]}** (27 features + `id` + `attrition`), `test.csv` = **{_fmt_int(len(test))} × {test.shape[1]}**.",
        f"- **Original dataset:** `data/original_2026/employee_attrition_hr_2026.csv` = **{_fmt_int(len(orig))} × {orig.shape[1]}** (exact same 27 features; `employee_id` instead of `id`).",
        f"- **Target (`attrition`):** **{_fmt_int(int(y.sum()))}** `Yes` (**{y.mean()*100:.3f}%**) vs **{_fmt_int(int((1-y).sum()))}** `No` (**{(1-y).mean()*100:.3f}%**). Original dataset positive rate = **{yo.mean()*100:.3f}%** (closely matched).",
        f"- **Missing values:** **0** across train, test, and `orig_2026`.",
        f"- **Feature taxonomy:** {len(CAT_COLS)} categorical (`str`/`bool`), {len(low_card_num)} low-cardinality numeric (`≤15` unique), {len(mid_card_num)} mid-cardinality discrete numeric (`16–500` unique), {len(high_card_num)} high-cardinality numeric (`monthly_income`, {int(train['monthly_income'].nunique())} unique).",
        "",
        "## 2. Cardinality, Discreteness & Vocabulary Overlap",
        f"- **Almost every numeric feature is discrete:** {int(fdf['is_int'].sum())} exact integers, {int((fdf['is_1dec'] & ~fdf['is_int']).sum())} exact 1-decimal floats, only {int((~fdf['is_1dec'] & (fdf['kind'] != 'cat')).sum())} finer.",
        "- All 5 survey scores (`manager_support_score`, `burnout_score`, `engagement_score`, `work_life_balance_score`, `perceived_ai_job_risk`) have ~90–91 unique values (0.1 increments from 1.0 to 10.0).",
        f"- **Unseen test values:** `monthly_income` has {int(fdf.loc[fdf['feature']=='monthly_income','unseen_test_vals'].iloc[0])} test values unseen in train; all other features combined have {int(fdf.loc[fdf['feature']!='monthly_income','unseen_test_vals'].sum())}.",
        f"- **Original-dataset vocabulary novelty (train rows absent in `orig_2026`):** `monthly_income` = {float(fdf.loc[fdf['feature']=='monthly_income','tr_rows_not_in_orig_pct'].iloc[0]):.2f}%; next highest = {fdf[fdf['feature']!='monthly_income'].sort_values('tr_rows_not_in_orig_pct', ascending=False).iloc[0]['feature']} ({fdf[fdf['feature']!='monthly_income'].sort_values('tr_rows_not_in_orig_pct', ascending=False).iloc[0]['tr_rows_not_in_orig_pct']:.2f}%).",
        "",
        "## 3. Univariate Predictive Power (Top 10 by 5-Fold OOF-TE AUC)",
        "| Feature | Kind | nunique | Raw AUC (sym) | OOF-TE AUC | Non-mono Δ | Pearson r |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in top10_auc.iterrows():
        ra = f"{r['raw_auc_sym']:.5f}" if np.isfinite(r["raw_auc_sym"]) else "—"
        nm = f"{r['nonmono_gain']:+.5f}" if np.isfinite(r["nonmono_gain"]) else "—"
        cr = f"{r['corr_y']:+.4f}" if np.isfinite(r["corr_y"]) else "—"
        lines.append(
            f"| `{r['feature']}` | {r['kind']} | {int(r['train_nunique'])} | {ra} | **{r['oof_te_auc']:.5f}** | {nm} | {cr} |"
        )

    lines += [
        "",
        "### Largest Non-Monotonic / Staircase Gains (`OOF-TE AUC − Raw |AUC|`)",
    ]
    for _, r in top5_nm.iterrows():
        lines.append(
            f"- `{r['feature']}` (nu={int(r['train_nunique'])}): raw `{r['raw_auc_sym']:.5f}` → OOF-TE `{r['oof_te_auc']:.5f}` (**{r['nonmono_gain']:+.5f}**)."
        )

    lines += [
        "",
        "## 4. Pairwise Interactions & Synthetic Artifacts",
        f"- **Adversarial validation (train vs test, 3-fold LGB, 300k rows):** AUC = **`{adv_auc:.5f}`** → no meaningful train/test distribution shift (max KS across numerics = `{fdf['ks_tr_te'].max():.5f}`).",
        f"- **ID trend:** `roc_auc(y, id)` = **`{id_auc:.5f}`** (20-quantile attrition rate ranges `{id_rate.min()*100:.2f}%`–`{id_rate.max()*100:.2f}%`) → `id` is pure random noise; exclude.",
        f"- **Exact duplicates:** train extra duplicate rows = **{_fmt_int(n_tr_dup_extra)}** ({n_tr_dup_rows} rows in duplicate groups, **{n_conflict_groups}** with conflicting labels); test extra duplicates = **{_fmt_int(n_te_dup_extra)}**; exact train∩test overlap = **{_fmt_int(n_tr_te_overlap)}**; exact train∩orig overlap = **{_fmt_int(n_tr_orig_overlap)}**.",
        f"- **`monthly_income` rounding/boundary artifacts:** `mod 10 == 0` = `{mi_mod10_0:.2f}%` (expected 10%), `mod 100 == 0` = `{mi_mod100_0:.2f}%` (expected 1%), `mod 500 == 0` = `{mi_mod500_0:.2f}%`; pinned at min (`{int(mi.min())}`) = `{mi_at_min:,}` rows, at max (`{int(mi.max())}`) = `{mi_at_max:,}` rows.",
        "",
        "### Domain-Consistency (Synthetic-Impossible) Rows",
    ]
    for k, info in anomaly_rates.items():
        if info["pos_rate_true"] is not None:
            lines.append(
                f"- `{k}`: **{info['count']:,}** rows ({info['pct']:.2f}%), attrition rate = **{info['pos_rate_true']*100:.2f}%** vs `{info['pos_rate_false']*100:.2f}%` otherwise."
            )

    lines += [
        "",
        "### Top 8 Pairwise 2D Interaction Uplifts (Joint OOF-TE vs Additive Logit Sum)",
        "| Pair | Additive AUC | Joint AUC | Uplift (×1e-3) |",
        "|---|---:|---:|---:|",
    ]
    for _, r in pdf.head(8).iterrows():
        lines.append(
            f"| `{r['pair']}` | {r['add_auc']:.5f} | {r['joint_auc']:.5f} | **{r['uplift']*1000:+.3f}** |"
        )

    lines += [
        "",
        "### Original-2026 Value-Level Attrition Rate Alignment (Top 8 by Pearson r)",
    ]
    for _, r in oadf.head(8).iterrows():
        lines.append(f"- `{r['feature']}` ({int(r['n_shared_vals'])} shared vals): r = **{r['rate_corr']:+.4f}**.")

    lines += [
        "",
        "## 5. Concrete FE & Modeling Hypotheses",
        "1. **Fix baseline categorical bug + native categorical splits:** The existing `train_lgb.py` and `train_xgb.py` convert `CAT_COLS` to `int32` codes without passing `categorical_feature` / `enable_categorical=True`, forcing ordinal splits on `job_role` (25) and `department` (8). Passing true categoricals + dual representations should help immediately.",
        "2. **Exact-value OOF Target Encoding (mean + count) & `orig_2026` Target Encoding for ALL discrete features:** Because nearly every numeric column has ≤320 exact values with sharp synthetic staircase jumps, treating every column as a discrete token and computing strictly fold-internal smoothed OOF-TE (and exact `orig_2026` target-rate lookup, which never touches validation labels) captures non-monotonic value-level spikes that standard shallow GBDT trees miss.",
        "3. **Full (train+test) frequency encoding:** Since adversarial validation AUC ≈ 0.500 (no shift), train+test value counts give high-precision synthetic-generator density estimates for all 27 features.",
        "4. **High-uplift 2-way pair OOF-TE + frequency encoding:** Encode the top EDA interaction pairs (and key `(job_role, department)`, `(burnout, engagement)`, etc.) with strictly out-of-fold smoothed target encoding.",
        "5. **Group aggregations & domain/synthetic-anomaly features:** Group mean/std/z-score of top numeric features (`monthly_income`, `burnout_score`, `overtime_hours_per_week`, `engagement_score`) by `job_role`, `department`, `job_level`; plus ratios (`tenure_ratio`, `promo_gap`, `income_per_level`, `burnout_minus_engage`) and explicit synthetic-impossible flags (`years_at_company > total_working_years`, `years_since_promotion > years_at_company`, `total_working_years > age - 18`, `remote_with_commute > 0`), plus `monthly_income` modulo/boundary flags if spikes exist.",
        "6. **Regularized shallow vs medium-depth diverse GBDTs + linear/logistic model on OOF-TE tokens:** Use `StratifiedKFold(5, shuffle=True, random_state=42)` (matching `train_lgb.py` and `train_xgb.py`). In a 700k-row mostly-additive Playground dataset, combine shallow regularized LightGBM (`num_leaves=5–15`), XGBoost GPU (`max_depth=2–4`), CatBoost GPU (with native ordered target statistics on value tokens + pairs), and L2 Logistic Regression on standardized value-token OOF-TE/OHE features, then blend with rank/logit/Ridge stacking.",
        "",
        "## 6. Generated Artifacts",
        "- `reports/eda/01_target_and_distributions.png`",
        "- `reports/eda/02_missingness_and_cardinality.png`",
        "- `reports/eda/03_univariate_auc_and_corr.png`",
        "- `reports/eda/04_interactions_and_artifacts.png`",
        "- `reports/eda/eda_stats.json`",
        "",
    ]

    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {SUMMARY_PATH} and 4 PNGs in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    run()
