"""Exp 22: EDA-backed feature engineering ablation & lightweight modeling check on V5 baseline.

Strict anti-overfitting protocol:
  - Exact V5_5g_nocnt baseline (cont_only_clip, AFT-Logistic a=0.6, 10x5-fold seed=42)
  - Strictly trial-safe candidates only (no raw visit counts, no MedDRA/AE counts, no duplicate leakage,
    no QRSINTERV/PRINTERV which are 100% NaN in STUDYTYPE=1 test rows)
  - Paired 10-repeat win-rate + 4-fold LOSO domain-shift check (NSAI->Fulv, Post->PreMeno, Old->Young, Incomp->Complete)
  - Non-linear verification (GPU Poly-2/RBF/Laplacian Kernel AFT, bounded CB-AFT)
  - Lightweight modeling checks (IPCW-weighted AFT, high-L2 Kernel AFT, CoxPH, Pairwise/Huber Rank)
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import QuantileTransformer
import torch
import torch.nn.functional as F
from catboost import CatBoostRegressor

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))

import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from features_v4 import add_v4_features
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore

DATA_DIR = os.path.join(BASE, "data")


# ---------------------------------------------------------------------------
# Exact V5 preprocessing (copied inline to avoid importing exp18 top-level)
# ---------------------------------------------------------------------------
def prep_v5(Ftr, Fva, cols, scale="std", clip_q=0.01, z_clip=8.0, seed=42):
    A = Ftr[cols].to_numpy(np.float64, copy=True)
    B = Fva[cols].to_numpy(np.float64, copy=True)
    ma, mb = ~np.isfinite(A), ~np.isfinite(B)
    med = np.nanmedian(A, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    A = np.where(ma, med, A)
    B = np.where(mb, med, B)
    if clip_q and clip_q > 0:
        for j in range(A.shape[1]):
            if len(np.unique(A[:, j])) > 5:
                lo, hi = np.quantile(A[:, j], [clip_q, 1.0 - clip_q])
                A[:, j] = np.clip(A[:, j], lo, hi)
                B[:, j] = np.clip(B[:, j], lo, hi)
    if scale == "rankgauss":
        nu = np.array([len(np.unique(A[:, j])) for j in range(A.shape[1])])
        cont = nu > 8
        if cont.any():
            qt = QuantileTransformer(n_quantiles=min(200, len(A)), output_distribution="normal", random_state=seed)
            A[:, cont] = qt.fit_transform(A[:, cont])
            B[:, cont] = qt.transform(B[:, cont])
    mu = A.mean(axis=0)
    sd = np.where(A.std(axis=0) > 1e-8, A.std(axis=0), 1.0)
    A = (A - mu) / sd
    B = (B - mu) / sd
    if z_clip is not None:
        A = np.clip(A, -z_clip, z_clip)
        B = np.clip(B, -z_clip, z_clip)
    return A, B


def prep_col_v5(atr, ava, clip_q=0.01, z_clip=8.0):
    """Strictly column-wise identical to prep_v5(scale='std') for fast +1 feature ablation."""
    a = np.asarray(atr, dtype=np.float64).copy()
    b = np.asarray(ava, dtype=np.float64).copy()
    ma, mb = ~np.isfinite(a), ~np.isfinite(b)
    med = float(np.nanmedian(a)) if np.any(~ma) else 0.0
    a[ma] = med
    b[mb] = med
    if clip_q and len(np.unique(a)) > 5:
        lo, hi = np.quantile(a, [clip_q, 1.0 - clip_q])
        a = np.clip(a, lo, hi)
        b = np.clip(b, lo, hi)
    mu = a.mean()
    sd = a.std()
    sd = sd if sd > 1e-8 else 1.0
    a = np.clip((a - mu) / sd, -z_clip, z_clip)
    b = np.clip((b - mu) / sd, -z_clip, z_clip)
    return a[:, None], b[:, None]


# ---------------------------------------------------------------------------
# Candidate Feature Engineering (Exp 22)
# ---------------------------------------------------------------------------
def _safe_read(path, cols):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df
    return pd.DataFrame(columns=cols)


def _dedup_median(df, day_col, num_cols):
    if len(df) == 0:
        return df
    df = df.copy()
    df[day_col] = pd.to_numeric(df[day_col], errors="coerce")
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[day_col])
    if len(df) == 0:
        return df
    return df.groupby(["USUBJID", day_col], as_index=False)[num_cols].median()


def _bsl_late(df, day_col, val_col, ids, bsl_max=14.0, late_min=45.0):
    """Baseline (<=14d, closest to day 0) and late (>=45d, last) on already-deduped frame."""
    bsl_out = np.full(len(ids), np.nan, dtype=float)
    lat_out = np.full(len(ids), np.nan, dtype=float)
    sub = df[["USUBJID", day_col, val_col]].dropna(subset=[val_col]).copy()
    if len(sub) == 0:
        return bsl_out, lat_out
    sub = sub.sort_values(["USUBJID", day_col])
    b = sub[sub[day_col] <= bsl_max].copy()
    if len(b) > 0:
        b["_d0"] = b[day_col].abs()
        bsl_out = b.sort_values(["USUBJID", "_d0"]).groupby("USUBJID")[val_col].first().reindex(ids).to_numpy(float)
    l = sub[sub[day_col] >= late_min]
    if len(l) > 0:
        lat_out = l.groupby("USUBJID")[val_col].last().reindex(ids).to_numpy(float)
    return bsl_out, lat_out


def build_exp22_candidates(feat_tr, main_tr, data_dir, split="train"):
    ids = main_tr["USUBJID"].astype(str).values
    f = feat_tr.copy()
    f.index = ids
    m = main_tr.copy()
    m["USUBJID"] = m["USUBJID"].astype(str)
    m = m.set_index("USUBJID").loc[ids]
    sub_dir = os.path.join(data_dir, split)
    cands = {}

    # ------------------------------------------------------------------
    # Group 1: Strict physiological ECG cleaning BEFORE median dedup
    # NOTE: QRSINTERV and PRINTERV are 100% NaN in STUDYTYPE=1 test rows -> SKIPPED.
    # ------------------------------------------------------------------
    ecg = _safe_read(os.path.join(sub_dir, "ECG.csv"), ["USUBJID", "ECGDAY", "QTCFTIME", "RRINTERV", "EGHEARTRAT"])
    ecg["USUBJID"] = ecg["USUBJID"].astype(str)
    ecg = ecg[ecg["USUBJID"].isin(ids)].copy()
    for c in ["ECGDAY", "QTCFTIME", "RRINTERV", "EGHEARTRAT"]:
        ecg[c] = pd.to_numeric(ecg[c], errors="coerce")

    ecg_clip = ecg.copy()
    ecg_clip["QTCFTIME"] = ecg_clip["QTCFTIME"].clip(300, 600)
    ecg_clip["RRINTERV"] = ecg_clip["RRINTERV"].clip(300, 1500)
    ecg_clip["EGHEARTRAT"] = ecg_clip["EGHEARTRAT"].clip(35, 160)
    ecg_clip_dd = _dedup_median(ecg_clip, "ECGDAY", ["QTCFTIME", "RRINTERV", "EGHEARTRAT"])

    ecg_mask = ecg.copy()
    ecg_mask["RRINTERV"] = ecg_mask["RRINTERV"].where(ecg_mask["RRINTERV"].between(300, 1500))
    ecg_mask["QTCFTIME"] = ecg_mask["QTCFTIME"].where(ecg_mask["QTCFTIME"].between(300, 600))
    ecg_mask_dd = _dedup_median(ecg_mask, "ECGDAY", ["QTCFTIME", "RRINTERV"])

    ecg_rr_mean_clean = ecg_clip_dd.groupby("USUBJID")["RRINTERV"].mean().reindex(ids).to_numpy(float) if len(ecg_clip_dd) else np.full(len(ids), np.nan)
    ecg_hr_mean_clean = ecg_clip_dd.groupby("USUBJID")["EGHEARTRAT"].mean().reindex(ids).to_numpy(float) if len(ecg_clip_dd) else np.full(len(ids), np.nan)
    ecg_qtcf_mean_clean = ecg_clip_dd.groupby("USUBJID")["QTCFTIME"].mean().reindex(ids).to_numpy(float) if len(ecg_clip_dd) else np.full(len(ids), np.nan)
    ecg_rr_mean_mask = ecg_mask_dd.groupby("USUBJID")["RRINTERV"].mean().reindex(ids).to_numpy(float) if len(ecg_mask_dd) else np.full(len(ids), np.nan)

    qt_b, qt_l = _bsl_late(ecg_clip_dd, "ECGDAY", "QTCFTIME", ids)
    hr_b, hr_l = _bsl_late(ecg_clip_dd, "ECGDAY", "EGHEARTRAT", ids)
    rr_b, rr_l = _bsl_late(ecg_clip_dd, "ECGDAY", "RRINTERV", ids)

    cands["e22_ecg_rr_mean_clean"] = ecg_rr_mean_clean
    cands["e22_ecg_rr_mean_mask"] = ecg_rr_mean_mask
    cands["e22_ecg_hr_mean_clean"] = ecg_hr_mean_clean
    cands["e22_ecg_qtcf_mean_clean"] = ecg_qtcf_mean_clean
    cands["e22_ecg_qtcf_delta_late_bsl"] = qt_l - qt_b
    cands["e22_ecg_hr_delta_late_bsl"] = hr_l - hr_b
    cands["e22_ecg_rr_delta_late_bsl"] = rr_l - rr_b
    # Also include higher-coverage on-tx (>0 vs <=0) deltas on clean median-deduped ECG for comparison
    bsl0 = ecg_clip_dd[ecg_clip_dd["ECGDAY"] <= 0] if len(ecg_clip_dd) else ecg_clip_dd
    ontx0 = ecg_clip_dd[ecg_clip_dd["ECGDAY"] > 0] if len(ecg_clip_dd) else ecg_clip_dd
    if len(bsl0) > 0 and len(ontx0) > 0:
        cands["e22_ecg_rr_delta_ontx_clean"] = ontx0.groupby("USUBJID")["RRINTERV"].mean().reindex(ids).to_numpy(float) - bsl0.groupby("USUBJID")["RRINTERV"].mean().reindex(ids).to_numpy(float)
        cands["e22_ecg_hr_delta_ontx_clean"] = ontx0.groupby("USUBJID")["EGHEARTRAT"].mean().reindex(ids).to_numpy(float) - bsl0.groupby("USUBJID")["EGHEARTRAT"].mean().reindex(ids).to_numpy(float)
        cands["e22_ecg_qtcf_delta_ontx_clean"] = ontx0.groupby("USUBJID")["QTCFTIME"].mean().reindex(ids).to_numpy(float) - bsl0.groupby("USUBJID")["QTCFTIME"].mean().reindex(ids).to_numpy(float)
    else:
        for k in ["e22_ecg_rr_delta_ontx_clean", "e22_ecg_hr_delta_ontx_clean", "e22_ecg_qtcf_delta_ontx_clean"]:
            cands[k] = np.full(len(ids), np.nan)

    # ------------------------------------------------------------------
    # Group 2: METALOC4 biological interactions
    # (metaloc4_x_ecog_last is already ecog_x_liver in fs_v5_n)
    # ------------------------------------------------------------------
    liv = f["metaloc4"].to_numpy(float)
    wt_ontx = f["v4_wt_ontx_pct"].to_numpy(float)
    wt_dlt = f["wt_pct_delta"].to_numpy(float)
    cands["e22_metaloc4_x_wt_pct"] = liv * np.where(np.isfinite(wt_ontx), wt_ontx, 0.0)
    cands["e22_metaloc4_x_wt_pct_all"] = liv * np.where(np.isfinite(wt_dlt), wt_dlt, 0.0)
    cands["e22_metaloc4_x_n_meta"] = liv * f["n_meta_sites"].to_numpy(float)
    cands["e22_metaloc4_x_young"] = liv * f["age_young"].to_numpy(float)  # same as v4_liver_x_young (not in fs_v5_n)
    cands["e22_metaloc4_x_prior_med_any"] = liv * f["pm_has"].to_numpy(float)
    cands["e22_metaloc4_x_histgrad3"] = liv * f["histgrad_high"].fillna(0.0).to_numpy(float)

    # ------------------------------------------------------------------
    # Group 3: Prior-therapy timing with date-inversion guard (end >= start)
    # ------------------------------------------------------------------
    pm = _safe_read(
        os.path.join(sub_dir, "PriorMED.csv"),
        ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDREAS"],
    )
    pm["USUBJID"] = pm["USUBJID"].astype(str)
    pm = pm[pm["USUBJID"].isin(ids)].copy()
    for c in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDREAS"]:
        pm[c] = pd.to_numeric(pm[c], errors="coerce")

    pm_inv_count = 0
    if len(pm) > 0:
        orig_end_na = pm["PTMEDENDDAY"].isna()
        inv = pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].notna() & (pm["PTMEDENDDAY"] < pm["PTMEDSTARTDAY"])
        pm_inv_count = int(inv.sum())
        pm.loc[inv, "PTMEDENDDAY"] = np.nan
        pm["dur"] = (pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"]).clip(lower=0)
        pm["ongoing"] = (pm["PTMEDSTARTDAY"].notna() & orig_end_na).astype(float)
        pm["eff_end"] = np.where(pm["ongoing"] == 1, 0.0, pm["PTMEDENDDAY"])
        gp = pm.groupby("USUBJID")
        last_end = gp["eff_end"].max().reindex(ids).to_numpy(float)
        tfi_pm = np.maximum(-last_end, 0.0)
        has_end = np.isfinite(last_end)
        cands["e22_tfi_priormed_last"] = np.where(has_end, np.log1p(tfi_pm), np.nan)
        tot_dur = gp["dur"].sum(min_count=1).reindex(ids).fillna(0.0).to_numpy(float)
        cands["e22_priormed_dur_tot"] = np.log1p(tot_dur / 365.25)
        cands["e22_priormed_end_lt1y_g"] = np.where(has_end, (tfi_pm <= 365.0).astype(float), 0.0)
        cands["e22_priormed_end_lt2y_g"] = np.where(has_end, (tfi_pm <= 730.0).astype(float), 0.0)
        is_ong_rec = (pm["ongoing"] == 1) | (pm["eff_end"] > -30.0)
        cands["e22_priormed_ongoing_or_recent"] = is_ong_rec.groupby(pm["USUBJID"]).any().reindex(ids, fill_value=False).to_numpy(float)
        cands["e22_prior_med_n_distinct_cls"] = gp["PTMEDNAM"].nunique().reindex(ids, fill_value=0).to_numpy(float)
    else:
        cands["e22_tfi_priormed_last"] = np.full(len(ids), np.nan)
        for k in ["e22_priormed_dur_tot", "e22_priormed_end_lt1y_g", "e22_priormed_end_lt2y_g", "e22_priormed_ongoing_or_recent", "e22_prior_med_n_distinct_cls"]:
            cands[k] = np.zeros(len(ids))

    pr = _safe_read(os.path.join(sub_dir, "PriorRAD.csv"), ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY"])
    pr["USUBJID"] = pr["USUBJID"].astype(str)
    pr = pr[pr["USUBJID"].isin(ids)].copy()
    for c in ["RADIOSTARTDAY", "RADIOENDDAY"]:
        pr[c] = pd.to_numeric(pr[c], errors="coerce")
    pr_inv_count = 0
    if len(pr) > 0:
        inv_r = pr["RADIOSTARTDAY"].notna() & pr["RADIOENDDAY"].notna() & (pr["RADIOENDDAY"] < pr["RADIOSTARTDAY"])
        pr_inv_count = int(inv_r.sum())
        pr.loc[inv_r, "RADIOENDDAY"] = np.nan
        lr = pr.groupby("USUBJID")["RADIOENDDAY"].max().reindex(ids).to_numpy(float)
        cands["e22_tfi_priorrad_last"] = np.where(np.isfinite(lr), np.log1p(np.maximum(-lr, 0.0)), np.nan)
    else:
        cands["e22_tfi_priorrad_last"] = np.full(len(ids), np.nan)

    sd = pd.to_numeric(m["STAGEINITDAY"], errors="coerce").to_numpy(float)
    cands["e22_stageinit_to_tx_log"] = np.where(np.isfinite(sd), np.log1p(np.maximum(-sd, 0.0)), np.nan)

    # ------------------------------------------------------------------
    # Group 4: On-treatment longitudinal trajectories (Days 0-99)
    # ------------------------------------------------------------------
    qs1 = _safe_read(os.path.join(sub_dir, "QS1.csv"), ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"])
    qs1["USUBJID"] = qs1["USUBJID"].astype(str)
    qs1 = _dedup_median(qs1[qs1["USUBJID"].isin(ids)], "QSDAY", ["SCORE1", "SCORE2", "SCORE3"])
    for c in ["SCORE1", "SCORE2", "SCORE3"]:
        if len(qs1) > 0:
            qs1[c] = qs1[c].clip(0, 100)
        b, l = _bsl_late(qs1, "QSDAY", c, ids)
        cl = c.lower()
        cands[f"e22_qs_{cl}_chg"] = l - b
        cands[f"e22_qs_{cl}_late"] = l

    qs2 = _safe_read(os.path.join(sub_dir, "QS2.csv"), ["USUBJID", "QSDAY", "SCORE4", "SCORE5"])
    qs2["USUBJID"] = qs2["USUBJID"].astype(str)
    qs2 = _dedup_median(qs2[qs2["USUBJID"].isin(ids)], "QSDAY", ["SCORE4", "SCORE5"])
    for c in ["SCORE4", "SCORE5"]:
        if len(qs2) > 0:
            qs2[c] = qs2[c].clip(0, 100)
        b, l = _bsl_late(qs2, "QSDAY", c, ids)
        cl = c.lower()
        cands[f"e22_qs_{cl}_chg"] = l - b
        cands[f"e22_qs_{cl}_late"] = l

    # ECOG
    ecog_max = f["ecog_max"].to_numpy(float)
    cands["e22_ecog_ge2_any"] = np.where(np.isfinite(ecog_max), (ecog_max >= 2.0).astype(float), np.nan)
    cands["e22_ecog_slope30"] = f["v4_ecog_slope30"].to_numpy(float)  # from V4, not in fs_v5_n
    cands["e22_ecog_twa"] = f["v4_ecog_twa"].to_numpy(float)  # from V4, not in fs_v5_n

    # VS (clip before same-day median dedup)
    vs = _safe_read(os.path.join(sub_dir, "VS.csv"), ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
    vs["USUBJID"] = vs["USUBJID"].astype(str)
    vs = vs[vs["USUBJID"].isin(ids)].copy()
    for c, lo, hi in [("HRTRATE", 35, 160), ("SYSBP", 70, 240), ("DIABP", 35, 145), ("WEIGHT", 30, 200), ("HEIGHT", 120, 215)]:
        vs[c] = pd.to_numeric(vs[c], errors="coerce").clip(lo, hi)
    vs_dd = _dedup_median(vs, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
    vs_hr_mean = np.full(len(ids), np.nan)
    if len(vs_dd) > 0:
        vs_dd = vs_dd.sort_values(["USUBJID", "VSTESTDAY"])
        vs_dd["PP"] = (vs_dd["SYSBP"] - vs_dd["DIABP"]).clip(10, 140)
        vs_dd["MAP"] = vs_dd["DIABP"] + vs_dd["PP"] / 3.0
        ht_med = vs_dd.groupby("USUBJID")["HEIGHT"].median()
        vs_dd["BMI"] = (vs_dd["WEIGHT"] / (vs_dd["USUBJID"].map(ht_med) / 100.0) ** 2).clip(12, 65)

        bmi_last = vs_dd.dropna(subset=["BMI"]).groupby("USUBJID")["BMI"].last().reindex(ids).to_numpy(float)
        cands["e22_vs_bmi_last"] = bmi_last
        cands["e22_vs_bmi_low_20"] = np.where(np.isfinite(bmi_last), (bmi_last < 20.0).astype(float), np.nan)
        cands["e22_vs_pp_mean"] = vs_dd.groupby("USUBJID")["PP"].mean().reindex(ids).to_numpy(float)
        cands["e22_vs_pp_last"] = vs_dd.dropna(subset=["PP"]).groupby("USUBJID")["PP"].last().reindex(ids).to_numpy(float)
        cands["e22_vs_map_mean"] = vs_dd.groupby("USUBJID")["MAP"].mean().reindex(ids).to_numpy(float)
        cands["e22_vs_map_last"] = vs_dd.dropna(subset=["MAP"]).groupby("USUBJID")["MAP"].last().reindex(ids).to_numpy(float)
        vs_hr_mean = vs_dd.groupby("USUBJID")["HRTRATE"].mean().reindex(ids).to_numpy(float)
        cands["e22_vs_hr_last"] = vs_dd.dropna(subset=["HRTRATE"]).groupby("USUBJID")["HRTRATE"].last().reindex(ids).to_numpy(float)
        vh_b, vh_l = _bsl_late(vs_dd, "VSTESTDAY", "HRTRATE", ids)
        cands["e22_vs_hr_delta_late_bsl"] = vh_l - vh_b
        vw_b, _ = _bsl_late(vs_dd, "VSTESTDAY", "WEIGHT", ids)
        vw_min = vs_dd.groupby("USUBJID")["WEIGHT"].min().reindex(ids).to_numpy(float)
        cands["e22_vs_wt_nadir_pct"] = np.where(np.isfinite(vw_b) & (vw_b > 0) & np.isfinite(vw_min), (vw_min - vw_b) / vw_b, np.nan)
    else:
        for k in ["e22_vs_bmi_last", "e22_vs_bmi_low_20", "e22_vs_pp_mean", "e22_vs_pp_last",
                  "e22_vs_map_mean", "e22_vs_map_last", "e22_vs_hr_last", "e22_vs_hr_delta_late_bsl", "e22_vs_wt_nadir_pct"]:
            cands[k] = np.full(len(ids), np.nan)

    cands["e22_vs_wt_loss_5pct"] = np.where(np.isfinite(wt_ontx), (wt_ontx <= -0.05).astype(float), np.nan)

    # HR cross-table concordance / 3-source fused resting HR
    rr_hr = np.where(np.isfinite(ecg_rr_mean_clean) & (ecg_rr_mean_clean > 0), 60000.0 / ecg_rr_mean_clean, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cands["e22_fused_hr_3src"] = np.nanmean(np.column_stack([vs_hr_mean, ecg_hr_mean_clean, rr_hr]), axis=1)
    cands["e22_hr_concordance_diff"] = vs_hr_mean - ecg_hr_mean_clean
    cands["e22_hr_concordance_abs"] = np.abs(vs_hr_mean - ecg_hr_mean_clean)

    cand_df = pd.DataFrame(cands, index=ids).replace([np.inf, -np.inf], np.nan)
    return cand_df, {"pm_inv": pm_inv_count, "pr_inv": pr_inv_count}


# ---------------------------------------------------------------------------
# Lightweight GPU Kernels & Alternative Survival Losses
# ---------------------------------------------------------------------------
def spectral_map_gpu(Xtr, Xva, kernel="poly2", gamma_mult=1.0, coef0=1.0, rank=190):
    A = torch.from_numpy(Xtr).to(DEVICE, dtype=torch.float64)
    B = torch.from_numpy(Xva).to(DEVICE, dtype=torch.float64)
    p = max(Xtr.shape[1], 1)
    gamma = gamma_mult / p
    if kernel == "poly2":
        Ktr = (gamma * (A @ A.T) + coef0).pow(2)
        Kva = (gamma * (B @ A.T) + coef0).pow(2)
    elif kernel == "rbf":
        Ktr = torch.exp(-gamma * torch.cdist(A, A, p=2.0).pow(2))
        Kva = torch.exp(-gamma * torch.cdist(B, A, p=2.0).pow(2))
    elif kernel == "laplacian":
        Ktr = torch.exp(-gamma * torch.cdist(A, A, p=1.0))
        Kva = torch.exp(-gamma * torch.cdist(B, A, p=1.0))
    else:
        raise ValueError(kernel)
    rm, cm, tm = Ktr.mean(1, keepdim=True), Ktr.mean(0, keepdim=True), Ktr.mean()
    Kc = Ktr - rm - cm + tm
    Kvc = Kva - Kva.mean(1, keepdim=True) - cm + tm
    ev, U = torch.linalg.eigh(Kc)
    ev, U = ev.flip(0), U.flip(1)
    r = min(rank, int((ev > 1e-8).sum().item()))
    s, U = ev[:r], U[:, :r]
    return (U * torch.sqrt(s)[None, :]).cpu().numpy(), (Kvc @ (U / torch.sqrt(s)[None, :])).cpu().numpy()


def fit_pairwise_gpu(Xtr, Tt, Et, Xva, alpha=0.8, loss_type="logistic", gap_alpha=0.0, huber_delta=0.5, max_iter=50):
    t, e = np.asarray(Tt, np.float64), np.asarray(Et, np.int32)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    ii, jj = np.where(ok & (e[:, None] == 1))
    if gap_alpha > 0:
        ts = np.maximum(t - 99.0, 1.0)
        pw = np.maximum(np.log(ts[jj] / ts[ii]), 1e-3) ** gap_alpha
    else:
        pw = np.ones(len(ii), np.float64)
    pw = pw / pw.sum()

    Xt = torch.from_numpy(Xtr).to(DEVICE, dtype=torch.float32)
    Xv = torch.from_numpy(Xva).to(DEVICE, dtype=torch.float32)
    it, jt = torch.from_numpy(ii).to(DEVICE), torch.from_numpy(jj).to(DEVICE)
    pt = torch.from_numpy(pw.astype(np.float32)).to(DEVICE)
    w = torch.zeros(Xt.shape[1], device=DEVICE, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        r = torch.clamp(Xt @ w, -25.0, 25.0)
        d = r[it] - r[jt]  # want d > 0 (earlier event i has higher risk)
        if loss_type == "logistic":
            pl = F.softplus(-d)
        elif loss_type == "huber_hinge":
            # Smooth Huberized hinge loss (margin = 1.0, transition delta = huber_delta)
            u = 1.0 - d
            pl = torch.where(
                u <= 0.0,
                torch.zeros_like(u),
                torch.where(u < huber_delta, 0.5 * u * u / huber_delta, u - 0.5 * huber_delta),
            )
        else:
            raise ValueError(loss_type)
        loss = torch.sum(pt * pl) + 0.5 * alpha * torch.dot(w, w)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Xv @ w).cpu().numpy().astype(np.float64)


def compute_cox_cens_ipcw(Xc, Tt, Et, alpha=2.0, clip_lo=0.4, clip_hi=3.0):
    """Stabilized IPCW weights via CoxPH censoring model on (T, 1-E): w_i = G_km(T_i-) / G_cox(T_i- | Xc_i)."""
    ec = (1 - Et).astype(np.float64)
    if ec.sum() < 10:
        return np.ones(len(Tt), dtype=np.float64)
    w_c = s2.fit_cox_ridge(Xc, Tt, ec, alpha=alpha)
    eta = np.clip(Xc @ w_c, -5.0, 5.0)
    exp_eta = np.exp(eta)
    # Breslow baseline cumulative censoring hazard
    order = np.argsort(Tt, kind="mergesort")
    ts, ecs, ees = Tt[order], ec[order], exp_eta[order]
    ut, inv, cnt = np.unique(ts, return_inverse=True, return_counts=True)
    # Risk set sum at each unique time
    rs = np.cumsum(ees[::-1])[::-1]
    first_idx = np.r_[0, np.cumsum(cnt)[:-1]]
    risk_u = rs[first_idx]
    ev_u = np.bincount(inv, weights=ecs)
    dh_u = ev_u / np.maximum(risk_u, 1e-8)
    H_u = np.r_[0.0, np.cumsum(dh_u)[:-1]]  # left-continuous H(t-)
    H_i = H_u[inv]
    # Unsort
    H_orig = np.empty_like(H_i)
    H_orig[order] = H_i
    G_cox = np.clip(np.exp(-H_orig * exp_eta), 0.15, 1.0)
    G_km = s2.censor_km(Tt, Et, Tt)
    sw = np.clip(G_km / G_cox, clip_lo, clip_hi)
    return sw / sw.mean()


def fit_aft_weighted_init(X, times, events, sw, alpha=0.6, shift=99.0):
    """Same as s2.fit_aft_weighted with median(y) intercept init and safe z clipping."""
    y = np.log(np.maximum(times - shift, 1.0))
    e = events.astype(np.float64)
    n, p = X.shape
    sw = np.asarray(sw, dtype=np.float64)
    sw = sw / max(sw.mean(), 1e-8)

    def obj(params):
        w, b, ls = params[:p], params[p], np.clip(params[p + 1], -3.0, 3.0)
        inv_s = np.exp(-ls)
        z = np.clip((y - b + X @ w) * inv_s, -25.0, 25.0)
        sp = np.logaddexp(0.0, z)
        sig = expit(z)
        loss = np.sum(sw * (e * (ls - z + 2.0 * sp) + (1.0 - e) * sp)) / n + 0.5 * alpha * np.dot(w, w)
        dz = sw * (e * (-1.0 + 2.0 * sig) + (1.0 - e) * sig) / n
        return loss, np.r_[(X.T @ dz) * inv_s + alpha * w, -np.sum(dz) * inv_s, np.sum(sw * e) / n - np.sum(dz * z)]

    init = np.zeros(p + 2)
    init[p] = float(np.median(y))
    return minimize(obj, init, jac=True, method="L-BFGS-B", options={"maxiter": 200}).x[:p]


def main():
    t_start = time.time()
    print(f"=== Exp 22: EDA-Backed FE & Lightweight Modeling (DEVICE={DEVICE}) ===", flush=True)

    feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
    feat_tr = s2.add_v3_features(feat_tr, main_tr, DATA_DIR, "train")
    feat_tr = add_v4_features(feat_tr, main_tr, DATA_DIR, "train")
    feat_tr.index = main_tr["USUBJID"].astype(str).values
    feat_full, _, _ = bf_full(DATA_DIR, "train")

    T = main_tr["PROGRESSDAY"].to_numpy(float)
    E = main_tr["PROGRESS"].to_numpy(int)
    proxies = make_domain_proxies(main_tr, feat_full)
    nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)
    uniq = lambda lst: [c for c in dict.fromkeys(lst) if c in nonconst]

    strong_core_nocnt = uniq([
        "agegroup", "age_cap4", "age_sq", "age_lt50", "age_50_60", "age_60_70", "age_70_80", "age_young", "age_old", "is_premeno",
        "stage_init", "is_denovo", "is_recurrent", "stage_init_rec_only", "stage_progressed",
        "rec_dfi_decay_1y", "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_dfi_decay_10y", "rec_dfi_inv",
        "rec_relapse_lt2y", "rec_relapse_2_5y", "rec_relapse_lt5y", "rec_relapse_gte10y",
        "loc", "meta", "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
        "n_meta_sites", "n_meta_gte2", "n_meta_gte3", "bone_only", "non_bone_meta",
        "liver_or_cns", "liver_and_multi", "liver_and_bone", "liver_x_recurrent", "visceral_proxy", "any_cns",
        "rec_her2", "pr_neg", "er_neg", "double_hr_pos", "pr_neg_x_liver",
        "histgrad", "histgrad_high", "histgrad_low", "histgrad_x_liver",
        "therapy_fulv", "therapy_nsai", "therapy_sai", "therapy_chemo", "ae_action_1", "ae_action_2",
    ])
    prior_lean = uniq([
        "pm_has", "pm_n_regimens", "pm_ongoing", "pm_prog_disc", "pm_nonprog_disc",
        "pm_bresp_pd", "pm_bresp_pr_pd", "pm_set_neoadj", "pm_set_other",
        "pm_tfi_decay_1y", "pm_tfi_decay_2y", "pm_tfi_decay_5y", "pm_tfi_inv",
        "pm_end_lt1y", "pm_end_lt2y", "pm_end_lt5y", "pm_last_start_decay_5y",
        "et_has", "et_n_lines", "et_multi_line", "et_prog_disc", "et_tot_dur_log",
        "et_tfi_decay_1y", "et_tfi_decay_2y", "et_tfi_decay_5y",
        "et_primary_res", "et_secondary_res", "et_dur_div_dfi",
        "et_has_ai_like", "et_cls2_decay_3y", "et_cls3_decay_3y",
        "et_resistant_any", "et_resistant_x_liver", "prior_ai_to_fulv", "et_and_chemo",
        "ch_has", "ch_neoadj", "ch_tfi_decay_3y", "ch_tfi_decay_5y",
        "pr_has", "pr_recent_decay_3y", "pr_loc_thorax", "pr_set_other",
        "ps_has", "ps_recent_decay_5y", "ps_recent_decay_2y", "ps_resid_yes", "prior_multimodal",
    ])
    ecog_clean = uniq([
        "ecog_first", "ecog_last", "ecog_max", "ecog_mean", "ecog_delta",
        "ecog_bsl", "ecog_late", "ecog_ontx_delta", "ecog_worsened",
        "ecog_last_gte1", "ecog_last_gte2", "ecog_ever_gte1", "ecog_x_liver",
    ])
    qol_d = uniq(["qol_comp_risk", "qol_comp_risk_first", "qol_comp_risk_last", "qol_comp_risk_delta", "qol_func_mean", "qol_symp_mean"])
    v3_clin = uniq([
        "v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_cls4",
        "v3_last_et_dur_log", "v3_last_et_prog", "v3_et_span_log", "v3_ch_before_et",
        "v3_pr_ln", "v3_pr_breast", "v3_pr_palliative", "v3_ecog_ewm60", "v3_ecog_max_d30",
    ])
    gems_5 = ["v4_wt_ontx_pct", "v4_grade_x_pr_neg", "v4_wt_slope30", "v4_ecg_rr_mean_dd", "v4_et_cls4_decay_3y"]
    fs_v5_n = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin + gems_5)
    print(f"V5_5g_nocnt feature count: {len(fs_v5_n)} | n={len(T)} events={E.sum()} ({E.mean():.3f})", flush=True)

    # Build Exp 22 candidates
    cand_df, meta_info = build_exp22_candidates(feat_tr, main_tr, DATA_DIR, "train")
    print(f"Date inversions guarded: PriorMED={meta_info['pm_inv']}, PriorRAD={meta_info['pr_inv']}", flush=True)

    # Quick audit of diffs against existing V5 features
    diff_1y = int((cand_df["e22_priormed_end_lt1y_g"] != feat_tr["pm_end_lt1y"]).sum())
    diff_2y = int((cand_df["e22_priormed_end_lt2y_g"] != feat_tr["pm_end_lt2y"]).sum())
    rr_m = cand_df["e22_ecg_rr_mean_clean"].notna() & feat_tr["v4_ecg_rr_mean_dd"].notna()
    rr_corr = np.corrcoef(cand_df.loc[rr_m, "e22_ecg_rr_mean_clean"], feat_tr.loc[rr_m, "v4_ecg_rr_mean_dd"])[0, 1]
    rr_diff_n = int((np.abs(cand_df.loc[rr_m, "e22_ecg_rr_mean_clean"] - feat_tr.loc[rr_m, "v4_ecg_rr_mean_dd"]) > 1e-6).sum())
    print(f"Audit: pm_end_lt1y_g diffs={diff_1y}, pm_end_lt2y_g diffs={diff_2y}, "
          f"ecg_rr_clean vs v4_dd corr={rr_corr:.6f} (n_changed={rr_diff_n}/{rr_m.sum()})", flush=True)

    # Verify PTMEDREAS coding (1 vs 2)
    r1 = feat_tr["pm_prog_disc"].to_numpy(float)
    r2 = feat_tr["pm_nonprog_disc"].to_numpy(float)
    print(f"Audit PTMEDREAS: pm_prog_disc(==1) n={int(r1.sum())} C={concordance_index(T,E,r1):.4f} ev_rate={E[r1==1].mean():.3f} | "
          f"pm_nonprog_disc(==2) n={int(r2.sum())} C={concordance_index(T,E,r2):.4f} ev_rate={E[r2==1].mean():.3f}", flush=True)

    # Verify SAECOUNT censoring correlation
    sae = pd.to_numeric(main_tr["SAECOUNT"], errors="coerce").fillna(0.0).to_numpy(float)
    print(f"Audit Censoring: SAECOUNT C(event)={concordance_index(T,E,sae):.4f} C(censoring)={concordance_index(T,1-E,sae):.4f}", flush=True)

    # Combine frame
    all_df = pd.concat([feat_tr, cand_df], axis=1)

    # Splits: exact 10x5-fold seed=42 + 4 LOSO splits
    splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=10, seed=42)
    flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

    splits_loso = [
        ("NSAI->Fulv", (main_tr["THERAPY2"] == 1).values, (main_tr["THERAPY1"] == 1).values),
        ("Post->PreMeno", (main_tr["MENOSTAT"] == 2).values, (main_tr["MENOSTAT"] == 1).values),
        ("Old->Young", (main_tr["AGEGROUP"] >= 3).values, (main_tr["AGEGROUP"] <= 2).values),
        ("Incomp->Complete", ~proxies["complete"], proxies["complete"]),
    ]

    # Precompute baseline preprocessed folds for ultra-fast ablation & greedy forward selection
    base_folds = []
    for r, ti, vi in flat:
        Xtr, Xva = prep_v5(feat_tr.iloc[ti], feat_tr.iloc[vi], fs_v5_n, "std", 0.01, 8.0)
        base_folds.append((r, ti, vi, Xtr, Xva))

    base_loso = []
    for _, tr_m, te_m in splits_loso:
        Xtr, Xte = prep_v5(feat_tr.iloc[tr_m], feat_tr.iloc[te_m], fs_v5_n, "std", 0.01, 8.0)
        base_loso.append((tr_m, te_m, Xtr, Xte))

    cand_folds_cache = {}
    cand_loso_cache = {}

    def get_cand_folds(col):
        if col not in cand_folds_cache:
            arr = all_df[col].to_numpy(float)
            cand_folds_cache[col] = [prep_col_v5(arr[ti], arr[vi], 0.01, 8.0) for _, ti, vi in flat]
            cand_loso_cache[col] = [prep_col_v5(arr[tr_m], arr[te_m], 0.01, 8.0) for _, tr_m, te_m in splits_loso]
        return cand_folds_cache[col], cand_loso_cache[col]

    def fmt_loso(v):
        return [round(float(x), 4) for x in v]

    def score_reps(reps):
        rcs = np.array([concordance_index(T, E, reps[r]) for r in range(reps.shape[0])])
        bag = np.mean([to_zscore(reps[r]) for r in range(reps.shape[0])], axis=0)
        return rcs, bag

    def eval_subgroups(v):
        return {
            "all": concordance_index(T, E, v),
            "rct": concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], v[proxies["rct_elig"]]),
            "cmp": concordance_index(T[proxies["complete"]], E[proxies["complete"]], v[proxies["complete"]]),
            "nsai": concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], v[proxies["rct_nsai"]]),
            "yng": concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], v[proxies["young_premeno"]]),
            "fulv": concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], v[proxies["fulvestrant"]]),
        }

    def run_aft_add(add_cols, a=0.6):
        reps = np.zeros((10, len(T)))
        caches = [get_cand_folds(c)[0] for c in add_cols]
        for fi, (r, ti, vi, Xtr, Xva) in enumerate(base_folds):
            if caches:
                Xt = np.hstack([Xtr] + [ca[fi][0] for ca in caches])
                Xv = np.hstack([Xva] + [ca[fi][1] for ca in caches])
            else:
                Xt, Xv = Xtr, Xva
            reps[r, vi] = Xv @ s2.fit_aft_ridge(Xt, T[ti], E[ti], "logistic", a, 99.0)
        return score_reps(reps)

    def run_loso_add(add_cols, a=0.6):
        vals = []
        caches = [get_cand_folds(c)[1] for c in add_cols]
        for li, (tr_m, te_m, Xtr, Xte) in enumerate(base_loso):
            if caches:
                Xt = np.hstack([Xtr] + [ca[li][0] for ca in caches])
                Xe = np.hstack([Xte] + [ca[li][1] for ca in caches])
            else:
                Xt, Xe = Xtr, Xte
            vals.append(concordance_index(T[te_m], E[te_m], Xe @ s2.fit_aft_ridge(Xt, T[tr_m], E[tr_m], "logistic", a, 99.0)))
        return np.array(vals)

    def run_aft_cols(cols, a=0.6):
        reps = np.zeros((10, len(T)))
        for r, ti, vi in flat:
            Xtr, Xva = prep_v5(all_df.iloc[ti], all_df.iloc[vi], cols, "std", 0.01, 8.0)
            reps[r, vi] = Xva @ s2.fit_aft_ridge(Xtr, T[ti], E[ti], "logistic", a, 99.0)
        return score_reps(reps)

    def run_loso_aft(cols, a=0.6):
        vals = []
        for _, tr_m, te_m in splits_loso:
            Xtr, Xte = prep_v5(all_df.iloc[tr_m], all_df.iloc[te_m], cols, "std", 0.01, 8.0)
            vals.append(concordance_index(T[te_m], E[te_m], Xte @ s2.fit_aft_ridge(Xtr, T[tr_m], E[tr_m], "logistic", a, 99.0)))
        return np.array(vals)

    # ------------------------------------------------------------------
    # Step A: Baseline
    # ------------------------------------------------------------------
    print("\n=== 1. Baseline Verification (V5_5g_nocnt, cont_only_clip, AFT-Logistic) ===", flush=True)
    rcs_base, bag_base = run_aft_add([], 0.6)
    sg_base = eval_subgroups(bag_base)
    loso_base = run_loso_add([], 0.6)
    print(f"  BASE a=0.6 | mean10={rcs_base.mean():.4f}+-{rcs_base.std():.4f} | bag={sg_base['all']:.4f} "
          f"rct={sg_base['rct']:.4f} cmp={sg_base['cmp']:.4f} nsai={sg_base['nsai']:.4f} yng={sg_base['yng']:.4f} fulv={sg_base['fulv']:.4f} | "
          f"LOSO={loso_base.mean():.4f} {fmt_loso(loso_base)}", flush=True)

    rcs_base14, bag_base14 = run_aft_add([], 1.4)
    sg_base14 = eval_subgroups(bag_base14)
    loso_base14 = run_loso_add([], 1.4)
    print(f"  BASE a=1.4 | mean10={rcs_base14.mean():.4f}+-{rcs_base14.std():.4f} | bag={sg_base14['all']:.4f} "
          f"rct={sg_base14['rct']:.4f} cmp={sg_base14['cmp']:.4f} nsai={sg_base14['nsai']:.4f} yng={sg_base14['yng']:.4f} fulv={sg_base14['fulv']:.4f} | "
          f"LOSO={loso_base14.mean():.4f} {fmt_loso(loso_base14)}", flush=True)

    # ------------------------------------------------------------------
    # Step B: Single-Feature Ablation (+1 on top of V5_5g_nocnt, a=0.6)
    # ------------------------------------------------------------------
    print("\n=== 2. Single-Feature Ablation (10x5-fold paired vs BASE a=0.6) ===", flush=True)
    print(f"  {'Candidate':32s} | {'Cov':>5s} | {'UniC':>6s} | {'mean10':>7s} | {'d_m10':>7s} | {'bag':>6s} | {'d_bag':>7s} | {'win':>5s} | {'LOSO':>6s} | {'d_LOSO':>7s}", flush=True)

    exact_dups = set()
    if diff_1y == 0:
        exact_dups.add("e22_priormed_end_lt1y_g")
    if diff_2y == 0:
        exact_dups.add("e22_priormed_end_lt2y_g")
    cand_cols = [c for c in cand_df.columns if cand_df[c].nunique(dropna=True) > 1 and c not in exact_dups]
    ablation_rows = []
    t1 = time.time()
    for col in cand_cols:
        arr = cand_df[col].to_numpy(float)
        cov = np.isfinite(arr).mean()
        mk = np.isfinite(arr)
        uc = concordance_index(T[mk], E[mk], arr[mk]) if mk.sum() > 20 and E[mk].sum() > 5 else 0.5
        uc = max(uc, 1.0 - uc)

        rcs, bag = run_aft_add([col], 0.6)
        dm = float((rcs - rcs_base).mean())
        bc = concordance_index(T, E, bag)
        db = bc - sg_base["all"]
        wins = int((rcs > rcs_base).sum())
        loso = run_loso_add([col], 0.6)
        dl = float(loso.mean() - loso_base.mean())
        ablation_rows.append({
            "col": col, "cov": cov, "uni_c": uc, "mean10": rcs.mean(), "d_m10": dm,
            "bag": bc, "d_bag": db, "wins": wins, "loso": loso.mean(), "d_loso": dl,
            "loso_vec": loso,
        })
        flag = " ***" if (wins >= 7 and dm > 0 and dl >= -0.0005) else (" *" if (wins >= 7 and dm > 0) else "")
        print(f"  {col:32s} | {cov:5.1%} | {uc:6.4f} | {rcs.mean():7.4f} | {dm:+7.4f} | {bc:6.4f} | {db:+7.4f} | {wins:2d}/10 | {loso.mean():6.4f} | {dl:+7.4f}{flag}", flush=True)
    print(f"  [Single-feature scan finished in {time.time()-t1:.1f}s for {len(cand_cols)} candidates; exact dups skipped from +1: {sorted(exact_dups)}]", flush=True)

    # ------------------------------------------------------------------
    # Step C: Replacement / Swap Tests
    # ------------------------------------------------------------------
    print("\n=== 3. Replacement / Swap Tests (10x5-fold vs BASE a=0.6) ===", flush=True)
    swaps = [
        ("swap_ecg_rr_clean", "v4_ecg_rr_mean_dd", "e22_ecg_rr_mean_clean"),
        ("swap_ecg_rr_mask", "v4_ecg_rr_mean_dd", "e22_ecg_rr_mean_mask"),
        ("swap_pm_nclass", "pm_n_regimens", "e22_prior_med_n_distinct_cls"),
        ("swap_pm_end_lt1y_g", "pm_end_lt1y", "e22_priormed_end_lt1y_g"),
        ("swap_pm_end_lt2y_g", "pm_end_lt2y", "e22_priormed_end_lt2y_g"),
        ("swap_pm_ong_recent", "pm_ongoing", "e22_priormed_ongoing_or_recent"),
        ("swap_histgrad3_liver", "histgrad_x_liver", "e22_metaloc4_x_histgrad3"),
    ]
    for nm, old_c, new_c in swaps:
        if old_c in fs_v5_n and new_c in all_df.columns:
            cols_s = [new_c if c == old_c else c for c in fs_v5_n]
            rcs, bag = run_aft_cols(cols_s, 0.6)
            bc = concordance_index(T, E, bag)
            wins = int((rcs > rcs_base).sum())
            loso = run_loso_aft(cols_s, 0.6)
            print(f"  {nm:28s} | mean10={rcs.mean():.4f} ({rcs.mean()-rcs_base.mean():+.4f}) | "
                  f"bag={bc:.4f} ({bc-sg_base['all']:+.4f}) | {wins:2d}/10 | "
                  f"LOSO={loso.mean():.4f} ({loso.mean()-loso_base.mean():+.4f})", flush=True)

    # ------------------------------------------------------------------
    # Step D: Forward Selection & Combined Subsets
    # ------------------------------------------------------------------
    ab_df = pd.DataFrame(ablation_rows).sort_values(["d_m10", "wins"], ascending=[False, False]).reset_index(drop=True)
    print("\n=== 4. Top-10 Single Candidates Ranked by d_m10 ===", flush=True)
    for _, row in ab_df.head(10).iterrows():
        print(f"  {row['col']:32s} | d_m10={row['d_m10']:+.4f} | d_bag={row['d_bag']:+.4f} | win={int(row['wins']):2d}/10 | d_LOSO={row['d_loso']:+.4f}", flush=True)

    # Greedy forward selection from pool (max 6 steps, using cached folds)
    pool = ab_df[(ab_df["wins"] >= 6) & (ab_df["d_m10"] > 0)]["col"].tolist()[:10]
    winners_7 = ab_df[(ab_df["wins"] >= 7) & (ab_df["d_m10"] > 0)]["col"].tolist()
    winners_7_loso = ab_df[(ab_df["wins"] >= 7) & (ab_df["d_m10"] > 0) & (ab_df["d_loso"] >= -0.0005)]["col"].tolist()
    print(f"\nPool (win>=6, d_m10>0, top10): {pool}", flush=True)
    print(f"Strict winners (win>=7, d_m10>0): {winners_7}", flush=True)
    print(f"Strict winners + LOSO-safe (d_LOSO>=-0.0005): {winners_7_loso}", flush=True)

    # Diagnostic on low-coverage ECG delta winners (direction, median, missingness bias)
    print("\n--- Diagnostic: ECG Delta Features (Direction, Distribution, Missingness) ---", flush=True)
    for col in ["e22_ecg_rr_delta_late_bsl", "e22_ecg_hr_delta_late_bsl", "e22_ecg_qtcf_delta_late_bsl",
                "e22_ecg_rr_delta_ontx_clean", "e22_ecg_hr_delta_ontx_clean", "e22_ecg_qtcf_delta_ontx_clean"]:
        if col not in cand_df.columns:
            continue
        arr = cand_df[col].to_numpy(float)
        mk = np.isfinite(arr)
        c_raw = concordance_index(T[mk], E[mk], arr[mk]) if mk.sum() > 20 else 0.5
        c_miss = concordance_index(T, E, mk.astype(float))
        # Fit full-train ridge AFT weight on this single added feature
        Xfull, _ = prep_v5(all_df, all_df.iloc[:1], fs_v5_n + [col], "std", 0.01, 8.0)
        w_last = float(s2.fit_aft_ridge(Xfull, T, E, "logistic", 0.6, 99.0)[-1])
        print(f"  {col:30s} | n={mk.sum():3d} ({mk.mean():5.1%}) | med={np.nanmedian(arr):+6.1f} std={np.nanstd(arr):6.1f} | "
              f"ev_obs={E[mk].mean():.3f} ev_na={E[~mk].mean():.3f} | C(raw)={c_raw:.4f} | C(is_obs)={c_miss:.4f} | w_aft={w_last:+.4f}", flush=True)

    selected = []
    cur_rcs = rcs_base.copy()
    remaining = list(pool)
    if len(remaining) > 0:
        print("\n--- Greedy Forward Selection (marginal win >= 7/10 & d_m10 > 0) ---", flush=True)
        for step in range(min(6, len(remaining))):
            best_c, best_dm, best_w, best_rcs, best_bag = None, 0.0, 0, None, None
            for c in remaining:
                rcs, bag = run_aft_add(selected + [c], 0.6)
                dm = float((rcs - cur_rcs).mean())
                w = int((rcs > cur_rcs).sum())
                if dm > best_dm and w >= 7:
                    best_c, best_dm, best_w, best_rcs, best_bag = c, dm, w, rcs, bag
            if best_c is None:
                print(f"  Step {step+1}: No candidate improves with >=7/10 marginal wins. Stopping.", flush=True)
                break
            selected.append(best_c)
            remaining.remove(best_c)
            cur_rcs = best_rcs
            bc = concordance_index(T, E, best_bag)
            w_vs_base = int((cur_rcs > rcs_base).sum())
            loso = run_loso_add(selected, 0.6)
            print(f"  Step {step+1}: +{best_c:30s} | marg_d={best_dm:+.4f} ({best_w}/10) | "
                  f"mean10={cur_rcs.mean():.4f} ({cur_rcs.mean()-rcs_base.mean():+.4f}, {w_vs_base}/10 vs base) | "
                  f"bag={bc:.4f} ({bc-sg_base['all']:+.4f}) | LOSO={loso.mean():.4f} ({loso.mean()-loso_base.mean():+.4f})", flush=True)

    # Evaluate combined subsets at a=0.6 and a=1.4 + subgroup proxies + full LOSO
    print("\n=== 5. Combined Subset Evaluation (10x5-fold + Subgroups + LOSO) ===", flush=True)
    subsets = [("BASE_V5", [])]
    if winners_7:
        subsets.append(("V5+win7", winners_7))
    if winners_7_loso and winners_7_loso != winners_7:
        subsets.append(("V5+win7_loso", winners_7_loso))
    if selected and selected not in [s[1] for s in subsets]:
        subsets.append(("V5+greedy", selected))
    # Also test top-2 and top-3 high-coverage (cov >= 50%) winners
    hc_win = ab_df[(ab_df["wins"] >= 7) & (ab_df["d_m10"] > 0) & (ab_df["cov"] >= 0.5)]["col"].tolist()
    if hc_win and hc_win not in [s[1] for s in subsets]:
        subsets.append(("V5+hc_win7", hc_win))
    ecg_pair = [c for c in ["e22_ecg_rr_delta_late_bsl", "e22_ecg_hr_delta_late_bsl"] if c in cand_cols]
    if ecg_pair and ecg_pair not in [s[1] for s in subsets]:
        subsets.append(("V5+ecg_rr_hr", ecg_pair))

    for nm, add_c in subsets:
        for a in (0.6, 1.4):
            ref_rcs = rcs_base if a == 0.6 else rcs_base14
            ref_sg = sg_base if a == 0.6 else sg_base14
            ref_loso = loso_base if a == 0.6 else loso_base14
            rcs, bag = run_aft_add(add_c, a)
            sg = eval_subgroups(bag)
            w = int((rcs > ref_rcs).sum())
            loso = run_loso_add(add_c, a)
            print(f"  {nm:14s} a={a:.1f} (+{len(add_c):2d}) | m10={rcs.mean():.4f} ({rcs.mean()-ref_rcs.mean():+.4f} {w:2d}/10) | "
                  f"bag={sg['all']:.4f} ({sg['all']-ref_sg['all']:+.4f}) rct={sg['rct']:.4f} cmp={sg['cmp']:.4f} "
                  f"nsai={sg['nsai']:.4f} yng={sg['yng']:.4f} fulv={sg['fulv']:.4f} | "
                  f"LOSO={loso.mean():.4f} ({loso.mean()-ref_loso.mean():+.4f}) {fmt_loso(loso)}", flush=True)

    # Pick best non-empty candidate subset for non-linear verification (if any)
    best_add = selected if len(selected) > 0 else (winners_7_loso if len(winners_7_loso) > 0 else winners_7)
    cols_best = fs_v5_n + best_add
    print(f"\nSelected best_add for downstream checks: {best_add}", flush=True)

    # ------------------------------------------------------------------
    # Step E: Lightweight Modeling Checks (10x5-fold + LOSO)
    # ------------------------------------------------------------------
    print("\n=== 6. Lightweight Modeling Checks on V5_5g_nocnt (10x5-fold + LOSO) ===", flush=True)

    # Build auxiliary censoring-model covariates (SAECOUNT, CTCCOUNT, AEACNRIB) — used ONLY as training IPCW weights!
    aux_cens = pd.DataFrame({
        "sae_log": np.log1p(pd.to_numeric(main_tr["SAECOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)),
        "ctc_log": np.log1p(pd.to_numeric(main_tr["CTCCOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)),
        "ae_ord": pd.to_numeric(main_tr["AEACNRIB"], errors="coerce").fillna(0.0).clip(0.0, 2.0).to_numpy(float),
    }, index=feat_tr.index)

    def eval_model_10x5_and_loso(nm, fit_pred_fn, cols=fs_v5_n, n_reps=10):
        t0 = time.time()
        use_base = (cols is fs_v5_n)
        reps = np.zeros((n_reps, len(T)))
        for fi, (r, ti, vi, Xtr_b, Xva_b) in enumerate(base_folds):
            if r >= n_reps:
                continue
            Xtr, Xva = (Xtr_b, Xva_b) if use_base else prep_v5(all_df.iloc[ti], all_df.iloc[vi], cols, "std", 0.01, 8.0)
            reps[r, vi] = fit_pred_fn(Xtr, T[ti], E[ti], Xva, ti)
        rcs, bag = score_reps(reps)
        sg = eval_subgroups(bag)
        ref_rcs = rcs_base[:n_reps]
        w = int((rcs > ref_rcs).sum())
        lvals = []
        for li, (tr_m, te_m, Xtr_b, Xte_b) in enumerate(base_loso):
            tr_idx = np.where(tr_m)[0]
            Xtr, Xte = (Xtr_b, Xte_b) if use_base else prep_v5(all_df.iloc[tr_m], all_df.iloc[te_m], cols, "std", 0.01, 8.0)
            lvals.append(concordance_index(T[te_m], E[te_m], fit_pred_fn(Xtr, T[tr_m], E[tr_m], Xte, tr_idx)))
        loso = np.array(lvals)
        print(f"  {nm:32s} | m{n_reps}={rcs.mean():.4f} ({rcs.mean()-ref_rcs.mean():+.4f} {w:2d}/{n_reps}) | "
              f"bag={sg['all']:.4f} rct={sg['rct']:.4f} cmp={sg['cmp']:.4f} | "
              f"LOSO={loso.mean():.4f} ({loso.mean()-loso_base.mean():+.4f}) {fmt_loso(loso)} [{time.time()-t0:.1f}s]", flush=True)
        return rcs, bag, loso

    # Sanity check weighted AFT with unit weights
    eval_model_10x5_and_loso(
        "AFT-Logi unit-w (sanity)",
        lambda Xtr, Tt, Et, Xva, ti: Xva @ fit_aft_weighted_init(Xtr, Tt, Et, np.ones(len(Tt)), 0.6, 99.0),
    )

    # 1. IPCW-weighted AFT variants
    def fn_ipcw_km_ev(Xtr, Tt, Et, Xva, ti):
        g = s2.censor_km(Tt, Et, Tt)
        sw = np.where(Et == 1, 1.0 / np.clip(g, 0.25, 1.0), 0.0)
        return Xva @ fit_aft_weighted_init(Xtr, Tt, Et, sw, 0.6, 99.0)

    def fn_ipcw_km_all(Xtr, Tt, Et, Xva, ti):
        g = s2.censor_km(Tt, Et, Tt)
        sw = 1.0 / np.clip(g, 0.30, 1.0)
        return Xva @ fit_aft_weighted_init(Xtr, Tt, Et, sw, 0.6, 99.0)

    def fn_ipcw_sae(Xtr, Tt, Et, Xva, ti):
        Xc = aux_cens.iloc[ti].to_numpy(float)
        Xc = (Xc - Xc.mean(0)) / np.where(Xc.std(0) > 1e-8, Xc.std(0), 1.0)
        sw = compute_cox_cens_ipcw(Xc, Tt, Et, alpha=0.5, clip_lo=0.5, clip_hi=2.5)
        return Xva @ fit_aft_weighted_init(Xtr, Tt, Et, sw, 0.6, 99.0)

    def fn_ipcw_x(Xtr, Tt, Et, Xva, ti):
        sw = compute_cox_cens_ipcw(Xtr, Tt, Et, alpha=3.0, clip_lo=0.5, clip_hi=2.5)
        return Xva @ fit_aft_weighted_init(Xtr, Tt, Et, sw, 0.6, 99.0)

    def fn_ipcw_sae_a14(Xtr, Tt, Et, Xva, ti):
        Xc = aux_cens.iloc[ti].to_numpy(float)
        Xc = (Xc - Xc.mean(0)) / np.where(Xc.std(0) > 1e-8, Xc.std(0), 1.0)
        sw = compute_cox_cens_ipcw(Xc, Tt, Et, alpha=0.5, clip_lo=0.5, clip_hi=2.5)
        return Xva @ fit_aft_weighted_init(Xtr, Tt, Et, sw, 1.4, 99.0)

    eval_model_10x5_and_loso("IPCW-KM (events only, a=0.6)", fn_ipcw_km_ev)
    eval_model_10x5_and_loso("IPCW-KM (all rows, a=0.6)", fn_ipcw_km_all)
    _, bag_ipcw_sae, _ = eval_model_10x5_and_loso("IPCW-SAE stab (a=0.6)", fn_ipcw_sae)
    eval_model_10x5_and_loso("IPCW-SAE stab (a=1.4)", fn_ipcw_sae_a14)
    eval_model_10x5_and_loso("IPCW-X stab (a=0.6)", fn_ipcw_x)

    # 2. CoxPH & Pairwise / Huber Rank
    eval_model_10x5_and_loso("CoxPH-Ridge (a=1.5)", lambda Xtr, Tt, Et, Xva, ti: Xva @ s2.fit_cox_ridge(Xtr, Tt, Et, 1.5))
    eval_model_10x5_and_loso("CoxPH-Ridge (a=2.5)", lambda Xtr, Tt, Et, Xva, ti: Xva @ s2.fit_cox_ridge(Xtr, Tt, Et, 2.5))
    eval_model_10x5_and_loso("Pairwise-Logi (g=0, a=0.8)", lambda Xtr, Tt, Et, Xva, ti: fit_pairwise_gpu(Xtr, Tt, Et, Xva, 0.8, "logistic", 0.0))
    eval_model_10x5_and_loso("Pairwise-Logi (g=0.35, a=0.8)", lambda Xtr, Tt, Et, Xva, ti: fit_pairwise_gpu(Xtr, Tt, Et, Xva, 0.8, "logistic", 0.35))
    eval_model_10x5_and_loso("Huber-Rank (d=0.5, a=0.8)", lambda Xtr, Tt, Et, Xva, ti: fit_pairwise_gpu(Xtr, Tt, Et, Xva, 0.8, "huber_hinge", 0.0, 0.5))
    eval_model_10x5_and_loso("Huber-Rank (d=0.5, a=2.0)", lambda Xtr, Tt, Et, Xva, ti: fit_pairwise_gpu(Xtr, Tt, Et, Xva, 2.0, "huber_hinge", 0.0, 0.5))

    # 3. Kernel AFT (Poly-2, RBF, Laplacian) with higher L2 (cached spectral maps across alphas)
    def run_kaft_family(prefix, kernel, alphas, add_cols=()):
        t0 = time.time()
        caches = [get_cand_folds(c)[0] for c in add_cols]
        lcaches = [get_cand_folds(c)[1] for c in add_cols]
        z_folds = []
        for fi, (r, ti, vi, Xtr, Xva) in enumerate(base_folds):
            Xt = np.hstack([Xtr] + [ca[fi][0] for ca in caches]) if caches else Xtr
            Xv = np.hstack([Xva] + [ca[fi][1] for ca in caches]) if caches else Xva
            z_folds.append(spectral_map_gpu(Xt, Xv, kernel=kernel, gamma_mult=1.0, rank=190))
        z_loso = []
        for li, (tr_m, te_m, Xtr, Xte) in enumerate(base_loso):
            Xt = np.hstack([Xtr] + [ca[li][0] for ca in lcaches]) if lcaches else Xtr
            Xe = np.hstack([Xte] + [ca[li][1] for ca in lcaches]) if lcaches else Xte
            z_loso.append(spectral_map_gpu(Xt, Xe, kernel=kernel, gamma_mult=1.0, rank=190))
        dt_k = time.time() - t0
        for a in alphas:
            t1 = time.time()
            reps = np.zeros((10, len(T)))
            for fi, (r, ti, vi, _, _) in enumerate(base_folds):
                Zt, Zv = z_folds[fi]
                reps[r, vi] = Zv @ s2.fit_aft_ridge(Zt, T[ti], E[ti], "logistic", a, 99.0)
            rcs, bag = score_reps(reps)
            sg = eval_subgroups(bag)
            w = int((rcs > rcs_base).sum())
            lvals = []
            for li, (tr_m, te_m, _, _) in enumerate(base_loso):
                Zt, Ze = z_loso[li]
                lvals.append(concordance_index(T[te_m], E[te_m], Ze @ s2.fit_aft_ridge(Zt, T[tr_m], E[tr_m], "logistic", a, 99.0)))
            loso = np.array(lvals)
            print(f"  {f'{prefix}KAFT-{kernel} (a={a})':32s} | m10={rcs.mean():.4f} ({rcs.mean()-rcs_base.mean():+.4f} {w:2d}/10) | "
                  f"bag={sg['all']:.4f} rct={sg['rct']:.4f} cmp={sg['cmp']:.4f} | "
                  f"LOSO={loso.mean():.4f} ({loso.mean()-loso_base.mean():+.4f}) {fmt_loso(loso)} [k={dt_k:.1f}s f={time.time()-t1:.1f}s]", flush=True)

    run_kaft_family("", "poly2", [0.05, 0.2, 0.5, 1.0])
    run_kaft_family("", "rbf", [0.05, 0.2, 0.5])
    run_kaft_family("", "laplacian", [0.05, 0.2, 0.5])

    # 4. Non-linear verification of best_add (KAFT-poly2 + CB-AFT)
    if len(best_add) > 0:
        print(f"\n=== 7. Non-Linear Verification: BASE_V5 vs V5+best_add ({best_add}) ===", flush=True)
        run_kaft_family("V5+best ", "poly2", [0.05, 0.2, 0.5], add_cols=best_add)
        run_kaft_family("V5+best ", "rbf", [0.2], add_cols=best_add)

        def make_cb():
            def _fn(Xtr, Tt, Et, Xva, ti):
                y_cb = np.column_stack([Tt, np.where(Et == 1, Tt, -1.0)])
                cb = CatBoostRegressor(
                    loss_function="SurvivalAft:dist=Normal;scale=1.0",
                    iterations=350, learning_rate=0.025, depth=3, l2_leaf_reg=45,
                    rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
                    random_seed=42, thread_count=4, verbose=0, allow_writing_files=False,
                )
                cb.fit(Xtr, y_cb)
                return -cb.predict(Xva)
            return _fn

        # Run 4x5 for CB-AFT to stay fast
        eval_model_10x5_and_loso("BASE_V5 CB-AFT (4x5)", make_cb(), cols=fs_v5_n, n_reps=4)
        eval_model_10x5_and_loso("V5+best CB-AFT (4x5)", make_cb(), cols=cols_best, n_reps=4)

    print(f"\nTotal runtime: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
