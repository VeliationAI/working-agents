"""Novartis - Breast Cancer Progression Prediction | Sub 3 (5x8 Two-Head V3 + Compact Universal Oncology View)
Domain-Invariant Multi-Family Survival Ensemble:
  - Landmark-shifted (T - 99) & unshifted Parametric AFT Ridge (Log-Logistic, Student-t, Log-Normal, Weibull)
  - Spectral RKHS Kernel Log-Logistic AFT & Kernel CoxPH (Poly-2, RBF, Laplacian)
  - Breslow CoxPH-Ridge & Direct Pairwise RankNet-Ridge (smooth Harrell's C surrogate)
  - Centered RBF Kernel Ridge on Borda pairwise survival rank
  - Strongly-regularized CatBoost SurvivalAft (Normal, high L2)
  - 5-repeat x 10-fold Stratified CV bagging + within-STUDYTYPE stratum rank/z blending
  - Zero internet dependencies; dynamically handles hidden ~920-patient test swap & edge cases.
"""
import os
import glob
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr
from scipy.stats import rankdata, t as student_t
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics.pairwise import rbf_kernel, laplacian_kernel, polynomial_kernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from catboost import CatBoostRegressor, CatBoostClassifier
import xgboost as xgb

warnings.filterwarnings("ignore")

N_SPLITS = 8
N_REPEATS = 5
SEED = 42


def find_data_dir():
    cands = [
        os.environ.get("NBC_DATA", ""),
        "/kaggle/input/novartis-breastcancer",
        "/kaggle/input/competitions/novartis-breastcancer",
    ]
    cands += [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "train.csv")) and os.path.exists(os.path.join(c, "test.csv")):
            return os.path.abspath(c)
    raise FileNotFoundError("Could not locate train.csv and test.csv")


def _safe_read_csv(path, expected_cols):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in expected_cols:
            if c not in df.columns:
                df[c] = np.nan
        return df
    return pd.DataFrame(columns=expected_cols)


def _compute_slope(days, vals):
    m = np.isfinite(days) & np.isfinite(vals)
    d, v = days[m], vals[m]
    if len(d) < 2 or (d.max() - d.min()) < 7.0:
        return np.nan
    dm = d - d.mean()
    denom = np.dot(dm, dm)
    return float(np.dot(dm, v - v.mean()) / denom) * 30.0 if denom > 1e-8 else np.nan


def _agg_long(df, day_col, val_col, prefix, all_ids, want_slope=False, want_windows=False, want_std=False):
    sub = df[["USUBJID", day_col, val_col]].dropna(subset=[val_col]).copy()
    base = pd.DataFrame(index=all_ids)
    sufs = ["first", "last", "mean", "min", "max", "delta"]
    if want_std:
        sufs += ["std", "range"]
    if want_slope:
        sufs += ["slope30"]
    if want_windows:
        sufs += ["bsl", "late", "ontx_delta"]
    if len(sub) == 0:
        for s in sufs:
            base[f"{prefix}_{s}"] = np.nan
        return base

    sub = sub.sort_values(["USUBJID", day_col])
    g = sub.groupby("USUBJID")[val_col]
    agg = pd.DataFrame({
        f"{prefix}_first": g.first(),
        f"{prefix}_last": g.last(),
        f"{prefix}_mean": g.mean(),
        f"{prefix}_min": g.min(),
        f"{prefix}_max": g.max(),
    })
    agg[f"{prefix}_delta"] = agg[f"{prefix}_last"] - agg[f"{prefix}_first"]
    if want_std:
        agg[f"{prefix}_std"] = g.std()
        agg[f"{prefix}_range"] = agg[f"{prefix}_max"] - agg[f"{prefix}_min"]
    if want_slope:
        slopes = (
            sub.groupby("USUBJID")
            .apply(lambda x: _compute_slope(x[day_col].to_numpy(float), x[val_col].to_numpy(float)), include_groups=False)
            .rename(f"{prefix}_slope30")
        )
        agg = agg.join(slopes, how="left")
    if want_windows:
        bsl_df = sub[sub[day_col] <= 14].copy()
        if len(bsl_df) > 0:
            bsl_df["_d0"] = bsl_df[day_col].abs()
            bsl = bsl_df.sort_values(["USUBJID", "_d0"]).groupby("USUBJID")[val_col].first().rename(f"{prefix}_bsl")
        else:
            bsl = pd.Series(dtype=float, name=f"{prefix}_bsl")
        late_df = sub[sub[day_col] >= 45]
        late = late_df.groupby("USUBJID")[val_col].last().rename(f"{prefix}_late") if len(late_df) > 0 else pd.Series(dtype=float, name=f"{prefix}_late")
        agg = agg.join(bsl, how="left").join(late, how="left")
        agg[f"{prefix}_ontx_delta"] = agg[f"{prefix}_late"] - agg[f"{prefix}_bsl"]
    return base.join(agg, how="left")


def _nanmean_cols(arr_list):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(np.column_stack(arr_list), axis=1)


def build_features(data_dir, split="train"):
    main_df = pd.read_csv(os.path.join(data_dir, f"{split}.csv"))
    ids = main_df["USUBJID"].values
    sub_dir = os.path.join(data_dir, split)
    f = pd.DataFrame(index=ids)
    m = main_df.set_index("USUBJID").loc[ids]

    # 1. Core Baseline (Domain-Invariant)
    age = pd.to_numeric(m["AGEGROUP"], errors="coerce").astype(float)
    f["agegroup"] = age
    f["age_cap4"] = np.minimum(age, 4.0)
    f["age_sq"] = (age - 3.0) ** 2
    f["age_lt50"] = (age == 1).astype(float)
    f["age_50_60"] = (age == 2).astype(float)
    f["age_60_70"] = (age == 3).astype(float)
    f["age_70_80"] = (age == 4).astype(float)
    f["age_young"] = (age <= 2).astype(float)
    f["age_old"] = (age >= 4).astype(float)

    meno = pd.to_numeric(m["MENOSTAT"], errors="coerce").astype(float)
    f["is_premeno"] = np.where(meno.notna(), (meno == 1).astype(float), np.nan)

    stage_init = pd.to_numeric(m["STAGEINIT"], errors="coerce").astype(float)
    stage_bsl = pd.to_numeric(m["STAGEBSL"], errors="coerce").astype(float)
    stage_day = pd.to_numeric(m["STAGEINITDAY"], errors="coerce").astype(float)
    dfi_days = np.maximum(-stage_day, 0.0)

    f["stage_init"] = stage_init
    f["is_denovo"] = np.where(stage_init.notna(), (stage_init >= 8).astype(float), np.nan)
    f["is_recurrent"] = np.where(stage_init.notna(), (stage_init < 8).astype(float), np.nan)
    f["stage_init_rec_only"] = np.where(stage_init < 8, stage_init, np.nan)
    f["stage_progressed"] = stage_bsl - stage_init

    rec_flag = (stage_init < 8).fillna(False).astype(float)
    for tau, tag in [(365.0, "1y"), (730.0, "2y"), (1825.0, "5y"), (3650.0, "10y")]:
        f[f"rec_dfi_decay_{tag}"] = np.where(stage_day.notna(), rec_flag * np.exp(-dfi_days / tau), 0.0)
    f["rec_dfi_inv"] = np.where(stage_day.notna(), rec_flag / (1.0 + dfi_days / 365.25), 0.0)
    f["rec_relapse_lt2y"] = np.where(stage_day.notna(), ((rec_flag == 1) & (dfi_days < 730)).astype(float), 0.0)
    f["rec_relapse_2_5y"] = np.where(stage_day.notna(), ((rec_flag == 1) & (dfi_days >= 730) & (dfi_days < 1825)).astype(float), 0.0)
    f["rec_relapse_lt5y"] = np.where(stage_day.notna(), ((rec_flag == 1) & (dfi_days < 1825)).astype(float), 0.0)
    f["rec_relapse_gte10y"] = np.where(stage_day.notna(), ((rec_flag == 1) & (dfi_days >= 3650)).astype(float), 0.0)

    f["meta"] = pd.to_numeric(m["META"], errors="coerce").astype(float)
    f["loc"] = pd.to_numeric(m["LOC"], errors="coerce").astype(float)
    for i in range(1, 7):
        f[f"metaloc{i}"] = pd.to_numeric(m[f"METALOC{i}"], errors="coerce").fillna(0.0).astype(float)
    meta_cols = [f"metaloc{i}" for i in range(1, 7)]
    f["n_meta_sites"] = f[meta_cols].sum(axis=1)
    f["n_meta_gte2"] = (f["n_meta_sites"] >= 2).astype(float)
    f["n_meta_gte3"] = (f["n_meta_sites"] >= 3).astype(float)
    f["bone_only"] = ((f["metaloc2"] == 1) & (f["n_meta_sites"] == 1)).astype(float)
    f["non_bone_meta"] = (f["n_meta_sites"] - f["metaloc2"]).clip(lower=0)
    f["liver_or_cns"] = ((f["metaloc4"] == 1) | (f["metaloc3"] == 1)).astype(float)
    f["liver_and_multi"] = ((f["metaloc4"] == 1) & (f["n_meta_sites"] >= 2)).astype(float)
    f["liver_and_bone"] = ((f["metaloc4"] == 1) & (f["metaloc2"] == 1)).astype(float)
    f["liver_x_recurrent"] = f["metaloc4"] * rec_flag
    f["visceral_proxy"] = f[["metaloc1", "metaloc3", "metaloc4", "metaloc6"]].sum(axis=1)

    f["rec_her2"] = pd.to_numeric(m["RECSTATUS1"], errors="coerce").astype(float)
    f["rec_pr"] = pd.to_numeric(m["RECSTATUS2"], errors="coerce").astype(float)
    f["rec_er"] = pd.to_numeric(m["RECSTATUS3"], errors="coerce").astype(float)
    f["pr_neg"] = np.where(f["rec_pr"].notna(), (f["rec_pr"] == 0).astype(float), np.nan)
    f["er_neg"] = np.where(f["rec_er"].notna(), (f["rec_er"] == 0).astype(float), np.nan)
    f["double_hr_pos"] = np.where(
        f["rec_er"].notna() & f["rec_pr"].notna(),
        ((f["rec_er"] == 1) & (f["rec_pr"] == 1)).astype(float),
        np.nan,
    )
    f["pr_neg_x_liver"] = f["pr_neg"].fillna(0.0) * f["metaloc4"]

    hg = pd.to_numeric(m["HISTGRAD"], errors="coerce").replace(99, np.nan).astype(float)
    f["histgrad"] = hg
    f["histgrad_high"] = np.where(hg.notna(), (hg >= 3).astype(float), np.nan)
    f["histgrad_low"] = np.where(hg.notna(), (hg == 1).astype(float), np.nan)
    f["histgrad_x_liver"] = hg.fillna(2.0) * f["metaloc4"]

    f["therapy_fulv"] = pd.to_numeric(m["THERAPY1"], errors="coerce").fillna(0.0).astype(float)
    f["therapy_nsai"] = pd.to_numeric(m["THERAPY2"], errors="coerce").fillna(0.0).astype(float)
    f["therapy_sai"] = pd.to_numeric(m["THERAPY3"], errors="coerce").fillna(0.0).astype(float)
    f["therapy_chemo"] = pd.to_numeric(m["THERAPY4"], errors="coerce").fillna(0.0).astype(float)

    ae = pd.to_numeric(m["AEACNRIB"], errors="coerce").astype(float)
    f["ae_action_1"] = (ae == 1).astype(float)
    f["ae_action_2"] = (ae == 2).astype(float)

    sae_c = pd.to_numeric(m["SAECOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0)
    ctc_c = pd.to_numeric(m["CTCCOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0)
    mh_c = pd.to_numeric(m["MHCOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0)
    cm_c = pd.to_numeric(m["CMCOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0)
    f["sae_count_log"] = np.log1p(sae_c)
    f["ctc_count_log"] = np.log1p(ctc_c)
    f["mh_count_log"] = np.log1p(mh_c)
    f["cm_count_log"] = np.log1p(cm_c)
    f["cm_mh_ratio"] = cm_c / (mh_c + 1.0)
    f["cm_minus_mh_log"] = f["cm_count_log"] - f["mh_count_log"]
    f["sae_ctc_ratio"] = sae_c / (ctc_c + 1.0)

    # 2. Prior Therapy (ET vs Chemo decomposition + ESMO ABC5 resistance)
    pm = _safe_read_csv(
        os.path.join(sub_dir, "PriorMED.csv"),
        ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
    )
    pm = pm[pm["USUBJID"].isin(ids)].copy()
    for c in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
        pm[c] = pd.to_numeric(pm[c], errors="coerce")

    pm_zero_cols = [
        "pm_has", "pm_n_regimens", "pm_ongoing", "pm_prog_disc", "pm_nonprog_disc",
        "pm_bresp_pd", "pm_bresp_pr_pd", "pm_set_neoadj", "pm_set_other",
        "pm_tfi_decay_1y", "pm_tfi_decay_2y", "pm_tfi_decay_5y", "pm_tfi_inv",
        "pm_end_lt1y", "pm_end_lt2y", "pm_end_lt5y", "pm_last_start_decay_5y",
        "et_has", "et_n_lines", "et_multi_line", "et_ongoing", "et_prog_disc", "et_tot_dur_log",
        "et_tfi_decay_1y", "et_tfi_decay_2y", "et_tfi_decay_5y", "et_end_lt1y",
        "et_primary_res", "et_secondary_res", "et_dur_div_dfi", "et_has_ai_like",
        "et_cls2_decay_3y", "et_cls3_decay_3y",
        "ch_has", "ch_neoadj", "ch_tfi_decay_3y", "ch_tfi_decay_5y",
    ]
    pm_feats = pd.DataFrame(0.0, index=ids, columns=pm_zero_cols)
    if len(pm) > 0:
        pm["dur"] = (pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"]).clip(lower=0)
        pm["ongoing"] = (pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].isna()).astype(float)
        pm["eff_end"] = np.where(pm["ongoing"] == 1, 0.0, pm["PTMEDENDDAY"])
        pm["is_chemo"] = (pm["PTMEDNAM"] == 5).astype(bool)
        pm["is_et"] = pm["PTMEDNAM"].isin([1, 2, 3, 4]) | ((pm["PTMEDNAM"] == 6) & (pm["dur"].fillna(0) > 240))

        gp = pm.groupby("USUBJID")
        pm_feats["pm_has"] = pm_feats.index.isin(pm["USUBJID"]).astype(float)
        pm_feats["pm_n_regimens"] = np.log1p(gp.size().reindex(ids, fill_value=0).astype(float))
        pm_feats["pm_ongoing"] = gp["ongoing"].max().reindex(ids, fill_value=0.0)
        pm_feats["pm_prog_disc"] = (pm[pm["PTMEDREAS"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_nonprog_disc"] = (pm[pm["PTMEDREAS"] == 2].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_bresp_pd"] = (pm[pm["PTMEDBRESP"] == 4].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_bresp_pr_pd"] = (pm[pm["PTMEDBRESP"].isin([2, 4])].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_set_neoadj"] = (pm[pm["PTMEDSET"] == 2].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_set_other"] = (pm[pm["PTMEDSET"] == 3].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)

        last_end = gp["eff_end"].max().reindex(ids)
        last_start = gp["PTMEDSTARTDAY"].max().reindex(ids)
        tfi = np.maximum(-last_end, 0.0)
        has_end = last_end.notna()
        for tau, tag in [(365.0, "1y"), (730.0, "2y"), (1825.0, "5y")]:
            pm_feats[f"pm_tfi_decay_{tag}"] = np.where(has_end, np.exp(-tfi / tau), 0.0)
        pm_feats["pm_tfi_inv"] = np.where(has_end, 1.0 / (1.0 + tfi / 365.25), 0.0)
        pm_feats["pm_end_lt1y"] = np.where(has_end, (tfi <= 365).astype(float), 0.0)
        pm_feats["pm_end_lt2y"] = np.where(has_end, (tfi <= 730).astype(float), 0.0)
        pm_feats["pm_end_lt5y"] = np.where(has_end, (tfi <= 1825).astype(float), 0.0)
        pm_feats["pm_last_start_decay_5y"] = np.where(last_start.notna(), np.exp(-np.maximum(-last_start, 0.0) / 1825.0), 0.0)

        pm_et = pm[pm["is_et"]]
        if len(pm_et) > 0:
            get = pm_et.groupby("USUBJID")
            pm_feats["et_has"] = pm_feats.index.isin(pm_et["USUBJID"]).astype(float)
            pm_feats["et_n_lines"] = get.size().reindex(ids, fill_value=0).astype(float)
            pm_feats["et_multi_line"] = (pm_feats["et_n_lines"] >= 2).astype(float)
            pm_feats["et_ongoing"] = get["ongoing"].max().reindex(ids, fill_value=0.0)
            pm_feats["et_prog_disc"] = (pm_et[pm_et["PTMEDREAS"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
            et_dur_yr = get["dur"].sum().reindex(ids, fill_value=0.0) / 365.25
            pm_feats["et_tot_dur_log"] = np.log1p(et_dur_yr)
            et_le = get["eff_end"].max().reindex(ids)
            et_tfi = np.maximum(-et_le, 0.0)
            het = et_le.notna()
            for tau, tag in [(365.0, "1y"), (730.0, "2y"), (1825.0, "5y")]:
                pm_feats[f"et_tfi_decay_{tag}"] = np.where(het, np.exp(-et_tfi / tau), 0.0)
            pm_feats["et_end_lt1y"] = np.where(het, (et_tfi <= 365).astype(float), 0.0)
            pm_feats["et_primary_res"] = ((pm_feats["et_end_lt1y"] == 1) & (et_dur_yr < 2.0)).astype(float)
            pm_feats["et_secondary_res"] = ((pm_feats["et_end_lt1y"] == 1) & (et_dur_yr >= 2.0)).astype(float)
            pm_feats["et_dur_div_dfi"] = np.clip(et_dur_yr / np.maximum(dfi_days.values / 365.25, 0.25), 0.0, 2.0)
            pm_feats["et_has_ai_like"] = (pm_et[pm_et["PTMEDNAM"].isin([1, 2, 3])].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
            for cls in [2, 3]:
                sc = pm_et[pm_et["PTMEDNAM"] == cls]
                if len(sc) > 0:
                    le = sc.groupby("USUBJID")["eff_end"].max().reindex(ids)
                    pm_feats[f"et_cls{cls}_decay_3y"] = np.where(le.notna(), np.exp(-np.maximum(-le, 0.0) / 1095.0), 0.0)

        pm_ch = pm[pm["is_chemo"]]
        if len(pm_ch) > 0:
            gch = pm_ch.groupby("USUBJID")
            pm_feats["ch_has"] = pm_feats.index.isin(pm_ch["USUBJID"]).astype(float)
            pm_feats["ch_neoadj"] = (pm_ch[pm_ch["PTMEDSET"] == 2].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
            ch_le = gch["eff_end"].max().reindex(ids)
            pm_feats["ch_tfi_decay_3y"] = np.where(ch_le.notna(), np.exp(-np.maximum(-ch_le, 0.0) / 1095.0), 0.0)
            pm_feats["ch_tfi_decay_5y"] = np.where(ch_le.notna(), np.exp(-np.maximum(-ch_le, 0.0) / 1825.0), 0.0)
    f = f.join(pm_feats, how="left")

    f["et_resistant_any"] = np.maximum.reduce([f["et_end_lt1y"].values, f["et_prog_disc"].values, f["et_ongoing"].values])
    f["et_resistant_x_liver"] = f["et_resistant_any"] * f["metaloc4"]
    f["prior_ai_to_fulv"] = f["et_has_ai_like"] * f["therapy_fulv"]
    f["et_and_chemo"] = f["et_has"] * f["ch_has"]

    # PriorRAD & PriorSUR
    pr = _safe_read_csv(os.path.join(sub_dir, "PriorRAD.csv"), ["USUBJID", "RADIOENDDAY", "RADIOSET", "RADIOLOC"])
    pr = pr[pr["USUBJID"].isin(ids)].copy()
    for c in ["pr_has", "pr_recent_decay_3y", "pr_loc_thorax", "pr_set_other", "pr_loc_brain"]:
        f[c] = 0.0
    if len(pr) > 0:
        for c in ["RADIOENDDAY", "RADIOSET", "RADIOLOC"]:
            pr[c] = pd.to_numeric(pr[c], errors="coerce")
        f["pr_has"] = f.index.isin(pr["USUBJID"]).astype(float)
        f["pr_set_other"] = (pr[pr["RADIOSET"] == 3].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        f["pr_loc_brain"] = (pr[pr["RADIOLOC"] == 3].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        f["pr_loc_thorax"] = (pr[pr["RADIOLOC"] == 4].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        lr = pr.groupby("USUBJID")["RADIOENDDAY"].max().reindex(ids)
        f["pr_recent_decay_3y"] = np.where(lr.notna(), np.exp(-np.maximum(-lr, 0.0) / 1095.0), 0.0)

    ps = _safe_read_csv(os.path.join(sub_dir, "PriorSUR.csv"), ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"])
    ps = ps[ps["USUBJID"].isin(ids)].copy()
    for c in ["ps_has", "ps_recent_decay_5y", "ps_recent_decay_2y", "ps_resid_yes"]:
        f[c] = 0.0
    if len(ps) > 0:
        for c in ["SURGERYDAY", "SURGERYRESIDIS"]:
            ps[c] = pd.to_numeric(ps[c], errors="coerce")
        f["ps_has"] = f.index.isin(ps["USUBJID"]).astype(float)
        f["ps_resid_yes"] = (ps[ps["SURGERYRESIDIS"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        ls = ps.groupby("USUBJID")["SURGERYDAY"].max().reindex(ids)
        f["ps_recent_decay_5y"] = np.where(ls.notna(), np.exp(-np.maximum(-ls, 0.0) / 1825.0), 0.0)
        f["ps_recent_decay_2y"] = np.where(ls.notna(), np.exp(-np.maximum(-ls, 0.0) / 730.0), 0.0)

    f["any_cns"] = np.maximum(f["metaloc3"], f["pr_loc_brain"])
    f["prior_multimodal"] = f["et_has"] + f["ch_has"] + f["pr_has"] + f["ps_has"]

    # 3. Longitudinal ECOG
    ecog = _safe_read_csv(os.path.join(sub_dir, "ECOG.csv"), ["USUBJID", "ECOGDAY", "ECOG"])
    ecog = ecog[ecog["USUBJID"].isin(ids)].copy()
    ecog["ECOG"] = pd.to_numeric(ecog["ECOG"], errors="coerce").clip(0, 4)
    f = f.join(_agg_long(ecog, "ECOGDAY", "ECOG", "ecog", ids, want_windows=True), how="left")
    f["ecog_worsened"] = np.where(f["ecog_delta"].notna(), (f["ecog_delta"] > 0).astype(float), np.nan)
    f["ecog_last_gte1"] = np.where(f["ecog_last"].notna(), (f["ecog_last"] >= 1).astype(float), np.nan)
    f["ecog_last_gte2"] = np.where(f["ecog_last"].notna(), (f["ecog_last"] >= 2).astype(float), np.nan)
    f["ecog_ever_gte1"] = np.where(f["ecog_max"].notna(), (f["ecog_max"] >= 1).astype(float), np.nan)
    f["ecog_x_liver"] = f["ecog_last"].fillna(0.5) * f["metaloc4"]

    # 4. Longitudinal VS (distilled high-signal only) + cross-table HR from ECG
    vs = _safe_read_csv(os.path.join(sub_dir, "VS.csv"), ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
    vs = vs[vs["USUBJID"].isin(ids)].copy()
    vs["HRTRATE"] = pd.to_numeric(vs["HRTRATE"], errors="coerce").clip(35, 180)
    vs["SYSBP"] = pd.to_numeric(vs["SYSBP"], errors="coerce").clip(70, 240)
    vs["DIABP"] = pd.to_numeric(vs["DIABP"], errors="coerce").clip(35, 145)
    vs["WEIGHT"] = pd.to_numeric(vs["WEIGHT"], errors="coerce").clip(30, 200)
    vs["HEIGHT"] = pd.to_numeric(vs["HEIGHT"], errors="coerce").clip(120, 215)
    vs["PP"] = (vs["SYSBP"] - vs["DIABP"]).clip(10, 140)
    if len(vs) > 0:
        sh = vs.groupby("USUBJID")["HEIGHT"].transform("median")
        vs["BMI"] = (vs["WEIGHT"] / (sh / 100.0) ** 2).clip(12, 65)
    else:
        vs["BMI"] = np.nan
    for col, pref in [("HRTRATE", "hr"), ("SYSBP", "sbp"), ("PP", "pp"), ("WEIGHT", "wt"), ("BMI", "bmi")]:
        f = f.join(_agg_long(vs, "VSTESTDAY", col, pref, ids), how="left")
    f["wt_pct_delta"] = (f["wt_last"] - f["wt_first"]) / f["wt_first"].replace(0, np.nan)
    f["wt_loss_gt3pct"] = np.where(f["wt_pct_delta"].notna(), (f["wt_pct_delta"] <= -0.03).astype(float), np.nan)

    ecg = _safe_read_csv(os.path.join(sub_dir, "ECG.csv"), ["USUBJID", "ECGDAY", "EGHEARTRAT"])
    ecg = ecg[ecg["USUBJID"].isin(ids)].copy()
    ecg["EGHEARTRAT"] = pd.to_numeric(ecg["EGHEARTRAT"], errors="coerce").clip(35, 180)
    f = f.join(_agg_long(ecg, "ECGDAY", "EGHEARTRAT", "ecg_hr", ids), how="left")
    f["pooled_hr_last"] = _nanmean_cols([f["hr_last"], f["ecg_hr_last"]])
    f["pooled_shock_last"] = f["pooled_hr_last"] / f["sbp_last"].replace(0, np.nan)

    # 5. Longitudinal QoL (EORTC QLQ-C30 & BR23 unified composites)
    qs1 = _safe_read_csv(os.path.join(sub_dir, "QS1.csv"), ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"])
    qs1 = qs1[qs1["USUBJID"].isin(ids)].copy()
    for c in ["SCORE1", "SCORE2", "SCORE3"]:
        qs1[c] = pd.to_numeric(qs1[c], errors="coerce").clip(0, 100)
        f = f.join(_agg_long(qs1, "QSDAY", c, f"qs1_{c.lower()}", ids), how="left")

    qs2 = _safe_read_csv(os.path.join(sub_dir, "QS2.csv"), ["USUBJID", "QSDAY", "SCORE4", "SCORE5"])
    qs2 = qs2[qs2["USUBJID"].isin(ids)].copy()
    for c in ["SCORE4", "SCORE5"]:
        qs2[c] = pd.to_numeric(qs2[c], errors="coerce").clip(0, 100)
        f = f.join(_agg_long(qs2, "QSDAY", c, f"qs2_{c.lower()}", ids), how="left")

    f["qol_func_mean"] = _nanmean_cols([f["qs1_score1_mean"], f["qs1_score2_mean"], f["qs2_score5_mean"]])
    f["qol_symp_mean"] = _nanmean_cols([f["qs1_score3_mean"], f["qs2_score4_mean"]])
    f["qol_comp_risk"] = f["qol_symp_mean"] - f["qol_func_mean"]
    f["qol_comp_risk_first"] = _nanmean_cols([f["qs1_score3_first"], f["qs2_score4_first"]]) - _nanmean_cols([f["qs1_score1_first"], f["qs1_score2_first"], f["qs2_score5_first"]])
    f["qol_comp_risk_last"] = _nanmean_cols([f["qs1_score3_last"], f["qs2_score4_last"]]) - _nanmean_cols([f["qs1_score1_last"], f["qs1_score2_last"], f["qs2_score5_last"]])
    f["qol_comp_risk_delta"] = f["qol_comp_risk_last"] - f["qol_comp_risk_first"]

    return f.loc[ids].copy(), main_df


def concordance_index(times, events, scores):
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    if len(t) < 2 or e.sum() == 0:
        return 0.5
    ev_idx = np.where(e == 1)[0]
    c = ti = p = 0.0
    for i in ev_idx:
        comp = (t[i] < t) | ((t[i] == t) & (e == 0))
        cnt = int(comp.sum())
        if cnt == 0:
            continue
        p += cnt
        d = s[i] - s[comp]
        c += float((d > 0.0).sum())
        ti += float((d == 0.0).sum())
    return (c + 0.5 * ti) / p if p > 0 else 0.5


def expected_rank_target(times, events):
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    n = len(t)
    sc = np.zeros(n, dtype=np.float64)
    for i in range(n):
        wins = np.sum((t[i] < t) | ((t[i] == t) & (e == 0))) if e[i] == 1 else 0
        losses = np.sum((t < t[i]) & (e == 1))
        sc[i] = (wins - losses) / max(n - 1, 1)
    return sc


def to_zscore(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    sd = np.std(x)
    return (x - np.mean(x)) / sd if (np.isfinite(sd) and sd > 1e-12) else np.zeros_like(x)


def to_rank01(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    return (rankdata(x, method="average") - 1.0) / (len(x) - 1.0)


def preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, scale="std", clip_q=0.01, seed=42):
    X_tr = X_tr_df[cols].to_numpy(dtype=np.float64, copy=True)
    X_va = X_va_df[cols].to_numpy(dtype=np.float64, copy=True)
    X_te = X_te_df[cols].to_numpy(dtype=np.float64, copy=True)
    mtr, mva, mte = ~np.isfinite(X_tr), ~np.isfinite(X_va), ~np.isfinite(X_te)
    if clip_q and clip_q > 0:
        lo = np.where(np.isfinite(np.nanquantile(X_tr, clip_q, axis=0)), np.nanquantile(X_tr, clip_q, axis=0), -1e9)
        hi = np.where(np.isfinite(np.nanquantile(X_tr, 1 - clip_q, axis=0)), np.nanquantile(X_tr, 1 - clip_q, axis=0), 1e9)
        X_tr = np.where(mtr, np.nan, np.clip(X_tr, lo, hi))
        X_va = np.where(mva, np.nan, np.clip(X_va, lo, hi))
        X_te = np.where(mte, np.nan, np.clip(X_te, lo, hi))
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr = np.where(mtr, med, X_tr)
    X_va = np.where(mva, med, X_va)
    X_te = np.where(mte, med, X_te)
    if scale == "rankgauss":
        nu = np.array([len(np.unique(X_tr[:, j])) for j in range(X_tr.shape[1])])
        cont = nu > 8
        if cont.any():
            qt = QuantileTransformer(n_quantiles=min(200, len(X_tr)), output_distribution="normal", random_state=seed)
            X_tr[:, cont] = qt.fit_transform(X_tr[:, cont])
            X_va[:, cont] = qt.transform(X_va[:, cont])
            X_te[:, cont] = qt.transform(X_te[:, cont])
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    X_tr = np.clip((X_tr - mu) / sd, -5.0, 5.0)
    X_va = np.clip((X_va - mu) / sd, -5.0, 5.0)
    X_te = np.clip((X_te - mu) / sd, -5.0, 5.0)
    return X_tr, X_va, X_te


def fit_cox_ridge(X, times, events, alpha=1.2):
    order = np.argsort(-times, kind="mergesort")
    Xs, ts, es = X[order], times[order], events[order].astype(np.float64)
    _, p = Xs.shape
    n_ev = max(es.sum(), 1.0)
    _, inv, counts = np.unique(-ts, return_inverse=True, return_counts=True)
    ge = np.cumsum(counts) - 1
    ei, si = ge[inv], (ge - counts + 1)[inv]

    def lg(w):
        eta = np.clip(Xs @ w, -30.0, 30.0)
        ee = np.exp(eta)
        den = np.cumsum(ee)[ei] + 1e-30
        loss = -np.sum(es * (eta - np.log(den))) / n_ev + 0.5 * alpha * np.dot(w, w)
        rc = np.cumsum((es / den)[::-1])[::-1]
        grad = Xs.T @ ((-es + ee * rc[si]) / n_ev) + alpha * w
        return loss, grad

    return minimize(lg, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 250}).x


def fit_aft_ridge(X, times, events, dist="logistic", alpha=0.5, shift=99.0):
    y = np.log(np.maximum(times - shift, 1.0))
    e = events.astype(np.float64)
    n, p = X.shape

    def lg(params):
        w, b, ls = params[:p], params[p], np.clip(params[p + 1], -3.0, 3.0)
        inv_s = np.exp(-ls)
        z = np.clip((y - b - X @ w) * inv_s, -25.0, 25.0)
        if dist == "logistic":
            lf = -z - 2.0 * np.logaddexp(0.0, -z)
            lsf = -np.logaddexp(0.0, z)
            sz = expit(z)
            d_z = (e * (2.0 * sz - 1.0) + (1.0 - e) * sz) / n
        elif dist == "normal":
            lf = -0.5 * z * z
            lsf = log_ndtr(-z)
            dc = np.clip(np.exp(-0.5 * z * z - 0.5 * np.log(2.0 * np.pi) - lsf), 0.0, 50.0)
            d_z = (e * z + (1.0 - e) * dc) / n
        elif dist == "weibull":
            ez = np.exp(np.clip(z, -25.0, 10.0))
            lf, lsf = z - ez, -ez
            d_z = (e * (ez - 1.0) + (1.0 - e) * ez) / n
        elif dist == "t3":
            df = 3.0
            zc = np.clip(z, -20.0, 20.0)
            lf, lsf = student_t.logpdf(zc, df), student_t.logsf(zc, df)
            dc = np.clip(np.exp(lf - lsf), 0.0, 50.0)
            d_z = (e * ((df + 1.0) * zc / (df + zc * zc)) + (1.0 - e) * dc) / n
        else:
            raise ValueError(dist)
        loss = -np.mean(e * (lf - ls) + (1.0 - e) * lsf) + 0.5 * alpha * np.dot(w, w)
        return loss, np.concatenate([-(X.T @ d_z) * inv_s + alpha * w, [-np.sum(d_z) * inv_s, np.mean(e) - np.sum(d_z * z)]])

    init = np.zeros(p + 2)
    init[p] = float(np.median(y))
    return -minimize(lg, init, jac=True, method="L-BFGS-B", options={"maxiter": 200}).x[:p]


def fit_rank_ridge(X, times, events, alpha=0.6, max_iter=80):
    n, p = X.shape
    ev_idx = np.where(events == 1)[0]
    cm = ((times[ev_idx, None] < times[None, :]) | ((times[ev_idx, None] == times[None, :]) & (events[None, :] == 0))).astype(np.float32)
    inv_p = 1.0 / max(float(cm.sum()), 1.0)

    def lg(w):
        r = (X @ w).astype(np.float32)
        d = r[ev_idx, None] - r[None, :]
        loss = float(np.sum(np.logaddexp(0.0, -d) * cm, dtype=np.float64)) * inv_p + 0.5 * alpha * float(np.dot(w, w))
        sig = expit(-d) * cm
        dr = np.zeros(n, dtype=np.float64)
        dr[ev_idx] -= sig.sum(axis=1, dtype=np.float64)
        dr += sig.sum(axis=0, dtype=np.float64)
        return loss, (X.T @ dr) * inv_p + alpha * w

    return minimize(lg, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": max_iter}).x


def spectral_map(X_tr, X_va, X_te, kernel, gamma_mult, rank=200):
    gamma = gamma_mult / max(X_tr.shape[1], 1)
    if kernel == "poly2":
        K_tr = polynomial_kernel(X_tr, X_tr, degree=2, gamma=gamma, coef0=1.0)
        K_va = polynomial_kernel(X_va, X_tr, degree=2, gamma=gamma, coef0=1.0)
        K_te = polynomial_kernel(X_te, X_tr, degree=2, gamma=gamma, coef0=1.0)
    elif kernel == "rbf":
        K_tr = rbf_kernel(X_tr, X_tr, gamma=gamma)
        K_va = rbf_kernel(X_va, X_tr, gamma=gamma)
        K_te = rbf_kernel(X_te, X_tr, gamma=gamma)
    elif kernel == "laplacian":
        K_tr = laplacian_kernel(X_tr, X_tr, gamma=gamma)
        K_va = laplacian_kernel(X_va, X_tr, gamma=gamma)
        K_te = laplacian_kernel(X_te, X_tr, gamma=gamma)
    else:
        raise ValueError(kernel)
    rm, cm, tm = K_tr.mean(axis=1, keepdims=True), K_tr.mean(axis=0, keepdims=True), K_tr.mean()
    K_tr_c = K_tr - rm - cm + tm
    K_va_c = K_va - K_va.mean(axis=1, keepdims=True) - cm + tm
    K_te_c = K_te - K_te.mean(axis=1, keepdims=True) - cm + tm
    ev, U = np.linalg.eigh(K_tr_c)
    order = np.argsort(-ev)
    r = min(rank, int((ev > 1e-8).sum()))
    s, U = ev[order[:r]], U[:, order[:r]]
    proj = U / np.sqrt(s)[None, :]
    return U * np.sqrt(s)[None, :], K_va_c @ proj, K_te_c @ proj



def add_v3_features(f, main_df, data_dir, split="train"):
    """Domain-grounded V3 features: last ET class/duration, chemo-before-ET, PriorRAD site/palliative,
    Day-99 exp-weighted ECOG, shared on-tx ECG RR/HR/QTcF (robust to outliers & missing QRS/PR),
    and 7 shared clinical MedDRA flags (used ONLY in Registry STUDYTYPE=2 models)."""
    f = f.copy()
    ids = main_df["USUBJID"].astype(str).values
    m = main_df.copy()
    m["USUBJID"] = m["USUBJID"].astype(str)
    m = m.set_index("USUBJID").loc[ids]
    sub_dir = os.path.join(data_dir, split)

    pm = _safe_read_csv(
        os.path.join(sub_dir, "PriorMED.csv"),
        ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDREAS"],
    )
    pm = pm[pm["USUBJID"].astype(str).isin(ids)].copy()
    pm["USUBJID"] = pm["USUBJID"].astype(str)
    for c in ["v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_cls4",
              "v3_last_et_dur_log", "v3_last_et_prog", "v3_et_span_log", "v3_ch_before_et"]:
        f[c] = 0.0
    if len(pm) > 0:
        for c in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDREAS"]:
            pm[c] = pd.to_numeric(pm[c], errors="coerce")
        pm["dur"] = (pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"]).clip(lower=0)
        pm["ongoing"] = (pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].isna()).astype(float)
        pm["eff_end"] = np.where(pm["ongoing"] == 1, 0.0, pm["PTMEDENDDAY"])
        pm_et = pm[pm["PTMEDNAM"].isin([1, 2, 3, 4])].sort_values(["USUBJID", "eff_end"], na_position="first")
        if len(pm_et) > 0:
            last_et = pm_et.groupby("USUBJID").last()
            for cls in [1, 2, 3, 4]:
                f[f"v3_last_et_cls{cls}"] = (last_et["PTMEDNAM"] == cls).reindex(ids, fill_value=False).astype(float).values
            f["v3_last_et_dur_log"] = np.log1p(last_et["dur"].reindex(ids, fill_value=0.0).fillna(0.0).values / 365.25)
            f["v3_last_et_prog"] = (last_et["PTMEDREAS"] == 1).reindex(ids, fill_value=False).astype(float).values
            span = (pm_et.groupby("USUBJID")["eff_end"].max() - pm_et.groupby("USUBJID")["PTMEDSTARTDAY"].min())
            f["v3_et_span_log"] = np.log1p(span.reindex(ids, fill_value=0.0).fillna(0.0).clip(lower=0).values / 365.25)
        ch_first = pm[pm["PTMEDNAM"] == 5].groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids)
        et_first = pm_et.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids)
        f["v3_ch_before_et"] = ((ch_first.notna()) & (et_first.notna()) & (ch_first < et_first)).astype(float).values

    pr = _safe_read_csv(os.path.join(sub_dir, "PriorRAD.csv"), ["USUBJID", "RADIOLOC", "RADIOSET", "RADIOENDDAY"])
    pr = pr[pr["USUBJID"].astype(str).isin(ids)].copy()
    pr["USUBJID"] = pr["USUBJID"].astype(str)
    for c in ["v3_pr_ln", "v3_pr_breast", "v3_pr_palliative"]:
        f[c] = 0.0
    if len(pr) > 0:
        for c in ["RADIOLOC", "RADIOSET", "RADIOENDDAY"]:
            pr[c] = pd.to_numeric(pr[c], errors="coerce")
        f["v3_pr_ln"] = (pr[pr["RADIOLOC"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float).values
        f["v3_pr_breast"] = (pr[pr["RADIOLOC"] == 2].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float).values
        f["v3_pr_palliative"] = (pr[(pr["RADIOSET"] == 3) & (pr["RADIOENDDAY"] >= -365)].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float).values

    ecog = _safe_read_csv(os.path.join(sub_dir, "ECOG.csv"), ["USUBJID", "ECOGDAY", "ECOG"])
    ecog = ecog[ecog["USUBJID"].astype(str).isin(ids)].copy()
    ecog["USUBJID"] = ecog["USUBJID"].astype(str)
    f["v3_ecog_ewm60"] = np.nan
    f["v3_ecog_max_d30"] = np.nan
    if len(ecog) > 0:
        ecog["ECOG"] = pd.to_numeric(ecog["ECOG"], errors="coerce").clip(0, 4)
        ecog["ECOGDAY"] = pd.to_numeric(ecog["ECOGDAY"], errors="coerce").clip(-365, 99)
        ev = ecog.dropna(subset=["ECOG", "ECOGDAY"]).copy()
        if len(ev) > 0:
            ev["w60"] = np.exp((ev["ECOGDAY"].values - 99.0) / 60.0)
            ev["we"] = ev["w60"] * ev["ECOG"]
            g = ev.groupby("USUBJID")[["we", "w60"]].sum()
            f["v3_ecog_ewm60"] = (g["we"] / g["w60"]).reindex(ids).values
            el = ev[ev["ECOGDAY"] >= 30]
            if len(el) > 0:
                f["v3_ecog_max_d30"] = el.groupby("USUBJID")["ECOG"].max().reindex(ids).values

    # Shared ECG features (excludes QRSINTERV/PRINTERV which are NaN in STUDYTYPE=1)
    ecg = _safe_read_csv(os.path.join(sub_dir, "ECG.csv"), ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"])
    ecg = ecg[ecg["USUBJID"].astype(str).isin(ids)].copy()
    ecg["USUBJID"] = ecg["USUBJID"].astype(str)
    for c in ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT", "ECGDAY"]:
        ecg[c] = pd.to_numeric(ecg[c], errors="coerce")
    ecg["rr_c"] = ecg["RRINTERV"].where(ecg["RRINTERV"].between(300, 2000))
    ecg["qt_c"] = ecg["QTINTERV"].where(ecg["QTINTERV"].between(200, 650))
    ecg["qtcf_r"] = ecg["qt_c"] / ((ecg["rr_c"] / 1000.0) ** (1.0 / 3.0))
    ecg["qtcf_c"] = ecg["qtcf_r"].fillna(ecg["QTCFTIME"].where(ecg["QTCFTIME"].between(300, 600)))
    ecg["hr_c"] = ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"].between(30, 200)).fillna(60000.0 / ecg["rr_c"])
    for col, pref in [("qtcf_c", "ecg_qtcf"), ("qt_c", "ecg_qt"), ("rr_c", "ecg_rr")]:
        f = f.join(_agg_long(ecg, "ECGDAY", col, pref, ids, want_windows=True), how="left")
    for c in ["v3_ecg_rr_ontx_mean", "v3_ecg_rr_ontx_max", "v3_ecg_hr_ontx_mean", "v3_ecg_qtcf_ontx_mean", "v3_ecg_qt_delta_ontx"]:
        f[c] = np.nan
    if len(ecg) > 0:
        ontx = ecg[ecg["ECGDAY"] > 0]
        base = ecg[ecg["ECGDAY"] <= 0]
        if len(ontx) > 0:
            f["v3_ecg_rr_ontx_mean"] = ontx.groupby("USUBJID")["rr_c"].mean().reindex(ids).values
            f["v3_ecg_rr_ontx_max"] = ontx.groupby("USUBJID")["rr_c"].max().reindex(ids).values
            f["v3_ecg_hr_ontx_mean"] = ontx.groupby("USUBJID")["hr_c"].mean().reindex(ids).values
            f["v3_ecg_qtcf_ontx_mean"] = ontx.groupby("USUBJID")["qtcf_c"].mean().reindex(ids).values
            if len(base) > 0:
                f["v3_ecg_qt_delta_ontx"] = (ontx.groupby("USUBJID")["qt_c"].mean() - base.groupby("USUBJID")["qt_c"].mean()).reindex(ids).values

    # Top shared MedDRA clinical flags (used ONLY in Registry STUDYTYPE=2 head)
    for c in ["CTCHLG_11", "MHSOC_5", "MHHLG_10", "SAESOC_16", "MHSOC_3", "MHSOC_21", "MHHLG_25"]:
        f[f"v3_{c}_bin"] = (pd.to_numeric(m[c], errors="coerce").fillna(0) > 0).astype(float).values if c in m.columns else 0.0

    # Extra longitudinal VS features for orthogonal heavy-L2 exp_vs_a80 expert
    vs = _safe_read_csv(os.path.join(sub_dir, "VS.csv"), ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
    vs = vs[vs["USUBJID"].astype(str).isin(ids)].copy()
    vs["USUBJID"] = vs["USUBJID"].astype(str)
    for c in ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT", "VSTESTDAY"]:
        vs[c] = pd.to_numeric(vs[c], errors="coerce")
    vs["HRTRATE"] = vs["HRTRATE"].clip(35, 180)
    vs["SYSBP"] = vs["SYSBP"].clip(70, 240)
    vs["DIABP"] = vs["DIABP"].clip(35, 145)
    vs["WEIGHT"] = vs["WEIGHT"].clip(30, 200)
    vs["MAP"] = (vs["SYSBP"] + 2.0 * vs["DIABP"]) / 3.0
    vs["PP"] = (vs["SYSBP"] - vs["DIABP"]).clip(10, 140)
    vs["SHOCK"] = vs["HRTRATE"] / vs["SYSBP"].replace(0, np.nan)
    for col, pref in [("DIABP", "v3vs_dbp"), ("MAP", "v3vs_map"), ("SHOCK", "v3vs_shock"), ("HRTRATE", "v3vs_hr"), ("SYSBP", "v3vs_sbp"), ("PP", "v3vs_pp"), ("WEIGHT", "v3vs_wt")]:
        f = f.join(_agg_long(vs, "VSTESTDAY", col, pref, ids, want_windows=True, want_std=True), how="left")

    # Replace any inf with NaN
    f = f.replace([np.inf, -np.inf], np.nan)
    return f.loc[ids].copy()


def fit_aft_weighted(X, times, events, sw, alpha=0.6, shift=99.0):
    y = np.log(np.maximum(times - shift, 1.0))
    n, p = X.shape
    sw = np.asarray(sw, dtype=np.float64)
    sw = sw / max(sw.mean(), 1e-8)
    def obj(params):
        w, b, ls = params[:p], params[p], params[p + 1]
        s = np.exp(np.clip(ls, -3.0, 3.0))
        z = (y - b + X @ w) / s
        sp = np.logaddexp(0.0, z)
        sig = expit(z)
        loss = np.sum(sw * (events * (np.log(s) - z + 2.0 * sp) + (1.0 - events) * sp)) / n + 0.5 * alpha * np.dot(w, w)
        dz = sw * (events * (-1.0 + 2.0 * sig) + (1.0 - events) * sig) / (n * s)
        gw = X.T @ dz + alpha * w
        gb = -np.sum(dz)
        gls = np.sum(sw * events) / n - np.sum(dz * (y - b + X @ w))
        return loss, np.r_[gw, gb, gls]
    res = minimize(obj, np.zeros(p + 2), jac=True, method="L-BFGS-B")
    return res.x[:p]


def censor_km(duration, observed, query):
    times, inv, counts = np.unique(duration, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(counts[::-1])[::-1]
    cens = np.bincount(inv, weights=(1 - observed))
    surv = np.r_[1.0, np.cumprod(1.0 - cens / np.maximum(at_risk, 1))]
    idx = np.clip(np.searchsorted(times, query, side="left"), 0, len(surv) - 1)
    return np.clip(surv[idx], 0.2, 1.0)


def breslow_martingale(times, events):
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.float64)
    ut, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(cnt[::-1])[::-1]
    ev_cnt = np.bincount(inv, weights=e)
    cum_h = np.cumsum(ev_cnt / np.maximum(at_risk, 1.0))
    return e - cum_h[inv]


def main():
    t_start = time.time()
    data_dir = find_data_dir()
    print(f"Data dir: {data_dir}", flush=True)
    feat_tr, main_tr = build_features(data_dir, "train")
    feat_te, main_te = build_features(data_dir, "test")
    feat_tr = add_v3_features(feat_tr, main_tr, data_dir, "train")
    feat_te = add_v3_features(feat_te, main_te, data_dir, "test")
    print(f"Train: {feat_tr.shape} | Test: {feat_te.shape} | Test STUDYTYPE: {main_te['STUDYTYPE'].value_counts().to_dict()}", flush=True)

    T = main_tr["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = main_tr["PROGRESS"].to_numpy(dtype=np.int32)
    nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)

    def uniq(lst):
        return [c for c in dict.fromkeys(lst) if c in nonconst and c in feat_te.columns]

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
        "therapy_fulv", "therapy_nsai", "therapy_sai", "therapy_chemo",
        "ae_action_1", "ae_action_2",
    ])
    cnt_cols = uniq(["sae_count_log", "ctc_count_log", "mh_count_log", "cm_count_log", "cm_mh_ratio", "cm_minus_mh_log", "sae_ctc_ratio"])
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
    vs_d = uniq(["sbp_last", "pp_last", "pooled_hr_last", "pooled_shock_last", "bmi_last", "wt_pct_delta", "wt_loss_gt3pct"])
    qol_d = uniq(["qol_comp_risk", "qol_comp_risk_first", "qol_comp_risk_last", "qol_comp_risk_delta", "qol_func_mean", "qol_symp_mean"])
    v3_clin = uniq([
        "v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_cls4",
        "v3_last_et_dur_log", "v3_last_et_prog", "v3_et_span_log", "v3_ch_before_et",
        "v3_pr_ln", "v3_pr_breast", "v3_pr_palliative",
        "v3_ecog_ewm60", "v3_ecog_max_d30",
    ])
    v3_med = uniq([c for c in feat_tr.columns if c.startswith("v3_") and c.endswith("_bin")])
    ecg_shared = uniq([
        c for c in feat_tr.columns
        if ((c.startswith("ecg_") and not any(x in c for x in ("qrs", "pr_", "n_rows", "last_day"))) or c.startswith("v3_ecg_"))
    ])
    vs_expert = uniq([c for c in feat_tr.columns if c.startswith("v3vs_") and not any(x in c for x in ("n_rows", "last_day"))] + vs_d)

    # Strictly trial-safe sets (NO recording-intensity counts, NO MedDRA flags)
    fs_nocnt = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin)
    fs_tnoecg = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + vs_d + v3_clin)
    # Registry-enriched sets (adds count summaries + 7 shared MedDRA clinical flags)
    fs_qolv3 = uniq(strong_core_nocnt + cnt_cols + prior_lean + ecog_clean + qol_d + v3_clin + v3_med)
    fs_noecgv3 = uniq(strong_core_nocnt + cnt_cols + prior_lean + ecog_clean + qol_d + vs_d + v3_clin + v3_med)
    fs_comp_lin = uniq([
        "age_cap4", "age_sq", "is_premeno",
        "stage_init", "is_denovo", "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_dfi_decay_10y", "rec_relapse_lt5y",
        "meta", "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
        "n_meta_sites", "bone_only", "liver_or_cns", "visceral_proxy", "any_cns",
        "rec_her2", "pr_neg", "er_neg", "histgrad", "histgrad_high",
        "therapy_fulv", "therapy_nsai", "therapy_sai",
        "pm_has", "pm_ongoing", "pm_prog_disc", "pm_tfi_decay_2y", "pm_tfi_decay_5y",
        "et_has", "et_n_lines", "et_tot_dur_log", "et_tfi_decay_2y", "et_tfi_decay_5y", "et_resistant_any", "et_has_ai_like",
        "ch_has", "ch_neoadj", "ch_tfi_decay_5y",
        "v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_dur_log", "v3_last_et_prog", "v3_ch_before_et",
        "pr_has", "v3_pr_ln", "v3_pr_palliative", "ps_has", "ps_recent_decay_5y",
        "ecog_last", "ecog_max", "ecog_delta", "v3_ecog_ewm60",
        "qol_comp_risk", "qol_comp_risk_last", "qol_comp_risk_delta",
    ])
    fs_comp_tr = uniq(fs_comp_lin + ["sbp_last", "pp_last", "pooled_hr_last", "wt_pct_delta", "bmi_last"])
    print(f"Feature sets: nocnt={len(fs_nocnt)}, tnoecg={len(fs_tnoecg)}, qolv3={len(fs_qolv3)}, comp_lin={len(fs_comp_lin)}, comp_tr={len(fs_comp_tr)}, ecg={len(ecg_shared)}, vs_exp={len(vs_expert)}", flush=True)

    # RCT-eligibility proxy for propensity-weighted Trial Head AFT
    _ef = feat_tr["ecog_first"].to_numpy()
    sw_rct_all = np.where(
        (np.isnan(_ef) | (_ef <= 1.0))
        & (main_tr["RECSTATUS1"].isna() | (main_tr["RECSTATUS1"] == 0)).to_numpy()
        & (main_tr["RECSTATUS3"].isna() | (main_tr["RECSTATUS3"] == 1)).to_numpy()
        & (feat_tr["any_cns"].to_numpy() == 0)
        & (main_tr["AGEGROUP"] <= 4).to_numpy(),
        1.8, 1.0,
    )

    strata = np.zeros(len(T), dtype=np.int32)
    for ev_val in (0, 1):
        mk = E == ev_val
        strata[mk] = ev_val * 10 + np.asarray(pd.qcut(T[mk], q=5, labels=False, duplicates="drop"), dtype=np.int32)
    flat_folds = []
    for r in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + r * 1009)
        for ti, vi in skf.split(np.zeros(len(T)), strata):
            flat_folds.append((r, ti, vi))
    n_folds_tot = len(flat_folds)

    model_names = [
        "aft_logi_nocnt", "aft_logi_qolv3", "aft_logi_nocnt_rg", "aft_t3_nocnt", "aft_norm_nocnt", "aft_weib_nocnt",
        "aft_rct_w", "cox_nocnt", "rank_nocnt", "ipcw_lr_nocnt",
        "kaft_p2_nocnt", "kaft_p2_qolv3", "kaft_p2_nocnt_rg", "kaft_rbf_nocnt_s0", "kaft_lap_tnoecg_s0", "kcox_p2_nocnt",
        "exp_ecg_a50", "exp_vs_a80",
        "cb_aft_norm_t", "cb_aft_logi_t", "cb_aft_norm_r",
        "ipcw_cb_t", "dthaz_cb_t", "ipcw_et_t",
        "xgb_cox_d2_t", "xgb_cox_d1_t", "et_mart_t",
        "comp_aft_logi", "comp_aft_t3", "comp_cox", "comp_kaft_p2", "comp_cb_aft", "comp_xgb_cox",
    ]
    oof_reps = {nm: np.zeros((N_REPEATS, len(T)), dtype=np.float64) for nm in model_names}
    test_acc = {nm: np.zeros(len(feat_te), dtype=np.float64) for nm in model_names}

    def _record(nm, r, vi, p_tr, p_va, p_te):
        p_tr = np.asarray(p_tr, dtype=np.float64)
        p_va = np.asarray(p_va, dtype=np.float64)
        p_te = np.asarray(p_te, dtype=np.float64)
        mu = float(np.nanmean(p_tr)) if np.any(np.isfinite(p_tr)) else 0.0
        sd = float(np.nanstd(p_tr)) if np.any(np.isfinite(p_tr)) else 1.0
        if not np.isfinite(sd) or sd < 1e-8:
            sd = 1.0
        oof_reps[nm][r, vi] = np.nan_to_num((p_va - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        test_acc[nm] += np.nan_to_num((p_te - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0) / n_folds_tot

    horizons_lr = (249.0, 399.0, 639.0, 999.0)
    horizons_tr = (249.0, 399.0, 639.0)
    dt_edges = np.array([99.0, 200.0, 320.0, 480.0, 680.0, 960.0, 1400.0])
    dt_widths = np.diff(dt_edges)

    for fi, (r, ti, vi) in enumerate(flat_folds):
        Tt, Et = T[ti], E[ti]
        Xn_tr, Xn_va, Xn_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_nocnt, "std", 0.01)
        Xnrg_tr, Xnrg_va, Xnrg_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_nocnt, "rankgauss", 0.01, seed=SEED + fi)
        Xq_tr, Xq_va, Xq_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_qolv3, "std", 0.01)
        Xt_tr, Xt_va, Xt_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_tnoecg, "std", 0.01)
        Xe_tr, Xe_va, Xe_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, ecg_shared, "std", 0.01)
        Xv_tr, Xv_va, Xv_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, vs_expert, "std", 0.01)

        # 1. Linear AFT / Cox / RankNet
        for nm, (A, B, C), fn in [
            ("aft_logi_nocnt", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 0.6, 99.0)),
            ("aft_logi_qolv3", (Xq_tr, Xq_va, Xq_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 0.6, 99.0)),
            ("aft_logi_nocnt_rg", (Xnrg_tr, Xnrg_va, Xnrg_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 0.6, 99.0)),
            ("aft_t3_nocnt", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_ridge(X, Tt, Et, "t3", 0.6, 99.0)),
            ("aft_norm_nocnt", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_ridge(X, Tt, Et, "normal", 0.6, 99.0)),
            ("aft_weib_nocnt", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_ridge(X, Tt, Et, "weibull", 0.7, 99.0)),
            ("aft_rct_w", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_weighted(X, Tt, Et, sw_rct_all[ti], 0.6, 99.0)),
            ("cox_nocnt", (Xn_tr, Xn_va, Xn_te), lambda X: fit_cox_ridge(X, Tt, Et, 1.5)),
            ("rank_nocnt", (Xn_tr, Xn_va, Xn_te), lambda X: fit_rank_ridge(X, Tt, Et, 0.8, 80)),
            ("exp_ecg_a50", (Xe_tr, Xe_va, Xe_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 50.0, 99.0)),
            ("exp_vs_a80", (Xv_tr, Xv_va, Xv_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 80.0, 99.0)),
        ]:
            w = fn(A)
            _record(nm, r, vi, A @ w, B @ w, C @ w)

        # 2. IPCW Multi-Horizon Logistic Regression (probability space, monotone & bounded)
        pt_lr, pv_lr, pe_lr = np.zeros(len(ti)), np.zeros(len(vi)), np.zeros(len(feat_te))
        for h in horizons_lr:
            sel = (Tt >= h) | ((Et == 1) & (Tt < h))
            yh = ((Et == 1) & (Tt < h))[sel].astype(int)
            if yh.sum() < 5 or yh.sum() == len(yh):
                continue
            wh = 1.0 / censor_km(Tt, Et, np.minimum(Tt[sel], h))
            clf = LogisticRegression(C=0.025, max_iter=800).fit(Xn_tr[sel], yh, sample_weight=wh)
            pt_lr += clf.predict_proba(Xn_tr)[:, 1] / len(horizons_lr)
            pv_lr += clf.predict_proba(Xn_va)[:, 1] / len(horizons_lr)
            pe_lr += clf.predict_proba(Xn_te)[:, 1] / len(horizons_lr)
        _record("ipcw_lr_nocnt", r, vi, pt_lr, pv_lr, pe_lr)

        # 3. Spectral RKHS Kernel AFT & CoxPH
        Zn_tr, Zn_va, Zn_te = spectral_map(Xn_tr, Xn_va, Xn_te, "poly2", 1.0, 190)
        w = fit_aft_ridge(Zn_tr, Tt, Et, "logistic", 0.015, 99.0)
        _record("kaft_p2_nocnt", r, vi, Zn_tr @ w, Zn_va @ w, Zn_te @ w)
        w = fit_cox_ridge(Zn_tr, Tt, Et, 0.025)
        _record("kcox_p2_nocnt", r, vi, Zn_tr @ w, Zn_va @ w, Zn_te @ w)

        Zq_tr, Zq_va, Zq_te = spectral_map(Xq_tr, Xq_va, Xq_te, "poly2", 1.0, 190)
        w = fit_aft_ridge(Zq_tr, Tt, Et, "logistic", 0.015, 99.0)
        _record("kaft_p2_qolv3", r, vi, Zq_tr @ w, Zq_va @ w, Zq_te @ w)

        Znrg_tr, Znrg_va, Znrg_te = spectral_map(Xnrg_tr, Xnrg_va, Xnrg_te, "poly2", 1.0, 190)
        w = fit_aft_ridge(Znrg_tr, Tt, Et, "logistic", 0.015, 99.0)
        _record("kaft_p2_nocnt_rg", r, vi, Znrg_tr @ w, Znrg_va @ w, Znrg_te @ w)

        Zr_tr, Zr_va, Zr_te = spectral_map(Xn_tr, Xn_va, Xn_te, "rbf", 0.30, 175)
        w = fit_aft_ridge(Zr_tr, Tt, Et, "logistic", 0.0025, 0.0)
        _record("kaft_rbf_nocnt_s0", r, vi, Zr_tr @ w, Zr_va @ w, Zr_te @ w)

        Zl_tr, Zl_va, Zl_te = spectral_map(Xt_tr, Xt_va, Xt_te, "laplacian", 0.45, 175)
        w = fit_aft_ridge(Zl_tr, Tt, Et, "logistic", 0.0025, 0.0)
        _record("kaft_lap_tnoecg_s0", r, vi, Zl_tr @ w, Zl_va @ w, Zl_te @ w)

        # Raw matrices for native-NaN tree models
        Rt_tr = feat_tr.iloc[ti][fs_tnoecg].to_numpy(float)
        Rt_va = feat_tr.iloc[vi][fs_tnoecg].to_numpy(float)
        Rt_te = feat_te[fs_tnoecg].to_numpy(float)
        Rr_tr = feat_tr.iloc[ti][fs_noecgv3].to_numpy(float)
        Rr_va = feat_tr.iloc[vi][fs_noecgv3].to_numpy(float)
        Rr_te = feat_te[fs_noecgv3].to_numpy(float)
        med_t = np.where(np.isfinite(np.nanmedian(Rt_tr, axis=0)), np.nanmedian(Rt_tr, axis=0), 0.0)
        It_tr = np.where(np.isfinite(Rt_tr), Rt_tr, med_t)
        It_va = np.where(np.isfinite(Rt_va), Rt_va, med_t)
        It_te = np.where(np.isfinite(Rt_te), Rt_te, med_t)

        # 4. CatBoost SurvivalAft (optimal l2=45-50)
        y_aft0 = np.column_stack([Tt, np.where(Et == 1, Tt, -1.0)])
        ts99 = np.maximum(Tt - 99.0, 1.0)
        y_aft99 = np.column_stack([ts99, np.where(Et == 1, ts99, -1.0)])

        for nm, dist, l2, sc, ya, (A, B, C) in [
            ("cb_aft_norm_t", "Normal", 45.0, 1.0, y_aft0, (Rt_tr, Rt_va, Rt_te)),
            ("cb_aft_logi_t", "Logistic", 50.0, 0.8, y_aft99, (Rt_tr, Rt_va, Rt_te)),
            ("cb_aft_norm_r", "Normal", 45.0, 1.0, y_aft0, (Rr_tr, Rr_va, Rr_te)),
        ]:
            cb = CatBoostRegressor(
                loss_function=f"SurvivalAft:dist={dist};scale={sc}",
                iterations=420, learning_rate=0.022, depth=3, l2_leaf_reg=l2,
                rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
                random_seed=SEED + fi, thread_count=4, verbose=0, allow_writing_files=False,
            )
            cb.fit(A, ya)
            _record(nm, r, vi, -cb.predict(A), -cb.predict(B), -cb.predict(C))

        # 5. IPCW Multi-Horizon CatBoost & ExtraTrees
        pt_cb, pv_cb, pe_cb = np.zeros(len(ti)), np.zeros(len(vi)), np.zeros(len(feat_te))
        pt_et, pv_et, pe_et = np.zeros(len(ti)), np.zeros(len(vi)), np.zeros(len(feat_te))
        for hi, h in enumerate(horizons_tr):
            sel = (Tt >= h) | ((Et == 1) & (Tt < h))
            yh = ((Et == 1) & (Tt < h))[sel].astype(int)
            wh = 1.0 / censor_km(Tt, Et, np.minimum(Tt[sel], h))
            mcb = CatBoostClassifier(
                iterations=220, depth=3, learning_rate=0.032, l2_leaf_reg=25.0,
                rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
                random_seed=SEED + fi * 10 + hi, thread_count=4, verbose=0, allow_writing_files=False,
            ).fit(Rt_tr[sel], yh, sample_weight=wh)
            pt_cb += mcb.predict_proba(Rt_tr)[:, 1] / len(horizons_tr)
            pv_cb += mcb.predict_proba(Rt_va)[:, 1] / len(horizons_tr)
            pe_cb += mcb.predict_proba(Rt_te)[:, 1] / len(horizons_tr)

            met = ExtraTreesClassifier(
                n_estimators=200, max_depth=6, min_samples_leaf=14, max_features=0.25,
                random_state=SEED + fi * 10 + hi, n_jobs=1,
            ).fit(It_tr[sel], yh, sample_weight=wh)
            pt_et += met.predict_proba(It_tr)[:, 1] / len(horizons_tr)
            pv_et += met.predict_proba(It_va)[:, 1] / len(horizons_tr)
            pe_et += met.predict_proba(It_te)[:, 1] / len(horizons_tr)
        _record("ipcw_cb_t", r, vi, pt_cb, pv_cb, pe_cb)
        _record("ipcw_et_t", r, vi, pt_et, pv_et, pe_et)

        # 6. Discrete-Time Hazard CatBoost (RMST risk)
        pieces, evs = [], []
        for lo, hi in zip(dt_edges[:-1], dt_edges[1:]):
            prog = (Et == 1) & (Tt > lo) & (Tt <= hi)
            ar = prog | (Tt > hi) | ((Tt == hi) & (Et == 0))
            pieces.append(np.column_stack([Rt_tr[ar], np.full(ar.sum(), float(hi))]))
            evs.append(prog[ar].astype(int))
        mdh = CatBoostClassifier(
            iterations=260, depth=3, learning_rate=0.04, l2_leaf_reg=25.0,
            rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
            random_seed=SEED + fi, thread_count=4, verbose=0, allow_writing_files=False,
        ).fit(np.vstack(pieces), np.concatenate(evs))

        def _rmst_risk(Xmat):
            if len(Xmat) == 0:
                return np.zeros(0, dtype=np.float64)
            grid = np.vstack([np.column_stack([Xmat, np.full(len(Xmat), float(hi))]) for hi in dt_edges[1:]])
            haz = mdh.predict_proba(grid)[:, 1].reshape(len(dt_edges) - 1, len(Xmat))
            return -np.average(np.cumprod(1.0 - haz, axis=0), axis=0, weights=dt_widths)

        _record("dthaz_cb_t", r, vi, _rmst_risk(Rt_tr), _rmst_risk(Rt_va), _rmst_risk(Rt_te))

        # 7. XGBoost Cox (depth 2 & depth 1) + ExtraTrees Martingale
        y_cox = np.where(Et == 1, Tt, -Tt)
        dtr = xgb.DMatrix(Rt_tr, label=y_cox)
        dva = xgb.DMatrix(Rt_va)
        dte = xgb.DMatrix(Rt_te)
        for nm, dep, l2, rds in [("xgb_cox_d2_t", 2, 15.0, 300), ("xgb_cox_d1_t", 1, 20.0, 400)]:
            bst = xgb.train({
                "objective": "survival:cox", "max_depth": dep, "min_child_weight": 12,
                "lambda": l2, "alpha": 0.5, "subsample": 0.75, "colsample_bytree": 0.30,
                "eta": 0.02, "tree_method": "hist", "nthread": 4, "seed": SEED + fi, "verbosity": 0,
            }, dtr, num_boost_round=rds)
            _record(nm, r, vi, bst.predict(dtr), bst.predict(dva), bst.predict(dte))

        ym = breslow_martingale(Tt, Et)
        etm = ExtraTreesRegressor(
            n_estimators=240, max_depth=7, min_samples_leaf=14, max_features=0.22,
            random_state=SEED + fi, n_jobs=1,
        ).fit(It_tr, ym)
        _record("et_mart_t", r, vi, etm.predict(It_tr), etm.predict(It_va), etm.predict(It_te))

        # 8. Compact Universal Oncology View (62 linear/kernel + 67 tree, ultra low domain-shift variance)
        Xc_tr, Xc_va, Xc_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_comp_lin, "std", 0.01)
        for nm, fn in [
            ("comp_aft_logi", lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 0.35, 99.0)),
            ("comp_aft_t3", lambda X: fit_aft_ridge(X, Tt, Et, "t3", 0.35, 99.0)),
            ("comp_cox", lambda X: fit_cox_ridge(X, Tt, Et, 0.85)),
        ]:
            wc = fn(Xc_tr)
            _record(nm, r, vi, Xc_tr @ wc, Xc_va @ wc, Xc_te @ wc)
        Zc_tr, Zc_va, Zc_te = spectral_map(Xc_tr, Xc_va, Xc_te, "poly2", 1.0, 180)
        wc = fit_aft_ridge(Zc_tr, Tt, Et, "logistic", 0.01, 99.0)
        _record("comp_kaft_p2", r, vi, Zc_tr @ wc, Zc_va @ wc, Zc_te @ wc)

        Rc_tr = feat_tr.iloc[ti][fs_comp_tr].to_numpy(float)
        Rc_va = feat_tr.iloc[vi][fs_comp_tr].to_numpy(float)
        Rc_te = feat_te[fs_comp_tr].to_numpy(float)
        cbc = CatBoostRegressor(
            loss_function="SurvivalAft:dist=Normal;scale=1.0",
            iterations=420, learning_rate=0.022, depth=3, l2_leaf_reg=35.0,
            rsm=0.45, subsample=0.75, bootstrap_type="Bernoulli",
            random_seed=SEED + fi + 500, thread_count=4, verbose=0, allow_writing_files=False,
        ).fit(Rc_tr, y_aft0)
        _record("comp_cb_aft", r, vi, -cbc.predict(Rc_tr), -cbc.predict(Rc_va), -cbc.predict(Rc_te))
        dtr_c = xgb.DMatrix(Rc_tr, label=y_cox)
        bst_c = xgb.train({
            "objective": "survival:cox", "max_depth": 2, "min_child_weight": 12,
            "lambda": 12.0, "alpha": 0.5, "subsample": 0.75, "colsample_bytree": 0.40,
            "eta": 0.02, "tree_method": "hist", "nthread": 4, "seed": SEED + fi + 500, "verbosity": 0,
        }, dtr_c, num_boost_round=320)
        _record("comp_xgb_cox", r, vi, bst_c.predict(dtr_c), bst_c.predict(xgb.DMatrix(Rc_va)), bst_c.predict(xgb.DMatrix(Rc_te)))

        if (fi + 1) % 5 == 0:
            print(f"  completed fold {fi + 1}/{n_folds_tot} ({time.time() - t_start:.1f}s)", flush=True)

    # Evaluate individual models
    ecog_first = feat_tr["ecog_first"].to_numpy()
    rct_mask = (
        (np.isnan(ecog_first) | (ecog_first <= 1.0))
        & (main_tr["RECSTATUS1"].isna() | (main_tr["RECSTATUS1"] == 0)).to_numpy()
        & (main_tr["RECSTATUS3"].isna() | (main_tr["RECSTATUS3"] == 1)).to_numpy()
        & (feat_tr["any_cns"].to_numpy() == 0)
        & (main_tr["AGEGROUP"] <= 4).to_numpy()
    )
    cmp_mask = (
        feat_tr["wt_last"].notna().to_numpy()
        & feat_tr["ecog_last"].notna().to_numpy()
        & feat_tr["ecg_hr_last"].notna().to_numpy()
        & feat_tr["qol_comp_risk"].notna().to_numpy()
    )

    oof_avg = {}
    print(f"\n=== {N_REPEATS}x{N_SPLITS}-fold CV Results ===", flush=True)
    for nm in model_names:
        avg = oof_reps[nm].mean(axis=0)
        oof_avg[nm] = avg
        ca = concordance_index(T, E, avg)
        cr = concordance_index(T[rct_mask], E[rct_mask], avg[rct_mask])
        cc = concordance_index(T[cmp_mask], E[cmp_mask], avg[cmp_mask])
        print(f"  {nm:20s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f}", flush=True)

    # Two-Head Weights (preset: lin_peak — peak CV + compact view + ECG/VS experts)
    w_reg = {
        "aft_logi_qolv3": 0.12, "aft_logi_nocnt": 0.08, "aft_logi_nocnt_rg": 0.04,
        "aft_t3_nocnt": 0.05, "aft_norm_nocnt": 0.02, "aft_rct_w": 0.06,
        "cox_nocnt": 0.02, "rank_nocnt": 0.03, "ipcw_lr_nocnt": 0.02,
        "kaft_p2_qolv3": 0.10, "kaft_p2_nocnt": 0.04, "kaft_p2_nocnt_rg": 0.02,
        "kaft_rbf_nocnt_s0": 0.02, "kcox_p2_nocnt": 0.02,
        "comp_aft_logi": 0.04, "comp_aft_t3": 0.03, "comp_kaft_p2": 0.03,
        "cb_aft_norm_t": 0.04, "cb_aft_norm_r": 0.02, "dthaz_cb_t": 0.03, "ipcw_cb_t": 0.02,
        "comp_cb_aft": 0.015, "comp_xgb_cox": 0.015,
        "exp_ecg_a50": 0.07, "exp_vs_a80": 0.05,
    }
    w_trial = {
        "aft_logi_nocnt": 0.09, "aft_logi_qolv3": 0.05, "aft_logi_nocnt_rg": 0.04,
        "aft_t3_nocnt": 0.05, "aft_rct_w": 0.08, "cox_nocnt": 0.03, "rank_nocnt": 0.03, "ipcw_lr_nocnt": 0.02,
        "kaft_p2_nocnt": 0.06, "kaft_p2_qolv3": 0.03, "kaft_rbf_nocnt_s0": 0.03, "kcox_p2_nocnt": 0.02,
        "comp_aft_logi": 0.05, "comp_aft_t3": 0.04, "comp_cox": 0.02, "comp_kaft_p2": 0.04,
        "cb_aft_norm_t": 0.06, "comp_cb_aft": 0.04, "dthaz_cb_t": 0.04,
        "ipcw_cb_t": 0.03, "comp_xgb_cox": 0.03,
        "exp_ecg_a50": 0.07, "exp_vs_a80": 0.05,
    }
    w_reg = {k: v / sum(w_reg.values()) for k, v in w_reg.items()}
    w_trial = {k: v / sum(w_trial.values()) for k, v in w_trial.items()}

    for hname, wd in [("REG_HEAD", w_reg), ("TRIAL_HEAD", w_trial)]:
        b = sum(w * to_rank01(oof_avg[nm]) for nm, w in wd.items())
        print(f"  {hname:20s} | all={concordance_index(T,E,b):.4f} rct={concordance_index(T[rct_mask],E[rct_mask],b[rct_mask]):.4f} cmp={concordance_index(T[cmp_mask],E[cmp_mask],b[cmp_mask]):.4f}", flush=True)

    # Blend test predictions WITHIN each STUDYTYPE stratum (percentile rank when n>=15, else train-standardized)
    st_arr = pd.to_numeric(main_te["STUDYTYPE"], errors="coerce").fillna(-1).to_numpy()
    final_pred = np.zeros(len(feat_te), dtype=np.float64)
    for st in np.unique(st_arr):
        mk = st_arr == st
        wd = w_trial if st == 1 else w_reg
        acc = np.zeros(mk.sum(), dtype=np.float64)
        if mk.sum() >= 15:
            for nm, w in wd.items():
                v_s = test_acc[nm][mk]
                rz = 0.5 * to_rank01(v_s) + 0.5 * (np.clip(to_zscore(v_s), -3.5, 3.5) / 3.0 + 0.5)
                acc += w * rz
        else:
            for nm, w in wd.items():
                acc += w * test_acc[nm][mk]
        final_pred[mk] = acc

    final_pred = np.where(np.isfinite(final_pred), final_pred, 0.5)
    out_path = os.environ.get("NBC_OUT", "submission.csv")
    sub = pd.DataFrame({"USUBJID": main_te["USUBJID"].values, "prediction": final_pred})
    assert len(sub) == len(main_te), "Row count mismatch"
    assert sub["USUBJID"].nunique() == len(sub), "Duplicate USUBJID"
    assert np.all(np.isfinite(sub["prediction"].values)), "Non-finite prediction"
    sub.to_csv(out_path, index=False)
    print(f"\nWrote {out_path} ({len(sub)} rows) in {time.time() - t_start:.1f}s", flush=True)
    print(sub.head(10).to_string(index=False), flush=True)

    oof_out = os.environ.get("NBC_OOF_OUT", "")
    if oof_out:
        np.savez(oof_out, **{k: v for k, v in oof_avg.items()})
        print(f"Saved OOFs to {oof_out}", flush=True)


if __name__ == "__main__":
    main()
