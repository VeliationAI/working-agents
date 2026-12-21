"""Novartis - Breast Cancer Progression Prediction | SUB8 (novartis-bc-v8-linear-trial-head)
Sub 7 registry head with a linear/kernel trial head. Sub 7 scored 0.69 publicly after a
tree-heavy STUDYTYPE=1 blend. The linear trial head scored 0.6658 on the Sub 7 5x6 OOF
versus 0.6601 for the tree-heavy trial head.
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
from scipy.stats import rankdata, norm, t as student_t
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, SplineTransformer
from sklearn.metrics.pairwise import rbf_kernel, laplacian_kernel, polynomial_kernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from catboost import CatBoostRegressor, CatBoostClassifier
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

PRESET_NAME = 'sub8'
N_SPLITS = 6
N_REPEATS = 5
SEED = 42
BLEND_MODE = 'rank_z'
W_REG = {
    "kaft_p2_r_rg": 0.14,
    "kaft_p2_r": 0.08,
    "kaft_p2_r_a0.01": 0.06,
    "kaft_p2_n": 0.1,
    "kaft_p2_n_cmpw": 0.08,
    "kaft_p2_n_rg": 0.06,
    "kaft_rbf_r": 0.04,
    "kcox_p2_n": 0.06,
    "kcox_p2_r": 0.04,
    "krank_p2_g0_n": 0.05,
    "krank_p2_g35_r_rg": 0.05,
    "aft_n_cmpw": 0.06,
    "aft_n_logi_a0.8": 0.05,
    "aft_n_t3_a0.6": 0.05,
    "aft_r_logi_a0.5": 0.04,
    "spline_aft_n": 0.04,
    "aft_enet_n": 0.03,
    "comp_kaft_p2": 0.05,
    "comp_aft_t3": 0.04,
    "exp_ecg_v4_a50": 0.05
}
W_TRIAL = {
    "kaft_p2_n": 0.12,
    "kaft_p2_n_cmpw": 0.10,
    "kaft_p2_n_heavy": 0.08,
    "kaft_p2_n_rg": 0.06,
    "kcox_p2_n": 0.08,
    "kcox_p2_r": 0.04,
    "krank_p2_g0_n": 0.06,
    "krank_p2_g35_r_rg": 0.05,
    "aft_n_cmpw": 0.07,
    "aft_n_logi_a1.4": 0.08,
    "aft_n_logi_a2.5": 0.06,
    "aft_n_logi_a0.8": 0.05,
    "cox_n_a2.0": 0.06,
    "spline_aft_n": 0.04,
    "aft_enet_n": 0.04,
    "comp_kaft_p2": 0.05,
    "comp_aft_t3": 0.04,
    "exp_ecg_v4_a50": 0.04
}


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

    sub[day_col] = pd.to_numeric(sub[day_col], errors="coerce")
    sub = sub.dropna(subset=[day_col]).groupby(["USUBJID", day_col], as_index=False)[val_col].mean()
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


def preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, scale="std", clip_q=0.01, seed=42, z_clip=8.0):
    """V5 domain-safe preprocessing: median-impute first, quantile-clip ONLY continuous cols (nunique > 5)
    so rare binary oncology risk factors (metaloc3, any_cns, er_neg, therapy_chemo) are never truncated."""
    X_tr = X_tr_df[cols].to_numpy(dtype=np.float64, copy=True)
    X_va = X_va_df[cols].to_numpy(dtype=np.float64, copy=True)
    X_te = X_te_df[cols].to_numpy(dtype=np.float64, copy=True)
    mtr, mva, mte = ~np.isfinite(X_tr), ~np.isfinite(X_va), ~np.isfinite(X_te)
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr = np.where(mtr, med, X_tr)
    X_va = np.where(mva, med, X_va)
    X_te = np.where(mte, med, X_te)
    if clip_q and clip_q > 0:
        for j in range(X_tr.shape[1]):
            if len(np.unique(X_tr[:, j])) > 5:
                lo, hi = np.quantile(X_tr[:, j], [clip_q, 1.0 - clip_q])
                X_tr[:, j] = np.clip(X_tr[:, j], lo, hi)
                X_va[:, j] = np.clip(X_va[:, j], lo, hi)
                X_te[:, j] = np.clip(X_te[:, j], lo, hi)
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
    X_tr = (X_tr - mu) / sd
    X_va = (X_va - mu) / sd
    X_te = (X_te - mu) / sd
    if z_clip is not None:
        X_tr = np.clip(X_tr, -z_clip, z_clip)
        X_va = np.clip(X_va, -z_clip, z_clip)
        X_te = np.clip(X_te, -z_clip, z_clip)
    return X_tr, X_va, X_te


def to_probit(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    r = (rankdata(x, method="average") - 0.5) / len(x)
    return norm.ppf(np.clip(r, 1e-4, 1.0 - 1e-4))


def fit_aft_enet(X, times, events, l1=0.004, l2=0.6, shift=99.0):
    """Log-Logistic AFT ElasticNet via split non-negative weights w = wp - wn."""
    y = np.log(np.maximum(times - shift, 1.0))
    e = events.astype(np.float64)
    n, p = X.shape

    def lg(params):
        wp, wn = params[:p], params[p:2 * p]
        w = wp - wn
        b, ls = params[2 * p], np.clip(params[2 * p + 1], -3.0, 3.0)
        s = np.exp(ls)
        z = np.clip((y - b + X @ w) / s, -25.0, 25.0)
        sp = np.logaddexp(0.0, z)
        sz = expit(z)
        loss = np.mean(e * (ls - z + 2.0 * sp) + (1.0 - e) * sp) + l1 * np.sum(wp + wn) + 0.5 * l2 * np.dot(w, w)
        dz = (e * (-1.0 + 2.0 * sz) + (1.0 - e) * sz) / (n * s)
        gw = X.T @ dz + l2 * w
        return loss, np.concatenate([gw + l1, -gw + l1, [-np.sum(dz), np.mean(e) - np.sum(dz * (y - b + X @ w))]])

    init = np.zeros(2 * p + 2)
    init[2 * p] = float(np.median(y))
    res = minimize(lg, init, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * (2 * p) + [(None, None), (-3.0, 3.0)], options={"maxiter": 180})
    return res.x[:p] - res.x[p:2 * p]


def fit_rank_gap_ridge(X, times, events, alpha=0.02, gap_alpha=0.35, sw=None, max_iter=65):
    """Pairwise survival ranking ridge with optional log-time gap weighting (gap**gap_alpha)."""
    n, p = X.shape
    ev_idx = np.where(events == 1)[0]
    cm = ((times[ev_idx, None] < times[None, :]) | ((times[ev_idx, None] == times[None, :]) & (events[None, :] == 0))).astype(np.float32)
    if gap_alpha and gap_alpha > 0.0:
        ts = np.maximum(times - 99.0, 1.0)
        cm *= (np.maximum(np.log(ts[None, :] / ts[ev_idx, None]), 1e-3) ** gap_alpha).astype(np.float32)
    if sw is not None:
        cm *= np.asarray(sw[ev_idx], dtype=np.float32)[:, None]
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


def _dedup_day(df, day_col, num_cols):
    if len(df) == 0:
        return df
    df = df.copy()
    df[day_col] = pd.to_numeric(df[day_col], errors="coerce")
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[day_col])
    if len(df) == 0:
        return df
    return df.groupby(["USUBJID", day_col], as_index=False)[num_cols].mean()


def add_v5_features(f, main_df, data_dir, split="train"):
    """Append the 5 strictly trial-safe, 10/10-verified V5 biological features + shared ECG extras."""
    f = f.copy()
    ids = main_df["USUBJID"].astype(str).values
    f.index = ids
    sub_dir = os.path.join(data_dir, split)

    # 1. Aggressive Luminal B-like biology: high grade (3-4) x PR-negative
    f["v4_grade_x_pr_neg"] = f["histgrad_high"].fillna(0.0).to_numpy(float) * f["pr_neg"].fillna(0.0).to_numpy(float)

    # 2. Prior tamoxifen/SERM (PTMEDNAM=4) 3-year recency
    pm = _safe_read_csv(os.path.join(sub_dir, "PriorMED.csv"), ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY"])
    pm["USUBJID"] = pm["USUBJID"].astype(str)
    pm = pm[pm["USUBJID"].isin(ids)].copy()
    f["v4_et_cls4_decay_3y"] = 0.0
    if len(pm) > 0:
        for c in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY"]:
            pm[c] = pd.to_numeric(pm[c], errors="coerce")
        pm["eff_end"] = np.where(pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].isna(), 0.0, pm["PTMEDENDDAY"])
        sc = pm[pm["PTMEDNAM"] == 4]
        if len(sc) > 0:
            le = sc.groupby("USUBJID")["eff_end"].max().reindex(ids).to_numpy(float)
            f["v4_et_cls4_decay_3y"] = np.where(np.isfinite(le), np.exp(-np.maximum(-le, 0.0) / 1095.0), 0.0)

    # 3 & 4. On-treatment weight % change (Day <=14 baseline -> Day >=45 late) & 30-day weight slope
    vs = _safe_read_csv(os.path.join(sub_dir, "VS.csv"), ["USUBJID", "VSTESTDAY", "WEIGHT"])
    vs["USUBJID"] = vs["USUBJID"].astype(str)
    vs = _dedup_day(vs[vs["USUBJID"].isin(ids)], "VSTESTDAY", ["WEIGHT"])
    f["v4_wt_ontx_pct"] = np.nan
    f["v4_wt_slope30"] = np.nan
    if len(vs) > 0:
        vs["WEIGHT"] = vs["WEIGHT"].clip(30, 200)
        vs = vs.dropna(subset=["WEIGHT"]).sort_values(["USUBJID", "VSTESTDAY"])
        if len(vs) > 0:
            sl = vs.groupby("USUBJID").apply(lambda x: _compute_slope(x["VSTESTDAY"].to_numpy(float), x["WEIGHT"].to_numpy(float)), include_groups=False)
            f["v4_wt_slope30"] = sl.reindex(ids).to_numpy(float)
            bsl_w = vs[vs["VSTESTDAY"] <= 14].copy()
            lat_w = vs[vs["VSTESTDAY"] >= 45].copy()
            if len(bsl_w) > 0 and len(lat_w) > 0:
                bsl_w["_d0"] = bsl_w["VSTESTDAY"].abs()
                wb = bsl_w.sort_values(["USUBJID", "_d0"]).groupby("USUBJID")["WEIGHT"].first().reindex(ids).to_numpy(float)
                wl = lat_w.groupby("USUBJID")["WEIGHT"].last().reindex(ids).to_numpy(float)
                f["v4_wt_ontx_pct"] = np.where(np.isfinite(wb) & (wb > 0) & np.isfinite(wl), (wl - wb) / wb, np.nan)

    # 5. Same-day deduped shared ECG RR interval mean + QTcF extras for exp_ecg_v4_a50 (NO QRS/PR!)
    ecg = _safe_read_csv(os.path.join(sub_dir, "ECG.csv"), ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"])
    ecg["USUBJID"] = ecg["USUBJID"].astype(str)
    ecg = _dedup_day(ecg[ecg["USUBJID"].isin(ids)], "ECGDAY", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"])
    for c in ["v4_ecg_rr_mean_dd", "v4_ecg_qtcf_mean_dd", "v4_qtcf_ge450", "v4_qtcf_delta_ontx", "v4_ecg_hr_delta_ontx", "v4_ecg_rr_delta_ontx"]:
        f[c] = np.nan
    if len(ecg) > 0:
        ecg["rr_c"] = ecg["RRINTERV"].where(ecg["RRINTERV"].between(300, 2000))
        ecg["qt_c"] = ecg["QTINTERV"].where(ecg["QTINTERV"].between(200, 650))
        ecg["qtcf_r"] = ecg["qt_c"] / ((ecg["rr_c"] / 1000.0) ** (1.0 / 3.0))
        ecg["qtcf_c"] = ecg["qtcf_r"].fillna(ecg["QTCFTIME"].where(ecg["QTCFTIME"].between(300, 600)))
        ecg["hr_c"] = ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"].between(30, 200)).fillna(60000.0 / ecg["rr_c"])
        f["v4_ecg_rr_mean_dd"] = ecg.groupby("USUBJID")["rr_c"].mean().reindex(ids).to_numpy(float)
        f["v4_ecg_qtcf_mean_dd"] = ecg.groupby("USUBJID")["qtcf_c"].mean().reindex(ids).to_numpy(float)
        qmx = ecg.groupby("USUBJID")["qtcf_c"].max().reindex(ids).to_numpy(float)
        f["v4_qtcf_ge450"] = np.where(np.isfinite(qmx), (qmx >= 450.0).astype(float), np.nan)
        bsl_e = ecg[ecg["ECGDAY"] <= 0]
        ontx_e = ecg[ecg["ECGDAY"] > 0]
        if len(bsl_e) > 0 and len(ontx_e) > 0:
            f["v4_qtcf_delta_ontx"] = ontx_e.groupby("USUBJID")["qtcf_c"].mean().reindex(ids).to_numpy(float) - bsl_e.groupby("USUBJID")["qtcf_c"].mean().reindex(ids).to_numpy(float)
            f["v4_ecg_hr_delta_ontx"] = ontx_e.groupby("USUBJID")["hr_c"].mean().reindex(ids).to_numpy(float) - bsl_e.groupby("USUBJID")["hr_c"].mean().reindex(ids).to_numpy(float)
            f["v4_ecg_rr_delta_ontx"] = ontx_e.groupby("USUBJID")["rr_c"].mean().reindex(ids).to_numpy(float) - bsl_e.groupby("USUBJID")["rr_c"].mean().reindex(ids).to_numpy(float)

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


def _apply_blend(pred_dict, wd, mode="zscore"):
    acc = None
    for nm, w in wd.items():
        v = np.asarray(pred_dict[nm], dtype=np.float64)
        if mode == "zscore":
            t = np.clip(to_zscore(v), -3.5, 3.5)
        elif mode == "rank01":
            t = to_rank01(v)
        elif mode == "probit":
            t = to_probit(v)
        elif mode == "rank_z":
            t = 0.5 * to_rank01(v) + 0.5 * (np.clip(to_zscore(v), -3.5, 3.5) / 3.0 + 0.5)
        else:
            t = v
        acc = (w * t) if acc is None else (acc + w * t)
    return acc



# ---- Exp 22 trajectory feature helpers (inlined for a standalone offline notebook) ----
def _v4_safe_read(path, cols):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df
    return pd.DataFrame(columns=cols)


def _v4_dedup_same_day(df, day_col, num_cols):
    """Collapse repeated same-day measurements by patient using mean (protects against triplicate RCT ECGs)."""
    if len(df) == 0:
        return df
    df = df.copy()
    df[day_col] = pd.to_numeric(df[day_col], errors="coerce")
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[day_col])
    if len(df) == 0:
        return df
    return df.groupby(["USUBJID", day_col], as_index=False)[num_cols].mean()


def _v4_slope30(days, vals):
    m = np.isfinite(days) & np.isfinite(vals)
    d, v = days[m], vals[m]
    if len(d) < 2 or (d.max() - d.min()) < 7.0:
        return np.nan
    dm = d - d.mean()
    den = float(np.dot(dm, dm))
    return float(np.dot(dm, v - v.mean()) / den) * 30.0 if den > 1e-8 else np.nan


def _v4_twa_ecog(days, vals):
    """Trapezoidal time-weighted average ECOG between first and last observed day."""
    m = np.isfinite(days) & np.isfinite(vals)
    d, v = days[m], vals[m]
    if len(d) == 0:
        return np.nan
    if len(d) == 1 or (d.max() - d.min()) < 1e-6:
        return float(v[0])
    order = np.argsort(d)
    d, v = d[order], v[order]
    return float(np.trapezoid(v, d) / (d[-1] - d[0]))


def _v4_nanmean(arrs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(np.column_stack(arrs), axis=1)


def add_v4_features(f_in, main_df, data_dir, split="train"):
    """Append V4 trial-safe clinical & longitudinal features to existing V3 feature frame."""
    f = f_in.copy()
    ids = main_df["USUBJID"].astype(str).values
    f.index = ids
    m = main_df.copy()
    m["USUBJID"] = m["USUBJID"].astype(str)
    m = m.set_index("USUBJID").loc[ids]
    sub_dir = os.path.join(data_dir, split)

    stage_init = pd.to_numeric(m["STAGEINIT"], errors="coerce").astype(float)
    stage_day = pd.to_numeric(m["STAGEINITDAY"], errors="coerce").astype(float)
    dfi_days = np.maximum(-stage_day.to_numpy(float), 0.0)
    has_sd = stage_day.notna().to_numpy()
    rec_flag = (stage_init < 8).fillna(False).to_numpy(float)

    new = {}
    new["v4_log_dfi"] = np.where(has_sd, np.log1p(dfi_days / 365.25), np.nan)
    new["v4_rec_log_dfi"] = np.where(has_sd, rec_flag * np.log1p(dfi_days / 365.25), np.nan)

    # Monotone AE action on ribociclib
    ae = pd.to_numeric(m["AEACNRIB"], errors="coerce").fillna(0.0).clip(0.0, 2.0).to_numpy(float)
    new["v4_ae_ordinal"] = ae

    # 1. PriorMED timeline ratios & complete classes
    pm = _v4_safe_read(
        os.path.join(sub_dir, "PriorMED.csv"),
        ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
    )
    pm["USUBJID"] = pm["USUBJID"].astype(str)
    pm = pm[pm["USUBJID"].isin(ids)].copy()
    for c in [
        "v4_pm_nclass", "v4_pm_max_dur_log", "v4_pm_tot_dur_log",
        "v4_pm_last_start_over_dx", "v4_pm_last_end_over_dx", "v4_pm_dur_over_dx",
        "v4_pm_dx_to_start_log", "v4_pm_set_adj", "v4_pm_resp_cr",
        "v4_pm_rec_start_365", "v4_pm_rec_start_730", "v4_pm_rec_start_1825",
        "v4_et_cls1_decay_3y", "v4_et_cls4_decay_3y", "v4_et_tot_dur_over_dx",
        "v4_ch_dur_log", "v4_ch_to_et_gap_log", "v4_et_before_ch",
    ]:
        new[c] = np.zeros(len(ids), dtype=float)
    new["v4_pm_resp_best"] = np.full(len(ids), np.nan, dtype=float)
    pm_rec_2y = np.zeros(len(ids), dtype=float)

    if len(pm) > 0:
        for c in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
            pm[c] = pd.to_numeric(pm[c], errors="coerce")
        pm["dur"] = (pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"]).clip(lower=0)
        pm["ongoing"] = (pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].isna()).astype(float)
        pm["eff_end"] = np.where(pm["ongoing"] == 1, 0.0, pm["PTMEDENDDAY"])
        gp = pm.groupby("USUBJID")

        ncls = gp["PTMEDNAM"].nunique().reindex(ids, fill_value=0).to_numpy(float)
        new["v4_pm_nclass"] = ncls
        max_dur = gp["dur"].max().reindex(ids, fill_value=0.0).fillna(0.0).to_numpy(float)
        tot_dur = gp["dur"].sum().reindex(ids, fill_value=0.0).fillna(0.0).to_numpy(float)
        new["v4_pm_max_dur_log"] = np.log1p(max_dur / 365.25)
        new["v4_pm_tot_dur_log"] = np.log1p(tot_dur / 365.25)

        first_st = gp["PTMEDSTARTDAY"].min().reindex(ids).to_numpy(float)
        last_st = gp["PTMEDSTARTDAY"].max().reindex(ids).to_numpy(float)
        last_en = gp["eff_end"].max().reindex(ids).to_numpy(float)
        dx_denom = np.maximum(dfi_days, 30.0)
        new["v4_pm_last_start_over_dx"] = np.where(np.isfinite(last_st) & has_sd, np.clip(np.maximum(-last_st, 0.0) / dx_denom, 0.0, 2.0), 0.0)
        new["v4_pm_last_end_over_dx"] = np.where(np.isfinite(last_en) & has_sd, np.clip(np.maximum(-last_en, 0.0) / dx_denom, 0.0, 2.0), 0.0)
        new["v4_pm_dur_over_dx"] = np.where(has_sd & (tot_dur > 0), np.clip(tot_dur / dx_denom, 0.0, 2.0), 0.0)
        sd_arr = stage_day.to_numpy(float)
        new["v4_pm_dx_to_start_log"] = np.where(np.isfinite(first_st) & has_sd, np.log1p(np.maximum(first_st - sd_arr, 0.0) / 30.0), 0.0)

        new["v4_pm_set_adj"] = (pm[pm["PTMEDSET"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).to_numpy(float)
        new["v4_pm_resp_cr"] = (pm[pm["PTMEDBRESP"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).to_numpy(float)
        # Best response: 1=CR, 2=PR, 3=SD, 4=PD -> min is best
        rb = gp["PTMEDBRESP"].min().reindex(ids).to_numpy(float)
        new["v4_pm_resp_best"] = np.where((rb >= 1) & (rb <= 4), rb, np.nan)

        st_ago = np.maximum(-last_st, 0.0)
        en_ago = np.maximum(-last_en, 0.0)
        for tau in (365.0, 730.0, 1825.0):
            new[f"v4_pm_rec_start_{int(tau)}"] = np.where(np.isfinite(last_st), np.exp(-st_ago / tau), 0.0)
        pm_rec_2y = np.where(np.isfinite(last_en), np.exp(-en_ago / 730.0), 0.0)

        for cls in (1, 4):
            sc = pm[pm["PTMEDNAM"] == cls]
            if len(sc) > 0:
                le = sc.groupby("USUBJID")["eff_end"].max().reindex(ids).to_numpy(float)
                new[f"v4_et_cls{cls}_decay_3y"] = np.where(np.isfinite(le), np.exp(-np.maximum(-le, 0.0) / 1095.0), 0.0)

        pm_et = pm[pm["PTMEDNAM"].isin([1, 2, 3, 4])]
        pm_ch = pm[pm["PTMEDNAM"] == 5]
        if len(pm_et) > 0:
            et_dur = pm_et.groupby("USUBJID")["dur"].sum().reindex(ids, fill_value=0.0).fillna(0.0).to_numpy(float)
            new["v4_et_tot_dur_over_dx"] = np.where(has_sd & (et_dur > 0), np.clip(et_dur / dx_denom, 0.0, 2.0), 0.0)
        if len(pm_ch) > 0:
            ch_dur = pm_ch.groupby("USUBJID")["dur"].sum().reindex(ids, fill_value=0.0).fillna(0.0).to_numpy(float)
            new["v4_ch_dur_log"] = np.log1p(ch_dur / 30.0)
        if len(pm_et) > 0 and len(pm_ch) > 0:
            ch_en = pm_ch.groupby("USUBJID")["eff_end"].max().reindex(ids).to_numpy(float)
            et_st = pm_et.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids).to_numpy(float)
            ch_st = pm_ch.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids).to_numpy(float)
            new["v4_ch_to_et_gap_log"] = np.where(np.isfinite(ch_en) & np.isfinite(et_st) & (et_st >= ch_en), np.log1p((et_st - ch_en) / 30.0), 0.0)
            new["v4_et_before_ch"] = (np.isfinite(ch_st) & np.isfinite(et_st) & (et_st < ch_st)).astype(float)

    # 2. PriorRAD & PriorSUR completeness
    pr = _v4_safe_read(os.path.join(sub_dir, "PriorRAD.csv"), ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"])
    pr["USUBJID"] = pr["USUBJID"].astype(str)
    pr = pr[pr["USUBJID"].isin(ids)].copy()
    for c in ["v4_pr_loc6", "v4_pr_n", "v4_pr_dur_log", "v4_pr_rec_start_730", "v4_pr_rec_end_730"]:
        new[c] = np.zeros(len(ids), dtype=float)
    pr_rec_2y = np.zeros(len(ids), dtype=float)
    if len(pr) > 0:
        for c in ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]:
            pr[c] = pd.to_numeric(pr[c], errors="coerce")
        pr["dur"] = (pr["RADIOENDDAY"] - pr["RADIOSTARTDAY"]).clip(lower=0)
        new["v4_pr_loc6"] = (pr[pr["RADIOLOC"] == 6].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).to_numpy(float)
        new["v4_pr_n"] = np.log1p(pr.groupby("USUBJID").size().reindex(ids, fill_value=0).to_numpy(float))
        new["v4_pr_dur_log"] = np.log1p(pr.groupby("USUBJID")["dur"].sum().reindex(ids, fill_value=0.0).fillna(0.0).to_numpy(float) / 30.0)
        rs = pr.groupby("USUBJID")["RADIOSTARTDAY"].max().reindex(ids).to_numpy(float)
        re_ = pr.groupby("USUBJID")["RADIOENDDAY"].max().reindex(ids).to_numpy(float)
        new["v4_pr_rec_start_730"] = np.where(np.isfinite(rs), np.exp(-np.maximum(-rs, 0.0) / 730.0), 0.0)
        pr_rec_2y = np.where(np.isfinite(re_), np.exp(-np.maximum(-re_, 0.0) / 730.0), 0.0)
        new["v4_pr_rec_end_730"] = pr_rec_2y

    ps = _v4_safe_read(os.path.join(sub_dir, "PriorSUR.csv"), ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"])
    ps["USUBJID"] = ps["USUBJID"].astype(str)
    ps = ps[ps["USUBJID"].isin(ids)].copy()
    new["v4_ps_n"] = np.zeros(len(ids), dtype=float)
    new["v4_ps_resid_no"] = np.zeros(len(ids), dtype=float)
    ps_rec_2y = np.zeros(len(ids), dtype=float)
    if len(ps) > 0:
        for c in ["SURGERYDAY", "SURGERYRESIDIS"]:
            ps[c] = pd.to_numeric(ps[c], errors="coerce")
        new["v4_ps_n"] = np.log1p(ps.groupby("USUBJID").size().reindex(ids, fill_value=0).to_numpy(float))
        new["v4_ps_resid_no"] = (ps[ps["SURGERYRESIDIS"] == 0].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).to_numpy(float)
        ls = ps.groupby("USUBJID")["SURGERYDAY"].max().reindex(ids).to_numpy(float)
        ps_rec_2y = np.where(np.isfinite(ls), np.exp(-np.maximum(-ls, 0.0) / 730.0), 0.0)

    rec_stack = np.column_stack([pm_rec_2y, pr_rec_2y, ps_rec_2y])
    new["v4_prior_max_recency"] = rec_stack.max(axis=1)
    new["v4_prior_mean_recency"] = rec_stack.mean(axis=1)
    prior_any = (f["pm_has"].to_numpy(float) + f["pr_has"].to_numpy(float) + f["ps_has"].to_numpy(float) > 0).astype(float)
    new["v4_prior_any_x_rec"] = prior_any * rec_flag

    # 3. Same-day deduped ECOG trajectories
    ecog = _v4_safe_read(os.path.join(sub_dir, "ECOG.csv"), ["USUBJID", "ECOGDAY", "ECOG"])
    ecog["USUBJID"] = ecog["USUBJID"].astype(str)
    ecog = ecog[ecog["USUBJID"].isin(ids)].copy()
    ecog = _v4_dedup_same_day(ecog, "ECOGDAY", ["ECOG"])
    for c in ["v4_ecog_slope30", "v4_ecog_std", "v4_ecog_twa", "v4_ecog_recovered"]:
        new[c] = np.full(len(ids), np.nan, dtype=float)
    if len(ecog) > 0:
        ecog["ECOG"] = ecog["ECOG"].clip(0, 4)
        ecog["ECOGDAY"] = ecog["ECOGDAY"].clip(-365, 99)
        ecog = ecog.sort_values(["USUBJID", "ECOGDAY"])
        sl = ecog.groupby("USUBJID").apply(lambda x: _v4_slope30(x["ECOGDAY"].to_numpy(float), x["ECOG"].to_numpy(float)), include_groups=False)
        twa = ecog.groupby("USUBJID").apply(lambda x: _v4_twa_ecog(x["ECOGDAY"].to_numpy(float), x["ECOG"].to_numpy(float)), include_groups=False)
        sd_e = ecog.groupby("USUBJID")["ECOG"].std()
        mx_e = ecog.groupby("USUBJID")["ECOG"].max()
        ls_e = ecog.groupby("USUBJID")["ECOG"].last()
        new["v4_ecog_slope30"] = sl.reindex(ids).to_numpy(float)
        new["v4_ecog_twa"] = twa.reindex(ids).to_numpy(float)
        new["v4_ecog_std"] = sd_e.reindex(ids).to_numpy(float)
        new["v4_ecog_recovered"] = ((mx_e - ls_e) > 0.25).reindex(ids).astype(float).where(mx_e.reindex(ids).notna()).to_numpy(float)

    # 4. Same-day deduped VS trajectories (slopes, nadir/peak, on-tx weight %)
    vs = _v4_safe_read(os.path.join(sub_dir, "VS.csv"), ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
    vs["USUBJID"] = vs["USUBJID"].astype(str)
    vs = vs[vs["USUBJID"].isin(ids)].copy()
    vs = _v4_dedup_same_day(vs, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
    for c in [
        "v4_wt_slope30", "v4_hr_slope30", "v4_sbp_slope30", "v4_pp_slope30",
        "v4_wt_ontx_pct", "v4_hr_nadir_peak", "v4_wt_nadir_peak", "v4_fused_hr_mean",
    ]:
        new[c] = np.full(len(ids), np.nan, dtype=float)
    if len(vs) > 0:
        vs["HRTRATE"] = vs["HRTRATE"].clip(35, 180)
        vs["SYSBP"] = vs["SYSBP"].clip(70, 240)
        vs["DIABP"] = vs["DIABP"].clip(35, 145)
        vs["WEIGHT"] = vs["WEIGHT"].clip(30, 200)
        vs["PP"] = (vs["SYSBP"] - vs["DIABP"]).clip(10, 140)
        vs = vs.sort_values(["USUBJID", "VSTESTDAY"])
        for col, tag in [("WEIGHT", "wt"), ("HRTRATE", "hr"), ("SYSBP", "sbp"), ("PP", "pp")]:
            sv = vs.dropna(subset=[col])
            if len(sv) > 0:
                sl = sv.groupby("USUBJID").apply(lambda x: _v4_slope30(x["VSTESTDAY"].to_numpy(float), x[col].to_numpy(float)), include_groups=False)
                new[f"v4_{tag}_v4_slope30"] = sl.reindex(ids).to_numpy(float)
        # Weight on-tx pct change
        bsl_w = vs[(vs["VSTESTDAY"] <= 14) & vs["WEIGHT"].notna()].copy()
        lat_w = vs[(vs["VSTESTDAY"] >= 45) & vs["WEIGHT"].notna()].copy()
        if len(bsl_w) > 0 and len(lat_w) > 0:
            bsl_w["_d0"] = bsl_w["VSTESTDAY"].abs()
            wb = bsl_w.sort_values(["USUBJID", "_d0"]).groupby("USUBJID")["WEIGHT"].first().reindex(ids).to_numpy(float)
            wl = lat_w.groupby("USUBJID")["WEIGHT"].last().reindex(ids).to_numpy(float)
            new["v4_wt_ontx_pct"] = np.where(np.isfinite(wb) & (wb > 0) & np.isfinite(wl), (wl - wb) / wb, np.nan)
        hr_min = vs.groupby("USUBJID")["HRTRATE"].min().reindex(ids).to_numpy(float)
        hr_max = vs.groupby("USUBJID")["HRTRATE"].max().reindex(ids).to_numpy(float)
        new["v4_hr_nadir_peak"] = np.where(np.isfinite(hr_max) & (hr_max > 0), hr_min / hr_max, np.nan)
        wt_min = vs.groupby("USUBJID")["WEIGHT"].min().reindex(ids).to_numpy(float)
        wt_max = vs.groupby("USUBJID")["WEIGHT"].max().reindex(ids).to_numpy(float)
        new["v4_wt_nadir_peak"] = np.where(np.isfinite(wt_max) & (wt_max > 0), wt_min / wt_max, np.nan)

    # 5. Same-day deduped ECG (shared only — NO QRSINTERV/PRINTERV!)
    ecg = _v4_safe_read(os.path.join(sub_dir, "ECG.csv"), ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT"])
    ecg["USUBJID"] = ecg["USUBJID"].astype(str)
    ecg = ecg[ecg["USUBJID"].isin(ids)].copy()
    ecg = _v4_dedup_same_day(ecg, "ECGDAY", ["QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT"])
    for c in [
        "v4_qtcf_ge450", "v4_qtcf_delta_ontx", "v4_qtcf_prolong_30",
        "v4_ecg_hr_delta_ontx", "v4_ecg_rr_delta_ontx", "v4_ecg_qtcat_gt1",
        "v4_ecg_qtcf_slope30", "v4_ecg_rr_mean_dd", "v4_ecg_qtcf_mean_dd",
    ]:
        new[c] = np.full(len(ids), np.nan, dtype=float)
    ecg_hr_mean = np.full(len(ids), np.nan, dtype=float)
    if len(ecg) > 0:
        ecg["rr_c"] = ecg["RRINTERV"].where(ecg["RRINTERV"].between(300, 2000))
        ecg["qt_c"] = ecg["QTINTERV"].where(ecg["QTINTERV"].between(200, 650))
        ecg["qtcf_r"] = ecg["qt_c"] / ((ecg["rr_c"] / 1000.0) ** (1.0 / 3.0))
        ecg["qtcf_c"] = ecg["qtcf_r"].fillna(ecg["QTCFTIME"].where(ecg["QTCFTIME"].between(300, 600)))
        ecg["hr_c"] = ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"].between(30, 200)).fillna(60000.0 / ecg["rr_c"])
        ecg = ecg.sort_values(["USUBJID", "ECGDAY"])

        qmx = ecg.groupby("USUBJID")["qtcf_c"].max().reindex(ids).to_numpy(float)
        new["v4_qtcf_ge450"] = np.where(np.isfinite(qmx), (qmx >= 450.0).astype(float), np.nan)
        new["v4_ecg_rr_mean_dd"] = ecg.groupby("USUBJID")["rr_c"].mean().reindex(ids).to_numpy(float)
        new["v4_ecg_qtcf_mean_dd"] = ecg.groupby("USUBJID")["qtcf_c"].mean().reindex(ids).to_numpy(float)
        ecg_hr_mean = ecg.groupby("USUBJID")["hr_c"].mean().reindex(ids).to_numpy(float)

        qcat = ecg.groupby("USUBJID")["QTINTERCAT"].max().reindex(ids).to_numpy(float)
        new["v4_ecg_qtcat_gt1"] = np.where(np.isfinite(qcat), (qcat >= 2.0).astype(float), np.nan)

        bsl_e = ecg[ecg["ECGDAY"] <= 0]
        ontx_e = ecg[ecg["ECGDAY"] > 0]
        if len(bsl_e) > 0 and len(ontx_e) > 0:
            dq = ontx_e.groupby("USUBJID")["qtcf_c"].mean().reindex(ids).to_numpy(float) - bsl_e.groupby("USUBJID")["qtcf_c"].mean().reindex(ids).to_numpy(float)
            new["v4_qtcf_delta_ontx"] = dq
            new["v4_qtcf_prolong_30"] = np.where(np.isfinite(dq), (dq >= 30.0).astype(float), np.nan)
            new["v4_ecg_hr_delta_ontx"] = ontx_e.groupby("USUBJID")["hr_c"].mean().reindex(ids).to_numpy(float) - bsl_e.groupby("USUBJID")["hr_c"].mean().reindex(ids).to_numpy(float)
            new["v4_ecg_rr_delta_ontx"] = ontx_e.groupby("USUBJID")["rr_c"].mean().reindex(ids).to_numpy(float) - bsl_e.groupby("USUBJID")["rr_c"].mean().reindex(ids).to_numpy(float)

        sq = ecg.dropna(subset=["qtcf_c"])
        if len(sq) > 0:
            new["v4_ecg_qtcf_slope30"] = sq.groupby("USUBJID").apply(lambda x: _v4_slope30(x["ECGDAY"].to_numpy(float), x["qtcf_c"].to_numpy(float)), include_groups=False).reindex(ids).to_numpy(float)

    new["v4_fused_hr_mean"] = _v4_nanmean([f["hr_mean"].to_numpy(float), ecg_hr_mean])

    # 6. Same-day deduped QoL (individual SCORE1..5 mean/last + delta)
    qs1 = _v4_safe_read(os.path.join(sub_dir, "QS1.csv"), ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"])
    qs1["USUBJID"] = qs1["USUBJID"].astype(str)
    qs1 = _v4_dedup_same_day(qs1[qs1["USUBJID"].isin(ids)], "QSDAY", ["SCORE1", "SCORE2", "SCORE3"])
    qs2 = _v4_safe_read(os.path.join(sub_dir, "QS2.csv"), ["USUBJID", "QSDAY", "SCORE4", "SCORE5"])
    qs2["USUBJID"] = qs2["USUBJID"].astype(str)
    qs2 = _v4_dedup_same_day(qs2[qs2["USUBJID"].isin(ids)], "QSDAY", ["SCORE4", "SCORE5"])
    for c in ["SCORE1", "SCORE2", "SCORE3"]:
        cl = c.lower()
        new[f"v4_{cl}_mean"] = np.full(len(ids), np.nan)
        new[f"v4_{cl}_last"] = np.full(len(ids), np.nan)
        if len(qs1) > 0:
            s = qs1.dropna(subset=[c]).sort_values(["USUBJID", "QSDAY"])
            if len(s) > 0:
                new[f"v4_{cl}_mean"] = s.groupby("USUBJID")[c].mean().clip(0, 100).reindex(ids).to_numpy(float)
                new[f"v4_{cl}_last"] = s.groupby("USUBJID")[c].last().clip(0, 100).reindex(ids).to_numpy(float)
    for c in ["SCORE4", "SCORE5"]:
        cl = c.lower()
        new[f"v4_{cl}_mean"] = np.full(len(ids), np.nan)
        new[f"v4_{cl}_last"] = np.full(len(ids), np.nan)
        if len(qs2) > 0:
            s = qs2.dropna(subset=[c]).sort_values(["USUBJID", "QSDAY"])
            if len(s) > 0:
                new[f"v4_{cl}_mean"] = s.groupby("USUBJID")[c].mean().clip(0, 100).reindex(ids).to_numpy(float)
                new[f"v4_{cl}_last"] = s.groupby("USUBJID")[c].last().clip(0, 100).reindex(ids).to_numpy(float)

    # 7. High-signal domain-invariant interactions
    liv = f["metaloc4"].to_numpy(float)
    hg_hi = f["histgrad_high"].fillna(0.0).to_numpy(float)
    pr_neg = f["pr_neg"].fillna(0.0).to_numpy(float)
    ecog_l = f["ecog_last"].fillna(0.5).to_numpy(float)
    shock = f["pooled_shock_last"].to_numpy(float)
    new["v4_liver_x_pm_rec"] = liv * pm_rec_2y
    new["v4_liver_x_young"] = liv * f["age_young"].to_numpy(float)
    new["v4_grade_x_pr_neg"] = hg_hi * pr_neg
    new["v4_grade_x_pm_rec"] = hg_hi * pm_rec_2y
    new["v4_fulv_x_pm_rec"] = f["therapy_fulv"].to_numpy(float) * pm_rec_2y
    new["v4_ecog_x_shock"] = np.where(np.isfinite(shock), ecog_l * shock, np.nan)
    new["v4_pp_over_age"] = f["pp_mean"].to_numpy(float) / np.maximum(f["age_cap4"].fillna(3.0).to_numpy(float), 1.0)
    new["v4_bone_only_x_denovo"] = f["bone_only"].to_numpy(float) * f["is_denovo"].fillna(0.0).to_numpy(float)
    new["v4_ae_x_ecog"] = ae * ecog_l

    new_df = pd.DataFrame(new, index=ids)
    out = pd.concat([f, new_df], axis=1).replace([np.inf, -np.inf], np.nan)
    return out


def _e22_safe_read(path, cols):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df
    return pd.DataFrame(columns=cols)


def _e22_dedup_median(df, day_col, num_cols):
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


def _e22_bsl_late(df, day_col, val_col, ids, bsl_max=14.0, late_min=45.0):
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
    ecg = _e22_safe_read(os.path.join(sub_dir, "ECG.csv"), ["USUBJID", "ECGDAY", "QTCFTIME", "RRINTERV", "EGHEARTRAT"])
    ecg["USUBJID"] = ecg["USUBJID"].astype(str)
    ecg = ecg[ecg["USUBJID"].isin(ids)].copy()
    for c in ["ECGDAY", "QTCFTIME", "RRINTERV", "EGHEARTRAT"]:
        ecg[c] = pd.to_numeric(ecg[c], errors="coerce")

    ecg_clip = ecg.copy()
    ecg_clip["QTCFTIME"] = ecg_clip["QTCFTIME"].clip(300, 600)
    ecg_clip["RRINTERV"] = ecg_clip["RRINTERV"].clip(300, 1500)
    ecg_clip["EGHEARTRAT"] = ecg_clip["EGHEARTRAT"].clip(35, 160)
    ecg_clip_dd = _e22_dedup_median(ecg_clip, "ECGDAY", ["QTCFTIME", "RRINTERV", "EGHEARTRAT"])

    ecg_mask = ecg.copy()
    ecg_mask["RRINTERV"] = ecg_mask["RRINTERV"].where(ecg_mask["RRINTERV"].between(300, 1500))
    ecg_mask["QTCFTIME"] = ecg_mask["QTCFTIME"].where(ecg_mask["QTCFTIME"].between(300, 600))
    ecg_mask_dd = _e22_dedup_median(ecg_mask, "ECGDAY", ["QTCFTIME", "RRINTERV"])

    ecg_rr_mean_clean = ecg_clip_dd.groupby("USUBJID")["RRINTERV"].mean().reindex(ids).to_numpy(float) if len(ecg_clip_dd) else np.full(len(ids), np.nan)
    ecg_hr_mean_clean = ecg_clip_dd.groupby("USUBJID")["EGHEARTRAT"].mean().reindex(ids).to_numpy(float) if len(ecg_clip_dd) else np.full(len(ids), np.nan)
    ecg_qtcf_mean_clean = ecg_clip_dd.groupby("USUBJID")["QTCFTIME"].mean().reindex(ids).to_numpy(float) if len(ecg_clip_dd) else np.full(len(ids), np.nan)
    ecg_rr_mean_mask = ecg_mask_dd.groupby("USUBJID")["RRINTERV"].mean().reindex(ids).to_numpy(float) if len(ecg_mask_dd) else np.full(len(ids), np.nan)

    qt_b, qt_l = _e22_bsl_late(ecg_clip_dd, "ECGDAY", "QTCFTIME", ids)
    hr_b, hr_l = _e22_bsl_late(ecg_clip_dd, "ECGDAY", "EGHEARTRAT", ids)
    rr_b, rr_l = _e22_bsl_late(ecg_clip_dd, "ECGDAY", "RRINTERV", ids)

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
    pm = _e22_safe_read(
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

    pr = _e22_safe_read(os.path.join(sub_dir, "PriorRAD.csv"), ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY"])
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
    qs1 = _e22_safe_read(os.path.join(sub_dir, "QS1.csv"), ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"])
    qs1["USUBJID"] = qs1["USUBJID"].astype(str)
    qs1 = _e22_dedup_median(qs1[qs1["USUBJID"].isin(ids)], "QSDAY", ["SCORE1", "SCORE2", "SCORE3"])
    for c in ["SCORE1", "SCORE2", "SCORE3"]:
        if len(qs1) > 0:
            qs1[c] = qs1[c].clip(0, 100)
        b, l = _e22_bsl_late(qs1, "QSDAY", c, ids)
        cl = c.lower()
        cands[f"e22_qs_{cl}_chg"] = l - b
        cands[f"e22_qs_{cl}_late"] = l

    qs2 = _e22_safe_read(os.path.join(sub_dir, "QS2.csv"), ["USUBJID", "QSDAY", "SCORE4", "SCORE5"])
    qs2["USUBJID"] = qs2["USUBJID"].astype(str)
    qs2 = _e22_dedup_median(qs2[qs2["USUBJID"].isin(ids)], "QSDAY", ["SCORE4", "SCORE5"])
    for c in ["SCORE4", "SCORE5"]:
        if len(qs2) > 0:
            qs2[c] = qs2[c].clip(0, 100)
        b, l = _e22_bsl_late(qs2, "QSDAY", c, ids)
        cl = c.lower()
        cands[f"e22_qs_{cl}_chg"] = l - b
        cands[f"e22_qs_{cl}_late"] = l

    # ECOG
    ecog_max = f["ecog_max"].to_numpy(float)
    cands["e22_ecog_ge2_any"] = np.where(np.isfinite(ecog_max), (ecog_max >= 2.0).astype(float), np.nan)
    cands["e22_ecog_slope30"] = f["v4_ecog_slope30"].to_numpy(float)  # from V4, not in fs_v5_n
    cands["e22_ecog_twa"] = f["v4_ecog_twa"].to_numpy(float)  # from V4, not in fs_v5_n

    # VS (clip before same-day median dedup)
    vs = _e22_safe_read(os.path.join(sub_dir, "VS.csv"), ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
    vs["USUBJID"] = vs["USUBJID"].astype(str)
    vs = vs[vs["USUBJID"].isin(ids)].copy()
    for c, lo, hi in [("HRTRATE", 35, 160), ("SYSBP", 70, 240), ("DIABP", 35, 145), ("WEIGHT", 30, 200), ("HEIGHT", 120, 215)]:
        vs[c] = pd.to_numeric(vs[c], errors="coerce").clip(lo, hi)
    vs_dd = _e22_dedup_median(vs, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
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
        vh_b, vh_l = _e22_bsl_late(vs_dd, "VSTESTDAY", "HRTRATE", ids)
        cands["e22_vs_hr_delta_late_bsl"] = vh_l - vh_b
        vw_b, _ = _e22_bsl_late(vs_dd, "VSTESTDAY", "WEIGHT", ids)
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


def main():
    t_start = time.time()
    data_dir = find_data_dir()
    print(f"Preset: {PRESET_NAME} | CV: {N_REPEATS}x{N_SPLITS} | Blend: {BLEND_MODE} | Data: {data_dir}", flush=True)
    feat_tr, main_tr = build_features(data_dir, "train")
    feat_te, main_te = build_features(data_dir, "test")
    feat_tr = add_v3_features(feat_tr, main_tr, data_dir, "train")
    feat_te = add_v3_features(feat_te, main_te, data_dir, "test")
    feat_tr = add_v5_features(feat_tr, main_tr, data_dir, "train")
    feat_te = add_v5_features(feat_te, main_te, data_dir, "test")
    _c22_tr, _ = build_exp22_candidates((lambda _g: _g.loc[:, ~_g.columns.duplicated(keep="last")])(add_v4_features(feat_tr.copy(), main_tr, data_dir, "train")), main_tr, data_dir, "train")
    _c22_te, _ = build_exp22_candidates((lambda _g: _g.loc[:, ~_g.columns.duplicated(keep="last")])(add_v4_features(feat_te.copy(), main_te, data_dir, "test")), main_te, data_dir, "test")
    for _c in ['e22_ecg_rr_delta_late_bsl', 'e22_vs_pp_mean', 'e22_qs_score1_late', 'e22_ecg_hr_delta_late_bsl', 'e22_ecg_qtcf_delta_late_bsl']:
        feat_tr[_c] = _c22_tr[_c].to_numpy(float)
        feat_te[_c] = _c22_te[_c].to_numpy(float)
    print(f"Train: {feat_tr.shape} | Test: {feat_te.shape} | Test STUDYTYPE: {main_te['STUDYTYPE'].value_counts(dropna=False).to_dict()}", flush=True)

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
        "v3_pr_ln", "v3_pr_breast", "v3_pr_palliative", "v3_ecog_ewm60", "v3_ecog_max_d30",
    ])
    v3_med = uniq([c for c in feat_tr.columns if c.startswith("v3_") and c.endswith("_bin")])
    gems_5 = uniq(["v4_wt_ontx_pct", "v4_grade_x_pr_neg", "v4_wt_slope30", "v4_ecg_rr_mean_dd", "v4_et_cls4_decay_3y"])
    ecg_v4 = uniq([
        c for c in feat_tr.columns
        if ((c.startswith("ecg_") and not any(x in c for x in ("qrs", "pr_", "n_rows", "last_day")))
            or c.startswith("v3_ecg_")
            or c in ("v4_qtcf_ge450", "v4_qtcf_delta_ontx", "v4_ecg_hr_delta_ontx", "v4_ecg_rr_delta_ontx", "v4_ecg_rr_mean_dd", "v4_ecg_qtcf_mean_dd"))
    ])

    fs_n = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin + gems_5)
    fs_n = uniq(fs_n + ['e22_ecg_rr_delta_late_bsl', 'e22_vs_pp_mean', 'e22_qs_score1_late', 'e22_ecg_hr_delta_late_bsl', 'e22_ecg_qtcf_delta_late_bsl'])
    fs_r = uniq(fs_n + cnt_cols + v3_med)
    fs_r = uniq(fs_r + ['e22_ecg_rr_delta_late_bsl', 'e22_vs_pp_mean', 'e22_qs_score1_late', 'e22_ecg_hr_delta_late_bsl', 'e22_ecg_qtcf_delta_late_bsl'])
    fs_t = uniq(fs_n + vs_d)
    fs_comp = uniq([
        "age_cap4", "age_sq", "is_premeno",
        "stage_init", "is_denovo", "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_dfi_decay_10y", "rec_relapse_lt5y",
        "meta", "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
        "n_meta_sites", "bone_only", "liver_or_cns", "visceral_proxy", "any_cns",
        "rec_her2", "pr_neg", "er_neg", "histgrad", "histgrad_high", "v4_grade_x_pr_neg",
        "therapy_fulv", "therapy_nsai", "therapy_sai",
        "pm_has", "pm_ongoing", "pm_prog_disc", "pm_tfi_decay_2y", "pm_tfi_decay_5y",
        "et_has", "et_n_lines", "et_tot_dur_log", "et_tfi_decay_2y", "et_tfi_decay_5y", "et_resistant_any", "et_has_ai_like", "v4_et_cls4_decay_3y",
        "ch_has", "ch_neoadj", "ch_tfi_decay_5y",
        "v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_dur_log", "v3_last_et_prog", "v3_ch_before_et",
        "pr_has", "v3_pr_ln", "v3_pr_palliative", "ps_has", "ps_recent_decay_5y",
        "ecog_last", "ecog_max", "ecog_delta", "v3_ecog_ewm60",
        "qol_comp_risk", "qol_comp_risk_last", "qol_comp_risk_delta",
        "v4_wt_ontx_pct", "v4_wt_slope30", "v4_ecg_rr_mean_dd",
    ])
    fs_comp = uniq(fs_comp + ['e22_ecg_rr_delta_late_bsl', 'e22_vs_pp_mean', 'e22_qs_score1_late', 'e22_ecg_hr_delta_late_bsl', 'e22_ecg_qtcf_delta_late_bsl'])
    fs_t = uniq(fs_t + ['e22_ecg_rr_delta_late_bsl', 'e22_vs_pp_mean', 'e22_qs_score1_late', 'e22_ecg_hr_delta_late_bsl', 'e22_ecg_qtcf_delta_late_bsl'])
    print(f"V5 feature sets: nocnt={len(fs_n)}, reg={len(fs_r)}, tree={len(fs_t)}, comp={len(fs_comp)}, ecg_v4={len(ecg_v4)}", flush=True)

    # Domain-shift propensity masks & weights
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
    nsai_mask = rct_mask & (main_tr["THERAPY2"] == 1).to_numpy()
    yng_mask = (main_tr["MENOSTAT"] == 1).to_numpy() | (main_tr["AGEGROUP"] <= 2).to_numpy()
    sw_rct_all = np.where(rct_mask, 1.8, 1.0)
    sw_cmp_all = np.where(cmp_mask, 1.6, 1.0)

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

    needed = sorted(set(W_REG.keys()) | set(W_TRIAL.keys()))
    oof_reps = {nm: np.zeros((N_REPEATS, len(T)), dtype=np.float64) for nm in needed}
    test_acc = {nm: np.zeros(len(feat_te), dtype=np.float64) for nm in needed}

    def _rec(nm, r, vi, p_tr, p_va, p_te):
        if nm not in oof_reps:
            return
        p_tr = np.asarray(p_tr, dtype=np.float64)
        p_va = np.asarray(p_va, dtype=np.float64)
        p_te = np.asarray(p_te, dtype=np.float64)
        mu = float(np.nanmean(p_tr)) if np.any(np.isfinite(p_tr)) else 0.0
        sd = float(np.nanstd(p_tr)) if np.any(np.isfinite(p_tr)) else 1.0
        if not np.isfinite(sd) or sd < 1e-8:
            sd = 1.0
        oof_reps[nm][r, vi] = np.nan_to_num((p_va - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        test_acc[nm] += np.nan_to_num((p_te - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0) / n_folds_tot

    sp_cands = set(uniq(["rec_dfi_decay_2y", "pm_tfi_decay_2y", "et_tot_dur_log", "et_dur_div_dfi", "ecog_mean", "v3_ecog_ewm60", "qol_comp_risk", "n_meta_sites", "stage_init", "v4_wt_ontx_pct", "v4_wt_slope30", "v4_ecg_rr_mean_dd"]))
    sp_idx = [i for i, c in enumerate(fs_n) if c in sp_cands]
    dt_edges = np.array([99.0, 200.0, 320.0, 480.0, 680.0, 960.0, 1400.0])
    dt_widths = np.diff(dt_edges)
    need_trees = any(k in needed for k in ("dthaz_cb_t", "cb_aft_norm_t", "ipcw_cb_t", "comp_cb_aft", "comp_xgb_cox", "comp_xgb_aft", "lgb_ipcw_t"))

    for fi, (r, ti, vi) in enumerate(flat_folds):
        Tt, Et = T[ti], E[ti]
        Xn_tr, Xn_va, Xn_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_n, "std", 0.01, SEED + fi)
        Xnrg_tr, Xnrg_va, Xnrg_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_n, "rankgauss", 0.01, SEED + fi)
        Xr_tr, Xr_va, Xr_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_r, "std", 0.01, SEED + fi)
        Xrrg_tr, Xrrg_va, Xrrg_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_r, "rankgauss", 0.01, SEED + fi)
        Xc_tr, Xc_va, Xc_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_comp, "std", 0.01, SEED + fi)
        Xe_tr, Xe_va, Xe_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, ecg_v4, "std", 0.01, SEED + fi)

        # 1. Linear Parametric AFT / Cox / ElasticNet / Spline / ECG Expert
        lin_specs = [
            ("aft_n_logi_a0.8", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 0.8, 99.0)),
            ("aft_n_logi_a1.4", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 1.4, 99.0)),
            ("aft_n_logi_a2.5", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 2.5, 99.0)),
            ("aft_n_t3_a0.6", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_ridge(X, Tt, Et, "t3", 0.6, 99.0)),
            ("aft_n_weib_a0.7", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_ridge(X, Tt, Et, "weibull", 0.7, 99.0)),
            ("aft_n_cmpw", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_weighted(X, Tt, Et, sw_cmp_all[ti], 0.6, 99.0)),
            ("aft_n_rctw", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_weighted(X, Tt, Et, sw_rct_all[ti], 0.6, 99.0)),
            ("aft_r_logi_a0.5", (Xr_tr, Xr_va, Xr_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 0.5, 99.0)),
            ("aft_enet_n", (Xn_tr, Xn_va, Xn_te), lambda X: fit_aft_enet(X, Tt, Et, 0.004, 0.6, 99.0)),
            ("cox_n_a1.5", (Xn_tr, Xn_va, Xn_te), lambda X: fit_cox_ridge(X, Tt, Et, 1.5)),
            ("cox_n_a2.0", (Xn_tr, Xn_va, Xn_te), lambda X: fit_cox_ridge(X, Tt, Et, 2.0)),
            ("comp_aft_t3", (Xc_tr, Xc_va, Xc_te), lambda X: fit_aft_ridge(X, Tt, Et, "t3", 0.35, 99.0)),
            ("comp_aft_logi", (Xc_tr, Xc_va, Xc_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 0.35, 99.0)),
            ("exp_ecg_v4_a50", (Xe_tr, Xe_va, Xe_te), lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 50.0, 99.0)),
        ]
        for nm, (A, B, C), fn in lin_specs:
            if nm in oof_reps:
                w = fn(A)
                _rec(nm, r, vi, A @ w, B @ w, C @ w)

        if "spline_aft_n" in oof_reps and len(sp_idx) > 0:
            sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
            Str, Sva, Ste = sp.fit_transform(Xnrg_tr[:, sp_idx]), sp.transform(Xnrg_va[:, sp_idx]), sp.transform(Xnrg_te[:, sp_idx])
            smu, ssd = Str.mean(0), np.where(Str.std(0) > 1e-6, Str.std(0), 1.0)
            Atr = np.hstack([Xnrg_tr, 0.5 * (Str - smu) / ssd])
            Ava = np.hstack([Xnrg_va, 0.5 * (Sva - smu) / ssd])
            Ate = np.hstack([Xnrg_te, 0.5 * (Ste - smu) / ssd])
            w = fit_aft_ridge(Atr, Tt, Et, "logistic", 0.8, 99.0)
            _rec("spline_aft_n", r, vi, Atr @ w, Ava @ w, Ate @ w)

        # 2. Reused Spectral RKHS Kernel Maps (cuts eigh cost ~5x!)
        if any(k in oof_reps for k in ("kaft_p2_n", "kaft_p2_n_cmpw", "kaft_p2_n_rctw", "kcox_p2_n", "krank_p2_g0_n", "kaft_p2_n_heavy")):
            Zn_tr, Zn_va, Zn_te = spectral_map(Xn_tr, Xn_va, Xn_te, "poly2", 1.0, 190)
            for nm, fn in [
                ("kaft_p2_n", lambda Z: fit_aft_ridge(Z, Tt, Et, "logistic", 0.015, 99.0)),
                ("kaft_p2_n_heavy", lambda Z: fit_aft_ridge(Z, Tt, Et, "logistic", 0.030, 99.0)),
                ("kaft_p2_n_cmpw", lambda Z: fit_aft_weighted(Z, Tt, Et, sw_cmp_all[ti], 0.015, 99.0)),
                ("kaft_p2_n_rctw", lambda Z: fit_aft_weighted(Z, Tt, Et, sw_rct_all[ti], 0.015, 99.0)),
                ("kcox_p2_n", lambda Z: fit_cox_ridge(Z, Tt, Et, 0.025)),
                ("krank_p2_g0_n", lambda Z: fit_rank_gap_ridge(Z, Tt, Et, 0.020, 0.0, None, 60)),
            ]:
                if nm in oof_reps:
                    w = fn(Zn_tr)
                    _rec(nm, r, vi, Zn_tr @ w, Zn_va @ w, Zn_te @ w)

        if any(k in oof_reps for k in ("kaft_p2_n_rg", "krank_p2_g35_n_rg")):
            Znrg_tr, Znrg_va, Znrg_te = spectral_map(Xnrg_tr, Xnrg_va, Xnrg_te, "poly2", 1.0, 190)
            if "kaft_p2_n_rg" in oof_reps:
                w = fit_aft_ridge(Znrg_tr, Tt, Et, "logistic", 0.015, 99.0)
                _rec("kaft_p2_n_rg", r, vi, Znrg_tr @ w, Znrg_va @ w, Znrg_te @ w)
            if "krank_p2_g35_n_rg" in oof_reps:
                w = fit_rank_gap_ridge(Znrg_tr, Tt, Et, 0.020, 0.35, None, 60)
                _rec("krank_p2_g35_n_rg", r, vi, Znrg_tr @ w, Znrg_va @ w, Znrg_te @ w)

        if any(k in oof_reps for k in ("kaft_p2_r", "kaft_p2_r_a0.01", "kcox_p2_r")):
            Zr_tr, Zr_va, Zr_te = spectral_map(Xr_tr, Xr_va, Xr_te, "poly2", 1.0, 190)
            for nm, fn in [
                ("kaft_p2_r", lambda Z: fit_aft_ridge(Z, Tt, Et, "logistic", 0.015, 99.0)),
                ("kaft_p2_r_a0.01", lambda Z: fit_aft_ridge(Z, Tt, Et, "logistic", 0.010, 99.0)),
                ("kcox_p2_r", lambda Z: fit_cox_ridge(Z, Tt, Et, 0.025)),
            ]:
                if nm in oof_reps:
                    w = fn(Zr_tr)
                    _rec(nm, r, vi, Zr_tr @ w, Zr_va @ w, Zr_te @ w)

        if any(k in oof_reps for k in ("kaft_p2_r_rg", "krank_p2_g35_r_rg")):
            Zrrg_tr, Zrrg_va, Zrrg_te = spectral_map(Xrrg_tr, Xrrg_va, Xrrg_te, "poly2", 1.0, 190)
            if "kaft_p2_r_rg" in oof_reps:
                w = fit_aft_ridge(Zrrg_tr, Tt, Et, "logistic", 0.015, 99.0)
                _rec("kaft_p2_r_rg", r, vi, Zrrg_tr @ w, Zrrg_va @ w, Zrrg_te @ w)
            if "krank_p2_g35_r_rg" in oof_reps:
                w = fit_rank_gap_ridge(Zrrg_tr, Tt, Et, 0.020, 0.35, None, 60)
                _rec("krank_p2_g35_r_rg", r, vi, Zrrg_tr @ w, Zrrg_va @ w, Zrrg_te @ w)

        if "kaft_rbf_r" in oof_reps:
            Zrr_tr, Zrr_va, Zrr_te = spectral_map(Xr_tr, Xr_va, Xr_te, "rbf", 0.30, 175)
            w = fit_aft_ridge(Zrr_tr, Tt, Et, "logistic", 0.0025, 0.0)
            _rec("kaft_rbf_r", r, vi, Zrr_tr @ w, Zrr_va @ w, Zrr_te @ w)
        if "kaft_rbf_n" in oof_reps:
            Zrn_tr, Zrn_va, Zrn_te = spectral_map(Xn_tr, Xn_va, Xn_te, "rbf", 0.30, 175)
            w = fit_aft_ridge(Zrn_tr, Tt, Et, "logistic", 0.0025, 0.0)
            _rec("kaft_rbf_n", r, vi, Zrn_tr @ w, Zrn_va @ w, Zrn_te @ w)
        if "comp_kaft_p2" in oof_reps:
            Zc_tr, Zc_va, Zc_te = spectral_map(Xc_tr, Xc_va, Xc_te, "poly2", 1.0, 175)
            w = fit_aft_ridge(Zc_tr, Tt, Et, "logistic", 0.010, 99.0)
            _rec("comp_kaft_p2", r, vi, Zc_tr @ w, Zc_va @ w, Zc_te @ w)

        # 3. Bounded Tree / GBDT Models (only computed when needed by preset!)
        if need_trees:
            Rt_tr = feat_tr.iloc[ti][fs_t].to_numpy(float)
            Rt_va = feat_tr.iloc[vi][fs_t].to_numpy(float)
            Rt_te = feat_te[fs_t].to_numpy(float)
            Rc_tr = feat_tr.iloc[ti][fs_comp].to_numpy(float)
            Rc_va = feat_tr.iloc[vi][fs_comp].to_numpy(float)
            Rc_te = feat_te[fs_comp].to_numpy(float)
            y_aft0 = np.column_stack([Tt, np.where(Et == 1, Tt, -1.0)])
            y_cox = np.where(Et == 1, Tt, -Tt)

            if "cb_aft_norm_t" in oof_reps:
                m = CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=420, learning_rate=0.022, depth=3, l2_leaf_reg=45.0, rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli", random_seed=SEED + fi, thread_count=4, verbose=0, allow_writing_files=False).fit(Rt_tr, y_aft0)
                _rec("cb_aft_norm_t", r, vi, -m.predict(Rt_tr), -m.predict(Rt_va), -m.predict(Rt_te))
            if "comp_cb_aft" in oof_reps:
                m = CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=420, learning_rate=0.022, depth=3, l2_leaf_reg=35.0, rsm=0.45, subsample=0.75, bootstrap_type="Bernoulli", random_seed=SEED + fi + 500, thread_count=4, verbose=0, allow_writing_files=False).fit(Rc_tr, y_aft0)
                _rec("comp_cb_aft", r, vi, -m.predict(Rc_tr), -m.predict(Rc_va), -m.predict(Rc_te))
            if "dthaz_cb_t" in oof_reps:
                pieces, evs = [], []
                for lo, hi in zip(dt_edges[:-1], dt_edges[1:]):
                    prog = (Et == 1) & (Tt > lo) & (Tt <= hi)
                    ar = prog | (Tt > hi) | ((Tt == hi) & (Et == 0))
                    pieces.append(np.column_stack([Rt_tr[ar], np.full(ar.sum(), float(hi))]))
                    evs.append(prog[ar].astype(int))
                mdh = CatBoostClassifier(iterations=260, depth=3, learning_rate=0.04, l2_leaf_reg=25.0, rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli", random_seed=SEED + fi, thread_count=4, verbose=0, allow_writing_files=False).fit(np.vstack(pieces), np.concatenate(evs))
                def _rmst(Xm):
                    if len(Xm) == 0:
                        return np.zeros(0, dtype=np.float64)
                    grid = np.vstack([np.column_stack([Xm, np.full(len(Xm), float(hi))]) for hi in dt_edges[1:]])
                    haz = mdh.predict_proba(grid)[:, 1].reshape(len(dt_edges) - 1, len(Xm))
                    return -np.average(np.cumprod(1.0 - haz, axis=0), axis=0, weights=dt_widths)
                _rec("dthaz_cb_t", r, vi, _rmst(Rt_tr), _rmst(Rt_va), _rmst(Rt_te))
            if "ipcw_cb_t" in oof_reps:
                pt, pv, pe = np.zeros(len(ti)), np.zeros(len(vi)), np.zeros(len(feat_te))
                for hi, h in enumerate((249.0, 399.0, 639.0)):
                    sel = (Tt >= h) | ((Et == 1) & (Tt < h))
                    yh = ((Et == 1) & (Tt < h))[sel].astype(int)
                    wh = 1.0 / censor_km(Tt, Et, np.minimum(Tt[sel], h))
                    m = CatBoostClassifier(iterations=220, depth=3, learning_rate=0.032, l2_leaf_reg=25.0, rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli", random_seed=SEED + fi * 10 + hi, thread_count=4, verbose=0, allow_writing_files=False).fit(Rt_tr[sel], yh, sample_weight=wh)
                    pt += m.predict_proba(Rt_tr)[:, 1] / 3.0
                    pv += m.predict_proba(Rt_va)[:, 1] / 3.0
                    pe += m.predict_proba(Rt_te)[:, 1] / 3.0
                _rec("ipcw_cb_t", r, vi, pt, pv, pe)
            if "comp_xgb_cox" in oof_reps:
                dtr_c = xgb.DMatrix(Rc_tr, label=y_cox)
                bst = xgb.train({"objective": "survival:cox", "max_depth": 2, "min_child_weight": 12, "lambda": 12.0, "alpha": 0.5, "subsample": 0.75, "colsample_bytree": 0.40, "eta": 0.02, "tree_method": "hist", "nthread": 4, "seed": SEED + fi + 500, "verbosity": 0}, dtr_c, 320)
                _rec("comp_xgb_cox", r, vi, bst.predict(dtr_c), bst.predict(xgb.DMatrix(Rc_va)), bst.predict(xgb.DMatrix(Rc_te)))
            if "comp_xgb_aft" in oof_reps:
                ts99 = np.maximum(Tt - 99.0, 1.0)
                dtr_a = xgb.DMatrix(Rc_tr)
                dtr_a.set_float_info("label_lower_bound", ts99)
                dtr_a.set_float_info("label_upper_bound", np.where(Et == 1, ts99, np.inf))
                bst = xgb.train({"objective": "survival:aft", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.2, "max_depth": 2, "min_child_weight": 15, "lambda": 25.0, "alpha": 1.0, "subsample": 0.75, "colsample_bytree": 0.35, "eta": 0.02, "tree_method": "hist", "nthread": 4, "seed": SEED + fi + 600, "verbosity": 0}, dtr_a, 380)
                _rec("comp_xgb_aft", r, vi, -bst.predict(dtr_a), -bst.predict(xgb.DMatrix(Rc_va)), -bst.predict(xgb.DMatrix(Rc_te)))
            if "lgb_ipcw_t" in oof_reps:
                pt, pv, pe = np.zeros(len(ti)), np.zeros(len(vi)), np.zeros(len(feat_te))
                for hi, h in enumerate((249.0, 399.0, 639.0, 999.0)):
                    sel = (Tt >= h) | ((Et == 1) & (Tt < h))
                    yh = ((Et == 1) & (Tt < h))[sel].astype(int)
                    wh = 1.0 / censor_km(Tt, Et, np.minimum(Tt[sel], h))
                    m = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.025, max_depth=2, num_leaves=4, min_child_samples=35, subsample=0.75, subsample_freq=1, colsample_bytree=0.35, reg_lambda=20.0, reg_alpha=1.0, random_state=SEED + fi * 10 + hi, n_jobs=4, verbose=-1).fit(Rt_tr[sel], yh, sample_weight=wh)
                    pt += m.predict_proba(Rt_tr)[:, 1] / 4.0
                    pv += m.predict_proba(Rt_va)[:, 1] / 4.0
                    pe += m.predict_proba(Rt_te)[:, 1] / 4.0
                _rec("lgb_ipcw_t", r, vi, pt, pv, pe)

        if (fi + 1) % 8 == 0 or (fi + 1) == n_folds_tot:
            print(f"  completed fold {fi + 1}/{n_folds_tot} ({time.time() - t_start:.1f}s)", flush=True)

    # Normalize head weights
    w_reg = {k: v / sum(W_REG.values()) for k, v in W_REG.items()}
    w_trial = {k: v / sum(W_TRIAL.values()) for k, v in W_TRIAL.items()}

    oof_avg = {nm: oof_reps[nm].mean(axis=0) for nm in needed}
    print(f"\n=== {N_REPEATS}x{N_SPLITS}-fold CV Results ({PRESET_NAME}) ===", flush=True)
    for hname, wd in [("REG_HEAD (S2)", w_reg), ("TRIAL_HEAD (S1)", w_trial)]:
        b = _apply_blend(oof_avg, wd, BLEND_MODE)
        print(
            f"  {hname:18s} | all={concordance_index(T,E,b):.4f} "
            f"rct={concordance_index(T[rct_mask],E[rct_mask],b[rct_mask]):.4f} "
            f"cmp={concordance_index(T[cmp_mask],E[cmp_mask],b[cmp_mask]):.4f} "
            f"nsai={concordance_index(T[nsai_mask],E[nsai_mask],b[nsai_mask]):.4f} "
            f"yng={concordance_index(T[yng_mask],E[yng_mask],b[yng_mask]):.4f}",
            flush=True,
        )

    # Blend test predictions WITHIN each STUDYTYPE stratum (n>=15 uses BLEND_MODE; else raw train-standardized)
    st_arr = pd.to_numeric(main_te["STUDYTYPE"], errors="coerce").fillna(-1).to_numpy()
    final_pred = np.zeros(len(feat_te), dtype=np.float64)
    for st in np.unique(st_arr):
        mk = st_arr == st
        wd = w_trial if st == 1 else w_reg
        if mk.sum() >= 15:
            sub_dict = {nm: test_acc[nm][mk] for nm in wd}
            final_pred[mk] = _apply_blend(sub_dict, wd, BLEND_MODE)
        else:
            final_pred[mk] = sum(w * test_acc[nm][mk] for nm, w in wd.items())

    final_pred = np.where(np.isfinite(final_pred), final_pred, 0.0)
    # Strict alignment to sample_submission.csv if present
    pred_map = pd.Series(final_pred, index=main_te["USUBJID"].astype(str).values)
    ss_path = os.path.join(data_dir, "sample_submission.csv")
    if os.path.exists(ss_path):
        ss = pd.read_csv(ss_path)
        sub_ids = ss["USUBJID"].astype(str).values
        if len(ss) == len(main_te) and set(sub_ids) == set(main_te["USUBJID"].astype(str).values):
            sub = pd.DataFrame({"USUBJID": ss["USUBJID"].values, "prediction": pred_map.reindex(sub_ids).to_numpy(float)})
        else:
            sub = pd.DataFrame({"USUBJID": main_te["USUBJID"].values, "prediction": final_pred})
    else:
        sub = pd.DataFrame({"USUBJID": main_te["USUBJID"].values, "prediction": final_pred})

    assert len(sub) == len(main_te), "Row count mismatch"
    assert sub["USUBJID"].nunique() == len(sub), "Duplicate USUBJID"
    assert np.all(np.isfinite(sub["prediction"].values)), "Non-finite prediction"
    out_path = os.environ.get("NBC_OUT", "submission.csv")
    sub.to_csv(out_path, index=False, encoding="utf-8")
    tie_rate = 1.0 - sub["prediction"].nunique() / max(len(sub), 1)
    print(f"\nWrote {out_path} ({len(sub)} rows, std={sub['prediction'].std():.4f}, tie_rate={tie_rate:.4f}) in {time.time() - t_start:.1f}s", flush=True)
    print(sub.head(8).to_string(index=False), flush=True)

    oof_out = os.environ.get("NBC_OOF_OUT", "")
    if oof_out:
        np.savez(oof_out, **{k: v for k, v in oof_avg.items()})


if __name__ == "__main__":
    main()
