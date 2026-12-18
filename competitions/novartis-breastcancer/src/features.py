import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _safe_read_csv(path, expected_cols):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in expected_cols:
            if c not in df.columns:
                df[c] = np.nan
        return df
    return pd.DataFrame(columns=expected_cols)


def _compute_slope(days, vals):
    """OLS slope (per 30 days) for a subject's longitudinal series."""
    m = np.isfinite(days) & np.isfinite(vals)
    d = days[m]
    v = vals[m]
    if len(d) < 2 or (d.max() - d.min()) < 7.0:
        return np.nan
    dm = d - d.mean()
    denom = np.dot(dm, dm)
    if denom < 1e-8:
        return np.nan
    return float(np.dot(dm, v - v.mean()) / denom) * 30.0


def _agg_long(df, day_col, val_col, prefix, all_ids, want_slope=False, want_windows=False, want_std=False):
    """Aggregate a longitudinal numeric column cleanly without schedule-count leakage."""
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
    agg = pd.DataFrame(
        {
            f"{prefix}_first": g.first(),
            f"{prefix}_last": g.last(),
            f"{prefix}_mean": g.mean(),
            f"{prefix}_min": g.min(),
            f"{prefix}_max": g.max(),
        }
    )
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
        # Baseline window: day <= 14 (closest to Day 0); Late window: day >= 45 (on-treatment follow-up)
        bsl_df = sub[sub[day_col] <= 14].copy()
        if len(bsl_df) > 0:
            bsl_df["_dist0"] = bsl_df[day_col].abs()
            bsl = bsl_df.sort_values(["USUBJID", "_dist0"]).groupby("USUBJID")[val_col].first().rename(f"{prefix}_bsl")
        else:
            bsl = pd.Series(dtype=float, name=f"{prefix}_bsl")
        late_df = sub[sub[day_col] >= 45]
        if len(late_df) > 0:
            late = late_df.groupby("USUBJID")[val_col].last().rename(f"{prefix}_late")
        else:
            late = pd.Series(dtype=float, name=f"{prefix}_late")
        agg = agg.join(bsl, how="left").join(late, how="left")
        agg[f"{prefix}_ontx_delta"] = agg[f"{prefix}_late"] - agg[f"{prefix}_bsl"]
    return base.join(agg, how="left")


def _nanmean_cols(arr_list):
    arr = np.column_stack(arr_list)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(arr, axis=1)


def build_features(data_dir, split="train"):
    """Build V2 clinically grounded, domain-shift-aware features for train or test."""
    main_df = pd.read_csv(os.path.join(data_dir, f"{split}.csv"))
    ids = main_df["USUBJID"].values
    sub_dir = os.path.join(data_dir, split)

    f = pd.DataFrame(index=ids)
    m = main_df.set_index("USUBJID").loc[ids]

    # ==================================================================
    # 1. Core Baseline Clinical Features (Domain-Invariant)
    # ==================================================================
    age = pd.to_numeric(m["AGEGROUP"], errors="coerce").astype(float)
    f["agegroup"] = age
    f["age_cap4"] = np.minimum(age, 4.0)
    f["age_sq"] = (age - 3.0) ** 2
    f["age_lt50"] = (age == 1).astype(float)
    f["age_50_60"] = (age == 2).astype(float)
    f["age_60_70"] = (age == 3).astype(float)
    f["age_70_80"] = (age == 4).astype(float)
    f["age_gte80"] = (age >= 5).astype(float)
    f["age_young"] = (age <= 2).astype(float)
    f["age_old"] = (age >= 4).astype(float)

    meno = pd.to_numeric(m["MENOSTAT"], errors="coerce").astype(float)
    f["menostat"] = meno
    f["is_premeno"] = np.where(meno.notna(), (meno == 1).astype(float), np.nan)

    # Staging & De Novo vs Recurrent
    stage_init = pd.to_numeric(m["STAGEINIT"], errors="coerce").astype(float)
    stage_bsl = pd.to_numeric(m["STAGEBSL"], errors="coerce").astype(float)
    stage_day = pd.to_numeric(m["STAGEINITDAY"], errors="coerce").astype(float)
    dfi_days = np.maximum(-stage_day, 0.0)

    f["stage_init"] = stage_init
    f["stage_bsl"] = stage_bsl
    f["is_denovo"] = np.where(stage_init.notna(), (stage_init >= 8).astype(float), np.nan)
    f["is_recurrent"] = np.where(stage_init.notna(), (stage_init < 8).astype(float), np.nan)
    f["stage_init_rec_only"] = np.where(stage_init < 8, stage_init, np.nan)
    f["stage_progressed"] = stage_bsl - stage_init

    rec_flag = (stage_init < 8).fillna(False).astype(float)
    f["rec_dfi_years"] = np.where(rec_flag == 1, dfi_days / 365.25, np.nan)
    f["rec_dfi_log"] = np.where(rec_flag == 1, np.log1p(dfi_days / 365.25), np.nan)
    for tau, tag in [(365.0, "1y"), (730.0, "2y"), (1825.0, "5y"), (3650.0, "10y")]:
        f[f"rec_dfi_decay_{tag}"] = np.where(stage_day.notna(), rec_flag * np.exp(-dfi_days / tau), 0.0)
    f["rec_dfi_inv"] = np.where(stage_day.notna(), rec_flag / (1.0 + dfi_days / 365.25), 0.0)
    f["rec_relapse_lt2y"] = np.where(stage_day.notna(), ((rec_flag == 1) & (dfi_days < 730)).astype(float), 0.0)
    f["rec_relapse_2_5y"] = np.where(stage_day.notna(), ((rec_flag == 1) & (dfi_days >= 730) & (dfi_days < 1825)).astype(float), 0.0)
    f["rec_relapse_lt5y"] = np.where(stage_day.notna(), ((rec_flag == 1) & (dfi_days < 1825)).astype(float), 0.0)
    f["rec_relapse_5_10y"] = np.where(stage_day.notna(), ((rec_flag == 1) & (dfi_days >= 1825) & (dfi_days < 3650)).astype(float), 0.0)
    f["rec_relapse_gte10y"] = np.where(stage_day.notna(), ((rec_flag == 1) & (dfi_days >= 3650)).astype(float), 0.0)
    f["log_dfi_all"] = np.log1p(dfi_days / 365.25)

    # Disease extent & metastatic sites
    f["meta"] = pd.to_numeric(m["META"], errors="coerce").astype(float)
    f["loc"] = pd.to_numeric(m["LOC"], errors="coerce").astype(float)
    for i in range(1, 7):
        f[f"metaloc{i}"] = pd.to_numeric(m[f"METALOC{i}"], errors="coerce").fillna(0.0).astype(float)
    meta_cols = [f"metaloc{i}" for i in range(1, 7)]
    f["n_meta_sites"] = f[meta_cols].sum(axis=1)
    f["n_meta_log"] = np.log1p(f["n_meta_sites"])
    f["n_meta_gte2"] = (f["n_meta_sites"] >= 2).astype(float)
    f["n_meta_gte3"] = (f["n_meta_sites"] >= 3).astype(float)
    f["bone_only"] = ((f["metaloc2"] == 1) & (f["n_meta_sites"] == 1)).astype(float)
    f["non_bone_meta"] = (f["n_meta_sites"] - f["metaloc2"]).clip(lower=0)
    f["liver_or_cns"] = ((f["metaloc4"] == 1) | (f["metaloc3"] == 1)).astype(float)
    f["liver_only"] = ((f["metaloc4"] == 1) & (f["n_meta_sites"] == 1)).astype(float)
    f["liver_and_multi"] = ((f["metaloc4"] == 1) & (f["n_meta_sites"] >= 2)).astype(float)
    f["liver_and_bone"] = ((f["metaloc4"] == 1) & (f["metaloc2"] == 1)).astype(float)
    f["liver_and_m1"] = ((f["metaloc4"] == 1) & (f["metaloc1"] == 1)).astype(float)
    f["liver_and_m5"] = ((f["metaloc4"] == 1) & (f["metaloc5"] == 1)).astype(float)
    f["liver_x_recurrent"] = f["metaloc4"] * rec_flag
    f["visceral_proxy"] = f[["metaloc1", "metaloc3", "metaloc4", "metaloc6"]].sum(axis=1)
    f["has_visceral"] = (f["visceral_proxy"] > 0).astype(float)

    # Receptors (1=HER2, 2=PR, 3=ER)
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

    # Histological grade (99 = Unknown -> NaN!)
    hg = pd.to_numeric(m["HISTGRAD"], errors="coerce").replace(99, np.nan).astype(float)
    f["histgrad"] = hg
    f["histgrad_high"] = np.where(hg.notna(), (hg >= 3).astype(float), np.nan)
    f["histgrad_low"] = np.where(hg.notna(), (hg == 1).astype(float), np.nan)
    f["histgrad_x_liver"] = hg.fillna(2.0) * f["metaloc4"]

    # Combination therapy backbone (exclude THERAPY5 which is all-zero in train)
    f["therapy_fulv"] = pd.to_numeric(m["THERAPY1"], errors="coerce").fillna(0.0).astype(float)
    f["therapy_nsai"] = pd.to_numeric(m["THERAPY2"], errors="coerce").fillna(0.0).astype(float)
    f["therapy_sai"] = pd.to_numeric(m["THERAPY3"], errors="coerce").fillna(0.0).astype(float)
    f["therapy_chemo"] = pd.to_numeric(m["THERAPY4"], errors="coerce").fillna(0.0).astype(float)
    f["therapy_any_ai"] = np.maximum(f["therapy_nsai"], f["therapy_sai"])
    f["n_therapies"] = f[["therapy_fulv", "therapy_nsai", "therapy_sai", "therapy_chemo"]].sum(axis=1)

    # Ribociclib AE dose action
    ae = pd.to_numeric(m["AEACNRIB"], errors="coerce").astype(float)
    f["ae_any_action"] = ae.notna().astype(float)
    f["ae_action_1"] = (ae == 1).astype(float)
    f["ae_action_2"] = (ae == 2).astype(float)

    # Summary counts (shared across STUDYTYPE 1 & 2)
    sae_c = pd.to_numeric(m["SAECOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0)
    ctc_c = pd.to_numeric(m["CTCCOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0)
    mh_c = pd.to_numeric(m["MHCOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0)
    cm_c = pd.to_numeric(m["CMCOUNT"], errors="coerce").fillna(0.0).clip(lower=0.0)

    f["sae_count_log"] = np.log1p(sae_c)
    f["sae_any"] = (sae_c > 0).astype(float)
    f["ctc_count_log"] = np.log1p(ctc_c)
    f["ctc_any"] = (ctc_c > 0).astype(float)
    f["mh_count_log"] = np.log1p(mh_c)
    f["cm_count_log"] = np.log1p(cm_c)
    f["sae_ctc_ratio"] = sae_c / (ctc_c + 1.0)
    f["cm_mh_ratio"] = cm_c / (mh_c + 1.0)  # relative med load vs comorbidity load!
    f["cm_minus_mh_log"] = f["cm_count_log"] - f["mh_count_log"]  # cancels density shift!

    saesoc_cols = [c for c in m.columns if c.startswith("SAESOC_")]
    ctcsoc_cols = [c for c in m.columns if c.startswith("CTCSOC_")]
    mhsoc_cols = [c for c in m.columns if c.startswith("MHSOC_")]
    saehlg_cols = [c for c in m.columns if c.startswith("SAEHLG_")]
    ctchlg_cols = [c for c in m.columns if c.startswith("CTCHLG_")]
    mhhlg_cols = [c for c in m.columns if c.startswith("MHHLG_")]
    cmatc_cols = [c for c in m.columns if c.startswith("CMATC_")]

    f["sae_soc_n_unique"] = (m[saesoc_cols].fillna(0) > 0).sum(axis=1).astype(float)
    f["ctc_soc_n_unique"] = (m[ctcsoc_cols].fillna(0) > 0).sum(axis=1).astype(float)
    f["mh_soc_n_unique"] = (m[mhsoc_cols].fillna(0) > 0).sum(axis=1).astype(float)
    f["sae_unmapped"] = (sae_c - m[saesoc_cols].fillna(0).sum(axis=1)).clip(lower=0.0)
    f["sae_unmapped_any"] = (f["sae_unmapped"] > 0).astype(float)

    core_inv_cols = list(f.columns)

    # ==================================================================
    # 2. Prior Therapy Tables (with EXACT ET vs Chemo decomposition!)
    # ==================================================================
    prior_start = len(f.columns)
    pm = _safe_read_csv(
        os.path.join(sub_dir, "PriorMED.csv"),
        ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
    )
    pm = pm[pm["USUBJID"].isin(ids)].copy()
    for c in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
        pm[c] = pd.to_numeric(pm[c], errors="coerce")

    pm_feats = pd.DataFrame(index=ids)
    if len(pm) > 0:
        pm["dur"] = (pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"]).clip(lower=0)
        pm["ongoing"] = (pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].isna()).astype(float)
        pm["eff_end"] = np.where(pm["ongoing"] == 1, 0.0, pm["PTMEDENDDAY"])
        # Empirically: PTMEDNAM 1-4 = Endocrine Therapy (median dur 1126-1415d), 5 = Chemo (median dur 85d)
        # Note: if unseen class 6 appears in test, treat via duration (>240d -> ET-like) for safety
        pm["is_chemo"] = (pm["PTMEDNAM"] == 5).astype(bool)
        pm["is_et"] = pm["PTMEDNAM"].isin([1, 2, 3, 4]) | ((pm["PTMEDNAM"] == 6) & (pm["dur"].fillna(0) > 240))

        gp = pm.groupby("USUBJID")
        pm_feats["pm_has"] = pm_feats.index.isin(pm["USUBJID"]).astype(float)
        pm_feats["pm_n_regimens"] = np.log1p(gp.size().reindex(ids, fill_value=0).astype(float))
        pm_feats["pm_n_classes"] = gp["PTMEDNAM"].nunique().reindex(ids, fill_value=0).astype(float)
        pm_feats["pm_ongoing"] = gp["ongoing"].max().reindex(ids, fill_value=0.0)
        pm_feats["pm_prog_disc"] = (pm[pm["PTMEDREAS"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_nonprog_disc"] = (pm[pm["PTMEDREAS"] == 2].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_bresp_pd"] = (pm[pm["PTMEDBRESP"] == 4].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_bresp_pr_pd"] = (pm[pm["PTMEDBRESP"].isin([2, 4])].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_bresp_cr"] = (pm[pm["PTMEDBRESP"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_set_adj"] = (pm[pm["PTMEDSET"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_set_neoadj"] = (pm[pm["PTMEDSET"] == 2].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        pm_feats["pm_set_other"] = (pm[pm["PTMEDSET"] == 3].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        for cls in [1, 2, 3, 4, 5]:
            pm_feats[f"pm_cls_{cls}"] = (pm[pm["PTMEDNAM"] == cls].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)

        # Overall TFI recency decays
        last_end = gp["eff_end"].max().reindex(ids)
        last_start = gp["PTMEDSTARTDAY"].max().reindex(ids)
        first_start = gp["PTMEDSTARTDAY"].min().reindex(ids)
        tfi = np.maximum(-last_end, 0.0)
        has_end = last_end.notna()
        for tau, tag in [(365.0, "1y"), (730.0, "2y"), (1825.0, "5y"), (3650.0, "10y")]:
            pm_feats[f"pm_tfi_decay_{tag}"] = np.where(has_end, np.exp(-tfi / tau), 0.0)
        pm_feats["pm_tfi_inv"] = np.where(has_end, 1.0 / (1.0 + tfi / 365.25), 0.0)
        pm_feats["pm_end_lt1y"] = np.where(has_end, (tfi <= 365).astype(float), 0.0)
        pm_feats["pm_end_lt2y"] = np.where(has_end, (tfi <= 730).astype(float), 0.0)
        pm_feats["pm_end_lt5y"] = np.where(has_end, (tfi <= 1825).astype(float), 0.0)
        pm_feats["pm_tot_dur_log"] = np.log1p(gp["dur"].sum().reindex(ids, fill_value=0.0) / 365.25)
        pm_feats["pm_max_dur_log"] = np.log1p(gp["dur"].max().reindex(ids, fill_value=0.0) / 365.25)
        pm_feats["pm_last_start_decay_5y"] = np.where(last_start.notna(), np.exp(-np.maximum(-last_start, 0.0) / 1825.0), 0.0)
        pm_feats["pm_first_start_decay_10y"] = np.where(first_start.notna(), np.exp(-np.maximum(-first_start, 0.0) / 3650.0), 0.0)

        # --- PURE ENDOCRINE THERAPY (ET) SUBSET ---
        pm_et = pm[pm["is_et"]]
        if len(pm_et) > 0:
            get = pm_et.groupby("USUBJID")
            pm_feats["et_has"] = pm_feats.index.isin(pm_et["USUBJID"]).astype(float)
            pm_feats["et_n_lines"] = get.size().reindex(ids, fill_value=0).astype(float)
            pm_feats["et_n_classes"] = get["PTMEDNAM"].nunique().reindex(ids, fill_value=0).astype(float)
            pm_feats["et_multi_line"] = (pm_feats["et_n_lines"] >= 2).astype(float)
            pm_feats["et_ongoing"] = get["ongoing"].max().reindex(ids, fill_value=0.0)
            pm_feats["et_prog_disc"] = (pm_et[pm_et["PTMEDREAS"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
            pm_feats["et_tot_dur_yr"] = get["dur"].sum().reindex(ids, fill_value=0.0) / 365.25
            pm_feats["et_tot_dur_log"] = np.log1p(pm_feats["et_tot_dur_yr"])
            et_last_end = get["eff_end"].max().reindex(ids)
            et_tfi = np.maximum(-et_last_end, 0.0)
            has_et_end = et_last_end.notna()
            for tau, tag in [(180.0, "6m"), (365.0, "1y"), (730.0, "2y"), (1825.0, "5y")]:
                pm_feats[f"et_tfi_decay_{tag}"] = np.where(has_et_end, np.exp(-et_tfi / tau), 0.0)
            pm_feats["et_tfi_inv"] = np.where(has_et_end, 1.0 / (1.0 + et_tfi / 365.25), 0.0)
            pm_feats["et_end_lt1y"] = np.where(has_et_end, (et_tfi <= 365).astype(float), 0.0)
            pm_feats["et_end_lt2y"] = np.where(has_et_end, (et_tfi <= 730).astype(float), 0.0)
            pm_feats["et_end_lt5y"] = np.where(has_et_end, (et_tfi <= 1825).astype(float), 0.0)
            # ESMO ABC5 Primary vs Secondary Endocrine Resistance
            pm_feats["et_primary_res"] = ((pm_feats["et_end_lt1y"] == 1) & (pm_feats["et_tot_dur_yr"] < 2.0)).astype(float)
            pm_feats["et_secondary_res"] = ((pm_feats["et_end_lt1y"] == 1) & (pm_feats["et_tot_dur_yr"] >= 2.0)).astype(float)
            pm_feats["et_dur_div_dfi"] = np.clip(pm_feats["et_tot_dur_yr"] / np.maximum(dfi_days.values / 365.25, 0.25), 0.0, 2.0)
            pm_feats["et_has_ai_like"] = (pm_et[pm_et["PTMEDNAM"].isin([1, 2, 3])].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
            pm_feats["et_has_tam_like"] = (pm_et[pm_et["PTMEDNAM"] == 4].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
            # Recent class 2/3 (strongest risk)
            for cls in [2, 3]:
                sc = pm_et[pm_et["PTMEDNAM"] == cls]
                if len(sc) > 0:
                    le = sc.groupby("USUBJID")["eff_end"].max().reindex(ids)
                    pm_feats[f"et_cls{cls}_decay_3y"] = np.where(le.notna(), np.exp(-np.maximum(-le, 0.0) / 1095.0), 0.0)
                else:
                    pm_feats[f"et_cls{cls}_decay_3y"] = 0.0
        else:
            for c in [
                "et_has", "et_n_lines", "et_n_classes", "et_multi_line", "et_ongoing", "et_prog_disc",
                "et_tot_dur_yr", "et_tot_dur_log", "et_tfi_decay_6m", "et_tfi_decay_1y", "et_tfi_decay_2y",
                "et_tfi_decay_5y", "et_tfi_inv", "et_end_lt1y", "et_end_lt2y", "et_end_lt5y",
                "et_primary_res", "et_secondary_res", "et_dur_div_dfi", "et_has_ai_like", "et_has_tam_like",
                "et_cls2_decay_3y", "et_cls3_decay_3y",
            ]:
                pm_feats[c] = 0.0

        # --- PURE CHEMOTHERAPY SUBSET ---
        pm_ch = pm[pm["is_chemo"]]
        if len(pm_ch) > 0:
            gch = pm_ch.groupby("USUBJID")
            pm_feats["ch_has"] = pm_feats.index.isin(pm_ch["USUBJID"]).astype(float)
            pm_feats["ch_n_regimens"] = np.log1p(gch.size().reindex(ids, fill_value=0).astype(float))
            pm_feats["ch_neoadj"] = (pm_ch[pm_ch["PTMEDSET"] == 2].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
            pm_feats["ch_adj"] = (pm_ch[pm_ch["PTMEDSET"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
            ch_le = gch["eff_end"].max().reindex(ids)
            pm_feats["ch_tfi_decay_3y"] = np.where(ch_le.notna(), np.exp(-np.maximum(-ch_le, 0.0) / 1095.0), 0.0)
            pm_feats["ch_tfi_decay_5y"] = np.where(ch_le.notna(), np.exp(-np.maximum(-ch_le, 0.0) / 1825.0), 0.0)
        else:
            for c in ["ch_has", "ch_n_regimens", "ch_neoadj", "ch_adj", "ch_tfi_decay_3y", "ch_tfi_decay_5y"]:
                pm_feats[c] = 0.0
    else:
        for c in [
            "pm_has", "pm_n_regimens", "pm_n_classes", "pm_ongoing", "pm_prog_disc", "pm_nonprog_disc",
            "pm_bresp_pd", "pm_bresp_pr_pd", "pm_bresp_cr", "pm_set_adj", "pm_set_neoadj", "pm_set_other",
            "pm_cls_1", "pm_cls_2", "pm_cls_3", "pm_cls_4", "pm_cls_5",
            "pm_tfi_decay_1y", "pm_tfi_decay_2y", "pm_tfi_decay_5y", "pm_tfi_decay_10y", "pm_tfi_inv",
            "pm_end_lt1y", "pm_end_lt2y", "pm_end_lt5y", "pm_tot_dur_log", "pm_max_dur_log",
            "pm_last_start_decay_5y", "pm_first_start_decay_10y",
            "et_has", "et_n_lines", "et_n_classes", "et_multi_line", "et_ongoing", "et_prog_disc",
            "et_tot_dur_yr", "et_tot_dur_log", "et_tfi_decay_6m", "et_tfi_decay_1y", "et_tfi_decay_2y",
            "et_tfi_decay_5y", "et_tfi_inv", "et_end_lt1y", "et_end_lt2y", "et_end_lt5y",
            "et_primary_res", "et_secondary_res", "et_dur_div_dfi", "et_has_ai_like", "et_has_tam_like",
            "et_cls2_decay_3y", "et_cls3_decay_3y",
            "ch_has", "ch_n_regimens", "ch_neoadj", "ch_adj", "ch_tfi_decay_3y", "ch_tfi_decay_5y",
        ]:
            pm_feats[c] = 0.0

    f = f.join(pm_feats, how="left")

    # Composite endocrine resistance & backbone switch interactions
    f["et_resistant_any"] = np.maximum.reduce([f["et_end_lt1y"].values, f["et_prog_disc"].values, f["et_ongoing"].values])
    f["et_resistant_x_liver"] = f["et_resistant_any"] * f["metaloc4"]
    f["prior_ai_to_fulv"] = f["et_has_ai_like"] * f["therapy_fulv"]
    f["prior_ai_to_nsai"] = f["et_has_ai_like"] * f["therapy_nsai"]
    f["et_and_chemo"] = f["et_has"] * f["ch_has"]

    # PriorRAD
    pr = _safe_read_csv(
        os.path.join(sub_dir, "PriorRAD.csv"),
        ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"],
    )
    pr = pr[pr["USUBJID"].isin(ids)].copy()
    if len(pr) > 0:
        f["pr_has"] = f.index.isin(pr["USUBJID"]).astype(float)
        f["pr_count_log"] = np.log1p(pr.groupby("USUBJID").size().reindex(ids, fill_value=0).astype(float))
        f["pr_set_adj"] = (pr[pr["RADIOSET"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        f["pr_set_other"] = (pr[pr["RADIOSET"] == 3].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        f["pr_loc_brain"] = (pr[pr["RADIOLOC"] == 3].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        f["pr_loc_thorax"] = (pr[pr["RADIOLOC"] == 4].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        last_rad = pr.groupby("USUBJID")["RADIOENDDAY"].max().reindex(ids)
        f["pr_recent_decay_3y"] = np.where(last_rad.notna(), np.exp(-np.maximum(-last_rad, 0.0) / 1095.0), 0.0)
        f["pr_recent_1y"] = np.where(last_rad.notna(), (last_rad >= -365).astype(float), 0.0)
    else:
        for c in ["pr_has", "pr_count_log", "pr_set_adj", "pr_set_other", "pr_loc_brain", "pr_loc_thorax", "pr_recent_decay_3y", "pr_recent_1y"]:
            f[c] = 0.0

    # PriorSUR
    ps = _safe_read_csv(
        os.path.join(sub_dir, "PriorSUR.csv"),
        ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"],
    )
    ps = ps[ps["USUBJID"].isin(ids)].copy()
    if len(ps) > 0:
        f["ps_has"] = f.index.isin(ps["USUBJID"]).astype(float)
        f["ps_count_log"] = np.log1p(ps.groupby("USUBJID").size().reindex(ids, fill_value=0).astype(float))
        f["ps_resid_yes"] = (ps[ps["SURGERYRESIDIS"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        f["ps_resid_no"] = (ps[ps["SURGERYRESIDIS"] == 0].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float)
        last_sur = ps.groupby("USUBJID")["SURGERYDAY"].max().reindex(ids)
        f["ps_recent_decay_5y"] = np.where(last_sur.notna(), np.exp(-np.maximum(-last_sur, 0.0) / 1825.0), 0.0)
        f["ps_recent_decay_2y"] = np.where(last_sur.notna(), np.exp(-np.maximum(-last_sur, 0.0) / 730.0), 0.0)
    else:
        for c in ["ps_has", "ps_count_log", "ps_resid_yes", "ps_resid_no", "ps_recent_decay_5y", "ps_recent_decay_2y"]:
            f[c] = 0.0

    f["any_cns"] = np.maximum(f["metaloc3"], f["pr_loc_brain"])
    f["prior_multimodal"] = f["et_has"] + f["ch_has"] + f["pr_has"] + f["ps_has"]

    prior_inv_cols = list(f.columns[prior_start:])

    # ==================================================================
    # 3. Longitudinal Tables (ECOG, VS, QS1, QS2, ECG - shared cols)
    # ==================================================================
    long_start = len(f.columns)

    ecog = _safe_read_csv(os.path.join(sub_dir, "ECOG.csv"), ["USUBJID", "ECOGDAY", "ECOG"])
    ecog = ecog[ecog["USUBJID"].isin(ids)].copy()
    ecog["ECOG"] = pd.to_numeric(ecog["ECOG"], errors="coerce").clip(0, 4)
    f = f.join(_agg_long(ecog, "ECOGDAY", "ECOG", "ecog", ids, want_slope=True, want_windows=True, want_std=True), how="left")
    f["ecog_worsened"] = np.where(f["ecog_delta"].notna(), (f["ecog_delta"] > 0).astype(float), np.nan)
    f["ecog_last_gte1"] = np.where(f["ecog_last"].notna(), (f["ecog_last"] >= 1).astype(float), np.nan)
    f["ecog_last_gte2"] = np.where(f["ecog_last"].notna(), (f["ecog_last"] >= 2).astype(float), np.nan)
    f["ecog_ever_gte1"] = np.where(f["ecog_max"].notna(), (f["ecog_max"] >= 1).astype(float), np.nan)
    f["ecog_x_liver"] = f["ecog_last"].fillna(0.5) * f["metaloc4"]

    vs = _safe_read_csv(
        os.path.join(sub_dir, "VS.csv"),
        ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
    )
    vs = vs[vs["USUBJID"].isin(ids)].copy()
    vs["HRTRATE"] = pd.to_numeric(vs["HRTRATE"], errors="coerce").clip(35, 180)
    vs["SYSBP"] = pd.to_numeric(vs["SYSBP"], errors="coerce").clip(70, 240)
    vs["DIABP"] = pd.to_numeric(vs["DIABP"], errors="coerce").clip(35, 145)
    vs["WEIGHT"] = pd.to_numeric(vs["WEIGHT"], errors="coerce").clip(30, 200)
    vs["HEIGHT"] = pd.to_numeric(vs["HEIGHT"], errors="coerce").clip(120, 215)
    vs["PP"] = (vs["SYSBP"] - vs["DIABP"]).clip(10, 140)
    vs["MAP"] = (vs["SYSBP"] + 2.0 * vs["DIABP"]) / 3.0
    vs["SHOCK"] = vs["HRTRATE"] / vs["SYSBP"]
    vs["RPP"] = vs["HRTRATE"] * vs["SYSBP"] / 1000.0
    if len(vs) > 0:
        subj_h = vs.groupby("USUBJID")["HEIGHT"].transform("median")
        vs["BMI"] = (vs["WEIGHT"] / (subj_h / 100.0) ** 2).clip(12, 65)
    else:
        vs["BMI"] = np.nan

    for col, pref, sl, win, std in [
        ("HRTRATE", "hr", True, True, True),
        ("SYSBP", "sbp", True, True, True),
        ("DIABP", "dbp", False, False, False),
        ("PP", "pp", True, True, False),
        ("MAP", "map", False, False, False),
        ("SHOCK", "shock", True, False, False),
        ("WEIGHT", "wt", True, True, False),
        ("BMI", "bmi", False, False, False),
    ]:
        f = f.join(_agg_long(vs, "VSTESTDAY", col, pref, ids, want_slope=sl, want_windows=win, want_std=std), how="left")
    f["wt_pct_delta"] = (f["wt_last"] - f["wt_first"]) / f["wt_first"].replace(0, np.nan)
    f["wt_ontx_pct"] = (f["wt_late"] - f["wt_bsl"]) / f["wt_bsl"].replace(0, np.nan)
    f["wt_loss_gt3pct"] = np.where(f["wt_pct_delta"].notna(), (f["wt_pct_delta"] <= -0.03).astype(float), np.nan)
    f["wt_loss_gt5pct"] = np.where(f["wt_pct_delta"].notna(), (f["wt_pct_delta"] <= -0.05).astype(float), np.nan)
    f["bmi_low"] = np.where(f["bmi_last"].notna(), (f["bmi_last"] < 20.0).astype(float), np.nan)
    f["bmi_dev25_sq"] = (f["bmi_last"] - 25.0) ** 2 / 100.0
    f["ht_med"] = vs.groupby("USUBJID")["HEIGHT"].median().reindex(ids) if len(vs) > 0 else np.nan
    f["pp_ratio_sbp"] = f["pp_last"] / f["sbp_last"].replace(0, np.nan)

    qs1 = _safe_read_csv(os.path.join(sub_dir, "QS1.csv"), ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"])
    qs1 = qs1[qs1["USUBJID"].isin(ids)].copy()
    for c in ["SCORE1", "SCORE2", "SCORE3"]:
        qs1[c] = pd.to_numeric(qs1[c], errors="coerce").clip(0, 100)
    qs1["QS1_RISK"] = qs1["SCORE3"] - 0.5 * (qs1["SCORE1"] + qs1["SCORE2"])
    for col, pref in [("SCORE1", "qs1_s1"), ("SCORE2", "qs1_s2"), ("SCORE3", "qs1_s3"), ("QS1_RISK", "qs1_risk")]:
        f = f.join(_agg_long(qs1, "QSDAY", col, pref, ids, want_slope=False), how="left")

    qs2 = _safe_read_csv(os.path.join(sub_dir, "QS2.csv"), ["USUBJID", "QSDAY", "SCORE4", "SCORE5"])
    qs2 = qs2[qs2["USUBJID"].isin(ids)].copy()
    for c in ["SCORE4", "SCORE5"]:
        qs2[c] = pd.to_numeric(qs2[c], errors="coerce").clip(0, 100)
    qs2["QS2_RISK"] = qs2["SCORE4"] - qs2["SCORE5"]
    for col, pref in [("SCORE4", "qs2_s4"), ("SCORE5", "qs2_s5"), ("QS2_RISK", "qs2_risk")]:
        f = f.join(_agg_long(qs2, "QSDAY", col, pref, ids, want_slope=False), how="left")

    f["qol_func_mean"] = _nanmean_cols([f["qs1_s1_mean"], f["qs1_s2_mean"], f["qs2_s5_mean"]])
    f["qol_symp_mean"] = _nanmean_cols([f["qs1_s3_mean"], f["qs2_s4_mean"]])
    f["qol_comp_risk"] = f["qol_symp_mean"] - f["qol_func_mean"]
    f["qol_comp_risk_first"] = _nanmean_cols([f["qs1_s3_first"], f["qs2_s4_first"]]) - _nanmean_cols([f["qs1_s1_first"], f["qs1_s2_first"], f["qs2_s5_first"]])
    f["qol_comp_risk_last"] = _nanmean_cols([f["qs1_s3_last"], f["qs2_s4_last"]]) - _nanmean_cols([f["qs1_s1_last"], f["qs1_s2_last"], f["qs2_s5_last"]])
    f["qol_comp_risk_delta"] = f["qol_comp_risk_last"] - f["qol_comp_risk_first"]
    f["qol_comp_risk_max"] = np.fmax(f["qol_comp_risk_first"], f["qol_comp_risk_last"])
    f["qol_x_ecog"] = (f["qol_comp_risk"] / 50.0) + f["ecog_last"].fillna(0.5)

    ecg = _safe_read_csv(
        os.path.join(sub_dir, "ECG.csv"),
        ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT", "QRSINTERV", "PRINTERV", "RRINTERV", "EGHEARTRAT"],
    )
    ecg = ecg[ecg["USUBJID"].isin(ids)].copy()
    ecg["EGHEARTRAT"] = pd.to_numeric(ecg["EGHEARTRAT"], errors="coerce").clip(35, 180)
    ecg["RRINTERV"] = pd.to_numeric(ecg["RRINTERV"], errors="coerce").clip(350, 1700)
    ecg["QTINTERV"] = pd.to_numeric(ecg["QTINTERV"], errors="coerce").clip(250, 600)
    ecg["QTCFTIME"] = pd.to_numeric(ecg["QTCFTIME"], errors="coerce").clip(320, 600)
    rr_sec = np.where(ecg["RRINTERV"].notna(), ecg["RRINTERV"] / 1000.0, 60.0 / ecg["EGHEARTRAT"])
    qtcf_calc = np.clip(ecg["QTINTERV"] / np.power(np.clip(rr_sec, 0.35, 1.7), 1.0 / 3.0), 320, 600)
    ecg["QTCF_CLEAN"] = np.where(np.isfinite(qtcf_calc), qtcf_calc, ecg["QTCFTIME"])
    ecg["RR_FROM_HR"] = np.where(ecg["RRINTERV"].notna(), ecg["RRINTERV"], 60000.0 / ecg["EGHEARTRAT"])

    for col, pref, win in [
        ("EGHEARTRAT", "ecg_hr", False),
        ("RR_FROM_HR", "ecg_rr", False),
        ("QTINTERV", "ecg_qt", False),
        ("QTCF_CLEAN", "ecg_qtcf", True),
    ]:
        f = f.join(_agg_long(ecg, "ECGDAY", col, pref, ids, want_slope=False, want_windows=win), how="left")
    f["ecg_qt_cat_max"] = ecg.groupby("USUBJID")["QTINTERCAT"].max().reindex(ids) if len(ecg) > 0 else np.nan
    f["ecg_qtcf_gt450"] = np.where(f["ecg_qtcf_max"].notna(), (f["ecg_qtcf_max"] >= 450).astype(float), np.nan)
    f["ecg_qtcf_gt480"] = np.where(f["ecg_qtcf_max"].notna(), (f["ecg_qtcf_max"] >= 480).astype(float), np.nan)

    # Pooled HR (cross-table VS + ECG)
    f["pooled_hr_last"] = _nanmean_cols([f["hr_last"], f["ecg_hr_last"]])
    f["pooled_hr_mean"] = _nanmean_cols([f["hr_mean"], f["ecg_hr_mean"]])
    f["pooled_hr_delta"] = _nanmean_cols([f["hr_delta"], f["ecg_hr_delta"]])
    f["pooled_shock_last"] = f["pooled_hr_last"] / f["sbp_last"]
    f["pooled_shock_mean"] = f["pooled_hr_mean"] / f["sbp_mean"]

    # Composite physiological frailty/burden index
    f["physio_risk_proxy"] = (
        f["ecog_last"].fillna(0.5)
        + f["qol_comp_risk"].fillna(0.0) / 50.0
        + (f["pooled_shock_last"].fillna(0.58) - 0.58) * 5.0
        - f["wt_pct_delta"].fillna(0.0) * 10.0
    )

    long_inv_cols = list(f.columns[long_start:])

    # ==================================================================
    # 4. Shared MedDRA SOC / HLG (log1p counts AND binary indicators!)
    # ==================================================================
    meddra_start = len(f.columns)
    shared_med_cols = mhsoc_cols + saesoc_cols + ctcsoc_cols + mhhlg_cols + ctchlg_cols + saehlg_cols
    med_df = np.log1p(m[shared_med_cols].fillna(0.0).clip(lower=0.0))
    f = pd.concat([f, med_df], axis=1)
    # Proportion features for SOC (immune to total recording density shift!)
    mh_prop = m[mhsoc_cols].fillna(0.0).clip(lower=0.0).div(mh_c + 1.0, axis=0).add_prefix("prop_")
    f = pd.concat([f, mh_prop], axis=1)
    meddra_shared_cols = list(f.columns[meddra_start:])

    # ==================================================================
    # 5. STUDYTYPE=2 Specific Features
    # ==================================================================
    s2_start = len(f.columns)
    cmatc_df = np.log1p(m[cmatc_cols].fillna(0.0).clip(lower=0.0))
    f = pd.concat([f, cmatc_df], axis=1)

    ecg["QRSINTERV"] = pd.to_numeric(ecg["QRSINTERV"], errors="coerce").clip(40, 220)
    ecg["PRINTERV"] = pd.to_numeric(ecg["PRINTERV"], errors="coerce").clip(70, 350)
    f = f.join(_agg_long(ecg, "ECGDAY", "QRSINTERV", "ecg_qrs", ids), how="left")
    f = f.join(_agg_long(ecg, "ECGDAY", "PRINTERV", "ecg_pr", ids), how="left")

    f["vs_n_rows"] = np.log1p(vs.groupby("USUBJID").size().reindex(ids, fill_value=0).astype(float))
    f["ecog_n_rows"] = np.log1p(ecog.groupby("USUBJID").size().reindex(ids, fill_value=0).astype(float))
    f["ecg_n_rows"] = np.log1p(ecg.groupby("USUBJID").size().reindex(ids, fill_value=0).astype(float))
    f["qs1_n_rows"] = np.log1p(qs1.groupby("USUBJID").size().reindex(ids, fill_value=0).astype(float))
    f["vs_last_day"] = vs.groupby("USUBJID")["VSTESTDAY"].max().reindex(ids) if len(vs) > 0 else np.nan
    f["ecog_last_day"] = ecog.groupby("USUBJID")["ECOGDAY"].max().reindex(ids) if len(ecog) > 0 else np.nan
    f["ecg_last_day"] = ecg.groupby("USUBJID")["ECGDAY"].max().reindex(ids) if len(ecg) > 0 else np.nan
    f["has_qs1"] = f["qs1_s1_mean"].notna().astype(float)
    f["has_ecog"] = f["ecog_last"].notna().astype(float)
    f["has_ecg"] = f["ecg_hr_last"].notna().astype(float)
    f["ethnic_cauc"] = (m["ETHNIC"] == 1).astype(float)
    s2_only_cols = list(f.columns[s2_start:])

    meta = {
        "core_inv": core_inv_cols,
        "prior_inv": prior_inv_cols,
        "long_inv": long_inv_cols,
        "meddra_shared": meddra_shared_cols,
        "s2_only": s2_only_cols,
    }
    return f.loc[ids].copy(), main_df, meta


def make_domain_proxies(train_main, feat_df):
    ecog_first = feat_df["ecog_first"].to_numpy()
    pr_loc_brain = feat_df["pr_loc_brain"].to_numpy()
    ecog_ok = np.isnan(ecog_first) | (ecog_first <= 1.0)
    her2_neg = (train_main["RECSTATUS1"].isna() | (train_main["RECSTATUS1"] == 0)).to_numpy()
    er_pos = (train_main["RECSTATUS3"].isna() | (train_main["RECSTATUS3"] == 1)).to_numpy()
    no_cns = (train_main["METALOC3"].fillna(0).to_numpy() == 0) & (pr_loc_brain == 0)
    age_ok = (train_main["AGEGROUP"] <= 4).to_numpy()
    th2 = (train_main["THERAPY2"] == 1).to_numpy()
    th1 = (train_main["THERAPY1"] == 1).to_numpy()
    meno1 = (train_main["MENOSTAT"] == 1).to_numpy()
    age_yng = (train_main["AGEGROUP"] <= 2).to_numpy()
    complete = (
        feat_df["wt_last"].notna().to_numpy()
        & feat_df["ecog_last"].notna().to_numpy()
        & feat_df["ecg_hr_last"].notna().to_numpy()
        & feat_df["qs1_s1_mean"].notna().to_numpy()
    )
    return {
        "all": np.ones(len(train_main), dtype=bool),
        "rct_elig": ecog_ok & her2_neg & er_pos & no_cns & age_ok,
        "complete": complete,
        "rct_nsai": ecog_ok & her2_neg & er_pos & no_cns & age_ok & th2,
        "young_premeno": meno1 | age_yng,
        "fulvestrant": th1,
    }
