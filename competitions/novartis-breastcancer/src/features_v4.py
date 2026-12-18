"""V4 domain-invariant clinical & longitudinal feature extensions (<= Day 99).
Key upgrades over V3:
  - Same-day deduplication on longitudinal tables (protects against STUDYTYPE=1 triplicate ECGs)
  - Diagnosis-normalized prior therapy timeline ratios (dur/dfi, start/dfi, end/dfi, distinct drug classes)
  - Complete PriorMED (classes 1 & 4), PriorRAD (RADIOLOC=6, count, duration), PriorSUR (count, resid=0)
  - Clinical interaction terms (liver x prior_recency/young/grade, grade x pr_neg, ecog x shock, bone_only x denovo)
  - Longitudinal trajectories: ECOG trapezoidal TWA/slope/recovery, VS slopes & nadir/peak & on-tx weight %,
    ECG QTcF >= 450/480 & on-tx QTcF prolongation (ribociclib PK exposure proxy), individual QS1/QS2 scores.
"""
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _safe_read(path, cols):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        return df
    return pd.DataFrame(columns=cols)


def _dedup_same_day(df, day_col, num_cols):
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


def _slope30(days, vals):
    m = np.isfinite(days) & np.isfinite(vals)
    d, v = days[m], vals[m]
    if len(d) < 2 or (d.max() - d.min()) < 7.0:
        return np.nan
    dm = d - d.mean()
    den = float(np.dot(dm, dm))
    return float(np.dot(dm, v - v.mean()) / den) * 30.0 if den > 1e-8 else np.nan


def _twa_ecog(days, vals):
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


def _nanmean(arrs):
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
    pm = _safe_read(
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
    pr = _safe_read(os.path.join(sub_dir, "PriorRAD.csv"), ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"])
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

    ps = _safe_read(os.path.join(sub_dir, "PriorSUR.csv"), ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"])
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
    ecog = _safe_read(os.path.join(sub_dir, "ECOG.csv"), ["USUBJID", "ECOGDAY", "ECOG"])
    ecog["USUBJID"] = ecog["USUBJID"].astype(str)
    ecog = ecog[ecog["USUBJID"].isin(ids)].copy()
    ecog = _dedup_same_day(ecog, "ECOGDAY", ["ECOG"])
    for c in ["v4_ecog_slope30", "v4_ecog_std", "v4_ecog_twa", "v4_ecog_recovered"]:
        new[c] = np.full(len(ids), np.nan, dtype=float)
    if len(ecog) > 0:
        ecog["ECOG"] = ecog["ECOG"].clip(0, 4)
        ecog["ECOGDAY"] = ecog["ECOGDAY"].clip(-365, 99)
        ecog = ecog.sort_values(["USUBJID", "ECOGDAY"])
        sl = ecog.groupby("USUBJID").apply(lambda x: _slope30(x["ECOGDAY"].to_numpy(float), x["ECOG"].to_numpy(float)), include_groups=False)
        twa = ecog.groupby("USUBJID").apply(lambda x: _twa_ecog(x["ECOGDAY"].to_numpy(float), x["ECOG"].to_numpy(float)), include_groups=False)
        sd_e = ecog.groupby("USUBJID")["ECOG"].std()
        mx_e = ecog.groupby("USUBJID")["ECOG"].max()
        ls_e = ecog.groupby("USUBJID")["ECOG"].last()
        new["v4_ecog_slope30"] = sl.reindex(ids).to_numpy(float)
        new["v4_ecog_twa"] = twa.reindex(ids).to_numpy(float)
        new["v4_ecog_std"] = sd_e.reindex(ids).to_numpy(float)
        new["v4_ecog_recovered"] = ((mx_e - ls_e) > 0.25).reindex(ids).astype(float).where(mx_e.reindex(ids).notna()).to_numpy(float)

    # 4. Same-day deduped VS trajectories (slopes, nadir/peak, on-tx weight %)
    vs = _safe_read(os.path.join(sub_dir, "VS.csv"), ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
    vs["USUBJID"] = vs["USUBJID"].astype(str)
    vs = vs[vs["USUBJID"].isin(ids)].copy()
    vs = _dedup_same_day(vs, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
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
                sl = sv.groupby("USUBJID").apply(lambda x: _slope30(x["VSTESTDAY"].to_numpy(float), x[col].to_numpy(float)), include_groups=False)
                new[f"v4_{tag}_slope30"] = sl.reindex(ids).to_numpy(float)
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
    ecg = _safe_read(os.path.join(sub_dir, "ECG.csv"), ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT"])
    ecg["USUBJID"] = ecg["USUBJID"].astype(str)
    ecg = ecg[ecg["USUBJID"].isin(ids)].copy()
    ecg = _dedup_same_day(ecg, "ECGDAY", ["QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT"])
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
            new["v4_ecg_qtcf_slope30"] = sq.groupby("USUBJID").apply(lambda x: _slope30(x["ECGDAY"].to_numpy(float), x["qtcf_c"].to_numpy(float)), include_groups=False).reindex(ids).to_numpy(float)

    new["v4_fused_hr_mean"] = _nanmean([f["hr_mean"].to_numpy(float), ecg_hr_mean])

    # 6. Same-day deduped QoL (individual SCORE1..5 mean/last + delta)
    qs1 = _safe_read(os.path.join(sub_dir, "QS1.csv"), ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"])
    qs1["USUBJID"] = qs1["USUBJID"].astype(str)
    qs1 = _dedup_same_day(qs1[qs1["USUBJID"].isin(ids)], "QSDAY", ["SCORE1", "SCORE2", "SCORE3"])
    qs2 = _safe_read(os.path.join(sub_dir, "QS2.csv"), ["USUBJID", "QSDAY", "SCORE4", "SCORE5"])
    qs2["USUBJID"] = qs2["USUBJID"].astype(str)
    qs2 = _dedup_same_day(qs2[qs2["USUBJID"].isin(ids)], "QSDAY", ["SCORE4", "SCORE5"])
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
