"""Generate standalone, offline-safe, Kaggle-ready Sub 4, Sub 5, and Sub 6 notebooks.
All 3 include:
  - Same-day deduplication in longitudinal feature aggregation (protects against STUDYTYPE=1 triplicate ECGs)
  - V5 cont-only clipping (median impute first; quantile-clip ONLY continuous cols with nunique > 5; z-clip [-8, 8])
    so 14 rare critical oncology risk factors (metaloc3, any_cns, er_neg, therapy_chemo, etc.) are preserved
  - 5 verified V5 biological gems (+0.0042 total vs Sub 3, 10/10 repeats on 10x5-fold CV):
      v4_wt_ontx_pct, v4_grade_x_pr_neg, v4_wt_slope30, v4_ecg_rr_mean_dd, v4_et_cls4_decay_3y
  - Reused spectral RKHS kernel maps + fast gap-weighted pairwise ranking, ElasticNet AFT, Spline AFT,
    heavy-L2 (a=1.4, 2.5) domain-shift AFT/Cox, complete-modality upweighted (cmpw=1.6x) AFT/Kernel
  - Strict USUBJID alignment to sample_submission.csv + zero internet + UTF-8 without BOM metadata.
"""
import json
import os
import nbformat

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
SUB3_PY = os.path.join(BASE, "notebooks", "sub3", "novartis_sub3.py")


def build_core_code():
    """Return the upgraded V5 standalone Python module body (parameterized by PRESET placeholder)."""
    code = open(SUB3_PY, "r", encoding="utf-8").read()

    # 1. Update imports (add norm, SplineTransformer, lightgbm)
    old_imp = "from scipy.stats import rankdata, t as student_t\nfrom sklearn.model_selection import StratifiedKFold\nfrom sklearn.preprocessing import QuantileTransformer"
    new_imp = "from scipy.stats import rankdata, norm, t as student_t\nfrom sklearn.model_selection import StratifiedKFold\nfrom sklearn.preprocessing import QuantileTransformer, SplineTransformer"
    assert old_imp in code
    code = code.replace(old_imp, new_imp, 1)

    old_xgb = "import xgboost as xgb"
    new_xgb = "import xgboost as xgb\nimport lightgbm as lgb"
    assert old_xgb in code
    code = code.replace(old_xgb, new_xgb, 1)

    # 2. Same-day deduplication inside _agg_long (protects against STUDYTYPE=1 triplicate ECGs)
    old_agg = '    sub = sub.sort_values(["USUBJID", day_col])\n    g = sub.groupby("USUBJID")[val_col]'
    new_agg = '    sub[day_col] = pd.to_numeric(sub[day_col], errors="coerce")\n    sub = sub.dropna(subset=[day_col]).groupby(["USUBJID", day_col], as_index=False)[val_col].mean()\n    if len(sub) == 0:\n        for s in sufs:\n            base[f"{prefix}_{s}"] = np.nan\n        return base\n    sub = sub.sort_values(["USUBJID", day_col])\n    g = sub.groupby("USUBJID")[val_col]'
    assert old_agg in code
    code = code.replace(old_agg, new_agg, 1)

    # 3. Replace preprocess_fold with V5 cont-only clipping (preserves rare binary oncology risk factors!)
    old_prep_start = code.index("def preprocess_fold(")
    old_prep_end = code.index("def fit_cox_ridge(")
    new_prep = '''def preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, scale="std", clip_q=0.01, seed=42, z_clip=8.0):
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


'''
    code = code[:old_prep_start] + new_prep + code[old_prep_end:]

    # 4. Append the 5 verified V5 biological gems + deduped ECG extensions in add_v5_features
    old_ret = "    # Replace any inf with NaN\n    f = f.replace([np.inf, -np.inf], np.nan)\n    return f.loc[ids].copy()"
    new_ret = """    # Replace any inf with NaN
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
    \"\"\"Append the 5 strictly trial-safe, 10/10-verified V5 biological features + shared ECG extras.\"\"\"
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
    return f.loc[ids].copy()"""
    assert old_ret in code
    code = code.replace(old_ret, new_ret, 1)

    # 5. Replace main() with clean, fast V5 two-head main()
    main_idx = code.index("def main():")
    new_main = '''def _apply_blend(pred_dict, wd, mode="zscore"):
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
    fs_r = uniq(fs_n + cnt_cols + v3_med)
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
    print(f"\\n=== {N_REPEATS}x{N_SPLITS}-fold CV Results ({PRESET_NAME}) ===", flush=True)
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
    print(f"\\nWrote {out_path} ({len(sub)} rows, std={sub['prediction'].std():.4f}, tie_rate={tie_rate:.4f}) in {time.time() - t_start:.1f}s", flush=True)
    print(sub.head(8).to_string(index=False), flush=True)

    oof_out = os.environ.get("NBC_OOF_OUT", "")
    if oof_out:
        np.savez(oof_out, **{k: v for k, v in oof_avg.items()})


if __name__ == "__main__":
    main()
'''
    return code[:main_idx] + new_main


W_PEAK_REG = {
    "kaft_p2_r_rg": 0.14, "kaft_p2_r": 0.08, "kaft_p2_r_a0.01": 0.06,
    "kaft_p2_n": 0.10, "kaft_p2_n_cmpw": 0.08, "kaft_p2_n_rg": 0.06,
    "kaft_rbf_r": 0.04, "kcox_p2_n": 0.06, "kcox_p2_r": 0.04,
    "krank_p2_g0_n": 0.05, "krank_p2_g35_r_rg": 0.05,
    "aft_n_cmpw": 0.06, "aft_n_logi_a0.8": 0.05, "aft_n_t3_a0.6": 0.05,
    "aft_r_logi_a0.5": 0.04, "spline_aft_n": 0.04, "aft_enet_n": 0.03,
    "comp_kaft_p2": 0.05, "comp_aft_t3": 0.04,
    "exp_ecg_v4_a50": 0.05,
}

PRESETS = {
    "sub4": {
        "slug": "novartis-bc-v4-peak-cv-zscore",
        "title": "novartis-bc-v4-peak-cv-zscore",
        "md": "# Novartis Breast Cancer — Sub 4 (V5 Peak-CV Regularized, Winsorized z-score)\n5x8-fold (40-fold) Stratified CV bagging. Upgrades: V5 cont-only clipping (preserves 14 rare binary risk factors), 5 domain-invariant V5 biological gems (+0.0042, 10/10 repeats on 10x5 CV), same-day longitudinal deduplication, gap-weighted Poly-2 pairwise ranking, ElasticNet AFT, Spline AFT, and complete-modality upweighting. Two-head (0% counts/MedDRA on STUDYTYPE=1), 96% linear/kernel/compact + 4% ECG expert, winsorized z-score blend.",
        "n_splits": 8,
        "n_repeats": 5,
        "blend_mode": "zscore",
        "w_reg": W_PEAK_REG,
        "w_trial": {
            "kaft_p2_n": 0.14, "kaft_p2_n_cmpw": 0.12, "kaft_p2_n_rctw": 0.08, "kaft_p2_n_rg": 0.08,
            "kaft_rbf_n": 0.05, "kcox_p2_n": 0.08, "krank_p2_g0_n": 0.06, "krank_p2_g35_n_rg": 0.05,
            "aft_n_cmpw": 0.08, "aft_n_logi_a0.8": 0.07, "aft_n_logi_a1.4": 0.06, "aft_n_t3_a0.6": 0.06,
            "aft_n_weib_a0.7": 0.03, "spline_aft_n": 0.05, "aft_enet_n": 0.04, "cox_n_a1.5": 0.03,
            "comp_kaft_p2": 0.06, "comp_aft_t3": 0.05, "comp_aft_logi": 0.04,
            "exp_ecg_v4_a50": 0.05,
        },
    },
    "sub5": {
        "slug": "novartis-bc-v5-twohead-bounded-tree",
        "title": "novartis-bc-v5-twohead-bounded-tree",
        "md": "# Novartis Breast Cancer — Sub 5 (V5 Two-Head Bounded-Tree STUDYTYPE=1)\n5x6-fold (30-fold) Stratified CV bagging. Peak-CV V5 linear/kernel head on STUDYTYPE=2; Trial-robust 50% bounded trees (DTHaz-CB, CB-AFT, IPCW-CB, Compact CB/XGB-Cox/XGB-AFT, LGB-IPCW — hedges Post->PreMeno shift where CB-AFT scored 0.5764 #1) + 46% heavy-L2/compact linear/kernel + 4% ECG expert on STUDYTYPE=1. Within-STUDYTYPE rank_z blend.",
        "n_splits": 6,
        "n_repeats": 5,
        "blend_mode": "rank_z",
        "w_reg": W_PEAK_REG,
        "w_trial": {
            "dthaz_cb_t": 0.11, "cb_aft_norm_t": 0.11, "ipcw_cb_t": 0.09, "comp_cb_aft": 0.07,
            "comp_xgb_cox": 0.05, "comp_xgb_aft": 0.04, "lgb_ipcw_t": 0.03,
            "aft_n_logi_a1.4": 0.08, "aft_n_logi_a2.5": 0.06, "cox_n_a2.0": 0.05,
            "kaft_p2_n_cmpw": 0.06, "kaft_p2_n_heavy": 0.05, "kcox_p2_n": 0.04,
            "comp_kaft_p2": 0.05, "comp_aft_t3": 0.04, "aft_enet_n": 0.03,
            "exp_ecg_v4_a50": 0.04,
        },
    },
    "sub6": {
        "slug": "novartis-bc-v6-shift-isolated-swing",
        "title": "novartis-bc-v6-shift-isolated-swing",
        "md": "# Novartis Breast Cancer — Sub 6 (V5 Feature-Shift Isolated Heavy-L2 + Orthogonal Swing)\n5x8-fold (40-fold) Stratified CV bagging. Peak-CV V5 on STUDYTYPE=2; on STUDYTYPE=1, strictly ablates all 7 recording-intensity counts and 7 MedDRA flags, heavily weights LOSO-winning heavy-L2 AFT (a=1.4, 2.5) + Cox (a=2.0) (mean LOSO 0.6305 vs 0.6251 Sub 3), compact 67-feat oncology view, complete/RCT reweighting, orthogonal gap-weighted Poly-2 pairwise ranking, ElasticNet AFT, Spline AFT, plus 12% bounded tree (Post->PreMeno protection) and 4% ECG expert. Probit-rank blend.",
        "n_splits": 8,
        "n_repeats": 5,
        "blend_mode": "probit",
        "w_reg": W_PEAK_REG,
        "w_trial": {
            "aft_n_logi_a1.4": 0.12, "aft_n_logi_a2.5": 0.09, "cox_n_a2.0": 0.07,
            "aft_n_cmpw": 0.07, "aft_n_rctw": 0.05, "aft_enet_n": 0.06, "spline_aft_n": 0.05,
            "kaft_p2_n_heavy": 0.08, "kaft_p2_n_cmpw": 0.07, "kaft_p2_n_rctw": 0.05,
            "kcox_p2_n": 0.06, "krank_p2_g35_n_rg": 0.07, "krank_p2_g0_n": 0.04,
            "comp_kaft_p2": 0.07, "comp_aft_t3": 0.05,
            "cb_aft_norm_t": 0.06, "dthaz_cb_t": 0.04, "ipcw_cb_t": 0.04,
            "exp_ecg_v4_a50": 0.04,
        },
    },
}


def main():
    core = build_core_code()
    for name, cfg in PRESETS.items():
        cfg_block = (
            f"PRESET_NAME = {name!r}\n"
            f"N_SPLITS = {cfg['n_splits']}\n"
            f"N_REPEATS = {cfg['n_repeats']}\n"
            f"SEED = 42\n"
            f"BLEND_MODE = {cfg['blend_mode']!r}\n"
            f"W_REG = {json.dumps(cfg['w_reg'], indent=4)}\n"
            f"W_TRIAL = {json.dumps(cfg['w_trial'], indent=4)}\n"
        )
        code = core.replace("N_SPLITS = 8\nN_REPEATS = 5\nSEED = 42\n", cfg_block, 1)
        code = code.replace(
            "| Sub 3 (5x8 Two-Head V3 + Compact Universal Oncology View)",
            f"| {name.upper()} ({cfg['slug']})",
            1,
        )

        py_dir = os.path.join(BASE, "notebooks", name)
        os.makedirs(py_dir, exist_ok=True)
        py_path = os.path.join(py_dir, f"novartis_{name}.py")
        with open(py_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(code)

        nb_dir = os.path.join(BASE, "notebooks", f"{name}_nb")
        os.makedirs(nb_dir, exist_ok=True)
        nb = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_markdown_cell(cfg["md"]),
                nbformat.v4.new_code_cell(code),
            ],
            metadata={
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.10.0"},
            },
        )
        nbformat.write(nb, os.path.join(nb_dir, f"novartis_{name}.ipynb"))
        meta = {
            "id": f"akhilchintu987/{cfg['slug']}",
            "title": cfg["title"],
            "code_file": f"novartis_{name}.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "false",
            "enable_tpu": "false",
            "enable_internet": "false",
            "dataset_sources": [],
            "competition_sources": ["novartis-breastcancer"],
            "kernel_sources": [],
            "model_sources": [],
        }
        # UTF-8 without BOM
        with open(os.path.join(nb_dir, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(meta, f, indent=2)
        print(f"Built {py_path} ({len(code.splitlines())} lines) + {nb_dir}/ (meta UTF-8 no BOM)")


if __name__ == "__main__":
    main()
