import json, os

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sub1_path = os.path.join(BASE, "notebooks", "sub1", "novartis_sub1.py")
with open(sub1_path, "r", encoding="utf-8") as f:
    sub1_lines = f.read().splitlines()

# Extract reusable core from sub1 (lines 1..592, right before def main())
core = "\n".join(sub1_lines[:592])

# Update docstring, imports, and N_SPLITS/N_REPEATS
old_imp = """from sklearn.kernel_ridge import KernelRidge
from catboost import CatBoostRegressor"""
new_imp = """from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from catboost import CatBoostRegressor, CatBoostClassifier
import xgboost as xgb"""
assert old_imp in core, "import anchor missing"
core = core.replace(old_imp, new_imp, 1)

core = core.replace("N_SPLITS = 10\nN_REPEATS = 5", "N_SPLITS = 5\nN_REPEATS = 5", 1)
core = core.replace("| Sub 1", "| Sub 2 (Two-Head Domain-Shift V3 Ensemble)", 1)

# Add V3 features + survival helpers + main()
tail = r'''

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
    print(f"Feature sets: nocnt={len(fs_nocnt)}, tnoecg={len(fs_tnoecg)}, qolv3={len(fs_qolv3)}, noecgv3={len(fs_noecgv3)}, ecg={len(ecg_shared)}, vs_exp={len(vs_expert)}", flush=True)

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

    # Two-Head Domain-Shift Weights (normalized to sum to 1.0 each)
    # Registry head (STUDYTYPE=2): 61% linear/kernel + 28% diverse trees + 7% ECG + 4% VS experts
    w_reg = {
        "aft_logi_qolv3": 0.11, "aft_logi_nocnt": 0.08, "aft_logi_nocnt_rg": 0.05,
        "aft_t3_nocnt": 0.05, "aft_norm_nocnt": 0.03, "aft_weib_nocnt": 0.02,
        "aft_rct_w": 0.03, "cox_nocnt": 0.03, "rank_nocnt": 0.03, "ipcw_lr_nocnt": 0.03,
        "kaft_p2_qolv3": 0.08, "kaft_p2_nocnt": 0.03, "kaft_p2_nocnt_rg": 0.02,
        "kaft_rbf_nocnt_s0": 0.02, "kcox_p2_nocnt": 0.01,
        "cb_aft_norm_r": 0.06, "cb_aft_norm_t": 0.05, "cb_aft_logi_t": 0.03,
        "ipcw_cb_t": 0.05, "dthaz_cb_t": 0.04, "xgb_cox_d2_t": 0.02,
        "ipcw_et_t": 0.02, "et_mart_t": 0.01,
        "exp_ecg_a50": 0.07, "exp_vs_a80": 0.04,
    }
    # Trial head (STUDYTYPE=1): 45% strictly trial-safe linear/kernel (incl. RCT-weighted AFT) + 44% bounded trees + 7% ECG + 4% VS experts
    w_trial = {
        "aft_logi_nocnt": 0.09, "aft_logi_nocnt_rg": 0.04, "aft_t3_nocnt": 0.04,
        "aft_norm_nocnt": 0.02, "aft_weib_nocnt": 0.02, "aft_rct_w": 0.06,
        "cox_nocnt": 0.04, "rank_nocnt": 0.03, "ipcw_lr_nocnt": 0.03,
        "kaft_p2_nocnt": 0.04, "kaft_rbf_nocnt_s0": 0.02, "kaft_lap_tnoecg_s0": 0.02,
        "cb_aft_norm_t": 0.10, "cb_aft_logi_t": 0.05,
        "ipcw_cb_t": 0.09, "dthaz_cb_t": 0.07, "ipcw_et_t": 0.04,
        "xgb_cox_d2_t": 0.04, "xgb_cox_d1_t": 0.02, "et_mart_t": 0.03,
        "exp_ecg_a50": 0.07, "exp_vs_a80": 0.04,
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
                acc += w * to_rank01(test_acc[nm][mk])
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
'''

sub2_code = core + tail
sub2_dir = os.path.join(BASE, "notebooks", "sub2")
os.makedirs(sub2_dir, exist_ok=True)
sub2_py = os.path.join(sub2_dir, "novartis_sub2.py")
with open(sub2_py, "w", encoding="utf-8", newline="\n") as f:
    f.write(sub2_code)
print(f"Wrote {sub2_py} ({len(sub2_code.splitlines())} lines)")

# Pack into .ipynb + kernel-metadata.json (UTF-8 without BOM, matching id & title slug!)
import nbformat
nb = nbformat.v4.new_notebook(
    cells=[
        nbformat.v4.new_markdown_cell("# Novartis Breast Cancer — Sub 2: Two-Head Domain-Shift V3 Ensemble\n25-fold (5x5) Stratified CV bagging across 27 diverse survival models (Parametric AFT, RCT-weighted AFT, Spectral Kernel AFT/Cox, IPCW Multi-Horizon, Discrete-Time Hazard, CatBoost AFT, XGBoost Cox, ExtraTrees Martingale, ECG & VS orthogonal experts) with dedicated `STUDYTYPE=1` (trial-safe) and `STUDYTYPE=2` (registry) rank-blend heads."),
        nbformat.v4.new_code_cell(sub2_code),
    ],
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
)
nb_dir = os.path.join(BASE, "notebooks", "sub2_nb")
os.makedirs(nb_dir, exist_ok=True)
nb_path = os.path.join(nb_dir, "novartis_sub2.ipynb")
nbformat.write(nb, nb_path)

meta = {
    "id": "akhilchintu987/novartis-bc-v2-twohead-aft-trees-ensemble",
    "title": "novartis-bc-v2-twohead-aft-trees-ensemble",
    "code_file": "novartis_sub2.ipynb",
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
with open(os.path.join(nb_dir, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(meta, f, indent=2)
print(f"Packed {nb_path} + kernel-metadata.json")
