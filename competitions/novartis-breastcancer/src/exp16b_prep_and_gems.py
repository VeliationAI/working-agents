"""Exp 16b: Fast preprocessing ablation (exp10b 0.6609 vs sub3 0.6595) + remaining V4 biological gem scan."""
import os, sys, time, warnings
import numpy as np
import pandas as pd
os.environ["OMP_NUM_THREADS"] = "2"
warnings.filterwarnings("ignore")

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))
import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from features_v4 import add_v4_features
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore

DATA_DIR = os.path.join(BASE, "data")
feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
feat_tr = s2.add_v3_features(feat_tr, main_tr, DATA_DIR, "train")
feat_tr = add_v4_features(feat_tr, main_tr, DATA_DIR, "train")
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
qol_d = uniq(["qol_comp_risk", "qol_comp_risk_first", "qol_comp_risk_last", "qol_comp_risk_delta", "qol_func_mean", "qol_symp_mean"])
v3_clin = uniq([
    "v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_cls4",
    "v3_last_et_dur_log", "v3_last_et_prog", "v3_et_span_log", "v3_ch_before_et",
    "v3_pr_ln", "v3_pr_breast", "v3_pr_palliative", "v3_ecog_ewm60", "v3_ecog_max_d30",
])
v3_med = uniq([c for c in feat_tr.columns if c.startswith("v3_") and c.endswith("_bin")])
fs_nocnt = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin)
fs_reg = uniq(fs_nocnt + cnt_cols + v3_med)

splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=4, seed=42)
flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

def prep_custom(Ftr, Fva, cols, mode="sub3"):
    A = Ftr[cols].to_numpy(float, copy=True)
    B = Fva[cols].to_numpy(float, copy=True)
    ma, mb = ~np.isfinite(A), ~np.isfinite(B)
    if mode == "sub3":
        lo = np.nanquantile(A, 0.01, 0); hi = np.nanquantile(A, 0.99, 0)
        A = np.where(ma, np.nan, np.clip(A, lo, hi)); B = np.where(mb, np.nan, np.clip(B, lo, hi))
        med = np.where(np.isfinite(np.nanmedian(A, 0)), np.nanmedian(A, 0), 0.0)
        A = np.where(ma, med, A); B = np.where(mb, med, B)
        mu = A.mean(0); sd = np.where(A.std(0) > 1e-8, A.std(0), 1.0)
        return np.clip((A - mu)/sd, -5, 5), np.clip((B - mu)/sd, -5, 5)
    elif mode == "exp10b":
        med = np.where(np.isfinite(np.nanmedian(A, 0)), np.nanmedian(A, 0), 0.0)
        A = np.where(ma, med, A); B = np.where(mb, med, B)
        lo = np.quantile(A, 0.01, 0); hi = np.quantile(A, 0.99, 0)
        A = np.clip(A, lo, hi); B = np.clip(B, lo, hi)
        mu = A.mean(0); sd = np.where(A.std(0) > 1e-8, A.std(0), 1.0)
        return (A - mu)/sd, (B - mu)/sd
    elif mode == "exp10b_z8":
        X, Y = prep_custom(Ftr, Fva, cols, "exp10b")
        return np.clip(X, -8, 8), np.clip(Y, -8, 8)
    elif mode == "cont_only_clip":
        med = np.where(np.isfinite(np.nanmedian(A, 0)), np.nanmedian(A, 0), 0.0)
        A = np.where(ma, med, A); B = np.where(mb, med, B)
        for j in range(A.shape[1]):
            if len(np.unique(A[:, j])) > 5:
                lo, hi = np.quantile(A[:, j], [0.01, 0.99])
                A[:, j] = np.clip(A[:, j], lo, hi); B[:, j] = np.clip(B[:, j], lo, hi)
        mu = A.mean(0); sd = np.where(A.std(0) > 1e-8, A.std(0), 1.0)
        return np.clip((A - mu)/sd, -8, 8), np.clip((B - mu)/sd, -8, 8)
    elif mode == "no_clip":
        med = np.where(np.isfinite(np.nanmedian(A, 0)), np.nanmedian(A, 0), 0.0)
        A = np.where(ma, med, A); B = np.where(mb, med, B)
        mu = A.mean(0); sd = np.where(A.std(0) > 1e-8, A.std(0), 1.0)
        return (A - mu)/sd, (B - mu)/sd

def eval_aft(nm, cols, mode="sub3", a=0.6):
    reps = np.zeros((4, len(T)))
    for r, ti, vi in flat:
        Xtr, Xva = prep_custom(feat_tr.iloc[ti], feat_tr.iloc[vi], cols, mode)
        reps[r, vi] = Xva @ s2.fit_aft_ridge(Xtr, T[ti], E[ti], "logistic", a, 99.0)
    v = np.mean([to_zscore(reps[r]) for r in range(4)], axis=0)
    print(f"  {nm:30s} | all={concordance_index(T,E,v):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],v[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],v[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],v[proxies['rct_nsai']]):.4f} yng={concordance_index(T[proxies['young_premeno']],E[proxies['young_premeno']],v[proxies['young_premeno']]):.4f} fulv={concordance_index(T[proxies['fulvestrant']],E[proxies['fulvestrant']],v[proxies['fulvestrant']]):.4f}", flush=True)

print("=== 1. Preprocessing Mode Comparison (AFT-Logistic, a=0.5, fs_reg) ===")
for m in ["sub3", "exp10b", "exp10b_z8", "cont_only_clip", "no_clip"]:
    eval_aft(f"reg_{m}", fs_reg, m, 0.5)
for m in ["sub3", "exp10b", "exp10b_z8", "cont_only_clip"]:
    eval_aft(f"nocnt_{m}", fs_nocnt, m, 0.6)

print("\n=== 2. Remaining V4 Biological Candidate Scan (on top of fs_nocnt, exp10b_z8, a=0.6) ===")
eval_aft("BASE_nocnt", fs_nocnt, "exp10b_z8", 0.6)
cands = [
    "v4_wt_ontx_pct", "v4_grade_x_pr_neg", "v4_wt_slope30", "v4_hr_slope30", "v4_sbp_slope30", "v4_pp_slope30",
    "v4_wt_nadir_peak", "v4_hr_nadir_peak", "v4_fused_hr_mean",
    "v4_ecog_x_shock", "v4_pp_over_age", "v4_grade_x_pm_rec", "v4_fulv_x_pm_rec", "v4_ae_x_ecog",
    "v4_et_tot_dur_over_dx", "v4_pm_dur_over_dx", "v4_pm_last_end_over_dx", "v4_et_cls1_decay_3y", "v4_et_cls4_decay_3y",
    "v4_pm_set_adj", "v4_pm_resp_cr", "v4_pm_resp_best", "v4_ps_resid_no",
    "v4_ecg_qtcf_mean_dd", "v4_ecg_rr_mean_dd", "v4_ecg_qtcat_gt1", "v4_qtcf_prolong_30",
    "v4_ch_dur_log", "v4_ch_to_et_gap_log", "v4_et_before_ch", "v4_pr_n", "v4_ps_n",
    "v4_score1_mean", "v4_score2_mean", "v4_score3_mean", "v4_score4_mean", "v4_score5_mean",
]
for fc in cands:
    if fc in nonconst:
        eval_aft(f"+{fc}", fs_nocnt + [fc], "exp10b_z8", 0.6)
