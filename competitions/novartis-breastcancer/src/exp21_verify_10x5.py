"""Exp 21: High-repeat 10x5-fold (=50 folds) verification of V3 vs V5 (gems_5 vs gems_7) + cont_only_clip + LOSO heavy-L2.
Ensures zero seed-noise artifacts before packing Sub 4, Sub 5, Sub 6.
"""
import os, sys, time, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
warnings.filterwarnings("ignore")

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))
import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from features_v4 import add_v4_features
from exp18_v5_breakthrough import prep_v5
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
    "therapy_fulv", "therapy_nsai", "therapy_sai", "therapy_chemo", "ae_action_1", "ae_action_2",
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
gems_5 = ["v4_wt_ontx_pct", "v4_grade_x_pr_neg", "v4_wt_slope30", "v4_ecg_rr_mean_dd", "v4_et_cls4_decay_3y"]
gems_7 = gems_5 + ["v4_ps_resid_no", "v4_score1_mean"]

fs_v3_n = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin)
fs_v3_r = uniq(fs_v3_n + cnt_cols + v3_med)
fs_v5_n = uniq(fs_v3_n + gems_5)
fs_v5_r = uniq(fs_v3_r + gems_5)
fs_v5_7n = uniq(fs_v3_n + gems_7)
fs_v5_7r = uniq(fs_v3_r + gems_7)

splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=10, seed=42)
flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]
sw_cmp = np.where(proxies["complete"], 1.6, 1.0)
sw_rct = np.where(proxies["rct_elig"], 1.8, 1.0)

def run10(nm, cols, prep_mode="v5", a=0.6, sw=None, dist="logistic"):
    t0 = time.time()
    reps = np.zeros((10, len(T)))
    for fi, (r, ti, vi) in enumerate(flat):
        if prep_mode == "sub3":
            Xtr, Xva, _ = s2.preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_tr.iloc[:1], cols, "std", 0.01)
        elif prep_mode == "v5":
            Xtr, Xva = prep_v5(feat_tr.iloc[ti], feat_tr.iloc[vi], cols, "std", 0.01, 8.0)
        elif prep_mode == "v5_rg":
            Xtr, Xva = prep_v5(feat_tr.iloc[ti], feat_tr.iloc[vi], cols, "rankgauss", 0.01, 8.0, seed=42 + fi)
        w = s2.fit_aft_ridge(Xtr, T[ti], E[ti], dist, a, 99.0) if sw is None else s2.fit_aft_weighted(Xtr, T[ti], E[ti], sw[ti], a, 99.0)
        reps[r, vi] = Xva @ w
    rep_cs = [concordance_index(T, E, reps[r]) for r in range(10)]
    v = np.mean([to_zscore(reps[r]) for r in range(10)], axis=0)
    print(f"  {nm:30s} | mean10={np.mean(rep_cs):.4f}+-{np.std(rep_cs):.4f} | bag all={concordance_index(T,E,v):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],v[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],v[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],v[proxies['rct_nsai']]):.4f} yng={concordance_index(T[proxies['young_premeno']],E[proxies['young_premeno']],v[proxies['young_premeno']]):.4f} fulv={concordance_index(T[proxies['fulvestrant']],E[proxies['fulvestrant']],v[proxies['fulvestrant']]):.4f} [{time.time()-t0:.1f}s]", flush=True)
    return reps

print("=== 10x5-fold (50 folds!) Verification ===")
r_v3_s3 = run10("V3_nocnt sub3_clip (a=0.6)", fs_v3_n, "sub3", 0.6)
r_v3_r_s3 = run10("V3_reg sub3_clip (a=0.5)", fs_v3_r, "sub3", 0.5)
r_v3_c = run10("V3_nocnt cont_clip (a=0.6)", fs_v3_n, "v5", 0.6)
r_v3_r_c = run10("V3_reg cont_clip (a=0.5)", fs_v3_r, "v5", 0.5)
r_v5_n = run10("V5_5g_nocnt (a=0.6)", fs_v5_n, "v5", 0.6)
r_v5_r = run10("V5_5g_reg (a=0.5)", fs_v5_r, "v5", 0.5)
r_v5_7n = run10("V5_7g_nocnt (a=0.6)", fs_v5_7n, "v5", 0.6)
r_v5_7r = run10("V5_7g_reg (a=0.5)", fs_v5_7r, "v5", 0.5)
r_v5_a14 = run10("V5_5g_nocnt (a=1.4 heavyL2)", fs_v5_n, "v5", 1.4)
r_v5_cmp = run10("V5_5g_nocnt cmpw1.6", fs_v5_n, "v5", 0.6, sw=sw_cmp)
r_v5_t3 = run10("V5_5g_nocnt t3 (a=0.6)", fs_v5_n, "v5", 0.6, dist="t3")

# Paired win rate across the 10 repeats: V5_5g_nocnt vs V3_nocnt_sub3
diffs_5 = [concordance_index(T, E, r_v5_n[r]) - concordance_index(T, E, r_v3_s3[r]) for r in range(10)]
diffs_c = [concordance_index(T, E, r_v3_c[r]) - concordance_index(T, E, r_v3_s3[r]) for r in range(10)]
diffs_g = [concordance_index(T, E, r_v5_n[r]) - concordance_index(T, E, r_v3_c[r]) for r in range(10)]
diffs_7 = [concordance_index(T, E, r_v5_7n[r]) - concordance_index(T, E, r_v5_n[r]) for r in range(10)]
print(f"\nPaired 10-repeat wins (V3 cont_clip vs sub3_clip): {sum(d>0 for d in diffs_c)}/10 | mean delta={np.mean(diffs_c):+.4f}")
print(f"Paired 10-repeat wins (V5_5g vs V3 cont_clip):     {sum(d>0 for d in diffs_g)}/10 | mean delta={np.mean(diffs_g):+.4f}")
print(f"Paired 10-repeat wins (V5_5g vs V3 sub3_clip):     {sum(d>0 for d in diffs_5)}/10 | mean delta={np.mean(diffs_5):+.4f}")
print(f"Paired 10-repeat wins (V5_7g vs V5_5g):            {sum(d>0 for d in diffs_7)}/10 | mean delta={np.mean(diffs_7):+.4f}")

# Quick CPU benchmark of spectral Poly2 + gap-weighted pairwise ridge (1 fold!)
ti, vi = splits[0][0]
Xtr, Xva = prep_v5(feat_tr.iloc[ti], feat_tr.iloc[vi], fs_v5_n, "std", 0.01, 8.0)
tc0 = time.time()
Zt, Zv, _ = s2.spectral_map(Xtr, Xva, Xva[:1], "poly2", 1.0, 190)
tc1 = time.time()
ev_idx = np.where(E[ti] == 1)[0]
cm = ((T[ti][ev_idx, None] < T[ti][None, :]) | ((T[ti][ev_idx, None] == T[ti][None, :]) & (E[ti][None, :] == 0))).astype(np.float32)
ts_ = np.maximum(T[ti] - 99.0, 1.0)
cm *= (np.maximum(np.log(ts_[None, :] / ts_[ev_idx, None]), 1e-3) ** 0.35).astype(np.float32)
inv_p = 1.0 / max(float(cm.sum()), 1.0)
n_f, p_f = Zt.shape
def lg(w):
    r_ = (Zt @ w).astype(np.float32)
    d_ = r_[ev_idx, None] - r_[None, :]
    loss = float(np.sum(np.logaddexp(0.0, -d_) * cm, dtype=np.float64)) * inv_p + 0.5 * 0.02 * float(np.dot(w, w))
    sig = expit(-d_) * cm
    dr = np.zeros(n_f, dtype=np.float64)
    dr[ev_idx] -= sig.sum(1, dtype=np.float64); dr += sig.sum(0, dtype=np.float64)
    return loss, (Zt.T @ dr) * inv_p + 0.02 * w
minimize(lg, np.zeros(p_f), jac=True, method="L-BFGS-B", options={"maxiter": 60})
tc2 = time.time()
print(f"\nCPU 1-fold timing: spectral_map={tc1-tc0:.2f}s, gap_pairwise_ridge={tc2-tc1:.2f}s (40 folds ~ {(tc2-tc0)*40:.0f}s)")
