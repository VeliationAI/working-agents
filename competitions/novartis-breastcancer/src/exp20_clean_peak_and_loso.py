"""Exp 20: Clean V5 blends (no noisy expert dilution) + Leave-One-Subgroup-Out (LOSO) domain-shift benchmark."""
import os, sys, time, warnings
import numpy as np
from scipy.stats import rankdata, norm

warnings.filterwarnings("ignore")

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))
import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from features_v4 import add_v4_features
from metrics import concordance_index, to_zscore

DATA_DIR = os.path.join(BASE, "data")
feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
feat_tr = s2.add_v3_features(feat_tr, main_tr, DATA_DIR, "train")
feat_tr = add_v4_features(feat_tr, main_tr, DATA_DIR, "train")
feat_full, _, _ = bf_full(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_full)

e18 = np.load(os.path.join(BASE, "models", "exp18_oofs_4x5.npz"))
def avg(x): return np.mean([to_zscore(x[r]) for r in range(x.shape[0])], axis=0)
def r01(x): return (rankdata(x) - 0.5) / len(x)
def probit(x): return norm.ppf(np.clip(r01(x), 1e-4, 1.0 - 1e-4))
def wz(x, c=3.0): return np.clip(to_zscore(x), -c, c)
def rz(x): return 0.5 * r01(x) + 0.5 * (wz(x, 3.5) / 3.0 + 0.5)

O = {k: avg(e18[k]) for k in e18.files}

def pr(nm, v):
    a = concordance_index(T, E, v)
    r = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], v[proxies["rct_elig"]])
    c = concordance_index(T[proxies["complete"]], E[proxies["complete"]], v[proxies["complete"]])
    n = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], v[proxies["rct_nsai"]])
    y = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], v[proxies["young_premeno"]])
    f = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], v[proxies["fulvestrant"]])
    print(f"  {nm:40s} | all={a:.4f} rct={r:.4f} cmp={c:.4f} nsai={n:.4f} yng={y:.4f} fulv={f:.4f}")

def blend(wd, fn=to_zscore):
    tot = sum(wd.values())
    return sum((w / tot) * fn(O[k]) for k, w in wd.items())

print("=== 1. Clean Zero-Expert & Low-Expert V5 Blends (4x5 CV) ===")
# Clean Peak-Reg (all diverse linear/kernel + compact, NO heavy noisy ECG/VS expert!)
w_clean_reg = {
    "kaft_p2_r_rg": 0.14, "kaft_p2_r": 0.08, "kaft_p2_r_a0.01": 0.06,
    "kaft_p2_n": 0.10, "kaft_p2_n_cmpw": 0.08, "kaft_p2_n_rg": 0.06,
    "kaft_rbf_r": 0.04, "kcox_p2_n": 0.06, "kcox_p2_r": 0.04,
    "krank_p2_g0_n": 0.05, "krank_p2_g35_r_rg": 0.05,
    "aft_n_cmpw": 0.06, "aft_n_logi_a0.8": 0.05, "aft_n_t3_a0.6": 0.05,
    "aft_r_logi_a0.5": 0.04, "spline_aft_n": 0.04, "aft_enet_n": 0.03,
    "comp_kaft_p2": 0.05, "comp_aft_t3": 0.04,
}
w_clean_reg_4ecg = {**w_clean_reg, "exp_ecg_v4_a50": 0.05}
w_clean_reg_4ecg_4tree = {**w_clean_reg, "exp_ecg_v4_a50": 0.05, "dthaz_cb_t": 0.025, "cb_aft_norm_t": 0.025}

# Clean Strictly No-Count / No-MedDRA (zero count cols, zero MedDRA!)
w_clean_nocnt = {
    "kaft_p2_n": 0.14, "kaft_p2_n_cmpw": 0.12, "kaft_p2_n_rctw": 0.08, "kaft_p2_n_rg": 0.08,
    "kaft_rbf_n": 0.05, "kcox_p2_n": 0.08, "krank_p2_g0_n": 0.06, "krank_p2_g35_n_rg": 0.05,
    "aft_n_cmpw": 0.08, "aft_n_logi_a0.8": 0.07, "aft_n_logi_a1.4": 0.05, "aft_n_t3_a0.6": 0.06,
    "aft_n_weib_a0.7": 0.03, "spline_aft_n": 0.05, "aft_enet_n": 0.04, "cox_n_a1.5": 0.03,
    "comp_kaft_p2": 0.06, "comp_aft_t3": 0.05, "comp_aft_logi": 0.04,
}
w_clean_nocnt_4ecg = {**w_clean_nocnt, "exp_ecg_v4_a50": 0.05}

# Heavy-L2 + Compact + No-Count (max domain-shift stability!)
w_shift_iso = {
    "kaft_p2_n_cmpw": 0.14, "kaft_p2_n_rctw": 0.10, "kcox_p2_n": 0.10,
    "krank_p2_g35_n_rg": 0.08, "krank_p2_g0_n": 0.06,
    "aft_n_logi_a1.4": 0.12, "aft_n_cmpw": 0.10, "aft_n_rctw": 0.08,
    "aft_enet_n": 0.08, "aft_n_t3_a0.6": 0.06, "cox_n_a1.5": 0.06,
    "comp_kaft_p2": 0.10, "comp_aft_t3": 0.08, "comp_aft_logi": 0.06,
    "exp_ecg_v4_a50": 0.05,
}

# Pure Equal-Weight Top-10 Diverse Families (0 tuned weights!)
w_eq10 = {k: 0.10 for k in [
    "kaft_p2_r_rg", "kaft_p2_n_cmpw", "kaft_rbf_r", "kcox_p2_n", "krank_p2_g35_r_rg",
    "aft_n_cmpw", "aft_n_t3_a0.6", "spline_aft_n", "aft_enet_n", "comp_kaft_p2",
]}

for nm, wd in [
    ("clean_reg (0 exp, 0 tree)", w_clean_reg),
    ("clean_reg + 4% ecg", w_clean_reg_4ecg),
    ("clean_reg + 4% ecg + 4% tree", w_clean_reg_4ecg_4tree),
    ("clean_nocnt (0 cnt, 0 med, 0 exp)", w_clean_nocnt),
    ("clean_nocnt + 4% ecg", w_clean_nocnt_4ecg),
    ("shift_iso (heavy L2 + compact + nocnt)", w_shift_iso),
    ("eq10_diverse (uniform weights)", w_eq10),
]:
    print(f"--- {nm} ---")
    for tn, tf in [("zscore", to_zscore), ("rank01", r01), ("rank_z", rz), ("probit", probit)]:
        pr(f"  {tn}", blend(wd, tf))

# === 2. Also check per-repeat mean & std of C-index (100% honest SE) ===
print("\n=== 2. Per-Repeat C-index (mean +- std across 4 repeats) ===")
for nm, wd, tf in [
    ("clean_reg (zscore)", w_clean_reg, to_zscore),
    ("clean_reg (rank_z)", w_clean_reg, rz),
    ("clean_reg+4ecg (rank_z)", w_clean_reg_4ecg, rz),
    ("clean_nocnt (rank_z)", w_clean_nocnt, rz),
    ("shift_iso (rank_z)", w_shift_iso, rz),
    ("eq10 (zscore)", w_eq10, to_zscore),
]:
    cs = []
    tot = sum(wd.values())
    for r in range(4):
        vr = sum((w / tot) * tf(e18[k][r]) for k, w in wd.items())
        cs.append(concordance_index(T, E, vr))
    print(f"  {nm:30s} | mean={np.mean(cs):.4f} +- {np.std(cs):.4f} | reps={[round(c, 4) for c in cs]}")

# === 3. Leave-One-Subgroup-Out (LOSO) Domain-Shift Validation ===
print("\n=== 3. Leave-One-Subgroup-Out (LOSO) Domain-Shift Validation ===")
# Compare: V3_sub3_clip vs V5_cont_clip (nocnt vs reg vs comp vs heavy-L2 vs CatBoost)
from exp18_v5_breakthrough import prep_v5
from catboost import CatBoostRegressor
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
fs_v3_reg = uniq(strong_core_nocnt + cnt_cols + prior_lean + ecog_clean + qol_d + v3_clin + v3_med)
fs_v5_n = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin + gems_5)
fs_v5_r = uniq(fs_v5_n + cnt_cols + v3_med)

# 4 hard OOD splits simulating STUDYTYPE=2 -> STUDYTYPE=1 shift:
splits_loso = [
    ("NSAI->Fulv", (main_tr["THERAPY2"] == 1).values, (main_tr["THERAPY1"] == 1).values),
    ("Post->PreMeno", (main_tr["MENOSTAT"] == 2).values, (main_tr["MENOSTAT"] == 1).values),
    ("Old->Young", (main_tr["AGEGROUP"] >= 3).values, (main_tr["AGEGROUP"] <= 2).values),
    ("Incomp->Complete", ~proxies["complete"], proxies["complete"]),
]
print(f"  {'Model':28s} | {'NSAI->Fulv':>10s} {'Post->Pre':>10s} {'Old->Yng':>10s} {'Inc->Cmp':>10s} | {'MEAN':>7s}")
for mname, fn in [
    ("V3_reg sub3_clip (a=0.6)", lambda tr_m, te_m: (lambda X, Y: Y @ s2.fit_aft_ridge(X, T[tr_m], E[tr_m], "logistic", 0.6, 99.0))(*s2.preprocess_fold(feat_tr.iloc[tr_m], feat_tr.iloc[te_m], feat_tr.iloc[:1], fs_v3_reg, "std", 0.01)[:2])),
    ("V5_reg cont_clip (a=0.6)", lambda tr_m, te_m: (lambda X, Y: Y @ s2.fit_aft_ridge(X, T[tr_m], E[tr_m], "logistic", 0.6, 99.0))(*prep_v5(feat_tr.iloc[tr_m], feat_tr.iloc[te_m], fs_v5_r, "std", 0.01, 8.0))),
    ("V5_nocnt cont_clip (a=0.6)", lambda tr_m, te_m: (lambda X, Y: Y @ s2.fit_aft_ridge(X, T[tr_m], E[tr_m], "logistic", 0.6, 99.0))(*prep_v5(feat_tr.iloc[tr_m], feat_tr.iloc[te_m], fs_v5_n, "std", 0.01, 8.0))),
    ("V5_nocnt heavyL2 (a=1.4)", lambda tr_m, te_m: (lambda X, Y: Y @ s2.fit_aft_ridge(X, T[tr_m], E[tr_m], "logistic", 1.4, 99.0))(*prep_v5(feat_tr.iloc[tr_m], feat_tr.iloc[te_m], fs_v5_n, "std", 0.01, 8.0))),
    ("V5_nocnt heavyL2 (a=2.5)", lambda tr_m, te_m: (lambda X, Y: Y @ s2.fit_aft_ridge(X, T[tr_m], E[tr_m], "logistic", 2.5, 99.0))(*prep_v5(feat_tr.iloc[tr_m], feat_tr.iloc[te_m], fs_v5_n, "std", 0.01, 8.0))),
    ("V5_nocnt Cox (a=2.0)", lambda tr_m, te_m: (lambda X, Y: Y @ s2.fit_cox_ridge(X, T[tr_m], E[tr_m], 2.0))(*prep_v5(feat_tr.iloc[tr_m], feat_tr.iloc[te_m], fs_v5_n, "std", 0.01, 8.0))),
    ("V5_nocnt CB-AFT (l2=45)", lambda tr_m, te_m: -CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=420, learning_rate=0.022, depth=3, l2_leaf_reg=45, rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli", random_seed=42, thread_count=4, verbose=0, allow_writing_files=False).fit(feat_tr.iloc[tr_m][fs_v5_n].to_numpy(float), np.column_stack([T[tr_m], np.where(E[tr_m]==1, T[tr_m], -1.0)])).predict(feat_tr.iloc[te_m][fs_v5_n].to_numpy(float))),
]:
    vals = []
    for sn, tr_m, te_m in splits_loso:
        p = fn(tr_m, te_m)
        vals.append(concordance_index(T[te_m], E[te_m], p))
    print(f"  {mname:28s} | {vals[0]:10.4f} {vals[1]:10.4f} {vals[2]:10.4f} {vals[3]:10.4f} | {np.mean(vals):7.4f}")
