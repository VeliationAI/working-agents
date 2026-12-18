import os, sys, time, warnings
import numpy as np
from scipy.stats import rankdata, norm
from catboost import CatBoostRegressor

os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))
import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore

DATA_DIR = os.path.join(BASE, "data")
feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
feat_tr = s2.add_v3_features(feat_tr, main_tr, DATA_DIR, "train")
feat_full, _, _ = bf_full(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_full)

e10 = np.load(os.path.join(BASE, "models", "exp10b_oofs_4x5.npz"))
e12 = np.load(os.path.join(BASE, "models", "exp12_oofs_4x5.npz"))
e13b = np.load(os.path.join(BASE, "models", "exp13b_comp_trees.npz"))

def r01(x): return (rankdata(x) - 0.5) / len(x)
def probit(x): return norm.ppf(np.clip(r01(x), 1e-4, 1 - 1e-4))
def rz(x): return 0.5 * r01(x) + 0.5 * (to_zscore(x) / 3.0 + 0.5)

print("=== 1. Blending space: rank vs probit (normal-score) vs zscore vs rank_z ===")
parts = [
    (0.32, e10["aft_qolv3"]), (0.34, e10["kaft_p2_qolv3"]),
    (0.14, e12["aft_rct_weighted"]),
    (0.08, e12["exp_ecg_a50"]), (0.05, e12["exp_vs_a80"]),
    (0.04, e10["cb_aft_norm"]), (0.03, e13b["xgb"]),
]
for nm, fn in [("rank01", r01), ("probit", probit), ("zscore", to_zscore), ("rank_z", rz)]:
    v = sum(w * fn(x) for w, x in parts)
    print(f"  {nm:10s} | all={concordance_index(T,E,v):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],v[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],v[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],v[proxies['rct_nsai']]):.4f} yng={concordance_index(T[proxies['young_premeno']],E[proxies['young_premeno']],v[proxies['young_premeno']]):.4f} fulv={concordance_index(T[proxies['fulvestrant']],E[proxies['fulvestrant']],v[proxies['fulvestrant']]):.4f}")

print("\n=== 2. Check adding exp_qol_a80 and exp_med_a150 ===")
for nm, extra in [("base", []), ("+qol(0.04)", [(0.04, e12["exp_qol_a80"])]), ("+med(0.03)", [(0.03, e12["exp_med_a150"])]), ("+qol+med", [(0.04, e12["exp_qol_a80"]), (0.03, e12["exp_med_a150"])])]:
    v = sum(w * probit(x) for w, x in parts + extra)
    print(f"  {nm:12s} | all={concordance_index(T,E,v):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],v[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],v[proxies['complete']]):.4f} nsai={concordance_index(T[proxies['rct_nsai']],E[proxies['rct_nsai']],v[proxies['rct_nsai']]):.4f}")

print("\n=== 3. Check CatBoost SurvivalAft Extreme (Weibull) on compact 67 cols ===")
nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)
def uniq(lst): return [c for c in dict.fromkeys(lst) if c in nonconst]
compact_cols = uniq([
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
    "sbp_last", "pp_last", "pooled_hr_last", "wt_pct_delta", "bmi_last",
])
splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=4, seed=42)
flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]
t0 = time.time()
reps = np.zeros((4, len(T)))
for r, ti, vi in flat:
    Xt = feat_tr.iloc[ti][compact_cols].to_numpy(float)
    Xv = feat_tr.iloc[vi][compact_cols].to_numpy(float)
    ts = np.maximum(T[ti] - 99.0, 1.0)
    y = np.column_stack([ts, np.where(E[ti]==1, ts, -1.0)])
    reps[r, vi] = -CatBoostRegressor(loss_function="SurvivalAft:dist=Extreme;scale=1.0", iterations=420, depth=3, learning_rate=0.022, l2_leaf_reg=35, rsm=0.45, subsample=0.75, bootstrap_type="Bernoulli", random_seed=42+r, thread_count=4, verbose=0, allow_writing_files=False).fit(Xt, y).predict(Xv)
v = np.mean([to_zscore(reps[r]) for r in range(4)], axis=0)
print(f"  cb_aft_extreme_comp | all={concordance_index(T,E,v):.4f} rct={concordance_index(T[proxies['rct_elig']],E[proxies['rct_elig']],v[proxies['rct_elig']]):.4f} cmp={concordance_index(T[proxies['complete']],E[proxies['complete']],v[proxies['complete']]):.4f} [{time.time()-t0:.1f}s]")
