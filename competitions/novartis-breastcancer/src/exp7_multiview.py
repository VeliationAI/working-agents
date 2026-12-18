import os, sys, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore
from models import CoxPHRidge, preprocess_fold
from exp4_breakthroughs import ParametricAFTRidge
from exp5_aft_and_kmodels import get_feature_sets

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
feat_tr, main_tr, meta = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_tr)
nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)

# Load sub1 5x10 OOFs? Use exact same 5x10 splits (SEED=42)
splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=5, seed=42)
flat_folds = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

# Add extra V3 features directly to feat_tr for quick testing
sub_dir = os.path.join(DATA_DIR, "train")
ids = main_tr["USUBJID"].values
m = main_tr.set_index("USUBJID").loc[ids]

pm = pd.read_csv(os.path.join(sub_dir, "PriorMED.csv"))
pm["dur"] = (pm["PTMEDENDDAY"] - pm["PTMEDSTARTDAY"]).clip(lower=0)
pm["ongoing"] = (pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].isna()).astype(float)
pm["eff_end"] = np.where(pm["ongoing"] == 1, 0.0, pm["PTMEDENDDAY"])
pm_et = pm[pm["PTMEDNAM"].isin([1, 2, 3, 4])].sort_values(["USUBJID", "eff_end"])
last_et = pm_et.groupby("USUBJID").last()
for cls in [1, 2, 3, 4]:
    feat_tr[f"v3_last_et_cls{cls}"] = (last_et["PTMEDNAM"] == cls).reindex(ids, fill_value=False).astype(float).values
feat_tr["v3_last_et_dur_log"] = np.log1p(last_et["dur"].reindex(ids, fill_value=0.0).fillna(0.0).values / 365.25)
feat_tr["v3_last_et_prog"] = (last_et["PTMEDREAS"] == 1).reindex(ids, fill_value=False).astype(float).values
feat_tr["v3_et_span_log"] = np.log1p(
    (pm_et.groupby("USUBJID")["eff_end"].max() - pm_et.groupby("USUBJID")["PTMEDSTARTDAY"].min())
    .reindex(ids, fill_value=0.0).fillna(0.0).clip(lower=0).values / 365.25
)
# Chemo before ET
ch_first = pm[pm["PTMEDNAM"] == 5].groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids)
et_first = pm_et.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids)
feat_tr["v3_ch_before_et"] = ((ch_first.notna()) & (et_first.notna()) & (ch_first < et_first)).astype(float).values

# Surgery delay from STAGEINITDAY
ps = pd.read_csv(os.path.join(sub_dir, "PriorSUR.csv"))
first_sur = ps.groupby("USUBJID")["SURGERYDAY"].min().reindex(ids)
st_day = m["STAGEINITDAY"].values
sur_gap = first_sur.values - st_day
feat_tr["v3_sur_delay_gt90"] = np.where(np.isfinite(sur_gap), (sur_gap > 90).astype(float), 0.0)
feat_tr["v3_sur_gap_log"] = np.log1p(np.clip(np.nan_to_num(sur_gap, nan=0.0), 0.0, 2000.0) / 30.0)
# First PM start delay from STAGEINITDAY (immediate neoadj!)
pm_first = pm.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids)
pm_gap = pm_first.values - st_day
feat_tr["v3_pm_imm_lt60"] = np.where(np.isfinite(pm_gap), ((pm_gap >= -14) & (pm_gap <= 60)).astype(float), 0.0)

# PriorRAD lymph node & palliative
pr = pd.read_csv(os.path.join(sub_dir, "PriorRAD.csv"))
feat_tr["v3_pr_ln"] = (pr[pr["RADIOLOC"] == 1].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float).values
feat_tr["v3_pr_breast"] = (pr[pr["RADIOLOC"] == 2].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float).values
feat_tr["v3_pr_palliative"] = (pr[(pr["RADIOSET"] == 3) & (pr["RADIOENDDAY"] >= -365)].groupby("USUBJID").size() > 0).reindex(ids, fill_value=False).astype(float).values

# ECOG Day-99 exponentially weighted average
ecog = pd.read_csv(os.path.join(sub_dir, "ECOG.csv")).dropna(subset=["ECOG", "ECOGDAY"])
def _ewm99(g, tau=60.0):
    w = np.exp((g["ECOGDAY"].values - 99.0) / tau)
    return np.sum(w * g["ECOG"].values) / np.sum(w)
feat_tr["v3_ecog_ewm60"] = ecog.groupby("USUBJID").apply(_ewm99, include_groups=False).reindex(ids).values
ecog_late = ecog[ecog["ECOGDAY"] >= 30]
feat_tr["v3_ecog_max_d30"] = ecog_late.groupby("USUBJID")["ECOG"].max().reindex(ids).values

# Top shared MedDRA clinical flags (neutropenia CTCHLG_11, MHSOC_5, MHHLG_10, SAESOC_16)
for c in ["CTCHLG_11", "MHSOC_5", "MHHLG_10", "SAESOC_16", "MHSOC_3", "MHSOC_21", "CTCSOC_6"]:
    if c in m.columns:
        feat_tr[f"v3_{c}_bin"] = (m[c].fillna(0) > 0).astype(float).values

# Update nonconst
nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)

def eval_aft(cols, alpha=0.5, shift=99.0, dist="logistic"):
    cols = [c for c in cols if c in nonconst]
    reps = np.zeros((5, len(T)))
    for r, ti, vi in flat_folds:
        Xtr, Xva, _ = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], cols=cols, scale="std", clip_q=0.01)
        reps[r, vi] = ParametricAFTRidge(dist=dist, alpha=alpha, shift=shift).fit(Xtr, T[ti], E[ti]).predict(Xva)
    avg = np.mean([to_zscore(reps[r]) for r in range(5)], axis=0)
    return avg

def show(nm, v):
    ca = concordance_index(T, E, v)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], v[proxies["rct_elig"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], v[proxies["complete"]])
    cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], v[proxies["rct_nsai"]])
    cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], v[proxies["young_premeno"]])
    cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], v[proxies["fulvestrant"]])
    print(f"  {nm:30s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f}", flush=True)

print("=== 1. Individual Modality Experts (5x10-fold CV, Log-Logistic AFT s99) ===")
experts = {}
for nm, cols, a in [
    ("exp_vs_all", [c for c in feat_tr.columns if any(c.startswith(p) for p in ("sbp_","dbp_","pp_","map_","hr_","pooled_","shock_","wt_","bmi_","ht_"))], 5.0),
    ("exp_qol_all", [c for c in feat_tr.columns if any(c.startswith(p) for p in ("qs1_","qs2_","qol_")) and c != "qs1_n_rows"], 5.0),
    ("exp_ecg_shared", [c for c in feat_tr.columns if c.startswith("ecg_") and not any(x in c for x in ("qrs","pr_","n_rows","last_day"))], 5.0),
    ("exp_meddra_all", [c for c in feat_tr.columns if c.startswith(("MHSOC_","SAESOC_","CTCSOC_","MHHLG_","CTCHLG_","SAEHLG_")) and (feat_tr[c]>0).sum()>=15], 10.0),
    ("exp_mhsoc", [c for c in feat_tr.columns if c.startswith(("MHSOC_","MHHLG_")) and (feat_tr[c]>0).sum()>=20], 8.0),
    ("exp_ae_soc", [c for c in feat_tr.columns if c.startswith(("SAESOC_","CTCSOC_","SAEHLG_","CTCHLG_")) and (feat_tr[c]>0).sum()>=10], 8.0),
    ("exp_cmatc_s2", [c for c in feat_tr.columns if c.startswith("CMATC_") and (feat_tr[c]>0).sum()>=20], 3.0),
    ("exp_qrspr_s2", [c for c in feat_tr.columns if c.startswith(("ecg_qrs_","ecg_pr_"))], 5.0),
    ("exp_prior_all", [c for c in feat_tr.columns if c.startswith(("pm_","et_","ch_","pr_","ps_","prior_","v3_last_et","v3_et_","v3_ch_","v3_sur_","v3_pm_","v3_pr_"))], 2.0),
    ("exp_ecog_all", [c for c in feat_tr.columns if c.startswith(("ecog_","v3_ecog_")) and c not in ("ecog_n_rows","ecog_last_day")], 2.0),
]:
    v = eval_aft(cols, alpha=a)
    experts[nm] = v
    show(nm, v)

# Also check additive V3 features on top of fs_qol!
fsets = get_feature_sets(feat_tr)
fs_qol = fsets["qol"]
v_base = eval_aft(fs_qol, alpha=0.5)
print("\n=== 2. Additive V3 Feature Groups on fs_qol (p=132) ===")
show("BASE fs_qol", v_base)

v3_prior = [c for c in feat_tr.columns if c.startswith(("v3_last_et","v3_et_","v3_ch_"))]
v3_gaps = [c for c in feat_tr.columns if c.startswith(("v3_sur_","v3_pm_"))]
v3_rad = [c for c in feat_tr.columns if c.startswith("v3_pr_")]
v3_ecog = [c for c in feat_tr.columns if c.startswith("v3_ecog_")]
v3_med = [c for c in feat_tr.columns if c.endswith("_bin") and c.startswith("v3_")]

for nm, extra in [
    ("+v3_prior", v3_prior),
    ("+v3_gaps", v3_gaps),
    ("+v3_rad", v3_rad),
    ("+v3_ecog", v3_ecog),
    ("+v3_med_flags", v3_med),
    ("+ALL_v3", v3_prior + v3_gaps + v3_rad + v3_ecog + v3_med),
]:
    show(nm, eval_aft(fs_qol + extra, alpha=0.5))

print("\n=== 3. Late-Fusion of Modality Experts onto Sub 1 Ensemble ===")
sub1_d = np.load(os.path.join(os.path.dirname(__file__), "..", "models", "sub1_oofs_5x10.npz"))
weights = {
    "aft_logi_qol_s99": 0.12, "aft_logi_noecg_s99": 0.08, "aft_logi_core_s99": 0.06,
    "aft_logi_qol_rg_s99": 0.06, "aft_t3_noecg_s99": 0.06, "aft_norm_qol_s99": 0.05,
    "aft_weib_core_s99": 0.05, "cox_qol": 0.04, "rank_qol": 0.06,
    "kaft_p2_qol_s99": 0.10, "kaft_p2_noecg_s0": 0.06, "kaft_p2_noecg_rg_s99": 0.07,
    "kcox_p2_qol": 0.04, "kaft_rbf_qol_s0": 0.05, "kaft_lap_noecg_s0": 0.03,
    "krr_rbf_noecg_borda": 0.03, "cb_aft_noecg_l120": 0.04,
}
sub1 = sum(w * to_zscore(sub1_d[k]) for k, w in weights.items())
show("SUB1_BASE", sub1)
for nm, v in experts.items():
    r = np.corrcoef(sub1, v)[0, 1]
    best_w, best_c = 0.0, concordance_index(T, E, sub1)
    for w in [0.03, 0.06, 0.10, 0.15]:
        c = concordance_index(T, E, (1-w)*to_zscore(sub1) + w*to_zscore(v))
        if c > best_c:
            best_c, best_w = c, w
    b = (1-best_w)*to_zscore(sub1) + best_w*to_zscore(v)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], b[proxies["rct_elig"]])
    print(f"  +{nm:18s} (r={r:.3f}) best_w={best_w:.2f} -> all={best_c:.4f} ({best_c-0.6586:+.4f}) rct={cr:.4f}")
