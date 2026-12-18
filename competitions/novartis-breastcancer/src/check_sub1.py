import os, sys
import numpy as np
import pandas as pd

base = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(base, "src"))
sys.path.insert(0, os.path.join(base, "notebooks", "sub1"))
from metrics import concordance_index, to_zscore, to_rank01
from features import make_domain_proxies
import novartis_sub1 as s1

sub_p = os.path.join(base, "submissions", "sub1_local.csv")
print("sub1_local exists:", os.path.exists(sub_p))
if os.path.exists(sub_p):
    print(open(sub_p).read())

ftr_s, mtr_s = s1.build_features(os.path.join(base, "models", "stress_920"), "test")
print("Stress 920 features OK:", ftr_s.shape, "any inf:", np.isinf(ftr_s.to_numpy(float)).any())

oof_p = os.path.join(base, "models", "sub1_oofs_5x10.npz")
if not os.path.exists(oof_p):
    print("OOF file not yet saved!")
    sys.exit(0)

d = np.load(oof_p)
tr = pd.read_csv(os.path.join(base, "data", "train.csv"))
T, E = tr["PROGRESSDAY"].to_numpy(float), tr["PROGRESS"].to_numpy(int)
feat_tr, _ = s1.build_features(os.path.join(base, "data"), "train")
# Minimal proxy map (using s1's cols)
ecog_first = feat_tr["ecog_first"].to_numpy()
proxies = {
    "all": np.ones(len(tr), bool),
    "rct": (
        (np.isnan(ecog_first) | (ecog_first <= 1.0))
        & (tr["RECSTATUS1"].isna() | (tr["RECSTATUS1"] == 0)).to_numpy()
        & (tr["RECSTATUS3"].isna() | (tr["RECSTATUS3"] == 1)).to_numpy()
        & (feat_tr["any_cns"].to_numpy() == 0)
        & (tr["AGEGROUP"] <= 4).to_numpy()
    ),
    "cmp": (
        feat_tr["wt_last"].notna().to_numpy()
        & feat_tr["ecog_last"].notna().to_numpy()
        & feat_tr["ecg_hr_last"].notna().to_numpy()
        & feat_tr["qol_comp_risk"].notna().to_numpy()
    ),
    "nsai": (
        (np.isnan(ecog_first) | (ecog_first <= 1.0))
        & (tr["RECSTATUS1"].isna() | (tr["RECSTATUS1"] == 0)).to_numpy()
        & (tr["RECSTATUS3"].isna() | (tr["RECSTATUS3"] == 1)).to_numpy()
        & (feat_tr["any_cns"].to_numpy() == 0)
        & (tr["AGEGROUP"] <= 4).to_numpy()
        & (tr["THERAPY2"] == 1).to_numpy()
    ),
    "yng": ((tr["MENOSTAT"] == 1) | (tr["AGEGROUP"] <= 2)).to_numpy(),
    "fulv": (tr["THERAPY1"] == 1).to_numpy(),
}

def show(nm, v):
    s = " ".join(f"{k}={concordance_index(T[m], E[m], v[m]):.4f}" for k, m in proxies.items())
    print(f"  {nm:26s} | {s}")

print(f"\n=== 5x10-fold OOF Scores ({len(d.files)} models) ===")
for k in d.files:
    show(k, d[k])

weights = {
    "aft_logi_qol_s99": 0.12, "aft_logi_noecg_s99": 0.08, "aft_logi_core_s99": 0.06,
    "aft_logi_qol_rg_s99": 0.06, "aft_t3_noecg_s99": 0.06, "aft_norm_qol_s99": 0.05,
    "aft_weib_core_s99": 0.05, "cox_qol": 0.04, "rank_qol": 0.06,
    "kaft_p2_qol_s99": 0.10, "kaft_p2_noecg_s0": 0.06, "kaft_p2_noecg_rg_s99": 0.07,
    "kcox_p2_qol": 0.04, "kaft_rbf_qol_s0": 0.05, "kaft_lap_noecg_s0": 0.03,
    "krr_rbf_noecg_borda": 0.03, "cb_aft_noecg_l120": 0.04,
}
print("\n=== Blends ===")
for mode in ["zscore", "rank", "rank_z"]:
    b = np.zeros(len(T))
    for k, w in weights.items():
        v = d[k]
        b += w * (to_zscore(v) if mode == "zscore" else (to_rank01(v) if mode == "rank" else 0.5*to_rank01(v) + 0.5*(to_zscore(v)/3+0.5)))
    show(f"SUB1_ENS ({mode})", b)

# Compare equal-weight & kernel-heavy & without CatBoost
b_eq = np.mean([to_zscore(d[k]) for k in d.files], axis=0)
show("EQUAL_WEIGHT (all 17)", b_eq)
b_nocb = sum((w/0.96)*to_zscore(d[k]) for k, w in weights.items() if k != "cb_aft_noecg_l120")
show("SUB1_NO_CB (zscore)", b_nocb)

# Correlation matrix summary with best single model
ref = d["aft_logi_qol_s99"]
print("\nCorrelations with aft_logi_qol_s99:")
for k in d.files:
    print(f"  {k:24s}: r={np.corrcoef(ref, d[k])[0,1]:.4f}")
