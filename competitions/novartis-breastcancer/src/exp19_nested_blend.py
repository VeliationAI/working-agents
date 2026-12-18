"""Exp 19: Fast analytic-gradient nested-CV blending + blending-space comparison + Sub 4/5/6 candidate verification."""
import os, sys, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata, norm

warnings.filterwarnings("ignore")

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))
import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore

DATA_DIR = os.path.join(BASE, "data")
feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
feat_full, _, _ = bf_full(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_full)

e18 = np.load(os.path.join(BASE, "models", "exp18_oofs_4x5.npz"))
e10 = np.load(os.path.join(BASE, "models", "exp10b_oofs_4x5.npz"))
e12 = np.load(os.path.join(BASE, "models", "exp12_oofs_4x5.npz"))

def avg(x):
    return np.mean([to_zscore(x[r]) for r in range(x.shape[0])], axis=0) if x.ndim == 2 else to_zscore(x)

def r01(x): return (rankdata(x) - 0.5) / len(x)
def probit(x): return norm.ppf(np.clip(r01(x), 1e-4, 1.0 - 1e-4))
def wz(x, c=3.0): return np.clip(to_zscore(x), -c, c)
def rz(x): return 0.5 * r01(x) + 0.5 * (wz(x, 3.5) / 3.0 + 0.5)

O = {k: avg(e18[k]) for k in e18.files}

def sc(v):
    return (
        concordance_index(T, E, v),
        concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], v[proxies["rct_elig"]]),
        concordance_index(T[proxies["complete"]], E[proxies["complete"]], v[proxies["complete"]]),
        concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], v[proxies["rct_nsai"]]),
        concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], v[proxies["young_premeno"]]),
        concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], v[proxies["fulvestrant"]]),
    )

def pr(nm, v):
    a, r, c, n, y, f = sc(v)
    print(f"  {nm:38s} | all={a:.4f} rct={r:.4f} cmp={c:.4f} nsai={n:.4f} yng={y:.4f} fulv={f:.4f}")
    return a

def blend(wd, fn=to_zscore):
    tot = sum(wd.values())
    return sum((w / tot) * fn(O[k]) for k, w in wd.items())

# Compare ECG/VS v4 vs v3 on top of our best V5 linear/kernel anchor!
base_v5 = blend({
    "kaft_p2_r_rg": 0.25, "kaft_p2_n": 0.25,
    "aft_n_logi_a0.8": 0.20, "aft_n_cmpw": 0.15, "aft_r_logi_a0.5": 0.15,
}, to_zscore)
print("=== 1. Modality Expert Check on top of V5 Anchor (zscore) ===")
pr("base_v5 (no experts)", base_v5)
pr("+exp_ecg_v4 (0.06)", 0.94*base_v5 + 0.06*to_zscore(O["exp_ecg_v4_a50"]))
pr("+exp_ecg_v4 (0.08)", 0.92*base_v5 + 0.08*to_zscore(O["exp_ecg_v4_a50"]))
pr("+exp_ecg_v4 (0.10)", 0.90*base_v5 + 0.10*to_zscore(O["exp_ecg_v4_a50"]))
pr("+exp_ecg_v3 (0.08)", 0.92*base_v5 + 0.08*to_zscore(e12["exp_ecg_a50"]))
pr("+exp_vs_v4 (0.05)", 0.95*base_v5 + 0.05*to_zscore(O["exp_vs_v4_a80"]))
pr("+exp_vs_v3 (0.05)", 0.95*base_v5 + 0.05*to_zscore(e12["exp_vs_a80"]))
pr("+ecg_v4(0.08)+vs_v4(0.05)", 0.87*base_v5 + 0.08*to_zscore(O["exp_ecg_v4_a50"]) + 0.05*to_zscore(O["exp_vs_v4_a80"]))
pr("+ecg_v4(0.08)+vs_v4(0.05)+qol(0.03)", 0.84*base_v5 + 0.08*to_zscore(O["exp_ecg_v4_a50"]) + 0.05*to_zscore(O["exp_vs_v4_a80"]) + 0.03*to_zscore(O["exp_qol_v4_a80"]))

# Candidate archetypes
# A. Peak-CV V5 (all-reg + nocnt linear/kernel + ECG/VS experts + tiny 4% tree)
w_peak_reg = {
    "kaft_p2_r_rg": 0.14, "kaft_p2_r": 0.08, "kaft_p2_n": 0.10, "kaft_p2_n_cmpw": 0.08, "kaft_p2_n_rg": 0.06,
    "kaft_rbf_r": 0.04, "kcox_p2_n": 0.05, "krank_p2_g35_r_rg": 0.04, "krank_p2_g0_n": 0.04,
    "aft_n_logi_a0.8": 0.06, "aft_n_cmpw": 0.06, "aft_n_t3_a0.6": 0.05, "aft_r_logi_a0.5": 0.05,
    "spline_aft_n": 0.04, "aft_enet_n": 0.03,
    "comp_kaft_p2": 0.04, "comp_aft_t3": 0.03,
    "exp_ecg_v4_a50": 0.09, "exp_vs_v4_a80": 0.05,
    "dthaz_cb_t": 0.02, "cb_aft_norm_t": 0.02, "ipcw_cb_t": 0.01,
}
# B. Peak-CV Strictly No-Count / No-MedDRA (trial-safe!)
w_peak_nocnt = {
    "kaft_p2_n": 0.14, "kaft_p2_n_cmpw": 0.12, "kaft_p2_n_rctw": 0.08, "kaft_p2_n_rg": 0.08,
    "kaft_rbf_n": 0.04, "kcox_p2_n": 0.06, "krank_p2_g0_n": 0.05, "krank_p2_g35_n_rg": 0.04,
    "aft_n_logi_a0.8": 0.08, "aft_n_logi_a1.4": 0.04, "aft_n_cmpw": 0.08, "aft_n_t3_a0.6": 0.06,
    "aft_n_weib_a0.7": 0.03, "spline_aft_n": 0.05, "aft_enet_n": 0.04, "cox_n_a1.5": 0.03,
    "comp_kaft_p2": 0.06, "comp_aft_t3": 0.05, "comp_aft_logi": 0.04,
    "exp_ecg_v4_a50": 0.09, "exp_vs_v4_a80": 0.05,
}
# C. Pure Ultra-Simple 8-model No-Count (lowest overfitting variance!)
w_simple_nocnt = {
    "kaft_p2_n": 0.18, "kaft_p2_n_cmpw": 0.14, "kcox_p2_n": 0.10, "krank_p2_g0_n": 0.08,
    "aft_n_cmpw": 0.14, "aft_n_t3_a0.6": 0.12, "comp_kaft_p2": 0.10,
    "exp_ecg_v4_a50": 0.09, "exp_vs_v4_a80": 0.05,
}
# D. Heavy-Tree + Compact Trial Head (Sub 5 STUDYTYPE=1 — ~55% tree + 32% compact/nocnt lin/kern + 13% experts)
w_tree_trial_55 = {
    "dthaz_cb_t": 0.12, "cb_aft_norm_t": 0.12, "ipcw_cb_t": 0.10, "comp_cb_aft": 0.08,
    "comp_xgb_cox": 0.06, "comp_xgb_aft": 0.04, "lgb_ipcw_t": 0.03,
    "comp_kaft_p2": 0.06, "comp_aft_t3": 0.05, "kaft_p2_n_cmpw": 0.06, "aft_n_logi_a1.4": 0.05,
    "kcox_p2_n": 0.05, "aft_enet_n": 0.05,
    "exp_ecg_v4_a50": 0.08, "exp_vs_v4_a80": 0.05,
}
# E. Tree-Only check
w_tree_only = {
    "dthaz_cb_t": 0.22, "cb_aft_norm_t": 0.22, "ipcw_cb_t": 0.18, "comp_cb_aft": 0.12,
    "comp_xgb_cox": 0.10, "comp_xgb_aft": 0.06, "lgb_ipcw_t": 0.05, "et_borda_t": 0.05,
}
# F. Moderate-Tree Trial Head (35% tree + 52% nocnt lin/kern + 13% experts)
w_tree_trial_35 = {
    "dthaz_cb_t": 0.08, "cb_aft_norm_t": 0.08, "ipcw_cb_t": 0.07, "comp_cb_aft": 0.06,
    "comp_xgb_cox": 0.04, "comp_xgb_aft": 0.02,
    "kaft_p2_n_cmpw": 0.10, "kaft_p2_n_rctw": 0.08, "kcox_p2_n": 0.07, "krank_p2_g35_n_rg": 0.05,
    "aft_n_logi_a1.4": 0.06, "aft_n_cmpw": 0.06, "comp_kaft_p2": 0.05, "comp_aft_t3": 0.05,
    "exp_ecg_v4_a50": 0.08, "exp_vs_v4_a80": 0.05,
}

print("\n=== 2. Candidate Archetypes across Blending Spaces (4x5 CV) ===")
for aname, wd in [
    ("peak_reg (reg+nocnt+4%tree)", w_peak_reg),
    ("peak_nocnt (0%cnt,0%med,0%tree)", w_peak_nocnt),
    ("simple_nocnt (9 models)", w_simple_nocnt),
    ("tree_trial_35 (35% tree)", w_tree_trial_35),
    ("tree_trial_55 (55% tree)", w_tree_trial_55),
    ("tree_only (100% tree)", w_tree_only),
]:
    print(f"--- {aname} ---")
    for tname, tfn in [("zscore", to_zscore), ("winsor_z3", lambda x: wz(x, 3.0)), ("probit", probit), ("rank01", r01), ("rank_z", rz)]:
        pr(f"  {tname}", blend(wd, tfn))

# Strict Nested 5-fold CV (analytic gradient L2-regularized pairwise simplex over 14 diverse families)
print("\n=== 3. Strict Nested 3x5-fold CV Blending Space Comparison (16 diverse families, analytic grad) ===")
pool = [
    "kaft_p2_r_rg", "kaft_p2_n", "kaft_p2_n_cmpw", "kaft_rbf_r", "kcox_p2_n",
    "krank_p2_g0_n", "krank_p2_g35_r_rg", "aft_n_cmpw", "aft_n_logi_a0.8", "aft_n_t3_a0.6",
    "aft_enet_n", "spline_aft_n", "comp_kaft_p2", "comp_aft_t3",
    "exp_ecg_v4_a50", "exp_vs_v4_a80", "dthaz_cb_t", "cb_aft_norm_t", "ipcw_cb_t",
]

def fit_simplex_fast(M, t, e, l2=1.0):
    n, k = M.shape
    ev = np.where(e == 1)[0]
    cm = ((t[ev, None] < t[None, :]) | ((t[ev, None] == t[None, :]) & (e[None, :] == 0))).astype(np.float64)
    inv_p = 1.0 / max(cm.sum(), 1.0)
    u = np.ones(k) / k
    def lg(w):
        s = M @ w
        d = (s[ev, None] - s[None, :]) * 1.5
        loss = float(np.sum(np.logaddexp(0.0, -d) * cm)) * inv_p + 0.5 * l2 * float(np.sum((w - u) ** 2))
        sig = expit(-d) * cm * 1.5
        ds = np.zeros(n)
        ds[ev] -= sig.sum(1)
        ds += sig.sum(0)
        return loss, (M.T @ ds) * inv_p + l2 * (w - u)
    res = minimize(lg, u, jac=True, method="SLSQP", bounds=[(0.0, 0.35)]*k, constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}], options={"maxiter": 40})
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()

# Use per-repeat independent outer splits (seed=999, 1000, 1001)
outer = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=1, seed=999)[0]
for tname, tfn in [("zscore", to_zscore), ("winsor_z3", lambda x: wz(x, 3.0)), ("probit", probit), ("rank01", r01), ("rank_z", rz)]:
    M = np.column_stack([to_zscore(tfn(O[k])) for k in pool])
    for l2 in [0.5, 2.0, 8.0]:
        oof = np.zeros(len(T))
        ws = []
        for ti, vi in outer:
            w = fit_simplex_fast(M[ti], T[ti], E[ti], l2=l2)
            oof[vi] = M[vi] @ w
            ws.append(w)
        pr(f"nested {tname:10s} l2={l2:3.1f}", oof)
        if tname == "zscore" and l2 == 2.0:
            mw = np.mean(ws, 0)
            print("    weights:", [(k, round(float(w), 3)) for w, k in sorted(zip(mw, pool), reverse=True) if w >= 0.025])
