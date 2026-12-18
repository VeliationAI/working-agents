import os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel, laplacian_kernel, polynomial_kernel
from sklearn.kernel_ridge import KernelRidge
from catboost import CatBoostRegressor
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import (
    concordance_index, make_repeated_stratified_splits, to_zscore, to_rank01,
    kaplan_meier_risk_target, expected_rank_survival_target,
)
from models import CoxPHRidge, PairwiseRankNetRidge, preprocess_fold
from exp4_breakthroughs import ParametricAFTRidge, CoxPHElasticNet
from exp5_aft_and_kmodels import StudentTAFTRidge, AFTElasticNet, get_feature_sets

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
feat_tr, main_tr, _ = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].values.astype(np.float64)
E = main_tr["PROGRESS"].values.astype(np.int32)
proxies = make_domain_proxies(main_tr, feat_tr)
fsets = get_feature_sets(feat_tr)

# 3 repeats x 10 folds = 30 folds
splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=3, seed=42)
flat_folds = [(r, tr_i, va_i) for r, fl in enumerate(splits) for tr_i, va_i in fl]

def make_spectral(X_tr, X_va, kernel, gamma_mult, rank=200, degree=2, coef0=1.0):
    gamma = gamma_mult / max(X_tr.shape[1], 1)
    if kernel == "rbf":
        K_tr = rbf_kernel(X_tr, X_tr, gamma=gamma)
        K_va = rbf_kernel(X_va, X_tr, gamma=gamma)
    elif kernel == "laplacian":
        K_tr = laplacian_kernel(X_tr, X_tr, gamma=gamma)
        K_va = laplacian_kernel(X_va, X_tr, gamma=gamma)
    elif kernel == "poly":
        K_tr = polynomial_kernel(X_tr, X_tr, degree=degree, gamma=gamma, coef0=coef0)
        K_va = polynomial_kernel(X_va, X_tr, degree=degree, gamma=gamma, coef0=coef0)
    rm = K_tr.mean(axis=1, keepdims=True); cm = K_tr.mean(axis=0, keepdims=True); tm = K_tr.mean()
    K_tr_c = K_tr - rm - cm + tm
    K_va_c = K_va - K_va.mean(axis=1, keepdims=True) - cm + tm
    ev, U = np.linalg.eigh(K_tr_c)
    order = np.argsort(-ev)
    r = min(rank, int((ev > 1e-8).sum()))
    s = ev[order[:r]]; U = U[:, order[:r]]
    return U * np.sqrt(s)[None, :], K_va_c @ (U / np.sqrt(s)[None, :])

oofs = {}
def score_log(nm, fold_preds, dt):
    rep_oofs = [np.zeros(len(T)) for _ in range(3)]
    for (r, _, vi), p in zip(flat_folds, fold_preds):
        rep_oofs[r][vi] = p
    avg = np.mean([to_zscore(o) for o in rep_oofs], axis=0)
    ca = concordance_index(T, E, avg)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg[proxies["rct_elig"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg[proxies["complete"]])
    cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], avg[proxies["rct_nsai"]])
    cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], avg[proxies["young_premeno"]])
    cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], avg[proxies["fulvestrant"]])
    print(f"{nm:34s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} | {dt:4.1f}s", flush=True)
    oofs[nm] = avg
    return avg

# Cache std for noecg (139) and qol (132)
fs_noecg = fsets["noecg"]
fs_qol = fsets["qol"]
fs_core = fsets["core"]
c_noecg = [preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], cols=fs_noecg, scale="std", clip_q=0.01) for _, ti, vi in flat_folds]
c_qol = [preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], cols=fs_qol, scale="std", clip_q=0.01) for _, ti, vi in flat_folds]
c_core = [preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], cols=fs_core, scale="std", clip_q=0.01) for _, ti, vi in flat_folds]
c_noecg_rg = [preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], cols=fs_noecg, scale="rankgauss", clip_q=0.01, seed=42+r) for r, ti, vi in flat_folds]

print("=== 1. Poly-2 Kernel AFT & CoxPH alpha sweep (noecg & qol) ===", flush=True)
for fnm, cache in [("noecg", c_noecg), ("qol", c_qol), ("noecg_rg", c_noecg_rg)]:
    t1 = time.time()
    kc = [make_spectral(Xtr, Xva, "poly", 1.0, rank=200, degree=2, coef0=1.0) for Xtr, Xva, _ in cache]
    print(f"  [poly2 {fnm} eigh in {time.time()-t1:.1f}s]", flush=True)
    for shift in [0.0, 99.0]:
        for a in [0.015, 0.03, 0.06, 0.12]:
            t2 = time.time()
            preds = [ParametricAFTRidge(dist="logistic", alpha=a, shift=shift).fit(Ztr, T[ti], E[ti]).predict(Zva)
                     for (Ztr, Zva), (_, ti, _) in zip(kc, flat_folds)]
            score_log(f"kaft_p2_{fnm}_s{int(shift)}_a{a}", preds, time.time()-t2)
    for a in [0.025, 0.05, 0.10]:
        t2 = time.time()
        preds = [CoxPHRidge(alpha=a).fit(Ztr, T[ti], E[ti]).predict(Zva)
                 for (Ztr, Zva), (_, ti, _) in zip(kc, flat_folds)]
        score_log(f"kcox_p2_{fnm}_a{a}", preds, time.time()-t2)

print("\n=== 2. RBF & Laplacian Kernel AFT (s99!) ===", flush=True)
for kern, gm, fnm, cache in [("rbf", 0.30, "noecg", c_noecg), ("rbf", 0.30, "qol", c_qol), ("laplacian", 0.45, "noecg", c_noecg)]:
    t1 = time.time()
    kc = [make_spectral(Xtr, Xva, kern, gm, rank=180) for Xtr, Xva, _ in cache]
    print(f"  [{kern} {fnm} eigh in {time.time()-t1:.1f}s]", flush=True)
    for shift in [0.0, 99.0]:
        for a in [0.002, 0.004]:
            t2 = time.time()
            preds = [ParametricAFTRidge(dist="logistic", alpha=a, shift=shift).fit(Ztr, T[ti], E[ti]).predict(Zva)
                     for (Ztr, Zva), (_, ti, _) in zip(kc, flat_folds)]
            score_log(f"kaft_{kern[:3]}_{fnm}_s{int(shift)}_a{a}", preds, time.time()-t2)
    for a in [0.003, 0.006]:
        t2 = time.time()
        preds = [CoxPHRidge(alpha=a).fit(Ztr, T[ti], E[ti]).predict(Zva)
                 for (Ztr, Zva), (_, ti, _) in zip(kc, flat_folds)]
        score_log(f"kcox_{kern[:3]}_{fnm}_a{a}", preds, time.time()-t2)

print("\n=== 3. Linear AFT (s99 & s0) + Student-t (s99) + Cox + Rank + KRR ===", flush=True)
for fnm, cache, cols in [("noecg", c_noecg, fs_noecg), ("qol", c_qol, fs_qol), ("core", c_core, fs_core)]:
    for dist, shift, a in [("logistic", 99.0, 0.5), ("logistic", 0.0, 0.8), ("normal", 99.0, 0.5), ("weibull", 99.0, 0.6)]:
        t2 = time.time()
        preds = [ParametricAFTRidge(dist=dist, alpha=a, shift=shift).fit(Xtr, T[ti], E[ti]).predict(Xva)
                 for (Xtr, Xva, _), (_, ti, _) in zip(cache, flat_folds)]
        score_log(f"aft_{dist[:4]}_{fnm}_s{int(shift)}_a{a}", preds, time.time()-t2)

t2 = time.time()
preds = [StudentTAFTRidge(df=3.0, alpha=0.5, shift=99.0).fit(Xtr, T[ti], E[ti]).predict(Xva)
         for (Xtr, Xva, _), (_, ti, _) in zip(c_noecg, flat_folds)]
score_log("aft_t3_noecg_s99_a0.5", preds, time.time()-t2)

t2 = time.time()
preds = [AFTElasticNet(alpha=0.5, l1_ratio=0.04, shift=99.0).fit(Xtr, T[ti], E[ti]).predict(Xva)
         for (Xtr, Xva, _), (_, ti, _) in zip(c_noecg, flat_folds)]
score_log("aft_enet_noecg_s99", preds, time.time()-t2)

t2 = time.time()
preds = [CoxPHElasticNet(alpha=0.35, l1_ratio=0.05).fit(Xtr, T[ti], E[ti]).predict(Xva)
         for (Xtr, Xva, _), (_, ti, _) in zip(c_noecg, flat_folds)]
score_log("cox_enet_noecg", preds, time.time()-t2)

for fnm, cache in [("noecg", c_noecg), ("qol", c_qol)]:
    t2 = time.time()
    preds = [CoxPHRidge(alpha=1.2).fit(Xtr, T[ti], E[ti]).predict(Xva)
             for (Xtr, Xva, _), (_, ti, _) in zip(cache, flat_folds)]
    score_log(f"cox_{fnm}_a1.2", preds, time.time()-t2)

t2 = time.time()
preds = [PairwiseRankNetRidge(alpha=0.6, max_iter=80).fit(Xtr, T[ti], E[ti]).predict(Xva)
         for (Xtr, Xva, _), (_, ti, _) in zip(c_noecg, flat_folds)]
score_log("rank_noecg_a0.6", preds, time.time()-t2)

t2 = time.time()
preds = [PairwiseRankNetRidge(alpha=0.6, max_iter=80).fit(Xtr, T[ti], E[ti]).predict(Xva)
         for (Xtr, Xva, _), (_, ti, _) in zip(c_qol, flat_folds)]
score_log("rank_qol_a0.6", preds, time.time()-t2)

for fnm, cache, cols in [("noecg", c_noecg, fs_noecg), ("qol", c_qol, fs_qol)]:
    t2 = time.time()
    preds = []
    for (Xtr, Xva, _), (_, ti, _) in zip(cache, flat_folds):
        y = expected_rank_survival_target(T[ti], E[ti]); y -= y.mean()
        preds.append(KernelRidge(alpha=3.0, kernel="rbf", gamma=0.35/len(cols)).fit(Xtr, y).predict(Xva))
    score_log(f"krr_rbf_{fnm}_borda", preds, time.time()-t2)

print("\n=== 4. CatBoost SurvivalAft (high L2 sweep!) ===", flush=True)
for l2 in [80.0, 150.0, 250.0]:
    t2 = time.time()
    preds = []
    for r, ti, vi in flat_folds:
        Xtr = feat_tr.iloc[ti][fs_noecg].to_numpy(float)
        Xva = feat_tr.iloc[vi][fs_noecg].to_numpy(float)
        y_aft = np.column_stack([T[ti], np.where(E[ti]==1, T[ti], -1.0)])
        m = CatBoostRegressor(
            loss_function="SurvivalAft:dist=Normal;scale=1.2",
            iterations=450, learning_rate=0.02, depth=3, l2_leaf_reg=l2,
            subsample=0.75, rsm=0.30, random_seed=42+r, thread_count=4, verbose=0, allow_writing_files=False,
        )
        m.fit(Xtr, y_aft)
        preds.append(-m.predict(Xva))
    score_log(f"cb_aft_norm_l{int(l2)}", preds, time.time()-t2)

# Save all OOFs
np.savez(os.path.join(os.path.dirname(__file__), "..", "models", "exp6_oofs.npz"), **oofs)
print(f"\nSAVED {len(oofs)} OOFs to exp6_oofs.npz", flush=True)
