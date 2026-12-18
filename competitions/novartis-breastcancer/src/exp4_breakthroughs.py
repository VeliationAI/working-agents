import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr
from sklearn.metrics.pairwise import rbf_kernel, laplacian_kernel, polynomial_kernel, cosine_similarity
from sklearn.kernel_ridge import KernelRidge
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import (
    concordance_index, make_repeated_stratified_splits, to_zscore, to_rank01,
    kaplan_meier_risk_target, expected_rank_survival_target, nelson_aalen_risk_target,
    breslow_martingale_target,
)
from models import CoxPHRidge, PairwiseRankNetRidge, preprocess_fold


class ParametricAFTRidge:
    """Exact Parametric Accelerated Failure Time model with L2 penalty (no external deps).
    Models log(T - shift) = intercept + X @ w + sigma * eps.
    dist in {'normal', 'logistic', 'weibull'}.
    Returns -X @ w (higher = shorter survival = higher risk).
    """

    def __init__(self, dist="normal", alpha=2.0, shift=0.0, max_iter=200):
        self.dist = dist
        self.alpha = float(alpha)
        self.shift = float(shift)
        self.max_iter = int(max_iter)
        self.coef_ = None

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        y = np.log(np.maximum(np.asarray(times, dtype=np.float64) - self.shift, 1.0))
        e = np.asarray(events, dtype=np.float64)
        n, p = X.shape
        alpha = self.alpha
        dist = self.dist

        def loss_and_grad(params):
            w = params[:p]
            b = params[p]
            log_sig = np.clip(params[p + 1], -3.0, 3.0)
            sig = np.exp(log_sig)
            inv_sig = 1.0 / sig
            z = np.clip((y - b - X @ w) * inv_sig, -25.0, 25.0)

            if dist == "normal":
                # log f(z) = -0.5*z^2 - 0.5*log(2pi), log S(z) = log_ndtr(-z)
                log_f = -0.5 * z * z
                log_s = log_ndtr(-z)
                # d(-log f)/dz = z; d(-log S)/dz = phi(z) / S(z) = exp(-0.5*z^2 - 0.5*log(2pi) - log_s)
                d_nll_dz_ev = z
                d_nll_dz_cen = np.exp(-0.5 * z * z - 0.5 * np.log(2.0 * np.pi) - log_s)
                d_nll_dz_cen = np.clip(d_nll_dz_cen, 0.0, 50.0)
            elif dist == "logistic":
                # log f(z) = -z - 2*log(1+exp(-z)), log S(z) = -log(1+exp(z))
                log_f = -z - 2.0 * np.logaddexp(0.0, -z)
                log_s = -np.logaddexp(0.0, z)
                sz = expit(z)
                d_nll_dz_ev = 2.0 * sz - 1.0
                d_nll_dz_cen = sz
            elif dist == "weibull":
                # Extreme value min: log f(z) = z - exp(z), log S(z) = -exp(z)
                ez = np.exp(np.clip(z, -25.0, 10.0))
                log_f = z - ez
                log_s = -ez
                d_nll_dz_ev = ez - 1.0
                d_nll_dz_cen = ez
            else:
                raise ValueError(dist)

            nll = -np.mean(e * (log_f - log_sig) + (1.0 - e) * log_s)
            loss = nll + 0.5 * alpha * np.dot(w, w)

            d_z = (e * d_nll_dz_ev + (1.0 - e) * d_nll_dz_cen) / n
            gw = -(X.T @ d_z) * inv_sig + alpha * w
            gb = -np.sum(d_z) * inv_sig
            g_ls = np.mean(e) - np.sum(d_z * z)
            return loss, np.concatenate([gw, [gb, g_ls]])

        init = np.zeros(p + 2, dtype=np.float64)
        init[p] = float(np.median(y))
        init[p + 1] = 0.0
        res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter, "ftol": 1e-10})
        self.coef_ = res.x[:p]
        self.intercept_ = res.x[p]
        self.sigma_ = float(np.exp(res.x[p + 1]))
        return self

    def predict(self, X):
        return -(np.asarray(X, dtype=np.float64) @ self.coef_)


class CoxPHElasticNet:
    """Exact Breslow Cox PH with L1 + L2 penalty via split-variable L-BFGS-B (w = wp - wm, >=0)."""

    def __init__(self, alpha=1.0, l1_ratio=0.15, max_iter=250):
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.max_iter = int(max_iter)
        self.coef_ = None

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        t = np.asarray(times, dtype=np.float64)
        e = np.asarray(events, dtype=np.int32)
        order = np.argsort(-t, kind="mergesort")
        Xs, ts, es = X[order], t[order], e[order].astype(np.float64)
        _, p = Xs.shape
        n_ev = max(es.sum(), 1.0)
        _, inv, counts = np.unique(-ts, return_inverse=True, return_counts=True)
        group_end = np.cumsum(counts) - 1
        end_idx = group_end[inv]
        start_idx = (group_end - counts + 1)[inv]
        l1 = self.alpha * self.l1_ratio
        l2 = self.alpha * (1.0 - self.l1_ratio)

        def loss_and_grad(u):
            wp, wm = u[:p], u[p:]
            w = wp - wm
            eta = np.clip(Xs @ w, -30.0, 30.0)
            exp_eta = np.exp(eta)
            denom = np.cumsum(exp_eta)[end_idx]
            nll = -np.sum(es * (eta - np.log(denom + 1e-30))) / n_ev
            loss = nll + l1 * np.sum(wp + wm) + 0.5 * l2 * np.dot(w, w)
            rev_cum = np.cumsum((es / (denom + 1e-30))[::-1])[::-1]
            d_eta = (-es + exp_eta * rev_cum[start_idx]) / n_ev
            gw = Xs.T @ d_eta + l2 * w
            return loss, np.concatenate([gw + l1, -gw + l1])

        bounds = [(0.0, None)] * (2 * p)
        res = minimize(loss_and_grad, np.zeros(2 * p), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": self.max_iter})
        self.coef_ = res.x[:p] - res.x[p:]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_


def kernel_feature_map(X_tr, X_va, X_te=None, kernel="rbf", gamma_mult=0.5, rank=220, degree=2):
    """Exact Nystroem / spectral RKHS embedding: K_tr ~ Z_tr @ Z_tr.T (centered in RKHS!)."""
    p = max(X_tr.shape[1], 1)
    gamma = gamma_mult / p
    if kernel == "rbf":
        K_tr = rbf_kernel(X_tr, X_tr, gamma=gamma)
        K_va = rbf_kernel(X_va, X_tr, gamma=gamma)
        K_te = rbf_kernel(X_te, X_tr, gamma=gamma) if X_te is not None else None
    elif kernel == "laplacian":
        K_tr = laplacian_kernel(X_tr, X_tr, gamma=gamma)
        K_va = laplacian_kernel(X_va, X_tr, gamma=gamma)
        K_te = laplacian_kernel(X_te, X_tr, gamma=gamma) if X_te is not None else None
    elif kernel == "poly":
        K_tr = polynomial_kernel(X_tr, X_tr, degree=degree, gamma=gamma, coef0=1.0)
        K_va = polynomial_kernel(X_va, X_tr, degree=degree, gamma=gamma, coef0=1.0)
        K_te = polynomial_kernel(X_te, X_tr, degree=degree, gamma=gamma, coef0=1.0) if X_te is not None else None
    elif kernel == "cosine":
        K_tr = cosine_similarity(X_tr, X_tr)
        K_va = cosine_similarity(X_va, X_tr)
        K_te = cosine_similarity(X_te, X_tr) if X_te is not None else None
    else:
        raise ValueError(kernel)

    # Center kernel matrix (fits in RKHS without intercept bias)
    row_mean = K_tr.mean(axis=1, keepdims=True)
    col_mean = K_tr.mean(axis=0, keepdims=True)
    tot_mean = K_tr.mean()
    K_tr_c = K_tr - row_mean - col_mean + tot_mean
    K_va_c = K_va - K_va.mean(axis=1, keepdims=True) - col_mean + tot_mean
    K_te_c = (K_te - K_te.mean(axis=1, keepdims=True) - col_mean + tot_mean) if K_te is not None else None

    eigvals, eigvecs = np.linalg.eigh(K_tr_c)
    order = np.argsort(-eigvals)
    r = min(rank, int((eigvals > 1e-8).sum()))
    top = order[:r]
    s = eigvals[top]
    U = eigvecs[:, top]
    Z_tr = U * np.sqrt(s)[None, :]
    proj = U / np.sqrt(s)[None, :]
    Z_va = K_va_c @ proj
    Z_te = (K_te_c @ proj) if K_te_c is not None else None
    return Z_tr, Z_va, Z_te


if __name__ == "__main__":
    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
    feat_tr, main_tr, meta = build_features(DATA_DIR, "train")
    T = main_tr["PROGRESSDAY"].values.astype(np.float64)
    E = main_tr["PROGRESS"].values.astype(np.int32)
    proxies = make_domain_proxies(main_tr, feat_tr)
    nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)

    def uniq(lst):
        return [c for c in dict.fromkeys(lst) if c in nonconst]

    strong_core = uniq([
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
        "sae_count_log", "ctc_count_log", "mh_count_log", "cm_count_log", "cm_mh_ratio", "cm_minus_mh_log", "sae_ctc_ratio",
    ])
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

    fs_core = uniq(strong_core + prior_lean + ecog_clean)  # 126
    fs_noecg = uniq(strong_core + prior_lean + ecog_clean + vs_d + qol_d)  # 139
    fs_qol_only = uniq(strong_core + prior_lean + ecog_clean + qol_d)  # 132

    splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=3, seed=42)

    def eval_fn(label, fn):
        t0 = time.time()
        rep_oofs = []
        for r, folds in enumerate(splits):
            oof = np.zeros(len(T))
            for tr_i, va_i in folds:
                oof[va_i] = fn(tr_i, va_i, r)
            rep_oofs.append(oof)
        avg = np.mean([to_zscore(o) for o in rep_oofs], axis=0)
        ca = concordance_index(T, E, avg)
        cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg[proxies["rct_elig"]])
        cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg[proxies["complete"]])
        cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], avg[proxies["rct_nsai"]])
        cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], avg[proxies["young_premeno"]])
        cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], avg[proxies["fulvestrant"]])
        print(f"{label:32s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} | {time.time()-t0:4.1f}s", flush=True)
        return avg

    oofs = {}

    # 1. Parametric AFT Ridge (Normal, Logistic, Weibull, T vs T-99)
    print("=== 1. Parametric AFT Ridge & ElasticNet Cox ===", flush=True)
    for dist in ["normal", "logistic", "weibull"]:
        for shift in [0.0, 99.0]:
            for a in [1.0, 3.0]:
                def _fn(tr_i, va_i, r, dist=dist, shift=shift, a=a):
                    Xtr, Xva, _ = preprocess_fold(feat_tr.iloc[tr_i], feat_tr.iloc[va_i], cols=fs_noecg, scale="std")
                    return ParametricAFTRidge(dist=dist, alpha=a, shift=shift).fit(Xtr, T[tr_i], E[tr_i]).predict(Xva)
                nm = f"aft_{dist[:4]}_s{int(shift)}_a{a}"
                oofs[nm] = eval_fn(nm, _fn)

    for a, l1r in [(0.3, 0.05), (0.8, 0.03), (1.5, 0.02), (0.5, 0.08)]:
        def _fn(tr_i, va_i, r, a=a, l1r=l1r):
            Xtr, Xva, _ = preprocess_fold(feat_tr.iloc[tr_i], feat_tr.iloc[va_i], cols=fs_noecg, scale="std")
            return CoxPHElasticNet(alpha=a, l1_ratio=l1r).fit(Xtr, T[tr_i], E[tr_i]).predict(Xva)
        nm = f"cox_enet_a{a}_r{l1r}"
        oofs[nm] = eval_fn(nm, _fn)

    # 2. Exact Kernel CoxPH & Kernel AFT!
    print("\n=== 2. Spectral Kernel CoxPH & Kernel AFT (RBF / Lap / Poly2 / Cosine) ===", flush=True)
    # Precompute spectral maps per fold for speed? Actually compute inside loop (0.05s/fold = 1.5s/30 folds!)
    for kern, gm, deg in [("rbf", 0.3, 2), ("rbf", 0.6, 2), ("rbf", 1.2, 2), ("laplacian", 0.5, 2), ("poly", 1.0, 2), ("cosine", 1.0, 2)]:
        for a in [0.015, 0.05, 0.15]:
            def _fn(tr_i, va_i, r, kern=kern, gm=gm, deg=deg, a=a):
                Xtr, Xva, _ = preprocess_fold(feat_tr.iloc[tr_i], feat_tr.iloc[va_i], cols=fs_noecg, scale="std")
                Ztr, Zva, _ = kernel_feature_map(Xtr, Xva, kernel=kern, gamma_mult=gm, rank=180, degree=deg)
                return CoxPHRidge(alpha=a).fit(Ztr, T[tr_i], E[tr_i]).predict(Zva)
            nm = f"kcox_{kern[:3]}_g{gm}_a{a}"
            oofs[nm] = eval_fn(nm, _fn)

    # 3. Kernel Pairwise RankNet (top kernels!)
    print("\n=== 3. Spectral Kernel Pairwise RankNet ===", flush=True)
    for kern, gm in [("rbf", 0.3), ("rbf", 0.6), ("poly", 1.0)]:
        def _fn(tr_i, va_i, r, kern=kern, gm=gm):
            Xtr, Xva, _ = preprocess_fold(feat_tr.iloc[tr_i], feat_tr.iloc[va_i], cols=fs_noecg, scale="std")
            Ztr, Zva, _ = kernel_feature_map(Xtr, Xva, kernel=kern, gamma_mult=gm, rank=150)
            return PairwiseRankNetRidge(alpha=0.02, max_iter=80).fit(Ztr, T[tr_i], E[tr_i]).predict(Zva)
        nm = f"krank_{kern[:3]}_g{gm}"
        oofs[nm] = eval_fn(nm, _fn)

    # 4. Also baseline Cox/Rank/KRR on fs_core vs fs_noecg vs fs_qol_only for exact same 3x10 splits
    print("\n=== 4. Exact-split Anchor Models ===", flush=True)
    for nm, cols, mtype, a in [
        ("cox_noecg_a1.5", fs_noecg, "cox", 1.5),
        ("cox_qol_a1.5", fs_qol_only, "cox", 1.5),
        ("cox_core_a1.5", fs_core, "cox", 1.5),
        ("rank_noecg_a0.7", fs_noecg, "rank", 0.7),
        ("rank_qol_a0.7", fs_qol_only, "rank", 0.7),
        ("krr_borda_noecg", fs_noecg, "krr_b", 3.0),
        ("krr_km_noecg", fs_noecg, "krr_k", 3.0),
    ]:
        def _fn(tr_i, va_i, r, cols=cols, mtype=mtype, a=a):
            Xtr, Xva, _ = preprocess_fold(feat_tr.iloc[tr_i], feat_tr.iloc[va_i], cols=cols, scale="std")
            if mtype == "cox":
                return CoxPHRidge(alpha=a).fit(Xtr, T[tr_i], E[tr_i]).predict(Xva)
            if mtype == "rank":
                return PairwiseRankNetRidge(alpha=a, max_iter=80).fit(Xtr, T[tr_i], E[tr_i]).predict(Xva)
            y = expected_rank_survival_target(T[tr_i], E[tr_i]) if mtype == "krr_b" else kaplan_meier_risk_target(T[tr_i], E[tr_i], "exact")
            y = y - y.mean()
            return KernelRidge(alpha=a, kernel="rbf", gamma=0.35/len(cols)).fit(Xtr, y).predict(Xva)
        oofs[nm] = eval_fn(nm, _fn)

    np.savez(os.path.join(os.path.dirname(__file__), "..", "models", "exp4_oofs.npz"), **oofs)
    print(f"SAVED {len(oofs)} OOFs to exp4_oofs.npz", flush=True)
