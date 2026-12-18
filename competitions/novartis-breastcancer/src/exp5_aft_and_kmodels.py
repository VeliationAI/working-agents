import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr
from sklearn.metrics.pairwise import rbf_kernel, laplacian_kernel, polynomial_kernel
from sklearn.kernel_ridge import KernelRidge

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import (
    concordance_index, make_repeated_stratified_splits, to_zscore, to_rank01,
    kaplan_meier_risk_target, expected_rank_survival_target,
)
from models import CoxPHRidge, PairwiseRankNetRidge, preprocess_fold
from exp4_breakthroughs import ParametricAFTRidge, CoxPHElasticNet


class StudentTAFTRidge:
    """Exact Student-t AFT (Log-t) with L2 penalty — even heavier tails than Log-Logistic!
    Wait: for censored survival S(z), uses Gaussian-approximate or Logistic-mixture?
    Actually use scipy.stats.t.logsf / logpdf (exact, vectorized!).
    """
    def __init__(self, df=4.0, alpha=1.0, shift=0.0, max_iter=150):
        self.df = float(df)
        self.alpha = float(alpha)
        self.shift = float(shift)
        self.max_iter = int(max_iter)

    def fit(self, X, times, events):
        from scipy.stats import t as student_t
        X = np.asarray(X, dtype=np.float64)
        y = np.log(np.maximum(np.asarray(times, dtype=np.float64) - self.shift, 1.0))
        e = np.asarray(events, dtype=np.float64)
        n, p = X.shape
        df = self.df
        alpha = self.alpha

        def loss_and_grad(params):
            w, b, ls = params[:p], params[p], np.clip(params[p+1], -3.0, 3.0)
            sig = np.exp(ls)
            inv_sig = 1.0 / sig
            z = np.clip((y - b - X @ w) * inv_sig, -20.0, 20.0)
            lf = student_t.logpdf(z, df)
            lsf = student_t.logsf(z, df)
            d_ev = (df + 1.0) * z / (df + z * z)
            d_cen = np.clip(np.exp(lf - lsf), 0.0, 50.0)
            nll = -np.mean(e * (lf - ls) + (1.0 - e) * lsf)
            loss = nll + 0.5 * alpha * np.dot(w, w)
            d_z = (e * d_ev + (1.0 - e) * d_cen) / n
            return loss, np.concatenate([-(X.T @ d_z) * inv_sig + alpha * w, [-np.sum(d_z) * inv_sig, np.mean(e) - np.sum(d_z * z)]])

        init = np.zeros(p + 2); init[p] = float(np.median(y))
        res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = res.x[:p]
        return self

    def predict(self, X):
        return -(np.asarray(X, dtype=np.float64) @ self.coef_)


class AFTElasticNet:
    """Exact Log-Logistic AFT with L1 + L2 penalty via split-variable L-BFGS-B."""
    def __init__(self, alpha=0.5, l1_ratio=0.05, shift=0.0, max_iter=200):
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.shift = float(shift)
        self.max_iter = int(max_iter)

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        y = np.log(np.maximum(np.asarray(times, dtype=np.float64) - self.shift, 1.0))
        e = np.asarray(events, dtype=np.float64)
        n, p = X.shape
        l1 = self.alpha * self.l1_ratio
        l2 = self.alpha * (1.0 - self.l1_ratio)

        def loss_and_grad(u):
            wp, wm, b, ls = u[:p], u[p:2*p], u[2*p], np.clip(u[2*p+1], -3.0, 3.0)
            w = wp - wm
            sig = np.exp(ls); inv_sig = 1.0 / sig
            z = np.clip((y - b - X @ w) * inv_sig, -25.0, 25.0)
            lf = -z - 2.0 * np.logaddexp(0.0, -z)
            lsf = -np.logaddexp(0.0, z)
            sz = expit(z)
            d_z = (e * (2.0 * sz - 1.0) + (1.0 - e) * sz) / n
            nll = -np.mean(e * (lf - ls) + (1.0 - e) * lsf)
            loss = nll + l1 * np.sum(wp + wm) + 0.5 * l2 * np.dot(w, w)
            gw = -(X.T @ d_z) * inv_sig + l2 * w
            return loss, np.concatenate([gw + l1, -gw + l1, [-np.sum(d_z) * inv_sig, np.mean(e) - np.sum(d_z * z)]])

        init = np.zeros(2*p + 2); init[2*p] = float(np.median(y))
        bounds = [(0.0, None)] * (2*p) + [(None, None), (-3.0, 3.0)]
        res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": self.max_iter})
        self.coef_ = res.x[:p] - res.x[p:2*p]
        return self

    def predict(self, X):
        return -(np.asarray(X, dtype=np.float64) @ self.coef_)


def get_feature_sets(feat_tr):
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
    # Ultra-curated minimal-noise interactions added on top of strongest drivers
    fs_noecg = uniq(strong_core + prior_lean + ecog_clean + vs_d + qol_d)
    fs_qol = uniq(strong_core + prior_lean + ecog_clean + qol_d)
    fs_core = uniq(strong_core + prior_lean + ecog_clean)
    # Without age_gte80 (for S1 RCT safety check)
    fs_noecg_s1 = [c for c in fs_noecg if c != "age_gte80"]
    mhsoc = uniq([c for c in feat_tr.columns if c.startswith("MHSOC_") and (feat_tr[c] > 0).sum() >= 30])
    cmatc = uniq([c for c in feat_tr.columns if c.startswith("CMATC_") and (feat_tr[c] > 0).sum() >= 25])
    return {
        "noecg": fs_noecg,
        "qol": fs_qol,
        "core": fs_core,
        "noecg_s1": fs_noecg_s1,
        "noecg_soc": uniq(fs_noecg + mhsoc),
        "noecg_s2": uniq(fs_noecg + mhsoc + cmatc),
    }


def make_spectral(X_tr, X_va, kernel, gamma_mult, rank=200):
    gamma = gamma_mult / max(X_tr.shape[1], 1)
    if kernel == "rbf":
        K_tr = rbf_kernel(X_tr, X_tr, gamma=gamma)
        K_va = rbf_kernel(X_va, X_tr, gamma=gamma)
    elif kernel == "laplacian":
        K_tr = laplacian_kernel(X_tr, X_tr, gamma=gamma)
        K_va = laplacian_kernel(X_va, X_tr, gamma=gamma)
    elif kernel == "poly2":
        K_tr = polynomial_kernel(X_tr, X_tr, degree=2, gamma=gamma, coef0=1.0)
        K_va = polynomial_kernel(X_va, X_tr, degree=2, gamma=gamma, coef0=1.0)
    rm = K_tr.mean(axis=1, keepdims=True); cm = K_tr.mean(axis=0, keepdims=True); tm = K_tr.mean()
    K_tr_c = K_tr - rm - cm + tm
    K_va_c = K_va - K_va.mean(axis=1, keepdims=True) - cm + tm
    ev, U = np.linalg.eigh(K_tr_c)
    order = np.argsort(-ev)
    r = min(rank, int((ev > 1e-8).sum()))
    s = ev[order[:r]]; U = U[:, order[:r]]
    return U * np.sqrt(s)[None, :], K_va_c @ (U / np.sqrt(s)[None, :])


if __name__ == "__main__":
    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
    feat_tr, main_tr, _ = build_features(DATA_DIR, "train")
    T = main_tr["PROGRESSDAY"].values.astype(np.float64)
    E = main_tr["PROGRESS"].values.astype(np.int32)
    proxies = make_domain_proxies(main_tr, feat_tr)
    fsets = get_feature_sets(feat_tr)
    fs = fsets["noecg"]
    print(f"fs_noecg={len(fs)}, fs_qol={len(fsets['qol'])}, fs_core={len(fsets['core'])}", flush=True)

    # 3 repeats x 10 folds = 30 folds
    splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=3, seed=42)
    flat_folds = [(r, tr_i, va_i) for r, fl in enumerate(splits) for tr_i, va_i in fl]

    # Precompute scaled matrices ONCE for speed!
    t0 = time.time()
    cache_std = [preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], cols=fs, scale="std", clip_q=0.01) for _, ti, vi in flat_folds]
    cache_rg = [preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], cols=fs, scale="rankgauss", clip_q=0.01, seed=42+r) for r, ti, vi in flat_folds]
    print(f"Cached std & rankgauss in {time.time()-t0:.1f}s", flush=True)

    oofs = {}
    def score_and_log(nm, fold_preds, dt):
        rep_oofs = [np.zeros(len(T)) for _ in range(3)]
        for (r, _, vi), p in zip(flat_folds, fold_preds):
            rep_oofs[r][vi] = p
        rep_cs = [concordance_index(T, E, o) for o in rep_oofs]
        avg = np.mean([to_zscore(o) for o in rep_oofs], axis=0)
        ca = concordance_index(T, E, avg)
        cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg[proxies["rct_elig"]])
        cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg[proxies["complete"]])
        cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], avg[proxies["rct_nsai"]])
        cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], avg[proxies["young_premeno"]])
        cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], avg[proxies["fulvestrant"]])
        print(f"{nm:30s} | all={ca:.4f} (sd={np.std(rep_cs):.4f}) rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} | {dt:4.1f}s", flush=True)
        oofs[nm] = avg

    print("\n=== 1. Parametric AFT (Logistic / Normal / Weibull / Student-t) & ElasticNet ===", flush=True)
    for dist in ["logistic", "normal", "weibull"]:
        for shift in [0.0, 99.0]:
            for a in [0.3, 0.6, 1.0]:
                t1 = time.time()
                preds = [ParametricAFTRidge(dist=dist, alpha=a, shift=shift).fit(Xtr, T[ti], E[ti]).predict(Xva)
                         for (Xtr, Xva, _), (_, ti, _) in zip(cache_std, flat_folds)]
                score_and_log(f"aft_{dist[:4]}_s{int(shift)}_a{a}", preds, time.time()-t1)

    for nm, a, shift in [("aft_logi_rg_s0_a0.6", 0.6, 0.0), ("aft_logi_rg_s99_a0.6", 0.6, 99.0), ("aft_norm_rg_s0_a0.6", 0.6, 0.0)]:
        t1 = time.time()
        dist = "logistic" if "logi" in nm else "normal"
        preds = [ParametricAFTRidge(dist=dist, alpha=a, shift=shift).fit(Xtr, T[ti], E[ti]).predict(Xva)
                 for (Xtr, Xva, _), (_, ti, _) in zip(cache_rg, flat_folds)]
        score_and_log(nm, preds, time.time()-t1)

    for df in [3.0, 6.0]:
        t1 = time.time()
        preds = [StudentTAFTRidge(df=df, alpha=0.6, shift=0.0).fit(Xtr, T[ti], E[ti]).predict(Xva)
                 for (Xtr, Xva, _), (_, ti, _) in zip(cache_std, flat_folds)]
        score_and_log(f"aft_t{int(df)}_s0_a0.6", preds, time.time()-t1)

    for a, l1r in [(0.4, 0.04), (0.6, 0.03), (0.8, 0.02)]:
        t1 = time.time()
        preds = [AFTElasticNet(alpha=a, l1_ratio=l1r, shift=0.0).fit(Xtr, T[ti], E[ti]).predict(Xva)
                 for (Xtr, Xva, _), (_, ti, _) in zip(cache_std, flat_folds)]
        score_and_log(f"aft_enet_a{a}_r{l1r}", preds, time.time()-t1)

    # Feature subset check with best aft_logi_s0_a0.6
    print("\n=== 2. Feature Subsets with aft_logi (s0, a=0.6) ===", flush=True)
    for fnm in ["qol", "core", "noecg_soc", "noecg_s2"]:
        cols = fsets[fnm]
        t1 = time.time()
        preds = []
        for _, ti, vi in flat_folds:
            Xtr, Xva, _ = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], cols=cols, scale="std", clip_q=0.01)
            preds.append(ParametricAFTRidge(dist="logistic", alpha=0.6, shift=0.0).fit(Xtr, T[ti], E[ti]).predict(Xva))
        score_and_log(f"aft_logi_{fnm}", preds, time.time()-t1)

    # 3. Cached Spectral Kernel CoxPH & Kernel Log-Logistic AFT!
    print("\n=== 3. Cached Spectral Kernel CoxPH & Kernel Log-Logistic AFT ===", flush=True)
    for kern, gm in [("rbf", 0.35), ("rbf", 0.7), ("poly2", 1.0), ("laplacian", 0.5)]:
        t1 = time.time()
        kcache = [make_spectral(Xtr, Xva, kern, gm, rank=160) for Xtr, Xva, _ in cache_std]
        print(f"  [eigh {kern} g={gm} done in {time.time()-t1:.1f}s]", flush=True)
        for a in [0.002, 0.005, 0.012]:
            t2 = time.time()
            preds = [CoxPHRidge(alpha=a).fit(Ztr, T[ti], E[ti]).predict(Zva)
                     for (Ztr, Zva), (_, ti, _) in zip(kcache, flat_folds)]
            score_and_log(f"kcox_{kern[:3]}_g{gm}_a{a}", preds, time.time()-t2)
        for a in [0.001, 0.003, 0.008]:
            t2 = time.time()
            preds = [ParametricAFTRidge(dist="logistic", alpha=a, shift=0.0).fit(Ztr, T[ti], E[ti]).predict(Zva)
                     for (Ztr, Zva), (_, ti, _) in zip(kcache, flat_folds)]
            score_and_log(f"kaft_{kern[:3]}_g{gm}_a{a}", preds, time.time()-t2)

    # 4. Anchor Cox, RankNet, KRR, ElasticNet Cox
    print("\n=== 4. Anchor Cox / RankNet / KRR ===", flush=True)
    for a in [0.8, 1.5]:
        t1 = time.time()
        preds = [CoxPHRidge(alpha=a).fit(Xtr, T[ti], E[ti]).predict(Xva)
                 for (Xtr, Xva, _), (_, ti, _) in zip(cache_std, flat_folds)]
        score_and_log(f"cox_noecg_a{a}", preds, time.time()-t1)

    t1 = time.time()
    preds = [CoxPHElasticNet(alpha=0.4, l1_ratio=0.04).fit(Xtr, T[ti], E[ti]).predict(Xva)
             for (Xtr, Xva, _), (_, ti, _) in zip(cache_std, flat_folds)]
    score_and_log("cox_enet_a0.4_r0.04", preds, time.time()-t1)

    for a in [0.5, 1.0]:
        t1 = time.time()
        preds = [PairwiseRankNetRidge(alpha=a, max_iter=80).fit(Xtr, T[ti], E[ti]).predict(Xva)
                 for (Xtr, Xva, _), (_, ti, _) in zip(cache_std, flat_folds)]
        score_and_log(f"rank_noecg_a{a}", preds, time.time()-t1)

    for kern, gm, a in [("rbf", 0.35, 3.0), ("rbf", 0.6, 5.0), ("poly", 1.0, 50.0), ("laplacian", 0.5, 3.0)]:
        t1 = time.time()
        preds = []
        for (Xtr, Xva, _), (_, ti, _) in zip(cache_std, flat_folds):
            y = expected_rank_survival_target(T[ti], E[ti]); y -= y.mean()
            preds.append(KernelRidge(alpha=a, kernel=kern, gamma=gm/len(fs), degree=2).fit(Xtr, y).predict(Xva))
        score_and_log(f"krr_{kern[:3]}_borda", preds, time.time()-t1)

    np.savez(os.path.join(os.path.dirname(__file__), "..", "models", "exp5_oofs.npz"), **oofs)
    print(f"\nSAVED {len(oofs)} OOFs to exp5_oofs.npz", flush=True)
