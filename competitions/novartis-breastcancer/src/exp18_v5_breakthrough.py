"""Exp 18: V5 breakthrough — cont-only clipping fix + pruned V5 biological gems + full diverse model suite (4x5 CV).
Saves (4, 1146) OOFs to models/exp18_oofs_4x5.npz.
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.preprocessing import SplineTransformer, QuantileTransformer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))

import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from features_v4 import add_v4_features
from metrics import (
    concordance_index,
    make_repeated_stratified_splits,
    to_zscore,
    kaplan_meier_risk_target,
    expected_rank_survival_target,
)

DATA_DIR = os.path.join(BASE, "data")


def prep_v5(Ftr, Fva, cols, scale="std", clip_q=0.01, z_clip=8.0, seed=42):
    """Domain-safe preprocessing: median-impute first, quantile-clip ONLY continuous cols (nunique > 5)
    so rare binary oncology risk factors (er_neg, any_cns, therapy_chemo, etc.) are NEVER truncated/zeroed."""
    A = Ftr[cols].to_numpy(np.float64, copy=True)
    B = Fva[cols].to_numpy(np.float64, copy=True)
    ma, mb = ~np.isfinite(A), ~np.isfinite(B)
    med = np.nanmedian(A, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    A = np.where(ma, med, A)
    B = np.where(mb, med, B)
    if clip_q and clip_q > 0:
        for j in range(A.shape[1]):
            if len(np.unique(A[:, j])) > 5:
                lo, hi = np.quantile(A[:, j], [clip_q, 1.0 - clip_q])
                A[:, j] = np.clip(A[:, j], lo, hi)
                B[:, j] = np.clip(B[:, j], lo, hi)
    if scale == "rankgauss":
        nu = np.array([len(np.unique(A[:, j])) for j in range(A.shape[1])])
        cont = nu > 8
        if cont.any():
            qt = QuantileTransformer(n_quantiles=min(200, len(A)), output_distribution="normal", random_state=seed)
            A[:, cont] = qt.fit_transform(A[:, cont])
            B[:, cont] = qt.transform(B[:, cont])
    mu = A.mean(axis=0)
    sd = np.where(A.std(axis=0) > 1e-8, A.std(axis=0), 1.0)
    A = (A - mu) / sd
    B = (B - mu) / sd
    if z_clip is not None:
        A = np.clip(A, -z_clip, z_clip)
        B = np.clip(B, -z_clip, z_clip)
    return A, B


def spectral_map_gpu(Xtr, Xva, kernel="poly2", gamma_mult=1.0, coef0=1.0, c_poly=0.5, rank=190):
    A = torch.from_numpy(Xtr).to(DEVICE, dtype=torch.float64)
    B = torch.from_numpy(Xva).to(DEVICE, dtype=torch.float64)
    p = max(Xtr.shape[1], 1)
    gamma = gamma_mult / p
    if kernel == "poly2":
        Ktr = (gamma * (A @ A.T) + coef0).pow(2)
        Kva = (gamma * (B @ A.T) + coef0).pow(2)
    elif kernel == "poly2_c":
        lin, linv = (A @ A.T) / p, (B @ A.T) / p
        Ktr = 2.0 * lin + 2.0 * c_poly * (lin * lin)
        Kva = 2.0 * linv + 2.0 * c_poly * (linv * linv)
    elif kernel == "rbf":
        Ktr = torch.exp(-gamma * torch.cdist(A, A, p=2.0).pow(2))
        Kva = torch.exp(-gamma * torch.cdist(B, A, p=2.0).pow(2))
    elif kernel == "laplacian":
        Ktr = torch.exp(-gamma * torch.cdist(A, A, p=1.0))
        Kva = torch.exp(-gamma * torch.cdist(B, A, p=1.0))
    rm, cm, tm = Ktr.mean(1, keepdim=True), Ktr.mean(0, keepdim=True), Ktr.mean()
    Kc = Ktr - rm - cm + tm
    Kvc = Kva - Kva.mean(1, keepdim=True) - cm + tm
    ev, U = torch.linalg.eigh(Kc)
    ev, U = ev.flip(0), U.flip(1)
    r = min(rank, int((ev > 1e-8).sum().item()))
    s, U = ev[:r], U[:, :r]
    return (U * torch.sqrt(s)[None, :]).cpu().numpy(), (Kvc @ (U / torch.sqrt(s)[None, :])).cpu().numpy()


def fit_pairwise_ridge_gpu(Ztr, Tt, Et, Zva, alpha=0.02, gap_alpha=0.35, sw=None, max_iter=35):
    """Fast GPU primal pairwise ranking ridge (works on raw X or spectral kernel Z)."""
    t, e = np.asarray(Tt, np.float64), np.asarray(Et, np.int32)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    ii, jj = np.where(ok & (e[:, None] == 1))
    if gap_alpha > 0:
        ts = np.maximum(t - 99.0, 1.0)
        pw = np.maximum(np.log(ts[jj] / ts[ii]), 1e-3) ** gap_alpha
    else:
        pw = np.ones(len(ii), np.float64)
    if sw is not None:
        pw = pw * sw[ii]
    pw = pw / pw.sum()

    Xt = torch.from_numpy(Ztr).to(DEVICE, dtype=torch.float32)
    Xv = torch.from_numpy(Zva).to(DEVICE, dtype=torch.float32)
    it, jt = torch.from_numpy(ii).to(DEVICE), torch.from_numpy(jj).to(DEVICE)
    pt = torch.from_numpy(pw.astype(np.float32)).to(DEVICE)
    w = torch.zeros(Xt.shape[1], device=DEVICE, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        r = torch.clamp(Xt @ w, -25.0, 25.0)
        loss = torch.sum(pt * F.softplus(r[jt] - r[it])) + 0.5 * alpha * torch.dot(w, w)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Xv @ w).cpu().numpy().astype(np.float64)


def fit_aft_enet(Xtr, Tt, Et, Xva, l1=0.004, l2=0.5, shift=99.0):
    y = np.log(np.maximum(Tt - shift, 1.0))
    e = Et.astype(np.float64)
    n, p = Xtr.shape
    def lg(params):
        wp, wn = params[:p], params[p:2*p]
        w = wp - wn
        b, ls = params[2*p], np.clip(params[2*p+1], -3.0, 3.0)
        s = np.exp(ls)
        z = np.clip((y - b + Xtr @ w) / s, -25.0, 25.0)
        sp = np.logaddexp(0.0, z)
        sz = expit(z)
        loss = np.mean(e * (ls - z + 2.0 * sp) + (1.0 - e) * sp) + l1 * np.sum(wp + wn) + 0.5 * l2 * np.dot(w, w)
        dz = (e * (-1.0 + 2.0 * sz) + (1.0 - e) * sz) / (n * s)
        gw = Xtr.T @ dz + l2 * w
        return loss, np.concatenate([gw + l1, -gw + l1, [-np.sum(dz), np.mean(e) - np.sum(dz * (y - b + Xtr @ w))]])
    init = np.zeros(2*p + 2); init[2*p] = float(np.median(y))
    res = minimize(lg, init, jac=True, method="L-BFGS-B", bounds=[(0.0, None)]*(2*p) + [(None, None), (-3.0, 3.0)], options={"maxiter": 180})
    return Xva @ (res.x[:p] - res.x[p:2*p])


def rmst_pseudo_obs(times, events, tau):
    t, e = np.asarray(times, np.float64), np.asarray(events, np.int32)
    n = len(t)
    ut, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    ar = np.cumsum(cnt[::-1])[::-1].astype(np.float64)
    d = np.bincount(inv, weights=e).astype(np.float64)
    mask = ut < tau
    ut_m = ut[mask]; ml = len(ut_m)
    widths = np.maximum(np.diff(np.r_[99.0, ut_m, tau]), 0.0)
    full = float(widths[0] + np.sum(widths[1:] * np.cumprod(1.0 - d[:ml] / np.maximum(ar[:ml], 1.0))))
    po = np.zeros(n, np.float64)
    for i in range(n):
        k = inv[i]
        ar_i = ar[:ml].copy(); d_i = d[:ml].copy()
        ar_i[:min(k+1, ml)] -= 1.0
        if e[i] == 1 and k < ml:
            d_i[k] -= 1.0
        po[i] = n * full - (n - 1) * float(widths[0] + np.sum(widths[1:] * np.cumprod(1.0 - d_i / np.maximum(ar_i, 1.0))))
    return -po


class ResSurvMLP(nn.Module):
    def __init__(self, d_in, hidden=64, drop=0.50):
        super().__init__()
        self.skip = nn.Linear(d_in, 1)
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(hidden // 2, 1),
        )
        self.log_s = nn.Parameter(torch.tensor(0.0))
    def forward(self, x):
        return (self.skip(x) + 0.30 * self.net(x)).squeeze(-1)


def fit_mlp_aft_gpu(Xtr, Tt, Et, Xva, seeds=(11, 29, 47), epochs=120, wd=0.12, drop=0.50, lr=3.5e-3):
    y = np.log(np.maximum(Tt - 99.0, 1.0))
    xt = torch.from_numpy(Xtr).to(DEVICE, torch.float32)
    xv = torch.from_numpy(Xva).to(DEVICE, torch.float32)
    yt = torch.from_numpy(y).to(DEVICE, torch.float32)
    et = torch.from_numpy(Et.astype(np.float32)).to(DEVICE)
    preds = np.zeros(len(Xva), np.float64)
    for sd in seeds:
        torch.manual_seed(sd)
        m = ResSurvMLP(Xtr.shape[1], 64, drop).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            opt.zero_grad()
            r = m(xt); ls = torch.clamp(m.log_s, -2.5, 2.5)
            z = torch.clamp((yt + r) * torch.exp(-ls), -20.0, 20.0)
            sp = F.softplus(z)
            torch.mean(et * (ls - z + 2.0 * sp) + (1.0 - et) * sp).backward()
            opt.step(); sc.step()
        m.eval()
        with torch.no_grad():
            preds += to_zscore(m(xv).cpu().numpy()) / len(seeds)
    return preds


def fit_mlp_rank_gpu(Xtr, Tt, Et, Xva, seeds=(11, 29, 47), epochs=100, wd=0.12, drop=0.50, lr=3.5e-3):
    t, e = np.asarray(Tt, np.float64), np.asarray(Et, np.int32)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    ii, jj = np.where(ok & (e[:, None] == 1))
    ts = np.maximum(t - 99.0, 1.0)
    pw = np.maximum(np.log(ts[jj] / ts[ii]), 1e-3) ** 0.30; pw /= pw.sum()
    xt = torch.from_numpy(Xtr).to(DEVICE, torch.float32)
    xv = torch.from_numpy(Xva).to(DEVICE, torch.float32)
    it, jt = torch.from_numpy(ii).to(DEVICE), torch.from_numpy(jj).to(DEVICE)
    pt = torch.from_numpy(pw.astype(np.float32)).to(DEVICE)
    preds = np.zeros(len(Xva), np.float64)
    for sd in seeds:
        torch.manual_seed(sd + 100)
        m = ResSurvMLP(Xtr.shape[1], 64, drop).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            opt.zero_grad()
            r = torch.clamp(m(xt), -25.0, 25.0)
            torch.sum(pt * F.softplus(r[jt] - r[it])).backward()
            opt.step(); sc.step()
        m.eval()
        with torch.no_grad():
            preds += to_zscore(m(xv).cpu().numpy()) / len(seeds)
    return preds


def main():
    t0 = time.time()
    print(f"Device: {DEVICE}", flush=True)
    feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
    feat_tr = s2.add_v3_features(feat_tr, main_tr, DATA_DIR, "train")
    feat_tr = add_v4_features(feat_tr, main_tr, DATA_DIR, "train")
    feat_full, _, _ = bf_full(DATA_DIR, "train")

    # Add a few sibling biological candidates inspired by the 2 winning gems
    feat_tr["v5_wt_ontx_loss3"] = np.where(feat_tr["v4_wt_ontx_pct"].notna(), (feat_tr["v4_wt_ontx_pct"] <= -0.03).astype(float), np.nan)
    feat_tr["v5_grade_x_et_res"] = feat_tr["histgrad_high"].fillna(0.0) * feat_tr["et_resistant_any"]
    feat_tr["v5_pr_neg_x_et_res"] = feat_tr["pr_neg"].fillna(0.0) * feat_tr["et_resistant_any"]
    feat_tr["v5_pr_neg_x_young"] = feat_tr["pr_neg"].fillna(0.0) * feat_tr["age_young"]
    feat_tr["v5_grade_x_hr_weak"] = feat_tr["histgrad_high"].fillna(0.0) * np.maximum(feat_tr["pr_neg"].fillna(0.0), feat_tr["er_neg"].fillna(0.0))
    feat_tr["v5_age_old_x_ecog"] = feat_tr["age_old"] * feat_tr["ecog_last"].fillna(0.5)
    feat_tr["v5_wt_loss_x_ecog"] = np.where(feat_tr["v4_wt_ontx_pct"].notna(), -np.minimum(feat_tr["v4_wt_ontx_pct"], 0.0) * (1.0 + feat_tr["ecog_last"].fillna(0.5)), np.nan)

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
    vs_d = uniq(["sbp_last", "pp_last", "pooled_hr_last", "pooled_shock_last", "bmi_last", "wt_pct_delta", "wt_loss_gt3pct"])
    qol_d = uniq(["qol_comp_risk", "qol_comp_risk_first", "qol_comp_risk_last", "qol_comp_risk_delta", "qol_func_mean", "qol_symp_mean"])
    v3_clin = uniq([
        "v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_cls4",
        "v3_last_et_dur_log", "v3_last_et_prog", "v3_et_span_log", "v3_ch_before_et",
        "v3_pr_ln", "v3_pr_breast", "v3_pr_palliative", "v3_ecog_ewm60", "v3_ecog_max_d30",
    ])
    v3_med = uniq([c for c in feat_tr.columns if c.startswith("v3_") and c.endswith("_bin")])
    ecg_v4 = uniq([c for c in feat_tr.columns if ((c.startswith("ecg_") and not any(x in c for x in ("qrs", "pr_", "n_rows", "last_day"))) or c.startswith("v3_ecg_") or c in ("v4_qtcf_ge450", "v4_qtcf_delta_ontx", "v4_ecg_hr_delta_ontx", "v4_ecg_rr_delta_ontx", "v4_ecg_rr_mean_dd", "v4_ecg_qtcf_mean_dd"))])
    vs_v4 = uniq([c for c in feat_tr.columns if c.startswith("v3vs_") and not any(x in c for x in ("n_rows", "last_day"))] + vs_d + ["v4_wt_slope30", "v4_hr_slope30", "v4_sbp_slope30", "v4_pp_slope30", "v4_wt_ontx_pct", "v4_hr_nadir_peak", "v4_wt_nadir_peak", "v4_fused_hr_mean"])
    qol_v4 = uniq([c for c in feat_tr.columns if c.startswith(("qs1_", "qs2_", "qol_", "v4_score")) and not c.endswith("_n_rows")])

    fs_v3_nocnt = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin)
    fs_v3_reg = uniq(fs_v3_nocnt + cnt_cols + v3_med)

    # Diagnostic: which rare binary cols were truncated/zeroed by sub3 clip_q=0.01 or z_clip=5?
    rare = []
    for c in fs_v3_reg:
        vals = feat_tr[c].dropna().values
        if len(np.unique(vals)) <= 5:
            p = vals.mean()
            zmax = (vals.max() - p) / max(vals.std(), 1e-8)
            q99 = np.quantile(feat_tr[c].fillna(feat_tr[c].median()).values, 0.99)
            if zmax > 5.0 or q99 == 0:
                rare.append((c, round(p, 4), round(zmax, 2), q99))
    print(f"Rare cols truncated/zeroed by sub3 clip: {rare}\n", flush=True)

    splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=4, seed=42)
    flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]
    sw_rct = np.where(proxies["rct_elig"], 1.8, 1.0)
    sw_cmp = np.where(proxies["complete"], 1.6, 1.0)

    def show(nm, reps, dt=0.0):
        v = np.mean([to_zscore(reps[r]) for r in range(4)], axis=0)
        ca = concordance_index(T, E, v)
        cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], v[proxies["rct_elig"]])
        cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], v[proxies["complete"]])
        cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], v[proxies["rct_nsai"]])
        cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], v[proxies["young_premeno"]])
        cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], v[proxies["fulvestrant"]])
        print(f"  {nm:30s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} [{dt:.1f}s]", flush=True)
        return ca

    def ev_fn(nm, cols, fn, scale="std", z_clip=8.0, store=None):
        ts = time.time()
        reps = np.zeros((4, len(T)), np.float64)
        for fi, (r, ti, vi) in enumerate(flat):
            Xtr, Xva = prep_v5(feat_tr.iloc[ti], feat_tr.iloc[vi], cols, scale, 0.01, z_clip, 42 + fi)
            reps[r, vi] = fn(Xtr, T[ti], E[ti], Xva, ti, vi, fi)
        show(nm, reps, time.time() - ts)
        if store is not None:
            store[nm] = reps
        return reps

    # === PART 1: Gem Combination Check (AFT-Logistic, cont_only_clip) ===
    print("=== PART 1: V5 Gem Combination Check (cont_only_clip, AFT-Logistic a=0.6) ===", flush=True)
    gems_2 = ["v4_wt_ontx_pct", "v4_grade_x_pr_neg"]
    gems_5 = ["v4_wt_ontx_pct", "v4_grade_x_pr_neg", "v4_wt_slope30", "v4_ecg_rr_mean_dd", "v4_et_cls4_decay_3y"]
    gems_7 = gems_5 + ["v4_ps_resid_no", "v4_score1_mean"]
    gems_e4 = gems_5 + ["v4_ecog_slope30", "v4_ecog_twa", "v4_ecog_std", "v4_ecog_recovered"]
    for nm, extra in [
        ("V3_nocnt", []),
        ("+gems_2 (wt_ontx, gr_x_pr)", gems_2),
        ("+gems_5 (+slope, rr, cls4)", gems_5),
        ("+gems_7 (+resid_no, sc1)", gems_7),
        ("+gems_5+v4_ecog", gems_e4),
        ("+gems_5+wt_pct_delta", gems_5 + ["wt_pct_delta", "wt_loss_gt3pct"]),
        ("+gems_5+v5_siblings", gems_5 + ["v5_wt_ontx_loss3", "v5_grade_x_et_res", "v5_pr_neg_x_et_res", "v5_pr_neg_x_young", "v5_grade_x_hr_weak", "v5_age_old_x_ecog", "v5_wt_loss_x_ecog"]),
    ]:
        ev_fn(nm, uniq(fs_v3_nocnt + extra), lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.6, 99.0))
    for nm, extra in [("V3_reg", []), ("V3_reg+gems_2", gems_2), ("V3_reg+gems_5", gems_5), ("V3_reg+gems_7", gems_7)]:
        ev_fn(nm, uniq(fs_v3_reg + extra), lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.5, 99.0))
    for fc in ["wt_pct_delta", "v5_wt_ontx_loss3", "v5_grade_x_et_res", "v5_pr_neg_x_et_res", "v5_pr_neg_x_young", "v5_grade_x_hr_weak", "v5_age_old_x_ecog", "v5_wt_loss_x_ecog"]:
        ev_fn(f"gems2+{fc}", uniq(fs_v3_nocnt + gems_2 + [fc]), lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.6, 99.0))

    # === PART 2: Full Diverse Model Suite on V5 (gems_5) & V3 ===
    print("\n=== PART 2: Full Diverse Model Suite (4x5 CV, cont_only_clip) ===", flush=True)
    fs_n = uniq(fs_v3_nocnt + gems_5)
    fs_r = uniq(fs_v3_reg + gems_5)
    fs_t = uniq(fs_n + vs_d)
    fs_tr = uniq(fs_r + vs_d)
    fs_comp = uniq([
        "age_cap4", "age_sq", "is_premeno",
        "stage_init", "is_denovo", "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_dfi_decay_10y", "rec_relapse_lt5y",
        "meta", "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
        "n_meta_sites", "bone_only", "liver_or_cns", "visceral_proxy", "any_cns",
        "rec_her2", "pr_neg", "er_neg", "histgrad", "histgrad_high", "v4_grade_x_pr_neg",
        "therapy_fulv", "therapy_nsai", "therapy_sai",
        "pm_has", "pm_ongoing", "pm_prog_disc", "pm_tfi_decay_2y", "pm_tfi_decay_5y",
        "et_has", "et_n_lines", "et_tot_dur_log", "et_tfi_decay_2y", "et_tfi_decay_5y", "et_resistant_any", "et_has_ai_like", "v4_et_cls4_decay_3y",
        "ch_has", "ch_neoadj", "ch_tfi_decay_5y",
        "v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_dur_log", "v3_last_et_prog", "v3_ch_before_et",
        "pr_has", "v3_pr_ln", "v3_pr_palliative", "ps_has", "ps_recent_decay_5y",
        "ecog_last", "ecog_max", "ecog_delta", "v3_ecog_ewm60",
        "qol_comp_risk", "qol_comp_risk_last", "qol_comp_risk_delta",
        "v4_wt_ontx_pct", "v4_wt_slope30", "v4_ecg_rr_mean_dd",
    ])
    print(f"V5 sizes: nocnt={len(fs_n)}, reg={len(fs_r)}, tree={len(fs_t)}, comp={len(fs_comp)}, ecg={len(ecg_v4)}, vs={len(vs_v4)}", flush=True)

    oofs = {}
    # Precompute RMST pseudo-observations once per fold (fast!)
    print("Precomputing RMST pseudo-obs...", flush=True)
    tp = time.time()
    po_cache = {}
    for fi, (r, ti, vi) in enumerate(flat):
        po_cache[fi] = [rmst_pseudo_obs(T[ti], E[ti], tau) for tau in (450.0, 900.0, 1400.0)]
    print(f"  done in {time.time()-tp:.1f}s", flush=True)

    # A. Linear Parametric AFT / Cox / IPCW / RankNet / ElasticNet
    ev_fn("aft_n_logi_a0.5", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.5, 99.0), store=oofs)
    ev_fn("aft_n_logi_a0.8", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.8, 99.0), store=oofs)
    ev_fn("aft_n_logi_a1.4", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 1.4, 99.0), store=oofs)
    ev_fn("aft_n_logi_rg", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.6, 99.0), scale="rankgauss", store=oofs)
    ev_fn("aft_r_logi_a0.5", fs_r, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.5, 99.0), store=oofs)
    ev_fn("aft_r_logi_rg", fs_r, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.5, 99.0), scale="rankgauss", store=oofs)
    ev_fn("aft_n_t3_a0.6", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "t3", 0.6, 99.0), store=oofs)
    ev_fn("aft_r_t3_a0.6", fs_r, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "t3", 0.6, 99.0), store=oofs)
    ev_fn("aft_n_norm_a0.6", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "normal", 0.6, 99.0), store=oofs)
    ev_fn("aft_n_weib_a0.7", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "weibull", 0.7, 99.0), store=oofs)
    ev_fn("aft_n_rctw", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_weighted(X, t, e, sw_rct[ti], 0.6, 99.0), store=oofs)
    ev_fn("aft_n_cmpw", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_weighted(X, t, e, sw_cmp[ti], 0.6, 99.0), store=oofs)
    ev_fn("aft_enet_n", fs_n, lambda X, t, e, Xv, ti, vi, fi: fit_aft_enet(X, t, e, Xv, 0.004, 0.6), store=oofs)
    ev_fn("aft_enet_r", fs_r, lambda X, t, e, Xv, ti, vi, fi: fit_aft_enet(X, t, e, Xv, 0.004, 0.6), store=oofs)
    ev_fn("cox_n_a1.5", fs_n, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_cox_ridge(X, t, e, 1.5), store=oofs)
    ev_fn("cox_r_a1.5", fs_r, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_cox_ridge(X, t, e, 1.5), store=oofs)
    ev_fn("rank_gap35_n", fs_n, lambda X, t, e, Xv, ti, vi, fi: fit_pairwise_ridge_gpu(X, t, e, Xv, 0.8, 0.35), store=oofs)
    ev_fn("rank_gap35_r", fs_r, lambda X, t, e, Xv, ti, vi, fi: fit_pairwise_ridge_gpu(X, t, e, Xv, 0.8, 0.35), store=oofs)

    def _mh_cox(X, t, e, Xv, ti, vi, fi):
        return sum(to_zscore(Xv @ s2.fit_cox_ridge(X, np.minimum(t, c), np.where(t <= c, e, 0), 1.5)) for c in (365.0, 730.0, 10000.0)) / 3.0
    ev_fn("mh_cox_n", fs_n, _mh_cox, store=oofs)
    ev_fn("mh_cox_r", fs_r, _mh_cox, store=oofs)

    def _ipcw_lr(X, t, e, Xv, ti, vi, fi):
        out = np.zeros(len(Xv))
        for h in (249.0, 399.0, 639.0, 999.0):
            sel = (t >= h) | ((e == 1) & (t < h))
            yh = ((e == 1) & (t < h))[sel].astype(int)
            wh = 1.0 / s2.censor_km(t, e, np.minimum(t[sel], h))
            out += LogisticRegression(C=0.025, max_iter=600).fit(X[sel], yh, sample_weight=wh).predict_proba(Xv)[:, 1] / 4.0
        return out
    ev_fn("ipcw_lr_n", fs_n, _ipcw_lr, store=oofs)
    ev_fn("ipcw_lr_r", fs_r, _ipcw_lr, store=oofs)

    sp_cands = set(uniq(["rec_dfi_decay_2y", "pm_tfi_decay_2y", "et_tot_dur_log", "et_dur_div_dfi", "ecog_mean", "v3_ecog_ewm60", "qol_comp_risk", "n_meta_sites", "stage_init", "v4_wt_ontx_pct", "v4_wt_slope30", "v4_ecg_rr_mean_dd"]))
    def _sp_aft(X, t, e, Xv, ti, vi, fi):
        idx = [i for i, c in enumerate(fs_n) if c in sp_cands]
        sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
        Str, Sva = sp.fit_transform(X[:, idx]), sp.transform(Xv[:, idx])
        mu, sd = Str.mean(0), np.where(Str.std(0) > 1e-6, Str.std(0), 1.0)
        return np.hstack([Xv, 0.5 * (Sva - mu) / sd]) @ s2.fit_aft_ridge(np.hstack([X, 0.5 * (Str - mu) / sd]), t, e, "logistic", 0.8, 99.0)
    ev_fn("spline_aft_n", fs_n, _sp_aft, scale="rankgauss", store=oofs)

    ev_fn("pseudo_ridge_n", fs_n, lambda X, t, e, Xv, ti, vi, fi: sum(to_zscore(Ridge(350.0).fit(X, y).predict(Xv)) for y in po_cache[fi]) / 3.0, store=oofs)
    ev_fn("pseudo_ridge_r", fs_r, lambda X, t, e, Xv, ti, vi, fi: sum(to_zscore(Ridge(350.0).fit(X, y).predict(Xv)) for y in po_cache[fi]) / 3.0, store=oofs)

    # B. Spectral Kernel AFT, Cox, and Fast GPU Pairwise Ranking
    def _k_aft(k, gm, cp, a, sh, rank=190, sw=None):
        def fn(X, t, e, Xv, ti, vi, fi):
            Zt, Zv = spectral_map_gpu(X, Xv, k, gm, 1.0, cp, rank)
            w = s2.fit_aft_ridge(Zt, t, e, "logistic", a, sh) if sw is None else s2.fit_aft_weighted(Zt, t, e, sw[ti], a, sh)
            return Zv @ w
        return fn
    def _k_rank(k, gm, cp, a, ga, rank=190, sw=None):
        def fn(X, t, e, Xv, ti, vi, fi):
            Zt, Zv = spectral_map_gpu(X, Xv, k, gm, 1.0, cp, rank)
            return fit_pairwise_ridge_gpu(Zt, t, e, Zv, a, ga, None if sw is None else sw[ti], 35)
        return fn
    def _k_cox(k, gm, cp, a, rank=190):
        def fn(X, t, e, Xv, ti, vi, fi):
            Zt, Zv = spectral_map_gpu(X, Xv, k, gm, 1.0, cp, rank)
            return Zv @ s2.fit_cox_ridge(Zt, t, e, a)
        return fn

    ev_fn("kaft_p2_n", fs_n, _k_aft("poly2", 1.0, 0.5, 0.015, 99.0), store=oofs)
    ev_fn("kaft_p2_r", fs_r, _k_aft("poly2", 1.0, 0.5, 0.015, 99.0), store=oofs)
    ev_fn("kaft_p2_r_a0.01", fs_r, _k_aft("poly2", 1.0, 0.5, 0.010, 99.0), store=oofs)
    ev_fn("kaft_p2_n_rg", fs_n, _k_aft("poly2", 1.0, 0.5, 0.015, 99.0), scale="rankgauss", store=oofs)
    ev_fn("kaft_p2_r_rg", fs_r, _k_aft("poly2", 1.0, 0.5, 0.015, 99.0), scale="rankgauss", store=oofs)
    ev_fn("kaft_p2_n_rctw", fs_n, _k_aft("poly2", 1.0, 0.5, 0.015, 99.0, sw=sw_rct), store=oofs)
    ev_fn("kaft_p2_n_cmpw", fs_n, _k_aft("poly2", 1.0, 0.5, 0.015, 99.0, sw=sw_cmp), store=oofs)
    ev_fn("kaft_p2_v3_r", fs_v3_reg, _k_aft("poly2", 1.0, 0.5, 0.015, 99.0), store=oofs)
    ev_fn("kaft_rbf_n", fs_n, _k_aft("rbf", 0.30, 0.5, 0.0025, 0.0, 175), store=oofs)
    ev_fn("kaft_rbf_r", fs_r, _k_aft("rbf", 0.30, 0.5, 0.0025, 0.0, 175), store=oofs)
    ev_fn("kaft_lap_t", fs_t, _k_aft("laplacian", 0.45, 0.5, 0.0025, 0.0, 175), store=oofs)
    ev_fn("kcox_p2_n", fs_n, _k_cox("poly2", 1.0, 0.5, 0.025), store=oofs)
    ev_fn("kcox_p2_r", fs_r, _k_cox("poly2", 1.0, 0.5, 0.025), store=oofs)

    ev_fn("krank_p2_g0_n", fs_n, _k_rank("poly2", 1.0, 0.5, 0.020, 0.0), store=oofs)
    ev_fn("krank_p2_g35_n", fs_n, _k_rank("poly2", 1.0, 0.5, 0.020, 0.35), store=oofs)
    ev_fn("krank_p2_g35_r", fs_r, _k_rank("poly2", 1.0, 0.5, 0.020, 0.35), store=oofs)
    ev_fn("krank_p2_g35_n_rg", fs_n, _k_rank("poly2", 1.0, 0.5, 0.020, 0.35), scale="rankgauss", store=oofs)
    ev_fn("krank_p2_g35_r_rg", fs_r, _k_rank("poly2", 1.0, 0.5, 0.020, 0.35), scale="rankgauss", store=oofs)
    ev_fn("krank_p2_g35_rctw", fs_n, _k_rank("poly2", 1.0, 0.5, 0.020, 0.35, sw=sw_rct), store=oofs)
    ev_fn("krank_rbf_g30_n", fs_n, _k_rank("rbf", 0.30, 0.5, 0.004, 0.30, 175), store=oofs)
    ev_fn("krank_rbf_g30_r", fs_r, _k_rank("rbf", 0.30, 0.5, 0.004, 0.30, 175), store=oofs)
    ev_fn("krank_lap_g30_t", fs_t, _k_rank("laplacian", 0.45, 0.5, 0.004, 0.30, 175), store=oofs)

    # C. KRR / SVR / MLP
    ev_fn("krr_borda_n", fs_n, lambda X, t, e, Xv, ti, vi, fi: KernelRidge(1.5, kernel="rbf", gamma=0.25/X.shape[1]).fit(X, expected_rank_survival_target(t, e)).predict(Xv), store=oofs)
    ev_fn("krr_borda_r", fs_r, lambda X, t, e, Xv, ti, vi, fi: KernelRidge(1.5, kernel="rbf", gamma=0.25/X.shape[1]).fit(X, expected_rank_survival_target(t, e)).predict(Xv), store=oofs)
    ev_fn("krr_km_p2_n", fs_n, lambda X, t, e, Xv, ti, vi, fi: KernelRidge(1.5, kernel="poly", degree=2, gamma=0.5/X.shape[1], coef0=1.0).fit(X, kaplan_meier_risk_target(t, e, "exact")).predict(Xv), store=oofs)
    ev_fn("svr_borda_n", fs_n, lambda X, t, e, Xv, ti, vi, fi: SVR(C=0.4, epsilon=0.05, kernel="rbf", gamma=0.25/X.shape[1]).fit(X, expected_rank_survival_target(t, e)).predict(Xv), store=oofs)
    ev_fn("mlp_aft_n", fs_n, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_aft_gpu(X, t, e, Xv), store=oofs)
    ev_fn("mlp_aft_r", fs_r, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_aft_gpu(X, t, e, Xv), store=oofs)
    ev_fn("mlp_rank_n", fs_n, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_rank_gpu(X, t, e, Xv), store=oofs)
    ev_fn("mlp_rank_r", fs_r, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_rank_gpu(X, t, e, Xv), store=oofs)

    # D. Compact Universal Oncology View + Modality Experts
    ev_fn("comp_aft_logi", fs_comp, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.35, 99.0), store=oofs)
    ev_fn("comp_aft_t3", fs_comp, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "t3", 0.35, 99.0), store=oofs)
    ev_fn("comp_kaft_p2", fs_comp, _k_aft("poly2", 1.0, 0.5, 0.010, 99.0, 175), store=oofs)
    ev_fn("comp_krank_p2", fs_comp, _k_rank("poly2", 1.0, 0.5, 0.015, 0.35, 175), store=oofs)
    ev_fn("exp_ecg_v4_a50", ecg_v4, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 50.0, 99.0), store=oofs)
    ev_fn("exp_vs_v4_a80", vs_v4, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 80.0, 99.0), store=oofs)
    ev_fn("exp_qol_v4_a80", qol_v4, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 80.0, 99.0), store=oofs)

    # E. Trees / GBDTs
    def run_raw(cols, nm, fn):
        ts = time.time()
        reps = np.zeros((4, len(T)), np.float64)
        for fi, (r, ti, vi) in enumerate(flat):
            Xt, Xv = feat_tr.iloc[ti][cols].to_numpy(float), feat_tr.iloc[vi][cols].to_numpy(float)
            reps[r, vi] = fn(Xt, T[ti], E[ti], Xv, fi)
        show(nm, reps, time.time() - ts)
        oofs[nm] = reps

    def _cb_aft(Xt, t, e, Xv, fi, dist="Normal", sc=1.0, l2=45.0, sh=0.0):
        ts_ = np.maximum(t - sh, 1.0)
        y = np.column_stack([ts_, np.where(e == 1, ts_, -1.0)])
        return -CatBoostRegressor(loss_function=f"SurvivalAft:dist={dist};scale={sc}", iterations=420, learning_rate=0.022, depth=3, l2_leaf_reg=l2, rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli", random_seed=42+fi, thread_count=4, verbose=0, allow_writing_files=False).fit(Xt, y).predict(Xv)

    run_raw(fs_t, "cb_aft_norm_t", lambda Xt, t, e, Xv, fi: _cb_aft(Xt, t, e, Xv, fi, "Normal", 1.0, 45.0, 0.0))
    run_raw(fs_t, "cb_aft_logi_t", lambda Xt, t, e, Xv, fi: _cb_aft(Xt, t, e, Xv, fi, "Logistic", 0.8, 50.0, 99.0))
    run_raw(fs_tr, "cb_aft_norm_r", lambda Xt, t, e, Xv, fi: _cb_aft(Xt, t, e, Xv, fi, "Normal", 1.0, 45.0, 0.0))
    run_raw(fs_comp, "comp_cb_aft", lambda Xt, t, e, Xv, fi: _cb_aft(Xt, t, e, Xv, fi, "Normal", 1.0, 35.0, 0.0))
    run_raw(fs_t, "cb_cox_t", lambda Xt, t, e, Xv, fi: CatBoostRegressor(loss_function="Cox", iterations=420, learning_rate=0.02, depth=3, l2_leaf_reg=40.0, rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli", random_seed=142+fi, thread_count=4, verbose=0, allow_writing_files=False).fit(Xt, np.where(e == 1, t, -t)).predict(Xv))

    def _xgb_aft(Xt, t, e, Xv, fi, dist="normal", sc=1.2):
        ts_ = np.maximum(t - 99.0, 1.0)
        dtr = xgb.DMatrix(Xt); dtr.set_float_info("label_lower_bound", ts_); dtr.set_float_info("label_upper_bound", np.where(e == 1, ts_, np.inf))
        return -xgb.train({"objective": "survival:aft", "aft_loss_distribution": dist, "aft_loss_distribution_scale": sc, "max_depth": 2, "min_child_weight": 15, "lambda": 25.0, "alpha": 1.0, "subsample": 0.75, "colsample_bytree": 0.35, "eta": 0.02, "tree_method": "hist", "nthread": 4, "seed": 42+fi, "verbosity": 0}, dtr, 380).predict(xgb.DMatrix(Xv))
    run_raw(fs_t, "xgb_aft_norm_t", lambda Xt, t, e, Xv, fi: _xgb_aft(Xt, t, e, Xv, fi, "normal", 1.2))
    run_raw(fs_t, "xgb_aft_logi_t", lambda Xt, t, e, Xv, fi: _xgb_aft(Xt, t, e, Xv, fi, "logistic", 1.0))
    run_raw(fs_comp, "comp_xgb_aft", lambda Xt, t, e, Xv, fi: _xgb_aft(Xt, t, e, Xv, fi, "normal", 1.2))

    def _xgb_cox(Xt, t, e, Xv, fi, dep=2):
        return xgb.train({"objective": "survival:cox", "max_depth": dep, "min_child_weight": 12, "lambda": 15.0, "alpha": 0.5, "subsample": 0.75, "colsample_bytree": 0.30, "eta": 0.02, "tree_method": "hist", "nthread": 4, "seed": 42+fi, "verbosity": 0}, xgb.DMatrix(Xt, label=np.where(e == 1, t, -t)), 320).predict(xgb.DMatrix(Xv))
    run_raw(fs_t, "xgb_cox_d2_t", lambda Xt, t, e, Xv, fi: _xgb_cox(Xt, t, e, Xv, fi, 2))
    run_raw(fs_comp, "comp_xgb_cox", lambda Xt, t, e, Xv, fi: _xgb_cox(Xt, t, e, Xv, fi, 2))

    def _ipcw_cb(Xt, t, e, Xv, fi):
        out = np.zeros(len(Xv))
        for hi, h in enumerate((249.0, 399.0, 639.0)):
            sel = (t >= h) | ((e == 1) & (t < h))
            yh = ((e == 1) & (t < h))[sel].astype(int)
            wh = 1.0 / s2.censor_km(t, e, np.minimum(t[sel], h))
            out += CatBoostClassifier(iterations=220, depth=3, learning_rate=0.032, l2_leaf_reg=25.0, rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli", random_seed=42+fi*10+hi, thread_count=4, verbose=0, allow_writing_files=False).fit(Xt[sel], yh, sample_weight=wh).predict_proba(Xv)[:, 1] / 3.0
        return out
    run_raw(fs_t, "ipcw_cb_t", _ipcw_cb)

    def _dthaz_cb(Xt, t, e, Xv, fi):
        edges = np.array([99.0, 200.0, 320.0, 480.0, 680.0, 960.0, 1400.0])
        w_ = np.diff(edges)
        ps, es = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            prog = (e == 1) & (t > lo) & (t <= hi)
            ar = prog | (t > hi) | ((t == hi) & (e == 0))
            ps.append(np.column_stack([Xt[ar], np.full(ar.sum(), float(hi))]))
            es.append(prog[ar].astype(int))
        m = CatBoostClassifier(iterations=260, depth=3, learning_rate=0.04, l2_leaf_reg=25.0, rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli", random_seed=42+fi, thread_count=4, verbose=0, allow_writing_files=False).fit(np.vstack(ps), np.concatenate(es))
        grid = np.vstack([np.column_stack([Xv, np.full(len(Xv), float(hi))]) for hi in edges[1:]])
        haz = m.predict_proba(grid)[:, 1].reshape(len(edges)-1, len(Xv))
        return -np.average(np.cumprod(1.0 - haz, axis=0), axis=0, weights=w_)
    run_raw(fs_t, "dthaz_cb_t", _dthaz_cb)

    def _lgb_ipcw(Xt, t, e, Xv, fi):
        out = np.zeros(len(Xv))
        for h in (249.0, 399.0, 639.0, 999.0):
            sel = (t >= h) | ((e == 1) & (t < h))
            yh = ((e == 1) & (t < h))[sel].astype(int)
            wh = 1.0 / s2.censor_km(t, e, np.minimum(t[sel], h))
            out += lgb.LGBMClassifier(n_estimators=220, learning_rate=0.025, max_depth=2, num_leaves=4, min_child_samples=35, subsample=0.75, subsample_freq=1, colsample_bytree=0.35, reg_lambda=20.0, reg_alpha=1.0, random_state=42+fi, n_jobs=4, verbose=-1).fit(Xt[sel], yh, sample_weight=wh).predict_proba(Xv)[:, 1] / 4.0
        return out
    run_raw(fs_t, "lgb_ipcw_t", _lgb_ipcw)

    def _et_tgt(Xt, t, e, Xv, fi, mode="km"):
        med = np.where(np.isfinite(np.nanmedian(Xt, 0)), np.nanmedian(Xt, 0), 0.0)
        At, Av = np.where(np.isfinite(Xt), Xt, med), np.where(np.isfinite(Xv), Xv, med)
        y = kaplan_meier_risk_target(t, e, "exact") if mode == "km" else (expected_rank_survival_target(t, e) if mode == "borda" else s2.breslow_martingale(t, e))
        return ExtraTreesRegressor(n_estimators=280, max_depth=7, min_samples_leaf=14, max_features=0.25, random_state=42+fi, n_jobs=4).fit(At, y).predict(Av)
    run_raw(fs_t, "et_km_t", lambda Xt, t, e, Xv, fi: _et_tgt(Xt, t, e, Xv, fi, "km"))
    run_raw(fs_t, "et_borda_t", lambda Xt, t, e, Xv, fi: _et_tgt(Xt, t, e, Xv, fi, "borda"))
    run_raw(fs_t, "et_mart_t", lambda Xt, t, e, Xv, fi: _et_tgt(Xt, t, e, Xv, fi, "mart"))

    out_npz = os.path.join(BASE, "models", "exp18_oofs_4x5.npz")
    np.savez(out_npz, **oofs)
    print(f"\nSaved {len(oofs)} models to {out_npz} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
