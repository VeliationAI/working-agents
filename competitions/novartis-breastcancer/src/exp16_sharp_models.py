"""Exp 16: Sharp model diversity sweep on proven V3 & V3+ECOG feature sets (4x5-fold CV, exact exp13 splits).
Also checks:
  - exact feature diff between exp10b fs_qolv3 and sub3 fs_qolv3
  - individual high-conviction V4 feature additions (pruned!)
  - L2 regularization sweep & count/MedDRA ablation
  - GPU-accelerated spectral Poly2/RBF/Laplacian Kernel AFT, Cox, and Gap-Weighted Pairwise Ranking
  - ElasticNet AFT & Pairwise, Spline AFT/Pairwise, Multi-Horizon Cox, RMST Pseudo-Obs Ridge/KRR,
    KRR on Borda/KM/NA, RBF SVR on Borda/KM, Residual Survival MLP (AFT & Gap-Rank),
    XGBoost AFT, CatBoost Cox, Multi-Scale CatBoost AFT, LightGBM IPCW, ExtraTrees KM/Borda.
Saves per-repeat (4, 1146) OOFs to models/exp16_oofs_4x5.npz.
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.preprocessing import SplineTransformer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor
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
from exp5_aft_and_kmodels import get_feature_sets
from metrics import (
    concordance_index,
    make_repeated_stratified_splits,
    to_zscore,
    kaplan_meier_risk_target,
    nelson_aalen_risk_target,
    expected_rank_survival_target,
)

DATA_DIR = os.path.join(BASE, "data")


def prep_df(df, ti, vi, cols, scale="std", clip_q=0.01, seed=42):
    Xtr, Xva, _ = s2.preprocess_fold(df.iloc[ti], df.iloc[vi], df.iloc[:1], cols, scale, clip_q, seed)
    return Xtr, Xva


def spectral_map_gpu(Xtr, Xva, kernel="poly2", gamma_mult=1.0, coef0=1.0, c_poly=0.5, rank=200):
    A = torch.from_numpy(Xtr).to(DEVICE, dtype=torch.float64)
    B = torch.from_numpy(Xva).to(DEVICE, dtype=torch.float64)
    gamma = gamma_mult / max(Xtr.shape[1], 1)
    if kernel == "poly2":
        Ktr = (gamma * (A @ A.T) + coef0).pow(2)
        Kva = (gamma * (B @ A.T) + coef0).pow(2)
    elif kernel == "poly2_custom":
        lin = (A @ A.T) / max(Xtr.shape[1], 1)
        linv = (B @ A.T) / max(Xtr.shape[1], 1)
        Ktr = 2.0 * lin + 2.0 * c_poly * (lin * lin)
        Kva = 2.0 * linv + 2.0 * c_poly * (linv * linv)
    elif kernel == "rbf":
        Ktr = torch.exp(-gamma * torch.cdist(A, A, p=2.0).pow(2))
        Kva = torch.exp(-gamma * torch.cdist(B, A, p=2.0).pow(2))
    elif kernel == "laplacian":
        Ktr = torch.exp(-gamma * torch.cdist(A, A, p=1.0))
        Kva = torch.exp(-gamma * torch.cdist(B, A, p=1.0))
    else:
        raise ValueError(kernel)
    rm, cm, tm = Ktr.mean(1, keepdim=True), Ktr.mean(0, keepdim=True), Ktr.mean()
    Kc = Ktr - rm - cm + tm
    Kvc = Kva - Kva.mean(1, keepdim=True) - cm + tm
    ev, U = torch.linalg.eigh(Kc)
    ev, U = ev.flip(0), U.flip(1)
    r = min(rank, int((ev > 1e-8).sum().item()))
    s, U = ev[:r], U[:, :r]
    Ztr = (U * torch.sqrt(s)[None, :]).cpu().numpy()
    Zva = (Kvc @ (U / torch.sqrt(s)[None, :])).cpu().numpy()
    return Ztr, Zva


def fit_kernel_pairwise_gpu(Xtr, Tt, Et, Xva, kernel="poly2", gamma_mult=1.0, coef0=1.0, c_poly=0.35, l2=0.015, gap_alpha=0.0, sw=None):
    t = np.asarray(Tt, dtype=np.float64)
    e = np.asarray(Et, dtype=np.int32)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    ii, jj = np.where(ok & (e[:, None] == 1))
    if gap_alpha > 0.0:
        ts = np.maximum(t - 99.0, 1.0)
        pw = np.maximum(np.log(ts[jj] / ts[ii]), 1e-3) ** gap_alpha
    else:
        pw = np.ones(len(ii), dtype=np.float64)
    if sw is not None:
        pw = pw * sw[ii]
    pw = pw / pw.sum()

    A = torch.from_numpy(Xtr).to(DEVICE, dtype=torch.float64)
    B = torch.from_numpy(Xva).to(DEVICE, dtype=torch.float64)
    p = max(Xtr.shape[1], 1)
    gamma = gamma_mult / p
    if kernel == "poly2":
        K = (gamma * (A @ A.T) + coef0).pow(2)
        Kv = (gamma * (B @ A.T) + coef0).pow(2)
    elif kernel == "poly2_custom":
        lin = (A @ A.T) / p
        linv = (B @ A.T) / p
        K = 2.0 * lin + 2.0 * c_poly * (lin * lin)
        Kv = 2.0 * linv + 2.0 * c_poly * (linv * linv)
    elif kernel == "rbf":
        K = torch.exp(-gamma * torch.cdist(A, A, p=2.0).pow(2))
        Kv = torch.exp(-gamma * torch.cdist(B, A, p=2.0).pow(2))
    elif kernel == "laplacian":
        K = torch.exp(-gamma * torch.cdist(A, A, p=1.0))
        Kv = torch.exp(-gamma * torch.cdist(B, A, p=1.0))
    else:
        raise ValueError(kernel)
    # Center kernel
    rm, cm, tm = K.mean(1, keepdim=True), K.mean(0, keepdim=True), K.mean()
    K = K - rm - cm + tm
    Kv = Kv - Kv.mean(1, keepdim=True) - cm + tm

    it = torch.from_numpy(ii).to(DEVICE)
    jt = torch.from_numpy(jj).to(DEVICE)
    pt = torch.from_numpy(pw).to(DEVICE, dtype=torch.float64)
    a = torch.zeros(A.shape[0], device=DEVICE, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = torch.clamp(K @ a, -30.0, 30.0)
        loss = torch.sum(pt * F.softplus(s[jt] - s[it])) + 0.5 * l2 * torch.dot(a, s)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Kv @ a).cpu().numpy()


def fit_aft_enet(Xtr, Tt, Et, Xva, l1=0.004, l2=0.5, shift=99.0):
    y = np.log(np.maximum(Tt - shift, 1.0))
    e = Et.astype(np.float64)
    n, p = Xtr.shape

    def lg(params):
        wp, wn = params[:p], params[p:2 * p]
        w = wp - wn
        b, ls = params[2 * p], np.clip(params[2 * p + 1], -3.0, 3.0)
        s = np.exp(ls)
        z = np.clip((y - b + Xtr @ w) / s, -25.0, 25.0)
        sp = np.logaddexp(0.0, z)
        sz = expit(z)
        loss = np.mean(e * (ls - z + 2.0 * sp) + (1.0 - e) * sp) + l1 * np.sum(wp + wn) + 0.5 * l2 * np.dot(w, w)
        dz = (e * (-1.0 + 2.0 * sz) + (1.0 - e) * sz) / (n * s)
        gw = Xtr.T @ dz + l2 * w
        gb = -np.sum(dz)
        gls = np.mean(e) - np.sum(dz * (y - b + Xtr @ w))
        return loss, np.concatenate([gw + l1, -gw + l1, [gb, gls]])

    init = np.zeros(2 * p + 2)
    init[2 * p] = float(np.median(y))
    bounds = [(0.0, None)] * (2 * p) + [(None, None), (-3.0, 3.0)]
    res = minimize(lg, init, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
    return Xva @ (res.x[:p] - res.x[p:2 * p])


def fit_rank_enet(Xtr, Tt, Et, Xva, l1=0.002, l2=1.0, gap_alpha=0.30):
    n, p = Xtr.shape
    ev_idx = np.where(Et == 1)[0]
    cm = ((Tt[ev_idx, None] < Tt[None, :]) | ((Tt[ev_idx, None] == Tt[None, :]) & (Et[None, :] == 0))).astype(np.float64)
    if gap_alpha > 0:
        ts = np.maximum(Tt - 99.0, 1.0)
        cm = cm * (np.maximum(np.log(ts[None, :] / ts[ev_idx, None]), 1e-3) ** gap_alpha)
    inv_p = 1.0 / max(cm.sum(), 1.0)

    def lg(params):
        wp, wn = params[:p], params[p:2 * p]
        w = wp - wn
        r = Xtr @ w
        d = r[ev_idx, None] - r[None, :]
        loss = float(np.sum(np.logaddexp(0.0, -d) * cm)) * inv_p + l1 * np.sum(wp + wn) + 0.5 * l2 * float(np.dot(w, w))
        sig = expit(-d) * cm
        dr = np.zeros(n, dtype=np.float64)
        dr[ev_idx] -= sig.sum(axis=1)
        dr += sig.sum(axis=0)
        gw = (Xtr.T @ dr) * inv_p + l2 * w
        return loss, np.concatenate([gw + l1, -gw + l1])

    bounds = [(0.0, None)] * (2 * p)
    res = minimize(lg, np.zeros(2 * p), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 100})
    return Xva @ (res.x[:p] - res.x[p:2 * p])


def rmst_pseudo_obs(times, events, tau):
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    n = len(t)
    ut, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    ar = np.cumsum(cnt[::-1])[::-1].astype(np.float64)
    d = np.bincount(inv, weights=e).astype(np.float64)
    mask = ut < tau
    ut_m = ut[mask]
    m_len = len(ut_m)
    widths = np.maximum(np.diff(np.r_[99.0, ut_m, tau]), 0.0)
    s_full = np.cumprod(1.0 - d[:m_len] / np.maximum(ar[:m_len], 1.0))
    full = float(widths[0] + np.sum(widths[1:] * s_full))
    po = np.zeros(n, dtype=np.float64)
    for i in range(n):
        k = inv[i]
        ar_i = ar[:m_len].copy()
        d_i = d[:m_len].copy()
        end = min(k + 1, m_len)
        ar_i[:end] -= 1.0
        if e[i] == 1 and k < m_len:
            d_i[k] -= 1.0
        s_i = np.cumprod(1.0 - d_i / np.maximum(ar_i, 1.0))
        po[i] = n * full - (n - 1) * float(widths[0] + np.sum(widths[1:] * s_i))
    return -po


class ResSurvMLP(nn.Module):
    def __init__(self, d_in, hidden=64, drop=0.50):
        super().__init__()
        self.lin_skip = nn.Linear(d_in, 1)
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden // 2, 1),
        )
        self.log_s = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return (self.lin_skip(x) + 0.30 * self.net(x)).squeeze(-1)


def fit_mlp_aft_gpu(Xtr, Tt, Et, Xva, seeds=(11, 29, 47), epochs=130, wd=0.12, drop=0.50, lr=3.5e-3):
    y = np.log(np.maximum(Tt - 99.0, 1.0))
    xt = torch.from_numpy(Xtr).to(DEVICE, dtype=torch.float32)
    xv = torch.from_numpy(Xva).to(DEVICE, dtype=torch.float32)
    yt = torch.from_numpy(y).to(DEVICE, dtype=torch.float32)
    et = torch.from_numpy(Et.astype(np.float32)).to(DEVICE)
    preds = np.zeros(len(Xva), dtype=np.float64)
    for sd in seeds:
        torch.manual_seed(sd)
        model = ResSurvMLP(Xtr.shape[1], hidden=64, drop=drop).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            r = model(xt)
            ls = torch.clamp(model.log_s, -2.5, 2.5)
            z = torch.clamp((yt + r) * torch.exp(-ls), -20.0, 20.0)
            sp = F.softplus(z)
            loss = torch.mean(et * (ls - z + 2.0 * sp) + (1.0 - et) * sp)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            preds += to_zscore(model(xv).cpu().numpy()) / len(seeds)
    return preds


def fit_mlp_rank_gpu(Xtr, Tt, Et, Xva, seeds=(11, 29, 47), epochs=110, wd=0.12, drop=0.50, lr=3.5e-3):
    t, e = np.asarray(Tt, dtype=np.float64), np.asarray(Et, dtype=np.int32)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    ii, jj = np.where(ok & (e[:, None] == 1))
    ts = np.maximum(t - 99.0, 1.0)
    pw = np.maximum(np.log(ts[jj] / ts[ii]), 1e-3) ** 0.30
    pw = pw / pw.sum()
    xt = torch.from_numpy(Xtr).to(DEVICE, dtype=torch.float32)
    xv = torch.from_numpy(Xva).to(DEVICE, dtype=torch.float32)
    it, jt = torch.from_numpy(ii).to(DEVICE), torch.from_numpy(jj).to(DEVICE)
    pt = torch.from_numpy(pw.astype(np.float32)).to(DEVICE)
    preds = np.zeros(len(Xva), dtype=np.float64)
    for sd in seeds:
        torch.manual_seed(sd + 100)
        model = ResSurvMLP(Xtr.shape[1], hidden=64, drop=drop).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            r = torch.clamp(model(xt), -25.0, 25.0)
            loss = torch.sum(pt * F.softplus(r[jt] - r[it]))
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            preds += to_zscore(model(xv).cpu().numpy()) / len(seeds)
    return preds


def main():
    t0 = time.time()
    print(f"Device: {DEVICE}", flush=True)
    feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
    feat_tr = s2.add_v3_features(feat_tr, main_tr, DATA_DIR, "train")
    feat_tr = add_v4_features(feat_tr, main_tr, DATA_DIR, "train")
    feat_full, _, _ = bf_full(DATA_DIR, "train")
    T = main_tr["PROGRESSDAY"].to_numpy(float)
    E = main_tr["PROGRESS"].to_numpy(int)
    proxies = make_domain_proxies(main_tr, feat_full)
    nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)
    uniq = lambda lst: [c for c in dict.fromkeys(lst) if c in nonconst]

    # Exact sub3 feature sets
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
    ecg_v3 = uniq([c for c in feat_tr.columns if ((c.startswith("ecg_") and not any(x in c for x in ("qrs", "pr_", "n_rows", "last_day"))) or c.startswith("v3_ecg_"))])
    vs_v3 = uniq([c for c in feat_tr.columns if c.startswith("v3vs_") and not any(x in c for x in ("n_rows", "last_day"))] + vs_d)
    v4_ecog = uniq(["v4_ecog_slope30", "v4_ecog_std", "v4_ecog_twa", "v4_ecog_recovered"])
    v4_vs = uniq(["v4_wt_slope30", "v4_hr_slope30", "v4_sbp_slope30", "v4_pp_slope30", "v4_wt_ontx_pct", "v4_hr_nadir_peak", "v4_wt_nadir_peak", "v4_fused_hr_mean"])
    v4_ecg = uniq(["v4_qtcf_ge450", "v4_qtcf_delta_ontx", "v4_qtcf_prolong_30", "v4_ecg_hr_delta_ontx", "v4_ecg_rr_delta_ontx", "v4_ecg_qtcat_gt1", "v4_ecg_qtcf_slope30", "v4_ecg_rr_mean_dd", "v4_ecg_qtcf_mean_dd"])

    # Check diff vs exp10b's fsets['qol']
    fsets5 = get_feature_sets(feat_full)
    fs10_qolv3 = uniq(fsets5["qol"] + v3_clin + v3_med)
    fs_nocnt = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin)
    fs_reg = uniq(fs_nocnt + cnt_cols + v3_med)
    fs_cnt_only = uniq(fs_nocnt + cnt_cols)
    fs_med_only = uniq(fs_nocnt + v3_med)
    fs_nocnt_e4 = uniq(fs_nocnt + v4_ecog)
    fs_reg_e4 = uniq(fs_reg + v4_ecog)
    fs_tnoecg = uniq(fs_nocnt + vs_d + v4_ecog)
    fs_comp_lin = uniq([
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
        "ecog_last", "ecog_max", "ecog_delta", "v3_ecog_ewm60", "v4_ecog_twa",
        "qol_comp_risk", "qol_comp_risk_last", "qol_comp_risk_delta",
    ])
    ecg_v4 = uniq(ecg_v3 + v4_ecg)
    vs_v4 = uniq(vs_v3 + v4_vs)

    print(f"fs_nocnt={len(fs_nocnt)}, fs_reg={len(fs_reg)}, fs10_qolv3={len(fs10_qolv3)}")
    print(f"  in fs10 not fs_reg: {sorted(set(fs10_qolv3) - set(fs_reg))}")
    print(f"  in fs_reg not fs10: {sorted(set(fs_reg) - set(fs10_qolv3))}")

    splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=4, seed=42)
    flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]
    sw_rct = np.where(proxies["rct_elig"], 1.8, 1.0)
    sw_rct25 = np.where(proxies["rct_elig"], 2.5, 1.0)
    sw_cmp = np.where(proxies["complete"], 1.6, 1.0)

    oofs = {}

    def show(nm, reps, dt=0.0):
        v = np.mean([to_zscore(reps[r]) for r in range(4)], axis=0)
        ca = concordance_index(T, E, v)
        cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], v[proxies["rct_elig"]])
        cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], v[proxies["complete"]])
        cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], v[proxies["rct_nsai"]])
        cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], v[proxies["young_premeno"]])
        cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], v[proxies["fulvestrant"]])
        print(f"  {nm:28s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} [{dt:.1f}s]", flush=True)
        return ca

    def ev(nm, cols, fn, scale="std", save=True):
        ts = time.time()
        reps = np.zeros((4, len(T)), dtype=np.float64)
        for fi, (r, ti, vi) in enumerate(flat):
            Xtr, Xva = prep_df(feat_tr, ti, vi, cols, scale, 0.01, seed=42 + fi)
            reps[r, vi] = fn(Xtr, T[ti], E[ti], Xva, ti, vi, fi)
        show(nm, reps, time.time() - ts)
        if save:
            oofs[nm] = reps
        return reps

    # === 1. Exact Count/MedDRA Ablation + Linear AFT alpha sweep ===
    print("\n=== 1. Count/MedDRA Ablation & L2 Sweep (4x5 CV) ===", flush=True)
    for nm, cols in [("aft_nocnt", fs_nocnt), ("aft_cnt_only", fs_cnt_only), ("aft_med_only", fs_med_only), ("aft_reg", fs_reg), ("aft_nocnt_e4", fs_nocnt_e4), ("aft_reg_e4", fs_reg_e4)]:
        ev(nm + "_a0.6", cols, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.6, 99.0))
    for a in [0.3, 0.5, 0.8, 1.2, 1.8]:
        ev(f"aft_nocnt_a{a}", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi, a=a: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", a, 99.0))
    for a in [0.3, 0.5, 0.8, 1.2]:
        ev(f"aft_reg_a{a}", fs_reg, lambda X, t, e, Xv, ti, vi, fi, a=a: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", a, 99.0))
    ev("aft_reg_a0.6_rg", fs_reg, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.6, 99.0), scale="rankgauss")
    ev("aft_nocnt_t3_a0.6", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "t3", 0.6, 99.0))
    ev("aft_nocnt_norm_a0.6", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "normal", 0.6, 99.0))
    ev("aft_nocnt_weib_a0.7", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "weibull", 0.7, 99.0))
    ev("aft_nocnt_rctw18", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_weighted(X, t, e, sw_rct[ti], 0.6, 99.0))
    ev("aft_nocnt_rctw25", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_weighted(X, t, e, sw_rct25[ti], 0.8, 99.0))
    ev("aft_nocnt_cmpw16", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_weighted(X, t, e, sw_cmp[ti], 0.6, 99.0))

    # === 2. Individual High-Conviction V4 Feature Forward Check ===
    print("\n=== 2. Individual V4 Feature Check (on top of fs_nocnt, a=0.6) ===", flush=True)
    for fc in ["v4_ecog_twa", "v4_ecog_slope30", "v4_ecog_recovered", "v4_ae_ordinal", "v4_log_dfi", "v4_pm_nclass", "v4_pm_last_start_over_dx", "v4_pr_loc6", "v4_bone_only_x_denovo", "v4_liver_x_pm_rec", "v4_liver_x_young", "v4_grade_x_pr_neg", "v4_qtcf_delta_ontx", "v4_qtcf_ge450", "v4_wt_ontx_pct", "v4_prior_max_recency"]:
        if fc in nonconst:
            ev(f"+{fc}", fs_nocnt + [fc], lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.6, 99.0), save=False)

    # === 3. Spectral Kernel AFT & Cox (GPU eigh, fast!) ===
    print("\n=== 3. Spectral Kernel AFT & Cox (GPU eigh) ===", flush=True)
    for a in [0.005, 0.010, 0.015, 0.025, 0.040]:
        def _k(X, t, e, Xv, ti, vi, fi, a=a):
            Zt, Zv = spectral_map_gpu(X, Xv, "poly2", 1.0, 1.0, rank=190)
            return Zv @ s2.fit_aft_ridge(Zt, t, e, "logistic", a, 99.0)
        ev(f"kaft_p2_reg_a{a}", fs_reg, _k)
    for a in [0.008, 0.015, 0.025]:
        def _kn(X, t, e, Xv, ti, vi, fi, a=a):
            Zt, Zv = spectral_map_gpu(X, Xv, "poly2", 1.0, 1.0, rank=190)
            return Zv @ s2.fit_aft_ridge(Zt, t, e, "logistic", a, 99.0)
        ev(f"kaft_p2_nocnt_a{a}", fs_nocnt, _kn)
    ev("kaft_p2_reg_e4_a0.015", fs_reg_e4, lambda X, t, e, Xv, ti, vi, fi: spectral_map_gpu(X, Xv, "poly2", 1.0, 1.0, rank=190)[1] @ s2.fit_aft_ridge(spectral_map_gpu(X, Xv, "poly2", 1.0, 1.0, rank=190)[0], t, e, "logistic", 0.015, 99.0))
    def _kaft_rg(X, t, e, Xv, ti, vi, fi):
        Zt, Zv = spectral_map_gpu(X, Xv, "poly2", 1.0, 1.0, rank=190)
        return Zv @ s2.fit_aft_ridge(Zt, t, e, "logistic", 0.015, 99.0)
    ev("kaft_p2_nocnt_rg", fs_nocnt, _kaft_rg, scale="rankgauss")
    ev("kaft_p2_reg_rg", fs_reg, _kaft_rg, scale="rankgauss")
    def _kaft_c3(X, t, e, Xv, ti, vi, fi):
        Zt, Zv = spectral_map_gpu(X, Xv, "poly2_custom", c_poly=0.30, rank=190)
        return Zv @ s2.fit_aft_ridge(Zt, t, e, "logistic", 0.010, 99.0)
    ev("kaft_p2c3_reg", fs_reg, _kaft_c3)
    ev("kaft_p2c3_nocnt", fs_nocnt, _kaft_c3)
    def _kaft_rbf(X, t, e, Xv, ti, vi, fi):
        Zt, Zv = spectral_map_gpu(X, Xv, "rbf", 0.30, rank=175)
        return Zv @ s2.fit_aft_ridge(Zt, t, e, "logistic", 0.0025, 0.0)
    ev("kaft_rbf_nocnt_s0", fs_nocnt, _kaft_rbf)
    ev("kaft_rbf_reg_s0", fs_reg, _kaft_rbf)
    def _kaft_lap(X, t, e, Xv, ti, vi, fi):
        Zt, Zv = spectral_map_gpu(X, Xv, "laplacian", 0.45, rank=175)
        return Zv @ s2.fit_aft_ridge(Zt, t, e, "logistic", 0.0025, 0.0)
    ev("kaft_lap_tnoecg_s0", fs_tnoecg, _kaft_lap)
    def _kcox(X, t, e, Xv, ti, vi, fi):
        Zt, Zv = spectral_map_gpu(X, Xv, "poly2", 1.0, 1.0, rank=190)
        return Zv @ s2.fit_cox_ridge(Zt, t, e, 0.025)
    ev("kcox_p2_nocnt", fs_nocnt, _kcox)
    ev("kcox_p2_reg", fs_reg, _kcox)
    def _kaft_rctw(X, t, e, Xv, ti, vi, fi):
        Zt, Zv = spectral_map_gpu(X, Xv, "poly2", 1.0, 1.0, rank=190)
        return Zv @ s2.fit_aft_weighted(Zt, t, e, sw_rct[ti], 0.015, 99.0)
    ev("kaft_p2_rctw_nocnt", fs_nocnt, _kaft_rctw)
    ev("kaft_p2_comp", fs_comp_lin, lambda X, t, e, Xv, ti, vi, fi: spectral_map_gpu(X, Xv, "poly2", 1.0, 1.0, rank=180)[1] @ s2.fit_aft_ridge(spectral_map_gpu(X, Xv, "poly2", 1.0, 1.0, rank=180)[0], t, e, "logistic", 0.010, 99.0))

    # === 4. Exact Kernel Pairwise Ranking (NEW! + Gap-Weighted) ===
    print("\n=== 4. Exact Kernel Pairwise Ranking & Gap-Weighted (GPU) ===", flush=True)
    for l2 in [0.008, 0.015, 0.030, 0.060]:
        ev(f"krank_p2_nocnt_l{l2}", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi, l2=l2: fit_kernel_pairwise_gpu(X, t, e, Xv, "poly2", l2=l2, gap_alpha=0.0))
    for ga in [0.25, 0.35, 0.50]:
        ev(f"krank_p2_gap{int(ga*100)}_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi, ga=ga: fit_kernel_pairwise_gpu(X, t, e, Xv, "poly2", l2=0.020, gap_alpha=ga))
        ev(f"krank_p2_gap{int(ga*100)}_reg", fs_reg, lambda X, t, e, Xv, ti, vi, fi, ga=ga: fit_kernel_pairwise_gpu(X, t, e, Xv, "poly2", l2=0.020, gap_alpha=ga))
    ev("krank_p2_gap35_nocnt_rg", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_kernel_pairwise_gpu(X, t, e, Xv, "poly2", l2=0.020, gap_alpha=0.35), scale="rankgauss")
    ev("krank_p2_gap35_reg_rg", fs_reg, lambda X, t, e, Xv, ti, vi, fi: fit_kernel_pairwise_gpu(X, t, e, Xv, "poly2", l2=0.020, gap_alpha=0.35), scale="rankgauss")
    ev("krank_p2c3_gap35_reg", fs_reg, lambda X, t, e, Xv, ti, vi, fi: fit_kernel_pairwise_gpu(X, t, e, Xv, "poly2_custom", c_poly=0.30, l2=0.020, gap_alpha=0.35), scale="rankgauss")
    ev("krank_p2_gap35_rctw", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_kernel_pairwise_gpu(X, t, e, Xv, "poly2", l2=0.020, gap_alpha=0.35, sw=sw_rct[ti]))
    ev("krank_p2_gap35_comp", fs_comp_lin, lambda X, t, e, Xv, ti, vi, fi: fit_kernel_pairwise_gpu(X, t, e, Xv, "poly2", l2=0.015, gap_alpha=0.35))
    ev("krank_rbf_gap30_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_kernel_pairwise_gpu(X, t, e, Xv, "rbf", gamma_mult=0.30, l2=0.005, gap_alpha=0.30))
    ev("krank_rbf_gap30_reg", fs_reg, lambda X, t, e, Xv, ti, vi, fi: fit_kernel_pairwise_gpu(X, t, e, Xv, "rbf", gamma_mult=0.30, l2=0.005, gap_alpha=0.30))
    ev("krank_lap_gap30_tnoecg", fs_tnoecg, lambda X, t, e, Xv, ti, vi, fi: fit_kernel_pairwise_gpu(X, t, e, Xv, "laplacian", gamma_mult=0.45, l2=0.005, gap_alpha=0.30))

    # === 5. ElasticNet, Spline, Multi-Horizon Cox, Pseudo-Obs, KRR, SVR, MLP ===
    print("\n=== 5. ElasticNet, Spline, MH-Cox, Pseudo-Obs, KRR, SVR, MLP ===", flush=True)
    ev("aft_enet_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_aft_enet(X, t, e, Xv, l1=0.004, l2=0.6))
    ev("aft_enet_reg", fs_reg, lambda X, t, e, Xv, ti, vi, fi: fit_aft_enet(X, t, e, Xv, l1=0.004, l2=0.6))
    ev("rank_enet_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_rank_enet(X, t, e, Xv, l1=0.002, l2=1.0, gap_alpha=0.30))
    ev("rank_enet_reg", fs_reg, lambda X, t, e, Xv, ti, vi, fi: fit_rank_enet(X, t, e, Xv, l1=0.002, l2=1.0, gap_alpha=0.30))
    ev("comp_aft_logi", fs_comp_lin, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.35, 99.0))
    ev("comp_aft_t3", fs_comp_lin, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "t3", 0.35, 99.0))

    sp_cands = set(uniq(["rec_dfi_decay_2y", "pm_tfi_decay_2y", "et_tot_dur_log", "et_dur_div_dfi", "ecog_mean", "v3_ecog_ewm60", "qol_comp_risk", "n_meta_sites", "stage_init", "v3_last_et_dur_log"]))
    def _sp_aft(X, t, e, Xv, ti, vi, fi):
        idx = [i for i, c in enumerate(fs_nocnt) if c in sp_cands]
        sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
        Str, Sva = sp.fit_transform(X[:, idx]), sp.transform(Xv[:, idx])
        mu, sd = Str.mean(0), np.where(Str.std(0) > 1e-6, Str.std(0), 1.0)
        A, B = np.hstack([X, 0.5 * (Str - mu) / sd]), np.hstack([Xv, 0.5 * (Sva - mu) / sd])
        return B @ s2.fit_aft_ridge(A, t, e, "logistic", 0.8, 99.0)
    ev("spline_aft_nocnt", fs_nocnt, _sp_aft, scale="rankgauss")

    def _mh_cox(X, t, e, Xv, ti, vi, fi):
        out = np.zeros(len(Xv))
        for cut in (365.0, 730.0, 10000.0):
            tc = np.minimum(t, cut)
            ec = np.where(t <= cut, e, 0)
            out += to_zscore(Xv @ s2.fit_cox_ridge(X, tc, ec, 1.5)) / 3.0
        return out
    ev("mh_cox_nocnt", fs_nocnt, _mh_cox)
    ev("mh_cox_reg", fs_reg, _mh_cox)

    def _ipcw_lr(X, t, e, Xv, ti, vi, fi):
        out = np.zeros(len(Xv))
        for h in (249.0, 399.0, 639.0, 999.0):
            sel = (t >= h) | ((e == 1) & (t < h))
            yh = ((e == 1) & (t < h))[sel].astype(int)
            wh = 1.0 / s2.censor_km(t, e, np.minimum(t[sel], h))
            out += LogisticRegression(C=0.025, max_iter=800).fit(X[sel], yh, sample_weight=wh).predict_proba(Xv)[:, 1] / 4.0
        return out
    ev("ipcw_lr_nocnt", fs_nocnt, _ipcw_lr)
    ev("ipcw_lr_reg", fs_reg, _ipcw_lr)

    def _pseudo(X, t, e, Xv, ti, vi, fi):
        out = np.zeros(len(Xv))
        for tau in (450.0, 900.0, 1400.0):
            y = rmst_pseudo_obs(t, e, tau)
            out += to_zscore(Ridge(alpha=350.0).fit(X, y).predict(Xv)) / 3.0
        return out
    ev("pseudo_ridge_nocnt", fs_nocnt, _pseudo)
    ev("krr_borda_rbf_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: KernelRidge(alpha=1.5, kernel="rbf", gamma=0.25 / X.shape[1]).fit(X, expected_rank_survival_target(t, e)).predict(Xv))
    ev("krr_borda_rbf_reg", fs_reg, lambda X, t, e, Xv, ti, vi, fi: KernelRidge(alpha=1.5, kernel="rbf", gamma=0.25 / X.shape[1]).fit(X, expected_rank_survival_target(t, e)).predict(Xv))
    ev("krr_km_p2_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: KernelRidge(alpha=1.5, kernel="poly", degree=2, gamma=0.5 / X.shape[1], coef0=1.0).fit(X, kaplan_meier_risk_target(t, e, "exact")).predict(Xv))
    ev("krr_na_rbf_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: KernelRidge(alpha=2.0, kernel="rbf", gamma=0.25 / X.shape[1]).fit(X, nelson_aalen_risk_target(t, e)).predict(Xv))
    ev("svr_borda_rbf_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: SVR(C=0.4, epsilon=0.05, kernel="rbf", gamma=0.25 / X.shape[1]).fit(X, expected_rank_survival_target(t, e)).predict(Xv))

    ev("mlp_aft_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_aft_gpu(X, t, e, Xv, seeds=(11, 29, 47)))
    ev("mlp_aft_reg", fs_reg, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_aft_gpu(X, t, e, Xv, seeds=(11, 29, 47)))
    ev("mlp_rank_nocnt", fs_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_rank_gpu(X, t, e, Xv, seeds=(11, 29, 47)))
    ev("mlp_rank_reg", fs_reg, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_rank_gpu(X, t, e, Xv, seeds=(11, 29, 47)))

    # === 6. Heavy-L2 Modality Experts (ECG & VS: V3 vs V4) ===
    print("\n=== 6. Heavy-L2 Modality Experts (ECG & VS) ===", flush=True)
    for a in [30.0, 50.0, 80.0]:
        ev(f"exp_ecg_v3_a{int(a)}", ecg_v3, lambda X, t, e, Xv, ti, vi, fi, a=a: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", a, 99.0))
        ev(f"exp_ecg_v4_a{int(a)}", ecg_v4, lambda X, t, e, Xv, ti, vi, fi, a=a: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", a, 99.0))
    for a in [50.0, 80.0, 120.0]:
        ev(f"exp_vs_v3_a{int(a)}", vs_v3, lambda X, t, e, Xv, ti, vi, fi, a=a: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", a, 99.0))
        ev(f"exp_vs_v4_a{int(a)}", vs_v4, lambda X, t, e, Xv, ti, vi, fi, a=a: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", a, 99.0))

    # === 7. Tree / GBDT Diversity (on sharp fs_tnoecg) ===
    print("\n=== 7. Tree / GBDT Diversity ===", flush=True)
    def run_raw(cols, nm, fn):
        ts = time.time()
        reps = np.zeros((4, len(T)), dtype=np.float64)
        for fi, (r, ti, vi) in enumerate(flat):
            Xt = feat_tr.iloc[ti][cols].to_numpy(float)
            Xv = feat_tr.iloc[vi][cols].to_numpy(float)
            reps[r, vi] = fn(Xt, T[ti], E[ti], Xv, fi)
        show(nm, reps, time.time() - ts)
        oofs[nm] = reps

    def _xgb_aft(Xt, t, e, Xv, fi, dist="normal", sc=1.2, dep=2):
        ts_ = np.maximum(t - 99.0, 1.0)
        dtr = xgb.DMatrix(Xt)
        dtr.set_float_info("label_lower_bound", ts_)
        dtr.set_float_info("label_upper_bound", np.where(e == 1, ts_, np.inf))
        bst = xgb.train({
            "objective": "survival:aft", "aft_loss_distribution": dist, "aft_loss_distribution_scale": sc,
            "max_depth": dep, "min_child_weight": 15, "lambda": 25.0, "alpha": 1.0,
            "subsample": 0.75, "colsample_bytree": 0.35, "eta": 0.02,
            "tree_method": "hist", "nthread": 4, "seed": 42 + fi, "verbosity": 0,
        }, dtr, num_boost_round=380)
        return -bst.predict(xgb.DMatrix(Xv))

    run_raw(fs_tnoecg, "xgb_aft_norm_d2", lambda Xt, t, e, Xv, fi: _xgb_aft(Xt, t, e, Xv, fi, "normal", 1.2, 2))
    run_raw(fs_tnoecg, "xgb_aft_logi_d2", lambda Xt, t, e, Xv, fi: _xgb_aft(Xt, t, e, Xv, fi, "logistic", 1.0, 2))
    run_raw(fs_tnoecg, "xgb_aft_norm_d3", lambda Xt, t, e, Xv, fi: _xgb_aft(Xt, t, e, Xv, fi, "normal", 1.2, 3))

    def _cb_aft(Xt, t, e, Xv, fi, dist="Normal", sc=1.0, l2=45.0, shift=0.0):
        ts_ = np.maximum(t - shift, 1.0)
        y = np.column_stack([ts_, np.where(e == 1, ts_, -1.0)])
        m = CatBoostRegressor(
            loss_function=f"SurvivalAft:dist={dist};scale={sc}",
            iterations=420, learning_rate=0.022, depth=3, l2_leaf_reg=l2,
            rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
            random_seed=42 + fi, thread_count=4, verbose=0, allow_writing_files=False,
        ).fit(Xt, y)
        return -m.predict(Xv)

    run_raw(fs_tnoecg, "cb_aft_norm_s10", lambda Xt, t, e, Xv, fi: _cb_aft(Xt, t, e, Xv, fi, "Normal", 1.0, 45.0, 0.0))
    run_raw(fs_tnoecg, "cb_aft_norm_s15", lambda Xt, t, e, Xv, fi: _cb_aft(Xt, t, e, Xv, fi, "Normal", 1.5, 45.0, 0.0))
    run_raw(fs_tnoecg, "cb_aft_logi_s08", lambda Xt, t, e, Xv, fi: _cb_aft(Xt, t, e, Xv, fi, "Logistic", 0.8, 50.0, 99.0))
    run_raw(uniq(fs_reg + vs_d), "cb_aft_norm_reg", lambda Xt, t, e, Xv, fi: _cb_aft(Xt, t, e, Xv, fi, "Normal", 1.0, 45.0, 0.0))

    def _cb_cox(Xt, t, e, Xv, fi):
        return CatBoostRegressor(
            loss_function="Cox", iterations=420, learning_rate=0.02, depth=3, l2_leaf_reg=40.0,
            rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
            random_seed=142 + fi, thread_count=4, verbose=0, allow_writing_files=False,
        ).fit(Xt, np.where(e == 1, t, -t)).predict(Xv)
    run_raw(fs_tnoecg, "cb_cox_t", _cb_cox)

    def _xgb_cox(Xt, t, e, Xv, fi):
        dtr = xgb.DMatrix(Xt, label=np.where(e == 1, t, -t))
        return xgb.train({"objective": "survival:cox", "max_depth": 2, "min_child_weight": 12, "lambda": 15.0, "alpha": 0.5, "subsample": 0.75, "colsample_bytree": 0.30, "eta": 0.02, "tree_method": "hist", "nthread": 4, "seed": 42 + fi, "verbosity": 0}, dtr, 320).predict(xgb.DMatrix(Xv))
    run_raw(fs_tnoecg, "xgb_cox_d2_t", _xgb_cox)

    def _lgb_ipcw(Xt, t, e, Xv, fi):
        out = np.zeros(len(Xv))
        for h in (249.0, 399.0, 639.0, 999.0):
            sel = (t >= h) | ((e == 1) & (t < h))
            yh = ((e == 1) & (t < h))[sel].astype(int)
            wh = 1.0 / s2.censor_km(t, e, np.minimum(t[sel], h))
            out += lgb.LGBMClassifier(n_estimators=220, learning_rate=0.025, max_depth=2, num_leaves=4, min_child_samples=35, subsample=0.75, subsample_freq=1, colsample_bytree=0.35, reg_lambda=20.0, reg_alpha=1.0, random_state=42 + fi, n_jobs=4, verbose=-1).fit(Xt[sel], yh, sample_weight=wh).predict_proba(Xv)[:, 1] / 4.0
        return out
    run_raw(fs_tnoecg, "lgb_ipcw_t", _lgb_ipcw)

    def _et_km(Xt, t, e, Xv, fi):
        med = np.where(np.isfinite(np.nanmedian(Xt, 0)), np.nanmedian(Xt, 0), 0.0)
        At = np.where(np.isfinite(Xt), Xt, med)
        Av = np.where(np.isfinite(Xv), Xv, med)
        y = kaplan_meier_risk_target(t, e, "exact")
        return ExtraTreesRegressor(n_estimators=300, max_depth=7, min_samples_leaf=14, max_features=0.25, random_state=42 + fi, n_jobs=4).fit(At, y).predict(Av)
    run_raw(fs_tnoecg, "et_km_t", _et_km)

    def _et_borda(Xt, t, e, Xv, fi):
        med = np.where(np.isfinite(np.nanmedian(Xt, 0)), np.nanmedian(Xt, 0), 0.0)
        At = np.where(np.isfinite(Xt), Xt, med)
        Av = np.where(np.isfinite(Xv), Xv, med)
        y = expected_rank_survival_target(t, e)
        return ExtraTreesRegressor(n_estimators=300, max_depth=7, min_samples_leaf=14, max_features=0.25, random_state=42 + fi, n_jobs=4).fit(At, y).predict(Av)
    run_raw(fs_tnoecg, "et_borda_t", _et_borda)

    out_npz = os.path.join(BASE, "models", "exp16_oofs_4x5.npz")
    np.savez(out_npz, **oofs)
    print(f"\nSaved {len(oofs)} models to {out_npz} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
