"""Exp 15: V4 feature group ablations + diverse orthogonal survival families (4x5-fold CV, exact exp13 splits).
Saves per-repeat OOF arrays to models/exp15_oofs_4x5.npz for strict nested-CV blending & shift analysis.
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata, norm
from sklearn.preprocessing import SplineTransformer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, LogisticRegression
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


def r01(x):
    return (rankdata(x) - 0.5) / len(x)


def probit(x):
    return norm.ppf(np.clip(r01(x), 1e-4, 1.0 - 1e-4))


def prep_df(df, ti, vi, cols, scale="std", clip_q=0.01, seed=42):
    Xtr, Xva, _ = s2.preprocess_fold(df.iloc[ti], df.iloc[vi], df.iloc[:1], cols, scale, clip_q, seed)
    return Xtr, Xva


def fit_poly2_kernel_pairwise_gpu(Xtr, Tt, Et, Xva, c_poly=0.30, l2=0.015, gap_alpha=0.0, sw=None, shift=99.0):
    """Exact RKHS degree-2 polynomial pairwise ranker (optional log-time gap weighting)."""
    t = np.asarray(Tt, dtype=np.float64)
    e = np.asarray(Et, dtype=np.int32)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    ii, jj = np.where(ok & (e[:, None] == 1))
    if gap_alpha > 0.0:
        ts = np.maximum(t - shift, 1.0)
        gap = np.maximum(np.log(ts[jj] / ts[ii]), 1e-3)
        pw = gap ** gap_alpha
    else:
        pw = np.ones(len(ii), dtype=np.float64)
    if sw is not None:
        pw = pw * sw[ii]
    pw = pw / pw.sum()

    Ztr = torch.from_numpy(Xtr).to(device=DEVICE, dtype=torch.float64)
    Zva = torch.from_numpy(Xva).to(device=DEVICE, dtype=torch.float64)
    p = float(Ztr.shape[1])
    lin = (Ztr @ Ztr.T) / p
    K = lin + c_poly * (lin * lin)
    lin_v = (Zva @ Ztr.T) / p
    Kv = lin_v + c_poly * (lin_v * lin_v)

    it = torch.from_numpy(ii).to(DEVICE)
    jt = torch.from_numpy(jj).to(DEVICE)
    pt = torch.from_numpy(pw).to(device=DEVICE, dtype=torch.float64)

    a = torch.zeros(Ztr.shape[0], device=DEVICE, dtype=torch.float64, requires_grad=True)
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


def fit_rbf_kernel_pairwise_gpu(Xtr, Tt, Et, Xva, gamma_mult=0.35, l2=0.005, gap_alpha=0.25):
    t = np.asarray(Tt, dtype=np.float64)
    e = np.asarray(Et, dtype=np.int32)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    ii, jj = np.where(ok & (e[:, None] == 1))
    ts = np.maximum(t - 99.0, 1.0)
    pw = (np.maximum(np.log(ts[jj] / ts[ii]), 1e-3) ** gap_alpha) if gap_alpha > 0 else np.ones(len(ii))
    pw = pw / pw.sum()

    Ztr = torch.from_numpy(Xtr).to(device=DEVICE, dtype=torch.float64)
    Zva = torch.from_numpy(Xva).to(device=DEVICE, dtype=torch.float64)
    gamma = gamma_mult / max(Xtr.shape[1], 1)
    K = torch.exp(-gamma * torch.cdist(Ztr, Ztr, p=2.0).pow(2))
    Kv = torch.exp(-gamma * torch.cdist(Zva, Ztr, p=2.0).pow(2))

    it = torch.from_numpy(ii).to(DEVICE)
    jt = torch.from_numpy(jj).to(DEVICE)
    pt = torch.from_numpy(pw).to(device=DEVICE, dtype=torch.float64)
    a = torch.zeros(Ztr.shape[0], device=DEVICE, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a], lr=1.0, max_iter=55, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = torch.clamp(K @ a, -30.0, 30.0)
        loss = torch.sum(pt * F.softplus(s[jt] - s[it])) + 0.5 * l2 * torch.dot(a, s)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Kv @ a).cpu().numpy()


def fit_poly2_aft_custom(Xtr, Tt, Et, Xva, c_poly=0.30, alpha=0.015, rank=200, sw=None, shift=99.0):
    p = max(Xtr.shape[1], 1)
    lin_tr = (Xtr @ Xtr.T) / p
    K_tr = lin_tr + c_poly * (lin_tr * lin_tr)
    lin_va = (Xva @ Xtr.T) / p
    K_va = lin_va + c_poly * (lin_va * lin_va)
    rm, cm, tm = K_tr.mean(1, keepdims=True), K_tr.mean(0, keepdims=True), K_tr.mean()
    Kc = K_tr - rm - cm + tm
    Kvc = K_va - K_va.mean(1, keepdims=True) - cm + tm
    ev, U = np.linalg.eigh(Kc)
    order = np.argsort(-ev)
    r = min(rank, int((ev > 1e-8).sum()))
    s, U = ev[order[:r]], U[:, order[:r]]
    Ztr = U * np.sqrt(s)[None, :]
    Zva = Kvc @ (U / np.sqrt(s)[None, :])
    if sw is None:
        w = s2.fit_aft_ridge(Ztr, Tt, Et, "logistic", alpha, shift)
    else:
        w = s2.fit_aft_weighted(Ztr, Tt, Et, sw, alpha, shift)
    return Zva @ w


def fit_aft_enet(Xtr, Tt, Et, Xva, l1=0.005, l2=0.6, shift=99.0):
    """Log-Logistic AFT ElasticNet via split non-negative variables w = wp - wn."""
    y = np.log(np.maximum(Tt - shift, 1.0))
    e = Et.astype(np.float64)
    n, p = Xtr.shape

    def lg(params):
        wp = params[:p]
        wn = params[p:2 * p]
        w = wp - wn
        b = params[2 * p]
        ls = np.clip(params[2 * p + 1], -3.0, 3.0)
        inv_s = np.exp(-ls)
        z = np.clip((y - b + Xtr @ w) * inv_s, -25.0, 25.0)
        sp = np.logaddexp(0.0, z)
        sz = expit(z)
        loss = np.mean(e * (ls - z + 2.0 * sp) + (1.0 - e) * sp) + l1 * np.sum(wp + wn) + 0.5 * l2 * np.dot(w, w)
        dz = (e * (-1.0 + 2.0 * sz) + (1.0 - e) * sz) / (n * np.exp(ls))
        gw = Xtr.T @ dz + l2 * w
        gb = -np.sum(dz)
        gls = np.mean(e) - np.sum(dz * (y - b + Xtr @ w))
        return loss, np.concatenate([gw + l1, -gw + l1, [gb, gls]])

    init = np.zeros(2 * p + 2)
    init[2 * p] = float(np.median(y))
    bounds = [(0.0, None)] * (2 * p) + [(None, None), (-3.0, 3.0)]
    res = minimize(lg, init, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
    w = res.x[:p] - res.x[p:2 * p]
    return Xva @ w


def fit_rank_enet(Xtr, Tt, Et, Xva, l1=0.002, l2=1.5, gap_alpha=0.25):
    """Linear ElasticNet pairwise ranker (optional log-time gap weighting)."""
    n, p = Xtr.shape
    ev_idx = np.where(Et == 1)[0]
    cm = ((Tt[ev_idx, None] < Tt[None, :]) | ((Tt[ev_idx, None] == Tt[None, :]) & (Et[None, :] == 0))).astype(np.float64)
    if gap_alpha > 0:
        ts = np.maximum(Tt - 99.0, 1.0)
        gap = np.maximum(np.log(ts[None, :] / ts[ev_idx, None]), 1e-3)
        cm = cm * (gap ** gap_alpha)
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
    """Fast exact jackknife pseudo-observations for RMST(tau) via KM survival curve."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    n = len(t)

    def _km_rmst(tt, ee):
        ut, inv, cnt = np.unique(tt, return_inverse=True, return_counts=True)
        ar = np.cumsum(cnt[::-1])[::-1]
        d = np.bincount(inv, weights=ee)
        s = np.cumprod(1.0 - d / np.maximum(ar, 1.0))
        # Integrate from 99 to tau
        mask = ut < tau
        pts = np.r_[99.0, ut[mask], tau]
        s_prev = np.r_[1.0, s[mask]]
        return float(np.sum(np.maximum(np.diff(pts), 0.0) * s_prev))

    full = _km_rmst(t, e)
    # Vectorized leave-one-out is O(n * n_uniq) -> very fast for n~917
    ut, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    ar = np.cumsum(cnt[::-1])[::-1].astype(np.float64)
    d = np.bincount(inv, weights=e).astype(np.float64)
    mask = ut < tau
    ut_m = ut[mask]
    m_len = len(ut_m)
    widths = np.maximum(np.diff(np.r_[99.0, ut_m, tau]), 0.0)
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
        rmst_i = float(widths[0] + np.sum(widths[1:] * s_i))
        po[i] = n * full - (n - 1) * rmst_i
    return -po  # higher = shorter RMST = higher risk


class ResSurvMLP(nn.Module):
    def __init__(self, d_in, hidden=64, drop=0.45):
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
        return (self.lin_skip(x) + 0.35 * self.net(x)).squeeze(-1)


def fit_mlp_aft_gpu(Xtr, Tt, Et, Xva, seeds=(11, 29, 47), epochs=140, wd=0.08, drop=0.45, lr=4e-3):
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
            inv_s = torch.exp(-ls)
            z = torch.clamp((yt + r) * inv_s, -20.0, 20.0)
            sp = F.softplus(z)
            loss = torch.mean(et * (ls - z + 2.0 * sp) + (1.0 - et) * sp)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            preds += to_zscore(model(xv).cpu().numpy()) / len(seeds)
    return preds


def fit_mlp_rank_gpu(Xtr, Tt, Et, Xva, seeds=(11, 29, 47), epochs=120, wd=0.08, drop=0.45, lr=4e-3):
    t = np.asarray(Tt, dtype=np.float64)
    e = np.asarray(Et, dtype=np.int32)
    ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    ii, jj = np.where(ok & (e[:, None] == 1))
    ts = np.maximum(t - 99.0, 1.0)
    pw = np.maximum(np.log(ts[jj] / ts[ii]), 1e-3) ** 0.30
    pw = pw / pw.sum()

    xt = torch.from_numpy(Xtr).to(DEVICE, dtype=torch.float32)
    xv = torch.from_numpy(Xva).to(DEVICE, dtype=torch.float32)
    it = torch.from_numpy(ii).to(DEVICE)
    jt = torch.from_numpy(jj).to(DEVICE)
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

    # Reconstruct exact V3 sets from sub3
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

    # V4 feature groups
    v4_prior = uniq([
        "v4_log_dfi", "v4_rec_log_dfi", "v4_pm_nclass", "v4_pm_max_dur_log", "v4_pm_tot_dur_log",
        "v4_pm_last_start_over_dx", "v4_pm_last_end_over_dx", "v4_pm_dur_over_dx", "v4_pm_dx_to_start_log",
        "v4_pm_set_adj", "v4_pm_resp_cr", "v4_pm_resp_best",
        "v4_pm_rec_start_365", "v4_pm_rec_start_730", "v4_pm_rec_start_1825",
        "v4_et_cls1_decay_3y", "v4_et_cls4_decay_3y", "v4_et_tot_dur_over_dx",
        "v4_ch_dur_log", "v4_ch_to_et_gap_log", "v4_et_before_ch",
        "v4_pr_loc6", "v4_pr_n", "v4_pr_dur_log", "v4_pr_rec_start_730", "v4_pr_rec_end_730",
        "v4_ps_n", "v4_ps_resid_no", "v4_prior_max_recency", "v4_prior_mean_recency", "v4_prior_any_x_rec",
    ])
    v4_inter = uniq([
        "v4_liver_x_pm_rec", "v4_liver_x_young", "v4_grade_x_pr_neg", "v4_grade_x_pm_rec",
        "v4_fulv_x_pm_rec", "v4_ecog_x_shock", "v4_pp_over_age", "v4_bone_only_x_denovo",
        "v4_ae_ordinal", "v4_ae_x_ecog",
    ])
    v4_ecog = uniq(["v4_ecog_slope30", "v4_ecog_std", "v4_ecog_twa", "v4_ecog_recovered"])
    v4_qol = uniq([c for c in feat_tr.columns if c.startswith("v4_score")])
    v4_vs = uniq(["v4_wt_slope30", "v4_hr_slope30", "v4_sbp_slope30", "v4_pp_slope30", "v4_wt_ontx_pct", "v4_hr_nadir_peak", "v4_wt_nadir_peak", "v4_fused_hr_mean"])
    v4_ecg = uniq(["v4_qtcf_ge450", "v4_qtcf_delta_ontx", "v4_qtcf_prolong_30", "v4_ecg_hr_delta_ontx", "v4_ecg_rr_delta_ontx", "v4_ecg_qtcat_gt1", "v4_ecg_qtcf_slope30", "v4_ecg_rr_mean_dd", "v4_ecg_qtcf_mean_dd"])

    fs_v3_nocnt = uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin)
    fs_v3_reg = uniq(fs_v3_nocnt + cnt_cols + v3_med)
    ecg_v4 = uniq(ecg_v3 + v4_ecg)
    vs_v4 = uniq(vs_v3 + v4_vs)

    print(f"V3 nocnt={len(fs_v3_nocnt)} reg={len(fs_v3_reg)} | V4 prior={len(v4_prior)} inter={len(v4_inter)} ecog={len(v4_ecog)} qol={len(v4_qol)} vs={len(v4_vs)} ecg={len(v4_ecg)}", flush=True)

    splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=4, seed=42)
    flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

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

    def run_fn(cols, fn, scale="std", clip_q=0.01):
        reps = np.zeros((4, len(T)), dtype=np.float64)
        for fi, (r, ti, vi) in enumerate(flat):
            Xtr, Xva = prep_df(feat_tr, ti, vi, cols, scale, clip_q, seed=42 + fi)
            reps[r, vi] = fn(Xtr, T[ti], E[ti], Xva, ti, vi, fi)
        return reps

    # === PART 1: V4 Feature Group Ablation (Log-Logistic AFT alpha=0.6 & 0.8 on nocnt) ===
    print("\n=== PART 1: V4 Feature Group Ablation (AFT-Logistic, 4x5 CV) ===", flush=True)
    for tag, extra in [
        ("V3_nocnt (base)", []),
        ("+v4_prior", v4_prior),
        ("+v4_inter", v4_inter),
        ("+v4_ecog", v4_ecog),
        ("+v4_qol", v4_qol),
        ("+v4_prior+inter", v4_prior + v4_inter),
        ("+v4_prior+inter+ecog", v4_prior + v4_inter + v4_ecog),
        ("+v4_prior+inter+ecog+qol", v4_prior + v4_inter + v4_ecog + v4_qol),
        ("+v4_ALL(+vs+ecg)", v4_prior + v4_inter + v4_ecog + v4_qol + v4_vs + v4_ecg),
    ]:
        ts = time.time()
        cols = uniq(fs_v3_nocnt + extra)
        reps = run_fn(cols, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.7, 99.0))
        show(f"{tag} ({len(cols)})", reps, time.time() - ts)

    print("\n=== PART 1b: V4 Feature Group Ablation (Poly2 Kernel AFT, 4x5 CV) ===", flush=True)
    for tag, extra in [
        ("V3_nocnt", []),
        ("+v4_prior+inter+ecog", v4_prior + v4_inter + v4_ecog),
        ("+v4_prior+inter+ecog+qol", v4_prior + v4_inter + v4_ecog + v4_qol),
        ("V3_reg", cnt_cols + v3_med),
        ("V4_reg (prior+inter+ecog)", cnt_cols + v3_med + v4_prior + v4_inter + v4_ecog),
    ]:
        ts = time.time()
        cols = uniq(fs_v3_nocnt + extra)
        reps = run_fn(cols, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_aft_custom(X, t, e, Xv, c_poly=0.35, alpha=0.015, rank=200))
        show(f"kaft_{tag} ({len(cols)})", reps, time.time() - ts)

    # === PART 2: Diverse Orthogonal Model Families ===
    print("\n=== PART 2: Diverse Survival & Ranking Families (4x5 CV) ===", flush=True)
    # Use clean V4 core (nocnt & reg) and V3 core for comparison
    fs_v4_nocnt = uniq(fs_v3_nocnt + v4_prior + v4_inter + v4_ecog)
    fs_v4_reg = uniq(fs_v4_nocnt + cnt_cols + v3_med)
    fs_v4_tree = uniq(fs_v4_nocnt + vs_d + v4_vs + v4_ecg)
    fs_v4_qol = uniq(fs_v4_nocnt + v4_qol)

    sw_rct = np.where(proxies["rct_elig"], 1.8, 1.0)
    sw_cmp = np.where(proxies["complete"], 1.6, 1.0)

    oofs = {}

    def eval_and_save(nm, cols, fn, scale="std"):
        ts = time.time()
        reps = run_fn(cols, fn, scale=scale)
        show(nm, reps, time.time() - ts)
        oofs[nm] = reps

    # A. Baselines (V3 & V4)
    eval_and_save("aft_v3_reg", fs_v3_reg, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.6, 99.0))
    eval_and_save("aft_v4_nocnt", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.8, 99.0))
    eval_and_save("aft_v4_reg", fs_v4_reg, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.8, 99.0))
    eval_and_save("aft_v4_reg_rg", fs_v4_reg, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 0.8, 99.0), scale="rankgauss")
    eval_and_save("aft_v4_t3_nocnt", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "t3", 0.8, 99.0))
    eval_and_save("aft_v4_rctw", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_weighted(X, t, e, sw_rct[ti], 0.8, 99.0))
    eval_and_save("aft_v4_cmpw", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_weighted(X, t, e, sw_cmp[ti], 0.8, 99.0))

    # B. Exact Poly-2 & RBF Kernel Pairwise Ranking (NEW!) + Gap-weighted
    eval_and_save("krank_p2_v3_rg", fs_v3_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_kernel_pairwise_gpu(X, t, e, Xv, c_poly=0.30, l2=0.015, gap_alpha=0.0), scale="rankgauss")
    eval_and_save("krank_p2_v4_nocnt", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_kernel_pairwise_gpu(X, t, e, Xv, c_poly=0.30, l2=0.015, gap_alpha=0.0), scale="rankgauss")
    eval_and_save("krank_p2_gap35_v4n", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_kernel_pairwise_gpu(X, t, e, Xv, c_poly=0.30, l2=0.015, gap_alpha=0.35), scale="rankgauss")
    eval_and_save("krank_p2_gap35_v4r", fs_v4_reg, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_kernel_pairwise_gpu(X, t, e, Xv, c_poly=0.30, l2=0.015, gap_alpha=0.35), scale="rankgauss")
    eval_and_save("krank_p2_gap35_v3r", fs_v3_reg, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_kernel_pairwise_gpu(X, t, e, Xv, c_poly=0.30, l2=0.015, gap_alpha=0.35), scale="rankgauss")
    eval_and_save("krank_p2_gap50_v4n", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_kernel_pairwise_gpu(X, t, e, Xv, c_poly=0.25, l2=0.020, gap_alpha=0.50), scale="std")
    eval_and_save("krank_p2_rctw_v4n", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_kernel_pairwise_gpu(X, t, e, Xv, c_poly=0.30, l2=0.015, gap_alpha=0.35, sw=sw_rct[ti]), scale="rankgauss")
    eval_and_save("krank_rbf_gap25_v4n", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_rbf_kernel_pairwise_gpu(X, t, e, Xv, gamma_mult=0.35, l2=0.005, gap_alpha=0.25), scale="rankgauss")

    # C. Custom Poly-2 Kernel AFT
    eval_and_save("kaft_p2_v3_reg", fs_v3_reg, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_aft_custom(X, t, e, Xv, c_poly=0.50, alpha=0.015, rank=200))
    eval_and_save("kaft_p2_v4_reg", fs_v4_reg, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_aft_custom(X, t, e, Xv, c_poly=0.35, alpha=0.015, rank=200))
    eval_and_save("kaft_p2_v4_nocnt", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_aft_custom(X, t, e, Xv, c_poly=0.35, alpha=0.015, rank=200))
    eval_and_save("kaft_p2_rctw_v4n", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_poly2_aft_custom(X, t, e, Xv, c_poly=0.35, alpha=0.015, rank=200, sw=sw_rct[ti]))

    # D. ElasticNet AFT & Pairwise (NEW!)
    eval_and_save("aft_enet_v4_nocnt", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_aft_enet(X, t, e, Xv, l1=0.004, l2=0.8))
    eval_and_save("rank_enet_v4_nocnt", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_rank_enet(X, t, e, Xv, l1=0.002, l2=1.5, gap_alpha=0.30))

    # E. Spline-expanded AFT (NEW!)
    spline_cands = uniq(["v4_log_dfi", "rec_dfi_decay_2y", "pm_tfi_decay_2y", "et_tot_dur_log", "v4_pm_last_start_over_dx", "v4_pm_dur_over_dx", "ecog_mean", "v4_ecog_twa", "qol_comp_risk", "v3_ecog_ewm60", "n_meta_sites"])
    def _spline_aft(X, t, e, Xv, ti, vi, fi):
        sp_idx = [i for i, c in enumerate(fs_v4_nocnt) if c in spline_cands]
        sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
        Str = sp.fit_transform(X[:, sp_idx])
        Sva = sp.transform(Xv[:, sp_idx])
        mu, sd = Str.mean(0), np.where(Str.std(0) > 1e-6, Str.std(0), 1.0)
        A = np.hstack([X, 0.5 * (Str - mu) / sd])
        B = np.hstack([Xv, 0.5 * (Sva - mu) / sd])
        return B @ s2.fit_aft_ridge(A, t, e, "logistic", 1.0, 99.0)
    eval_and_save("spline_aft_v4n", fs_v4_nocnt, _spline_aft, scale="rankgauss")

    # F. Multi-Horizon Truncated Cox (NEW!)
    def _mh_cox(X, t, e, Xv, ti, vi, fi):
        out = np.zeros(len(Xv))
        for cut in (365.0, 730.0, 10000.0):
            tc = np.minimum(t, cut)
            ec = np.where(t <= cut, e, 0)
            w = s2.fit_cox_ridge(X, tc, ec, 1.5)
            out += to_zscore(Xv @ w) / 3.0
        return out
    eval_and_save("mh_cox_v4n", fs_v4_nocnt, _mh_cox)

    # G. RMST Jackknife Pseudo-Observations + Ridge (NEW!)
    def _pseudo_ridge(X, t, e, Xv, ti, vi, fi):
        out = np.zeros(len(Xv))
        for tau in (450.0, 900.0, 1400.0):
            y = rmst_pseudo_obs(t, e, tau)
            m = Ridge(alpha=300.0).fit(X, y)
            out += to_zscore(m.predict(Xv)) / 3.0
        return out
    eval_and_save("pseudo_ridge_v4n", fs_v4_nocnt, _pseudo_ridge)

    # H. Kernel Ridge on KM & Borda survival targets
    def _krr_borda(X, t, e, Xv, ti, vi, fi):
        y = expected_rank_survival_target(t, e)
        return KernelRidge(alpha=1.5, kernel="rbf", gamma=0.25 / X.shape[1]).fit(X, y).predict(Xv)
    def _krr_km(X, t, e, Xv, ti, vi, fi):
        y = kaplan_meier_risk_target(t, e, censor_shift="exact")
        return KernelRidge(alpha=1.5, kernel="poly", degree=2, gamma=0.5 / X.shape[1], coef0=1.0).fit(X, y).predict(Xv)
    eval_and_save("krr_borda_rbf_v4n", fs_v4_nocnt, _krr_borda)
    eval_and_save("krr_km_p2_v4n", fs_v4_nocnt, _krr_km)

    # I. PyTorch Residual Survival MLPs (AFT & Gap-Pairwise, 3 seeds, GPU)
    eval_and_save("mlp_aft_v4n", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_aft_gpu(X, t, e, Xv, seeds=(11, 29, 47)))
    eval_and_save("mlp_rank_v4n", fs_v4_nocnt, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_rank_gpu(X, t, e, Xv, seeds=(11, 29, 47)))
    eval_and_save("mlp_aft_v4r", fs_v4_reg, lambda X, t, e, Xv, ti, vi, fi: fit_mlp_aft_gpu(X, t, e, Xv, seeds=(11, 29, 47)))

    # J. Updated Heavy-L2 Modality Experts (ECG, VS, QoL)
    eval_and_save("exp_ecg_v3_a50", ecg_v3, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 50.0, 99.0))
    eval_and_save("exp_ecg_v4_a60", ecg_v4, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 60.0, 99.0))
    eval_and_save("exp_vs_v3_a80", vs_v3, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 80.0, 99.0))
    eval_and_save("exp_vs_v4_a100", vs_v4, lambda X, t, e, Xv, ti, vi, fi: Xv @ s2.fit_aft_ridge(X, t, e, "logistic", 100.0, 99.0))

    # K. Tree / GBDT Diversity (XGBoost AFT, CatBoost Cox, Multi-Scale CatBoost AFT, LightGBM IPCW)
    def run_raw_tree(cols, nm, fn):
        ts = time.time()
        reps = np.zeros((4, len(T)), dtype=np.float64)
        for fi, (r, ti, vi) in enumerate(flat):
            Xt = feat_tr.iloc[ti][cols].to_numpy(float)
            Xv = feat_tr.iloc[vi][cols].to_numpy(float)
            reps[r, vi] = fn(Xt, T[ti], E[ti], Xv, fi)
        show(nm, reps, time.time() - ts)
        oofs[nm] = reps

    def _xgb_aft(Xt, t, e, Xv, fi, dist="normal", sc=1.0, dep=2):
        ts = np.maximum(t - 99.0, 1.0)
        lb = ts
        ub = np.where(e == 1, ts, np.inf)
        dtr = xgb.DMatrix(Xt)
        dtr.set_float_info("label_lower_bound", lb)
        dtr.set_float_info("label_upper_bound", ub)
        bst = xgb.train({
            "objective": "survival:aft", "aft_loss_distribution": dist, "aft_loss_distribution_scale": sc,
            "max_depth": dep, "min_child_weight": 15, "lambda": 25.0, "alpha": 1.0,
            "subsample": 0.75, "colsample_bytree": 0.35, "eta": 0.02,
            "tree_method": "hist", "nthread": 4, "seed": 42 + fi, "verbosity": 0,
        }, dtr, num_boost_round=380)
        return -bst.predict(xgb.DMatrix(Xv))

    run_raw_tree(fs_v4_tree, "xgb_aft_norm_d2", lambda Xt, t, e, Xv, fi: _xgb_aft(Xt, t, e, Xv, fi, "normal", 1.2, 2))
    run_raw_tree(fs_v4_tree, "xgb_aft_logi_d2", lambda Xt, t, e, Xv, fi: _xgb_aft(Xt, t, e, Xv, fi, "logistic", 1.0, 2))

    def _cb_ms_aft(Xt, t, e, Xv, fi):
        y0 = np.column_stack([t, np.where(e == 1, t, -1.0)])
        ts = np.maximum(t - 99.0, 1.0)
        y99 = np.column_stack([ts, np.where(e == 1, ts, -1.0)])
        out = np.zeros(len(Xv))
        cfgs = [("Normal", 0.8, y0), ("Normal", 1.4, y0), ("Logistic", 0.9, y99)]
        for k, (dist, sc, y) in enumerate(cfgs):
            m = CatBoostRegressor(
                loss_function=f"SurvivalAft:dist={dist};scale={sc}",
                iterations=420, learning_rate=0.022, depth=3, l2_leaf_reg=45.0,
                rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
                random_seed=42 + fi * 7 + k, thread_count=4, verbose=0, allow_writing_files=False,
            ).fit(Xt, y)
            out += to_zscore(-m.predict(Xv)) / len(cfgs)
        return out

    run_raw_tree(fs_v4_tree, "cb_aft_ms_v4t", _cb_ms_aft)

    def _cb_cox(Xt, t, e, Xv, fi):
        yc = np.where(e == 1, t, -t)
        m = CatBoostRegressor(
            loss_function="Cox", iterations=420, learning_rate=0.02, depth=3, l2_leaf_reg=40.0,
            rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
            random_seed=142 + fi, thread_count=4, verbose=0, allow_writing_files=False,
        ).fit(Xt, yc)
        return m.predict(Xv)

    run_raw_tree(fs_v4_tree, "cb_cox_v4t", _cb_cox)

    def _lgb_ipcw(Xt, t, e, Xv, fi):
        out = np.zeros(len(Xv))
        for h in (249.0, 399.0, 639.0, 999.0):
            sel = (t >= h) | ((e == 1) & (t < h))
            yh = ((e == 1) & (t < h))[sel].astype(int)
            wh = 1.0 / s2.censor_km(t, e, np.minimum(t[sel], h))
            m = lgb.LGBMClassifier(
                n_estimators=220, learning_rate=0.025, max_depth=2, num_leaves=4,
                min_child_samples=35, subsample=0.75, subsample_freq=1, colsample_bytree=0.35,
                reg_lambda=20.0, reg_alpha=1.0, random_state=42 + fi, n_jobs=4, verbose=-1,
            ).fit(Xt[sel], yh, sample_weight=wh)
            out += m.predict_proba(Xv)[:, 1] / 4.0
        return out

    run_raw_tree(fs_v4_tree, "lgb_ipcw_v4t", _lgb_ipcw)

    out_npz = os.path.join(BASE, "models", "exp15_oofs_4x5.npz")
    np.savez(out_npz, **oofs)
    print(f"\nSaved {len(oofs)} models to {out_npz} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
