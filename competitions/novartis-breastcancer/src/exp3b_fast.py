import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore
from models import fit_predict_model, preprocess_fold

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
ecg_d = uniq(["ecg_rr_last", "ecg_qtcf_last", "ecg_qtcf_max", "ecg_qtcf_delta"])

fs_lean = uniq(strong_core + prior_lean + ecog_clean + vs_d + qol_d + ecg_d)
fs_lean_novs = uniq(strong_core + prior_lean + ecog_clean + qol_d + ecg_d)
fs_lean_noecg = uniq(strong_core + prior_lean + ecog_clean + vs_d + qol_d)

# 2 repeats x 10 folds = 20 folds (super fast, ~3-10s/model)
splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=2, seed=42)
OOF_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "exp3b_oofs.npz")
oofs = dict(np.load(OOF_PATH)) if os.path.exists(OOF_PATH) else {}

def run(label, spec, cols):
    t0 = time.time()
    rep_oofs = []
    for r, folds in enumerate(splits):
        oof = np.zeros(len(T))
        for tr_i, va_i in folds:
            p, _ = fit_predict_model(spec, feat_tr.iloc[tr_i], feat_tr.iloc[va_i], None, T[tr_i], E[tr_i], cols, seed=42+r*37)
            oof[va_i] = p
        rep_oofs.append(oof)
    avg = np.mean([to_zscore(o) for o in rep_oofs], axis=0)
    ca = concordance_index(T, E, avg)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg[proxies["rct_elig"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg[proxies["complete"]])
    cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], avg[proxies["rct_nsai"]])
    cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], avg[proxies["young_premeno"]])
    cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], avg[proxies["fulvestrant"]])
    print(f"{label:28s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} | {time.time()-t0:4.1f}s", flush=True)
    oofs[label] = avg
    return avg

mode = sys.argv[1] if len(sys.argv) > 1 else "part1"

if mode == "part1":
    exps = [
        ("cox_lean_a0.5", {"type": "cox_ridge", "alpha": 0.5, "clip_q": 0.01}, fs_lean),
        ("cox_lean_a1.0", {"type": "cox_ridge", "alpha": 1.0, "clip_q": 0.01}, fs_lean),
        ("cox_lean_a2.0", {"type": "cox_ridge", "alpha": 2.0, "clip_q": 0.01}, fs_lean),
        ("cox_novs_a1.0", {"type": "cox_ridge", "alpha": 1.0, "clip_q": 0.01}, fs_lean_novs),
        ("cox_noecg_a1.0", {"type": "cox_ridge", "alpha": 1.0, "clip_q": 0.01}, fs_lean_noecg),
        ("rank_lean_a0.4", {"type": "rank_ridge", "alpha": 0.4, "clip_q": 0.01}, fs_lean),
        ("rank_lean_a0.8", {"type": "rank_ridge", "alpha": 0.8, "clip_q": 0.01}, fs_lean),
        ("rank_novs_a0.6", {"type": "rank_ridge", "alpha": 0.6, "clip_q": 0.01}, fs_lean_novs),
        ("rank_noecg_a0.6", {"type": "rank_ridge", "alpha": 0.6, "clip_q": 0.01}, fs_lean_noecg),
        ("dt_lean_C0.008", {"type": "dt_logreg", "n_bins": 8, "C": 0.008}, fs_lean),
        ("km_ridge_a500", {"type": "ridge", "target": "km", "alpha": 500.0}, fs_lean),
        ("borda_ridge_a500", {"type": "ridge", "target": "borda", "alpha": 500.0}, fs_lean),
        ("krr_borda_g05_a5", {"type": "krr", "target": "borda", "kernel": "rbf", "alpha": 5.0, "gamma": 0.5/len(fs_lean)}, fs_lean),
        ("krr_borda_g02_a3", {"type": "krr", "target": "borda", "kernel": "rbf", "alpha": 3.0, "gamma": 0.2/len(fs_lean)}, fs_lean),
        ("krr_km_g05_a5", {"type": "krr", "target": "km", "kernel": "rbf", "alpha": 5.0, "gamma": 0.5/len(fs_lean)}, fs_lean),
        ("krr_lap_borda_a3", {"type": "krr", "target": "borda", "kernel": "laplacian", "alpha": 3.0, "gamma": 0.5/len(fs_lean)}, fs_lean),
        ("krr_poly2_borda", {"type": "krr", "target": "borda", "kernel": "poly", "degree": 2, "alpha": 50.0, "gamma": 1.0/len(fs_lean)}, fs_lean),
        ("svr_borda_C0.08", {"type": "svr", "target": "borda", "C": 0.08, "eps": 0.05}, fs_lean),
        ("svr_km_C0.08", {"type": "svr", "target": "km", "C": 0.08, "eps": 0.05}, fs_lean),
    ]
    for nm, sp, cols in exps:
        run(nm, sp, cols)

elif mode == "part2":
    exps = [
        ("et_mart_lean", {"type": "et", "target": "mart", "n_estimators": 200, "leaf": 12, "mf": 0.25}, fs_lean),
        ("et_km_lean", {"type": "et", "target": "km", "n_estimators": 200, "leaf": 12, "mf": 0.25}, fs_lean),
        ("et_borda_lean", {"type": "et", "target": "borda", "n_estimators": 200, "leaf": 12, "mf": 0.25}, fs_lean),
        ("lgb_km_lean", {"type": "lgb", "target": "km", "rounds": 250, "lr": 0.012, "l2": 40, "mcs": 50, "colsample": 0.3}, fs_lean),
        ("lgb_borda_lean", {"type": "lgb", "target": "borda", "rounds": 250, "lr": 0.012, "l2": 40, "mcs": 50, "colsample": 0.3}, fs_lean),
        ("xgb_cox_d2_reg", {"type": "xgb_cox", "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.3}, fs_lean),
        ("xgb_cox_d1_reg", {"type": "xgb_cox", "rounds": 400, "lr": 0.01, "depth": 1, "mcw": 25, "l2": 40, "colsample": 0.3}, fs_lean),
        ("xgb_aft_T", {"type": "xgb_aft", "dist": "normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.3}, fs_lean),
        ("xgb_aft_T99", {"type": "xgb_aft", "dist": "normal", "aft_scale": 1.4, "shift": 99.0, "rounds": 250, "lr": 0.01, "depth": 2, "mcw": 25, "l2": 40, "colsample": 0.3}, fs_lean),
    ]
    for nm, sp, cols in exps:
        run(nm, sp, cols)

elif mode == "part3":
    exps = [
        ("cb_aft_T_d3", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 400, "lr": 0.02, "depth": 3, "l2": 30, "rsm": 0.35}, fs_lean),
        ("cb_aft_T99_d3", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.4, "shift": 99.0, "rounds": 400, "lr": 0.02, "depth": 3, "l2": 30, "rsm": 0.35}, fs_lean),
        ("cb_aft_T_d2", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 450, "lr": 0.02, "depth": 2, "l2": 30, "rsm": 0.35}, fs_lean),
        ("cb_aft_T_d3_l50", {"type": "cb_aft", "dist": "Normal", "aft_scale": 1.2, "shift": 0.0, "rounds": 450, "lr": 0.02, "depth": 3, "l2": 50, "rsm": 0.30}, fs_lean),
        ("cb_aft_log_T99", {"type": "cb_aft", "dist": "Logistic", "aft_scale": 1.0, "shift": 99.0, "rounds": 400, "lr": 0.02, "depth": 3, "l2": 30, "rsm": 0.35}, fs_lean),
        ("cb_cox_d2_reg", {"type": "cb_cox", "rounds": 300, "lr": 0.015, "depth": 2, "l2": 50, "rsm": 0.30}, fs_lean),
    ]
    for nm, sp, cols in exps:
        run(nm, sp, cols)

elif mode == "mlp":
    from nn_model import fit_predict_surv_mlp
    for nm, kw, cols in [
        ("mlp_cox_rank_h64", dict(hidden=64, dropout=0.45, lr=2e-3, wd=0.10, epochs=100, w_cox=0.6, w_rank=0.4, n_seeds=2), fs_lean),
        ("mlp_rank_h48", dict(hidden=48, dropout=0.50, lr=2e-3, wd=0.12, epochs=100, w_cox=0.0, w_rank=1.0, n_seeds=2), fs_lean),
        ("mlp_cox_h48", dict(hidden=48, dropout=0.50, lr=2e-3, wd=0.12, epochs=100, w_cox=1.0, w_rank=0.0, n_seeds=2), fs_lean),
    ]:
        t0 = time.time()
        rep_oofs = []
        for r, folds in enumerate(splits):
            oof = np.zeros(len(T))
            for tr_i, va_i in folds:
                Xtr, Xva, _ = preprocess_fold(feat_tr.iloc[tr_i], feat_tr.iloc[va_i], cols=cols, scale="std", seed=42+r)
                p, _ = fit_predict_surv_mlp(Xtr, T[tr_i], E[tr_i], Xva, seed=42+r*97, **kw)
                oof[va_i] = p
            rep_oofs.append(oof)
        avg = np.mean([to_zscore(o) for o in rep_oofs], axis=0)
        ca = concordance_index(T, E, avg)
        cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg[proxies["rct_elig"]])
        cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg[proxies["complete"]])
        cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], avg[proxies["rct_nsai"]])
        cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], avg[proxies["young_premeno"]])
        cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], avg[proxies["fulvestrant"]])
        print(f"{nm:28s} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} | {time.time()-t0:4.1f}s", flush=True)
        oofs[nm] = avg

np.savez(OOF_PATH, **oofs)
print(f"Saved {len(oofs)} OOFs to {OOF_PATH}", flush=True)
