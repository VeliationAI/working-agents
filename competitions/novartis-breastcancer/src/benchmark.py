import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore, to_rank01
from models import fit_predict_model

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

t0 = time.time()
feat_tr, main_tr, meta = build_features(DATA_DIR, "train")
feat_te, main_te, _ = build_features(DATA_DIR, "test")
print(f"Built features in {time.time()-t0:.2f}s | train={feat_tr.shape}, test={feat_te.shape}")
for k, v in meta.items():
    print(f"  group {k:15s}: {len(v)} cols")

T = main_tr["PROGRESSDAY"].values.astype(np.float64)
E = main_tr["PROGRESS"].values.astype(np.int32)
proxies = make_domain_proxies(main_tr, feat_tr)
for k, m in proxies.items():
    print(f"  proxy {k:15s}: n={m.sum():4d}, events={E[m].sum():3d}")

# Drop columns that are constant in train
nonconst = [c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1]
nonconst_set = set(nonconst)

# Feature sets to compare
s1_base = [c for c in (meta["core_inv"] + meta["prior_inv"] + meta["long_inv"]) if c in nonconst_set]
# Shared MedDRA with >= 25 non-zero in train
meddra_freq = [c for c in meta["meddra_shared"] if c in nonconst_set and (feat_tr[c].fillna(0) > 0).sum() >= 25]
# Compact shared MedDRA (SOC only, >= 20 non-zero)
meddra_soc = [c for c in meta["meddra_shared"] if c in nonconst_set and ("SOC_" in c) and (feat_tr[c].fillna(0) > 0).sum() >= 20]
s1_plus_soc = s1_base + meddra_soc
s1_plus_med = s1_base + meddra_freq
s2_extra = [c for c in meta["s2_only"] if c in nonconst_set]
s2_full = s1_plus_med + s2_extra

# Curated high-signal compact clinical set (low-p for maximum domain generalization!)
compact_candidates = [
    "age_cap4", "agegroup", "age_young", "is_premeno",
    "is_denovo", "is_recurrent", "stage_init",
    "rec_dfi_decay_2y", "rec_dfi_decay_5y", "rec_dfi_inv", "rec_relapse_lt5y", "rec_relapse_2_5y",
    "metaloc1", "metaloc2", "metaloc3", "metaloc4", "metaloc5", "metaloc6",
    "n_meta_sites", "bone_only", "non_bone_meta", "liver_or_cns", "liver_and_multi", "liver_x_recurrent", "any_cns", "loc",
    "rec_her2", "pr_neg", "er_neg", "double_hr_pos", "pr_neg_x_liver",
    "histgrad", "histgrad_high", "histgrad_low", "histgrad_x_liver",
    "therapy_fulv", "therapy_nsai", "therapy_chemo",
    "ae_any_action", "ae_action_1", "ae_action_2",
    "sae_count_log", "ctc_count_log", "mh_count_log", "cm_count_log", "sae_ctc_ratio",
    # PriorMED / RAD / SUR
    "pm_has", "pm_n_regimens", "pm_n_classes", "pm_ongoing", "pm_prog_disc", "pm_nonprog_disc",
    "pm_bresp_pd", "pm_bresp_pr_pd", "pm_set_neoadj", "pm_set_other",
    "pm_cls_2", "pm_cls_3", "pm_cls_5",
    "pm_tfi_decay_1y", "pm_tfi_decay_2y", "pm_tfi_decay_5y", "pm_tfi_inv",
    "pm_end_lt1y", "pm_end_lt2y", "pm_end_lt5y", "pm_tot_dur_log",
    "pm_last_start_decay_5y", "pm_primary_et_res", "pm_secondary_et_res",
    "pm_cls2_tfi_decay_3y", "pm_cls3_tfi_decay_3y", "pm_cls5_tfi_decay_3y",
    "et_resistant_any", "et_resistant_x_liver",
    "pr_has", "pr_recent_decay_3y", "pr_loc_thorax",
    "ps_has", "ps_recent_decay_5y",
    # Longitudinal
    "ecog_first", "ecog_last", "ecog_max", "ecog_mean", "ecog_delta", "ecog_worsened", "ecog_last_gte1", "ecog_x_liver",
    "sbp_first", "sbp_last", "sbp_mean", "pp_first", "pp_last", "pp_mean", "map_last",
    "hr_last", "pooled_hr_last", "pooled_hr_mean", "pooled_hr_delta", "pooled_shock_last", "shock_last",
    "wt_last", "bmi_last", "wt_pct_delta", "wt_loss_gt3pct", "bmi_low",
    "qs1_s1_mean", "qs1_s2_mean", "qs1_s3_mean", "qs2_s4_mean", "qs2_s5_mean",
    "qol_func_mean", "qol_symp_mean", "qol_comp_risk", "qol_comp_risk_first", "qol_comp_risk_last", "qol_comp_risk_delta",
    "ecg_rr_last", "ecg_qtcf_last", "ecg_qtcf_max", "ecg_qtcf_delta", "ecg_qtcf_gt450",
]
s1_compact = [c for c in compact_candidates if c in nonconst_set]

feat_sets = {
    "s1_compact": s1_compact,
    "s1_base": s1_base,
    "s1_plus_soc": s1_plus_soc,
    "s1_plus_med": s1_plus_med,
    "s2_full": s2_full,
}
for k, v in feat_sets.items():
    print(f"  feat_set {k:14s}: {len(v)} cols")

# Fast benchmark: 3 repeats x 10 folds first
splits = make_repeated_stratified_splits(T, E, n_splits=10, n_repeats=3, seed=42)

def eval_model(model_name, cols):
    rep_oofs = []
    rep_scores = []
    for r, folds in enumerate(splits):
        oof = np.zeros(len(T), dtype=np.float64)
        for tr_idx, va_idx in folds:
            p_va, _ = fit_predict_model(
                model_name,
                feat_tr.iloc[tr_idx],
                feat_tr.iloc[va_idx],
                None,
                T[tr_idx],
                E[tr_idx],
                cols,
                seed=42 + r * 31,
            )
            oof[va_idx] = p_va
        rep_oofs.append(oof)
        rep_scores.append(concordance_index(T, E, oof))
    avg_oof = np.mean([to_zscore(o) for o in rep_oofs], axis=0)
    c_all = concordance_index(T, E, avg_oof)
    c_rct = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg_oof[proxies["rct_elig"]])
    c_nsai = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], avg_oof[proxies["rct_nsai"]])
    c_yng = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], avg_oof[proxies["young_premeno"]])
    c_fulv = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], avg_oof[proxies["fulvestrant"]])
    return avg_oof, float(np.mean(rep_scores)), float(np.std(rep_scores)), c_all, c_rct, c_nsai, c_yng, c_fulv

print("\n=== Step 1: Feature Set Sweep with CoxPH-Ridge & RankNet-Ridge ===")
print(f"{'model':20s} {'fset':13s} {'rep_mean':>8s} {'rep_sd':>7s} {'all':>7s} {'rct':>7s} {'nsai':>7s} {'young':>7s} {'fulv':>7s}")
for fset_name, cols in feat_sets.items():
    for mname in ["cox_ridge_a0.5", "cox_ridge_a2.0", "cox_ridge_a5.0", "cox_ridge_a15.0", "rank_ridge_a0.5", "rank_ridge_a2.0"]:
        _, rm, rs, ca, cr, cn, cy, cf = eval_model(mname, cols)
        print(f"{mname:20s} {fset_name:13s} {rm:8.4f} {rs:7.4f} {ca:7.4f} {cr:7.4f} {cn:7.4f} {cy:7.4f} {cf:7.4f}")

print("\n=== Step 2: Diverse Model Families on s1_compact vs s1_base vs s2_full ===")
oofs = {}
for fset_name in ["s1_compact", "s1_base", "s1_plus_soc", "s2_full"]:
    cols = feat_sets[fset_name]
    for mname in ["km_ridge_a200", "km_ridge_a1000", "borda_ridge_a500", "na_ridge_a500", "xgb_cox", "xgb_aft", "xgb_aft_log", "cb_cox", "cb_aft", "lgb_km", "lgb_borda", "lgb_na", "et_km", "et_borda"]:
        t1 = time.time()
        oof, rm, rs, ca, cr, cn, cy, cf = eval_model(mname, cols)
        oofs[(fset_name, mname)] = oof
        print(f"{mname:16s} {fset_name:13s} {rm:8.4f} {rs:7.4f} {ca:7.4f} {cr:7.4f} {cn:7.4f} {cy:7.4f} {cf:7.4f} ({time.time()-t1:.1f}s)")

# Quick check of equal-weight blend on s1_compact and s2_full
for fset_name in ["s1_compact", "s2_full"]:
    cand = [oofs[(fset_name, m)] for m in ["km_ridge_a1000", "borda_ridge_a500", "xgb_cox", "xgb_aft", "cb_cox", "cb_aft", "lgb_km", "lgb_borda", "et_km"]]
    b = np.mean([to_zscore(x) for x in cand], axis=0)
    ca = concordance_index(T, E, b)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], b[proxies["rct_elig"]])
    print(f"\nEqual-weight tree+ridge blend ({fset_name}): all={ca:.4f}, rct={cr:.4f}")
