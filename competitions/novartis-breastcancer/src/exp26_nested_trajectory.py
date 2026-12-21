"""Exp 26: leak-free checks of the five Sub 7 trajectory features.

The five features were chosen on the full training set in Exp 22. This script
re-evaluates them without using validation labels for selection:

1. Multi-seed 5-fold AFT CV on seeds that were not used for selection.
2. Nested 5-fold CV: each outer training fold keeps a trajectory feature only
   if it improves inner 3-fold concordance on that training fold.
3. Pre-specified unused V4 clinical columns, added without looking at outer
   validation labels.

All preprocessing is fit on the training portion of each fold.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))

import novartis_sub2 as s2
from exp22_eda_fe_test import build_exp22_candidates, prep_v5
from features import build_features as bf_full, make_domain_proxies
from features_v4 import add_v4_features
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore

DATA_DIR = os.path.join(BASE, "data")
GREEDY = [
    "e22_ecg_rr_delta_late_bsl",
    "e22_vs_pp_mean",
    "e22_qs_score1_late",
    "e22_ecg_hr_delta_late_bsl",
    "e22_ecg_qtcf_delta_late_bsl",
]
HC = ["e22_vs_pp_mean", "e22_qs_score1_late"]
UNUSED_V4 = [
    "v4_liver_x_young",
    "v4_log_dfi",
    "v4_pm_nclass",
    "v4_ecg_qtcf_mean_dd",
    "v4_ecg_hr_mean_clean",
]


def fs_v5_n(feat_tr):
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
        "therapy_fulv", "therapy_nsai", "therapy_sai", "therapy_chemo", "ae_action_1", "ae_action_2",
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
    qol_d = uniq(["qol_comp_risk", "qol_comp_risk_first", "qol_comp_risk_last", "qol_comp_risk_delta", "qol_func_mean", "qol_symp_mean"])
    v3_clin = uniq([
        "v3_last_et_cls1", "v3_last_et_cls2", "v3_last_et_cls3", "v3_last_et_cls4",
        "v3_last_et_dur_log", "v3_last_et_prog", "v3_et_span_log", "v3_ch_before_et",
        "v3_pr_ln", "v3_pr_breast", "v3_pr_palliative", "v3_ecog_ewm60", "v3_ecog_max_d30",
    ])
    gems_5 = ["v4_wt_ontx_pct", "v4_grade_x_pr_neg", "v4_wt_slope30", "v4_ecg_rr_mean_dd", "v4_et_cls4_decay_3y"]
    return uniq(strong_core_nocnt + prior_lean + ecog_clean + qol_d + v3_clin + gems_5)


def oof_aft(df, cols, T, E, splits, alpha=0.6):
    n_repeats = len(splits)
    reps = np.zeros((n_repeats, len(T)))
    for r, folds in enumerate(splits):
        for ti, vi in folds:
            Xtr, Xva = prep_v5(df.iloc[ti], df.iloc[vi], cols, "std", 0.01, 8.0)
            reps[r, vi] = Xva @ s2.fit_aft_ridge(Xtr, T[ti], E[ti], "logistic", alpha, 99.0)
    bag = np.mean([to_zscore(reps[r]) for r in range(n_repeats)], axis=0)
    fold_scores = []
    for r, folds in enumerate(splits):
        for _, vi in folds:
            fold_scores.append(concordance_index(T[vi], E[vi], reps[r, vi]))
    return bag, float(np.mean(fold_scores)), float(concordance_index(T, E, bag))


def inner_gain(df, base_cols, extra, T, E, idx, seed):
    sub = df.iloc[idx].reset_index(drop=True)
    Ts, Es = T[idx], E[idx]
    splits = make_repeated_stratified_splits(Ts, Es, n_splits=3, n_repeats=1, seed=seed)
    _, _, base = oof_aft(sub, base_cols, Ts, Es, splits)
    _, _, plus = oof_aft(sub, base_cols + extra, Ts, Es, splits)
    return plus - base


def main():
    t0 = time.time()
    print("=== Exp 26: leak-free trajectory checks ===", flush=True)
    feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
    feat_tr = s2.add_v3_features(feat_tr, main_tr, DATA_DIR, "train")
    feat_tr = add_v4_features(feat_tr, main_tr, DATA_DIR, "train")
    feat_tr.index = main_tr["USUBJID"].astype(str).values
    feat_full, _, _ = bf_full(DATA_DIR, "train")
    cand_df, _ = build_exp22_candidates(feat_tr, main_tr, DATA_DIR, "train")
    all_df = pd.concat([feat_tr, cand_df], axis=1)
    T = main_tr["PROGRESSDAY"].to_numpy(float)
    E = main_tr["PROGRESS"].to_numpy(int)
    proxies = make_domain_proxies(main_tr, feat_full)
    base_cols = fs_v5_n(feat_tr)
    print(f"n={len(T)} events={int(E.sum())} base_cols={len(base_cols)}", flush=True)

    print("\n--- Multi-seed 5-fold AFT (seeds unused in Exp 22 selection) ---", flush=True)
    for seed in (7, 99, 2026):
        splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=1, seed=seed)
        rows = []
        for name, cols in (
            ("base", base_cols),
            ("greedy5", base_cols + GREEDY),
            ("hc2", base_cols + HC),
        ):
            bag, mean_fold, bag_c = oof_aft(all_df, cols, T, E, splits)
            rows.append((name, mean_fold, bag_c, concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], bag[proxies["rct_elig"]])))
        print(f"seed={seed}", flush=True)
        base_bag = rows[0][2]
        for name, mean_fold, bag_c, rct in rows:
            print(f"  {name:8s} mean_fold={mean_fold:.4f} bag={bag_c:.4f} d_bag={bag_c - base_bag:+.4f} rct={rct:.4f}", flush=True)

    print("\n--- Nested 5-fold: keep a greedy feature only if inner train CV improves ---", flush=True)
    outer = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=1, seed=2026)[0]
    nested_pred = np.zeros(len(T))
    base_pred = np.zeros(len(T))
    fixed_pred = np.zeros(len(T))
    kept_log = []
    for fi, (ti, vi) in enumerate(outer):
        kept = []
        current = list(base_cols)
        for col in GREEDY:
            gain = inner_gain(all_df, current, [col], T, E, ti, seed=2026 + fi)
            print(f"  fold {fi+1} {col}: inner_gain={gain:+.4f}", flush=True)
            if gain > 0:
                kept.append(col)
                current = current + [col]
        kept_log.append(kept)
        Xtr, Xva = prep_v5(all_df.iloc[ti], all_df.iloc[vi], base_cols, "std", 0.01, 8.0)
        base_pred[vi] = Xva @ s2.fit_aft_ridge(Xtr, T[ti], E[ti], "logistic", 0.6, 99.0)
        Xtr, Xva = prep_v5(all_df.iloc[ti], all_df.iloc[vi], base_cols + GREEDY, "std", 0.01, 8.0)
        fixed_pred[vi] = Xva @ s2.fit_aft_ridge(Xtr, T[ti], E[ti], "logistic", 0.6, 99.0)
        Xtr, Xva = prep_v5(all_df.iloc[ti], all_df.iloc[vi], base_cols + kept, "std", 0.01, 8.0)
        nested_pred[vi] = Xva @ s2.fit_aft_ridge(Xtr, T[ti], E[ti], "logistic", 0.6, 99.0)
        print(f"  fold {fi+1} kept={kept}", flush=True)
    print(
        f"NESTED seed=2026 | base={concordance_index(T,E,base_pred):.4f} "
        f"fixed5={concordance_index(T,E,fixed_pred):.4f} nested={concordance_index(T,E,nested_pred):.4f}",
        flush=True,
    )
    print("kept_by_fold:", kept_log, flush=True)

    print("\n--- Pre-specified unused V4 columns on seed=2026 5-fold ---", flush=True)
    splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=1, seed=2026)
    present = [c for c in UNUSED_V4 if c in all_df.columns and all_df[c].nunique(dropna=True) > 1]
    print("present unused V4:", present, flush=True)
    _, _, base_bag = oof_aft(all_df, base_cols, T, E, splits)
    _, _, g5_bag = oof_aft(all_df, base_cols + GREEDY, T, E, splits)
    print(f"  base bag={base_bag:.4f} greedy5 bag={g5_bag:.4f}", flush=True)
    for col in present:
        _, _, bag = oof_aft(all_df, base_cols + GREEDY + [col], T, E, splits)
        print(f"  greedy5+{col}: bag={bag:.4f} d={bag - g5_bag:+.4f}", flush=True)
    if present:
        _, _, bag = oof_aft(all_df, base_cols + GREEDY + present, T, E, splits)
        print(f"  greedy5+all_unused_v4: bag={bag:.4f} d={bag - g5_bag:+.4f}", flush=True)

    print(f"\nDone in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
