import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import build_features, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore
from models import CoxPHRidge, preprocess_fold

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
feat_tr, main_tr, meta = build_features(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].values.astype(np.float64)
E = main_tr["PROGRESS"].values.astype(np.int32)
proxies = make_domain_proxies(main_tr, feat_tr)
nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)
splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=2, seed=42)

def eval_cox(cols, alpha=4.0, scale="std"):
    rep_oofs = []
    for r, folds in enumerate(splits):
        oof = np.zeros(len(T))
        for tr_i, va_i in folds:
            Xtr, Xva, _ = preprocess_fold(feat_tr.iloc[tr_i], feat_tr.iloc[va_i], cols=cols, clip_q=None, scale=scale, seed=42+r)
            oof[va_i] = CoxPHRidge(alpha=alpha, max_iter=120).fit(Xtr, T[tr_i], E[tr_i]).predict(Xva)
        rep_oofs.append(oof)
    avg = np.mean([to_zscore(o) for o in rep_oofs], axis=0)
    return (
        concordance_index(T, E, avg),
        concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], avg[proxies["rct_elig"]]),
        concordance_index(T[proxies["complete"]], E[proxies["complete"]], avg[proxies["complete"]]),
        avg,
    )

# Feature blocks
core_demo = [c for c in ["agegroup","age_cap4","age_sq","age_lt50","age_50_60","age_60_70","age_70_80","age_young","age_old","is_premeno"] if c in nonconst]
core_stage = [c for c in ["stage_init","is_denovo","is_recurrent","stage_init_rec_only","stage_progressed","rec_dfi_decay_1y","rec_dfi_decay_2y","rec_dfi_decay_5y","rec_dfi_decay_10y","rec_dfi_inv","rec_relapse_lt2y","rec_relapse_2_5y","rec_relapse_lt5y","rec_relapse_gte10y"] if c in nonconst]
core_meta = [c for c in ["loc","meta","metaloc1","metaloc2","metaloc3","metaloc4","metaloc5","metaloc6","n_meta_sites","n_meta_gte2","n_meta_gte3","bone_only","non_bone_meta","liver_or_cns","liver_and_multi","liver_and_bone","liver_x_recurrent","visceral_proxy","any_cns"] if c in nonconst]
core_bio = [c for c in ["rec_her2","pr_neg","er_neg","double_hr_pos","pr_neg_x_liver","histgrad","histgrad_high","histgrad_low","histgrad_x_liver"] if c in nonconst]
core_tx = [c for c in ["therapy_fulv","therapy_nsai","therapy_sai","therapy_chemo","ae_any_action","ae_action_1","ae_action_2"] if c in nonconst]
core_cnt = [c for c in ["sae_count_log","sae_any","ctc_count_log","ctc_any","mh_count_log","cm_count_log","sae_ctc_ratio","cm_mh_ratio","cm_minus_mh_log","mh_soc_n_unique","sae_unmapped_any"] if c in nonconst]
prior_et = [c for c in feat_tr.columns if (c.startswith("et_") or c.startswith("prior_ai_")) and c in nonconst]
prior_pm = [c for c in feat_tr.columns if c.startswith("pm_") and c in nonconst]
prior_ch = [c for c in feat_tr.columns if c.startswith("ch_") and c in nonconst]
prior_rs = [c for c in feat_tr.columns if (c.startswith("pr_") or c.startswith("ps_") or c == "prior_multimodal") and c in nonconst]
long_ecog = [c for c in feat_tr.columns if c.startswith("ecog_") and c != "ecog_n_rows" and c != "ecog_last_day" and c in nonconst]
long_vs = [c for c in feat_tr.columns if any(c.startswith(p) for p in ("sbp_","dbp_","pp_","map_","hr_","pooled_","shock_","wt_","bmi_","ht_")) and c in nonconst]
long_qol = [c for c in feat_tr.columns if any(c.startswith(p) for p in ("qs1_","qs2_","qol_")) and c != "qs1_n_rows" and c in nonconst]
long_ecg = [c for c in feat_tr.columns if c.startswith("ecg_") and not any(x in c for x in ("qrs","pr_","n_rows","last_day")) and c in nonconst]

blocks = {
    "demo": core_demo,
    "stage": core_stage,
    "meta": core_meta,
    "bio": core_bio,
    "tx": core_tx,
    "cnt": core_cnt,
    "prior_et": prior_et,
    "prior_pm": prior_pm,
    "prior_ch": prior_ch,
    "prior_rs": prior_rs,
    "ecog": long_ecog,
    "vs": long_vs,
    "qol": long_qol,
    "ecg": long_ecg,
}

# Leave-one-block-out ablation
all_cols = sum(blocks.values(), [])
b_all, b_rct, b_cmp, _ = eval_cox(all_cols, alpha=4.0)
print(f"ALL INV BLOCKS (p={len(all_cols)}): all={b_all:.4f} rct={b_rct:.4f} cmp={b_cmp:.4f}")
for name, bcols in blocks.items():
    sub = [c for c in all_cols if c not in set(bcols)]
    ca, cr, cc, _ = eval_cox(sub, alpha=4.0)
    print(f"  drop {name:10s} (p={len(bcols):2d}): all={ca:.4f} ({ca-b_all:+.4f}) rct={cr:.4f} ({cr-b_rct:+.4f}) cmp={cc:.4f} ({cc-b_cmp:+.4f})")

# Nested alpha sweep on ALL INV BLOCKS & also top-K univariate selection? No, check full alpha curve & top-coef features!
print("\nAlpha sweep on ALL INV BLOCKS:")
for a in [1.0, 2.0, 4.0, 8.0, 15.0, 30.0]:
    ca, cr, cc, _ = eval_cox(all_cols, alpha=a)
    print(f"  alpha={a:4.1f}: all={ca:.4f} rct={cr:.4f} cmp={cc:.4f}")

# Check individual S2/MedDRA additions (strictly evaluated!)
print("\nAdditive test of MedDRA/CMATC/QRS-PR on top of ALL INV BLOCKS:")
for nm, extra in [
    ("MHSOC>=25", [c for c in feat_tr.columns if c.startswith("MHSOC_") and (feat_tr[c]>0).sum()>=25]),
    ("prop_MHSOC>=25", [c for c in feat_tr.columns if c.startswith("prop_MHSOC_") and (feat_tr[c]>0).sum()>=25]),
    ("CTCSOC>=20", [c for c in feat_tr.columns if c.startswith("CTCSOC_") and (feat_tr[c]>0).sum()>=20]),
    ("SAESOC>=15", [c for c in feat_tr.columns if c.startswith("SAESOC_") and (feat_tr[c]>0).sum()>=15]),
    ("CMATC>=20", [c for c in feat_tr.columns if c.startswith("CMATC_") and (feat_tr[c]>0).sum()>=20]),
    ("QRS/PR", [c for c in feat_tr.columns if c.startswith(("ecg_qrs_","ecg_pr_"))]),
    ("sched", [c for c in ["vs_n_rows","ecog_n_rows","ecg_n_rows","qs1_n_rows","has_qs1","has_ecog","has_ecg","vs_last_day","ecog_last_day","ecg_last_day"]]),
]:
    ca, cr, cc, _ = eval_cox(all_cols + extra, alpha=4.0)
    print(f"  +{nm:15s} (+{len(extra):2d}): all={ca:.4f} ({ca-b_all:+.4f}) rct={cr:.4f} ({cr-b_rct:+.4f}) cmp={cc:.4f} ({cc-b_cmp:+.4f})")

# Check top 25 features by |coef| in CoxRidge
Xtr, _, _ = preprocess_fold(feat_tr, feat_tr, cols=all_cols, scale="std")
m = CoxPHRidge(alpha=4.0).fit(Xtr, T, E)
order = np.argsort(-np.abs(m.coef_))
print("\nTop 30 CoxRidge coefficients (standardized):")
for i in order[:30]:
    print(f"  {all_cols[i]:28s}: {m.coef_[i]:+.4f}")
