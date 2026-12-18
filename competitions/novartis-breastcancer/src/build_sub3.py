import json, os, sys
import nbformat

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sub2_py = os.path.join(BASE, "notebooks", "sub2", "novartis_sub2.py")
code = open(sub2_py, "r", encoding="utf-8").read()

# Upgrade 1: 5 repeats x 8 folds = 40 folds (~5.2 min on Kaggle CPU, tighter bagging than 5x5=25!)
code = code.replace("N_SPLITS = 5\nN_REPEATS = 5", "N_SPLITS = 8\nN_REPEATS = 5", 1)
code = code.replace("| Sub 2 (Two-Head Domain-Shift V3 Ensemble)", "| Sub 3 (5x8 Two-Head V3 + Compact Universal Oncology View)", 1)

# Upgrade 2: Add compact 62-col (linear/kernel) and 67-col (tree, +5 VS) universal oncology views
old_fs = '    print(f"Feature sets: nocnt={len(fs_nocnt)}, tnoecg={len(fs_tnoecg)}, qolv3={len(fs_qolv3)}, noecgv3={len(fs_noecgv3)}, ecg={len(ecg_shared)}, vs_exp={len(vs_expert)}", flush=True)'
new_fs = '''    fs_comp_lin = uniq([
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
        "ecog_last", "ecog_max", "ecog_delta", "v3_ecog_ewm60",
        "qol_comp_risk", "qol_comp_risk_last", "qol_comp_risk_delta",
    ])
    fs_comp_tr = uniq(fs_comp_lin + ["sbp_last", "pp_last", "pooled_hr_last", "wt_pct_delta", "bmi_last"])
    print(f"Feature sets: nocnt={len(fs_nocnt)}, tnoecg={len(fs_tnoecg)}, qolv3={len(fs_qolv3)}, comp_lin={len(fs_comp_lin)}, comp_tr={len(fs_comp_tr)}, ecg={len(ecg_shared)}, vs_exp={len(vs_expert)}", flush=True)'''
assert old_fs in code
code = code.replace(old_fs, new_fs, 1)

# Upgrade 3: Add 6 compact-view models to model_names
old_mn = '        "xgb_cox_d2_t", "xgb_cox_d1_t", "et_mart_t",\n    ]'
new_mn = '''        "xgb_cox_d2_t", "xgb_cox_d1_t", "et_mart_t",
        "comp_aft_logi", "comp_aft_t3", "comp_cox", "comp_kaft_p2", "comp_cb_aft", "comp_xgb_cox",
    ]'''
assert old_mn in code
code = code.replace(old_mn, new_mn, 1)

# Upgrade 4: Fit the 6 compact-view models inside each fold
old_etm = '        _record("et_mart_t", r, vi, etm.predict(It_tr), etm.predict(It_va), etm.predict(It_te))'
new_etm = '''        _record("et_mart_t", r, vi, etm.predict(It_tr), etm.predict(It_va), etm.predict(It_te))

        # 8. Compact Universal Oncology View (62 linear/kernel + 67 tree, ultra low domain-shift variance)
        Xc_tr, Xc_va, Xc_te = preprocess_fold(feat_tr.iloc[ti], feat_tr.iloc[vi], feat_te, fs_comp_lin, "std", 0.01)
        for nm, fn in [
            ("comp_aft_logi", lambda X: fit_aft_ridge(X, Tt, Et, "logistic", 0.35, 99.0)),
            ("comp_aft_t3", lambda X: fit_aft_ridge(X, Tt, Et, "t3", 0.35, 99.0)),
            ("comp_cox", lambda X: fit_cox_ridge(X, Tt, Et, 0.85)),
        ]:
            wc = fn(Xc_tr)
            _record(nm, r, vi, Xc_tr @ wc, Xc_va @ wc, Xc_te @ wc)
        Zc_tr, Zc_va, Zc_te = spectral_map(Xc_tr, Xc_va, Xc_te, "poly2", 1.0, 180)
        wc = fit_aft_ridge(Zc_tr, Tt, Et, "logistic", 0.01, 99.0)
        _record("comp_kaft_p2", r, vi, Zc_tr @ wc, Zc_va @ wc, Zc_te @ wc)

        Rc_tr = feat_tr.iloc[ti][fs_comp_tr].to_numpy(float)
        Rc_va = feat_tr.iloc[vi][fs_comp_tr].to_numpy(float)
        Rc_te = feat_te[fs_comp_tr].to_numpy(float)
        cbc = CatBoostRegressor(
            loss_function="SurvivalAft:dist=Normal;scale=1.0",
            iterations=420, learning_rate=0.022, depth=3, l2_leaf_reg=35.0,
            rsm=0.45, subsample=0.75, bootstrap_type="Bernoulli",
            random_seed=SEED + fi + 500, thread_count=4, verbose=0, allow_writing_files=False,
        ).fit(Rc_tr, y_aft0)
        _record("comp_cb_aft", r, vi, -cbc.predict(Rc_tr), -cbc.predict(Rc_va), -cbc.predict(Rc_te))
        dtr_c = xgb.DMatrix(Rc_tr, label=y_cox)
        bst_c = xgb.train({
            "objective": "survival:cox", "max_depth": 2, "min_child_weight": 12,
            "lambda": 12.0, "alpha": 0.5, "subsample": 0.75, "colsample_bytree": 0.40,
            "eta": 0.02, "tree_method": "hist", "nthread": 4, "seed": SEED + fi + 500, "verbosity": 0,
        }, dtr_c, num_boost_round=320)
        _record("comp_xgb_cox", r, vi, bst_c.predict(dtr_c), bst_c.predict(xgb.DMatrix(Rc_va)), bst_c.predict(xgb.DMatrix(Rc_te)))'''
assert old_etm in code
code = code.replace(old_etm, new_etm, 1)

# Upgrade 5: Preset weight selection via CLI arg
preset = sys.argv[1] if len(sys.argv) > 1 else "lin_peak"
print(f"Building Sub 3 with preset: {preset}")

start_w = code.index("    # Two-Head Domain-Shift Weights")
end_w = code.index("    w_reg = {k: v / sum(w_reg.values())")

if preset == "lin_peak":
    # Peak CV (~0.663): Registry 74% lin/kern/comp + 14% best trees + 12% ECG/VS; Trial 68% trial-safe/compact lin/kern + 20% best trees + 12% ECG/VS
    w_block = '''    # Two-Head Weights (preset: lin_peak — peak CV + compact view + ECG/VS experts)
    w_reg = {
        "aft_logi_qolv3": 0.12, "aft_logi_nocnt": 0.08, "aft_logi_nocnt_rg": 0.04,
        "aft_t3_nocnt": 0.05, "aft_norm_nocnt": 0.02, "aft_rct_w": 0.06,
        "cox_nocnt": 0.02, "rank_nocnt": 0.03, "ipcw_lr_nocnt": 0.02,
        "kaft_p2_qolv3": 0.10, "kaft_p2_nocnt": 0.04, "kaft_p2_nocnt_rg": 0.02,
        "kaft_rbf_nocnt_s0": 0.02, "kcox_p2_nocnt": 0.02,
        "comp_aft_logi": 0.04, "comp_aft_t3": 0.03, "comp_kaft_p2": 0.03,
        "cb_aft_norm_t": 0.04, "cb_aft_norm_r": 0.02, "dthaz_cb_t": 0.03, "ipcw_cb_t": 0.02,
        "comp_cb_aft": 0.015, "comp_xgb_cox": 0.015,
        "exp_ecg_a50": 0.07, "exp_vs_a80": 0.05,
    }
    w_trial = {
        "aft_logi_nocnt": 0.09, "aft_logi_qolv3": 0.05, "aft_logi_nocnt_rg": 0.04,
        "aft_t3_nocnt": 0.05, "aft_rct_w": 0.08, "cox_nocnt": 0.03, "rank_nocnt": 0.03, "ipcw_lr_nocnt": 0.02,
        "kaft_p2_nocnt": 0.06, "kaft_p2_qolv3": 0.03, "kaft_rbf_nocnt_s0": 0.03, "kcox_p2_nocnt": 0.02,
        "comp_aft_logi": 0.05, "comp_aft_t3": 0.04, "comp_cox": 0.02, "comp_kaft_p2": 0.04,
        "cb_aft_norm_t": 0.06, "comp_cb_aft": 0.04, "dthaz_cb_t": 0.04,
        "ipcw_cb_t": 0.03, "comp_xgb_cox": 0.03,
        "exp_ecg_a50": 0.07, "exp_vs_a80": 0.05,
    }
'''
elif preset == "tree_strong":
    # If Sub 2 jumped to 0.71+ from trees: push bounded trees + compact view even further on STUDYTYPE=1
    w_block = '''    # Two-Head Weights (preset: tree_strong — max domain-shift robustness on STUDYTYPE=1 + compact view)
    w_reg = {
        "aft_logi_qolv3": 0.09, "aft_logi_nocnt": 0.06, "aft_t3_nocnt": 0.04,
        "aft_rct_w": 0.04, "cox_nocnt": 0.02, "rank_nocnt": 0.02, "ipcw_lr_nocnt": 0.03,
        "kaft_p2_qolv3": 0.08, "kaft_p2_nocnt": 0.03, "kaft_rbf_nocnt_s0": 0.02,
        "comp_aft_logi": 0.04, "comp_aft_t3": 0.03, "comp_kaft_p2": 0.04,
        "cb_aft_norm_t": 0.07, "cb_aft_norm_r": 0.05, "comp_cb_aft": 0.05, "cb_aft_logi_t": 0.03,
        "ipcw_cb_t": 0.05, "dthaz_cb_t": 0.04, "comp_xgb_cox": 0.03, "xgb_cox_d2_t": 0.02, "ipcw_et_t": 0.01,
        "exp_ecg_a50": 0.06, "exp_vs_a80": 0.05,
    }
    w_trial = {
        "aft_logi_nocnt": 0.06, "aft_t3_nocnt": 0.03, "aft_rct_w": 0.06,
        "cox_nocnt": 0.03, "rank_nocnt": 0.03, "ipcw_lr_nocnt": 0.03,
        "comp_aft_logi": 0.05, "comp_aft_t3": 0.04, "comp_cox": 0.02,
        "cb_aft_norm_t": 0.11, "comp_cb_aft": 0.09, "cb_aft_logi_t": 0.04,
        "ipcw_cb_t": 0.09, "dthaz_cb_t": 0.07, "comp_xgb_cox": 0.06, "xgb_cox_d2_t": 0.04,
        "ipcw_et_t": 0.03, "et_mart_t": 0.02,
        "exp_ecg_a50": 0.06, "exp_vs_a80": 0.04,
    }
'''
else:
    raise ValueError(preset)

code = code[:start_w] + w_block + code[end_w:]

# Also use hybrid rank_z (0.5*rank01 + 0.5*(clipped_z/3 + 0.5)) within each STUDYTYPE stratum (n>=15)
old_blend = '''        if mk.sum() >= 15:
            for nm, w in wd.items():
                acc += w * to_rank01(test_acc[nm][mk])'''
new_blend = '''        if mk.sum() >= 15:
            for nm, w in wd.items():
                v_s = test_acc[nm][mk]
                rz = 0.5 * to_rank01(v_s) + 0.5 * (np.clip(to_zscore(v_s), -3.5, 3.5) / 3.0 + 0.5)
                acc += w * rz'''
assert old_blend in code
code = code.replace(old_blend, new_blend, 1)

sub3_dir = os.path.join(BASE, "notebooks", "sub3")
os.makedirs(sub3_dir, exist_ok=True)
sub3_py = os.path.join(sub3_dir, "novartis_sub3.py")
with open(sub3_py, "w", encoding="utf-8", newline="\n") as f:
    f.write(code)

nb_dir = os.path.join(BASE, "notebooks", "sub3_nb")
os.makedirs(nb_dir, exist_ok=True)
nb = nbformat.v4.new_notebook(
    cells=[
        nbformat.v4.new_markdown_cell(f"# Novartis Breast Cancer — Sub 3 ({preset})\n40-fold (5x8) Stratified CV bagging across 33 survival models incl. Compact 62/67-feature universal oncology view + orthogonal ECG/VS experts + Two-Head domain-shift rank blend."),
        nbformat.v4.new_code_cell(code),
    ],
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
)
nbformat.write(nb, os.path.join(nb_dir, "novartis_sub3.ipynb"))
meta = {
    "id": "akhilchintu987/novartis-bc-v3-twohead-compact-ensemble",
    "title": "novartis-bc-v3-twohead-compact-ensemble",
    "code_file": "novartis_sub3.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "false",
    "enable_tpu": "false",
    "enable_internet": "false",
    "dataset_sources": [],
    "competition_sources": ["novartis-breastcancer"],
    "kernel_sources": [],
    "model_sources": [],
}
with open(os.path.join(nb_dir, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(meta, f, indent=2)
print(f"Wrote {sub3_py} ({len(code.splitlines())} lines) + packed sub3_nb!")
