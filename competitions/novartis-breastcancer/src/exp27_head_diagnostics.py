"""Diagnose Sub 7 heads after the 0.69 public score.

Uses existing OOF files only. No retraining and no test labels.
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))

from exp22_eda_fe_test import build_exp22_candidates
from features import build_features, make_domain_proxies
from features_v4 import add_v4_features
from metrics import concordance_index
import novartis_sub2 as s2

W_REG = {
    "kaft_p2_r_rg": 0.14, "kaft_p2_r": 0.08, "kaft_p2_r_a0.01": 0.06, "kaft_p2_n": 0.1,
    "kaft_p2_n_cmpw": 0.08, "kaft_p2_n_rg": 0.06, "kaft_rbf_r": 0.04, "kcox_p2_n": 0.06,
    "kcox_p2_r": 0.04, "krank_p2_g0_n": 0.05, "krank_p2_g35_r_rg": 0.05, "aft_n_cmpw": 0.06,
    "aft_n_logi_a0.8": 0.05, "aft_n_t3_a0.6": 0.05, "aft_r_logi_a0.5": 0.04, "spline_aft_n": 0.04,
    "aft_enet_n": 0.03, "comp_kaft_p2": 0.05, "comp_aft_t3": 0.04, "exp_ecg_v4_a50": 0.05,
}
W_TRIAL = {
    "dthaz_cb_t": 0.11, "cb_aft_norm_t": 0.11, "ipcw_cb_t": 0.09, "comp_cb_aft": 0.07,
    "comp_xgb_cox": 0.05, "comp_xgb_aft": 0.04, "lgb_ipcw_t": 0.03, "aft_n_logi_a1.4": 0.08,
    "aft_n_logi_a2.5": 0.06, "cox_n_a2.0": 0.05, "kaft_p2_n_cmpw": 0.06, "kaft_p2_n_heavy": 0.05,
    "kcox_p2_n": 0.04, "comp_kaft_p2": 0.05, "comp_aft_t3": 0.04, "aft_enet_n": 0.03,
    "exp_ecg_v4_a50": 0.04,
}
W_SUB6 = {
    "aft_n_logi_a1.4": 0.12, "aft_n_logi_a2.5": 0.09, "cox_n_a2.0": 0.07, "aft_n_cmpw": 0.07,
    "aft_enet_n": 0.06, "spline_aft_n": 0.05, "kaft_p2_n_heavy": 0.08, "kaft_p2_n_cmpw": 0.07,
    "kcox_p2_n": 0.06, "krank_p2_g0_n": 0.04, "comp_kaft_p2": 0.07, "comp_aft_t3": 0.05,
    "cb_aft_norm_t": 0.06, "dthaz_cb_t": 0.04, "ipcw_cb_t": 0.04, "exp_ecg_v4_a50": 0.04,
}
TREE_TOKENS = ("cb", "xgb", "lgb", "dthaz", "ipcw")


def rankz(oof, weights, n):
    keys = [k for k in weights if k in oof]
    w = np.array([weights[k] for k in keys], dtype=float)
    w = w / w.sum()
    acc = np.zeros(n)
    for wi, key in zip(w, keys):
        ranks = pd.Series(oof[key]).rank(method="average").to_numpy()
        z = (oof[key] - np.mean(oof[key])) / (np.std(oof[key]) + 1e-8)
        acc += wi * (0.5 * ranks / n + 0.5 * z)
    return acc


def report(name, T, E, pred, masks):
    bits = [f"{name:24s} all={concordance_index(T, E, pred):.4f}"]
    for label, mask in masks.items():
        bits.append(f"{label}={concordance_index(T[mask], E[mask], pred[mask]):.4f}")
    print(" ".join(bits), flush=True)


def main():
    data_dir = os.path.join(BASE, "data")
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    T = train["PROGRESSDAY"].to_numpy(float)
    E = train["PROGRESS"].to_numpy(int)
    feat, _, _ = build_features(data_dir, "train")
    feat_tr, main_tr = s2.build_features(data_dir, "train")
    feat_tr = s2.add_v3_features(feat_tr, main_tr, data_dir, "train")
    feat_tr = add_v4_features(feat_tr, main_tr, data_dir, "train")
    feat_tr.index = main_tr["USUBJID"].astype(str).values
    proxies = make_domain_proxies(main_tr, feat)
    cand, _ = build_exp22_candidates(feat_tr, main_tr, data_dir, "train")
    obs = np.isfinite(cand["e22_ecg_rr_delta_late_bsl"].to_numpy(float)) | np.isfinite(
        cand["e22_ecg_hr_delta_late_bsl"].to_numpy(float)
    )
    masks = {
        "rct": proxies["rct_elig"],
        "obs": obs,
        "miss": ~obs,
        "yng": proxies["young_premeno"],
    }
    print(f"ECG delta observed {int(obs.sum())} / {len(obs)}", flush=True)
    lin = {k: v for k, v in W_TRIAL.items() if not any(tok in k for tok in TREE_TOKENS)}

    for tag in ("base", "greedy", "hc", "greedy_obs"):
        path = os.path.join(BASE, "models", "exp23", f"oof_{tag}.npz")
        z = np.load(path)
        oof = {k: z[k] for k in z.files}
        print(f"==== {tag} ====", flush=True)
        report(f"{tag} REG", T, E, rankz(oof, W_REG, len(T)), masks)
        report(f"{tag} TRIAL", T, E, rankz(oof, W_TRIAL, len(T)), masks)
        report(f"{tag} SUB6T", T, E, rankz(oof, W_SUB6, len(T)), masks)
        report(f"{tag} LIN", T, E, rankz(oof, lin, len(T)), masks)


if __name__ == "__main__":
    main()
