"""Score a linear trial head on the Sub 7 5x6 OOF predictions."""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "src"))
from metrics import concordance_index

W_REG = {
    "kaft_p2_r_rg": 0.14, "kaft_p2_r": 0.08, "kaft_p2_r_a0.01": 0.06, "kaft_p2_n": 0.1,
    "kaft_p2_n_cmpw": 0.08, "kaft_p2_n_rg": 0.06, "kaft_rbf_r": 0.04, "kcox_p2_n": 0.06,
    "kcox_p2_r": 0.04, "krank_p2_g0_n": 0.05, "krank_p2_g35_r_rg": 0.05, "aft_n_cmpw": 0.06,
    "aft_n_logi_a0.8": 0.05, "aft_n_t3_a0.6": 0.05, "aft_r_logi_a0.5": 0.04, "spline_aft_n": 0.04,
    "aft_enet_n": 0.03, "comp_kaft_p2": 0.05, "comp_aft_t3": 0.04, "exp_ecg_v4_a50": 0.05,
}
W_TRIAL_TREES = {
    "dthaz_cb_t": 0.11, "cb_aft_norm_t": 0.11, "ipcw_cb_t": 0.09, "comp_cb_aft": 0.07,
    "comp_xgb_cox": 0.05, "comp_xgb_aft": 0.04, "lgb_ipcw_t": 0.03, "aft_n_logi_a1.4": 0.08,
    "aft_n_logi_a2.5": 0.06, "cox_n_a2.0": 0.05, "kaft_p2_n_cmpw": 0.06, "kaft_p2_n_heavy": 0.05,
    "kcox_p2_n": 0.04, "comp_kaft_p2": 0.05, "comp_aft_t3": 0.04, "aft_enet_n": 0.03,
    "exp_ecg_v4_a50": 0.04,
}
W_TRIAL_LIN = {
    "kaft_p2_n": 0.12, "kaft_p2_n_cmpw": 0.10, "kaft_p2_n_heavy": 0.08, "kaft_p2_n_rg": 0.06,
    "kcox_p2_n": 0.08, "kcox_p2_r": 0.04, "krank_p2_g0_n": 0.06, "krank_p2_g35_r_rg": 0.05,
    "aft_n_cmpw": 0.07, "aft_n_logi_a1.4": 0.08, "aft_n_logi_a2.5": 0.06, "aft_n_logi_a0.8": 0.05,
    "cox_n_a2.0": 0.06, "spline_aft_n": 0.04, "aft_enet_n": 0.04, "comp_kaft_p2": 0.05,
    "comp_aft_t3": 0.04, "exp_ecg_v4_a50": 0.04,
}


def rank_z_blend(oof, weights):
    keys = [k for k in weights if k in oof]
    w = np.array([weights[k] for k in keys], dtype=float)
    w /= w.sum()
    n = len(next(iter(oof.values())))
    acc = np.zeros(n)
    for wi, key in zip(w, keys):
        ranks = pd.Series(oof[key]).rank(method="average").to_numpy()
        z = (oof[key] - np.mean(oof[key])) / (np.std(oof[key]) + 1e-8)
        acc += wi * (0.5 * ranks / n + 0.5 * z)
    return acc


def main():
    train = pd.read_csv(os.path.join(BASE, "data", "train.csv"))
    T = train["PROGRESSDAY"].to_numpy(float)
    E = train["PROGRESS"].to_numpy(int)
    z = np.load(os.path.join(BASE, "models", "exp23", "oof_greedy_5x6.npz"))
    oof = {k: z[k] for k in z.files}
    missing = [k for k in W_TRIAL_LIN if k not in oof]
    print("missing linear keys:", missing)
    for name, weights in (
        ("REG", W_REG),
        ("TRIAL_TREES", W_TRIAL_TREES),
        ("TRIAL_LIN", W_TRIAL_LIN),
    ):
        pred = rank_z_blend(oof, weights)
        print(f"{name:12s} {concordance_index(T, E, pred):.4f}")


if __name__ == "__main__":
    main()
