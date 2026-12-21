"""Leak-free ridge Cox blend against the Sub 8 heads.

Fits preprocessing inside each fold. Blend weights are scored on OOF only.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub8"))

from exp22_eda_fe_test import build_exp22_candidates, prep_v5
from features import build_features, make_domain_proxies
from features_v4 import add_v4_features
from metrics import concordance_index
import novartis_sub2 as s2
import novartis_sub8 as s8

GREEDY = [
    "e22_ecg_rr_delta_late_bsl",
    "e22_vs_pp_mean",
    "e22_qs_score1_late",
    "e22_ecg_hr_delta_late_bsl",
    "e22_ecg_qtcf_delta_late_bsl",
]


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


def loso_masks(main_tr, proxies):
    return [
        ("NSAI->Fulv", (main_tr["THERAPY2"] == 1).to_numpy(), (main_tr["THERAPY1"] == 1).to_numpy()),
        ("Post->PreMeno", (main_tr["MENOSTAT"] == 2).to_numpy(), (main_tr["MENOSTAT"] == 1).to_numpy()),
        ("Old->Young", (main_tr["AGEGROUP"] >= 3).to_numpy(), (main_tr["AGEGROUP"] <= 2).to_numpy()),
        ("Incomp->Complete", ~proxies["complete"], proxies["complete"]),
    ]


def main():
    data_dir = os.path.join(BASE, "data")
    feat_tr, main_tr = s2.build_features(data_dir, "train")
    feat_tr = s2.add_v3_features(feat_tr, main_tr, data_dir, "train")
    feat_tr = add_v4_features(feat_tr, main_tr, data_dir, "train")
    feat_tr.index = main_tr["USUBJID"].astype(str).values
    feat_full, _, _ = build_features(data_dir, "train")
    cand, _ = build_exp22_candidates(feat_tr, main_tr, data_dir, "train")
    for col in GREEDY:
        feat_tr[col] = cand[col].to_numpy(float)
    T = main_tr["PROGRESSDAY"].to_numpy(float)
    E = main_tr["PROGRESS"].to_numpy(int)
    proxies = make_domain_proxies(main_tr, feat_full)

    cols = [c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1]
    # Trial-safe clinical view: drop count/missingness/MedDRA-like columns.
    drop_tok = ("count", "n_rows", "isna", "CMATC", "SAESOC", "SAEHLG", "CTCSOC", "CTCHLG", "MHSOC", "MHHLG")
    clin = [c for c in cols if not any(tok.lower() in c.lower() for tok in drop_tok)]
    print(f"clinical cols={len(clin)}", flush=True)

    strata = np.zeros(len(T), dtype=np.int32)
    for ev_val in (0, 1):
        mask = E == ev_val
        bins = pd.qcut(T[mask], q=5, labels=False, duplicates="drop")
        strata[mask] = ev_val * 10 + np.asarray(bins, dtype=np.int32)

    oof = np.zeros(len(T))
    skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=42)
    for ti, vi in skf.split(np.zeros(len(T)), strata):
        Xtr, Xva = prep_v5(feat_tr.iloc[ti], feat_tr.iloc[vi], clin, "std", 0.01, 8.0)
        w = s2.fit_cox_ridge(Xtr, T[ti], E[ti], 1.5)
        oof[vi] = Xva @ w
    print(f"Cox 1x6 OOF C={concordance_index(T, E, oof):.4f}", flush=True)

    z = np.load(os.path.join(BASE, "models", "exp28_sub8_oof.npz"))
    sub8 = {k: z[k] for k in z.files}
    reg = rank_z_blend(sub8, s8.W_REG)
    trial = rank_z_blend(sub8, s8.W_TRIAL)
    print(f"Sub8 REG={concordance_index(T, E, reg):.4f} TRIAL={concordance_index(T, E, trial):.4f}", flush=True)
    print(f"Spearman Cox vs REG={pd.Series(oof).corr(pd.Series(reg), method='spearman'):.4f}", flush=True)
    print(f"Spearman Cox vs TRIAL={pd.Series(oof).corr(pd.Series(trial), method='spearman'):.4f}", flush=True)

    def blend(a, b, w):
        ra = pd.Series(a).rank(method="average").to_numpy()
        rb = pd.Series(b).rank(method="average").to_numpy()
        return (1.0 - w) * ra + w * rb

    print("Cox blend scan vs Sub 8 heads", flush=True)
    for w in (0.05, 0.10, 0.15, 0.20, 0.30):
        br = blend(reg, oof, w)
        bt = blend(trial, oof, w)
        print(
            f"  w={w:.2f} REG={concordance_index(T, E, br):.4f} TRIAL={concordance_index(T, E, bt):.4f}",
            flush=True,
        )

    print("LOSO Cox vs Sub8 trial", flush=True)
    for name, tr_m, te_m in loso_masks(main_tr, proxies):
        Xtr, Xte = prep_v5(feat_tr.iloc[tr_m], feat_tr.iloc[te_m], clin, "std", 0.01, 8.0)
        pred = Xte @ s2.fit_cox_ridge(Xtr, T[tr_m], E[tr_m], 1.5)
        print(
            f"  {name:18s} cox={concordance_index(T[te_m], E[te_m], pred):.4f} "
            f"trial={concordance_index(T[te_m], E[te_m], trial[te_m]):.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
