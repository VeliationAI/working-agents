"""Exp 24: out-of-fold TabICL survival classifiers as a diverse ensemble member.

TabICL is a pretrained tabular foundation model. Each fold trains only on that fold's
training patients. Targets are horizon-specific progression indicators; patients censored
before a horizon are excluded from that horizon's fit. Predictions are averaged over horizons.
The cached checkpoint is used offline.
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

os.environ.setdefault("HF_HUB_OFFLINE", "1")
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub5"))

import novartis_sub5 as s5
from exp22_eda_fe_test import build_exp22_candidates
from features_v4 import add_v4_features
from metrics import concordance_index

DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "models", "exp23")
os.makedirs(OUT, exist_ok=True)


def feature_frame(split):
    feat, main = s5.build_features(DATA, split)
    feat = s5.add_v3_features(feat, main, DATA, split)
    feat = s5.add_v5_features(feat, main, DATA, split)
    v4 = add_v4_features(feat.copy(), main, DATA, split)
    v4 = v4.loc[:, ~v4.columns.duplicated(keep="last")]
    cand, _ = build_exp22_candidates(v4, main, DATA, split)
    for c in ["e22_ecg_rr_delta_late_bsl", "e22_vs_pp_mean", "e22_qs_score1_late", "e22_ecg_hr_delta_late_bsl", "e22_ecg_qtcf_delta_late_bsl"]:
        feat[c] = cand[c].to_numpy(float)
    return feat, main


def main():
    from tabicl import TabICLClassifier

    ckpts = glob.glob(os.path.expanduser(r"~\.cache\huggingface\hub\models--jingang--TabICL\snapshots\*\tabicl-classifier-v2-20260212.ckpt"))
    ckpt = ckpts[0] if ckpts else None
    n_splits = int(os.environ.get("NBC_N_SPLITS", "5"))
    n_repeats = int(os.environ.get("NBC_N_REPEATS", "4"))
    n_est = int(os.environ.get("TABICL_EST", "4"))
    use_extra = os.environ.get("TABICL_EXTRA", "0") == "1"
    tag = os.environ.get("TABICL_TAG", "tabicl")

    feat, main = feature_frame("train")
    T = main["PROGRESSDAY"].to_numpy(float)
    E = main["PROGRESS"].to_numpy(int)
    nonconst = [c for c in feat.columns if feat[c].nunique(dropna=True) > 1]
    drop_tokens = ("qrs", "pr_interval", "n_rows", "last_day", "_isna", "cmatc_")
    cols = [c for c in nonconst if not any(tok in c.lower() for tok in drop_tokens)]
    if not use_extra:
        cols = [c for c in cols if not c.startswith("e22_")]
    # Drop recording-intensity counts for trial robustness.
    cols = [c for c in cols if c not in {"sae_count_log", "ctc_count_log", "mh_count_log", "cm_count_log", "cm_mh_ratio", "cm_minus_mh_log", "sae_ctc_ratio"}]
    X = feat[cols].to_numpy(np.float32)
    X = np.where(np.isfinite(X), X, np.nan)
    print(f"TabICL features={len(cols)} ckpt={ckpt} folds={n_repeats}x{n_splits} estimators={n_est}", flush=True)

    strata = np.zeros(len(T), dtype=np.int32)
    for ev in (0, 1):
        mk = E == ev
        strata[mk] = ev * 10 + np.asarray(pd.qcut(T[mk], q=5, labels=False, duplicates="drop"), dtype=np.int32)

    horizons = (249.0, 399.0, 639.0, 999.0)
    oof = np.zeros((n_repeats, len(T)))
    t0 = time.time()
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42 + r * 1009)
        for fi, (ti, vi) in enumerate(skf.split(np.zeros(len(T)), strata)):
            pred = np.zeros(len(vi))
            for hi, h in enumerate(horizons):
                sel = (T[ti] >= h) | ((E[ti] == 1) & (T[ti] < h))
                y = ((E[ti] == 1) & (T[ti] < h))[sel].astype(int)
                model = TabICLClassifier(
                    n_estimators=n_est,
                    model_path=ckpt,
                    allow_auto_download=False,
                    device="cuda",
                    random_state=42 + fi + 17 * hi,
                    verbose=False,
                )
                model.fit(X[ti][sel], y)
                pred += model.predict_proba(X[vi])[:, 1] / len(horizons)
            oof[r, vi] = pred
            print(f"  repeat {r + 1} fold {fi + 1}: C={concordance_index(T[vi], E[vi], pred):.4f} ({time.time() - t0:.0f}s)", flush=True)
        print(f"repeat {r + 1} OOF C={concordance_index(T, E, oof[r]):.4f}", flush=True)
        np.savez(os.path.join(OUT, f"oof_{tag}.npz"), oof=oof, cols=np.array(cols))
    bag = oof.mean(0)
    print(f"{tag}: bagged OOF C={concordance_index(T, E, bag):.4f}; repeat mean={np.mean([concordance_index(T, E, oof[r]) for r in range(n_repeats)]):.4f}", flush=True)


if __name__ == "__main__":
    main()
