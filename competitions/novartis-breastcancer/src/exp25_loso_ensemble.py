"""Exp 25: leave-one-subgroup-out check of the Sub 5 ensemble with Exp 22 features.

Each subgroup split trains on one clinical subgroup and predicts the held-out subgroup,
which approximates transfer across patient populations. Predictions are stored per split
so each held-out subgroup can be scored on its own.
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "src"))
from exp23_ensemble_features import build_source
from metrics import concordance_index

OUT = os.path.join(BASE, "models", "exp23")

FOLD_OLD = """    flat_folds = []
    for r in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + r * 1009)
        for ti, vi in skf.split(np.zeros(len(T)), strata):
            flat_folds.append((r, ti, vi))
"""

FOLD_NEW = """    flat_folds = []
    _idx = np.arange(len(T))
    _loso = [
        ((main_tr["THERAPY2"] == 1).to_numpy(), (main_tr["THERAPY1"] == 1).to_numpy()),
        ((main_tr["MENOSTAT"] == 2).to_numpy(), (main_tr["MENOSTAT"] == 1).to_numpy()),
        ((main_tr["AGEGROUP"] >= 3).to_numpy(), (main_tr["AGEGROUP"] <= 2).to_numpy()),
        (~cmp_mask, cmp_mask),
    ]
    for _k, (_trm, _vam) in enumerate(_loso):
        flat_folds.append((_k, _idx[_trm], _idx[_vam]))
"""

REC_OLD = "        oof_reps[nm][r, vi] = np.nan_to_num((p_va - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)\n"
REC_NEW = REC_OLD + "        _LOSO_STORE.setdefault(nm, {})[r] = (vi.copy(), np.nan_to_num((p_va - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0))\n"


def main():
    variant = os.environ.get("NBC_VARIANT", "base")
    code = build_source(variant)
    assert FOLD_OLD in code and REC_OLD in code
    code = code.replace(FOLD_OLD, FOLD_NEW, 1).replace(REC_OLD, REC_NEW, 1)
    code = code.replace("N_REPEATS = 5\n", "N_REPEATS = 4\n", 1)
    code = code.replace("if __name__ == \"__main__\":", "_LOSO_STORE = {}\nif __name__ == \"__main__\":", 1)
    # Ensure generated functions can see the store.
    code = "_LOSO_STORE = {}\n" + code

    os.environ["NBC_DATA"] = os.path.join(BASE, "data")
    os.environ["NBC_OUT"] = os.path.join(BASE, "submissions", f"exp25_{variant}_local.csv")
    os.environ["NBC_OOF_OUT"] = os.path.join(OUT, f"loso_avg_{variant}.npz")
    ns = {"__name__": "__main__", "__file__": os.path.join(OUT, f"loso_{variant}.py")}
    exec(compile(code, ns["__file__"], "exec"), ns)

    store = ns["_LOSO_STORE"]
    names = ["NSAI->Fulv", "Post->PreMeno", "Old->Young", "Incomp->Complete"]
    payload = {}
    for nm, per in store.items():
        for k, (vi, pv) in per.items():
            payload[f"{nm}__idx__{k}"] = vi
            payload[f"{nm}__pred__{k}"] = pv
    np.savez(os.path.join(OUT, f"loso_{variant}.npz"), **payload)

    tr = pd.read_csv(os.path.join(BASE, "data", "train.csv"))
    T = tr["PROGRESSDAY"].to_numpy(float)
    E = tr["PROGRESS"].to_numpy(int)
    sys.path.insert(0, os.path.join(BASE, "notebooks", "sub5"))
    import novartis_sub5 as s5

    def normw(w):
        s = sum(w.values())
        return {k: v / s for k, v in w.items()}

    print(f"\n=== LOSO ensemble ({variant}) ===")
    for head, weights in [("REG", s5.W_REG), ("TRIAL", s5.W_TRIAL)]:
        wd = normw(weights)
        scores = []
        for k, name in enumerate(names):
            preds = {}
            idx = None
            for nm in wd:
                idx = store[nm][k][0]
                preds[nm] = store[nm][k][1]
            b = s5._apply_blend(preds, wd, "rank_z")
            c = concordance_index(T[idx], E[idx], b)
            scores.append(c)
            print(f"  {head:5s} {name:18s} n={len(idx):4d} C={c:.4f}")
        print(f"  {head:5s} mean LOSO = {np.mean(scores):.4f}")


if __name__ == "__main__":
    main()
