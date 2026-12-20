"""Check whether amanatar v20_pure is reconstructable from known honest OOFs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AMAN = DATA / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"
P4 = DATA / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift" / "oof.parquet"
DENPU = DATA / "nb_out_d20" / "attrition-when-does-a-negative-weight-help" / "oof.parquet"


def to_rank(x: np.ndarray) -> np.ndarray:
    return (rankdata(x, method="average") - 0.5) / len(x)


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    y = (train["attrition"].astype(str) == "Yes").to_numpy(np.int8)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    members = pd.read_csv(AMAN / "members.csv")
    v20 = np.load(AMAN / "oof_v20_pure.npy").astype(np.float64)

    cols = []
    names = []
    for rec in members.itertuples(index=False):
        if rec.model == "v20_pure":
            continue
        cols.append(to_rank(np.load(AMAN / rec.oof_file).astype(np.float64)))
        names.append(rec.model)
    p4 = pd.read_parquet(P4)["Part4_v35"].to_numpy(np.float64)
    davut = pd.read_parquet(DENPU)["Davut_shift"].to_numpy(np.float64)
    cols.append(to_rank(p4))
    names.append("Part4_v35")
    cols.append(to_rank(davut))
    names.append("Davut_shift")
    X = np.column_stack(cols)
    target = to_rank(v20)

    recon = np.zeros(len(y), dtype=np.float64)
    coefs = []
    for tr, va in folds:
        model = Ridge(alpha=1.0)
        model.fit(X[tr], target[tr])
        recon[va] = model.predict(X[va])
        coefs.append(model.coef_)
    recon_auc = float(roc_auc_score(y, recon))
    corr = float(spearmanr(recon, v20).correlation)
    mean_coef = np.mean(np.vstack(coefs), axis=0)
    top = sorted(zip(names, mean_coef), key=lambda t: -abs(t[1]))[:12]
    print(f"nested ridge recon AUC {recon_auc:.6f} spearman vs v20 {corr:.6f}")
    print("top abs coefficients:")
    for n, c in top:
        print(f"  {n:24s} {c:+.4f}")

    # In-sample ridge just to see if v20 is a linear combo of known OOFs
    model = Ridge(alpha=1.0)
    model.fit(X, target)
    ins = model.predict(X)
    print(f"in-sample recon spearman {float(spearmanr(ins, v20).correlation):.6f} auc {roc_auc_score(y, ins):.6f}")

    payload = {
        "nested_recon_auc": recon_auc,
        "nested_recon_spearman": corr,
        "insample_recon_spearman": float(spearmanr(ins, v20).correlation),
        "insample_recon_auc": float(roc_auc_score(y, ins)),
        "top_coef": [{"name": n, "coef": float(c)} for n, c in top],
        "v20_auc": float(roc_auc_score(y, v20)),
    }
    (ROOT / "models" / "reconstruct_v20.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
