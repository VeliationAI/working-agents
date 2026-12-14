"""Hill-climb / logistic stack of our OOF + public prediction banks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = ROOT / "submissions"
BANK16 = DATA / "oof_banks" / "s6e12-oof-test-predictions-16-models-one-split"
BANK2 = DATA / "oof_banks" / "s6e12-attrition-oof-and-test-prediction-bank"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _to_prob(arr: np.ndarray) -> np.ndarray:
    """Bank stores log-odds; convert if outside [0,1]."""
    if np.nanmin(arr) < -0.01 or np.nanmax(arr) > 1.01:
        return _sigmoid(arr)
    return arr


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    y = train.set_index("id")["attrition"].eq("Yes").astype(int)

    oof16 = pd.read_parquet(BANK16 / "oof.parquet")
    test16 = pd.read_parquet(BANK16 / "test.parquet")
    model_cols = [c for c in oof16.columns if c not in ("id", "fold")]

    # Align to train id order
    oof16 = oof16.set_index("id").loc[train["id"]]
    test16 = test16.set_index("id").loc[test["id"]]

    pieces_oof = []
    pieces_test = []
    names = []

    for c in model_cols:
        pieces_oof.append(_to_prob(oof16[c].to_numpy(dtype=np.float64)))
        pieces_test.append(_to_prob(test16[c].to_numpy(dtype=np.float64)))
        names.append(f"b16_{c}")

    # Optional: noir bank
    if (BANK2 / "oof_lgbm.csv").exists():
        for tag in ["lgbm", "catboost"]:
            oo = pd.read_csv(BANK2 / f"oof_{tag}.csv")
            tt = pd.read_csv(BANK2 / f"test_{tag}.csv")
            oo = oo.set_index("id").loc[train["id"]]
            tt = tt.set_index("id").loc[test["id"]]
            pieces_oof.append(_to_prob(oo["pred"].to_numpy(dtype=np.float64)))
            pieces_test.append(_to_prob(tt["pred"].to_numpy(dtype=np.float64)))
            names.append(f"noir_{tag}")

    # Our own LGB if ready
    own = MODELS / "oof_lgb.npy"
    if own.exists():
        pieces_oof.append(np.load(own))
        pieces_test.append(np.load(MODELS / "pred_lgb.npy"))
        names.append("own_lgb")

    X = np.column_stack(pieces_oof)
    Xt = np.column_stack(pieces_test)
    yy = y.to_numpy()

    # Equal rank average baseline
    def rank_mean(M: np.ndarray) -> np.ndarray:
        R = np.zeros(M.shape[0])
        for j in range(M.shape[1]):
            R += pd.Series(M[:, j]).rank(method="average").to_numpy()
        return R / M.shape[1]

    base = rank_mean(X)
    print(f"members={len(names)} rank_mean OOF={roc_auc_score(yy, base):.5f}", flush=True)

    # Nested logistic stack on standardized member probs
    oof_stack = np.zeros(len(yy))
    test_stack = np.zeros(len(Xt))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(skf.split(X, yy), 1):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xva = sc.transform(X[va])
        Xte = sc.transform(Xt)
        clf = LogisticRegression(
            C=0.1, max_iter=1000, solver="lbfgs", random_state=42 + fold
        )
        clf.fit(Xtr, yy[tr])
        oof_stack[va] = clf.predict_proba(Xva)[:, 1]
        test_stack += clf.predict_proba(Xte)[:, 1] / 5
        print(f"fold={fold} stack={roc_auc_score(yy[va], oof_stack[va]):.5f}", flush=True)

    auc = float(roc_auc_score(yy, oof_stack))
    print(f"OOF logistic stack={auc:.5f}", flush=True)

    # Also try stack133 if present (already nested OOF)
    if (BANK16 / "stack133_oof.parquet").exists():
        s133 = pd.read_parquet(BANK16 / "stack133_oof.parquet")
        # guess columns
        print("stack133 cols", list(s133.columns)[:8], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": test["id"], "attrition": test_stack})
    sub.to_csv(OUT / "submission_stack.csv", index=False)
    sub.to_csv(OUT / "submission.csv", index=False)
    np.save(MODELS / "oof_stack.npy", oof_stack)
    np.save(MODELS / "pred_stack.npy", test_stack)
    meta = {"oof_auc": auc, "n_members": len(names), "members": names}
    (MODELS / "meta_stack.json").write_text(json.dumps(meta, indent=2))
    print("wrote submissions/submission_stack.csv", flush=True)


if __name__ == "__main__":
    main()
