"""Blend logistic 16-stack with stack133 nested OOF for a stronger submit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = ROOT / "submissions"
BANK16 = DATA / "oof_banks" / "s6e12-oof-test-predictions-16-models-one-split"


def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).rank(method="average").to_numpy() / len(a)


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    y = train.set_index("id")["attrition"].eq("Yes").to_numpy()

    # Our 18-member logistic stack OOF/test
    oof_s = np.load(MODELS / "oof_stack.npy")
    pred_s = np.load(MODELS / "pred_stack.npy")

    # stack133 nested OOF (3 seeds) + test probs
    o133 = pd.read_parquet(BANK16 / "stack133_oof.parquet").set_index("id").loc[train["id"]]
    t133 = pd.read_parquet(BANK16 / "stack133_test.parquet").set_index("id").loc[test["id"]]
    seed_cols = [c for c in o133.columns if c.startswith("stack133")]
    oof_133 = o133[seed_cols].mean(axis=1).to_numpy()
    pred_133 = t133["stack133"].to_numpy()

    print(f"stack OOF={roc_auc_score(y, oof_s):.5f} stack133 OOF={roc_auc_score(y, oof_133):.5f}")

    best = {"auc": 0.0, "w": 0.5, "mode": "prob"}
    for mode in ("prob", "rank"):
        for w in np.linspace(0.05, 0.95, 37):
            if mode == "prob":
                blend = w * oof_s + (1 - w) * oof_133
            else:
                blend = w * _rank(oof_s) + (1 - w) * _rank(oof_133)
            auc = roc_auc_score(y, blend)
            if auc > best["auc"]:
                best = {"auc": float(auc), "w": float(w), "mode": mode}

    w = best["w"]
    if best["mode"] == "prob":
        test_p = w * pred_s + (1 - w) * pred_133
    else:
        test_p = w * _rank(pred_s) + (1 - w) * _rank(pred_133)

    print(f"best blend AUC={best['auc']:.5f} mode={best['mode']} w_stack={w:.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": test["id"], "attrition": test_p})
    sub.to_csv(OUT / "submission_blend_top.csv", index=False)
    sub.to_csv(OUT / "submission.csv", index=False)
    (MODELS / "meta_blend_top.json").write_text(json.dumps(best, indent=2))
    print("wrote submissions/submission_blend_top.csv", flush=True)


if __name__ == "__main__":
    main()
