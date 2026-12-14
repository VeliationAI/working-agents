"""Nest Super-Bank (+ own members) and OOF-tune blend vs stack133."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data" / "oof_banks" / "s6e12-oof-super-bank"
BANK16 = ROOT / "data" / "oof_banks" / "s6e12-oof-test-predictions-16-models-one-split"
MODELS = ROOT / "models"
OUT = ROOT / "submissions"
DATA = ROOT / "data"

sys.path.insert(0, str(BANK))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).rank(method="average").to_numpy() / len(a)


def main() -> None:
    import os

    os.environ["S6E12_DATA"] = str(DATA)
    from load_bank import adds_anything, load_bank, nested_stack, target, to_logit, write_submission

    y = target()
    train = pd.read_csv(DATA / "train.csv", usecols=["id"])
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])

    # Precomputed 352-model nested stack
    oof_sb = _sigmoid(np.load(BANK / "stack" / "stack_oof_logit.npy"))
    pred_sb = _sigmoid(np.load(BANK / "stack" / "stack_test_logit.npy"))
    print(f"super-bank stack OOF={roc_auc_score(y, oof_sb):.5f}", flush=True)

    # Check if own LGB / XGB add
    extras = []
    for tag in ("lgb", "xgb", "glm"):
        p = MODELS / f"oof_{tag}.npy"
        if p.exists():
            o = np.load(p)
            report = adds_anything(o)
            print(f"adds_anything[{tag}]: {report.get('text', report)}", flush=True)
            if report.get("delta", 0) > 0 or "better" in str(report.get("text", "")).lower():
                extras.append(tag)

    # If extras help, rebuild nested stack with them
    names, O, T, info = load_bank()
    own_cols = []
    for tag in ("lgb", "xgb"):
        op, tp = MODELS / f"oof_{tag}.npy", MODELS / f"pred_{tag}.npy"
        if op.exists() and tp.exists():
            O = np.column_stack([O, to_logit(np.load(op)).astype(np.float32)])
            T = np.column_stack([T, to_logit(np.load(tp)).astype(np.float32)])
            own_cols.append(tag)
    if own_cols:
        print(f"re-stacking with own={own_cols} members={O.shape[1]}", flush=True)
        r = nested_stack(O, y, T)
        oof_sb = _sigmoid(r["oof"])
        pred_sb = _sigmoid(r["test"])
        print(f"super+own stack OOF={roc_auc_score(y, oof_sb):.5f}", flush=True)

    # stack133
    o133 = pd.read_parquet(BANK16 / "stack133_oof.parquet").set_index("id").loc[train["id"]]
    t133 = pd.read_parquet(BANK16 / "stack133_test.parquet").set_index("id").loc[test["id"]]
    oof_133 = o133[[c for c in o133.columns if c.startswith("stack133")]].mean(axis=1).to_numpy()
    pred_133 = t133["stack133"].to_numpy()
    print(f"stack133 OOF={roc_auc_score(y, oof_133):.5f}", flush=True)

    best = {"auc": 0.0, "w": 0.5, "mode": "prob"}
    for mode in ("prob", "rank"):
        for w in np.linspace(0.0, 1.0, 51):
            if mode == "prob":
                blend = w * oof_sb + (1 - w) * oof_133
            else:
                blend = w * _rank(oof_sb) + (1 - w) * _rank(oof_133)
            auc = float(roc_auc_score(y, blend))
            if auc > best["auc"]:
                best = {"auc": auc, "w": float(w), "mode": mode}

    w = best["w"]
    if best["mode"] == "prob":
        test_p = w * pred_sb + (1 - w) * pred_133
    else:
        test_p = w * _rank(pred_sb) + (1 - w) * _rank(pred_133)

    print(f"best blend AUC={best['auc']:.5f} mode={best['mode']} w_super={w:.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": test["id"], "attrition": test_p})
    sub.to_csv(OUT / "submission_super.csv", index=False)
    sub.to_csv(OUT / "submission.csv", index=False)
    # also pure super
    pd.DataFrame({"id": test["id"], "attrition": pred_sb}).to_csv(
        OUT / "submission_super_only.csv", index=False
    )
    meta = {"blend": best, "own": own_cols}
    (MODELS / "meta_super.json").write_text(json.dumps(meta, indent=2))
    print("wrote submissions/submission_super.csv", flush=True)


if __name__ == "__main__":
    main()
