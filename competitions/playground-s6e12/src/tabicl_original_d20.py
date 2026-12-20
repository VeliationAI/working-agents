"""TabICLv2 from Hugging Face, using the 5,000-row original dataset as context.

The original rows have no feature overlap with competition train, so predictions
on competition train do not use competition labels. Nested blend uses canonical
StratifiedKFold(5, shuffle=True, random_state=42). No competition submission.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
from tabicl import TabICLClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AMAN = DATA / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"
OUT_DIR = ROOT / "models" / "foundation_d20"
W_GRID = np.array([0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24, 0.32, 0.40, 0.50])


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    ranks = rankdata(np.asarray(s, dtype=np.float64), method="average")
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1.0) * 0.5) / (n0 * n1))


def to_rank(x: np.ndarray) -> np.ndarray:
    return (rankdata(x, method="average") - 0.5) / len(x)


def nested_rank_blend(y, base, other, folds) -> dict:
    rb, ro = to_rank(base), to_rank(other)
    oof = np.zeros(len(y), dtype=np.float64)
    weights, wins = [], 0
    for tr, va in folds:
        best_w, best_auc = 0.0, -1.0
        for w in W_GRID:
            auc = fast_auc(y[tr], (1.0 - w) * rb[tr] + w * ro[tr])
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        pred = (1.0 - best_w) * rb[va] + best_w * ro[va]
        oof[va] = pred
        weights.append(best_w)
        wins += int(fast_auc(y[va], pred) > fast_auc(y[va], base[va]) + 1e-12)
    auc = fast_auc(y, oof)
    return {
        "auc": auc,
        "delta": auc - fast_auc(y, base),
        "mean_w": float(np.mean(weights)),
        "weights": weights,
        "folds_won": wins,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    orig = pd.read_csv(DATA / "original_2026" / "employee_attrition_hr_2026.csv")
    y = (train["attrition"].astype(str) == "Yes").to_numpy(int)
    features = [c for c in train.columns if c not in {"id", "attrition"}]

    X_orig = orig[features].copy()
    y_orig = (orig["attrition"].astype(str) == "Yes").to_numpy(int)
    X_train = train[features].copy()
    X_test = test[features].copy()
    for frame in (X_orig, X_train, X_test):
        if "uses_ai_tools_at_work" in frame:
            frame["uses_ai_tools_at_work"] = frame["uses_ai_tools_at_work"].astype(str)

    t0 = time.time()
    clf = TabICLClassifier(
        n_estimators=4,
        batch_size=1,
        device="cuda",
        random_state=42,
        verbose=True,
        offload_mode="auto",
    )
    print(f"fitting TabICLv2 on original rows: {len(X_orig)}", flush=True)
    clf.fit(X_orig, y_orig)
    classes = list(clf.classes_)
    pos = classes.index(1)
    print(f"fit done in {time.time() - t0:.1f}s classes={classes}", flush=True)

    def predict_chunks(X: pd.DataFrame, chunk: int = 20000) -> np.ndarray:
        parts = []
        for start in range(0, len(X), chunk):
            part = clf.predict_proba(X.iloc[start : start + chunk])[:, pos]
            parts.append(np.asarray(part, dtype=np.float64))
            print(f"  predicted {min(start + chunk, len(X))}/{len(X)} in {time.time() - t0:.1f}s", flush=True)
        return np.concatenate(parts)

    pred_train = predict_chunks(X_train)
    pred_test = predict_chunks(X_test)
    np.save(OUT_DIR / "oof_tabicl_original_context.npy", pred_train)
    np.save(OUT_DIR / "test_tabicl_original_context.npy", pred_test)

    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    v20 = np.load(AMAN / "oof_v20_pure.npy").astype(np.float64)
    solo = fast_auc(y, pred_train)
    blend = nested_rank_blend(y, v20, pred_train, folds)
    result = {
        "model": "TabICLv2 Hugging Face jingang/TabICL, context = original_2026 5000 rows",
        "solo_auc": solo,
        "fold_auc": [fast_auc(y[va], pred_train[va]) for _, va in folds],
        "v20_auc": fast_auc(y, v20),
        "spearman_vs_v20": float(spearmanr(v20, pred_train).statistic),
        "nested_rank": blend,
        "seconds": time.time() - t0,
        "submissions": 0,
    }
    (OUT_DIR / "tabicl_original_context.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
