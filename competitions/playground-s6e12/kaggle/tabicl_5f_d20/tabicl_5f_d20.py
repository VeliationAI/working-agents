"""Hugging Face TabICLv2 on canonical 5-fold CV. Saves OOF. Does not submit."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabicl"])

from tabicl import TabICLClassifier  # noqa: E402

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
CONTEXT_ROWS = 100_000


def find_csv(name: str) -> Path:
    matches = list(INPUT.rglob(name))
    comp = [p for p in matches if "playground-series-s6e12" in str(p)]
    if comp:
        return comp[0]
    if matches:
        return matches[0]
    raise FileNotFoundError(name)


def predict_chunks(clf, X: pd.DataFrame, pos: int, chunk: int = 20000) -> np.ndarray:
    parts = []
    for start in range(0, len(X), chunk):
        parts.append(np.asarray(clf.predict_proba(X.iloc[start : start + chunk])[:, pos], dtype=np.float64))
        print(f"    predicted {min(start + chunk, len(X))}/{len(X)}", flush=True)
    return np.concatenate(parts)


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(find_csv("train.csv"))
    test = pd.read_csv(find_csv("test.csv"))
    y = (train["attrition"].astype(str) == "Yes").to_numpy(int)
    features = [c for c in train.columns if c not in {"id", "attrition"}]
    X = train[features].copy()
    X_test = test[features].copy()
    for frame in (X, X_test):
        frame["uses_ai_tools_at_work"] = frame["uses_ai_tools_at_work"].astype(str)

    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))
    oof = np.zeros(len(train), dtype=np.float64)
    test_pred = np.zeros(len(test), dtype=np.float64)
    fold_scores = []
    context_sizes = []

    for fold, (tr, va) in enumerate(folds):
        if len(tr) > CONTEXT_ROWS:
            ctx, _ = train_test_split(
                tr,
                train_size=CONTEXT_ROWS,
                stratify=y[tr],
                random_state=42 + fold,
            )
        else:
            ctx = tr
        context_sizes.append(int(len(ctx)))
        clf = TabICLClassifier(
            n_estimators=4,
            batch_size=1,
            device="cuda",
            random_state=42,
            verbose=False,
            offload_mode="auto",
            disk_offload_dir=str(OUT / "tabicl_offload"),
        )
        print(f"fold {fold}: fitting context {len(ctx)}", flush=True)
        clf.fit(X.iloc[ctx], y[ctx])
        pos = list(clf.classes_).index(1)
        oof[va] = predict_chunks(clf, X.iloc[va], pos)
        test_pred += predict_chunks(clf, X_test, pos) / len(folds)
        auc = float(roc_auc_score(y[va], oof[va]))
        fold_scores.append(auc)
        np.save(OUT / "oof_tabicl_v2.npy", oof)
        print(f"fold {fold}: AUC {auc:.6f} elapsed={time.time()-t0:.0f}s", flush=True)
        del clf

    np.save(OUT / "oof_tabicl_v2.npy", oof)
    np.save(OUT / "test_tabicl_v2.npy", test_pred)
    pd.DataFrame({"id": train["id"], "attrition": oof}).to_csv(OUT / "oof_tabicl_v2.csv", index=False)
    pd.DataFrame({"id": test["id"], "attrition": test_pred}).to_csv(OUT / "submission_tabicl_v2.csv", index=False)
    summary = {
        "model": "TabICLv2, Hugging Face jingang/TabICL",
        "oof_auc": float(roc_auc_score(y, oof)),
        "fold_auc": fold_scores,
        "context_sizes": context_sizes,
        "context_note": "stratified subset drawn only from each fold's training rows",
        "split": "StratifiedKFold(5, shuffle=True, random_state=42)",
        "seconds": time.time() - t0,
        "submitted": False,
    }
    (OUT / "tabicl_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
