"""Fast CatBoost-only push (CPU). Finishes in a few minutes; hard to mid-kill."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from .features import engineer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
LOG = MODELS / "train_fast.log"
N_SPLITS = 5
SEEDS = [42, 7, 2024]
STRING_CATS = [
    "HomePlanet",
    "Destination",
    "Deck",
    "Side",
    "CabinSector",
    "AgeBin",
    "HomeDest",
    "DeckSide",
]


def _log(msg: str) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    line = msg + "\n"
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line)


def train_fast() -> dict:
    if LOG.exists():
        LOG.unlink()
    _log("train_fast start")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, X_test, y = engineer(train, test)
    cats = [c for c in STRING_CATS if c in X.columns]
    _log(f"features={X.shape[1]} cats={cats}")

    oof = np.zeros(len(X))
    pred = np.zeros(len(X_test))
    n_seeds = len(SEEDS)

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
            model = CatBoostClassifier(
                iterations=4000,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=4.0,
                random_strength=0.4,
                bagging_temperature=0.2,
                border_count=128,
                random_seed=seed + fold,
                verbose=False,
                loss_function="Logloss",
                eval_metric="Accuracy",
                early_stopping_rounds=200,
                allow_writing_files=False,
                task_type="CPU",
                thread_count=4,
            )
            model.fit(
                Pool(X.iloc[tr_idx], y_tr, cat_features=cats),
                eval_set=Pool(X.iloc[va_idx], y_va, cat_features=cats),
                use_best_model=True,
            )
            p_va = model.predict_proba(X.iloc[va_idx])[:, 1]
            oof[va_idx] += p_va / n_seeds
            pred += model.predict_proba(X_test)[:, 1] / (N_SPLITS * n_seeds)
            acc = accuracy_score(y_va, (p_va >= 0.5).astype(int))
            _log(f"seed={seed} fold={fold} cat={acc:.4f} best={model.get_best_iteration()}")

    best_thr, best_acc = 0.5, 0.0
    for thr in np.linspace(0.45, 0.55, 21):
        acc = accuracy_score(y, (oof >= thr).astype(int))
        if acc > best_acc:
            best_acc, best_thr = float(acc), float(thr)

    _log(f"OOF@0.5={accuracy_score(y, (oof >= 0.5).astype(int)):.5f} best_thr={best_thr:.3f} OOF={best_acc:.5f}")
    labels = (pred >= best_thr).astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"PassengerId": ids, "Transported": labels})
    sub.to_csv(OUT / "submission_fast.csv", index=False)
    sub.to_csv(OUT / "submission.csv", index=False)
    meta = {
        "oof_acc": best_acc,
        "threshold": best_thr,
        "seeds": SEEDS,
        "folds": N_SPLITS,
        "model": "catboost_cpu_fast",
    }
    (MODELS / "meta_fast.json").write_text(json.dumps(meta, indent=2))
    _log(f"wrote submission_fast.csv OOF={best_acc:.5f}")
    return meta


if __name__ == "__main__":
    train_fast()
