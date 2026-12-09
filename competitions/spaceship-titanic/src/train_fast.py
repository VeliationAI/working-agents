"""Fast CatBoost CPU trainer with fold checkpoints (survives mid-run kills)."""

from __future__ import annotations

import json
import os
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
CKPT = MODELS / "fast_ckpt.npz"
N_SPLITS = int(os.environ.get("SPACESHIP_FOLDS", "5"))
SEEDS = [int(x) for x in os.environ.get("SPACESHIP_SEEDS", "42,7,2024").split(",") if x.strip()]
THREADS = int(os.environ.get("SPACESHIP_THREADS", "4"))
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
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def _save_ckpt(oof: np.ndarray, pred: np.ndarray, done: list[str], y_len: int, te_len: int) -> None:
    np.savez_compressed(CKPT, oof=oof, pred=pred, done=np.array(done, dtype=object))


def _load_ckpt(n_tr: int, n_te: int) -> tuple[np.ndarray, np.ndarray, set[str]]:
    if not CKPT.exists():
        return np.zeros(n_tr), np.zeros(n_te), set()
    z = np.load(CKPT, allow_pickle=True)
    done = set(z["done"].tolist())
    return z["oof"], z["pred"], done


def train_fast() -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    _log("train_fast start/resume")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, X_test, y = engineer(train, test)
    cats = [c for c in STRING_CATS if c in X.columns]
    oof, pred, done = _load_ckpt(len(X), len(X_test))
    n_seeds = len(SEEDS)
    _log(f"features={X.shape[1]} done={sorted(done)}")

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            key = f"{seed}:{fold}"
            if key in done:
                _log(f"skip {key}")
                continue
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
            model = CatBoostClassifier(
                iterations=3500,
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
                early_stopping_rounds=180,
                allow_writing_files=False,
                task_type="CPU",
                thread_count=THREADS,
            )
            model.fit(
                Pool(X.iloc[tr_idx], y_tr, cat_features=cats),
                eval_set=Pool(X.iloc[va_idx], y_va, cat_features=cats),
                use_best_model=True,
            )
            p_va = model.predict_proba(X.iloc[va_idx])[:, 1]
            # store seed-averaged contributions
            oof[va_idx] += p_va / n_seeds
            pred += model.predict_proba(X_test)[:, 1] / (N_SPLITS * n_seeds)
            done.add(key)
            _save_ckpt(oof, pred, sorted(done), len(X), len(X_test))
            acc = accuracy_score(y_va, (p_va >= 0.5).astype(int))
            _log(f"seed={seed} fold={fold} cat={acc:.4f} best={model.get_best_iteration()}")

    expected = {f"{s}:{f}" for s in SEEDS for f in range(1, N_SPLITS + 1)}
    if done < expected:
        _log(f"incomplete {sorted(expected - done)}; exit for resume")
        return {"status": "incomplete", "done": sorted(done)}

    best_thr, best_acc = 0.5, 0.0
    for thr in np.linspace(0.45, 0.55, 21):
        acc = accuracy_score(y, (oof >= thr).astype(int))
        if acc > best_acc:
            best_acc, best_thr = float(acc), float(thr)

    _log(
        f"OOF@0.5={accuracy_score(y, (oof >= 0.5).astype(int)):.5f} "
        f"best_thr={best_thr:.3f} OOF={best_acc:.5f}"
    )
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
        "n_features": int(X.shape[1]),
    }
    (MODELS / "meta_fast.json").write_text(json.dumps(meta, indent=2))
    _log(f"wrote submission_fast.csv OOF={best_acc:.5f}")
    return meta


if __name__ == "__main__":
    train_fast()
