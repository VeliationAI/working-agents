"""Ceiling push: equal-avg of Cat/LGB/XGB pipelines (no OOF weight overfit).

Inspired by evidence that honest LB plateaus ~0.81-0.82 due to attribute-twin
label noise. Uses FE52, multi-seed, equal soft-average, threshold sweep only.
CPU CatBoost only.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .features import CAT_COLS, engineer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
LOG = MODELS / "train_ceiling.log"
CKPT = MODELS / "ceiling_ckpt.npz"

N_SPLITS = int(os.environ.get("SPACESHIP_FOLDS", "5"))
SEEDS = [int(x) for x in os.environ.get("SPACESHIP_SEEDS", "42,7,2024,1337").split(",") if x.strip()]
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
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _prepare_matrix(X: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xc, Xtc = X.copy(), X_test.copy()
    for c in [c for c in CAT_COLS if c in Xc.columns]:
        vals = pd.Categorical(pd.concat([Xc[c], Xtc[c]], ignore_index=True))
        codes = vals.codes.astype(np.float32)
        Xc[c] = codes[: len(Xc)]
        Xtc[c] = codes[len(Xc) :]
    for c in Xc.columns:
        if c not in CAT_COLS:
            Xc[c] = pd.to_numeric(Xc[c], errors="coerce").fillna(0).astype(np.float32)
            Xtc[c] = pd.to_numeric(Xtc[c], errors="coerce").fillna(0).astype(np.float32)
    return Xc, Xtc


def _load_ckpt(n_tr: int, n_te: int) -> tuple[np.ndarray, np.ndarray, set[str]]:
    if not CKPT.exists():
        return np.zeros((n_tr, 3)), np.zeros((n_te, 3)), set()
    z = np.load(CKPT, allow_pickle=True)
    return z["oof"], z["pred"], set(z["done"].tolist())


def _save_ckpt(oof: np.ndarray, pred: np.ndarray, done: set[str]) -> None:
    np.savez_compressed(CKPT, oof=oof, pred=pred, done=np.array(sorted(done), dtype=object))


def train_ceiling() -> dict:
    os.environ.setdefault("SPACESHIP_MISS_FE", "0")
    _log(f"=== ceiling start folds={N_SPLITS} seeds={SEEDS} threads={THREADS} ===")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, Xt, y = engineer(train, test)
    string_cats = [c for c in STRING_CATS if c in X.columns]
    Xc, Xtc = _prepare_matrix(X, Xt)
    _log(f"features={X.shape[1]}")

    oof, pred, done = _load_ckpt(len(X), len(Xt))
    n_seeds = len(SEEDS)

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(skf.split(X, y), 1):
            key = f"{seed}:{fold}"
            if key in done:
                _log(f"skip {key}")
                continue
            ytr, yva = y.iloc[tr], y.iloc[va]

            cat = CatBoostClassifier(
                iterations=4000,
                learning_rate=0.025,
                depth=6,
                l2_leaf_reg=4.0,
                random_strength=0.35,
                bagging_temperature=0.15,
                border_count=128,
                random_seed=seed + fold,
                verbose=False,
                early_stopping_rounds=200,
                allow_writing_files=False,
                eval_metric="Accuracy",
                task_type="CPU",
                thread_count=THREADS,
            )
            cat.fit(
                Pool(X.iloc[tr], ytr, cat_features=string_cats),
                eval_set=Pool(X.iloc[va], yva, cat_features=string_cats),
                use_best_model=True,
            )
            oof[va, 0] += cat.predict_proba(X.iloc[va])[:, 1] / n_seeds
            pred[:, 0] += cat.predict_proba(Xt)[:, 1] / (N_SPLITS * n_seeds)

            lgb = LGBMClassifier(
                n_estimators=4500,
                learning_rate=0.02,
                num_leaves=40,
                min_child_samples=35,
                subsample=0.85,
                colsample_bytree=0.7,
                reg_alpha=0.25,
                reg_lambda=1.5,
                random_state=seed + fold,
                n_jobs=THREADS,
                verbosity=-1,
            )
            lgb.fit(
                Xc.iloc[tr],
                ytr,
                eval_set=[(Xc.iloc[va], yva)],
                callbacks=[early_stopping(200), log_evaluation(0)],
            )
            oof[va, 1] += lgb.predict_proba(Xc.iloc[va])[:, 1] / n_seeds
            pred[:, 1] += lgb.predict_proba(Xtc)[:, 1] / (N_SPLITS * n_seeds)

            xgb = XGBClassifier(
                n_estimators=4500,
                learning_rate=0.02,
                max_depth=5,
                min_child_weight=5,
                subsample=0.85,
                colsample_bytree=0.7,
                reg_alpha=0.25,
                reg_lambda=1.5,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=seed + fold,
                n_jobs=THREADS,
                tree_method="hist",
                early_stopping_rounds=200,
                device="cpu",
            )
            xgb.fit(Xc.iloc[tr], ytr, eval_set=[(Xc.iloc[va], yva)], verbose=False)
            oof[va, 2] += xgb.predict_proba(Xc.iloc[va])[:, 1] / n_seeds
            pred[:, 2] += xgb.predict_proba(Xtc)[:, 1] / (N_SPLITS * n_seeds)

            done.add(key)
            _save_ckpt(oof, pred, done)
            c_acc = accuracy_score(yva, (cat.predict_proba(X.iloc[va])[:, 1] >= 0.5).astype(int))
            l_acc = accuracy_score(yva, (lgb.predict_proba(Xc.iloc[va])[:, 1] >= 0.5).astype(int))
            _log(
                f"seed={seed} fold={fold} cat={c_acc:.4f} lgb={l_acc:.4f} "
                f"done={len(done)}/{n_seeds * N_SPLITS}"
            )

    # Equal average — avoid OOF weight search overfitting
    oof_eq = oof.mean(axis=1)
    pred_eq = pred.mean(axis=1)
    best_thr, best_acc = 0.5, accuracy_score(y, (oof_eq >= 0.5).astype(int))
    for thr in np.linspace(0.46, 0.54, 33):
        acc = accuracy_score(y, (oof_eq >= thr).astype(int))
        if acc > best_acc:
            best_acc, best_thr = float(acc), float(thr)

    # Also try the known-good cat-heavy weights as secondary candidate
    w_cat, w_lgb, w_xgb = 0.7, 0.2, 0.1
    oof_w = w_cat * oof[:, 0] + w_lgb * oof[:, 1] + w_xgb * oof[:, 2]
    pred_w = w_cat * pred[:, 0] + w_lgb * pred[:, 1] + w_xgb * pred[:, 2]
    best_w_thr, best_w_acc = 0.5, 0.0
    for thr in np.linspace(0.46, 0.54, 33):
        acc = accuracy_score(y, (oof_w >= thr).astype(int))
        if acc > best_w_acc:
            best_w_acc, best_w_thr = float(acc), float(thr)

    if best_w_acc >= best_acc:
        mode, thr, oof_acc, test_p = "weighted", best_w_thr, best_w_acc, pred_w
    else:
        mode, thr, oof_acc, test_p = "equal", best_thr, best_acc, pred_eq

    labels = (test_p >= thr).astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"PassengerId": ids, "Transported": labels})
    sub.to_csv(OUT / "submission_ceiling.csv", index=False)
    sub.to_csv(OUT / "submission.csv", index=False)

    # Soft mix with current best public CSV if present
    best_path = OUT / "submission_msblend.csv"
    if best_path.exists():
        prior = (
            pd.read_csv(best_path)
            .set_index("PassengerId")
            .loc[ids, "Transported"]
            .astype(float)
            .to_numpy()
        )
        mix = 0.75 * test_p + 0.25 * prior
        mix_labels = (mix >= thr).astype(bool)
        pd.DataFrame({"PassengerId": ids, "Transported": mix_labels}).to_csv(
            OUT / "submission_ceiling_mix.csv", index=False
        )
        changed = int((mix_labels != labels).sum())
        _log(f"ceiling_mix vs ceiling changed={changed}")

    single = {
        "cat": float(accuracy_score(y, (oof[:, 0] >= 0.5).astype(int))),
        "lgb": float(accuracy_score(y, (oof[:, 1] >= 0.5).astype(int))),
        "xgb": float(accuracy_score(y, (oof[:, 2] >= 0.5).astype(int))),
    }
    meta = {
        "oof_acc": oof_acc,
        "mode": mode,
        "threshold": thr,
        "equal_oof": best_acc,
        "weighted_oof": best_w_acc,
        "seeds": SEEDS,
        "folds": N_SPLITS,
        "single_oof": single,
        "n_features": int(X.shape[1]),
        "note": "honest ceiling push; 0.90 not expected",
    }
    (MODELS / "meta_ceiling.json").write_text(json.dumps(meta, indent=2))
    np.save(MODELS / "oof_ceiling.npy", oof)
    np.save(MODELS / "pred_ceiling.npy", pred)
    _log(f"wrote submission_ceiling.csv mode={mode} OOF={oof_acc:.5f} thr={thr:.3f} single={single}")
    return meta


if __name__ == "__main__":
    train_ceiling()
