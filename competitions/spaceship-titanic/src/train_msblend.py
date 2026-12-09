"""Multi-seed Cat+LGB+XGB blend (LB-winning recipe) with fold checkpoints.

Continues from the 0.80780 public blend: same FE + model family, more seeds,
OOF weight/threshold search, optional soft average with prior strong CSVs.
CPU only. One process. Thread-capped to avoid 16GB kills.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .features import CAT_COLS, engineer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
LOG = MODELS / "train_msblend.log"
CKPT = MODELS / "msblend_ckpt.npz"

N_SPLITS = int(os.environ.get("SPACESHIP_FOLDS", "5"))
SEEDS = [int(x) for x in os.environ.get("SPACESHIP_SEEDS", "42,7,2024").split(",") if x.strip()]
THREADS = int(os.environ.get("SPACESHIP_THREADS", "4"))
BEST_PUBLIC = 0.80780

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
    Xc = Xc.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    Xtc = Xtc.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return Xc, Xtc


def _load_ckpt(n_tr: int, n_te: int) -> tuple[np.ndarray, np.ndarray, set[str]]:
    if not CKPT.exists():
        return np.zeros((n_tr, 3)), np.zeros((n_te, 3)), set()
    z = np.load(CKPT, allow_pickle=True)
    return z["oof"], z["pred"], set(z["done"].tolist())


def _save_ckpt(oof: np.ndarray, pred: np.ndarray, done: set[str]) -> None:
    np.savez_compressed(
        CKPT,
        oof=oof,
        pred=pred,
        done=np.array(sorted(done), dtype=object),
    )


def _search_blend(y: pd.Series, oof: np.ndarray) -> dict:
    best = {"acc": 0.0, "w": (0.65, 0.30, 0.05), "thr": 0.5, "mode": "blend"}
    for wc in np.linspace(0.35, 0.75, 9):
        for wl in np.linspace(0.05, 0.45, 9):
            wx = 1.0 - wc - wl
            if wx < 0.02 or wx > 0.4:
                continue
            blend = wc * oof[:, 0] + wl * oof[:, 1] + wx * oof[:, 2]
            for thr in np.linspace(0.45, 0.55, 21):
                acc = accuracy_score(y, (blend >= thr).astype(int))
                if acc > best["acc"]:
                    best = {
                        "acc": float(acc),
                        "w": (float(wc), float(wl), float(wx)),
                        "thr": float(thr),
                        "mode": "blend",
                    }
    # LogReg stack
    lr = LogisticRegression(C=1.0, max_iter=3000)
    lr.fit(oof, y)
    oof_lr = lr.predict_proba(oof)[:, 1]
    for thr in np.linspace(0.45, 0.55, 21):
        acc = accuracy_score(y, (oof_lr >= thr).astype(int))
        if acc > best["acc"]:
            best = {
                "acc": float(acc),
                "w": None,
                "thr": float(thr),
                "mode": "logreg",
                "lr": lr,
            }
    return best


def train_msblend() -> dict:
    _log(
        f"=== msblend start folds={N_SPLITS} seeds={SEEDS} threads={THREADS} ==="
    )
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, Xt, y = engineer(train, test)
    string_cats = [c for c in STRING_CATS if c in X.columns]
    Xc, Xtc = _prepare_matrix(X, Xt)
    _log(f"features={X.shape[1]} cats={len(string_cats)}")

    oof, pred, done = _load_ckpt(len(X), len(Xt))
    n_seeds = len(SEEDS)
    # When resuming, oof already holds seed-averaged contributions for completed keys.
    # Recompute by replaying: store raw accumulators if empty done, else trust ckpt.

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(skf.split(X, y), 1):
            key = f"{seed}:{fold}"
            if key in done:
                _log(f"skip {key}")
                continue
            ytr, yva = y.iloc[tr], y.iloc[va]

            cat = CatBoostClassifier(
                iterations=3500,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=4,
                random_seed=seed + fold,
                verbose=False,
                early_stopping_rounds=180,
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
                n_estimators=4000,
                learning_rate=0.02,
                num_leaves=48,
                min_child_samples=30,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=1.5,
                random_state=seed + fold,
                n_jobs=THREADS,
                verbosity=-1,
            )
            lgb.fit(
                Xc.iloc[tr],
                ytr,
                eval_set=[(Xc.iloc[va], yva)],
                callbacks=[early_stopping(180), log_evaluation(0)],
            )
            oof[va, 1] += lgb.predict_proba(Xc.iloc[va])[:, 1] / n_seeds
            pred[:, 1] += lgb.predict_proba(Xtc)[:, 1] / (N_SPLITS * n_seeds)

            xgb = XGBClassifier(
                n_estimators=4000,
                learning_rate=0.02,
                max_depth=5,
                min_child_weight=4,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=1.5,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=seed + fold,
                n_jobs=THREADS,
                tree_method="hist",
                early_stopping_rounds=180,
                device="cpu",
            )
            xgb.fit(Xc.iloc[tr], ytr, eval_set=[(Xc.iloc[va], yva)], verbose=False)
            oof[va, 2] += xgb.predict_proba(Xc.iloc[va])[:, 1] / n_seeds
            pred[:, 2] += xgb.predict_proba(Xtc)[:, 1] / (N_SPLITS * n_seeds)

            done.add(key)
            _save_ckpt(oof, pred, done)
            c_acc = accuracy_score(yva, (cat.predict_proba(X.iloc[va])[:, 1] >= 0.5).astype(int))
            l_acc = accuracy_score(yva, (lgb.predict_proba(Xc.iloc[va])[:, 1] >= 0.5).astype(int))
            x_acc = accuracy_score(yva, (xgb.predict_proba(Xc.iloc[va])[:, 1] >= 0.5).astype(int))
            _log(
                f"seed={seed} fold={fold} cat={c_acc:.4f} lgb={l_acc:.4f} xgb={x_acc:.4f} "
                f"done={len(done)}/{n_seeds * N_SPLITS}"
            )

    best = _search_blend(y, oof)
    _log(f"best {best['mode']} acc={best['acc']:.5f} thr={best['thr']} w={best.get('w')}")

    if best["mode"] == "logreg":
        test_p = best["lr"].predict_proba(pred)[:, 1]
    else:
        wc, wl, wx = best["w"]
        test_p = wc * pred[:, 0] + wl * pred[:, 1] + wx * pred[:, 2]

    thr = best["thr"]
    labels = (test_p >= thr).astype(bool)

    # Soft-average with prior strong binary submissions (diversity).
    prior_paths = [
        OUT / "submission_blend.csv",
        OUT / "submission_fast.csv",
        OUT / "submission_v2.csv",
    ]
    priors = []
    for p in prior_paths:
        if p.exists():
            s = pd.read_csv(p).set_index("PassengerId").loc[ids, "Transported"].astype(float).to_numpy()
            priors.append(s)
    if priors:
        prior_mean = np.mean(priors, axis=0)
        # Mix continuous model probs with prior vote mean; search mix weight on OOF proxy via prior agreement only for logging.
        for alpha in (0.0, 0.15, 0.25, 0.35):
            mixed = (1 - alpha) * test_p + alpha * prior_mean
            # no OOF for prior; keep alpha=0 for primary, save alt
            if alpha == 0.25:
                alt = (mixed >= thr).astype(bool)
                pd.DataFrame({"PassengerId": ids, "Transported": alt}).to_csv(
                    OUT / "submission_msblend_prior025.csv", index=False
                )

    OUT.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"PassengerId": ids, "Transported": labels})
    sub.to_csv(OUT / "submission_msblend.csv", index=False)
    sub.to_csv(OUT / "submission.csv", index=False)

    single = {
        "cat": float(accuracy_score(y, (oof[:, 0] >= 0.5).astype(int))),
        "lgb": float(accuracy_score(y, (oof[:, 1] >= 0.5).astype(int))),
        "xgb": float(accuracy_score(y, (oof[:, 2] >= 0.5).astype(int))),
    }
    meta = {
        "oof_acc": best["acc"],
        "mode": best["mode"],
        "weights": None
        if best["w"] is None
        else {"cat": best["w"][0], "lgb": best["w"][1], "xgb": best["w"][2]},
        "threshold": thr,
        "seeds": SEEDS,
        "folds": N_SPLITS,
        "single_oof": single,
        "n_features": int(X.shape[1]),
        "best_public_to_beat": BEST_PUBLIC,
        "submit_ok": bool(best["acc"] >= 0.814),
    }
    (MODELS / "meta_msblend.json").write_text(json.dumps(meta, indent=2))
    np.save(MODELS / "oof_msblend.npy", oof)
    np.save(MODELS / "pred_msblend.npy", pred)
    _log(f"wrote submission_msblend.csv OOF={best['acc']:.5f} single={single}")
    return meta


if __name__ == "__main__":
    train_msblend()
