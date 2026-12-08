"""CPU CatBoost/LGBM/XGB + OOF stack. No CatBoost GPU. No target encoding.

TE was empirically hurting CatBoost (~0.61 vs ~0.83). Matches proven v2 FE.
"""

from __future__ import annotations

import gc
import json
import os
import traceback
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
N_SPLITS = int(os.environ.get("SPACESHIP_FOLDS", "7"))
_SEEDS_ENV = os.environ.get("SPACESHIP_SEEDS", "42,7,2024,1337")
SEEDS = [int(x) for x in _SEEDS_ENV.split(",") if x.strip()]
USE_CATBOOST_GPU = False
USE_MLP = False


def _prepare_matrix(X: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xc, Xt = X.copy(), X_test.copy()
    cats = [c for c in CAT_COLS if c in Xc.columns]
    for c in cats:
        vals = pd.Categorical(pd.concat([Xc[c], Xt[c]], ignore_index=True))
        codes = vals.codes.astype(np.float32)
        Xc[c] = codes[: len(Xc)]
        Xt[c] = codes[len(Xc) :]
    for c in Xc.columns:
        if c not in cats:
            Xc[c] = pd.to_numeric(Xc[c], errors="coerce").fillna(0.0).astype(np.float32)
            Xt[c] = pd.to_numeric(Xt[c], errors="coerce").fillna(0.0).astype(np.float32)
    Xc = Xc.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    Xt = Xt.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return Xc, Xt


def train_top() -> dict:
    print(
        f"cat_gpu=False xgb=cpu use_mlp=False seeds={SEEDS} folds={N_SPLITS} te=False",
        flush=True,
    )
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, X_test, y = engineer(train, test)
    X_num, X_test_num = _prepare_matrix(X, X_test)
    string_cats = [
        "HomePlanet",
        "Destination",
        "Deck",
        "Side",
        "CabinSector",
        "AgeBin",
        "HomeDest",
        "DeckSide",
    ]
    cat_features = [c for c in string_cats if c in X.columns]

    oof = {k: np.zeros(len(X)) for k in ["lgb", "xgb", "cat"]}
    pred = {k: np.zeros(len(X_test)) for k in oof}
    n_seeds = len(SEEDS)

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

            cat = CatBoostClassifier(
                iterations=5000,
                learning_rate=0.022,
                depth=6,
                l2_leaf_reg=4.5,
                random_strength=0.4,
                bagging_temperature=0.2,
                border_count=128,
                random_seed=seed + fold,
                verbose=False,
                loss_function="Logloss",
                eval_metric="Accuracy",
                early_stopping_rounds=250,
                allow_writing_files=False,
                task_type="CPU",
                thread_count=-1,
            )
            cat.fit(
                Pool(X.iloc[tr_idx], y_tr, cat_features=cat_features),
                eval_set=Pool(X.iloc[va_idx], y_va, cat_features=cat_features),
                use_best_model=True,
            )
            oof["cat"][va_idx] += cat.predict_proba(X.iloc[va_idx])[:, 1] / n_seeds
            pred["cat"] += cat.predict_proba(X_test)[:, 1] / (N_SPLITS * n_seeds)

            lgb = LGBMClassifier(
                n_estimators=4500,
                learning_rate=0.02,
                num_leaves=48,
                min_child_samples=30,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=1.5,
                random_state=seed + fold,
                n_jobs=-1,
                verbosity=-1,
            )
            lgb.fit(
                X_num.iloc[tr_idx],
                y_tr,
                eval_set=[(X_num.iloc[va_idx], y_va)],
                callbacks=[early_stopping(200), log_evaluation(0)],
            )
            oof["lgb"][va_idx] += lgb.predict_proba(X_num.iloc[va_idx])[:, 1] / n_seeds
            pred["lgb"] += lgb.predict_proba(X_test_num)[:, 1] / (N_SPLITS * n_seeds)

            xgb = XGBClassifier(
                n_estimators=4500,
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
                n_jobs=-1,
                tree_method="hist",
                early_stopping_rounds=200,
                device="cpu",
            )
            xgb.fit(
                X_num.iloc[tr_idx],
                y_tr,
                eval_set=[(X_num.iloc[va_idx], y_va)],
                verbose=False,
            )
            oof["xgb"][va_idx] += xgb.predict_proba(X_num.iloc[va_idx])[:, 1] / n_seeds
            pred["xgb"] += xgb.predict_proba(X_test_num)[:, 1] / (N_SPLITS * n_seeds)

            cat_acc = accuracy_score(
                y_va, (cat.predict_proba(X.iloc[va_idx])[:, 1] >= 0.5).astype(int)
            )
            lgb_acc = accuracy_score(
                y_va, (lgb.predict_proba(X_num.iloc[va_idx])[:, 1] >= 0.5).astype(int)
            )
            del cat, lgb, xgb
            gc.collect()
            print(f"seed={seed} fold={fold} cat={cat_acc:.4f} lgb={lgb_acc:.4f}", flush=True)

    oof_mat = np.column_stack([oof[k] for k in ["lgb", "xgb", "cat"]])
    pred_mat = np.column_stack([pred[k] for k in ["lgb", "xgb", "cat"]])
    stacker = LogisticRegression(C=1.0, max_iter=2000)
    stacker.fit(oof_mat, y)
    oof_stack = stacker.predict_proba(oof_mat)[:, 1]
    pred_stack = stacker.predict_proba(pred_mat)[:, 1]

    best: dict = {"mode": "stack", "acc": 0.0, "thr": 0.5, "w": None}
    for thr in np.linspace(0.45, 0.55, 41):
        acc = accuracy_score(y, (oof_stack >= thr).astype(int))
        if acc > best["acc"]:
            best = {"mode": "stack", "acc": float(acc), "thr": float(thr), "w": None}

    for w_lgb in np.linspace(0.05, 0.4, 8):
        for w_xgb in np.linspace(0.05, 0.45, 9):
            w_cat = 1.0 - w_lgb - w_xgb
            if w_cat < 0.25:
                continue
            blend = w_lgb * oof["lgb"] + w_xgb * oof["xgb"] + w_cat * oof["cat"]
            for thr in np.linspace(0.45, 0.55, 21):
                acc = accuracy_score(y, (blend >= thr).astype(int))
                if acc > best["acc"]:
                    best = {
                        "mode": "blend",
                        "acc": float(acc),
                        "thr": float(thr),
                        "w": (float(w_lgb), float(w_xgb), float(w_cat)),
                    }

    thr = best["thr"]
    if best["mode"] == "stack":
        test_prob = pred_stack
    else:
        w_lgb, w_xgb, w_cat = best["w"]
        test_prob = w_lgb * pred["lgb"] + w_xgb * pred["xgb"] + w_cat * pred["cat"]

    single = {k: float(accuracy_score(y, (oof[k] >= 0.5).astype(int))) for k in oof}
    stack_acc = float(accuracy_score(y, (oof_stack >= 0.5).astype(int)))
    print(
        "OOF "
        + " ".join(f"{k}={v:.5f}" for k, v in single.items())
        + f" stack={stack_acc:.5f}"
    )
    print(f"best mode={best['mode']} thr={thr:.3f} OOF={best['acc']:.5f} w={best['w']}")

    labels = (test_prob >= thr).astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    sub_path = OUT / "submission_top.csv"
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(sub_path, index=False)
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(OUT / "submission.csv", index=False)

    meta = {
        "oof_acc": float(best["acc"]),
        "mode": best["mode"],
        "weights": None
        if best["w"] is None
        else {"lgb": best["w"][0], "xgb": best["w"][1], "cat": best["w"][2]},
        "threshold": thr,
        "seeds": SEEDS,
        "folds": N_SPLITS,
        "single_oof": single,
        "stack_coefs": stacker.coef_.ravel().tolist(),
        "catboost_gpu": False,
        "te": False,
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "meta_top.json").write_text(json.dumps(meta, indent=2))
    np.save(MODELS / "oof_top.npy", oof_mat)
    np.save(MODELS / "pred_top.npy", pred_mat)
    print(f"wrote {sub_path}")
    return meta


if __name__ == "__main__":
    try:
        train_top()
    except Exception:
        traceback.print_exc()
        raise
