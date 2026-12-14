"""Honest Titanic ensemble: CatBoost + LightGBM + XGBoost, OOF soft-vote."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .features import cat_cols, engineer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
N_SPLITS = 5
SEED = 42


def _encode(X: pd.DataFrame, X_test: pd.DataFrame, cats: list[str]):
    Xc, Xtc = X.copy(), X_test.copy()
    for c in cats:
        vals = pd.Categorical(pd.concat([Xc[c], Xtc[c]], ignore_index=True))
        codes = vals.codes.astype(np.int32)
        Xc[c] = codes[: len(Xc)]
        Xtc[c] = codes[len(Xc) :]
    for c in Xc.columns:
        if c not in cats:
            Xc[c] = pd.to_numeric(Xc[c], errors="coerce").fillna(0).astype(np.float32)
            Xtc[c] = pd.to_numeric(Xtc[c], errors="coerce").fillna(0).astype(np.float32)
    return Xc, Xtc


def train() -> dict:
    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")
    ids = test_df["PassengerId"].copy()

    X, X_test, y = engineer(train_df, test_df)
    cats = cat_cols(X)
    Xc, Xtc = _encode(X, X_test, cats)
    print(f"features={X.shape[1]} cats={len(cats)}", flush=True)

    oof = {k: np.zeros(len(X)) for k in ("lgb", "xgb", "cat")}
    pred = {k: np.zeros(len(X_test)) for k in oof}
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        lgb = LGBMClassifier(
            n_estimators=3000,
            learning_rate=0.03,
            num_leaves=24,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=SEED + fold,
            n_jobs=-1,
            verbosity=-1,
        )
        lgb.fit(
            Xc.iloc[tr],
            y.iloc[tr],
            eval_set=[(Xc.iloc[va], y.iloc[va])],
            eval_metric="binary_error",
            callbacks=[early_stopping(100), log_evaluation(0)],
        )
        oof["lgb"][va] = lgb.predict_proba(Xc.iloc[va])[:, 1]
        pred["lgb"] += lgb.predict_proba(Xtc)[:, 1] / N_SPLITS

        xgb = XGBClassifier(
            n_estimators=3000,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=SEED + fold,
            n_jobs=-1,
            tree_method="hist",
            early_stopping_rounds=100,
        )
        xgb.fit(Xc.iloc[tr], y.iloc[tr], eval_set=[(Xc.iloc[va], y.iloc[va])], verbose=False)
        oof["xgb"][va] = xgb.predict_proba(Xc.iloc[va])[:, 1]
        pred["xgb"] += xgb.predict_proba(Xtc)[:, 1] / N_SPLITS

        cat = CatBoostClassifier(
            iterations=3000,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=3.0,
            random_seed=SEED + fold,
            verbose=False,
            eval_metric="Accuracy",
            early_stopping_rounds=100,
            allow_writing_files=False,
            task_type="CPU",
        )
        cat.fit(
            Pool(X.iloc[tr], y.iloc[tr], cat_features=cats),
            eval_set=Pool(X.iloc[va], y.iloc[va], cat_features=cats),
            use_best_model=True,
        )
        oof["cat"][va] = cat.predict_proba(X.iloc[va])[:, 1]
        pred["cat"] += cat.predict_proba(X_test)[:, 1] / N_SPLITS

        print(
            f"fold={fold} "
            f"lgb={accuracy_score(y.iloc[va], (oof['lgb'][va] >= 0.5).astype(int)):.4f} "
            f"xgb={accuracy_score(y.iloc[va], (oof['xgb'][va] >= 0.5).astype(int)):.4f} "
            f"cat={accuracy_score(y.iloc[va], (oof['cat'][va] >= 0.5).astype(int)):.4f}",
            flush=True,
        )

    # soft-vote + threshold search on OOF
    best = {"acc": 0.0, "w": (1 / 3, 1 / 3, 1 / 3), "thr": 0.5}
    for wl in np.linspace(0.1, 0.7, 13):
        for wx in np.linspace(0.1, 0.7, 13):
            wc = 1.0 - wl - wx
            if wc < 0.1 or wc > 0.7:
                continue
            p = wl * oof["lgb"] + wx * oof["xgb"] + wc * oof["cat"]
            for thr in np.linspace(0.40, 0.60, 21):
                acc = accuracy_score(y, (p >= thr).astype(int))
                if acc > best["acc"]:
                    best = {"acc": float(acc), "w": (float(wl), float(wx), float(wc)), "thr": float(thr)}

    wl, wx, wc = best["w"]
    test_p = wl * pred["lgb"] + wx * pred["xgb"] + wc * pred["cat"]
    test_y = (test_p >= best["thr"]).astype(int)
    print(
        f"OOF blend acc={best['acc']:.5f} thr={best['thr']:.2f} "
        f"w=({wl:.2f},{wx:.2f},{wc:.2f})",
        flush=True,
    )
    for k in oof:
        print(f"OOF {k}={accuracy_score(y, (oof[k] >= 0.5).astype(int)):.5f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"PassengerId": ids, "Survived": test_y})
    sub.to_csv(OUT / "submission.csv", index=False)
    sub.to_csv(OUT / "submission_v1.csv", index=False)
    meta = {"oof_acc": best["acc"], "weights": {"lgb": wl, "xgb": wx, "cat": wc}, "thr": best["thr"]}
    (MODELS / "meta_v1.json").write_text(json.dumps(meta, indent=2))
    print("wrote submissions/submission.csv", flush=True)
    return meta


if __name__ == "__main__":
    train()
