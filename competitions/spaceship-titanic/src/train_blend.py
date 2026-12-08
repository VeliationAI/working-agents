"""One-seed Cat+LGB+XGB blend on current FE; submit-ready CSV."""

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

from .features import CAT_COLS, engineer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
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


def train_blend() -> dict:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, Xt, y = engineer(train, test)
    string_cats = [c for c in STRING_CATS if c in X.columns]

    Xc, Xtc = X.copy(), Xt.copy()
    for c in [c for c in CAT_COLS if c in Xc.columns]:
        vals = pd.Categorical(pd.concat([Xc[c], Xtc[c]], ignore_index=True))
        codes = vals.codes.astype(np.float32)
        Xc[c] = codes[: len(Xc)]
        Xtc[c] = codes[len(Xc) :]
    for c in Xc.columns:
        if c not in CAT_COLS:
            Xc[c] = pd.to_numeric(Xc[c], errors="coerce").fillna(0).astype(np.float32)
            Xtc[c] = pd.to_numeric(Xtc[c], errors="coerce").fillna(0).astype(np.float32)

    oof = np.zeros((len(X), 3))
    pred = np.zeros((len(Xt), 3))
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        ytr, yva = y.iloc[tr], y.iloc[va]
        cat = CatBoostClassifier(
            iterations=3500,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=4,
            random_seed=42 + fold,
            verbose=False,
            early_stopping_rounds=180,
            allow_writing_files=False,
            eval_metric="Accuracy",
            task_type="CPU",
            thread_count=4,
        )
        cat.fit(
            Pool(X.iloc[tr], ytr, cat_features=string_cats),
            eval_set=Pool(X.iloc[va], yva, cat_features=string_cats),
            use_best_model=True,
        )
        oof[va, 0] = cat.predict_proba(X.iloc[va])[:, 1]
        pred[:, 0] += cat.predict_proba(Xt)[:, 1] / 5

        lgb = LGBMClassifier(
            n_estimators=4000,
            learning_rate=0.02,
            num_leaves=48,
            min_child_samples=30,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.2,
            reg_lambda=1.5,
            random_state=42 + fold,
            n_jobs=4,
        )
        lgb.fit(
            Xc.iloc[tr],
            ytr,
            eval_set=[(Xc.iloc[va], yva)],
            callbacks=[early_stopping(180), log_evaluation(0)],
        )
        oof[va, 1] = lgb.predict_proba(Xc.iloc[va])[:, 1]
        pred[:, 1] += lgb.predict_proba(Xtc)[:, 1] / 5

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
            random_state=42 + fold,
            n_jobs=4,
            tree_method="hist",
            early_stopping_rounds=180,
            device="cpu",
        )
        xgb.fit(Xc.iloc[tr], ytr, eval_set=[(Xc.iloc[va], yva)], verbose=False)
        oof[va, 2] = xgb.predict_proba(Xc.iloc[va])[:, 1]
        pred[:, 2] += xgb.predict_proba(Xtc)[:, 1] / 5
        print(
            f"fold {fold} cat={accuracy_score(yva, (oof[va, 0] >= 0.5).astype(int)):.4f} "
            f"lgb={accuracy_score(yva, (oof[va, 1] >= 0.5).astype(int)):.4f} "
            f"xgb={accuracy_score(yva, (oof[va, 2] >= 0.5).astype(int)):.4f}",
            flush=True,
        )

    best = {"acc": 0.0, "w": (0.5, 0.25, 0.25), "thr": 0.5}
    for wc in np.linspace(0.35, 0.7, 8):
        for wl in np.linspace(0.1, 0.4, 7):
            wx = 1.0 - wc - wl
            if wx < 0.05 or wx > 0.4:
                continue
            blend = wc * oof[:, 0] + wl * oof[:, 1] + wx * oof[:, 2]
            for thr in np.linspace(0.46, 0.54, 17):
                acc = accuracy_score(y, (blend >= thr).astype(int))
                if acc > best["acc"]:
                    best = {"acc": float(acc), "w": (float(wc), float(wl), float(wx)), "thr": float(thr)}

    print("best", best, flush=True)
    wc, wl, wx = best["w"]
    thr = best["thr"]
    test_p = wc * pred[:, 0] + wl * pred[:, 1] + wx * pred[:, 2]
    labels = (test_p >= thr).astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"PassengerId": ids, "Transported": labels})
    sub.to_csv(OUT / "submission_blend.csv", index=False)
    sub.to_csv(OUT / "submission.csv", index=False)
    meta = {"oof": best["acc"], "w": {"cat": wc, "lgb": wl, "xgb": wx}, "thr": thr}
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "meta_blend.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote submission_blend.csv OOF={best['acc']:.5f}", flush=True)
    return meta


if __name__ == "__main__":
    train_blend()
