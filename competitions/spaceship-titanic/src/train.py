"""Train GBDT ensemble for Spaceship Titanic and write submission."""

from __future__ import annotations

import json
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
N_SPLITS = 5
SEED = 42


def _prepare_matrix(X: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label-encode categoricals jointly so train/test codes align."""
    Xc = X.copy()
    Xt = X_test.copy()
    cats = [c for c in CAT_COLS if c in Xc.columns]
    for c in cats:
        vals = pd.Categorical(pd.concat([Xc[c], Xt[c]], ignore_index=True))
        codes = vals.codes
        Xc[c] = codes[: len(Xc)]
        Xt[c] = codes[len(Xc) :]
    return Xc, Xt


def train_ensemble(tune: bool = False) -> dict:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()

    X, X_test, y = engineer(train, test)
    X_num, X_test_num = _prepare_matrix(X, X_test)

    # CatBoost uses original string cats
    cat_features = [c for c in CAT_COLS if c in X.columns]

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof = {
        "lgb": np.zeros(len(X)),
        "xgb": np.zeros(len(X)),
        "cat": np.zeros(len(X)),
    }
    pred = {
        "lgb": np.zeros(len(X_test)),
        "xgb": np.zeros(len(X_test)),
        "cat": np.zeros(len(X_test)),
    }

    lgb_params = dict(
        n_estimators=5000,
        learning_rate=0.02,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=-1,
    )
    xgb_params = dict(
        n_estimators=5000,
        learning_rate=0.02,
        max_depth=6,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
        early_stopping_rounds=200,
    )
    cat_params = dict(
        iterations=5000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=4.0,
        random_seed=SEED,
        verbose=False,
        loss_function="Logloss",
        eval_metric="Accuracy",
        early_stopping_rounds=200,
    )

    fold_scores = []
    MODELS.mkdir(parents=True, exist_ok=True)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        # LightGBM
        lgb = LGBMClassifier(**lgb_params)
        lgb.fit(
            X_num.iloc[tr_idx],
            y_tr,
            eval_set=[(X_num.iloc[va_idx], y_va)],
            callbacks=[early_stopping(200), log_evaluation(0)],
        )
        oof["lgb"][va_idx] = lgb.predict_proba(X_num.iloc[va_idx])[:, 1]
        pred["lgb"] += lgb.predict_proba(X_test_num)[:, 1] / N_SPLITS

        # XGBoost
        xgb = XGBClassifier(**xgb_params)
        xgb.fit(
            X_num.iloc[tr_idx],
            y_tr,
            eval_set=[(X_num.iloc[va_idx], y_va)],
            verbose=False,
        )
        # manual early stop via best_iteration if available
        oof["xgb"][va_idx] = xgb.predict_proba(X_num.iloc[va_idx])[:, 1]
        pred["xgb"] += xgb.predict_proba(X_test_num)[:, 1] / N_SPLITS

        # CatBoost
        cat = CatBoostClassifier(**cat_params)
        train_pool = Pool(X.iloc[tr_idx], y_tr, cat_features=cat_features)
        valid_pool = Pool(X.iloc[va_idx], y_va, cat_features=cat_features)
        cat.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        oof["cat"][va_idx] = cat.predict_proba(X.iloc[va_idx])[:, 1]
        pred["cat"] += cat.predict_proba(X_test)[:, 1] / N_SPLITS

        blend_va = (oof["lgb"][va_idx] + oof["xgb"][va_idx] + oof["cat"][va_idx]) / 3
        acc = accuracy_score(y_va, (blend_va >= 0.5).astype(int))
        fold_scores.append(acc)
        print(f"fold {fold}: blend_acc={acc:.5f}")

    # Optimize blend weights on OOF
    best = {"w": (1 / 3, 1 / 3, 1 / 3), "acc": 0.0, "thr": 0.5}
    for w_lgb in np.linspace(0.2, 0.5, 7):
        for w_xgb in np.linspace(0.2, 0.5, 7):
            w_cat = 1.0 - w_lgb - w_xgb
            if w_cat < 0.15:
                continue
            blend = w_lgb * oof["lgb"] + w_xgb * oof["xgb"] + w_cat * oof["cat"]
            for thr in np.linspace(0.45, 0.55, 11):
                acc = accuracy_score(y, (blend >= thr).astype(int))
                if acc > best["acc"]:
                    best = {"w": (w_lgb, w_xgb, w_cat), "acc": acc, "thr": float(thr)}

    w_lgb, w_xgb, w_cat = best["w"]
    thr = best["thr"]
    print(
        f"OOF lgb={accuracy_score(y,(oof['lgb']>=0.5).astype(int)):.5f} "
        f"xgb={accuracy_score(y,(oof['xgb']>=0.5).astype(int)):.5f} "
        f"cat={accuracy_score(y,(oof['cat']>=0.5).astype(int)):.5f}"
    )
    print(f"best blend weights lgb/xgb/cat={w_lgb:.3f}/{w_xgb:.3f}/{w_cat:.3f} thr={thr:.3f} OOF={best['acc']:.5f}")
    print(f"mean fold blend={np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")

    test_blend = w_lgb * pred["lgb"] + w_xgb * pred["xgb"] + w_cat * pred["cat"]
    labels = (test_blend >= thr).astype(bool)

    OUT.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"PassengerId": ids, "Transported": labels})
    sub_path = OUT / "submission.csv"
    sub.to_csv(sub_path, index=False)

    meta = {
        "oof_acc": best["acc"],
        "fold_mean": float(np.mean(fold_scores)),
        "fold_std": float(np.std(fold_scores)),
        "weights": {"lgb": w_lgb, "xgb": w_xgb, "cat": w_cat},
        "threshold": thr,
        "n_features": int(X.shape[1]),
        "features": list(X.columns),
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {sub_path} rows={len(sub)}")
    return meta


if __name__ == "__main__":
    train_ensemble()
