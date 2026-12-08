"""Stronger CatBoost-heavy ensemble with seed averaging."""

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
N_SPLITS = 7
SEEDS = [42, 7, 2024]


def _prepare_matrix(X: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xc, Xt = X.copy(), X_test.copy()
    for c in [c for c in CAT_COLS if c in Xc.columns]:
        vals = pd.Categorical(pd.concat([Xc[c], Xt[c]], ignore_index=True))
        codes = vals.codes
        Xc[c] = codes[: len(Xc)]
        Xt[c] = codes[len(Xc) :]
    return Xc, Xt


def train_v2() -> dict:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, X_test, y = engineer(train, test)
    X_num, X_test_num = _prepare_matrix(X, X_test)
    cat_features = [c for c in CAT_COLS if c in X.columns]

    oof_cat = np.zeros(len(X))
    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    pred_cat = np.zeros(len(X_test))
    pred_lgb = np.zeros(len(X_test))
    pred_xgb = np.zeros(len(X_test))

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

            cat = CatBoostClassifier(
                iterations=4000,
                learning_rate=0.025,
                depth=6,
                l2_leaf_reg=5.0,
                random_strength=0.5,
                bagging_temperature=0.2,
                border_count=128,
                random_seed=seed + fold,
                verbose=False,
                loss_function="Logloss",
                eval_metric="Accuracy",
                early_stopping_rounds=250,
            )
            cat.fit(
                Pool(X.iloc[tr_idx], y_tr, cat_features=cat_features),
                eval_set=Pool(X.iloc[va_idx], y_va, cat_features=cat_features),
                use_best_model=True,
            )
            oof_cat[va_idx] += cat.predict_proba(X.iloc[va_idx])[:, 1] / len(SEEDS)
            pred_cat += cat.predict_proba(X_test)[:, 1] / (N_SPLITS * len(SEEDS))

            lgb = LGBMClassifier(
                n_estimators=4000,
                learning_rate=0.02,
                num_leaves=48,
                min_child_samples=35,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=1.5,
                random_state=seed + fold,
                n_jobs=-1,
            )
            lgb.fit(
                X_num.iloc[tr_idx],
                y_tr,
                eval_set=[(X_num.iloc[va_idx], y_va)],
                callbacks=[early_stopping(200), log_evaluation(0)],
            )
            oof_lgb[va_idx] += lgb.predict_proba(X_num.iloc[va_idx])[:, 1] / len(SEEDS)
            pred_lgb += lgb.predict_proba(X_test_num)[:, 1] / (N_SPLITS * len(SEEDS))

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
                n_jobs=-1,
                tree_method="hist",
                early_stopping_rounds=200,
            )
            xgb.fit(
                X_num.iloc[tr_idx],
                y_tr,
                eval_set=[(X_num.iloc[va_idx], y_va)],
                verbose=False,
            )
            oof_xgb[va_idx] += xgb.predict_proba(X_num.iloc[va_idx])[:, 1] / len(SEEDS)
            pred_xgb += xgb.predict_proba(X_test_num)[:, 1] / (N_SPLITS * len(SEEDS))

            print(
                f"seed={seed} fold={fold} "
                f"cat={accuracy_score(y_va,(cat.predict_proba(X.iloc[va_idx])[:,1]>=0.5).astype(int)):.4f}"
            )

    best = {"w": (0.2, 0.3, 0.5), "acc": 0.0, "thr": 0.5}
    for w_lgb in np.linspace(0.1, 0.4, 7):
        for w_xgb in np.linspace(0.1, 0.4, 7):
            w_cat = 1.0 - w_lgb - w_xgb
            if w_cat < 0.3:
                continue
            blend = w_lgb * oof_lgb + w_xgb * oof_xgb + w_cat * oof_cat
            for thr in np.linspace(0.46, 0.54, 17):
                acc = accuracy_score(y, (blend >= thr).astype(int))
                if acc > best["acc"]:
                    best = {"w": (w_lgb, w_xgb, w_cat), "acc": acc, "thr": float(thr)}

    w_lgb, w_xgb, w_cat = best["w"]
    thr = best["thr"]
    print(
        f"OOF lgb={accuracy_score(y,(oof_lgb>=0.5).astype(int)):.5f} "
        f"xgb={accuracy_score(y,(oof_xgb>=0.5).astype(int)):.5f} "
        f"cat={accuracy_score(y,(oof_cat>=0.5).astype(int)):.5f}"
    )
    print(f"best blend={best['w']} thr={thr:.3f} OOF={best['acc']:.5f}")

    test_blend = w_lgb * pred_lgb + w_xgb * pred_xgb + w_cat * pred_cat
    labels = (test_blend >= thr).astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    sub_path = OUT / "submission_v2.csv"
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(sub_path, index=False)
    # also overwrite main submission
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(OUT / "submission.csv", index=False)

    meta = {
        "oof_acc": best["acc"],
        "weights": {"lgb": w_lgb, "xgb": w_xgb, "cat": w_cat},
        "threshold": thr,
        "seeds": SEEDS,
        "folds": N_SPLITS,
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "meta_v2.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {sub_path}")
    return meta


if __name__ == "__main__":
    train_v2()
