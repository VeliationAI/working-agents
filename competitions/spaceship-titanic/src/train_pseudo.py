"""Pseudo-label high-confidence test rows on top of v2-style CPU ensemble."""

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
HI, LO = 0.92, 0.08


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
    return Xc, Xt


def _blend_train(X, X_num, y, X_test, X_test_num, cat_features, seeds, n_splits):
    oof_cat = np.zeros(len(X))
    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    pred_cat = np.zeros(len(X_test))
    pred_lgb = np.zeros(len(X_test))
    pred_xgb = np.zeros(len(X_test))
    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
            cat = CatBoostClassifier(
                iterations=4500,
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
            )
            cat.fit(
                Pool(X.iloc[tr_idx], y_tr, cat_features=cat_features),
                eval_set=Pool(X.iloc[va_idx], y_va, cat_features=cat_features),
                use_best_model=True,
            )
            oof_cat[va_idx] += cat.predict_proba(X.iloc[va_idx])[:, 1] / len(seeds)
            pred_cat += cat.predict_proba(X_test)[:, 1] / (n_splits * len(seeds))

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
                n_jobs=-1,
            )
            lgb.fit(
                X_num.iloc[tr_idx],
                y_tr,
                eval_set=[(X_num.iloc[va_idx], y_va)],
                callbacks=[early_stopping(200), log_evaluation(0)],
            )
            oof_lgb[va_idx] += lgb.predict_proba(X_num.iloc[va_idx])[:, 1] / len(seeds)
            pred_lgb += lgb.predict_proba(X_test_num)[:, 1] / (n_splits * len(seeds))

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
                device="cpu",
            )
            xgb.fit(
                X_num.iloc[tr_idx],
                y_tr,
                eval_set=[(X_num.iloc[va_idx], y_va)],
                verbose=False,
            )
            oof_xgb[va_idx] += xgb.predict_proba(X_num.iloc[va_idx])[:, 1] / len(seeds)
            pred_xgb += xgb.predict_proba(X_test_num)[:, 1] / (n_splits * len(seeds))
            print(
                f"seed={seed} fold={fold} "
                f"cat={accuracy_score(y_va,(cat.predict_proba(X.iloc[va_idx])[:,1]>=0.5).astype(int)):.4f}",
                flush=True,
            )
    return oof_lgb, oof_xgb, oof_cat, pred_lgb, pred_xgb, pred_cat


def _best_blend(oof_lgb, oof_xgb, oof_cat, y):
    best = {"w": (0.15, 0.35, 0.5), "acc": 0.0, "thr": 0.5}
    for w_lgb in np.linspace(0.05, 0.4, 8):
        for w_xgb in np.linspace(0.05, 0.45, 9):
            w_cat = 1.0 - w_lgb - w_xgb
            if w_cat < 0.25:
                continue
            blend = w_lgb * oof_lgb + w_xgb * oof_xgb + w_cat * oof_cat
            for thr in np.linspace(0.45, 0.55, 21):
                acc = accuracy_score(y, (blend >= thr).astype(int))
                if acc > best["acc"]:
                    best = {"w": (w_lgb, w_xgb, w_cat), "acc": float(acc), "thr": float(thr)}
    return best


def train_pseudo() -> dict:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, X_test, y = engineer(train, test)
    X_num, X_test_num = _prepare_matrix(X, X_test)
    cat_features = [c for c in STRING_CATS if c in X.columns]

    print("=== stage1 base ensemble ===", flush=True)
    oof_lgb, oof_xgb, oof_cat, pred_lgb, pred_xgb, pred_cat = _blend_train(
        X, X_num, y, X_test, X_test_num, cat_features, SEEDS, N_SPLITS
    )
    best = _best_blend(oof_lgb, oof_xgb, oof_cat, y)
    w_lgb, w_xgb, w_cat = best["w"]
    thr = best["thr"]
    test_prob = w_lgb * pred_lgb + w_xgb * pred_xgb + w_cat * pred_cat
    print(f"stage1 OOF={best['acc']:.5f} thr={thr:.3f} w={best['w']}", flush=True)

    # Pseudo-label confident test rows and retrain once
    mask = (test_prob >= HI) | (test_prob <= LO)
    print(f"pseudo rows={int(mask.sum())} / {len(mask)}", flush=True)
    if mask.sum() < 200:
        labels = (test_prob >= thr).astype(bool)
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / "submission_pseudo.csv"
        pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(path, index=False)
        pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(OUT / "submission.csv", index=False)
        meta = {"oof_acc": best["acc"], "stage": 1, "pseudo_rows": int(mask.sum()), "threshold": thr}
        (MODELS / "meta_pseudo.json").write_text(json.dumps(meta, indent=2))
        return meta

    y_pseudo = (test_prob[mask] >= 0.5).astype(int)
    X_aug = pd.concat([X, X_test.loc[mask].reset_index(drop=True)], ignore_index=True)
    y_aug = pd.concat([y, pd.Series(y_pseudo)], ignore_index=True)
    X_num_aug, X_test_num2 = _prepare_matrix(X_aug, X_test)
    # Re-encode original test against augmented train cats via prepare on X_aug/X_test

    print("=== stage2 with pseudo labels ===", flush=True)
    # Use fewer seeds for speed on stage2
    seeds2 = [42, 7, 2024]
    _, _, _, p_lgb, p_xgb, p_cat = _blend_train(
        X_aug, X_num_aug, y_aug, X_test, X_test_num2, cat_features, seeds2, 5
    )
    # Keep stage1 blend weights; retune threshold on stage1 OOF only (no leakage from pseudo)
    test_prob2 = w_lgb * p_lgb + w_xgb * p_xgb + w_cat * p_cat
    # Blend stage1 and stage2 test probs
    final = 0.55 * test_prob + 0.45 * test_prob2
    best_thr = thr
    best_acc = best["acc"]
    # threshold only retuned on original OOF blend
    oof_blend = w_lgb * oof_lgb + w_xgb * oof_xgb + w_cat * oof_cat
    for t in np.linspace(0.45, 0.55, 41):
        acc = accuracy_score(y, (oof_blend >= t).astype(int))
        if acc >= best_acc:
            best_acc = acc
            best_thr = float(t)

    labels = (final >= best_thr).astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "submission_pseudo.csv"
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(path, index=False)
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(OUT / "submission.csv", index=False)
    meta = {
        "oof_acc": float(best_acc),
        "stage1_oof": best["acc"],
        "weights": {"lgb": w_lgb, "xgb": w_xgb, "cat": w_cat},
        "threshold": best_thr,
        "pseudo_rows": int(mask.sum()),
        "stage1_2_mix": [0.55, 0.45],
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "meta_pseudo.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {path} OOF~={best_acc:.5f} thr={best_thr:.3f}", flush=True)
    return meta


if __name__ == "__main__":
    train_pseudo()
