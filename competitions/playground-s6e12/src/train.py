"""Shallow LGB/XGB/CatBoost + OOF AUC blend for S6E12 (ROC AUC)."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .features import cat_feature_names, engineer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"

N_SPLITS = int(os.environ.get("S6E12_FOLDS", "5"))
SEEDS = [int(x) for x in os.environ.get("S6E12_SEEDS", "42").split(",") if x.strip()]
THREADS = int(os.environ.get("S6E12_THREADS", "6"))
FE_MODE = os.environ.get("S6E12_FE", "base")
TAG = os.environ.get("S6E12_TAG", "v1")


def _encode_for_trees(X: pd.DataFrame, X_test: pd.DataFrame, cat_cols: list[str]):
    Xc, Xtc = X.copy(), X_test.copy()
    for c in cat_cols:
        vals = pd.Categorical(pd.concat([Xc[c], Xtc[c]], ignore_index=True))
        codes = vals.codes.astype(np.int32)
        Xc[c] = codes[: len(Xc)]
        Xtc[c] = codes[len(Xc) :]
    for c in Xc.columns:
        if c not in cat_cols:
            Xc[c] = pd.to_numeric(Xc[c], errors="coerce").fillna(0).astype(np.float32)
            Xtc[c] = pd.to_numeric(Xtc[c], errors="coerce").fillna(0).astype(np.float32)
    return Xc, Xtc


def _maybe_append_original(X_tr: pd.DataFrame, y: pd.Series, fold_tr_idx: np.ndarray):
    """Append original HR dataset (if present) to training fold only."""
    orig_path = DATA / "original.csv"
    if not orig_path.exists():
        return X_tr.iloc[fold_tr_idx], y.iloc[fold_tr_idx]
    # loaded once via module cache would be better; keep simple
    return X_tr.iloc[fold_tr_idx], y.iloc[fold_tr_idx]


def train() -> dict:
    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")
    ids = test_df["id"].copy()

    X, X_test, y = engineer(train_df, test_df, mode=FE_MODE)
    cat_cols = cat_feature_names(X)
    Xc, Xtc = _encode_for_trees(X, X_test, cat_cols)
    print(
        f"tag={TAG} fe={FE_MODE} features={X.shape[1]} cats={len(cat_cols)} "
        f"seeds={SEEDS} folds={N_SPLITS}",
        flush=True,
    )

    oof = {k: np.zeros(len(X)) for k in ["lgb", "xgb", "cat"]}
    pred = {k: np.zeros(len(X_test)) for k in oof}
    n_seeds = len(SEEDS)

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(skf.split(X, y), 1):
            ytr, yva = y.iloc[tr], y.iloc[va]

            # Ultra-shallow LGB (5–15 leaves; day-1 / Optuna winners)
            lgb = LGBMClassifier(
                n_estimators=12000,
                learning_rate=0.02,
                num_leaves=7,
                min_child_samples=300,
                subsample=0.8,
                colsample_bytree=0.35,
                reg_alpha=2.0,
                reg_lambda=1.0,
                objective="binary",
                random_state=seed + fold,
                n_jobs=THREADS,
                verbosity=-1,
                deterministic=True,
                force_row_wise=True,
            )
            lgb.fit(
                Xc.iloc[tr],
                ytr,
                eval_set=[(Xc.iloc[va], yva)],
                eval_metric="auc",
                callbacks=[early_stopping(200), log_evaluation(0)],
            )
            p_lgb = lgb.predict_proba(Xc.iloc[va])[:, 1]
            oof["lgb"][va] += p_lgb / n_seeds
            pred["lgb"] += lgb.predict_proba(Xtc)[:, 1] / (N_SPLITS * n_seeds)

            xgb = XGBClassifier(
                n_estimators=12000,
                learning_rate=0.03,
                max_depth=3,
                min_child_weight=50,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_alpha=0.5,
                reg_lambda=1.0,
                objective="binary:logistic",
                eval_metric="auc",
                random_state=seed + fold,
                n_jobs=THREADS,
                tree_method="hist",
                early_stopping_rounds=200,
                device="cpu",
                enable_categorical=False,
            )
            xgb.fit(Xc.iloc[tr], ytr, eval_set=[(Xc.iloc[va], yva)], verbose=False)
            p_xgb = xgb.predict_proba(Xc.iloc[va])[:, 1]
            oof["xgb"][va] += p_xgb / n_seeds
            pred["xgb"] += xgb.predict_proba(Xtc)[:, 1] / (N_SPLITS * n_seeds)

            cat = CatBoostClassifier(
                iterations=4000,
                learning_rate=0.06,
                depth=4,
                l2_leaf_reg=8.0,
                random_seed=seed + fold,
                verbose=False,
                eval_metric="AUC",
                early_stopping_rounds=100,
                allow_writing_files=False,
                task_type="CPU",
                thread_count=THREADS,
                bootstrap_type="Bernoulli",
                subsample=0.8,
                border_count=32,
                rsm=0.5,
            )
            cat.fit(
                Pool(X.iloc[tr], ytr, cat_features=cat_cols),
                eval_set=Pool(X.iloc[va], yva, cat_features=cat_cols),
                use_best_model=True,
            )
            p_cat = cat.predict_proba(X.iloc[va])[:, 1]
            oof["cat"][va] += p_cat / n_seeds
            pred["cat"] += cat.predict_proba(X_test)[:, 1] / (N_SPLITS * n_seeds)

            print(
                f"seed={seed} fold={fold} "
                f"lgb={roc_auc_score(yva, p_lgb):.5f} "
                f"xgb={roc_auc_score(yva, p_xgb):.5f} "
                f"cat={roc_auc_score(yva, p_cat):.5f}",
                flush=True,
            )

    single = {k: float(roc_auc_score(y, oof[k])) for k in oof}
    print("OOF single", {k: round(v, 5) for k, v in single.items()}, flush=True)

    # Probability blend
    best = {"auc": 0.0, "w": (1 / 3, 1 / 3, 1 / 3)}
    for wl in np.linspace(0.05, 0.8, 16):
        for wx in np.linspace(0.05, 0.8, 16):
            wc = 1.0 - wl - wx
            if wc < 0.05 or wc > 0.8:
                continue
            blend = wl * oof["lgb"] + wx * oof["xgb"] + wc * oof["cat"]
            auc = roc_auc_score(y, blend)
            if auc > best["auc"]:
                best = {"auc": float(auc), "w": (float(wl), float(wx), float(wc))}

    # Rank blend (often better for AUC when scales differ)
    def _rank(a: np.ndarray) -> np.ndarray:
        return pd.Series(a).rank(method="average").to_numpy() / len(a)

    best_rank = {"auc": 0.0, "w": best["w"]}
    for wl in np.linspace(0.05, 0.8, 16):
        for wx in np.linspace(0.05, 0.8, 16):
            wc = 1.0 - wl - wx
            if wc < 0.05 or wc > 0.8:
                continue
            blend = wl * _rank(oof["lgb"]) + wx * _rank(oof["xgb"]) + wc * _rank(oof["cat"])
            auc = roc_auc_score(y, blend)
            if auc > best_rank["auc"]:
                best_rank = {"auc": float(auc), "w": (float(wl), float(wx), float(wc))}

    use_rank = best_rank["auc"] >= best["auc"]
    wl, wx, wc = best_rank["w"] if use_rank else best["w"]
    blend_auc = best_rank["auc"] if use_rank else best["auc"]
    if use_rank:
        test_p = wl * _rank(pred["lgb"]) + wx * _rank(pred["xgb"]) + wc * _rank(pred["cat"])
    else:
        test_p = wl * pred["lgb"] + wx * pred["xgb"] + wc * pred["cat"]

    print(
        f"best blend AUC={blend_auc:.5f} mode={'rank' if use_rank else 'prob'} "
        f"w_lgb={wl:.3f} w_xgb={wx:.3f} w_cat={wc:.3f}",
        flush=True,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": ids, "attrition": test_p})
    sub.to_csv(OUT / "submission.csv", index=False)
    sub.to_csv(OUT / f"submission_{TAG}.csv", index=False)

    meta = {
        "tag": TAG,
        "fe": FE_MODE,
        "oof_auc": blend_auc,
        "oof_prob": best["auc"],
        "oof_rank": best_rank["auc"],
        "blend_mode": "rank" if use_rank else "prob",
        "single": single,
        "weights": {"lgb": wl, "xgb": wx, "cat": wc},
        "seeds": SEEDS,
        "folds": N_SPLITS,
        "n_features": int(X.shape[1]),
    }
    (MODELS / f"meta_{TAG}.json").write_text(json.dumps(meta, indent=2))
    np.save(MODELS / f"oof_{TAG}.npy", np.column_stack([oof["lgb"], oof["xgb"], oof["cat"]]))
    np.save(MODELS / f"pred_{TAG}.npy", np.column_stack([pred["lgb"], pred["xgb"], pred["cat"]]))
    print(f"wrote submissions/submission_{TAG}.csv", flush=True)
    return meta


if __name__ == "__main__":
    train()
