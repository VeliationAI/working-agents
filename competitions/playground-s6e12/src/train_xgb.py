"""Fast shallow XGBoost-only trainer."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .features import cat_feature_names, engineer
from .train_lgb import _encode_with_levels, _load_original

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"

N_SPLITS = int(os.environ.get("S6E12_FOLDS", "5"))
SEED = int(os.environ.get("S6E12_SEEDS", "42").split(",")[0])
THREADS = int(os.environ.get("S6E12_THREADS", "8"))
FE_MODE = os.environ.get("S6E12_FE", "base")
TAG = os.environ.get("S6E12_TAG", "xgb")
USE_ORIG = os.environ.get("S6E12_ORIG", "1") == "1"


def train() -> dict:
    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")
    ids = test_df["id"].copy()
    X, X_test, y = engineer(train_df, test_df, mode=FE_MODE)
    cat_cols = cat_feature_names(X)

    orig_pack = _load_original(list(X.columns)) if USE_ORIG else None
    frames = [X, X_test] + ([orig_pack[0]] if orig_pack else [])
    encoded = _encode_with_levels(frames, cat_cols)
    Xc, Xtc = encoded[0], encoded[1]
    Xo = encoded[2] if orig_pack else None
    yo = orig_pack[1] if orig_pack else None
    print(f"tag={TAG} fe={FE_MODE} features={Xc.shape[1]}", flush=True)

    oof = np.zeros(len(Xc))
    pred = np.zeros(len(Xtc))
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(skf.split(Xc, y), 1):
        Xtr, ytr = Xc.iloc[tr], y.iloc[tr]
        if Xo is not None:
            Xtr = pd.concat([Xtr, Xo], ignore_index=True)
            ytr = pd.concat([ytr, yo], ignore_index=True)
        model = XGBClassifier(
            n_estimators=12000,
            learning_rate=0.03,
            max_depth=2,
            min_child_weight=50,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_alpha=0.5,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=SEED + fold,
            n_jobs=THREADS,
            tree_method="hist",
            early_stopping_rounds=200,
            device="cpu",
        )
        model.fit(Xtr, ytr, eval_set=[(Xc.iloc[va], y.iloc[va])], verbose=False)
        oof[va] = model.predict_proba(Xc.iloc[va])[:, 1]
        pred += model.predict_proba(Xtc)[:, 1] / N_SPLITS
        print(f"fold={fold} xgb={roc_auc_score(y.iloc[va], oof[va]):.5f}", flush=True)

    auc = float(roc_auc_score(y, oof))
    print(f"OOF xgb AUC={auc:.5f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "attrition": pred}).to_csv(OUT / f"submission_{TAG}.csv", index=False)
    np.save(MODELS / f"oof_{TAG}.npy", oof)
    np.save(MODELS / f"pred_{TAG}.npy", pred)
    (MODELS / f"meta_{TAG}.json").write_text(json.dumps({"oof_auc": auc, "tag": TAG}, indent=2))
    return {"oof_auc": auc}


if __name__ == "__main__":
    train()
