"""Fast shallow LightGBM-only trainer for quick LB submit."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .features import CAT_COLS, ORD_CATS, cat_feature_names, engineer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"

N_SPLITS = int(os.environ.get("S6E12_FOLDS", "5"))
SEED = int(os.environ.get("S6E12_SEEDS", "42").split(",")[0])
THREADS = int(os.environ.get("S6E12_THREADS", "8"))
FE_MODE = os.environ.get("S6E12_FE", "base")
TAG = os.environ.get("S6E12_TAG", "lgb")
USE_ORIG = os.environ.get("S6E12_ORIG", "1") == "1"


def _encode_with_levels(
    frames: list[pd.DataFrame], cat_cols: list[str]
) -> list[pd.DataFrame]:
    out = [f.copy() for f in frames]
    for c in cat_cols:
        vals = pd.Categorical(pd.concat([f[c] for f in out], ignore_index=True))
        codes = vals.codes.astype(np.int32)
        i = 0
        for f in out:
            n = len(f)
            f[c] = codes[i : i + n]
            i += n
    for f in out:
        for c in f.columns:
            if c not in cat_cols:
                f[c] = pd.to_numeric(f[c], errors="coerce").fillna(0).astype(np.float32)
    return out


def _load_original(columns: list[str]) -> tuple[pd.DataFrame, pd.Series] | None:
    path = DATA / "original_2026" / "employee_attrition_hr_2026.csv"
    if not path.exists():
        return None
    o = pd.read_csv(path)
    y = (o["attrition"].astype(str) == "Yes").astype(int)
    o = o.drop(columns=["attrition", "employee_id"], errors="ignore")
    if "uses_ai_tools_at_work" in o.columns:
        o["uses_ai_tools_at_work"] = o["uses_ai_tools_at_work"].astype(str)
    for c in CAT_COLS + ORD_CATS:
        if c in o.columns:
            o[c] = o[c].astype(str)
    for c in columns:
        if c not in o.columns:
            o[c] = "0" if c in CAT_COLS + ORD_CATS else 0
    return o[columns], y


def train() -> dict:
    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")
    ids = test_df["id"].copy()

    X, X_test, y = engineer(train_df, test_df, mode=FE_MODE)
    cat_cols = cat_feature_names(X)

    orig_pack = _load_original(list(X.columns)) if USE_ORIG else None
    frames = [X, X_test]
    if orig_pack is not None:
        frames.append(orig_pack[0])
        print(f"original rows={len(orig_pack[0])} will append to each train fold", flush=True)

    encoded = _encode_with_levels(frames, cat_cols)
    Xc, Xtc = encoded[0], encoded[1]
    Xo = encoded[2] if orig_pack is not None else None
    yo = orig_pack[1] if orig_pack is not None else None

    print(f"tag={TAG} fe={FE_MODE} features={Xc.shape[1]} folds={N_SPLITS}", flush=True)

    oof = np.zeros(len(Xc))
    pred = np.zeros(len(Xtc))
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (tr, va) in enumerate(skf.split(Xc, y), 1):
        Xtr, ytr = Xc.iloc[tr], y.iloc[tr]
        if Xo is not None:
            Xtr = pd.concat([Xtr, Xo], ignore_index=True)
            ytr = pd.concat([ytr, yo], ignore_index=True)

        model = LGBMClassifier(
            n_estimators=15000,
            learning_rate=0.02,
            num_leaves=5,
            min_child_samples=300,
            subsample=0.8,
            colsample_bytree=0.34,
            reg_alpha=4.0,
            reg_lambda=1.0,
            objective="binary",
            random_state=SEED + fold,
            n_jobs=THREADS,
            verbosity=-1,
            deterministic=True,
            force_row_wise=True,
        )
        model.fit(
            Xtr,
            ytr,
            eval_set=[(Xc.iloc[va], y.iloc[va])],
            eval_metric="auc",
            callbacks=[early_stopping(200), log_evaluation(0)],
        )
        oof[va] = model.predict_proba(Xc.iloc[va])[:, 1]
        pred += model.predict_proba(Xtc)[:, 1] / N_SPLITS
        print(
            f"fold={fold} lgb={roc_auc_score(y.iloc[va], oof[va]):.5f} best={model.best_iteration_}",
            flush=True,
        )

    auc = float(roc_auc_score(y, oof))
    print(f"OOF lgb AUC={auc:.5f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": ids, "attrition": pred})
    sub.to_csv(OUT / "submission.csv", index=False)
    sub.to_csv(OUT / f"submission_{TAG}.csv", index=False)
    np.save(MODELS / f"oof_{TAG}.npy", oof)
    np.save(MODELS / f"pred_{TAG}.npy", pred)
    meta = {"tag": TAG, "fe": FE_MODE, "oof_auc": auc, "orig": USE_ORIG, "folds": N_SPLITS}
    (MODELS / f"meta_{TAG}.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote submissions/submission_{TAG}.csv", flush=True)
    return meta


if __name__ == "__main__":
    train()
