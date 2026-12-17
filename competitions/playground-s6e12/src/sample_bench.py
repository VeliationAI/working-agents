"""Fast stratified-sample bench for the same recipes we use on full data.

Env:
  S6E12_SAMPLE_N   rows (default 80000)
  S6E12_FOLDS      default 3 for speed
  S6E12_THREADS    default 8
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from .features import cat_feature_names, engineer
from .train_lgb import _encode_with_levels

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
SUPER = DATA / "oof_banks" / "s6e12-oof-super-bank"
BANK16 = DATA / "oof_banks" / "s6e12-oof-test-predictions-16-models-one-split"

N = int(os.environ.get("S6E12_SAMPLE_N", "80000"))
FOLDS = int(os.environ.get("S6E12_FOLDS", "3"))
THREADS = int(os.environ.get("S6E12_THREADS", "8"))
SEED = 42


def _sample(train: pd.DataFrame) -> pd.DataFrame:
    y = (train["attrition"].astype(str) == "Yes").astype(int)
    if len(train) <= N:
        return train.reset_index(drop=True)
    _, keep = train_test_split(
        train, test_size=N / len(train), stratify=y, random_state=SEED
    )
    return keep.reset_index(drop=True)


def _oof_trees(Xc: pd.DataFrame, X_raw: pd.DataFrame, y: pd.Series, cat_cols: list[str], cat_idx: list[int]):
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    oof = {k: np.zeros(len(y)) for k in ("lgb", "xgb", "cat")}
    for fold, (tr, va) in enumerate(skf.split(Xc, y), 1):
        t0 = time.time()
        lgb = LGBMClassifier(
            n_estimators=4000,
            learning_rate=0.05,
            num_leaves=5,
            min_child_samples=100,
            subsample=0.8,
            colsample_bytree=0.34,
            reg_alpha=4.0,
            reg_lambda=1.0,
            objective="binary",
            random_state=SEED + fold,
            n_jobs=THREADS,
            verbosity=-1,
        )
        lgb.fit(
            Xc.iloc[tr],
            y.iloc[tr],
            eval_set=[(Xc.iloc[va], y.iloc[va])],
            eval_metric="auc",
            callbacks=[early_stopping(100), log_evaluation(0)],
        )
        oof["lgb"][va] = lgb.predict_proba(Xc.iloc[va])[:, 1]

        xgb = XGBClassifier(
            n_estimators=4000,
            learning_rate=0.05,
            max_depth=2,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.5,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=SEED + fold,
            n_jobs=THREADS,
            tree_method="hist",
            device="cuda",
            early_stopping_rounds=100,
        )
        try:
            xgb.fit(Xc.iloc[tr], y.iloc[tr], eval_set=[(Xc.iloc[va], y.iloc[va])], verbose=False)
        except Exception:
            xgb.set_params(device="cpu")
            xgb.fit(Xc.iloc[tr], y.iloc[tr], eval_set=[(Xc.iloc[va], y.iloc[va])], verbose=False)
        oof["xgb"][va] = xgb.predict_proba(Xc.iloc[va])[:, 1]

        cat = CatBoostClassifier(
            iterations=2500,
            learning_rate=0.08,
            depth=4,
            l2_leaf_reg=10.0,
            random_seed=SEED + fold,
            verbose=False,
            eval_metric="Logloss",
            early_stopping_rounds=100,
            allow_writing_files=False,
            task_type=os.environ.get("S6E12_CAT_TASK", "GPU"),
            devices="0",
            thread_count=THREADS,
            bootstrap_type="Bernoulli",
            subsample=0.8,
        )
        try:
            cat.fit(
                Pool(X_raw.iloc[tr], y.iloc[tr], cat_features=cat_idx),
                eval_set=Pool(X_raw.iloc[va], y.iloc[va], cat_features=cat_idx),
                use_best_model=True,
            )
        except Exception:
            cat = CatBoostClassifier(
                iterations=2500,
                learning_rate=0.08,
                depth=4,
                random_seed=SEED + fold,
                verbose=False,
                eval_metric="AUC",
                early_stopping_rounds=100,
                allow_writing_files=False,
                task_type="CPU",
                thread_count=THREADS,
            )
            cat.fit(
                Pool(X_raw.iloc[tr], y.iloc[tr], cat_features=cat_idx),
                eval_set=Pool(X_raw.iloc[va], y.iloc[va], cat_features=cat_idx),
                use_best_model=True,
            )
        oof["cat"][va] = cat.predict_proba(X_raw.iloc[va])[:, 1]
        print(
            f"fold={fold} "
            f"lgb={roc_auc_score(y.iloc[va], oof['lgb'][va]):.5f} "
            f"xgb={roc_auc_score(y.iloc[va], oof['xgb'][va]):.5f} "
            f"cat={roc_auc_score(y.iloc[va], oof['cat'][va]):.5f} "
            f"({time.time()-t0:.0f}s)",
            flush=True,
        )
    return {k: float(roc_auc_score(y, v)) for k, v in oof.items()}, oof


def _public_oof_on_ids(ids: pd.Series, y: np.ndarray) -> dict:
    out = {}
    # Super-Bank stack
    sb = 1 / (1 + np.exp(-np.clip(np.load(SUPER / "stack" / "stack_oof_logit.npy"), -50, 50)))
    train_ids = pd.read_csv(DATA / "train.csv", usecols=["id"])["id"]
    idx = pd.Index(train_ids).get_indexer(ids)
    out["super_stack"] = float(roc_auc_score(y, sb[idx]))

    o133 = pd.read_parquet(BANK16 / "stack133_oof.parquet").set_index("id")
    cols = [c for c in o133.columns if c.startswith("stack133")]
    out["stack133"] = float(roc_auc_score(y, o133.loc[ids, cols].mean(axis=1)))

    # rank blend like playbook
    a = pd.Series(sb[idx]).rank(method="average").to_numpy()
    b = o133.loc[ids, cols].mean(axis=1).rank(method="average").to_numpy()
    out["super_s133_r96"] = float(roc_auc_score(y, 0.96 * a + 0.04 * b))
    return out


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA / "train.csv")
    sample = _sample(train)
    print(f"sample_n={len(sample)} folds={FOLDS}", flush=True)

    # dummy test = sample head for engineer API
    dummy_test = sample.drop(columns=["attrition"]).head(100).copy()
    if "id" not in dummy_test.columns:
        dummy_test["id"] = np.arange(len(dummy_test))
    X, _, y = engineer(sample, dummy_test, mode="base")
    # engineer returns train part only matching sample length when test concat — fix: re-engineer properly
    te = sample.drop(columns=["attrition"]).copy()
    X, X_te, y = engineer(sample, te, mode="base")
    cat_cols = cat_feature_names(X)
    Xc, _ = _encode_with_levels([X, X_te], cat_cols)

    # raw strings for catboost tokens
    X_raw = X.copy()
    for c in cat_cols:
        X_raw[c] = X_raw[c].astype(str)
    cat_idx = [X_raw.columns.get_loc(c) for c in cat_cols]

    tree_scores, oof = _oof_trees(Xc, X_raw, y, cat_cols, cat_idx)
    print("sample trees", {k: round(v, 5) for k, v in tree_scores.items()}, flush=True)

    # equal blend
    blend = (oof["lgb"] + oof["xgb"] + oof["cat"]) / 3
    tree_scores["blend3"] = float(roc_auc_score(y, blend))
    print(f"sample blend3={tree_scores['blend3']:.5f}", flush=True)

    pub = _public_oof_on_ids(sample["id"], y.to_numpy())
    print("sample public OOFs", {k: round(v, 5) for k, v in pub.items()}, flush=True)

    meta = {
        "sample_n": len(sample),
        "folds": FOLDS,
        "trees": tree_scores,
        "public": pub,
        "seconds": round(time.time() - t0, 1),
        "note": "sample AUCs are optimistic proxies; full-data OOF is authoritative",
        "full_ref": {
            "lgb": 0.83619,
            "xgb": 0.83630,
            "cat_tok": 0.83472,
            "super_stack": 0.83772,
            "stack133": 0.83744,
            "best_lb": 0.83884,
        },
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "sample_bench.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {meta['seconds']}s -> models/sample_bench.json", flush=True)


if __name__ == "__main__":
    main()
