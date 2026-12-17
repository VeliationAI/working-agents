"""CatBoost on value-tokens (staircase) — GPU-friendly unique stack member."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"

N_SPLITS = int(os.environ.get("S6E12_FOLDS", "5"))
SEED = int(os.environ.get("S6E12_SEEDS", "42").split(",")[0])
THREADS = int(os.environ.get("S6E12_THREADS", "8"))
TAG = os.environ.get("S6E12_TAG", "cat_tok")
TASK = os.environ.get("S6E12_CAT_TASK", "GPU")

TOKEN_ALL = [
    "age",
    "job_level",
    "stock_option_level",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "num_prior_companies",
    "business_travel_days_per_year",
    "training_hours",
    "performance_rating",
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]

CONT = [
    "monthly_income",
    "commute_minutes",
    "overtime_hours_per_week",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "last_review_score",
    "perceived_ai_job_risk",
]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in TOKEN_ALL:
        if c not in out.columns:
            continue
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].round(0).astype(np.int64).astype(str)
        else:
            out[c] = out[c].astype(str)
    for c in CONT:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(np.float32)
    return out


def train() -> dict:
    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")
    y = (train_df["attrition"].astype(str) == "Yes").astype(int)
    ids = test_df["id"].copy()

    cols = [c for c in TOKEN_ALL + CONT if c in train_df.columns]
    X = _prep(train_df[cols])
    X_test = _prep(test_df[cols])
    # indices — more reliable on CatBoost GPU than name lists after iloc
    cat_idx = [X.columns.get_loc(c) for c in TOKEN_ALL if c in X.columns]
    print(f"tag={TAG} task={TASK} cols={len(cols)} cat_idx={len(cat_idx)}", flush=True)

    oof = np.zeros(len(X))
    pred = np.zeros(len(X_test))
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # AUC not implemented on GPU — early-stop on Logloss, score AUC ourselves
    eval_metric = "Logloss" if TASK.upper() == "GPU" else "AUC"

    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        print(f"fold={fold} start", flush=True)
        model = CatBoostClassifier(
            iterations=6000,
            learning_rate=0.05,
            depth=4,
            l2_leaf_reg=10.0,
            random_seed=SEED + fold,
            verbose=200,
            eval_metric=eval_metric,
            early_stopping_rounds=150,
            allow_writing_files=False,
            task_type=TASK,
            devices=os.environ.get("S6E12_CAT_DEVICES", "0") if TASK.upper() == "GPU" else None,
            thread_count=THREADS,
            bootstrap_type="Bernoulli",
            subsample=0.8,
            border_count=32,
            one_hot_max_size=8,
        )
        train_pool = Pool(X.iloc[tr], y.iloc[tr], cat_features=cat_idx)
        valid_pool = Pool(X.iloc[va], y.iloc[va], cat_features=cat_idx)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        pred += model.predict_proba(X_test)[:, 1] / N_SPLITS
        print(
            f"fold={fold} cat={roc_auc_score(y.iloc[va], oof[va]):.5f} best_iter={model.best_iteration_}",
            flush=True,
        )

    auc = float(roc_auc_score(y, oof))
    print(f"OOF {TAG} AUC={auc:.5f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "attrition": pred}).to_csv(OUT / f"submission_{TAG}.csv", index=False)
    np.save(MODELS / f"oof_{TAG}.npy", oof)
    np.save(MODELS / f"pred_{TAG}.npy", pred)
    (MODELS / f"meta_{TAG}.json").write_text(json.dumps({"oof_auc": auc, "tag": TAG, "task": TASK}, indent=2))
    print(f"wrote submissions/submission_{TAG}.csv", flush=True)
    return {"oof_auc": auc}


if __name__ == "__main__":
    train()
