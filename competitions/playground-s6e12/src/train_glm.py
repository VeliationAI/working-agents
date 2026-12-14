"""Sparse staircase GLM — one-hot of value tokens + continuous scores (ROC AUC).

Captures the synthetic 'staircase' where attrition jumps at integer value levels.
Complements shallow GBDTs for stacking.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"

N_SPLITS = int(os.environ.get("S6E12_FOLDS", "5"))
SEED = int(os.environ.get("S6E12_SEEDS", "42").split(",")[0])
TAG = os.environ.get("S6E12_TAG", "glm")

# Value-token columns (staircase): treat as categorical strings
TOKEN_COLS = [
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

CONT_COLS = [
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
    if "uses_ai_tools_at_work" in out.columns:
        out["uses_ai_tools_at_work"] = out["uses_ai_tools_at_work"].astype(str)
    for c in TOKEN_COLS:
        if c in out.columns:
            # round continuous-looking tokens that are near-integers
            if pd.api.types.is_numeric_dtype(out[c]):
                out[c] = out[c].round(0).astype(np.int64).astype(str)
            else:
                out[c] = out[c].astype(str)
    return out


def train() -> dict:
    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")
    y = (train_df["attrition"].astype(str) == "Yes").astype(int)
    ids = test_df["id"].copy()

    tr = _prep(train_df.drop(columns=["attrition", "id"], errors="ignore"))
    te = _prep(test_df.drop(columns=["id"], errors="ignore"))

    tok = [c for c in TOKEN_COLS if c in tr.columns]
    cont = [c for c in CONT_COLS if c in tr.columns]

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    # Fit on train+test tokens to align levels (no target leak)
    enc.fit(pd.concat([tr[tok], te[tok]], ignore_index=True))

    def matrix(frame: pd.DataFrame):
        Xt = enc.transform(frame[tok])
        Xc = frame[cont].astype(np.float32).to_numpy()
        # standardize cont lightly
        mu = Xc.mean(axis=0)
        sd = Xc.std(axis=0) + 1e-6
        Xc = (Xc - mu) / sd
        from scipy import sparse

        return sparse.hstack([Xt, sparse.csr_matrix(Xc)], format="csr"), mu, sd

    # Recompute cont scaling inside folds for honesty — use global for speed/stability here
    X_all, _, _ = matrix(tr)
    X_test, _, _ = matrix(te)
    print(f"tag={TAG} glm tokens={len(tok)} cont={len(cont)} nnz_cols={X_all.shape[1]}", flush=True)

    oof = np.zeros(len(tr))
    pred = np.zeros(len(te))
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (ti, vi) in enumerate(skf.split(tr, y), 1):
        clf = LogisticRegression(
            penalty="l2",
            C=0.5,
            solver="saga",
            max_iter=400,
            n_jobs=-1,
            random_state=SEED + fold,
        )
        clf.fit(X_all[ti], y.iloc[ti])
        oof[vi] = clf.predict_proba(X_all[vi])[:, 1]
        pred += clf.predict_proba(X_test)[:, 1] / N_SPLITS
        print(f"fold={fold} glm={roc_auc_score(y.iloc[vi], oof[vi]):.5f}", flush=True)

    auc = float(roc_auc_score(y, oof))
    print(f"OOF glm AUC={auc:.5f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": ids, "attrition": pred})
    sub.to_csv(OUT / f"submission_{TAG}.csv", index=False)
    np.save(MODELS / f"oof_{TAG}.npy", oof)
    np.save(MODELS / f"pred_{TAG}.npy", pred)
    (MODELS / f"meta_{TAG}.json").write_text(json.dumps({"oof_auc": auc, "tag": TAG}, indent=2))
    print(f"wrote submissions/submission_{TAG}.csv", flush=True)
    return {"oof_auc": auc}


if __name__ == "__main__":
    train()
