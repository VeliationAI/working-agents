"""Feature prep for Playground S6E12 — Employee Attrition (ROC AUC).

Day-1 writeups: hand-crafted FE hurts; raw columns + shallow trees win.
Optional: cast discrete numerics to category (staircase / value-token style).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

CAT_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]

# Low-cardinality ordinals — treat as cats for CatBoost / code for LGB/XGB
ORD_CATS = [
    "job_level",
    "stock_option_level",
    "performance_rating",
    "num_prior_companies",
]

# Discrete-ish numerics that show staircase attrition jumps
STAIR_CATS = [
    "age",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "salary_hike_pct",
    "business_travel_days_per_year",
    "training_hours",
]


def engineer(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    mode: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    mode:
      - base: raw columns only (default; best day-1)
      - stair: base + cast discrete nums to category strings
      - fe: light ratios (usually slightly worse; kept for ablation)
    """
    mode = (mode or os.environ.get("S6E12_FE", "base")).lower()
    y = (train["attrition"].astype(str) == "Yes").astype(int)
    tr = train.drop(columns=["attrition"]).copy()
    te = test.copy()
    n = len(tr)
    full = pd.concat([tr, te], ignore_index=True)

    if "id" in full.columns:
        full = full.drop(columns=["id"])

    if "uses_ai_tools_at_work" in full.columns:
        # keep as string cat for CatBoost
        full["uses_ai_tools_at_work"] = full["uses_ai_tools_at_work"].astype(str)

    if mode == "fe":
        full["tenure_ratio"] = full["years_at_company"] / (full["total_working_years"] + 1.0)
        full["promo_gap"] = full["years_since_promotion"] / (full["years_at_company"] + 1.0)
        full["income_per_level"] = full["monthly_income"] / (full["job_level"] + 1.0)
        full["burnout_minus_engage"] = full["burnout_score"] - full["engagement_score"]
        full["ot_x_burnout"] = full["overtime_hours_per_week"] * full["burnout_score"]
        full["stability"] = full["years_at_company"] / (full["num_prior_companies"] + 1.0)

    cat_extra: list[str] = []
    if mode == "stair":
        for c in STAIR_CATS:
            if c in full.columns:
                full[c] = full[c].round(0).astype(int).astype(str)
                cat_extra.append(c)

    for c in CAT_COLS + ORD_CATS:
        if c in full.columns and c not in cat_extra:
            full[c] = full[c].astype(str)

    num = full.select_dtypes(include=[np.number]).columns
    full[num] = full[num].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    X_tr = full.iloc[:n].reset_index(drop=True)
    X_te = full.iloc[n:].reset_index(drop=True)
    # stash mode for cat_feature_names
    X_tr.attrs["fe_mode"] = mode
    X_te.attrs["fe_mode"] = mode
    return X_tr, X_te, y


def cat_feature_names(X: pd.DataFrame) -> list[str]:
    mode = X.attrs.get("fe_mode", os.environ.get("S6E12_FE", "base"))
    cols = [c for c in CAT_COLS + ORD_CATS if c in X.columns]
    if mode == "stair":
        cols += [c for c in STAIR_CATS if c in X.columns and c not in cols]
    return cols
