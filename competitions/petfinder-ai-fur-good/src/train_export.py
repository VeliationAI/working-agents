"""Train FurFund appeal + urgency models and export production artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAW = DATA / "petfinder-pawpularity-score" / "train.csv"
ADO = DATA / "petfinder-adoption-prediction" / "train" / "train.csv"
MODELS = ROOT / "furfund" / "models"
REPORTS = ROOT / "reports"

PHOTO_FLAGS = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

ADOPTION_NUM = [
    "Type",
    "Age",
    "Breed1",
    "Breed2",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "Quantity",
    "Fee",
    "State",
    "VideoAmt",
    "PhotoAmt",
    "DescLen",
    "NameLen",
    "HasFee",
    "IsPuppy",
]


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def _prep_adoption(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Description"] = out["Description"].fillna("").astype(str)
    out["Name"] = out["Name"].fillna("").astype(str)
    out["DescLen"] = out["Description"].str.len()
    out["NameLen"] = out["Name"].str.len()
    out["HasFee"] = (out["Fee"] > 0).astype(int)
    out["IsPuppy"] = (out["Age"] <= 6).astype(int)
    return out


def train_appeal(paw: pd.DataFrame) -> dict:
    x = paw[PHOTO_FLAGS].astype(float).to_numpy()
    y = paw["Pawpularity"].astype(float).to_numpy()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgb = np.zeros(len(y))
    oof_lin = np.zeros(len(y))
    mean_pred = np.full(len(y), y.mean())

    for fold, (tr, va) in enumerate(kf.split(x), start=1):
        model = lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42 + fold,
            verbose=-1,
        )
        model.fit(x[tr], y[tr])
        oof_lgb[va] = model.predict(x[va])

        lin = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ]
        )
        lin.fit(x[tr], y[tr])
        oof_lin[va] = lin.predict(x[va])

    full_lgb = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        verbose=-1,
    )
    full_lgb.fit(x, y)

    ridge = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )
    ridge.fit(x, y)
    ridge_est = ridge.named_steps["ridge"]
    scaler = ridge.named_steps["scaler"]

    report = {
        "task": "appeal_pawpularity",
        "n": int(len(y)),
        "baselines": {
            "mean_rmse": _rmse(y, mean_pred),
            "mean_mae": float(mean_absolute_error(y, mean_pred)),
            "mean_r2": float(r2_score(y, mean_pred)),
        },
        "linear": {
            "rmse": _rmse(y, oof_lin),
            "mae": float(mean_absolute_error(y, oof_lin)),
            "r2": float(r2_score(y, oof_lin)),
            "corr": float(np.corrcoef(y, oof_lin)[0, 1]),
        },
        "lightgbm": {
            "rmse": _rmse(y, oof_lgb),
            "mae": float(mean_absolute_error(y, oof_lgb)),
            "r2": float(r2_score(y, oof_lgb)),
            "corr": float(np.corrcoef(y, oof_lgb)[0, 1]),
        },
        "feature_importance": {
            f: float(v) for f, v in zip(PHOTO_FLAGS, full_lgb.feature_importances_)
        },
    }

    distilled = {
        "type": "ridge_appeal",
        "features": PHOTO_FLAGS,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": ridge_est.coef_.tolist(),
        "intercept": float(ridge_est.intercept_),
        "y_mean": float(y.mean()),
        "y_std": float(y.std()),
        "y_min": float(y.min()),
        "y_max": float(y.max()),
    }

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_lgb, MODELS / "appeal_lgb.joblib")
    (MODELS / "appeal_linear.json").write_text(json.dumps(distilled, indent=2), encoding="utf-8")
    return report


def train_urgency(ado: pd.DataFrame) -> dict:
    df = _prep_adoption(ado)
    x = df[ADOPTION_NUM].astype(float).to_numpy()
    y = df["AdoptionSpeed"].astype(int).to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgb = np.zeros(len(y))
    oof_log = np.zeros(len(y))
    majority = int(pd.Series(y).mode().iloc[0])
    maj_pred = np.full(len(y), majority)

    for fold, (tr, va) in enumerate(skf.split(x, y), start=1):
        model = lgb.LGBMClassifier(
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=48,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=42 + fold,
            verbose=-1,
        )
        model.fit(x[tr], y[tr])
        oof_lgb[va] = model.predict(x[va])

        log = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                    ),
                ),
            ]
        )
        log.fit(x[tr], y[tr])
        oof_log[va] = log.predict(x[va])

    full_lgb = lgb.LGBMClassifier(
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=48,
        subsample=0.9,
        colsample_bytree=0.9,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    full_lgb.fit(x, y)

    # Distill expected AdoptionSpeed with ridge for cheap client scoring
    ridge = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=2.0)),
        ]
    )
    ridge.fit(x, y.astype(float))
    ridge_est = ridge.named_steps["ridge"]
    scaler = ridge.named_steps["scaler"]

    report = {
        "task": "urgency_adoption_speed",
        "n": int(len(y)),
        "baselines": {
            "majority_accuracy": float(accuracy_score(y, maj_pred)),
            "majority_mae": float(mean_absolute_error(y, maj_pred)),
        },
        "logistic": {
            "accuracy": float(accuracy_score(y, oof_log)),
            "mae": float(mean_absolute_error(y, oof_log)),
        },
        "lightgbm": {
            "accuracy": float(accuracy_score(y, oof_lgb)),
            "mae": float(mean_absolute_error(y, oof_lgb)),
        },
        "feature_importance": {
            f: float(v) for f, v in zip(ADOPTION_NUM, full_lgb.feature_importances_)
        },
    }

    distilled = {
        "type": "ridge_urgency",
        "features": ADOPTION_NUM,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": ridge_est.coef_.tolist(),
        "intercept": float(ridge_est.intercept_),
        "y_min": 0.0,
        "y_max": 4.0,
    }

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_lgb, MODELS / "urgency_lgb.joblib")
    (MODELS / "urgency_linear.json").write_text(json.dumps(distilled, indent=2), encoding="utf-8")

    # Demo pets for the live app (no live scrape)
    cols = [
        "PetID",
        "Name",
        "Type",
        "Age",
        "Breed1",
        "Breed2",
        "Gender",
        "Color1",
        "Color2",
        "Color3",
        "MaturitySize",
        "FurLength",
        "Vaccinated",
        "Dewormed",
        "Sterilized",
        "Health",
        "Quantity",
        "Fee",
        "State",
        "VideoAmt",
        "PhotoAmt",
        "DescLen",
        "NameLen",
        "HasFee",
        "IsPuppy",
        "Description",
        "AdoptionSpeed",
    ]
    sample = df.sample(n=24, random_state=7)[cols].copy()
    rng = np.random.default_rng(7)
    for flag in PHOTO_FLAGS:
        sample[flag] = rng.integers(0, 2, size=len(sample))
    sample["Face"] = 1
    sample["Eyes"] = 1
    sample["Blur"] = 0
    sample.to_json(MODELS / "demo_pets.json", orient="records", indent=2)
    return report


def build_fundability_config(appeal_report: dict, urgency_report: dict) -> dict:
    tip_map = {
        "Blur": "Reduce blur — sharper photos raise sponsor attention.",
        "Face": "Show a clear face; face-forward shots convert better.",
        "Eyes": "Visible eyes increase emotional engagement.",
        "Subject Focus": "Keep the pet as the clear subject of the frame.",
        "Near": "Move closer; near shots outperform distant ones.",
        "Action": "A natural action pose can lift shareability.",
        "Accessory": "Simple accessories can help storytelling without clutter.",
        "Group": "Solo portraits usually outperform crowded group shots for fundraising.",
        "Collage": "Prefer one strong photo over collage grids.",
        "Human": "Minimize human occlusion unless it tells a rescue story.",
        "Occlusion": "Avoid covering the pet’s face or body.",
        "Info": "Keep text overlays minimal on the hero image.",
        "PhotoAmt": "Add more photos — richer galleries raise trust.",
        "DescLen": "Write a fuller story (care needs, personality, timeline).",
        "Vaccinated": "Highlight vaccination status for donor confidence.",
        "Health": "Be transparent about health and care costs.",
        "IsPuppy": "Young animals attract sponsors — feature age clearly.",
        "HasFee": "Clarify any adoption fee vs medical sponsorship need.",
    }
    cfg = {
        "blend": {"appeal_weight": 0.55, "urgency_weight": 0.45},
        "appeal_features": PHOTO_FLAGS,
        "urgency_features": ADOPTION_NUM,
        "tips": tip_map,
        "money_path": {
            "donate_splits": {"shelter": 1.0, "platform": 0.0},
            "boost_price_usd": 2.99,
            "boost_splits": {"shelter": 0.80, "platform": 0.20},
            "challenge_underwrite_usd": 0.10,
        },
        "validation": {
            "appeal": appeal_report["lightgbm"],
            "urgency": urgency_report["lightgbm"],
            "appeal_baseline": appeal_report["baselines"],
            "urgency_baseline": urgency_report["baselines"],
        },
    }
    (MODELS / "fundability_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    paw = pd.read_csv(PAW)
    ado = pd.read_csv(ADO)
    print(f"paw={paw.shape} ado={ado.shape}", flush=True)

    appeal_report = train_appeal(paw)
    print("appeal", json.dumps(appeal_report["lightgbm"]), flush=True)

    urgency_report = train_urgency(ado)
    print("urgency", json.dumps(urgency_report["lightgbm"]), flush=True)

    cfg = build_fundability_config(appeal_report, urgency_report)
    full = {"appeal": appeal_report, "urgency": urgency_report, "fundability": cfg}
    (REPORTS / "cv_report.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print("wrote", MODELS, REPORTS / "cv_report.json", flush=True)


if __name__ == "__main__":
    main()
