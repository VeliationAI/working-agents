"""Titanic v2 — clean Title/Family FE + CatBoost/LGB/RF, threshold 0.5."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
SEED = 42
N_SPLITS = 5


def _title(name: str) -> str:
    try:
        raw = name.split(",")[1].split(".")[0].strip()
    except Exception:
        return "Rare"
    raw = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}.get(raw, raw)
    return raw if raw in {"Mr", "Miss", "Mrs", "Master"} else "Rare"


def build(train: pd.DataFrame, test: pd.DataFrame):
    y = train["Survived"].astype(int)
    ids = test["PassengerId"].copy()
    n = len(train)
    full = pd.concat([train.drop(columns=["Survived"]), test], ignore_index=True)

    full["Title"] = full["Name"].map(_title)
    full["FamilySize"] = full["SibSp"].fillna(0) + full["Parch"].fillna(0) + 1
    full["IsAlone"] = (full["FamilySize"] == 1).astype(int)
    full["Deck"] = full["Cabin"].astype(str).str[0].replace({"n": "U"}).fillna("U")
    full["Age"] = full.groupby(["Title", "Pclass"])["Age"].transform(lambda s: s.fillna(s.median()))
    full["Age"] = full["Age"].fillna(full["Age"].median())
    full["Fare"] = full.groupby("Pclass")["Fare"].transform(lambda s: s.fillna(s.median()))
    full["Fare"] = full["Fare"].fillna(full["Fare"].median())
    full["Embarked"] = full["Embarked"].fillna("S")
    full["FareLog"] = np.log1p(full["Fare"].clip(lower=0))
    full["Sex"] = full["Sex"].astype(str)
    full["Embarked"] = full["Embarked"].astype(str)
    full["Title"] = full["Title"].astype(str)
    full["Deck"] = full["Deck"].astype(str)

    keep = [
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "FareLog",
        "Embarked",
        "Title",
        "FamilySize",
        "IsAlone",
        "Deck",
    ]
    full = full[keep]
    X = full.iloc[:n].reset_index(drop=True)
    X_test = full.iloc[n:].reset_index(drop=True)
    cats = ["Sex", "Embarked", "Title", "Deck"]
    return X, X_test, y, ids, cats


def encode(X, X_test, cats):
    Xc, Xtc = X.copy(), X_test.copy()
    for c in cats:
        vals = pd.Categorical(pd.concat([Xc[c], Xtc[c]], ignore_index=True))
        codes = vals.codes.astype(np.int32)
        Xc[c] = codes[: len(Xc)]
        Xtc[c] = codes[len(Xc) :]
    return Xc, Xtc


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    X, X_test, y, ids, cats = build(train, test)
    Xc, Xtc = encode(X, X_test, cats)

    oof = {k: np.zeros(len(X)) for k in ("lgb", "cat", "rf")}
    pred = {k: np.zeros(len(X_test)) for k in oof}
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold, (ti, vi) in enumerate(skf.split(X, y), 1):
        lgb = LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=12,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED + fold,
            n_jobs=-1,
            verbosity=-1,
        )
        lgb.fit(
            Xc.iloc[ti],
            y.iloc[ti],
            eval_X=Xc.iloc[vi],
            eval_y=y.iloc[vi],
            eval_metric="binary_error",
            callbacks=[early_stopping(80), log_evaluation(0)],
        )
        oof["lgb"][vi] = lgb.predict_proba(Xc.iloc[vi])[:, 1]
        pred["lgb"] += lgb.predict_proba(Xtc)[:, 1] / N_SPLITS

        cat = CatBoostClassifier(
            iterations=2000,
            learning_rate=0.05,
            depth=5,
            random_seed=SEED + fold,
            verbose=False,
            eval_metric="Accuracy",
            early_stopping_rounds=80,
            allow_writing_files=False,
        )
        cat.fit(
            Pool(X.iloc[ti], y.iloc[ti], cat_features=cats),
            eval_set=Pool(X.iloc[vi], y.iloc[vi], cat_features=cats),
            use_best_model=True,
        )
        oof["cat"][vi] = cat.predict_proba(X.iloc[vi])[:, 1]
        pred["cat"] += cat.predict_proba(X_test)[:, 1] / N_SPLITS

        rf = RandomForestClassifier(
            n_estimators=500,
            max_depth=5,
            min_samples_leaf=3,
            random_state=SEED + fold,
            n_jobs=-1,
        )
        rf.fit(Xc.iloc[ti], y.iloc[ti])
        oof["rf"][vi] = rf.predict_proba(Xc.iloc[vi])[:, 1]
        pred["rf"] += rf.predict_proba(Xtc)[:, 1] / N_SPLITS

        print(
            f"fold={fold} "
            f"lgb={accuracy_score(y.iloc[vi], (oof['lgb'][vi] >= 0.5).astype(int)):.4f} "
            f"cat={accuracy_score(y.iloc[vi], (oof['cat'][vi] >= 0.5).astype(int)):.4f} "
            f"rf={accuracy_score(y.iloc[vi], (oof['rf'][vi] >= 0.5).astype(int)):.4f}",
            flush=True,
        )

    blend = 0.45 * oof["cat"] + 0.30 * oof["lgb"] + 0.25 * oof["rf"]
    acc = accuracy_score(y, (blend >= 0.5).astype(int))
    print(f"OOF blend@0.5={acc:.5f}", flush=True)

    test_p = 0.45 * pred["cat"] + 0.30 * pred["lgb"] + 0.25 * pred["rf"]
    sub = pd.DataFrame({"PassengerId": ids, "Survived": (test_p >= 0.5).astype(int)})
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT / "submission.csv", index=False)
    sub.to_csv(OUT / "submission_v2.csv", index=False)
    (MODELS / "meta_v2.json").write_text(json.dumps({"oof_acc": acc}, indent=2))
    print("wrote submissions/submission_v2.csv", flush=True)


if __name__ == "__main__":
    main()
