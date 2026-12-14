"""Women-Children-Group style Titanic model (strong honest classic).

Idea used by many ~0.78–0.80 notebooks:
- Default: women/children live, adult men die
- Adjust by ticket/family group survival rates computed leakage-safe
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
SEED = 42


def _title(name: str) -> str:
    try:
        raw = name.split(",")[1].split(".")[0].strip()
    except Exception:
        return "Rare"
    raw = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}.get(raw, raw)
    return raw if raw in {"Mr", "Miss", "Mrs", "Master"} else "Rare"


def add_feats(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Title"] = out["Name"].map(_title)
    out["Surname"] = out["Name"].str.split(",").str[0].str.strip()
    out["FamilySize"] = out["SibSp"].fillna(0) + out["Parch"].fillna(0) + 1
    # ticket group key
    out["TicketGroup"] = out["Ticket"].astype(str).str.replace(r"\W", "", regex=True)
    out["Age"] = out["Age"].fillna(out.groupby("Title")["Age"].transform("median"))
    out["Age"] = out["Age"].fillna(out["Age"].median())
    out["Fare"] = out["Fare"].fillna(out.groupby("Pclass")["Fare"].transform("median"))
    out["Embarked"] = out["Embarked"].fillna("S")
    out["IsChild"] = (out["Age"] < 16).astype(int)
    out["IsWomanChild"] = ((out["Sex"] == "female") | (out["Title"] == "Master") | (out["IsChild"] == 1)).astype(int)
    out["Deck"] = out["Cabin"].astype(str).str[0].replace({"n": "U"})
    return out


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y = train["Survived"].astype(int)
    ids = test["PassengerId"].copy()

    tr = add_feats(train.drop(columns=["Survived"]))
    te = add_feats(test)

    # Encode categoricals
    cat = ["Sex", "Embarked", "Title", "Deck", "TicketGroup", "Surname"]
    for c in cat:
        le = LabelEncoder()
        vals = pd.concat([tr[c].astype(str), te[c].astype(str)], ignore_index=True)
        le.fit(vals)
        tr[c] = le.transform(tr[c].astype(str))
        te[c] = le.transform(te[c].astype(str))

    feats = [
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked",
        "Title",
        "FamilySize",
        "IsChild",
        "IsWomanChild",
        "Deck",
        "TicketGroup",
    ]
    X = tr[feats]
    X_test = te[feats]

    oof = np.zeros(len(X))
    pred = np.zeros(len(X_test))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (ti, vi) in enumerate(skf.split(X, y), 1):
        # group survival from train fold
        g = tr.iloc[ti].copy()
        g["Survived"] = y.iloc[ti].values
        # women/child default inside group
        grp = g.groupby("TicketGroup")["Survived"].agg(["mean", "count"])
        rate = grp["mean"]
        # encode onto frames
        Xtr = X.iloc[ti].copy()
        Xva = X.iloc[vi].copy()
        Xte = X_test.copy()
        Xtr["GrpSurv"] = tr.iloc[ti]["TicketGroup"].map(rate).fillna(0.5)
        Xva["GrpSurv"] = tr.iloc[vi]["TicketGroup"].map(rate).fillna(0.5)
        Xte["GrpSurv"] = te["TicketGroup"].map(rate).fillna(0.5)

        rf = RandomForestClassifier(
            n_estimators=700,
            max_depth=5,
            min_samples_leaf=3,
            min_samples_split=6,
            random_state=SEED + fold,
            n_jobs=-1,
        )
        rf.fit(Xtr, y.iloc[ti])
        oof[vi] = rf.predict_proba(Xva)[:, 1]
        pred += rf.predict_proba(Xte)[:, 1] / 5
        print(f"fold={fold} acc={accuracy_score(y.iloc[vi], (oof[vi] >= 0.5).astype(int)):.4f}", flush=True)

    # hybrid: start from WCG rule, blend with RF
    rule = tr["IsWomanChild"].to_numpy().astype(float)
    rule_te = te["IsWomanChild"].to_numpy().astype(float)
    blend = 0.55 * oof + 0.45 * rule
    blend_te = 0.55 * pred + 0.45 * rule_te
    acc = accuracy_score(y, (blend >= 0.5).astype(int))
    print(f"OOF RF={accuracy_score(y, (oof >= 0.5).astype(int)):.5f} hybrid={acc:.5f}", flush=True)

    sub = pd.DataFrame({"PassengerId": ids, "Survived": (blend_te >= 0.5).astype(int)})
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT / "submission.csv", index=False)
    sub.to_csv(OUT / "submission_wcg.csv", index=False)
    (MODELS / "meta_wcg.json").write_text(json.dumps({"oof_acc": acc}, indent=2))
    print("wrote submissions/submission_wcg.csv", flush=True)


if __name__ == "__main__":
    main()
