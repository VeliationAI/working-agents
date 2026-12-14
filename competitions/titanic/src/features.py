"""Honest Titanic FE — titles, family, deck, ticket (no test-label lookup)."""

from __future__ import annotations

import numpy as np
import pandas as pd

CAT_COLS = ["Sex", "Embarked", "Title", "Deck", "TicketPrefix", "AgeBin", "FareBin"]


def _title(name: str) -> str:
    try:
        raw = name.split(",")[1].split(".")[0].strip()
    except Exception:
        return "Rare"
    mapping = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "Countess": "Rare",
        "Capt": "Rare",
        "Col": "Rare",
        "Don": "Rare",
        "Dr": "Rare",
        "Major": "Rare",
        "Rev": "Rare",
        "Sir": "Rare",
        "Jonkheer": "Rare",
        "Dona": "Rare",
    }
    return mapping.get(raw, raw if raw in {"Mr", "Miss", "Mrs", "Master"} else "Rare")


def engineer(train: pd.DataFrame, test: pd.DataFrame):
    y = train["Survived"].astype(int)
    tr = train.drop(columns=["Survived"]).copy()
    te = test.copy()
    n = len(tr)
    full = pd.concat([tr, te], ignore_index=True)

    full["Title"] = full["Name"].astype(str).map(_title)
    full["FamilySize"] = full["SibSp"].fillna(0) + full["Parch"].fillna(0) + 1
    full["IsAlone"] = (full["FamilySize"] == 1).astype(int)
    full["Deck"] = full["Cabin"].astype(str).str[0].replace({"n": "U"})
    full["TicketPrefix"] = (
        full["Ticket"]
        .astype(str)
        .str.replace(r"\.", "", regex=True)
        .str.replace(r"/", "", regex=True)
        .str.split()
        .str[0]
        .where(lambda s: ~s.str.fullmatch(r"\d+"), other="NUM")
    )
    # rare ticket prefixes
    vc = full["TicketPrefix"].value_counts()
    full["TicketPrefix"] = full["TicketPrefix"].where(full["TicketPrefix"].isin(vc[vc >= 10].index), "RARE")

    # impute Age by Title+Pclass median
    full["Age"] = full.groupby(["Title", "Pclass"])["Age"].transform(
        lambda s: s.fillna(s.median())
    )
    full["Age"] = full["Age"].fillna(full["Age"].median())
    full["Fare"] = full.groupby("Pclass")["Fare"].transform(lambda s: s.fillna(s.median()))
    full["Embarked"] = full["Embarked"].fillna(full["Embarked"].mode().iloc[0])

    full["AgeBin"] = pd.cut(full["Age"], bins=[-1, 12, 20, 40, 60, 120], labels=["C", "T", "A", "M", "S"]).astype(str)
    full["FareBin"] = pd.qcut(full["Fare"].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)
    full["FareLog"] = np.log1p(full["Fare"].clip(lower=0))
    full["PclassSex"] = full["Pclass"].astype(str) + "_" + full["Sex"].astype(str)

    drop = ["Name", "Ticket", "Cabin", "PassengerId"]
    full = full.drop(columns=[c for c in drop if c in full.columns])

    for c in CAT_COLS + ["PclassSex", "Sex", "Embarked", "Title", "Deck", "TicketPrefix", "AgeBin", "FareBin"]:
        if c in full.columns:
            full[c] = full[c].astype(str).replace({"nan": "UNK", "NaN": "UNK", "None": "UNK", "<NA>": "UNK"})
            full[c] = full[c].fillna("UNK")

    X_tr = full.iloc[:n].reset_index(drop=True)
    X_te = full.iloc[n:].reset_index(drop=True)
    return X_tr, X_te, y


def cat_cols(X: pd.DataFrame) -> list[str]:
    known = set(CAT_COLS + ["PclassSex", "Sex"])
    return [c for c in X.columns if c in known or X[c].dtype == object or str(X[c].dtype).startswith("string")]
