"""Titanic submissions from the competition files only.

The file written to submission.csv is the women-and-children rule: women
and boys live, except third-class families of five or more. A logistic
regression on the same features is kept for comparison. submission_family.csv
starts from that rule and flips women and boys when other people on the
same ticket or same surname-and-fare, in the training set, point the other
way. No external passenger list.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
SEED = 42

SMALL = [
    "Pclass",
    "Sex",
    "FamilySize",
    "IsChild",
    "IsAlone",
    "Age",
    "Fare",
    "Title_Mr",
    "Title_Mrs",
    "Title_Miss",
    "Title_Master",
    "Title_Officer",
    "Title_Rare",
    "WomanLarge3",
    "MasterSmall",
    "Emb_S",
    "Emb_C",
    "Emb_Q",
]


def _title(name: str) -> str:
    try:
        raw = name.split(",")[1].split(".")[0].strip()
    except Exception:
        return "Rare"
    raw = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}.get(raw, raw)
    if raw in {"Mr", "Miss", "Mrs", "Master"}:
        return raw
    if raw in {"Dr", "Rev", "Col", "Major", "Capt"}:
        return "Officer"
    return "Rare"


def load_frames() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y = train["Survived"].astype(int)
    ids = test["PassengerId"].copy()

    train = train.copy()
    train["_y"] = y.to_numpy()
    train = train.drop(columns=["Survived"])
    train["_split"] = "train"
    test = test.copy()
    test["_y"] = np.nan
    test["_split"] = "test"
    full = pd.concat([train, test], ignore_index=True)

    full["Title"] = full["Name"].map(_title)
    full["Surname"] = full["Name"].str.split(",").str[0].str.strip()
    full["FamilySize"] = full["SibSp"].fillna(0) + full["Parch"].fillna(0) + 1
    full["IsAlone"] = (full["FamilySize"] == 1).astype(int)
    full["TicketKey"] = full["Ticket"].astype(str).str.replace(r"\W", "", regex=True)
    med_fare = full.groupby("Pclass")["Fare"].transform("median")
    full["Fare"] = full["Fare"].fillna(med_fare).fillna(full["Fare"].median())
    full["FareKey"] = full["Fare"].round(4)
    age_med = full.groupby(["Title", "Pclass"])["Age"].transform("median")
    full["Age"] = full["Age"].fillna(age_med).fillna(full["Age"].median())
    full["Embarked"] = full["Embarked"].fillna("S")
    full["IsChild"] = (full["Age"] < 16).astype(int)
    return full, y, ids


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["Pclass"] = df["Pclass"].astype(float)
    x["Sex"] = (df["Sex"] == "female").astype(float)
    x["Age"] = df["Age"].astype(float)
    x["Fare"] = df["Fare"].astype(float)
    x["FamilySize"] = df["FamilySize"].astype(float)
    x["IsAlone"] = df["IsAlone"].astype(float)
    x["IsChild"] = df["IsChild"].astype(float)
    for title in ("Mr", "Mrs", "Miss", "Master", "Officer", "Rare"):
        x[f"Title_{title}"] = (df["Title"] == title).astype(float)
    for emb in ("S", "C", "Q"):
        x[f"Emb_{emb}"] = (df["Embarked"] == emb).astype(float)
    x["WomanLarge3"] = (
        (df["Sex"] == "female") & (df["Pclass"] == 3) & (df["FamilySize"] >= 5)
    ).astype(float)
    x["MasterSmall"] = ((df["Title"] == "Master") & (df["FamilySize"] <= 4)).astype(float)
    return x


def _companion_signal(frame: pd.DataFrame, group_cols: list[str], evidence: np.ndarray) -> np.ndarray:
    """1 if any other known member lived, 0 if any died, else nan.

    Evidence rows are training passengers. A row is never evidence for itself.
    """
    out = np.full(len(frame), np.nan)
    survived = frame["Survived"].to_numpy(dtype=float) if "Survived" in frame.columns else None
    if survived is None:
        return out
    keys = frame[group_cols].astype(str).agg("|".join, axis=1).to_numpy()
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    cuts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1], True])
    for a, b in zip(cuts[:-1], cuts[1:]):
        idx = order[a:b]
        if len(idx) < 2:
            continue
        known = evidence[idx] & np.isfinite(survived[idx])
        if not known.any():
            continue
        n_live = float(survived[idx][known].sum())
        n_known = int(known.sum())
        for j, row_i in enumerate(idx):
            if known[j]:
                live = n_live - survived[idx[j]]
                n = n_known - 1
            else:
                live = n_live
                n = n_known
            if n < 1:
                continue
            # Any survivor among the others wins; otherwise a death.
            # Mixed families are coded as survived, which is the signal that
            # moved public Titanic notebooks from the gender baseline toward ~0.82.
            if live >= 1:
                out[row_i] = 1.0
            else:
                out[row_i] = 0.0
    return out


def family_adjusted(full: pd.DataFrame, train_mask: np.ndarray) -> np.ndarray:
    """WCG, then flip women and boys from companion outcomes in the training set.

    Surname+fare is applied first. Ticket fills a missing value or replaces a
    family death. A passenger's own label is never used.
    """
    base = wcg_predict(full)
    work = full.copy()
    work["Survived"] = np.nan
    work.loc[train_mask, "Survived"] = work.loc[train_mask, "_y"].to_numpy()
    evidence = train_mask.copy()
    fam = _companion_signal(work, ["Surname", "FareKey"], evidence)
    tic = _companion_signal(work, ["TicketKey"], evidence)
    combined = fam.copy()
    fill = np.isnan(combined) | (combined == 0)
    combined = np.where(fill & np.isfinite(tic), tic, combined)
    has = np.isfinite(combined)
    female = (full["Sex"] == "female").to_numpy()
    master = (full["Title"] == "Master").to_numpy()
    pred = base.copy()
    pred[has & (combined == 0) & female] = 0
    pred[has & (combined == 1) & (female | master)] = 1
    return pred


def wcg_predict(df: pd.DataFrame) -> np.ndarray:
    """Women and boys live; large third-class families do not."""
    pred = (df["Sex"] == "female").to_numpy(dtype=int)
    large3 = (df["Sex"] == "female") & (df["Pclass"] == 3) & (df["FamilySize"] >= 5)
    pred[large3.to_numpy()] = 0
    master = df["Title"] == "Master"
    pred[(master & (df["FamilySize"] <= 4)).to_numpy()] = 1
    pred[(master & (df["FamilySize"] >= 5)).to_numpy()] = 0
    return pred


def surname_oof(x: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    oof = np.zeros(len(y))
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(x, y, groups), 1):
        scaler = StandardScaler()
        clf = LogisticRegression(C=0.3, max_iter=500, random_state=SEED)
        clf.fit(scaler.fit_transform(x.iloc[tr]), y[tr])
        oof[va] = clf.predict_proba(scaler.transform(x.iloc[va]))[:, 1]
        print(
            f"fold={fold} acc={accuracy_score(y[va], (oof[va] >= 0.5).astype(int)):.4f}",
            flush=True,
        )
    return oof


def fit_full(x_train: pd.DataFrame, y: np.ndarray, x_test: pd.DataFrame) -> np.ndarray:
    scaler = StandardScaler()
    clf = LogisticRegression(C=0.3, max_iter=500, random_state=SEED)
    clf.fit(scaler.fit_transform(x_train), y)
    return clf.predict_proba(scaler.transform(x_test))[:, 1]


def _write(name: str, ids: pd.Series, survived: np.ndarray) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    pd.DataFrame({"PassengerId": ids.to_numpy(), "Survived": survived.astype(int)}).to_csv(
        path, index=False
    )
    print("wrote", path, flush=True)
    return path


def main() -> None:
    full, y, ids = load_frames()
    train_mask = full["_split"].to_numpy() == "train"
    x = design_matrix(full)
    y_np = y.to_numpy()
    groups = full.loc[train_mask, "Surname"].to_numpy()

    print("surname-grouped logistic", flush=True)
    oof = surname_oof(x.loc[train_mask, SMALL], y_np, groups)
    log_acc = float(accuracy_score(y_np, (oof >= 0.5).astype(int)))
    wcg_train = wcg_predict(full.loc[train_mask])
    wcg_acc = float(accuracy_score(y_np, wcg_train))
    gender_acc = float(accuracy_score(y_np, (full.loc[train_mask, "Sex"] == "female").astype(int)))
    print(f"logreg_oof={log_acc:.5f} wcg_train={wcg_acc:.5f} gender_train={gender_acc:.5f}", flush=True)

    log_test = (fit_full(x.loc[train_mask, SMALL], y_np, x.loc[~train_mask, SMALL]) >= 0.5).astype(int)
    wcg_all = wcg_predict(full)
    fam_all = family_adjusted(full, train_mask)
    wcg_test = wcg_all[~train_mask]
    fam_test = fam_all[~train_mask]
    # Leave-one-out on train: companions' labels only, not the passenger's own.
    fam_train_acc = float(accuracy_score(y_np, fam_all[train_mask]))
    disagree_log = int((log_test != wcg_test).sum())
    disagree_fam = int((fam_test != wcg_test).sum())
    print(
        f"test disagree logreg vs wcg={disagree_log} family vs wcg={disagree_fam} "
        f"family_loo_train={fam_train_acc:.5f}",
        flush=True,
    )

    # Surname-grouped OOF picks the logistic vs the plain rule. The family
    # adjustment is a separate file: grouped CV hides it, because holding out
    # a surname removes the relatives the signal needs.
    chosen = "logreg" if log_acc >= wcg_acc else "wcg"
    chosen_pred = log_test if chosen == "logreg" else wcg_test
    _write("submission_logreg.csv", ids, log_test)
    _write("submission_wcg_rules.csv", ids, wcg_test)
    _write("submission_family.csv", ids, fam_test)
    _write("submission.csv", ids, chosen_pred)

    meta = {
        "selected": chosen,
        "logreg_surname_oof": log_acc,
        "wcg_train_acc": wcg_acc,
        "family_loo_train_acc": fam_train_acc,
        "gender_train_acc": gender_acc,
        "test_disagree_logreg": disagree_log,
        "test_disagree_family": disagree_fam,
        "logreg_positive_rate": float(log_test.mean()),
        "wcg_positive_rate": float(np.mean(wcg_test)),
        "family_positive_rate": float(np.mean(fam_test)),
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "meta_groups.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
