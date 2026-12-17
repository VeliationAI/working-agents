"""Titanic v3 — Deotte-style Woman-Child-Group + OOF ensemble stack.

Legitimate features only (no external passenger list / label leak).
Primary submission: WCG group rules with ticket + surname-fare evidence.
Secondary: soft-vote RF/LGB/XGB/CatBoost/LogReg for passengers without
homogeneous group evidence (and as a comparison file).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

try:
    from catboost import CatBoostClassifier, Pool

    HAS_CAT = True
except Exception as exc:  # noqa: BLE001 — WDAC sometimes blocks catboost DLL
    HAS_CAT = False
    print(f"CatBoost unavailable ({exc}); continuing without it", flush=True)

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
    if raw in {"Mr", "Miss", "Mrs", "Master"}:
        return raw
    if raw in {"Dr", "Rev", "Col", "Major", "Capt"}:
        return "Officer"
    return "Rare"


def prepare(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    y = train["Survived"].astype(int)
    ids = test["PassengerId"].copy()
    tr = train.drop(columns=["Survived"]).copy()
    te = test.copy()
    tr["_split"] = "train"
    te["_split"] = "test"
    tr["_y"] = y.to_numpy()
    te["_y"] = np.nan
    full = pd.concat([tr, te], ignore_index=True)

    full["Title"] = full["Name"].map(_title)
    full["Surname"] = full["Name"].str.split(",").str[0].str.strip()
    full["FamilySize"] = full["SibSp"].fillna(0) + full["Parch"].fillna(0) + 1
    full["IsAlone"] = (full["FamilySize"] == 1).astype(int)
    full["TicketKey"] = full["Ticket"].astype(str).str.replace(r"\W", "", regex=True)
    full["TicketFreq"] = full.groupby("TicketKey")["TicketKey"].transform("count")
    med_fare = full.groupby("Pclass")["Fare"].transform("median")
    full["Fare"] = full["Fare"].fillna(med_fare).fillna(full["Fare"].median())
    full["FareKey"] = full["Fare"].round(4)
    full["FarePerPerson"] = full["Fare"] / full["FamilySize"].clip(lower=1)
    full["FareLog"] = np.log1p(full["Fare"].clip(lower=0))
    age_med = full.groupby(["Title", "Pclass"])["Age"].transform("median")
    full["Age"] = full["Age"].fillna(age_med).fillna(full["Age"].median())
    full["Embarked"] = full["Embarked"].fillna("S").astype(str)
    deck = full["Cabin"].fillna("U").astype(str).str[0]
    full["Deck"] = deck.replace({"n": "U", "N": "U"}).fillna("U").astype(str)
    full["HasCabin"] = (~full["Cabin"].isna()).astype(int)
    full["Sex"] = full["Sex"].fillna("male").astype(str)
    full["Title"] = full["Title"].fillna("Rare").astype(str)
    full["IsChild"] = ((full["Age"] < 16) | (full["Title"] == "Master")).astype(int)
    full["IsWoman"] = (full["Sex"] == "female").astype(int)
    full["IsBoy"] = (full["Title"] == "Master").astype(int)
    full["IsWomanChild"] = ((full["IsWoman"] == 1) | (full["IsBoy"] == 1)).astype(int)
    # family id: prefer multi-passenger tickets; else surname+fare for multi-person families
    full["FamilyId"] = full["TicketKey"]
    lonely = full["TicketFreq"] <= 1
    fam_key = full["Surname"] + "_" + full["FareKey"].astype(str)
    full.loc[lonely, "FamilyId"] = fam_key[lonely]
    # singleton families stay unique
    freq = full.groupby("FamilyId")["FamilyId"].transform("count")
    sing = freq <= 1
    full.loc[sing, "FamilyId"] = (
        full.loc[sing, "Surname"] + "_P" + full.loc[sing, "PassengerId"].astype(str)
    )
    return full, y, ids


def group_wc_rate(frame: pd.DataFrame, train_mask: np.ndarray) -> pd.Series:
    """Mean survival of women/children in each FamilyId from training rows only."""
    work = frame.loc[train_mask & (frame["IsWomanChild"] == 1), ["FamilyId", "_y"]].copy()
    work = work.dropna(subset=["_y"])
    if work.empty:
        return pd.Series(dtype=float)
    return work.groupby("FamilyId")["_y"].mean()


def wcg_predict(frame: pd.DataFrame, train_mask: np.ndarray) -> np.ndarray:
    """Classic WCG defaults + homogeneous group overrides from train labels.

    Defaults:
      - women / boys live
      - adult men die
      - large 3rd-class female families (>=5) die
      - large Master families (>=5) die
    Overrides when train WC group is homogeneous (all 0 or all 1):
      - women/boys follow that group rate
      - adult men stay dead (no rescue via group) unless boy already handled
    """
    n = len(frame)
    pred = np.zeros(n, dtype=int)
    woman = frame["IsWoman"].to_numpy(dtype=bool)
    boy = frame["IsBoy"].to_numpy(dtype=bool)
    wc = woman | boy
    pred[wc] = 1

    large3 = woman & (frame["Pclass"].to_numpy() == 3) & (frame["FamilySize"].to_numpy() >= 5)
    pred[large3] = 0
    large_boy = boy & (frame["FamilySize"].to_numpy() >= 5)
    pred[large_boy] = 0

    rates = group_wc_rate(frame, train_mask)
    fam = frame["FamilyId"].to_numpy()
    for i in range(n):
        if not wc[i]:
            continue
        fid = fam[i]
        if fid not in rates.index:
            continue
        r = float(rates.loc[fid])
        # ignore passenger's own label if they are in train and the only WC member
        if train_mask[i] and frame.loc[i, "IsWomanChild"] == 1:
            # leave-one-out style: recompute without self when possible
            same = train_mask & (frame["IsWomanChild"] == 1) & (frame["FamilyId"] == fid)
            ys = frame.loc[same, "_y"].astype(float)
            if len(ys) >= 2:
                r = float((ys.sum() - float(frame.loc[i, "_y"])) / (len(ys) - 1))
            else:
                continue  # no external evidence
        if r <= 0.0 + 1e-9:
            pred[i] = 0
        elif r >= 1.0 - 1e-9:
            pred[i] = 1
    return pred


def ml_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    x = pd.DataFrame(index=frame.index)
    x["Pclass"] = frame["Pclass"].astype(float)
    x["Sex"] = (frame["Sex"] == "female").astype(float)
    x["Age"] = frame["Age"].astype(float)
    x["SibSp"] = frame["SibSp"].astype(float)
    x["Parch"] = frame["Parch"].astype(float)
    x["Fare"] = frame["Fare"].astype(float)
    x["FareLog"] = frame["FareLog"].astype(float)
    x["FarePerPerson"] = frame["FarePerPerson"].astype(float)
    x["FamilySize"] = frame["FamilySize"].astype(float)
    x["IsAlone"] = frame["IsAlone"].astype(float)
    x["IsChild"] = frame["IsChild"].astype(float)
    x["IsBoy"] = frame["IsBoy"].astype(float)
    x["IsWomanChild"] = frame["IsWomanChild"].astype(float)
    x["HasCabin"] = frame["HasCabin"].astype(float)
    x["TicketFreq"] = frame["TicketFreq"].astype(float)
    for title in ("Mr", "Mrs", "Miss", "Master", "Officer", "Rare"):
        x[f"Title_{title}"] = (frame["Title"] == title).astype(float)
    for emb in ("S", "C", "Q"):
        x[f"Emb_{emb}"] = (frame["Embarked"] == emb).astype(float)
    # deck one-hot (top decks)
    for d in ("A", "B", "C", "D", "E", "F", "G", "U"):
        x[f"Deck_{d}"] = (frame["Deck"] == d).astype(float)
    x["WomanLarge3"] = (
        (frame["Sex"] == "female") & (frame["Pclass"] == 3) & (frame["FamilySize"] >= 5)
    ).astype(float)
    x["MasterSmall"] = ((frame["Title"] == "Master") & (frame["FamilySize"] <= 4)).astype(float)
    return x, list(x.columns)


def add_group_feat(
    x: pd.DataFrame, frame: pd.DataFrame, train_idx: np.ndarray, all_idx: np.ndarray
) -> pd.DataFrame:
    """Leakage-safe WC group survival rate mapped onto rows."""
    out = x.copy()
    rates = group_wc_rate(frame, np.isin(np.arange(len(frame)), train_idx))
    mapped = frame["FamilyId"].map(rates)
    out["GrpWCSurv"] = mapped.fillna(0.5).astype(float)
    out["GrpKnown"] = mapped.notna().astype(float)
    return out


def train_ensemble(full: pd.DataFrame, y: pd.Series) -> dict:
    train_mask = (full["_split"] == "train").to_numpy()
    x_all, cols = ml_features(full)
    x_tr = x_all.loc[train_mask].reset_index(drop=True)
    x_te = x_all.loc[~train_mask].reset_index(drop=True)
    y_np = y.to_numpy()
    frame = full.reset_index(drop=True)

    model_keys = ["lgb", "xgb", "rf", "lr"] + (["cat"] if HAS_CAT else [])
    oof = {k: np.zeros(len(x_tr)) for k in model_keys}
    pred = {k: np.zeros(len(x_te)) for k in oof}
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # CatBoost uses a few string cats from original frame
    cat_frame = full.loc[train_mask, ["Sex", "Embarked", "Title", "Deck"]].reset_index(drop=True)
    cat_test = full.loc[~train_mask, ["Sex", "Embarked", "Title", "Deck"]].reset_index(drop=True)
    num_cols = [
        "Pclass",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "FareLog",
        "FarePerPerson",
        "FamilySize",
        "IsAlone",
        "IsChild",
        "IsBoy",
        "IsWomanChild",
        "HasCabin",
        "TicketFreq",
        "WomanLarge3",
        "MasterSmall",
        "GrpWCSurv",
        "GrpKnown",
    ]

    train_positions = np.flatnonzero(train_mask)
    test_positions = np.flatnonzero(~train_mask)

    for fold, (ti, vi) in enumerate(skf.split(x_tr, y_np), 1):
        tr_pos = train_positions[ti]
        # group feats from fold-train only
        xtr = add_group_feat(x_tr.iloc[ti], frame, tr_pos, train_positions[ti])
        xva = add_group_feat(x_tr.iloc[vi], frame, tr_pos, train_positions[vi])
        xte = add_group_feat(x_te, frame, tr_pos, test_positions)

        lgb = LGBMClassifier(
            n_estimators=2500,
            learning_rate=0.03,
            num_leaves=12,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=SEED + fold,
            n_jobs=-1,
            verbosity=-1,
        )
        lgb.fit(
            xtr,
            y_np[ti],
            eval_X=xva,
            eval_y=y_np[vi],
            eval_metric="binary_error",
            callbacks=[early_stopping(100), log_evaluation(0)],
        )
        oof["lgb"][vi] = lgb.predict_proba(xva)[:, 1]
        pred["lgb"] += lgb.predict_proba(xte)[:, 1] / N_SPLITS

        xgb = XGBClassifier(
            n_estimators=2500,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=SEED + fold,
            n_jobs=-1,
            tree_method="hist",
            early_stopping_rounds=100,
        )
        xgb.fit(xtr, y_np[ti], eval_set=[(xva, y_np[vi])], verbose=False)
        oof["xgb"][vi] = xgb.predict_proba(xva)[:, 1]
        pred["xgb"] += xgb.predict_proba(xte)[:, 1] / N_SPLITS

        # CatBoost matrix: numeric + cats
        if HAS_CAT:
            try:
                c_tr = pd.concat(
                    [xtr[num_cols].reset_index(drop=True), cat_frame.iloc[ti].reset_index(drop=True)],
                    axis=1,
                )
                c_va = pd.concat(
                    [xva[num_cols].reset_index(drop=True), cat_frame.iloc[vi].reset_index(drop=True)],
                    axis=1,
                )
                c_te = pd.concat(
                    [xte[num_cols].reset_index(drop=True), cat_test.reset_index(drop=True)],
                    axis=1,
                )
                cats = ["Sex", "Embarked", "Title", "Deck"]
                for c in cats:
                    c_tr[c] = c_tr[c].fillna("UNK").astype(str)
                    c_va[c] = c_va[c].fillna("UNK").astype(str)
                    c_te[c] = c_te[c].fillna("UNK").astype(str)
                cat = CatBoostClassifier(
                    iterations=2500,
                    learning_rate=0.04,
                    depth=5,
                    l2_leaf_reg=4.0,
                    random_seed=SEED + fold,
                    verbose=False,
                    eval_metric="Accuracy",
                    early_stopping_rounds=100,
                    allow_writing_files=False,
                )
                cat.fit(
                    Pool(c_tr, y_np[ti], cat_features=cats),
                    eval_set=Pool(c_va, y_np[vi], cat_features=cats),
                    use_best_model=True,
                )
                oof["cat"][vi] = cat.predict_proba(c_va)[:, 1]
                pred["cat"] += cat.predict_proba(c_te)[:, 1] / N_SPLITS
            except Exception as exc:  # noqa: BLE001
                print(f"fold={fold} catboost skipped: {exc}", flush=True)

        rf = RandomForestClassifier(
            n_estimators=800,
            max_depth=6,
            min_samples_leaf=3,
            min_samples_split=6,
            random_state=SEED + fold,
            n_jobs=-1,
        )
        rf.fit(xtr, y_np[ti])
        oof["rf"][vi] = rf.predict_proba(xva)[:, 1]
        pred["rf"] += rf.predict_proba(xte)[:, 1] / N_SPLITS

        scaler = StandardScaler()
        lr = LogisticRegression(C=0.4, max_iter=800, random_state=SEED)
        lr.fit(scaler.fit_transform(xtr), y_np[ti])
        oof["lr"][vi] = lr.predict_proba(scaler.transform(xva))[:, 1]
        pred["lr"] += lr.predict_proba(scaler.transform(xte))[:, 1] / N_SPLITS

        parts = [
            f"fold={fold}",
            f"lgb={accuracy_score(y_np[vi], (oof['lgb'][vi] >= 0.5).astype(int)):.4f}",
            f"xgb={accuracy_score(y_np[vi], (oof['xgb'][vi] >= 0.5).astype(int)):.4f}",
            f"rf={accuracy_score(y_np[vi], (oof['rf'][vi] >= 0.5).astype(int)):.4f}",
            f"lr={accuracy_score(y_np[vi], (oof['lr'][vi] >= 0.5).astype(int)):.4f}",
        ]
        if HAS_CAT:
            parts.insert(
                3,
                f"cat={accuracy_score(y_np[vi], (oof['cat'][vi] >= 0.5).astype(int)):.4f}",
            )
        print(" ".join(parts), flush=True)

    # weight search on OOF
    keys = list(oof.keys())
    best = {"acc": 0.0, "w": None, "thr": 0.5}
    rng = np.random.default_rng(SEED)
    # grid-ish random simplex weights
    candidates = [np.ones(len(keys)) / len(keys)]
    for _ in range(400):
        w = rng.dirichlet(np.ones(len(keys)))
        candidates.append(w)
    for w in candidates:
        p = sum(w[i] * oof[keys[i]] for i in range(len(keys)))
        for thr in np.linspace(0.42, 0.58, 17):
            acc = accuracy_score(y_np, (p >= thr).astype(int))
            if acc > best["acc"]:
                best = {"acc": float(acc), "w": w.copy(), "thr": float(thr)}

    w = best["w"]
    blend_oof = sum(w[i] * oof[keys[i]] for i in range(len(keys)))
    blend_te = sum(w[i] * pred[keys[i]] for i in range(len(keys)))
    print(
        f"ensemble OOF={best['acc']:.5f} thr={best['thr']:.3f} "
        f"w={{{', '.join(f'{k}:{wi:.2f}' for k, wi in zip(keys, w))}}}",
        flush=True,
    )
    for k in keys:
        print(f"OOF {k}={accuracy_score(y_np, (oof[k] >= 0.5).astype(int)):.5f}", flush=True)

    return {
        "oof_acc": best["acc"],
        "thr": best["thr"],
        "weights": {k: float(wi) for k, wi in zip(keys, w)},
        "blend_oof": blend_oof,
        "blend_te": blend_te,
        "oof": oof,
    }


def hybrid_predict(
    frame: pd.DataFrame,
    train_mask: np.ndarray,
    ml_proba_train: np.ndarray,
    ml_proba_test: np.ndarray,
    thr: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Use homogeneous WC group evidence when available; else ML."""
    wcg = wcg_predict(frame, train_mask)
    rates = group_wc_rate(frame, train_mask)
    fam = frame["FamilyId"]
    known = fam.map(rates)
    # for train rows, require LOO evidence (already handled inside wcg for overrides)
    homogeneous = known.notna() & ((known <= 1e-9) | (known >= 1.0 - 1e-9))
    wc = frame["IsWomanChild"].to_numpy(dtype=bool)
    use_wcg = (homogeneous.to_numpy() & wc)

    ml_all = np.zeros(len(frame))
    ml_all[train_mask] = ml_proba_train
    ml_all[~train_mask] = ml_proba_test
    ml_bin = (ml_all >= thr).astype(int)

    pred = ml_bin.copy()
    pred[use_wcg] = wcg[use_wcg]
    # adult men: keep ML, but clamp rare high-confidence survivors carefully —
    # historically adult men rarely survive; prefer WCG default 0 unless ML very sure
    men = ~wc
    pred[men & (ml_all < 0.65)] = 0

    meta = {
        "n_use_wcg_train": int(use_wcg[train_mask].sum()),
        "n_use_wcg_test": int(use_wcg[~train_mask].sum()),
    }
    return pred[train_mask], pred[~train_mask], meta


def _write(name: str, ids: pd.Series, survived: np.ndarray) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    pd.DataFrame({"PassengerId": ids.to_numpy(), "Survived": survived.astype(int)}).to_csv(
        path, index=False
    )
    print("wrote", path, flush=True)
    return path


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    full, y, ids = prepare(train, test)
    train_mask = (full["_split"] == "train").to_numpy()
    y_np = y.to_numpy()

    wcg_all = wcg_predict(full, train_mask)
    wcg_train_acc = float(accuracy_score(y_np, wcg_all[train_mask]))
    gender_acc = float(accuracy_score(y_np, (full.loc[train_mask, "Sex"] == "female").astype(int)))
    print(f"wcg_loo_train={wcg_train_acc:.5f} gender={gender_acc:.5f}", flush=True)

    ens = train_ensemble(full, y)
    ens_train = (ens["blend_oof"] >= ens["thr"]).astype(int)
    ens_test = (ens["blend_te"] >= ens["thr"]).astype(int)
    ens_acc = float(accuracy_score(y_np, ens_train))

    hy_tr, hy_te, hy_meta = hybrid_predict(
        full, train_mask, ens["blend_oof"], ens["blend_te"], ens["thr"]
    )
    hy_acc = float(accuracy_score(y_np, hy_tr))
    print(f"ensemble_oof={ens_acc:.5f} hybrid_train={hy_acc:.5f} meta={hy_meta}", flush=True)

    # pick by train/OOF accuracy with slight preference for WCG if close (more stable LB)
    scores = {
        "wcg": wcg_train_acc,
        "ensemble": ens["oof_acc"],
        "hybrid": hy_acc,
    }
    # Prefer hybrid if it matches/beats ensemble; else best OOF method
    chosen = max(scores, key=scores.get)
    if scores["hybrid"] >= scores["ensemble"] - 0.002 and scores["hybrid"] >= scores["wcg"] - 0.01:
        chosen = "hybrid"
    elif scores["wcg"] >= scores["ensemble"] - 0.005:
        # WCG often generalizes better than overfit OOF blends on Titanic
        chosen = "wcg"

    pred_map = {
        "wcg": wcg_all[~train_mask],
        "ensemble": ens_test,
        "hybrid": hy_te,
    }
    chosen_pred = pred_map[chosen]
    print(f"selected={chosen} scores={scores}", flush=True)

    _write("submission_wcg_v3.csv", ids, wcg_all[~train_mask])
    _write("submission_ensemble_v3.csv", ids, ens_test)
    _write("submission_hybrid_v3.csv", ids, hy_te)
    _write("submission.csv", ids, chosen_pred)
    _write("submission_v3.csv", ids, chosen_pred)

    meta = {
        "selected": chosen,
        "wcg_train_acc": wcg_train_acc,
        "ensemble_oof_acc": ens["oof_acc"],
        "ensemble_thr": ens["thr"],
        "ensemble_weights": ens["weights"],
        "hybrid_train_acc": hy_acc,
        "hybrid_meta": hy_meta,
        "gender_train_acc": gender_acc,
        "test_positive_rate": {
            "wcg": float(np.mean(wcg_all[~train_mask])),
            "ensemble": float(np.mean(ens_test)),
            "hybrid": float(np.mean(hy_te)),
            "chosen": float(np.mean(chosen_pred)),
        },
        "note": "Honest WCG+stack; no external labels. Perfect LB 1.0 is typically leakage.",
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "meta_v3.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
