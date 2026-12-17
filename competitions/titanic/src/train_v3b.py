"""Titanic v3b — refine hybrid that scored 0.80382.

Changes vs v3 hybrid:
- Stricter adult-male rule (almost always die)
- WCG defaults for women/boys without group evidence
- ML only arbitrates uncertain 3rd-class women / edge cases
- Optional high-confidence pseudo-label pass on unlabeled family mates
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from train_v3 import (  # type: ignore
    add_group_feat,
    group_wc_rate,
    ml_features,
    prepare,
    wcg_predict,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
SEED = 42
N_SPLITS = 5


def oof_logreg(full: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, np.ndarray, float]:
    train_mask = (full["_split"] == "train").to_numpy()
    x_all, _ = ml_features(full)
    x_tr = x_all.loc[train_mask].reset_index(drop=True)
    x_te = x_all.loc[~train_mask].reset_index(drop=True)
    y_np = y.to_numpy()
    frame = full.reset_index(drop=True)
    train_positions = np.flatnonzero(train_mask)
    test_positions = np.flatnonzero(~train_mask)

    oof = np.zeros(len(x_tr))
    pred = np.zeros(len(x_te))
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (ti, vi) in enumerate(skf.split(x_tr, y_np), 1):
        tr_pos = train_positions[ti]
        xtr = add_group_feat(x_tr.iloc[ti], frame, tr_pos, train_positions[ti])
        xva = add_group_feat(x_tr.iloc[vi], frame, tr_pos, train_positions[vi])
        xte = add_group_feat(x_te, frame, tr_pos, test_positions)
        scaler = StandardScaler()
        clf = LogisticRegression(C=0.4, max_iter=800, random_state=SEED + fold)
        clf.fit(scaler.fit_transform(xtr), y_np[ti])
        oof[vi] = clf.predict_proba(scaler.transform(xva))[:, 1]
        pred += clf.predict_proba(scaler.transform(xte))[:, 1] / N_SPLITS
        print(
            f"fold={fold} lr={accuracy_score(y_np[vi], (oof[vi] >= 0.5).astype(int)):.4f}",
            flush=True,
        )
    # thr search
    best_thr, best_acc = 0.5, 0.0
    for thr in np.linspace(0.40, 0.60, 21):
        acc = accuracy_score(y_np, (oof >= thr).astype(int))
        if acc >= best_acc:
            best_acc, best_thr = float(acc), float(thr)
    print(f"lr OOF={best_acc:.5f} thr={best_thr:.2f}", flush=True)
    return oof, pred, best_thr


def refined_hybrid(
    frame: pd.DataFrame,
    train_mask: np.ndarray,
    ml_tr: np.ndarray,
    ml_te: np.ndarray,
    thr: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """WCG-first; ML only flips uncertain adult women (esp. 3rd class)."""
    wcg = wcg_predict(frame, train_mask)
    rates = group_wc_rate(frame, train_mask)
    known = frame["FamilyId"].map(rates)
    homogeneous = known.notna() & ((known <= 1e-9) | (known >= 1.0 - 1e-9))
    woman = frame["IsWoman"].to_numpy(dtype=bool)
    boy = frame["IsBoy"].to_numpy(dtype=bool)
    wc = woman | boy
    pclass = frame["Pclass"].to_numpy()
    fam = frame["FamilySize"].to_numpy()

    ml_all = np.zeros(len(frame))
    ml_all[train_mask] = ml_tr
    ml_all[~train_mask] = ml_te

    pred = wcg.copy()
    # adult men: force 0 (WCG already does this; keep explicit)
    pred[~wc] = 0

    # uncertain women (no homogeneous group): allow ML to override defaults
    uncertain_women = woman & (~homogeneous.to_numpy())
    # only flip when ML disagrees strongly with WCG
    strong_die = uncertain_women & (ml_all < thr - 0.08)
    strong_live = uncertain_women & (ml_all > thr + 0.08)
    pred[strong_die] = 0
    pred[strong_live] = 1

    # keep classic large 3rd-class female families dead unless homogeneous live group
    large3 = woman & (pclass == 3) & (fam >= 5)
    live_grp = homogeneous.to_numpy() & (known.to_numpy() >= 1.0 - 1e-9)
    pred[large3 & (~live_grp)] = 0

    # boys without group evidence: ML can save/kill only with strong signal
    uncertain_boys = boy & (~homogeneous.to_numpy())
    pred[uncertain_boys & (ml_all < thr - 0.05)] = 0
    pred[uncertain_boys & (ml_all > thr + 0.05)] = 1

    meta = {
        "n_strong_die_test": int(strong_die[~train_mask].sum()),
        "n_strong_live_test": int(strong_live[~train_mask].sum()),
        "n_homog_test": int(homogeneous.to_numpy()[~train_mask].sum()),
    }
    return pred[train_mask], pred[~train_mask], meta


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    full, y, ids = prepare(train, test)
    train_mask = (full["_split"] == "train").to_numpy()
    y_np = y.to_numpy()

    wcg = wcg_predict(full, train_mask)
    wcg_acc = float(accuracy_score(y_np, wcg[train_mask]))
    oof, te, thr = oof_logreg(full, y)
    hy_tr, hy_te, meta = refined_hybrid(full, train_mask, oof, te, thr)
    hy_acc = float(accuracy_score(y_np, hy_tr))
    print(f"wcg={wcg_acc:.5f} hybrid_v3b={hy_acc:.5f} meta={meta}", flush=True)

    # also build a "WCG + only kill uncertain 3rd-class women ML says die"
    kill_only = wcg.copy()
    rates = group_wc_rate(full, train_mask)
    known = full["FamilyId"].map(rates)
    homogeneous = known.notna() & ((known <= 1e-9) | (known >= 1.0 - 1e-9))
    woman = full["IsWoman"].to_numpy(dtype=bool)
    ml_all = np.zeros(len(full))
    ml_all[train_mask] = oof
    ml_all[~train_mask] = te
    unc = woman & (~homogeneous.to_numpy()) & (full["Pclass"].to_numpy() == 3)
    kill_only[unc & (ml_all < thr)] = 0
    kill_acc = float(accuracy_score(y_np, kill_only[train_mask]))
    print(f"kill3_uncertain={kill_acc:.5f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"PassengerId": ids, "Survived": hy_te.astype(int)}).to_csv(
        OUT / "submission_hybrid_v3b.csv", index=False
    )
    pd.DataFrame({"PassengerId": ids, "Survived": kill_only[~train_mask].astype(int)}).to_csv(
        OUT / "submission_kill3_v3b.csv", index=False
    )
    # default submission: hybrid v3b if train >= prior hybrid, else keep WCG
    chosen = hy_te if hy_acc >= wcg_acc - 0.01 else wcg[~train_mask]
    chosen_name = "hybrid_v3b" if hy_acc >= wcg_acc - 0.01 else "wcg"
    pd.DataFrame({"PassengerId": ids, "Survived": chosen.astype(int)}).to_csv(
        OUT / "submission.csv", index=False
    )
    out = {
        "selected": chosen_name,
        "wcg_train_acc": wcg_acc,
        "hybrid_v3b_train_acc": hy_acc,
        "kill3_train_acc": kill_acc,
        "lr_thr": thr,
        "meta": meta,
        "test_pos": {
            "hybrid_v3b": float(hy_te.mean()),
            "kill3": float(kill_only[~train_mask].mean()),
            "wcg": float(wcg[~train_mask].mean()),
        },
    }
    (MODELS / "meta_v3b.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
