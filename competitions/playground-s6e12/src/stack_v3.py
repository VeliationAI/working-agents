"""Stronger stack: bank16 + lab models + noir + own LGB + stack133 seeds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = ROOT / "submissions"
BANK16 = DATA / "oof_banks" / "s6e12-oof-test-predictions-16-models-one-split"
BANK2 = DATA / "oof_banks" / "s6e12-attrition-oof-and-test-prediction-bank"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _to_prob(arr: np.ndarray) -> np.ndarray:
    if np.nanmin(arr) < -0.01 or np.nanmax(arr) > 1.01:
        return _sigmoid(arr)
    return arr


def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).rank(method="average").to_numpy() / len(a)


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    y = train.set_index("id")["attrition"].eq("Yes").to_numpy()
    ids_tr, ids_te = train["id"], test["id"]

    pieces_oof, pieces_test, names = [], [], []

    def add(name: str, o: np.ndarray, t: np.ndarray) -> None:
        pieces_oof.append(_to_prob(np.asarray(o, dtype=np.float64)))
        pieces_test.append(_to_prob(np.asarray(t, dtype=np.float64)))
        names.append(name)

    oof16 = pd.read_parquet(BANK16 / "oof.parquet").set_index("id").loc[ids_tr]
    test16 = pd.read_parquet(BANK16 / "test.parquet").set_index("id").loc[ids_te]
    for c in [c for c in oof16.columns if c != "fold"]:
        add(f"b16_{c}", oof16[c].to_numpy(), test16[c].to_numpy())

    # lab models (more diversity)
    lab_o = pd.read_parquet(BANK16 / "lab_oof.parquet").set_index("id").loc[ids_tr]
    lab_t = pd.read_parquet(BANK16 / "lab_test.parquet").set_index("id").loc[ids_te]
    lab_cols = [c for c in lab_o.columns if c not in ("fold",) and c in lab_t.columns]
    # cap to avoid huge stack / collinearity explosion — pick first 20 + any gen_tf
    preferred = [c for c in lab_cols if "gen_tf" in c or "realmlp" in c or "ebm" in c or "stair" in c]
    other = [c for c in lab_cols if c not in preferred]
    pick = (preferred + other)[:25]
    for c in pick:
        add(f"lab_{c}", lab_o[c].to_numpy(), lab_t[c].to_numpy())

    for tag in ["lgbm", "catboost"]:
        oo = pd.read_csv(BANK2 / f"oof_{tag}.csv").set_index("id").loc[ids_tr]
        tt = pd.read_csv(BANK2 / f"test_{tag}.csv").set_index("id").loc[ids_te]
        add(f"noir_{tag}", oo["pred"].to_numpy(), tt["pred"].to_numpy())

    if (MODELS / "oof_lgb.npy").exists():
        add("own_lgb", np.load(MODELS / "oof_lgb.npy"), np.load(MODELS / "pred_lgb.npy"))

    # stack133 nested seeds as members
    o133 = pd.read_parquet(BANK16 / "stack133_oof.parquet").set_index("id").loc[ids_tr]
    t133 = pd.read_parquet(BANK16 / "stack133_test.parquet").set_index("id").loc[ids_te]
    for c in [c for c in o133.columns if c.startswith("stack133")]:
        # test only has mean column — use it for all seeds
        add(f"s133_{c}", o133[c].to_numpy(), t133["stack133"].to_numpy())

    X = np.column_stack(pieces_oof)
    Xt = np.column_stack(pieces_test)
    print(f"members={len(names)} shape={X.shape}", flush=True)

    oof_stack = np.zeros(len(y))
    test_stack = np.zeros(len(Xt))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        sc = StandardScaler()
        Xtr, Xva, Xte = sc.fit_transform(X[tr]), sc.transform(X[va]), sc.transform(Xt)
        clf = LogisticRegression(C=0.05, max_iter=2000, solver="lbfgs", random_state=42 + fold)
        clf.fit(Xtr, y[tr])
        oof_stack[va] = clf.predict_proba(Xva)[:, 1]
        test_stack += clf.predict_proba(Xte)[:, 1] / 5
        print(f"fold={fold} stack={roc_auc_score(y[va], oof_stack[va]):.5f}", flush=True)

    auc = float(roc_auc_score(y, oof_stack))
    print(f"OOF v3 stack={auc:.5f}", flush=True)

    # Blend with stack133 test mean via OOF-tuned weight
    oof_133 = o133[[c for c in o133.columns if c.startswith("stack133")]].mean(axis=1).to_numpy()
    pred_133 = t133["stack133"].to_numpy()
    best = {"auc": auc, "w": 1.0, "mode": "stack_only"}
    for mode in ("prob", "rank"):
        for w in np.linspace(0.0, 1.0, 41):
            if mode == "prob":
                blend = w * oof_stack + (1 - w) * oof_133
            else:
                blend = w * _rank(oof_stack) + (1 - w) * _rank(oof_133)
            a = roc_auc_score(y, blend)
            if a > best["auc"]:
                best = {"auc": float(a), "w": float(w), "mode": mode}

    w = best["w"]
    if best["mode"] == "stack_only":
        test_p = test_stack
    elif best["mode"] == "prob":
        test_p = w * test_stack + (1 - w) * pred_133
    else:
        test_p = w * _rank(test_stack) + (1 - w) * _rank(pred_133)

    print(f"final blend AUC={best['auc']:.5f} mode={best['mode']} w={w:.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": ids_te, "attrition": test_p})
    sub.to_csv(OUT / "submission_v3.csv", index=False)
    sub.to_csv(OUT / "submission.csv", index=False)
    np.save(MODELS / "oof_v3.npy", oof_stack)
    np.save(MODELS / "pred_v3.npy", test_stack)
    meta = {"oof_auc": best["auc"], "stack_auc": auc, "n_members": len(names), "blend": best}
    (MODELS / "meta_v3.json").write_text(json.dumps(meta, indent=2))
    print("wrote submissions/submission_v3.csv", flush=True)


if __name__ == "__main__":
    main()
