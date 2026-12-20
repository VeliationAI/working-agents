"""Score D20 afternoon OOF candidates vs v20_pure. Canonical 5-fold seed 42. No submit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AMAN = DATA / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"
JUDGE = DATA / "oof_banks_d20" / "s6e12-oof-judge"
GOLD = DATA / "oof_banks_d20" / "golden-signal-s6e12-members"
GOOD = DATA / "oof_banks_d20" / "goodpjw-artifacts-d20"
YDF = DATA / "ydf_out_d20"
OUT = ROOT / "models" / "score_d20_afternoon.json"
W_GRID = np.array([0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24, 0.32, 0.40, 0.50])


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    ys = y[order]
    n1 = float(ys.sum())
    n0 = float(len(ys) - n1)
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1.0) * 0.5) / (n0 * n1))


def to_rank(x: np.ndarray) -> np.ndarray:
    return (rankdata(x, method="average") - 0.5) / len(x)


def nested_rank_blend(y, base, other, folds) -> dict:
    rb = to_rank(base)
    ro = to_rank(other)
    oof = np.zeros(len(y), dtype=np.float64)
    weights = []
    wins = 0
    for tr, va in folds:
        best_w, best_auc = 0.0, -1.0
        ytr = y[tr]
        for w in W_GRID:
            auc = fast_auc(ytr, (1.0 - w) * rb[tr] + w * ro[tr])
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        pred = (1.0 - best_w) * rb[va] + best_w * ro[va]
        oof[va] = pred
        weights.append(best_w)
        wins += int(fast_auc(y[va], pred) > fast_auc(y[va], base[va]) + 1e-12)
    auc = fast_auc(y, oof)
    return {
        "auc": auc,
        "delta": auc - fast_auc(y, base),
        "mean_w": float(np.mean(weights)),
        "folds_won": wins,
    }


def load_npy(path: Path) -> np.ndarray:
    arr = np.load(path)
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
    y = (train["attrition"].astype(str) == "Yes").to_numpy(int)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    v20 = load_npy(AMAN / "oof_v20_pure.npy")
    v20_auc = fast_auc(y, v20)
    print(f"v20_pure {v20_auc:.6f}", flush=True)

    cands: dict[str, np.ndarray] = {}
    judge = pd.read_csv(JUDGE / "base_oof.csv")
    print("judge cols", list(judge.columns), "rows", len(judge), flush=True)
    if "id" in judge.columns:
        judge = judge.set_index("id").loc[train["id"]].reset_index()
    fold_match = None
    if "fold" in judge.columns:
        ours = np.empty(len(y), dtype=int)
        for i, (_, va) in enumerate(folds):
            ours[va] = i
        fold_match = float((judge["fold"].to_numpy() == ours).mean())
        print("judge fold_match", fold_match, flush=True)
    for col in judge.columns:
        if col in {"id", "fold"}:
            continue
        cands[f"next2060_{col}"] = judge[col].to_numpy(np.float64)

    yek = pd.read_csv(JUDGE / "yekenot_realmlp_oof.csv")
    yek_col = [c for c in yek.columns if c != "id"][0]
    if "id" in yek.columns:
        yek = yek.set_index("id").loc[train["id"]]
        cands["yekenot_realmlp"] = yek[yek_col].to_numpy(np.float64)
    else:
        cands["yekenot_realmlp"] = yek.iloc[:, -1].to_numpy(np.float64)

    cands["golden_dfm_s0"] = load_npy(GOLD / "own_dfm_s0_oof.npy")
    for p in sorted(GOOD.glob("*_oof.npy")):
        cands[f"goodpjw_{p.stem}"] = load_npy(p)
    for name in ["ydf_oblique_gbdt", "ydf_axis_gbdt"]:
        cands[name] = load_npy(YDF / f"oof_{name}.npy")

    rows = []
    for name, pred in cands.items():
        if len(pred) != len(y):
            print("SKIP len", name, len(pred), flush=True)
            continue
        solo = fast_auc(y, pred)
        rho = float(spearmanr(v20, pred).correlation)
        blend = nested_rank_blend(y, v20, pred, folds)
        row = {
            "name": name,
            "solo": solo,
            "spearman_v20": rho,
            "nested_auc": blend["auc"],
            "delta": blend["delta"],
            "mean_w": blend["mean_w"],
            "folds_won": blend["folds_won"],
        }
        rows.append(row)
        print(
            f"{name:32s} solo={solo:.6f} rho={rho:.6f} nested={blend['auc']:.6f} "
            f"d={blend['delta']:+.6f} w={blend['mean_w']:.3f} won={blend['folds_won']}/5",
            flush=True,
        )

    rows.sort(key=lambda r: r["nested_auc"], reverse=True)
    payload = {
        "v20_auc": v20_auc,
        "judge_fold_match": fold_match,
        "rows": rows,
        "best": rows[0] if rows else None,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("BEST", payload["best"], flush=True)


if __name__ == "__main__":
    main()
