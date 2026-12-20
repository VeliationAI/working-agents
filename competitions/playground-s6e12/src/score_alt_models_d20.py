"""Nested blend of alternative-model OOFs against v20_pure. No submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AMAN = DATA / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"
OUT = ROOT / "models" / "score_alt_models_d20.json"
W_GRID = np.array([0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24, 0.32, 0.40, 0.50])

SOURCES = {
    "tabicl_original_context": ROOT / "models" / "foundation_d20" / "oof_tabicl_original_context.npy",
    "h2o_automl": DATA / "nb_out_d20" / "own_h2o" / "oof_h2o_automl.npy",
    "tabicl_v2_5f": DATA / "nb_out_d20" / "own_tabicl" / "oof_tabicl_v2.npy",
    "distilbert_text": DATA / "nb_out_d20" / "own_distilbert" / "oof_distilbert.npy",
    "ydf_rf_v3": DATA / "nb_out_d20" / "own_ydf_v3" / "oof_ydf_rf.npy",
    "ydf_axis_v3": DATA / "nb_out_d20" / "own_ydf_v3" / "oof_ydf_axis_gbdt.npy",
    "ydf_oblique_v3": DATA / "nb_out_d20" / "own_ydf_v3" / "oof_ydf_oblique_gbdt.npy",
}


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    ranks = rankdata(np.asarray(s, dtype=np.float64), method="average")
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1.0) * 0.5) / (n0 * n1))


def to_rank(x: np.ndarray) -> np.ndarray:
    return (rankdata(x, method="average") - 0.5) / len(x)


def nested_blend(y, base, other, folds, probit: bool) -> dict:
    rb, ro = to_rank(base), to_rank(other)
    if probit:
        rb = ndtri(np.clip(rb, 1e-6, 1 - 1e-6))
        ro = ndtri(np.clip(ro, 1e-6, 1 - 1e-6))
    oof = np.zeros(len(y), dtype=np.float64)
    weights, wins = [], 0
    for tr, va in folds:
        best_w, best_auc = 0.0, -1.0
        for w in W_GRID:
            auc = fast_auc(y[tr], (1.0 - w) * rb[tr] + w * ro[tr])
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        pred = (1.0 - best_w) * rb[va] + best_w * ro[va]
        oof[va] = pred
        weights.append(best_w)
        wins += int(fast_auc(y[va], pred) > fast_auc(y[va], base[va]) + 1e-12)
    auc = fast_auc(y, oof)
    return {"auc": auc, "delta": auc - fast_auc(y, base), "mean_w": float(np.mean(weights)), "weights": weights, "folds_won": wins}


def load_pred(path: Path, ids: pd.Series) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.float64).reshape(-1)
    df = pd.read_csv(path)
    col = "attrition" if "attrition" in df.columns else df.columns[-1]
    return df.set_index("id").loc[ids.to_numpy(), col].to_numpy(np.float64)


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
    y = (train["attrition"].astype(str) == "Yes").to_numpy(int)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    v20 = np.load(AMAN / "oof_v20_pure.npy").astype(np.float64)
    base_auc = fast_auc(y, v20)
    print(f"v20_pure {base_auc:.6f}", flush=True)
    rows = []
    for name, path in SOURCES.items():
        if not path.exists():
            rows.append({"name": name, "status": "missing"})
            print(f"{name}: missing", flush=True)
            continue
        pred = load_pred(path, train["id"])
        if len(pred) != len(y) or not np.isfinite(pred).all() or np.nanstd(pred) == 0:
            rows.append({"name": name, "status": "invalid", "shape": list(pred.shape)})
            print(f"{name}: invalid", flush=True)
            continue
        # Partial OOF files saved mid-run contain zeros for unfinished folds.
        covered = np.ones(len(y), dtype=bool)
        if np.any(pred == 0):
            zero_frac = float(np.mean(pred == 0))
            if zero_frac > 0.05:
                rows.append({"name": name, "status": "incomplete", "zero_fraction": zero_frac})
                print(f"{name}: incomplete zero_fraction={zero_frac:.3f}", flush=True)
                continue
        solo = fast_auc(y, pred)
        rank_b = nested_blend(y, v20, pred, folds, probit=False)
        prob_b = nested_blend(y, v20, pred, folds, probit=True)
        row = {
            "name": name,
            "status": "scored",
            "solo_auc": solo,
            "fold_auc": [fast_auc(y[va], pred[va]) for _, va in folds],
            "spearman_vs_v20": float(spearmanr(v20, pred).statistic),
            "nested_rank": rank_b,
            "nested_probit": prob_b,
        }
        rows.append(row)
        print(
            f"{name}: solo={solo:.6f} corr={row['spearman_vs_v20']:.5f} "
            f"rank={rank_b['auc']:.6f} d={rank_b['delta']:+.6f} w={rank_b['mean_w']:.3f} won={rank_b['folds_won']}/5 "
            f"probit={prob_b['auc']:.6f} d={prob_b['delta']:+.6f} won={prob_b['folds_won']}/5",
            flush=True,
        )
    payload = {"v20_auc": base_auc, "submissions": 0, "rows": rows}
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
