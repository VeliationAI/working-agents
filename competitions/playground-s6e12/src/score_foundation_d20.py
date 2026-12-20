"""Score public Hugging Face tabular foundation-model OOFs against v20_pure.

Canonical split: StratifiedKFold(5, shuffle=True, random_state=42).
No competition submission.
"""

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
OUT_DIR = DATA / "nb_out_d20"
AMAN = DATA / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"
OUT = ROOT / "models" / "score_foundation_d20.json"
W_GRID = np.array([0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24, 0.32, 0.40, 0.50])


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    ranks = rankdata(s, method="average")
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
    return {
        "auc": auc,
        "delta": auc - fast_auc(y, base),
        "mean_w": float(np.mean(weights)),
        "weights": weights,
        "folds_won": wins,
    }


def align_csv(path: Path, ids: pd.Series, col: str) -> np.ndarray:
    df = pd.read_csv(path)
    if "id" not in df.columns:
        raise ValueError(f"{path} has no id column: {list(df.columns)}")
    if df["id"].duplicated().any():
        raise ValueError(f"{path} has duplicate ids")
    aligned = df.set_index("id").loc[ids.to_numpy(), col]
    return aligned.to_numpy(np.float64)


def fold_aucs(y, pred, folds) -> list[float]:
    return [fast_auc(y[va], pred[va]) for _, va in folds]


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    y = (train["attrition"].astype(str) == "Yes").to_numpy(int)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    v20 = np.load(AMAN / "oof_v20_pure.npy").astype(np.float64)
    v20_auc = fast_auc(y, v20)
    print(f"v20_pure {v20_auc:.6f}", flush=True)

    cands: dict[str, np.ndarray] = {}
    cands["tabpfn4_philipp"] = align_csv(
        OUT_DIR / "philippsinger_tabpfn-4-starter" / "oof.csv", train["id"], "attrition"
    )
    zdir = OUT_DIR / "zangar09417_s6e12-ft-t-mlp-plr-tabpfn-stack-0-83723"
    for name in ["tabpfn", "ft_transformer", "mlp_plr"]:
        cands[f"zangar_{name}"] = np.load(zdir / f"oof_{name}.npy").astype(np.float64).reshape(-1)

    xai = OUT_DIR / "kirikiti_s6e12-pfn-gbdt-xai" / "oof_xai_gbdt_s6e12.csv"
    if xai.exists():
        for col in ["CatBoost_XAI", "LGBM_XAI"]:
            cands[f"kirikiti_{col}"] = align_csv(xai, train["id"], col)

    rows = []
    for name, pred in cands.items():
        if len(pred) != len(y) or not np.isfinite(pred).all():
            rows.append({"name": name, "error": f"invalid shape/values {pred.shape}"})
            continue
        solo = fast_auc(y, pred)
        rank_blend = nested_blend(y, v20, pred, folds, probit=False)
        probit_blend = nested_blend(y, v20, pred, folds, probit=True)
        corr = float(spearmanr(v20, pred).statistic)
        row = {
            "name": name,
            "solo_auc": solo,
            "fold_auc": fold_aucs(y, pred, folds),
            "spearman_vs_v20": corr,
            "nested_rank": rank_blend,
            "nested_probit": probit_blend,
        }
        rows.append(row)
        print(
            f"{name}: solo={solo:.6f} corr={corr:.5f} "
            f"rank={rank_blend['auc']:.6f} d={rank_blend['delta']:+.6f} "
            f"w={rank_blend['mean_w']:.3f} won={rank_blend['folds_won']}/5 "
            f"probit={probit_blend['auc']:.6f} d={probit_blend['delta']:+.6f} "
            f"won={probit_blend['folds_won']}/5",
            flush=True,
        )

    test_rows = []
    live = pd.read_csv(ROOT / "submissions" / "submission_mzishran_083936.csv")
    live = live.set_index("id").loc[test["id"].to_numpy(), "attrition"].to_numpy(np.float64)
    test_files = {
        "tabpfn4_philipp": OUT_DIR / "philippsinger_tabpfn-4-starter" / "submission.csv",
        "tabpfn35_gaurav": OUT_DIR / "gauravduttaiiitb_s6e12-tabpfn-3-5-context-250-000-0-83589" / "TabPFN.csv",
        "tabpfn4_liam": OUT_DIR / "liamob96_s6e12-tabpfn-4" / "submission.csv",
        "kirikiti_submission": OUT_DIR / "kirikiti_s6e12-pfn-gbdt-xai" / "submission.csv",
    }
    for name, path in test_files.items():
        if not path.exists():
            continue
        pred = align_csv(path, test["id"], "attrition")
        corr = float(spearmanr(live, pred).statistic)
        test_rows.append({"name": name, "rows": int(len(pred)), "spearman_vs_live_083936": corr})
        print(f"test {name}: spearman vs live 0.83936 = {corr:.5f}", flush=True)

    ztest = zdir / "test_tabpfn.npy"
    if ztest.exists():
        pred = np.load(ztest).astype(np.float64).reshape(-1)
        corr = float(spearmanr(live, pred).statistic)
        test_rows.append({"name": "zangar_tabpfn", "rows": int(len(pred)), "spearman_vs_live_083936": corr})
        print(f"test zangar_tabpfn: spearman vs live 0.83936 = {corr:.5f}", flush=True)

    payload = {
        "v20_auc": v20_auc,
        "split": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "submissions": 0,
        "oof": rows,
        "test_similarity": test_rows,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
