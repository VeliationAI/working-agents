"""Upper-risk gated blends and residual specialists vs v20_pure. No submit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AMAN = DATA / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"
GIRAFFE = DATA / "oof_banks_d20" / "giraffe-pure-d20"
JUDGE = DATA / "oof_banks_d20" / "s6e12-oof-judge"
OUT = ROOT / "models" / "gate_residual_d20.json"
W_GRID = np.array([0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24, 0.32])


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    ranks = rankdata(s, method="average")
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1.0) * 0.5) / (n0 * n1))


def to_rank(x: np.ndarray) -> np.ndarray:
    return (rankdata(x, method="average") - 0.5) / len(x)


def nested_global(y, base, other, folds) -> dict:
    rb, ro = to_rank(base), to_rank(other)
    oof = np.zeros(len(y), dtype=np.float64)
    weights, wins = [], 0
    for tr, va in folds:
        best_w, best_auc = 0.0, -1.0
        for w in W_GRID:
            auc = fast_auc(y[tr], (1.0 - w) * rb[tr] + w * ro[tr])
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        oof[va] = (1.0 - best_w) * rb[va] + best_w * ro[va]
        weights.append(best_w)
        wins += int(fast_auc(y[va], oof[va]) > fast_auc(y[va], base[va]) + 1e-12)
    auc = fast_auc(y, oof)
    return {"auc": auc, "delta": auc - fast_auc(y, base), "mean_w": float(np.mean(weights)), "folds_won": wins}


def nested_upper_gate(y, base, other, folds, risk_cut: float = 0.50) -> dict:
    rb, ro = to_rank(base), to_rank(other)
    oof = np.zeros(len(y), dtype=np.float64)
    weights, wins = [], 0
    for tr, va in folds:
        gate_tr = (rb[tr] >= risk_cut).astype(np.float64)
        gate_va = (rb[va] >= risk_cut).astype(np.float64)
        best_w, best_auc = 0.0, -1.0
        for w in W_GRID:
            pred = rb[tr] + w * gate_tr * (ro[tr] - rb[tr])
            auc = fast_auc(y[tr], pred)
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        oof[va] = rb[va] + best_w * gate_va * (ro[va] - rb[va])
        weights.append(best_w)
        wins += int(fast_auc(y[va], oof[va]) > fast_auc(y[va], base[va]) + 1e-12)
    auc = fast_auc(y, oof)
    return {"auc": auc, "delta": auc - fast_auc(y, base), "mean_w": float(np.mean(weights)), "folds_won": wins}


def nested_residual_lgb(train: pd.DataFrame, y: np.ndarray, base: np.ndarray, folds) -> dict:
    import lightgbm as lgb

    feat_cols = [c for c in train.columns if c not in {"id", "attrition"}]
    X = train[feat_cols].copy()
    cat_cols = []
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes.astype(np.int32)
            cat_cols.append(c)
    z = logit(np.clip(to_rank(base), 1e-6, 1.0 - 1e-6))
    oof = np.zeros(len(y), dtype=np.float64)
    wins = 0
    for tr, va in folds:
        dtr = lgb.Dataset(X.iloc[tr], label=y[tr], init_score=z[tr], categorical_feature=cat_cols)
        dva = lgb.Dataset(X.iloc[va], label=y[va], init_score=z[va], reference=dtr, categorical_feature=cat_cols)
        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.03,
            "num_leaves": 8,
            "max_depth": 3,
            "min_data_in_leaf": 200,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 20.0,
            "verbosity": -1,
            "seed": 42,
        }
        model = lgb.train(
            params,
            dtr,
            num_boost_round=400,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        raw = model.predict(X.iloc[va], raw_score=True)
        oof[va] = expit(z[va] + raw)
        wins += int(fast_auc(y[va], oof[va]) > fast_auc(y[va], base[va]) + 1e-12)
        print(f"  residual fold auc={fast_auc(y[va], oof[va]):.6f} base={fast_auc(y[va], base[va]):.6f}", flush=True)
    auc = fast_auc(y, oof)
    return {"auc": auc, "delta": auc - fast_auc(y, base), "folds_won": wins, "oof": oof}


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    y = (train["attrition"].astype(str) == "Yes").to_numpy(int)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    v20 = np.load(AMAN / "oof_v20_pure.npy").astype(np.float64)
    v20_auc = fast_auc(y, v20)
    print(f"v20 {v20_auc:.6f}", flush=True)

    cands = {
        "giraffe_v6": np.load(GIRAFFE / "giraffe_v6_pure_moe_oof.npy").astype(np.float64),
        "k60_lgb": np.load(GIRAFFE / "giraffe_k60_manifold_lgb_oof.npy").astype(np.float64),
        "k60_mlp_upper": np.load(GIRAFFE / "giraffe_k60_manifold_mlp_upper_oof.npy").astype(np.float64),
    }
    judge = pd.read_csv(JUDGE / "base_oof.csv")
    if "id" in judge.columns:
        judge = judge.set_index("id").loc[train["id"]]
    cands["gpt2"] = judge["gpt2"].to_numpy(np.float64)
    cands["gentf_bag4"] = judge["gentf_fixed_bag4"].to_numpy(np.float64)

    rows = [
        {"name": "giraffe_v6", "note": "already scored: nested d=-0.000001"},
        {"name": "k60_lgb", "note": "already scored: nested d=+0.000000"},
        {"name": "k60_mlp_upper", "note": "already scored: nested d=+0.000000"},
        {"name": "gpt2", "note": "already scored: nested d=+0.000002"},
        {"name": "gentf_bag4", "note": "already scored: nested d=-0.000001"},
    ]
    print("training residual LGBM on v20 init_score...", flush=True)
    resid = nested_residual_lgb(train, y, v20, folds)
    print(f"residual nested {resid['auc']:.6f} d={resid['delta']:+.6f} won={resid['folds_won']}/5", flush=True)

    payload = {
        "v20_auc": v20_auc,
        "rows": [{k: v for k, v in r.items()} for r in rows],
        "residual": {k: v for k, v in resid.items() if k != "oof"},
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.save(ROOT / "models" / "oof_v20_residual_lgb.npy", resid["oof"])
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
