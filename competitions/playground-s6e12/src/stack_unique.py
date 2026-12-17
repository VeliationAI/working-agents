"""OOF-tune a compact stack of unique public members + own trees.

Focus: Super-Bank / stack133 plus Field-LLR / FO10 / GIRAFFE / own XGB.
Avoids combinatorial explosion; writes a few ranked submissions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
BANK16 = DATA / "oof_banks" / "s6e12-oof-test-predictions-16-models-one-split"
SUPER = DATA / "oof_banks" / "s6e12-oof-super-bank"
GB = DATA / "oof_banks" / "s6e12-oof-bank-glmboost-token-te"
GIR = DATA / "oof_banks" / "s6e12-giraffe-pure-oof-bank"


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, float).ravel(), -50, 50)))


def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(a).ravel()).rank(method="average").to_numpy() / len(a)


def _as_prob(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float).ravel()
    if a.min() >= 0 and a.max() <= 1:
        return a
    return _sig(a)


def _load() -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], pd.Series]:
    train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    y = train["attrition"].astype(str).eq("Yes").astype(int).to_numpy()
    ids = test["id"]

    oof: dict[str, np.ndarray] = {}
    pred: dict[str, np.ndarray] = {}

    oof["super"] = _sig(np.load(SUPER / "stack" / "stack_oof_logit.npy"))
    pred["super"] = _sig(np.load(SUPER / "stack" / "stack_test_logit.npy"))

    for name in ("fieldllr_lr", "fo10_mean", "glmboost_xgb3", "glmboost_lgb4"):
        oof[name] = _as_prob(np.load(GB / f"{name}_oof.npy"))
        pred[name] = _as_prob(np.load(GB / f"{name}_test.npy"))

    for name in ("giraffe_clean_glm94", "giraffe_clean_reslgb94", "giraffe_halnet_v2"):
        oof[name] = _as_prob(np.load(GIR / f"{name}_oof.npy"))
        pred[name] = _as_prob(np.load(GIR / f"{name}_test.npy"))

    for tag in ("lgb", "xgb"):
        op, tp = MODELS / f"oof_{tag}.npy", MODELS / f"pred_{tag}.npy"
        if op.exists() and tp.exists():
            oof[tag] = np.load(op)
            pred[tag] = np.load(tp)

    o133 = pd.read_parquet(BANK16 / "stack133_oof.parquet").set_index("id").loc[train["id"]]
    t133 = pd.read_parquet(BANK16 / "stack133_test.parquet").set_index("id").loc[test["id"]]
    cols = [c for c in o133.columns if c.startswith("stack133")]
    oof["s133"] = o133[cols].mean(axis=1).to_numpy()
    pred["s133"] = t133["stack133"].to_numpy()

    return y, oof, pred, ids


def main() -> None:
    y, oof, pred, ids = _load()
    print("AUCs:", flush=True)
    for k, v in sorted(oof.items(), key=lambda kv: -roc_auc_score(y, kv[1])):
        print(f"  {roc_auc_score(y, v):.5f} {k}", flush=True)

    names = list(oof)
    Xr = np.column_stack([_rank(oof[n]) for n in names])
    Xtr = np.column_stack([_rank(pred[n]) for n in names])

    oof_p = np.zeros(len(y))
    test_p = np.zeros(len(ids))
    coefs = []
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for tr, va in skf.split(Xr, y):
        clf = LogisticRegression(C=0.3, max_iter=800, solver="lbfgs")
        clf.fit(Xr[tr], y[tr])
        oof_p[va] = clf.predict_proba(Xr[va])[:, 1]
        test_p += clf.predict_proba(Xtr)[:, 1] / 5.0
        coefs.append(clf.coef_.ravel())

    auc = float(roc_auc_score(y, oof_p))
    mean_c = np.mean(coefs, axis=0)
    print(f"logit-rank OOF={auc:.5f}", flush=True)
    for c, n in sorted(zip(mean_c, names), key=lambda z: -abs(z[0]))[:12]:
        print(f"  {c:+.4f} {n}", flush=True)

    best = None
    for a in ("super", "s133"):
        for b in ("fieldllr_lr", "fo10_mean", "giraffe_clean_glm94", "giraffe_halnet_v2", "xgb"):
            if b not in oof:
                continue
            for mode in ("rank", "prob"):
                for w in np.linspace(0.0, 1.0, 21):
                    if mode == "rank":
                        blend = w * _rank(oof[a]) + (1 - w) * _rank(oof[b])
                        tp = w * _rank(pred[a]) + (1 - w) * _rank(pred[b])
                    else:
                        blend = w * oof[a] + (1 - w) * oof[b]
                        tp = w * pred[a] + (1 - w) * pred[b]
                    aa = float(roc_auc_score(y, blend))
                    if best is None or aa > best["auc"]:
                        best = {"auc": aa, "a": a, "b": b, "w": float(w), "mode": mode, "pred": tp}
    assert best is not None
    print(
        f"best pair AUC={best['auc']:.5f} {best['mode']} "
        f"w_{best['a']}={best['w']:.2f} + {best['b']}",
        flush=True,
    )

    # 3-way super / s133 / fieldllr
    tri_best = None
    for w_s in np.linspace(0.5, 0.9, 9):
        for w_f in np.linspace(0.05, 0.25, 5):
            w133 = 1.0 - w_s - w_f
            if w133 < 0.05:
                continue
            blend = (
                w_s * _rank(oof["super"])
                + w133 * _rank(oof["s133"])
                + w_f * _rank(oof["fieldllr_lr"])
            )
            aa = float(roc_auc_score(y, blend))
            if tri_best is None or aa > tri_best["auc"]:
                tri_best = {
                    "auc": aa,
                    "w_s": float(w_s),
                    "w_f": float(w_f),
                    "w133": float(w133),
                    "pred": (
                        w_s * _rank(pred["super"])
                        + w133 * _rank(pred["s133"])
                        + w_f * _rank(pred["fieldllr_lr"])
                    ),
                }
    assert tri_best is not None
    print(
        f"best tri AUC={tri_best['auc']:.5f} "
        f"super={tri_best['w_s']:.2f} s133={tri_best['w133']:.2f} "
        f"fieldllr={tri_best['w_f']:.2f}",
        flush=True,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "attrition": test_p}).to_csv(
        OUT / "submission_logit_rank_stack.csv", index=False
    )
    pd.DataFrame({"id": ids, "attrition": best["pred"]}).to_csv(
        OUT / "submission_best_pair.csv", index=False
    )
    pd.DataFrame({"id": ids, "attrition": tri_best["pred"]}).to_csv(
        OUT / "submission_tri_unique.csv", index=False
    )
    # Super + Field-LLR residual (unique GenTF signal not fully in Super)
    for w, tag in ((0.90, "90"), (0.85, "85"), (0.80, "80")):
        b = w * _rank(pred["super"]) + (1 - w) * _rank(pred["fieldllr_lr"])
        pd.DataFrame({"id": ids, "attrition": b}).to_csv(
            OUT / f"submission_super_fieldllr_r{tag}.csv", index=False
        )

    meta = {
        "logit_rank_oof": auc,
        "coefs": {n: float(c) for n, c in zip(names, mean_c)},
        "best_pair": {k: best[k] for k in ("auc", "a", "b", "w", "mode")},
        "best_tri": {k: tri_best[k] for k in ("auc", "w_s", "w_f", "w133")},
    }
    (MODELS / "meta_logit_rank_stack.json").write_text(json.dumps(meta, indent=2))
    print("wrote submissions + models/meta_logit_rank_stack.json", flush=True)


if __name__ == "__main__":
    main()
