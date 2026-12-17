"""Blend TF-IDF OOF probs with BERT OOF probs; emit submission_ensemble.csv."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"


def _unit(a: np.ndarray) -> np.ndarray:
    return (rankdata(a) - 1) / max(len(a) - 1, 1)


def _best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.2, 0.8, 61):
        f = f1_score(labels, (scores >= t).astype(int))
        if f > best_f:
            best_f, best_t = float(f), float(t)
    return best_t, best_f


def main() -> None:
    y = pd.read_csv(DATA / "train.csv")["target"].to_numpy()
    ids = pd.read_csv(DATA / "test.csv")["id"]

    oof_lr = np.load(MODELS / "oof_tfidf_logreg.npy")
    pred_lr = np.load(MODELS / "pred_tfidf_logreg.npy")
    oof_svc = np.load(MODELS / "oof_tfidf_svc.npy")
    pred_svc = np.load(MODELS / "pred_tfidf_svc.npy")

    bert_oof_paths = sorted(MODELS.glob("oof_distilbert*.npy")) + sorted(
        MODELS.glob("oof_deberta*.npy")
    )
    parts_oof = [0.35 * oof_lr + 0.25 * _unit(oof_svc)]
    parts_pred = [0.35 * pred_lr + 0.25 * _unit(pred_svc)]
    w_classic = 0.6

    if bert_oof_paths:
        oof_b = np.load(bert_oof_paths[0])
        tag = bert_oof_paths[0].stem.replace("oof_", "")
        pred_b = np.load(MODELS / f"pred_{tag}.npy")
        parts_oof = [w_classic * (0.55 * oof_lr + 0.45 * _unit(oof_svc)) + (1 - w_classic) * oof_b]
        parts_pred = [
            w_classic * (0.55 * pred_lr + 0.45 * _unit(pred_svc)) + (1 - w_classic) * pred_b
        ]
        # also try weight grid
        best = None
        for w in np.linspace(0.2, 0.8, 13):
            blend = w * (0.55 * oof_lr + 0.45 * _unit(oof_svc)) + (1 - w) * oof_b
            thr, f = _best_threshold(blend, y)
            if best is None or f > best[0]:
                best = (f, thr, w, blend)
        assert best is not None
        f, thr, w, blend_oof = best
        blend_pred = w * (0.55 * pred_lr + 0.45 * _unit(pred_svc)) + (1 - w) * pred_b
        print(f"ensemble OOF F1={f:.5f} thr={thr:.4f} classic_w={w:.3f}", flush=True)
    else:
        blend_oof = parts_oof[0]
        blend_pred = parts_pred[0]
        thr, f = _best_threshold(blend_oof, y)
        print(f"classic-only blend OOF F1={f:.5f} thr={thr:.4f}", flush=True)
        w = 1.0

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "submission_ensemble.csv"
    pd.DataFrame({"id": ids, "target": (blend_pred >= thr).astype(int)}).to_csv(path, index=False)
    # promote if best
    default = OUT / "submission.csv"
    pd.DataFrame({"id": ids, "target": (blend_pred >= thr).astype(int)}).to_csv(default, index=False)
    meta = {"oof_f1": f, "threshold": thr, "classic_weight": float(w), "submission": str(path)}
    (MODELS / "meta_ensemble.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
