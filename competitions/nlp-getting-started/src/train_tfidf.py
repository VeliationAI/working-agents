"""TF-IDF + LinearSVC / LogisticRegression baseline with Stratified CV F1."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from .clean import build_text_features, decode_keyword

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
N_SPLITS = 5
SEED = 42


def _keyword_onehot(train_kw: pd.Series, test_kw: pd.Series):
    train_k = train_kw.map(decode_keyword)
    test_k = test_kw.map(decode_keyword)
    cats = sorted(set(train_k) | set(test_k) | {""})
    idx = {c: i for i, c in enumerate(cats)}
    def enc(s: pd.Series) -> sparse.csr_matrix:
        rows = np.arange(len(s))
        cols = s.map(idx).to_numpy()
        data = np.ones(len(s), dtype=np.float32)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(s), len(cats)))
    return enc(train_k), enc(test_k), cats


def train() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")
    y = train_df["target"].to_numpy()
    ids = test_df["id"].copy()

    # Text: cleaned tweet only (keyword as separate sparse one-hot — not hard labels)
    X_text = build_text_features(train_df, use_keyword=False)
    X_test_text = build_text_features(test_df, use_keyword=False)
    kw_tr, kw_te, kw_cats = _keyword_onehot(train_df["keyword"], test_df["keyword"])

    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=50_000,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=40_000,
        sublinear_tf=True,
    )

    t0 = time.time()
    W = word.fit_transform(X_text)
    C = char.fit_transform(X_text)
    W_te = word.transform(X_test_text)
    C_te = char.transform(X_test_text)
    X = sparse.hstack([W, C, kw_tr]).tocsr()
    X_te = sparse.hstack([W_te, C_te, kw_te]).tocsr()
    print(f"features={X.shape[1]} kw_cats={len(kw_cats)} vectorize={time.time()-t0:.1f}s", flush=True)

    models = {
        "logreg": LogisticRegression(
            C=2.0,
            max_iter=2000,
            solver="saga",
            class_weight="balanced",
            random_state=SEED,
        ),
        "svc": LinearSVC(C=0.5, class_weight="balanced", dual=False, random_state=SEED),
    }

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = {k: np.zeros(len(y), dtype=np.float64) for k in models}
    pred = {k: np.zeros(len(test_df), dtype=np.float64) for k in models}
    fold_scores: dict[str, list[float]] = {k: [] for k in models}

    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        for name, clf in models.items():
            # fresh clone via params
            from sklearn.base import clone

            m = clone(clf)
            m.fit(X[tr], y[tr])
            if hasattr(m, "predict_proba"):
                oof[name][va] = m.predict_proba(X[va])[:, 1]
                pred[name] += m.predict_proba(X_te)[:, 1] / N_SPLITS
            else:
                # decision_function → sigmoid-ish via rank; use raw for threshold search
                oof[name][va] = m.decision_function(X[va])
                pred[name] += m.decision_function(X_te) / N_SPLITS
            # fold F1 at 0.5 for proba; for SVC use 0 threshold
            if name == "svc":
                f1 = f1_score(y[va], (oof[name][va] > 0).astype(int))
            else:
                f1 = f1_score(y[va], (oof[name][va] >= 0.5).astype(int))
            fold_scores[name].append(float(f1))
            print(f"fold={fold} {name} f1={f1:.5f}", flush=True)

    def best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
        # search thresholds; for SVC scores are unbounded
        lo, hi = float(np.min(scores)), float(np.max(scores))
        best_t, best_f = 0.5, -1.0
        for t in np.linspace(lo, hi, 101):
            f = f1_score(labels, (scores >= t).astype(int))
            if f > best_f:
                best_f, best_t = f, float(t)
        return best_t, best_f

    meta: dict = {"folds": fold_scores, "cv": {}}
    submissions = {}

    for name in models:
        t, f = best_threshold(oof[name], y)
        meta["cv"][name] = {"oof_f1": f, "threshold": t}
        print(f"{name} OOF F1={f:.5f} thr={t:.4f}", flush=True)
        pred_bin = (pred[name] >= t).astype(int)
        path = OUT / f"submission_tfidf_{name}.csv"
        pd.DataFrame({"id": ids, "target": pred_bin}).to_csv(path, index=False)
        submissions[name] = str(path)

    # Soft blend: normalize SVC scores to [0,1] via rank, average with logreg
    from scipy.stats import rankdata

    def to_unit(a: np.ndarray) -> np.ndarray:
        return (rankdata(a) - 1) / max(len(a) - 1, 1)

    blend_oof = 0.55 * oof["logreg"] + 0.45 * to_unit(oof["svc"])
    blend_pred = 0.55 * pred["logreg"] + 0.45 * to_unit(pred["svc"])
    t, f = best_threshold(blend_oof, y)
    meta["cv"]["blend"] = {"oof_f1": f, "threshold": t}
    print(f"blend OOF F1={f:.5f} thr={t:.4f}", flush=True)
    path = OUT / "submission_tfidf_blend.csv"
    pd.DataFrame({"id": ids, "target": (blend_pred >= t).astype(int)}).to_csv(path, index=False)
    # also default submission.csv = best of blend vs individuals
    best_name = max(meta["cv"], key=lambda k: meta["cv"][k]["oof_f1"])
    best_path = OUT / "submission.csv"
    if best_name == "blend":
        pd.DataFrame({"id": ids, "target": (blend_pred >= t).astype(int)}).to_csv(best_path, index=False)
    else:
        src = OUT / f"submission_tfidf_{best_name}.csv"
        best_path.write_bytes(src.read_bytes())
    meta["best"] = best_name
    meta["best_oof_f1"] = meta["cv"][best_name]["oof_f1"]
    meta["submission"] = str(best_path)
    meta["elapsed_s"] = time.time() - t0

    (MODELS / "meta_tfidf.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.save(MODELS / "oof_tfidf_logreg.npy", oof["logreg"])
    np.save(MODELS / "oof_tfidf_svc.npy", oof["svc"])
    np.save(MODELS / "pred_tfidf_logreg.npy", pred["logreg"])
    np.save(MODELS / "pred_tfidf_svc.npy", pred["svc"])
    print(json.dumps({"best": best_name, "oof_f1": meta["best_oof_f1"]}, indent=2), flush=True)
    return meta


if __name__ == "__main__":
    train()
