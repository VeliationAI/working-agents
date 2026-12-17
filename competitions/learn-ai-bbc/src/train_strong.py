"""Stronger BBC News pipeline: multi-seed SVC bags + C sweep + soft blend.

Goal: push past public 0.98231 (722/735) toward 723+/735.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
REPORTS = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

C_GRID = [0.5, 1.0, 1.5, 2.0, 3.0]
SEEDS = [42, 7, 123, 2024, 99]


def make_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=150_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=100_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def as_csr(X):
    return X.tocsr().copy()


def soft(dec_or_proba: np.ndarray) -> np.ndarray:
    if dec_or_proba.ndim == 1:
        return np.vstack(
            [1 - 1 / (1 + np.exp(-dec_or_proba)), 1 / (1 + np.exp(-dec_or_proba))]
        ).T
    x = dec_or_proba - dec_or_proba.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def proba_of(clf, X) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    return soft(clf.decision_function(X))


def fit_predict_fold(X_tr, y_tr, X_va, seed: int) -> np.ndarray:
    """Bag of calibrated SVC over C grid + SGD log, averaged."""
    parts = []
    for C in C_GRID:
        clf = CalibratedClassifierCV(
            LinearSVC(
                C=C,
                class_weight="balanced",
                dual="auto",
                max_iter=5000,
                random_state=seed,
            ),
            method="sigmoid",
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
        )
        clf.fit(X_tr, y_tr)
        parts.append(proba_of(clf, X_va))
    sgd = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=4000,
        class_weight="balanced",
        random_state=seed,
    )
    sgd.fit(X_tr, y_tr)
    parts.append(proba_of(sgd, X_va))
    return np.mean(np.stack(parts, axis=0), axis=0)


def cross_validate(texts, y, n_splits=5):
    n_classes = len(np.unique(y))
    oof = np.zeros((len(y), n_classes))
    fold_accs = []
    for fold, (tr, va) in enumerate(
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(texts, y),
        1,
    ):
        vec = make_vectorizer()
        X_tr = as_csr(vec.fit_transform(texts[tr]))
        X_va = as_csr(vec.transform(texts[va]))
        seed_parts = []
        for seed in SEEDS:
            seed_parts.append(fit_predict_fold(X_tr, y[tr], X_va, seed))
        blend = np.mean(np.stack(seed_parts, axis=0), axis=0)
        oof[va] = blend
        acc = accuracy_score(y[va], blend.argmax(1))
        fold_accs.append(acc)
        print(
            f"fold {fold}: acc={acc:.5f} "
            f"f1={f1_score(y[va], blend.argmax(1), average='macro'):.5f}",
            flush=True,
        )
    oof_acc = float(accuracy_score(y, oof.argmax(1)))
    summary = {
        "oof_acc": oof_acc,
        "oof_macro_f1": float(f1_score(y, oof.argmax(1), average="macro")),
        "fold_acc_mean": float(np.mean(fold_accs)),
        "fold_acc_std": float(np.std(fold_accs)),
        "c_grid": C_GRID,
        "seeds": SEEDS,
    }
    print(
        f"STRONG OOF acc={oof_acc:.5f} "
        f"(folds {summary['fold_acc_mean']:.5f}±{summary['fold_acc_std']:.5f})",
        flush=True,
    )
    return summary, oof


def fit_full(texts_tr, y, texts_te):
    vec = make_vectorizer()
    X_tr = as_csr(vec.fit_transform(texts_tr))
    X_te = as_csr(vec.transform(texts_te))
    seed_parts = []
    for seed in SEEDS:
        seed_parts.append(fit_predict_fold(X_tr, y, X_te, seed))
        print(f"full seed {seed} done", flush=True)
    return np.mean(np.stack(seed_parts, axis=0), axis=0)


def main() -> None:
    train = pd.read_csv(DATA / "BBC News Train.csv")
    test = pd.read_csv(DATA / "BBC News Test.csv")
    le = LabelEncoder()
    y = le.fit_transform(train["Category"].astype(str))
    texts = train["Text"].astype(str).values
    texts_te = test["Text"].astype(str).values

    print("=== Strong multi-seed CV ===", flush=True)
    summary, oof = cross_validate(texts, y)
    (REPORTS / "strong_cv.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(REPORTS / "strong_oof.npz", oof=oof)

    print("=== Full fit ===", flush=True)
    proba = fit_full(texts, y, texts_te)
    labels = le.inverse_transform(proba.argmax(1))
    sub = pd.DataFrame({"ArticleId": test["ArticleId"], "Category": labels})
    path = OUT / "submission_strong.csv"
    sub.to_csv(path, index=False)
    # Also overwrite primary if better than baseline OOF
    baseline = json.loads((REPORTS / "baseline_cv.json").read_text(encoding="utf-8"))
    best_base = max(baseline.values(), key=lambda d: d["oof_acc"])["oof_acc"]
    if summary["oof_acc"] >= best_base:
        sub.to_csv(OUT / "submission.csv", index=False)
        print(f"updated submission.csv (strong OOF {summary['oof_acc']:.5f} >= {best_base:.5f})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
