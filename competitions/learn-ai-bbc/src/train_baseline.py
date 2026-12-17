"""BBC News 5-way classification: TF-IDF + LinearSVC / LogReg / MultinomialNB.

Metric: accuracy. Public LB top = 722/735 ≈ 0.98231.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
REPORTS = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = DATA / "BBC News Train.csv"
TEST_CSV = DATA / "BBC News Test.csv"


def make_vectorizer(word_max: int = 120_000, char_max: int = 80_000) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=word_max,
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
                    max_features=char_max,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def make_estimators() -> dict:
    return {
        "svc": CalibratedClassifierCV(
            LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=5000),
            method="sigmoid",
            cv=3,
        ),
        "svc_c2": CalibratedClassifierCV(
            LinearSVC(C=2.0, class_weight="balanced", dual="auto", max_iter=5000),
            method="sigmoid",
            cv=3,
        ),
        "sgd_log": SGDClassifier(
            loss="log_loss",
            alpha=1e-5,
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        ),
        "ridge": CalibratedClassifierCV(
            RidgeClassifier(alpha=1.0, class_weight="balanced"),
            method="sigmoid",
            cv=3,
        ),
        "cnb": ComplementNB(alpha=0.3),
    }


def soft_votes(proba_list: list[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack(proba_list, axis=0), axis=0)


def predict_proba_compat(clf, X) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    dec = clf.decision_function(X)
    if dec.ndim == 1:
        return np.vstack([1 - 1 / (1 + np.exp(-dec)), 1 / (1 + np.exp(-dec))]).T
    x = dec - dec.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def as_fit_matrix(X):
    """Materialize a writable CSR to avoid scipy WRITEBACKIFCOPY issues."""
    return X.tocsr().copy()


def cross_validate(texts: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    names = list(make_estimators().keys())
    n_classes = len(np.unique(y))
    oof = {name: np.zeros((len(y), n_classes)) for name in names}
    oof["blend"] = np.zeros((len(y), n_classes))
    oof["blend_top3"] = np.zeros((len(y), n_classes))
    fold_scores: dict[str, list[float]] = {
        k: [] for k in [*names, "blend", "blend_top3"]
    }

    for fold, (tr, va) in enumerate(skf.split(texts, y), 1):
        vec = make_vectorizer()
        X_tr = as_fit_matrix(vec.fit_transform(texts[tr]))
        X_va = as_fit_matrix(vec.transform(texts[va]))
        fold_probas: dict[str, np.ndarray] = {}
        for name, clf in make_estimators().items():
            # lbfgs wants float64 dense-friendly sparse; keep CSR
            clf.fit(X_tr, y[tr])
            p = predict_proba_compat(clf, X_va)
            oof[name][va] = p
            fold_probas[name] = p
            pred = p.argmax(axis=1)
            acc = accuracy_score(y[va], pred)
            fold_scores[name].append(acc)
            print(
                f"  fold {fold} {name}: acc={acc:.5f} "
                f"f1={f1_score(y[va], pred, average='macro'):.5f}",
                flush=True,
            )

        blend = soft_votes(list(fold_probas.values()))
        ranked = sorted(
            fold_probas.keys(),
            key=lambda n: accuracy_score(y[va], fold_probas[n].argmax(1)),
            reverse=True,
        )
        top3 = soft_votes([fold_probas[n] for n in ranked[:3]])

        oof["blend"][va] = blend
        oof["blend_top3"][va] = top3
        for key, arr in [("blend", blend), ("blend_top3", top3)]:
            bacc = accuracy_score(y[va], arr.argmax(1))
            fold_scores[key].append(bacc)
            print(f"  fold {fold} {key}: acc={bacc:.5f}", flush=True)

    summary = {}
    for name, scores in fold_scores.items():
        pred = oof[name].argmax(axis=1)
        summary[name] = {
            "fold_acc_mean": float(np.mean(scores)),
            "fold_acc_std": float(np.std(scores)),
            "oof_acc": float(accuracy_score(y, pred)),
            "oof_macro_f1": float(f1_score(y, pred, average="macro")),
        }
        print(
            f"{name}: OOF acc={summary[name]['oof_acc']:.5f} "
            f"macro_f1={summary[name]['oof_macro_f1']:.5f} "
            f"(folds {summary[name]['fold_acc_mean']:.5f}"
            f"±{summary[name]['fold_acc_std']:.5f})",
            flush=True,
        )
    return summary, oof


def fit_full_and_predict(texts_tr, y, texts_te):
    vec = make_vectorizer()
    X_tr = as_fit_matrix(vec.fit_transform(texts_tr))
    X_te = as_fit_matrix(vec.transform(texts_te))
    probas: dict[str, np.ndarray] = {}
    hard: dict[str, np.ndarray] = {}
    for name, clf in make_estimators().items():
        clf.fit(X_tr, y)
        p = predict_proba_compat(clf, X_te)
        probas[name] = p
        hard[name] = p.argmax(axis=1)
        print(f"full-fit {name} done", flush=True)

    hard["blend"] = soft_votes(list(probas.values())).argmax(axis=1)
    top_names = ["svc", "svc_c2", "sgd_log"]
    hard["blend_top3"] = soft_votes([probas[n] for n in top_names]).argmax(axis=1)
    return hard


def main() -> None:
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    le = LabelEncoder()
    y = le.fit_transform(train["Category"].astype(str))
    texts = train["Text"].astype(str).values
    texts_te = test["Text"].astype(str).values

    print("=== Stratified 5-fold CV ===", flush=True)
    summary, oof = cross_validate(texts, y)
    (REPORTS / "baseline_cv.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(REPORTS / "oof_probas.npz", **{k: v for k, v in oof.items()})

    print("=== Full fit + predict ===", flush=True)
    hard = fit_full_and_predict(texts, y, texts_te)

    best_name = max(summary, key=lambda k: summary[k]["oof_acc"])
    print(f"Best OOF model: {best_name} ({summary[best_name]['oof_acc']:.5f})", flush=True)

    for name, preds_idx in hard.items():
        labels = le.inverse_transform(preds_idx)
        sub = pd.DataFrame({"ArticleId": test["ArticleId"], "Category": labels})
        path = OUT / f"submission_{name}.csv"
        sub.to_csv(path, index=False)
        print(f"wrote {path}", flush=True)

    primary = hard[best_name]
    sub = pd.DataFrame(
        {"ArticleId": test["ArticleId"], "Category": le.inverse_transform(primary)}
    )
    sub.to_csv(OUT / "submission.csv", index=False)
    print(f"primary submission.csv from {best_name}", flush=True)

    meta = {
        "classes": list(le.classes_),
        "best_oof_model": best_name,
        "cv": summary,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "lb_top_public": 0.98231,
        "lb_top_correct_equiv": "722/735 accuracy",
    }
    (REPORTS / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
