"""Strong TF-IDF + LinearSVC baseline for Name That LLM.

Validation: GroupKFold by prompt_id (unseen prompts), balanced accuracy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k3",
]


def make_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=200_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=200_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    le = LabelEncoder().fit(MODELS)
    y = le.transform(train["model"].values)
    groups = train["prompt_id"].astype(str).values
    texts = train["text"].astype(str).values

    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(train), dtype=object)
    fold_scores = []

    for fold, (tr, va) in enumerate(gkf.split(texts, y, groups), 1):
        vec = make_vectorizer()
        Xtr = vec.fit_transform(texts[tr])
        Xva = vec.transform(texts[va])
        clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=5000)
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xva)
        oof[va] = le.inverse_transform(pred)
        score = balanced_accuracy_score(y[va], pred)
        fold_scores.append(float(score))
        print(f"fold {fold}: balanced_acc={score:.4f}")

    oof_score = balanced_accuracy_score(y, le.transform(oof))
    print(f"OOF balanced_acc={oof_score:.4f} mean_fold={np.mean(fold_scores):.4f}")

    # Fit full model for submission (interactive test has 3 rows; competition rerun has ~4000)
    vec = make_vectorizer()
    X = vec.fit_transform(texts)
    clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=5000)
    clf.fit(X, y)
    test_pred = le.inverse_transform(clf.predict(vec.transform(test["text"].astype(str).values)))
    sub = pd.DataFrame({"id": test["id"], "model": test_pred})
    assert set(sub["model"]).issubset(set(MODELS))
    path = OUT / "submission_baseline.parquet"
    sub.to_parquet(path, index=False)
    print("wrote", path, sub.shape)

    report = {
        "oof_balanced_accuracy": oof_score,
        "fold_scores": fold_scores,
        "n_train": int(len(train)),
        "n_test_local": int(len(test)),
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "baseline_cv.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
