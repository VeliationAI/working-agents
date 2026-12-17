"""TF-IDF + LinearSVC / LogReg baseline for Movie Review Sentiment (5-class).

Metric: categorical accuracy (phrase-level).
Validation: StratifiedKFold on phrases; also report SentenceId GroupKFold
(more conservative; phrases share sentence context).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
REPORTS = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


def make_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=300_000,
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
                    max_features=200_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train.tsv", sep="\t")
    test = pd.read_csv(DATA / "test.tsv", sep="\t")
    train["Phrase"] = train["Phrase"].fillna("").astype(str)
    test["Phrase"] = test["Phrase"].fillna("").astype(str)
    return train, test


def cv_accuracy(
    texts: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    mode: str,
    n_splits: int = 5,
) -> dict:
    if mode == "stratified":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = splitter.split(texts, y)
    else:
        splitter = GroupKFold(n_splits=n_splits)
        splits = splitter.split(texts, y, groups)

    fold_scores: list[float] = []
    oof = np.zeros(len(y), dtype=np.int64)

    for fold, (tr, va) in enumerate(splits, 1):
        vec = make_vectorizer()
        Xtr = vec.fit_transform(texts[tr])
        Xva = vec.transform(texts[va])
        clf = LinearSVC(C=0.5, dual="auto", max_iter=4000)
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xva)
        oof[va] = pred
        score = float(accuracy_score(y[va], pred))
        fold_scores.append(score)
        print(f"[{mode}] fold {fold}: acc={score:.5f}")

    oof_acc = float(accuracy_score(y, oof))
    print(f"[{mode}] OOF acc={oof_acc:.5f} mean_fold={float(np.mean(fold_scores)):.5f}")
    return {
        "mode": mode,
        "fold_scores": fold_scores,
        "mean_fold": float(np.mean(fold_scores)),
        "oof_accuracy": oof_acc,
    }


def fit_predict_full(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    vec = make_vectorizer()
    Xtr = vec.fit_transform(train["Phrase"].values)
    Xte = vec.transform(test["Phrase"].values)
    y = train["Sentiment"].astype(int).values

    # Soft blend: LinearSVC decision + calibrated LogReg probs via argmax of
    # averaged rank/one-hot — keep simple: primary LinearSVC, optional LogReg vote.
    svc = LinearSVC(C=0.5, dual="auto", max_iter=5000)
    svc.fit(Xtr, y)
    pred_svc = svc.predict(Xte)

    lr = LogisticRegression(
        C=4.0,
        max_iter=1000,
        solver="saga",
        multi_class="multinomial",
        n_jobs=-1,
    )
    lr.fit(Xtr, y)
    pred_lr = lr.predict(Xte)

    # Prefer SVC; when models disagree use LR (often better on rare classes).
    pred = np.where(pred_svc == pred_lr, pred_svc, pred_lr)

    return pd.DataFrame({"PhraseId": test["PhraseId"], "Sentiment": pred.astype(int)})


def main() -> None:
    train, test = load_frames()
    texts = train["Phrase"].values
    y = train["Sentiment"].astype(int).values
    groups = train["SentenceId"].values

    print(f"train={train.shape} test={test.shape} classes={np.bincount(y)}")

    report = {
        "model": "word(1-3)+char_wb(3-5) TF-IDF → LinearSVC(C=0.5) + LogReg soft disagree-resolve",
        "metric": "accuracy",
        "cv": {},
    }
    report["cv"]["stratified"] = cv_accuracy(texts, y, None, "stratified")
    report["cv"]["sentence_group"] = cv_accuracy(texts, y, groups, "sentence_group")

    sub = fit_predict_full(train, test)
    out_path = OUT / "submission_tfidf_svc.csv"
    sub.to_csv(out_path, index=False)
    print(f"wrote {out_path} rows={len(sub)}")

    report_path = REPORTS / "baseline_cv.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
