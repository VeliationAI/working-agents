"""EDA-upgraded mass-preserving sibling log-ratio refinement (drop-in for 0.744 stack cell 15).

Fixes & upgrades over upstream pngy_residual.py:
1. Removes empty string "" bug from MARKERS (which counted len(text)+1 on every passage).
2. Removes all-zero markdown markers on this dataset ("**", " - ", "  ", "[", "]").
3. Adds high-signal EDA typographic/rhythmic features: spaced vs unspaced em-dash flags & ratio
   (separates claude-opus-4-6 / opus-5 from fable-5 / opus-4-8 / sonnet-5), curly-vs-straight
   quote flags & ratios, sentence-length/syllable/readability stats, morphological ratios
   (-ing/-ly/-tion/long words), Oxford comma, and key AI discourse markers.
4. Keeps upstream function-word ratios (the, and, but, which, might, would, could, should, etc.)
   with stronger L2 regularization (C=0.015) to avoid overfitting within-family sibling splits.
"""
from __future__ import annotations

import re
import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MARKERS = (
    ",", ".", ";", ":", "!", "?", "—", " – ", "–", " — ",
    "’", "‘", "“", "”", "'", '"', "(", ")", "*",
)
FUNCTIONS = (
    "the", "and", "but", "which", "however", "therefore", "moreover", "because",
    "perhaps", "might", "would", "could", "should", "also", "although", "overall",
    "finally", "we", "you", "i", "yet", "thus", "instead", "rather", "ultimately",
    "while", "often", "quiet", "quietly", "not", "merely", "only", "still", "even",
)
WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
SENTS = re.compile(r"[.!?]+(?:\s+|$)")
CONTR = re.compile(r"\b[A-Za-z]+['’](?:t|s|re|ve|ll|d|m)\b", re.I)
VOWEL = re.compile(r"[aeiouy]+", re.I)
HYPH_IN = re.compile(r"[A-Za-z]-[A-Za-z]")
OXFORD = re.compile(r",\s+(?:and|or)\s+[a-z]")
AND_OR = re.compile(r"\b(?:and|or)\b", re.I)
NOT_MERELY = re.compile(r"\bnot\s+(?:merely|just|only)\b", re.I)
NOT_BUT = re.compile(r"\bnot\s+[^.,;!?]{1,45},\s*but\b", re.I)
COMMA_ING = re.compile(r",\s+[a-z]+ing\b")
EM_UN = re.compile(r"\S—\S")


def features(texts) -> np.ndarray:
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = "" if value is None else str(value)
        tokens = WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lower = [t.lower() for t in tokens]
        clean = [t.replace("'", "").replace("’", "") for t in tokens]
        lengths = np.array([len(t) for t in clean] or [0], dtype=np.float64)
        sylls = np.array([max(1, len(VOWEL.findall(t))) for t in clean] or [0], dtype=np.float64)
        sents = [s.strip() for s in SENTS.split(value.strip()) if s.strip()]
        ns = max(1, len(sents))
        slens = np.array([len(WORDS.findall(s)) for s in sents] or [len(tokens)], dtype=np.float64)

        counts = np.array([value.count(m) for m in MARKERS], dtype=np.float64)
        c_em = value.count("—")
        c_em_sp = value.count(" — ")
        c_em_un = len(EM_UN.findall(value))
        c_crq = value.count("’")
        c_ssq = value.count("'")
        c_cldq = value.count("“")
        c_sdq = value.count('"')
        c_curly = c_crq + value.count("‘") + c_cldq + value.count("”")
        c_contr = len(CONTR.findall(value))
        c_hyph = len(HYPH_IN.findall(value))
        c_oxf = len(OXFORD.findall(value))
        c_ao = max(1, len(AND_OR.findall(value)))

        shape = [
            np.log1p(len(tokens)),
            np.log1p(len(value)),
            np.log1p(ns),
            chars / n,
            len(set(lower)) / n,
            len(set(lower)) / np.sqrt(n),
            lengths.mean(),
            lengths.std(),
            sylls.mean(),
            slens.mean(),
            slens.std(),
            0.39 * (n / ns) + 11.8 * sylls.mean() - 15.59,
            sum(c.isupper() for c in value) / chars,
            sum(c.isdigit() for c in value) / chars,
            sum(ord(c) > 127 for c in value) / chars,
            float(np.mean(lengths <= 3)),
            float(np.mean(lengths >= 7)),
            float(np.mean(lengths >= 10)),
            sum(1 for w in lower if len(w) > 4 and w.endswith("ing")) / n,
            sum(1 for w in lower if len(w) > 3 and w.endswith("ly")) / n,
            sum(1 for w in lower if len(w) > 5 and (w.endswith("tion") or w.endswith("sion"))) / n,
            c_contr / n,
            c_hyph / n,
            c_em_un / n,
            c_oxf / c_ao,
            len(NOT_MERELY.findall(value)) / n,
            len(NOT_BUT.findall(value)) / n,
            len(COMMA_ING.findall(value)) / n,
            # Binary typography invariants & ratios
            float(c_em_sp > 0),
            float(c_em > 0),
            float(c_curly > 0),
            float(c_ssq > 0),
            float(c_sdq > 0),
            float(c_cldq > 0),
            c_em_sp / c_em if c_em > 0 else 0.0,
            c_crq / (c_crq + c_ssq) if (c_crq + c_ssq) > 0 else 0.5,
            c_cldq / (c_cldq + c_sdq) if (c_cldq + c_sdq) > 0 else 0.5,
        ]
        rows.append(np.r_[shape, counts / n, [lower.count(w) / n for w in FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)


def family_columns(labels):
    return [
        np.array([i for i, label in enumerate(labels) if label.startswith(f + "-")])
        for f in ("claude", "gpt", "gemini", "glm")
    ]


def refine(log_probability, evidence, families, strength=0.10):
    z, style = np.asarray(log_probability, dtype=float), np.asarray(evidence, dtype=float)
    result = z.copy()
    for columns in families:
        if len(columns) < 2:
            continue
        p = softmax(z[:, columns], axis=1)
        q = np.maximum(style[:, columns], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, columns] = logsumexp(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
    return result


class Residual:
    def __init__(self, labels, C: float = 0.010):
        self.labels = list(labels)
        self.families = family_columns(labels)
        self.C = C

    def fit(self, texts, target):
        x = features(texts)
        target = np.asarray(target)
        self.models = []
        for columns in self.families:
            if len(columns) < 2:
                continue
            selected = np.isin(target, np.asarray(self.labels)[columns])
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=self.C, max_iter=1000, class_weight="balanced", random_state=166),
            )
            model.fit(x[selected], target[selected])
            self.models.append((columns, model))
        return self

    def predict_log_probability(self, base, texts):
        x = features(texts)
        evidence = np.ones((len(x), len(self.labels)), dtype=float)
        for columns, model in self.models:
            p = model.predict_proba(x)
            for j, label in enumerate(model.classes_):
                evidence[:, self.labels.index(label)] = p[:, j]
        return refine(base, evidence, self.families)


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score, log_loss
    from sklearn.model_selection import GroupKFold

    root = Path(__file__).resolve().parents[2]
    df = pd.read_csv(root / "data" / "train.csv", dtype={"id": str, "prompt_id": str})
    txts = df["text"].fillna("").astype(str).tolist()
    y = df["model"].to_numpy(dtype=str)
    g = df["prompt_id"].to_numpy(dtype=str)
    X = features(txts)
    print(f"pngy_residual_eda_v2 features shape: {X.shape}")
    gkf = GroupKFold(n_splits=5)
    for fam in ("gpt", "claude", "gemini", "glm"):
        m = np.array([v.startswith(fam + "-") for v in y])
        cls = sorted(np.unique(y[m]))
        yi = np.array([cls.index(v) for v in y[m]])
        for c_val in (0.01, 0.015, 0.025):
            oof = np.zeros((m.sum(), len(cls)))
            for tr, va in gkf.split(X[m], y[m], g[m]):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=166))
                clf.fit(X[m][tr], y[m][tr])
                p = clf.predict_proba(X[m][va])
                for j, cn in enumerate(clf.classes_):
                    oof[va, cls.index(cn)] = p[:, j]
            oof /= oof.sum(1, keepdims=True)
            print(f"  {fam:6s} | C={c_val:.3f} | BA={balanced_accuracy_score(yi, oof.argmax(1)):.4f} | LL={log_loss(yi, oof):.4f}")
