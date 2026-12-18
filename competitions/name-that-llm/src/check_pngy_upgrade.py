"""Test compact EDA-v2 sibling residual vs original pngy_residual (5-fold GroupKFold)."""
from __future__ import annotations

import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from features import extract_dense_stylometry

ROOT = SRC.parent
train = pd.read_csv(ROOT / "data" / "train.csv", dtype={"id": str, "prompt_id": str})
texts = train["text"].fillna("").astype(str).tolist()
models = train["model"].to_numpy(dtype=str)
groups = train["prompt_id"].to_numpy(dtype=str)

# Original pngy_residual (cell 15 verbatim)
MARKERS = (
    ",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”", "'", '"',
    "(", ")", "[", "]", "*", "", "**", " - ", "  ",
)
FUNCTIONS = (
    "the", "and", "but", "which", "however", "therefore", "moreover", "because",
    "perhaps", "might", "would", "could", "should", "also", "although", "overall",
    "finally", "we", "you", "i",
)
WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")

def orig_features(txts):
    rows = []
    for value in txts:
        counts = np.array([value.count(m) for m in MARKERS], dtype=np.float64)
        tokens = WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [
            np.log1p(len(tokens)), np.log1p(len(value)), chars / n,
            len(set(lower)) / n, lengths.mean(), lengths.std(),
            sum(c.isupper() for c in value) / chars,
            sum(c.isdigit() for c in value) / chars,
            sum(ord(c) > 127 for c in value) / chars,
            sum(c.isspace() for c in value) / chars,
        ]
        rows.append(np.r_[shape, counts / n, [lower.count(w) / n for w in FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)

# Compact EDA-cleaned feature set (fixes "" bug, drops all-zero markdown markers, adds high-signal typography & rhythm)
X_orig = orig_features(texts)
X_eda, names = extract_dense_stylometry(texts)
idx_map = {n: i for i, n in enumerate(names)}
COMPACT_COLS = [
    "log_word", "log_sent", "char_per_word", "avg_word_len", "std_word_len",
    "avg_syll", "avg_sent_len", "std_sent_len", "fk_grade", "ttr", "rttr", "hapax",
    "has_curly_r", "has_curly_dq", "has_curly_any", "has_ssq", "has_sdq",
    "has_em", "has_em_sp", "has_em_un", "has_en", "has_semi", "has_colon", "has_star",
    "curly_sq_ratio", "curly_dq_ratio", "em_sp_ratio",
    "em_p100", "em_sp_p100", "em_un_p100", "crq_p100", "ssq_p100",
    "comma_p100", "semi_p100", "colon_p100", "hyph_p100", "paren_p100", "contr_p100",
    "upper_p100c", "digit_p100c", "nonascii_p100c", "comma_per_sent", "punct_per_word",
    "oxford_r", "comma_but_p100", "comma_which_p100", "comma_ing_p100",
    "r_short", "r_long7", "r_long10", "r_ing", "r_ly", "r_tion", "r_func",
    "r_we", "r_you", "r_i", "r_it", "r_they",
    "dm_not_merely", "dm_not_only", "dm_not_but", "dm_however", "dm_yet", "dm_thus",
    "dm_therefore", "dm_moreover", "dm_ultimately", "dm_instead", "dm_rather",
    "dm_because", "dm_while", "dm_although", "dm_perhaps", "dm_often", "dm_quiet", "dm_also",
]
X_comp = X_eda[:, [idx_map[c] for c in COMPACT_COLS]]

gkf = GroupKFold(n_splits=5)
print(f"Testing compact EDA ({X_comp.shape[1]}f) vs orig_pngy ({X_orig.shape[1]}f):")
for fam in ("gpt", "claude", "gemini", "glm"):
    mask = np.array([m.startswith(fam + "-") for m in models])
    ym, gm = models[mask], groups[mask]
    cls = sorted(np.unique(ym))
    y_idx = np.array([cls.index(v) for v in ym])
    for name, X, c_val in [
        ("orig_pngy (52f, C=0.03)", X_orig[mask], 0.03),
        ("eda_compact (77f, C=0.015)", X_comp[mask], 0.015),
        ("eda_compact (77f, C=0.03)", X_comp[mask], 0.03),
        ("eda_dense (140f, C=0.01)", X_eda[mask], 0.01),
    ]:
        oof_p = np.zeros((len(ym), len(cls)))
        for tr, va in gkf.split(X, ym, gm):
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=166))
            pipe.fit(X[tr], ym[tr])
            p = pipe.predict_proba(X[va])
            for j, c_name in enumerate(pipe.classes_):
                oof_p[va, cls.index(c_name)] = p[:, j]
        oof_p /= oof_p.sum(axis=1, keepdims=True)
        print(f"  {fam:6s} | {name:28s} | BA={balanced_accuracy_score(y_idx, oof_p.argmax(1)):.4f} | LL={log_loss(y_idx, oof_p):.4f}")
