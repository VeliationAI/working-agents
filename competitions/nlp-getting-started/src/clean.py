"""Tweet text cleaning — light, model-friendly normalization."""

from __future__ import annotations

import re

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<.*?>")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#")
NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9\s]")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = text
    t = URL_RE.sub(" ", t)
    t = HTML_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = HASHTAG_RE.sub(" ", t)  # keep hashtag word, drop '#'
    t = t.replace("%20", " ")
    t = NON_ALNUM_RE.sub(" ", t)
    t = MULTI_SPACE_RE.sub(" ", t).strip().lower()
    return t


def decode_keyword(kw: object) -> str:
    if kw is None or (isinstance(kw, float) and pd.isna(kw)):
        return ""
    return str(kw).replace("%20", " ").strip().lower()


def build_text_features(df: pd.DataFrame, *, use_keyword: bool = True) -> pd.Series:
    """Compose model input text. Keyword is a strong signal but historically
    can leak target rates; we include it as text context (not as a hard label).
    """
    texts = df["text"].fillna("").map(clean_text)
    if use_keyword and "keyword" in df.columns:
        kws = df["keyword"].map(decode_keyword)
        texts = (kws + " " + texts).str.strip()
    return texts
