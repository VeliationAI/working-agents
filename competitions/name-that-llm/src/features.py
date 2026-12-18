"""EDA-driven stylometric, typographic, and multi-view text feature extractors."""
from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import RobustScaler

MODELS = sorted([
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
])

FAMILIES = ["claude", "gemini", "glm", "gpt", "kimi", "qwen"]


def model_to_family(model: str) -> str:
    for f in FAMILIES:
        if model.startswith(f):
            return f
    raise ValueError(f"Unknown model family: {model}")


FUNCTION_WORDS = frozenset(
    (
        "a an the and or but if while although though because since as so than that which who "
        "whom whose what this these those it its itself they them their theirs themselves he him "
        "his himself she her hers herself we us our ours ourselves you your yours yourself i me "
        "my mine myself in on at to from with without for of by over under between through into "
        "onto about against among across behind beyond toward towards within upon throughout "
        "is are was were be been being have has had having do does did doing can could will would "
        "shall should may might must not no nor never neither either both all any some each every "
        "other another such only also just very too more most less least here there when where "
        "why how whether then now still yet even much many few little several own same else "
        "however therefore moreover furthermore instead rather indeed thus hence meanwhile "
        "nonetheless nevertheless otherwise eventually ultimately simply merely truly nearly "
        "almost already always often sometimes usually perhaps maybe once ever"
    ).split()
)

DISCOURSE_MARKERS = [
    ("not_merely", r"\bnot\s+merely\b"),
    ("not_just", r"\bnot\s+just\b"),
    ("not_only", r"\bnot\s+only\b"),
    ("not_but", r"\bnot\s+[^.,;!?]{1,50},\s*but\b"),
    ("not_semi", r"\bnot\s+[^.,;!?]{1,40};"),
    ("however", r"\bhowever\b"),
    ("yet", r"\byet\b"),
    ("thus", r"\bthus\b"),
    ("therefore", r"\btherefore\b"),
    ("moreover", r"\bmoreover\b"),
    ("furthermore", r"\bfurthermore\b"),
    ("ultimately", r"\bultimately\b"),
    ("indeed", r"\bindeed\b"),
    ("instead", r"\binstead\b"),
    ("rather", r"\brather\b"),
    ("because", r"\bbecause\b"),
    ("while", r"\bwhile\b"),
    ("although", r"\balthough\b"),
    ("though", r"\bthough\b"),
    ("perhaps", r"\bperhaps\b"),
    ("often", r"\boften\b"),
    ("quiet", r"\bquiet(?:ly)?\b"),
    ("also", r"\balso\b"),
    ("even", r"\beven\b"),
    ("still", r"\bstill\b"),
    ("simply", r"\bsimply\b"),
    ("merely", r"\bmerely\b"),
    ("both", r"\bboth\b"),
    ("whether", r"\bwhether\b"),
    ("once", r"\bonce\b"),
    ("beyond", r"\bbeyond\b"),
    ("within", r"\bwithin\b"),
    ("across", r"\bacross\b"),
    ("without", r"\bwithout\b"),
    ("through", r"\bthrough\b"),
    ("toward", r"\btowards?\b"),
    ("itself", r"\bitself\b"),
    ("themselves", r"\bthemselves\b"),
    ("nonetheless", r"\bnonetheless\b"),
    ("nevertheless", r"\bnevertheless\b"),
    ("meanwhile", r"\bmeanwhile\b"),
    ("consequently", r"\bconsequently\b"),
    ("essentially", r"\bessentially\b"),
    ("remains", r"\bremains?\b"),
    ("becomes", r"\bbecomes?\b"),
    ("turns_out", r"\bturns?\s+into\b"),
    ("reveals", r"\breveals?\b"),
    ("shapes", r"\bshapes?\b"),
    ("serves_as", r"\bserves?\s+as\b"),
]
DISCOURSE_COMPILED = [(name, re.compile(pat, re.I)) for name, pat in DISCOURSE_MARKERS]

WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
TOK_PUNCT_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*|[^\w\s]")
SENT_RE = re.compile(r"[.!?]+(?:\s+|$)")
CONTR_RE = re.compile(r"\b[A-Za-z]+['’](?:t|s|re|ve|ll|d|m)\b", re.I)
VOWEL_GRP_RE = re.compile(r"[aeiouy]+", re.I)
PASSIVE_RE = re.compile(r"\b(?:is|are|was|were|be|been|being)\s+[a-z]+(?:ed|en)\b", re.I)


def function_view(text: str) -> str:
    """Replace content words with CONTENT; preserve function words & exact punctuation."""
    toks = TOK_PUNCT_RE.findall(text)
    out = []
    for tok in toks:
        lo = tok.lower()
        if lo in FUNCTION_WORDS or not any(ch.isalnum() for ch in tok):
            out.append(tok if not any(ch.isalnum() for ch in tok) else lo)
        elif tok[0].isupper():
            out.append("CAP")
        else:
            out.append("CW")
    return " ".join(out)


def shape_view(text: str) -> str:
    """Map alphabetic runs to coarse length/case shapes; keep exact punctuation & whitespace."""
    def _rep(m: re.Match) -> str:
        s = m.group(0)
        cap = "U" if s[0].isupper() else "l"
        n = len(s)
        b = "1" if n <= 2 else "2" if n <= 4 else "3" if n <= 7 else "4" if n <= 10 else "5"
        return cap + b
    return re.sub(r"[A-Za-z]+", _rep, text)


def suffix_view(text: str) -> str:
    """Keep morphological suffixes (last 3 chars) of content words + exact function words & punct."""
    toks = TOK_PUNCT_RE.findall(text)
    out = []
    for tok in toks:
        lo = tok.lower()
        if not any(ch.isalnum() for ch in tok):
            out.append(tok)
        elif lo in FUNCTION_WORDS:
            out.append(lo)
        elif len(lo) >= 4:
            out.append("_" + lo[-3:])
        else:
            out.append("_S")
    return " ".join(out)


def punct_seq_view(text: str) -> str:
    """Sequence of punctuation/Unicode tokens plus sentence boundary spacing cues."""
    out = []
    for m in re.finditer(r" — | – |[^\w\s]", text):
        g = m.group(0)
        if g == " — ":
            out.append("SEM")
        elif g == " – ":
            out.append("SEN")
        elif g == "—":
            out.append("EM")
        elif g == "–":
            out.append("EN")
        elif g == "’":
            out.append("CRQ")
        elif g == "‘":
            out.append("CLQ")
        elif g == "“":
            out.append("CLDQ")
        elif g == "”":
            out.append("CRDQ")
        elif g == "'":
            out.append("SSQ")
        elif g == '"':
            out.append("SDQ")
        else:
            out.append(g)
    return " ".join(out)


def extract_dense_stylometry(texts: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Extract dense EDA-driven stylometric & typographic features."""
    names: list[str] = []
    rows = []

    for idx, raw in enumerate(texts):
        t = "" if not isinstance(raw, str) else raw
        n_char = len(t)
        n_char_s = max(1.0, float(n_char))
        words = WORD_RE.findall(t)
        n_word = len(words)
        n_word_s = max(1.0, float(n_word))
        w_lo = [w.lower() for w in words]

        sents = [s.strip() for s in SENT_RE.split(t.strip()) if s.strip()]
        n_sent = max(1, len(sents))
        n_sent_s = float(n_sent)
        sent_lens = np.array([len(WORD_RE.findall(s)) for s in sents] or [n_word], dtype=float)
        w_clean = [w.replace("'", "").replace("’", "") for w in words]
        word_lens = np.array([len(w) for w in w_clean] or [0], dtype=float)
        sylls = np.array([max(1, len(VOWEL_GRP_RE.findall(w))) for w in w_clean] or [0], dtype=float)

        counts_w = Counter(w_lo)
        n_uniq = len(counts_w)
        ttr = n_uniq / n_word_s
        rttr = n_uniq / np.sqrt(n_word_s)
        hapax = sum(1 for c in counts_w.values() if c == 1) / n_word_s
        dis_leg = sum(1 for c in counts_w.values() if c == 2) / n_word_s

        # Typography & Unicode counts
        c_em = t.count("—")
        c_em_sp = len(re.findall(r" — ", t))
        c_em_un = len(re.findall(r"\S—\S", t))
        c_en = t.count("–")
        c_crq = t.count("’")
        c_clq = t.count("‘")
        c_cldq = t.count("“")
        c_crdq = t.count("”")
        c_curly = c_crq + c_clq + c_cldq + c_crdq
        c_ssq = t.count("'")
        c_sdq = t.count('"')
        c_hyph_in = len(re.findall(r"[A-Za-z]-[A-Za-z]", t))
        c_comma = t.count(",")
        c_semi = t.count(";")
        c_colon = t.count(":")
        c_period = t.count(".")
        c_excl = t.count("!")
        c_quest = t.count("?")
        c_lparen = t.count("(")
        c_star = t.count("*")
        c_slash = t.count("/")
        c_nonascii = sum(1 for c in t if ord(c) > 127)
        c_nonascii_other = c_nonascii - (c_em + c_en + c_curly)
        c_upper = sum(1 for c in t if c.isupper())
        c_digit = sum(1 for c in t if c.isdigit())
        c_contr = len(CONTR_RE.findall(t))

        # Punctuation transitions
        c_oxf = len(re.findall(r",\s+(?:and|or)\s+[a-z]", t))
        c_and_or = len(re.findall(r"\b(?:and|or)\b", t.lower()))
        c_comma_but = len(re.findall(r",\s+but\b", t, re.I))
        c_comma_which = len(re.findall(r",\s+which\b", t, re.I))
        c_comma_yet = len(re.findall(r",\s+yet\b", t, re.I))
        c_comma_while = len(re.findall(r",\s+while\b", t, re.I))
        c_comma_ing = len(re.findall(r",\s+[a-z]+ing\b", t))
        c_colon_lo = len(re.findall(r":\s+[a-z]", t))
        c_colon_up = len(re.findall(r":\s+[A-Z]", t))

        # Sentence-initial patterns
        sent_starts = [WORD_RE.match(s).group(0).lower() if WORD_RE.match(s) else "" for s in sents]
        c_start_the = sum(1 for w in sent_starts if w == "the")
        c_start_prep = sum(1 for w in sent_starts if w in {"in", "on", "at", "by", "for", "with", "from", "to", "through", "as", "when", "while", "if", "yet", "but", "instead", "however", "ultimately", "thus", "instead"})
        c_start_yet = sum(1 for w in sent_starts if w in {"yet", "but"})
        c_start_conj = sum(1 for w in sent_starts if w in {"instead", "however", "ultimately", "thus", "therefore", "moreover", "still", "even", "rather", "meanwhile"})
        first_word_len = float(len(sent_starts[0])) if sent_starts else 0.0
        last_sent_len = float(sent_lens[-1])
        first_sent_len = float(sent_lens[0])

        # Morphological ratios
        r_short = float(np.mean(word_lens <= 3))
        r_med = float(np.mean((word_lens >= 4) & (word_lens <= 6)))
        r_long7 = float(np.mean(word_lens >= 7))
        r_long10 = float(np.mean(word_lens >= 10))
        r_ing = sum(1 for w in w_lo if len(w) > 4 and w.endswith("ing")) / n_word_s
        r_ly = sum(1 for w in w_lo if len(w) > 3 and w.endswith("ly")) / n_word_s
        r_tion = sum(1 for w in w_lo if len(w) > 5 and (w.endswith("tion") or w.endswith("sion"))) / n_word_s
        r_ity = sum(1 for w in w_lo if len(w) > 4 and (w.endswith("ity") or w.endswith("ness") or w.endswith("ment"))) / n_word_s
        r_ed = sum(1 for w in w_lo if len(w) > 4 and w.endswith("ed")) / n_word_s
        r_func = sum(1 for w in w_lo if w in FUNCTION_WORDS) / n_word_s
        r_passive = len(PASSIVE_RE.findall(t)) / n_sent_s

        # Quotations / apostrophes exclusivity ratios
        has_sq_any = float((c_crq + c_ssq) > 0)
        has_dq_any = float((c_cldq + c_sdq) > 0)
        curly_sq_ratio = c_crq / (c_crq + c_ssq) if (c_crq + c_ssq) > 0 else 0.5
        curly_dq_ratio = c_cldq / (c_cldq + c_sdq) if (c_cldq + c_sdq) > 0 else 0.5
        em_sp_ratio = c_em_sp / c_em if c_em > 0 else 0.0

        # Flesch-Kincaid grade proxy
        fk_grade = 0.39 * (n_word_s / n_sent_s) + 11.8 * float(sylls.mean()) - 15.59

        # First-person / pronoun ratios
        r_we = sum(1 for w in w_lo if w in {"we", "our", "us", "ourselves"}) / n_word_s
        r_you = sum(1 for w in w_lo if w in {"you", "your", "yourself"}) / n_word_s
        r_i = sum(1 for w in w_lo if w in {"i", "my", "me", "myself"}) / n_word_s
        r_it = sum(1 for w in w_lo if w in {"it", "its", "itself"}) / n_word_s
        r_they = sum(1 for w in w_lo if w in {"they", "their", "them", "themselves"}) / n_word_s

        feat_dict = {
            # Lengths
            "log_char": np.log1p(n_char),
            "log_word": np.log1p(n_word),
            "log_sent": np.log1p(n_sent),
            "char_per_word": n_char_s / n_word_s,
            "avg_word_len": float(word_lens.mean()),
            "std_word_len": float(word_lens.std()),
            "avg_syll": float(sylls.mean()),
            "avg_sent_len": float(sent_lens.mean()),
            "std_sent_len": float(sent_lens.std()),
            "min_sent_len": float(sent_lens.min()),
            "max_sent_len": float(sent_lens.max()),
            "first_sent_len": first_sent_len,
            "last_sent_len": last_sent_len,
            "sent_len_ratio": last_sent_len / max(1.0, first_sent_len),
            "fk_grade": fk_grade,
            "ttr": ttr,
            "rttr": rttr,
            "hapax": hapax,
            "dis_leg": dis_leg,
            # Binary typography invariants
            "has_curly_r": float(c_crq > 0),
            "has_curly_dq": float(c_cldq > 0),
            "has_curly_any": float(c_curly > 0),
            "has_ssq": float(c_ssq > 0),
            "has_sdq": float(c_sdq > 0),
            "has_sq_any": has_sq_any,
            "has_dq_any": has_dq_any,
            "has_em": float(c_em > 0),
            "has_em_sp": float(c_em_sp > 0),
            "has_em_un": float(c_em_un > 0),
            "has_en": float(c_en > 0),
            "has_semi": float(c_semi > 0),
            "has_colon": float(c_colon > 0),
            "has_paren": float(c_lparen > 0),
            "has_star": float(c_star > 0),
            "has_excl": float(c_excl > 0),
            "has_quest": float(c_quest > 0),
            "has_nonascii": float(c_nonascii > 0),
            "has_nonascii_other": float(c_nonascii_other > 0),
            "curly_sq_ratio": curly_sq_ratio,
            "curly_dq_ratio": curly_dq_ratio,
            "em_sp_ratio": em_sp_ratio,
            # Interaction flags
            "no_curly_has_ssq": float(c_curly == 0 and c_ssq > 0),
            "no_curly_has_em": float(c_curly == 0 and c_em > 0),
            "no_em_no_colon": float(c_em == 0 and c_colon == 0),
            "no_em_has_curly": float(c_em == 0 and c_curly > 0),
            # Per-100w rates
            "em_p100": 100.0 * c_em / n_word_s,
            "em_sp_p100": 100.0 * c_em_sp / n_word_s,
            "em_un_p100": 100.0 * c_em_un / n_word_s,
            "crq_p100": 100.0 * c_crq / n_word_s,
            "ssq_p100": 100.0 * c_ssq / n_word_s,
            "comma_p100": 100.0 * c_comma / n_word_s,
            "semi_p100": 100.0 * c_semi / n_word_s,
            "colon_p100": 100.0 * c_colon / n_word_s,
            "hyph_p100": 100.0 * c_hyph_in / n_word_s,
            "paren_p100": 100.0 * c_lparen / n_word_s,
            "contr_p100": 100.0 * c_contr / n_word_s,
            "slash_p100": 100.0 * c_slash / n_word_s,
            "upper_p100c": 100.0 * c_upper / n_char_s,
            "digit_p100c": 100.0 * c_digit / n_char_s,
            "nonascii_p100c": 100.0 * c_nonascii / n_char_s,
            "comma_per_sent": c_comma / n_sent_s,
            "punct_per_word": (c_comma + c_semi + c_colon + c_em + c_period + c_excl + c_quest) / n_word_s,
            # Transitions & starts
            "oxford_r": c_oxf / max(1.0, float(c_and_or)),
            "comma_but_p100": 100.0 * c_comma_but / n_word_s,
            "comma_which_p100": 100.0 * c_comma_which / n_word_s,
            "comma_yet_p100": 100.0 * c_comma_yet / n_word_s,
            "comma_while_p100": 100.0 * c_comma_while / n_word_s,
            "comma_ing_p100": 100.0 * c_comma_ing / n_word_s,
            "colon_lo_r": c_colon_lo / max(1.0, float(c_colon)),
            "colon_up_r": c_colon_up / max(1.0, float(c_colon)),
            "start_the_r": c_start_the / n_sent_s,
            "start_prep_r": c_start_prep / n_sent_s,
            "start_yet_r": c_start_yet / n_sent_s,
            "start_conj_r": c_start_conj / n_sent_s,
            "first_word_len": first_word_len,
            # Morphology & pronouns
            "r_short": r_short,
            "r_med": r_med,
            "r_long7": r_long7,
            "r_long10": r_long10,
            "r_ing": r_ing,
            "r_ly": r_ly,
            "r_tion": r_tion,
            "r_ity": r_ity,
            "r_ed": r_ed,
            "r_func": r_func,
            "r_passive": r_passive,
            "r_we": r_we,
            "r_you": r_you,
            "r_i": r_i,
            "r_it": r_it,
            "r_they": r_they,
        }
        for m_name, m_re in DISCOURSE_COMPILED:
            feat_dict[f"dm_{m_name}"] = 100.0 * len(m_re.findall(t)) / n_word_s

        if idx == 0:
            names = list(feat_dict.keys())
        rows.append(list(feat_dict.values()))

    return np.asarray(rows, dtype=np.float32), names


class MultiViewVectorizer:
    """Builds weighted sparse matrix combining raw, punct-preserving, and topic-stripped views."""

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.weights = weights or {
            "char_cs": 1.30,
            "char_wb": 0.90,
            "word_cs": 1.00,
            "func": 1.15,
            "shape": 0.80,
            "suffix": 0.85,
            "punct": 0.70,
            "dense": 0.08,
        }
        self.vecs = {
            "char_cs": TfidfVectorizer(
                analyzer="char", ngram_range=(2, 6), lowercase=False,
                min_df=3, max_df=0.98, max_features=300_000, sublinear_tf=True, dtype=np.float32,
            ),
            "char_wb": TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), lowercase=False,
                min_df=2, max_df=0.98, max_features=200_000, sublinear_tf=True, dtype=np.float32,
            ),
            "word_cs": TfidfVectorizer(
                analyzer="word", token_pattern=r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*|[^\w\s]",
                ngram_range=(1, 3), lowercase=False,
                min_df=2, max_df=0.98, max_features=200_000, sublinear_tf=True, dtype=np.float32,
            ),
            "func": TfidfVectorizer(
                analyzer="word", token_pattern=r"\S+",
                ngram_range=(1, 3), lowercase=False,
                min_df=2, max_df=0.99, max_features=120_000, sublinear_tf=True, dtype=np.float32,
            ),
            "shape": TfidfVectorizer(
                analyzer="char", ngram_range=(2, 6), lowercase=False,
                min_df=3, max_df=0.99, max_features=100_000, sublinear_tf=True, dtype=np.float32,
            ),
            "suffix": TfidfVectorizer(
                analyzer="word", token_pattern=r"\S+",
                ngram_range=(1, 2), lowercase=False,
                min_df=3, max_df=0.99, max_features=100_000, sublinear_tf=True, dtype=np.float32,
            ),
            "punct": TfidfVectorizer(
                analyzer="word", token_pattern=r"\S+",
                ngram_range=(1, 4), lowercase=False,
                min_df=2, max_df=1.0, max_features=25_000, sublinear_tf=True, dtype=np.float32,
            ),
        }
        self.scaler = RobustScaler()

    @staticmethod
    def _prep(texts: Sequence[str]) -> dict[str, list[str]]:
        raw = ["" if not isinstance(t, str) else t for t in texts]
        return {
            "char_cs": raw,
            "char_wb": raw,
            "word_cs": raw,
            "func": [function_view(t) for t in raw],
            "shape": [shape_view(t) for t in raw],
            "suffix": [suffix_view(t) for t in raw],
            "punct": [punct_seq_view(t) for t in raw],
        }

    def fit_transform_views(self, prepped: dict[str, list[str]], X_dense: np.ndarray) -> dict[str, sparse.csr_matrix]:
        mats = {k: self.vecs[k].fit_transform(prepped[k]) for k in self.vecs}
        mats["dense"] = sparse.csr_matrix(np.clip(self.scaler.fit_transform(X_dense), -8.0, 8.0).astype(np.float32))
        return mats

    def transform_views(self, prepped: dict[str, list[str]], X_dense: np.ndarray) -> dict[str, sparse.csr_matrix]:
        mats = {k: self.vecs[k].transform(prepped[k]) for k in self.vecs}
        mats["dense"] = sparse.csr_matrix(np.clip(self.scaler.transform(X_dense), -8.0, 8.0).astype(np.float32))
        return mats

    def combine(self, mats: dict[str, sparse.csr_matrix], weights: dict[str, float] | None = None) -> sparse.csr_matrix:
        w = weights or self.weights
        return sparse.hstack([mats[k] * w[k] for k in mats if w.get(k, 0.0) > 0], format="csr")
