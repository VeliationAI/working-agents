"""Thorough EDA for Name That LLM (18-way frontier LLM attribution)."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
EDA_DIR = REPORTS / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    # OpenAI
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    # Anthropic
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    # Google
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    # Zhipu GLM
    "glm-5.3",
    "glm-5.3-flash",
    # Moonshot & Qwen
    "kimi-k3",
    "qwen3.8-max",
]

FAMILY_MAP = {
    m: (
        "GPT" if m.startswith("gpt-")
        else "Claude" if m.startswith("claude-")
        else "Gemini" if m.startswith("gemini-")
        else "GLM" if m.startswith("glm-")
        else "Kimi" if m.startswith("kimi-")
        else "Qwen"
    )
    for m in MODEL_ORDER
}

FAMILY_COLORS = {
    "GPT": "#10a37f",
    "Claude": "#d97757",
    "Gemini": "#4285f4",
    "GLM": "#7c3aed",
    "Kimi": "#e11d48",
    "Qwen": "#f59e0b",
}

SHORT_NAME = {
    "gemini-3.1-pro-preview": "gemini-3.1-pro",
    "gpt-5.6-luna": "gpt-5.6-luna",
    "gpt-5.6-sol": "gpt-5.6-sol",
    "gpt-5.6-terra": "gpt-5.6-terra",
}

WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
SENT_RE = re.compile(r"[.!?]+(?:\s+|$)")
CONTRACTION_RE = re.compile(r"\b[A-Za-z]+['’](?:t|s|re|ve|ll|d|m)\b", re.I)


def extract_basic_features(texts: list[str]) -> pd.DataFrame:
    rows = []
    for t in texts:
        t = "" if not isinstance(t, str) else t
        n_char = len(t)
        words = WORD_RE.findall(t)
        n_word = len(words)
        words_lo = [w.lower() for w in words]
        n_word_safe = max(1, n_word)
        n_char_safe = max(1, n_char)

        sents = [s.strip() for s in SENT_RE.split(t.strip()) if s.strip()]
        n_sent = max(1, len(sents))
        sent_lens = [len(WORD_RE.findall(s)) for s in sents] or [n_word]
        word_lens = [len(w.replace("'", "").replace("’", "")) for w in words] or [0]

        n_unique = len(set(words_lo))
        ttr = n_unique / n_word_safe
        hapax = sum(1 for _, c in Counter(words_lo).items() if c == 1) / n_word_safe

        # Em-dash subtypes
        n_em_total = t.count("—")
        n_em_spaced = len(re.findall(r" — ", t))
        n_em_unspaced = len(re.findall(r"\S—\S", t))
        n_en_total = t.count("–")
        n_en_spaced = len(re.findall(r" – ", t))
        n_en_unspaced = len(re.findall(r"\S–\S", t))

        # Quotes & apostrophes
        n_curly_r = t.count("’")
        n_curly_l = t.count("‘")
        n_curly_dq_l = t.count("“")
        n_curly_dq_r = t.count("”")
        n_curly_any = n_curly_r + n_curly_l + n_curly_dq_l + n_curly_dq_r
        n_straight_sq = t.count("'")
        n_straight_dq = t.count('"')

        # Hyphens & ellipsis
        n_hyphen_spaced = t.count(" - ")
        n_hyphen_double = t.count("--")
        n_hyphen_inword = len(re.findall(r"[A-Za-z]-[A-Za-z]", t))
        n_ellipsis_uni = t.count("…")
        n_ellipsis_asc = t.count("...")

        # Formatting / whitespace
        n_newline = t.count("\n")
        n_cr = t.count("\r")
        n_dbl_space = t.count("  ")
        n_tab = t.count("\t")
        n_bold = len(re.findall(r"\*\*[^*]+\*\*", t))
        n_italic = len(re.findall(r"(?<!\*)\*[^*\s][^*]*\*(?!\*)", t))
        n_star = t.count("*")
        n_backtick = t.count("`")
        n_code_fence = t.count("```")
        n_dollar = t.count("$")
        n_hash = t.count("#")
        n_bullet = len(re.findall(r"(?:^|\n)\s*[-*•]\s+", t))
        n_numlist = len(re.findall(r"(?:^|\n)\s*\d+\.\s+", t))
        n_nonascii = sum(1 for c in t if ord(c) > 127)
        n_emoji = sum(1 for c in t if unicodedata.category(c) == "So")
        n_nbsp = t.count("\u00a0")
        n_thin = t.count("\u2009") + t.count("\u202f") + t.count("\u200a")
        leading_ws = int(t != t.lstrip())
        trailing_ws = int(t != t.rstrip())

        # Punctuation
        n_comma = t.count(",")
        n_period = t.count(".")
        n_semi = t.count(";")
        n_colon = t.count(":")
        n_excl = t.count("!")
        n_quest = t.count("?")
        n_lparen = t.count("(")
        n_lbrack = t.count("[")
        n_slash = t.count("/")
        n_amp = t.count("&")
        n_pct = t.count("%")
        n_digits = sum(c.isdigit() for c in t)
        n_upper = sum(c.isupper() for c in t)
        n_contr = len(CONTRACTION_RE.findall(t))
        ends_period = int(t.rstrip().endswith("."))

        # Oxford comma proxy
        n_oxford = len(re.findall(r",\s+(?:and|or)\s+[a-z]", t))
        n_and_or = len(re.findall(r"\b(?:and|or)\b", t.lower()))

        # Discourse / AI-ism markers (case-insensitive)
        tl = t.lower()
        def c_re(pat: str) -> int:
            return len(re.findall(pat, tl))

        rows.append({
            "n_char": n_char,
            "n_word": n_word,
            "n_sent": n_sent,
            "avg_word_len": float(np.mean(word_lens)),
            "std_word_len": float(np.std(word_lens)),
            "avg_sent_len": float(np.mean(sent_lens)),
            "std_sent_len": float(np.std(sent_lens)),
            "ttr": ttr,
            "hapax": hapax,
            "n_em_total": n_em_total,
            "n_em_spaced": n_em_spaced,
            "n_em_unspaced": n_em_unspaced,
            "n_en_total": n_en_total,
            "n_en_spaced": n_en_spaced,
            "n_en_unspaced": n_en_unspaced,
            "n_curly_r": n_curly_r,
            "n_curly_l": n_curly_l,
            "n_curly_dq_l": n_curly_dq_l,
            "n_curly_dq_r": n_curly_dq_r,
            "n_curly_any": n_curly_any,
            "n_straight_sq": n_straight_sq,
            "n_straight_dq": n_straight_dq,
            "n_hyphen_spaced": n_hyphen_spaced,
            "n_hyphen_double": n_hyphen_double,
            "n_hyphen_inword": n_hyphen_inword,
            "n_ellipsis_uni": n_ellipsis_uni,
            "n_ellipsis_asc": n_ellipsis_asc,
            "n_newline": n_newline,
            "n_cr": n_cr,
            "n_dbl_space": n_dbl_space,
            "n_tab": n_tab,
            "n_bold": n_bold,
            "n_italic": n_italic,
            "n_star": n_star,
            "n_backtick": n_backtick,
            "n_code_fence": n_code_fence,
            "n_dollar": n_dollar,
            "n_hash": n_hash,
            "n_bullet": n_bullet,
            "n_numlist": n_numlist,
            "n_nonascii": n_nonascii,
            "n_emoji": n_emoji,
            "n_nbsp": n_nbsp,
            "n_thin": n_thin,
            "leading_ws": leading_ws,
            "trailing_ws": trailing_ws,
            "n_comma": n_comma,
            "n_period": n_period,
            "n_semi": n_semi,
            "n_colon": n_colon,
            "n_excl": n_excl,
            "n_quest": n_quest,
            "n_lparen": n_lparen,
            "n_lbrack": n_lbrack,
            "n_slash": n_slash,
            "n_amp": n_amp,
            "n_pct": n_pct,
            "n_digits": n_digits,
            "n_upper": n_upper,
            "n_contr": n_contr,
            "ends_period": ends_period,
            "n_oxford": n_oxford,
            "n_and_or": n_and_or,
            # Per-100-word rates
            "comma_p100": 100 * n_comma / n_word_safe,
            "semi_p100": 100 * n_semi / n_word_safe,
            "colon_p100": 100 * n_colon / n_word_safe,
            "em_p100": 100 * n_em_total / n_word_safe,
            "hyphen_inword_p100": 100 * n_hyphen_inword / n_word_safe,
            "paren_p100": 100 * n_lparen / n_word_safe,
            "contr_p100": 100 * n_contr / n_word_safe,
            "nonascii_p100c": 100 * n_nonascii / n_char_safe,
            "upper_p100c": 100 * n_upper / n_char_safe,
            "digit_p100c": 100 * n_digits / n_char_safe,
            "oxford_ratio": n_oxford / max(1, n_and_or),
            # Discourse markers (counts)
            "m_not_merely": c_re(r"\bnot\s+(?:merely|just|only)\b"),
            "m_rather": c_re(r"\brather\b"),
            "m_however": c_re(r"\bhowever\b"),
            "m_yet": c_re(r"\byet\b"),
            "m_thus": c_re(r"\bthus\b"),
            "m_therefore": c_re(r"\btherefore\b"),
            "m_moreover": c_re(r"\bmoreover\b"),
            "m_furthermore": c_re(r"\bfurthermore\b"),
            "m_ultimately": c_re(r"\bultimately\b"),
            "m_indeed": c_re(r"\bindeed\b"),
            "m_instead": c_re(r"\binstead\b"),
            "m_because": c_re(r"\bbecause\b"),
            "m_while": c_re(r"\bwhile\b"),
            "m_although": c_re(r"\balthough\b"),
            "m_perhaps": c_re(r"\bperhaps\b"),
            "m_often": c_re(r"\boften\b"),
            "m_quiet": c_re(r"\bquiet(?:ly)?\b"),
            "m_also": c_re(r"\balso\b"),
            "m_refusal": c_re(r"\b(?:as an ai|i cannot|i can['’]t|i'm sorry|i apologize)\b"),
            "m_not_but": c_re(r"\bnot\s+[^.,;!?]{1,45},\s*but\b"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    train = pd.read_csv(DATA / "train.csv", dtype={"id": str, "prompt_id": str})
    test = pd.read_csv(DATA / "test.csv", dtype={"id": str})
    sample_sub = pd.read_parquet(DATA / "sample_submission.parquet")

    print(f"Train shape: {train.shape}, columns: {list(train.columns)}")
    print(f"Test (visible) shape: {test.shape}, columns: {list(test.columns)}")
    print(f"Sample sub shape: {sample_sub.shape}, columns: {list(sample_sub.columns)}, dtypes: {dict(sample_sub.dtypes)}")
    print("Train nulls:", train.isna().sum().to_dict())
    print("Test nulls:", test.isna().sum().to_dict())

    train["text_str"] = train["text"].fillna("").astype(str)
    test["text_str"] = test["text"].fillna("").astype(str)
    train["family"] = train["model"].map(FAMILY_MAP)

    # Check empty / whitespace / duplicates
    n_empty_tr = int((train["text_str"].str.strip() == "").sum())
    n_empty_te = int((test["text_str"].str.strip() == "").sum())
    n_dup_id_tr = int(train["id"].duplicated().sum())
    n_dup_text_tr = int(train["text_str"].duplicated().sum())
    n_dup_text_norm_tr = int(train["text_str"].str.strip().str.lower().duplicated().sum())
    n_dup_pair = int(train.duplicated(subset=["prompt_id", "model"]).sum())
    overlap_tr_te = len(set(train["text_str"]) & set(test["text_str"]))

    print(f"Empty: train={n_empty_tr}, test={n_empty_te}")
    print(f"Dup IDs={n_dup_id_tr}, dup exact text={n_dup_text_tr}, dup norm text={n_dup_text_norm_tr}, dup (prompt,model)={n_dup_pair}")
    print(f"Exact text overlap train vs visible test: {overlap_tr_te}")

    # Class & prompt structure
    cls_counts = train["model"].value_counts().reindex(MODEL_ORDER, fill_value=0)
    fam_counts = train["family"].value_counts()
    n_prompts = train["prompt_id"].nunique()
    prompt_sizes = train.groupby("prompt_id").size()
    print(f"\nUnique prompts: {n_prompts}")
    print("Prompt size value counts:", prompt_sizes.value_counts().sort_index().to_dict())
    print("Class counts min/max:", int(cls_counts.min()), int(cls_counts.max()))
    missing_model_rows = cls_counts[cls_counts < cls_counts.max()]
    print("Under-represented models:", missing_model_rows.to_dict())
    small_prompts = prompt_sizes[prompt_sizes < 18].index.tolist()
    missing_pairs = []
    for p in small_prompts:
        present = set(train.loc[train["prompt_id"] == p, "model"])
        miss = sorted(set(MODEL_ORDER) - present)
        missing_pairs.append((p, miss))
    print("Missing (prompt, model) pairs:", missing_pairs)

    # Extract features
    df_tr = pd.concat([train[["id", "prompt_id", "model", "family"]], extract_basic_features(train["text_str"].tolist())], axis=1)
    df_te = pd.concat([test[["id"]], extract_basic_features(test["text_str"].tolist())], axis=1)

    # Non-ASCII inventory
    nonascii_tr = Counter(c for t in train["text_str"] for c in t if ord(c) > 127)
    nonascii_te = Counter(c for t in test["text_str"] for c in t if ord(c) > 127)
    print("\nTop 20 non-ASCII chars in train:")
    for ch, cnt in nonascii_tr.most_common(20):
        print(f"  U+{ord(ch):04X} ({repr(ch)}) {unicodedata.name(ch, 'UNKNOWN')}: {cnt}")
    print("Non-ASCII chars in visible test:", [(f"U+{ord(c):04X}", repr(c), cnt) for c, cnt in nonascii_te.most_common()])

    # Formatting / whitespace / markdown quick audit
    fmt_cols = ["n_newline", "n_cr", "n_dbl_space", "n_tab", "n_bold", "n_italic", "n_star",
                "n_backtick", "n_code_fence", "n_dollar", "n_hash", "n_bullet", "n_numlist",
                "n_emoji", "n_nbsp", "n_thin", "leading_ws", "trailing_ws", "m_refusal"]
    fmt_summary = {c: int((df_tr[c] > 0).sum()) for c in fmt_cols}
    print("\nFormatting/whitespace rows > 0 in train (out of 2699):", fmt_summary)

    # Prompt-group similarity check (within-prompt vs cross-prompt TF-IDF cosine)
    vec_topic = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=30000)
    X_topic = vec_topic.fit_transform(train["text_str"])
    sim = (X_topic @ X_topic.T).toarray()
    np.fill_diagonal(sim, np.nan)
    pids = train["prompt_id"].to_numpy(dtype=object)
    same_mask = (pids[:, None] == pids[None, :]) & ~np.eye(len(train), dtype=bool)
    diff_mask = (pids[:, None] != pids[None, :]) & ~np.eye(len(train), dtype=bool)
    same_sims = sim[same_mask]
    rng = np.random.default_rng(42)
    diff_idx = rng.choice(np.flatnonzero(diff_mask), size=min(100_000, int(diff_mask.sum())), replace=False)
    diff_sims = sim.ravel()[diff_idx]
    sep_auc = roc_auc_score(
        np.concatenate([np.ones(len(same_sims)), np.zeros(len(diff_sims))]),
        np.concatenate([same_sims, diff_sims]),
    )
    print(f"\nWithin-prompt cosine sim: median={np.median(same_sims):.3f}, mean={np.mean(same_sims):.3f}, p10={np.percentile(same_sims,10):.3f}")
    print(f"Cross-prompt cosine sim:  median={np.median(diff_sims):.3f}, mean={np.mean(diff_sims):.3f}, p99={np.percentile(diff_sims,99):.3f}")
    print(f"Same-prompt vs cross-prompt separation AUC: {sep_auc:.4f}")

    # Test similarity to train prompts
    X_te_topic = vec_topic.transform(test["text_str"])
    te_sim = (X_te_topic @ X_topic.T).toarray()
    te_max_sim = te_sim.max(axis=1)
    te_best_pid = [pids[i] for i in te_sim.argmax(axis=1)]
    print(f"Visible test max cosine sim to train: {list(zip(test['id'], np.round(te_max_sim, 3), te_best_pid))}")

    # Typography presence % table across 18 models
    typo_defs = [
        ("Curly ’", "n_curly_r"),
        ("Curly “/”", "n_curly_dq_l"),
        ("Any curly", "n_curly_any"),
        ("Straight '", "n_straight_sq"),
        ('Straight "', "n_straight_dq"),
        ("Em-dash —", "n_em_total"),
        ("Unsp. —", "n_em_unspaced"),
        ("Spaced —", "n_em_spaced"),
        ("En-dash –", "n_en_total"),
        ("Spaced –", "n_en_spaced"),
        ("Spaced -", "n_hyphen_spaced"),
        ("Double --", "n_hyphen_double"),
        ("Ellipsis …", "n_ellipsis_uni"),
        ("Ellipsis ...", "n_ellipsis_asc"),
        ("Semicolon ;", "n_semi"),
        ("Colon :", "n_colon"),
        ("Parens ()", "n_lparen"),
        ("Exclam !", "n_excl"),
        ("Quest ?", "n_quest"),
        ("Slash /", "n_slash"),
        ("Newline \\n", "n_newline"),
        ("Bold **", "n_bold"),
        ("Italic *", "n_star"),
        ("Non-ASCII", "n_nonascii"),
    ]
    typo_pct = pd.DataFrame(index=MODEL_ORDER)
    for label, col in typo_defs:
        typo_pct[label] = df_tr.groupby("model")[col].apply(lambda s: 100.0 * (s > 0).mean()).reindex(MODEL_ORDER)

    # Check exact typography invariants (0% rows or 100% rows for features with overall rate >= 1%)
    print("\n=== TYPOGRAPHY INVARIANT AUDIT (0-count models) ===")
    invariants = []
    for label, col in typo_defs:
        overall_cnt = int((df_tr[col] > 0).sum())
        if overall_cnt < 15:
            continue
        by_m = df_tr.groupby("model")[col].apply(lambda s: int((s > 0).sum())).reindex(MODEL_ORDER)
        zeros = [m for m in MODEL_ORDER if by_m[m] == 0]
        nonzeros = {m: int(by_m[m]) for m in MODEL_ORDER if by_m[m] > 0}
        if 1 <= len(zeros) <= 17:
            print(f"  {label:12s} (total={overall_cnt:4d}): 0-count ({len(zeros)}): {zeros}")
            invariants.append((label, col, overall_cnt, zeros, nonzeros))

    # Specific check of 0.744 stack cell 56 rules on train
    print("\n=== AUDIT OF 0.744 STACK CELL-56 TYPOGRAPHY RULES ON TRAIN ===")
    spaced_allowed = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    m_spaced = df_tr["n_em_spaced"] > 0
    print("  ' — ' total rows:", int(m_spaced.sum()))
    print("    by model:", df_tr.loc[m_spaced, "model"].value_counts().to_dict())
    viol_spaced = df_tr.loc[m_spaced & ~df_tr["model"].isin(spaced_allowed), "model"].value_counts().to_dict()
    print("    VIOLATIONS of _SPACED_ALLOWED:", viol_spaced)

    m_curly = df_tr["n_curly_any"] > 0
    print("  any curly quote total rows:", int(m_curly.sum()))
    print("    by model:", df_tr.loc[m_curly, "model"].value_counts().to_dict())
    viol_curly = df_tr.loc[m_curly & df_tr["model"].str.startswith(("claude-", "glm-")), "model"].value_counts().to_dict()
    print("    VIOLATIONS of _NO_CURLY (claude/glm):", viol_curly)

    m_em = df_tr["n_em_total"] > 0
    print("  any em-dash '—' total rows:", int(m_em.sum()))
    viol_em_gem = df_tr.loc[m_em & df_tr["model"].str.startswith("gemini-"), "model"].value_counts().to_dict()
    print("    VIOLATIONS of _NO_GEMINI:", viol_em_gem)

    # Check straight apostrophe / curly apostrophe mutual exclusivity
    m_sq = df_tr["n_straight_sq"] > 0
    print("  straight ' by model (nonzero count):", df_tr.loc[m_sq, "model"].value_counts().reindex(MODEL_ORDER, fill_value=0).to_dict())
    print("  curly ’ by model (nonzero count):   ", df_tr.loc[df_tr["n_curly_r"] > 0, "model"].value_counts().reindex(MODEL_ORDER, fill_value=0).to_dict())
    print("  unspaced — by model (nonzero count):", df_tr.loc[df_tr["n_em_unspaced"] > 0, "model"].value_counts().reindex(MODEL_ORDER, fill_value=0).to_dict())
    print("  en-dash – by model (nonzero count): ", df_tr.loc[df_tr["n_en_total"] > 0, "model"].value_counts().reindex(MODEL_ORDER, fill_value=0).to_dict())
    print("  any * (italic/bold) by model:       ", df_tr.loc[df_tr["n_star"] > 0, "model"].value_counts().reindex(MODEL_ORDER, fill_value=0).to_dict())
    print("  newline \\n by model:                ", df_tr.loc[df_tr["n_newline"] > 0, "model"].value_counts().reindex(MODEL_ORDER, fill_value=0).to_dict())

    # Length stats by model
    len_stats = df_tr.groupby("model")[["n_word", "n_char", "n_sent", "avg_sent_len", "avg_word_len", "ttr"]].agg(["mean", "median", "std"]).reindex(MODEL_ORDER)
    print("\n=== LENGTH & SENTENCE STATS BY MODEL (median) ===")
    for m in MODEL_ORDER:
        sub = df_tr[df_tr["model"] == m]
        print(f"  {m:24s}: words={sub['n_word'].median():5.0f} (IQR {sub['n_word'].quantile(0.25):3.0f}-{sub['n_word'].quantile(0.75):3.0f}, mean {sub['n_word'].mean():5.1f}) | sents={sub['n_sent'].mean():4.1f} | avg_sent={sub['avg_sent_len'].mean():4.1f} | avg_w={sub['avg_word_len'].mean():.2f}")

    # Test rows summary
    print("\n=== VISIBLE TEST ROWS SUMMARY ===")
    for _, r in df_te.iterrows():
        print(f"  id={r['id']} | words={int(r['n_word'])} | chars={int(r['n_char'])} | sents={int(r['n_sent'])} | curly={int(r['n_curly_any'])} | straight_sq={int(r['n_straight_sq'])} | em={int(r['n_em_total'])} | colon={int(r['n_colon'])} | semi={int(r['n_semi'])}")

    # Prompt-level drift / stability check: prompt p001..p075 vs p076..p150 adversarial AUC (style features only)
    p_nums = train["prompt_id"].str.extract(r"(\d+)")[0].astype(float).to_numpy()
    is_late = (p_nums > np.nanmedian(p_nums)).astype(int)
    style_cols = ["n_word", "n_char", "avg_word_len", "avg_sent_len", "ttr", "comma_p100", "semi_p100",
                  "colon_p100", "em_p100", "hyphen_inword_p100", "paren_p100", "contr_p100",
                  "nonascii_p100c", "n_curly_any", "n_straight_sq", "n_em_spaced", "n_em_unspaced"]
    X_st = df_tr[style_cols].fillna(0).values
    from sklearn.preprocessing import StandardScaler
    oof_adv = np.zeros(len(train))
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(X_st, is_late, pids):
        sc = StandardScaler().fit(X_st[tr])
        lr = LogisticRegression(C=0.5, max_iter=1000).fit(sc.transform(X_st[tr]), is_late[tr])
        oof_adv[va] = lr.predict_proba(sc.transform(X_st[va]))[:, 1]
    adv_auc = roc_auc_score(is_late, oof_adv)
    print(f"\nInternal prompt-half (early vs late prompt_id) style adversarial AUC: {adv_auc:.4f}")

    # Check how much of total variance in n_word is explained by prompt_id vs model
    overall_var = df_tr["n_word"].var()
    model_means = df_tr.groupby("model")["n_word"].transform("mean")
    prompt_means = df_tr.groupby("prompt_id")["n_word"].transform("mean")
    r2_model = float(1 - (df_tr["n_word"] - model_means).var() / overall_var)
    r2_prompt = float(1 - (df_tr["n_word"] - prompt_means).var() / overall_var)
    print(f"Word count variance explained (R²): by prompt_id={r2_prompt:.3f}, by model={r2_model:.3f}")

    # Also check residualized word count by model (after subtracting prompt mean)
    df_tr["n_word_resid"] = df_tr["n_word"] - prompt_means

    # Check family-level balanced accuracy potential of pure typography/length (quick sanity)
    # -------------------------------------------------------------------------
    # PLOT 1: Class balance, family share, prompt size, cosine sim separation
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.55, 0.85, 1.1]})

    ax = axes[0]
    y_pos = np.arange(len(MODEL_ORDER))[::-1]
    colors = [FAMILY_COLORS[FAMILY_MAP[m]] for m in MODEL_ORDER]
    labels_short = [SHORT_NAME.get(m, m) for m in MODEL_ORDER]
    bars = ax.barh(y_pos, cls_counts.values, color=colors, edgecolor="white", height=0.78)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_short, fontsize=8.8)
    ax.set_xlabel("Passage Count")
    ax.set_title("Class Balance (18 Models, n = 2,699)")
    ax.set_xlim(0, 228)
    for bar, val in zip(bars, cls_counts.values):
        ax.text(val + 3, bar.get_y() + bar.get_height() / 2, f"{val}", va="center", fontsize=8.0,
                color="#b91c1c" if val < 150 else "#334155", fontweight="bold" if val < 150 else "normal")
    # Legend for families
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=FAMILY_COLORS[f], label=f) for f in ["GPT", "Claude", "Gemini", "GLM", "Kimi", "Qwen"]]
    ax.legend(handles=handles, title="Family", loc="center right", fontsize=7.8, title_fontsize=8.2, frameon=True)
    ax.grid(axis="x", alpha=0.25)

    ax = axes[1]
    ps_vc = prompt_sizes.value_counts().sort_index()
    bars2 = ax.bar([str(k) for k in ps_vc.index], ps_vc.values, color=["#ef4444" if k < 18 else "#3b82f6" for k in ps_vc.index], width=0.55)
    ax.set_xlabel("Passages per prompt_id")
    ax.set_ylabel("Number of Prompts")
    ax.set_title(f"Prompt Group Sizes\n(150 prompts total)")
    ax.set_ylim(0, 172)
    for b, v in zip(bars2, ps_vc.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, str(v), ha="center", fontsize=9.5, fontweight="bold")
    miss_txt = f"Missing 1 row:\n{missing_pairs[0][0]} / {missing_pairs[0][1][0]}" if missing_pairs else "Complete matrix"
    ax.text(0.5, 0.72, miss_txt, transform=ax.transAxes, ha="center", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#fca5a5"))
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    bins = np.linspace(0, 0.75, 45)
    ax.hist(diff_sims, bins=bins, density=True, alpha=0.65, color="#94a3b8", label=f"Cross-prompt (med={np.median(diff_sims):.2f})")
    ax.hist(same_sims, bins=bins, density=True, alpha=0.70, color="#2563eb", label=f"Same-prompt (med={np.median(same_sims):.2f})")
    ax.set_xlabel("TF-IDF Cosine Similarity")
    ax.set_ylabel("Density")
    ax.set_title(f"Prompt Recoverability (AUC = {sep_auc:.4f})")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle("Name That LLM — Dataset Balance, Prompt Structure & Topic Separability", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p1 = EDA_DIR / "01_class_balance_and_prompt_structure.png"
    fig.savefig(p1, dpi=170)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # PLOT 2: Length & Sentence Structure by Model
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), sharey=True)
    y_pos = np.arange(len(MODEL_ORDER))[::-1]

    # Panel A: Word count (median + IQR + p10-p90)
    ax = axes[0]
    for y, m in zip(y_pos, MODEL_ORDER):
        s = df_tr.loc[df_tr["model"] == m, "n_word"]
        c = FAMILY_COLORS[FAMILY_MAP[m]]
        ax.plot([s.quantile(0.1), s.quantile(0.9)], [y, y], color=c, alpha=0.35, lw=2.2)
        ax.plot([s.quantile(0.25), s.quantile(0.75)], [y, y], color=c, alpha=0.9, lw=6.0, solid_capstyle="round")
        ax.scatter([s.median()], [y], color="white", edgecolor=c, s=36, zorder=4, lw=1.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_short, fontsize=8.8)
    ax.set_xlabel("Words per Passage (IQR & 10–90%)")
    ax.set_title(f"Passage Length\n(R² model={r2_model:.2f}, prompt={r2_prompt:.2f})")
    ax.grid(axis="x", alpha=0.25)
    for r_val in df_te["n_word"]:
        ax.axvline(r_val, color="#0f172a", ls="--", alpha=0.35, lw=1.0)

    # Panel B: Prompt-centered word count (mean ± SE)
    ax = axes[1]
    ax.axvline(0, color="#64748b", ls="--", lw=1.0)
    for y, m in zip(y_pos, MODEL_ORDER):
        s = df_tr.loc[df_tr["model"] == m, "n_word_resid"]
        c = FAMILY_COLORS[FAMILY_MAP[m]]
        se = s.std() / np.sqrt(len(s))
        ax.barh(y, s.mean(), xerr=1.96 * se, color=c, alpha=0.85, height=0.7, error_kw={"ecolor": "#1e293b", "lw": 1.0})
    ax.set_xlabel("Words Relative to Prompt Mean (±95% CI)")
    ax.set_title("Relative Verbosity\n(After Removing Prompt Effect)")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Avg sentence length (IQR + median)
    ax = axes[2]
    for y, m in zip(y_pos, MODEL_ORDER):
        s = df_tr.loc[df_tr["model"] == m, "avg_sent_len"]
        c = FAMILY_COLORS[FAMILY_MAP[m]]
        ax.plot([s.quantile(0.1), s.quantile(0.9)], [y, y], color=c, alpha=0.35, lw=2.2)
        ax.plot([s.quantile(0.25), s.quantile(0.75)], [y, y], color=c, alpha=0.9, lw=6.0, solid_capstyle="round")
        ax.scatter([s.median()], [y], color="white", edgecolor=c, s=36, zorder=4, lw=1.6)
    ax.set_xlabel("Mean Words per Sentence (IQR & 10–90%)")
    ax.set_title("Sentence Length by Model")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Passage Length & Sentence Rhythm Fingerprints (dashed = 3 visible test rows)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p2 = EDA_DIR / "02_length_and_sentence_by_model.png"
    fig.savefig(p2, dpi=170)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # PLOT 3: Typography & Unicode Presence Heatmap (% of passages)
    # -------------------------------------------------------------------------
    sel_cols = [
        "Curly ’", "Curly “/”", "Any curly", "Straight '", 'Straight "',
        "Em-dash —", "Unsp. —", "Spaced —", "En-dash –", "Spaced -",
        "Ellipsis …", "Semicolon ;", "Colon :", "Parens ()",
        "Exclam !", "Quest ?", "Newline \\n", "Bold **", "Italic *", "Non-ASCII",
    ]
    mat = typo_pct[sel_cols].values
    fig, ax = plt.subplots(figsize=(15.5, 7.6))
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(sel_cols)))
    ax.set_xticklabels(sel_cols, rotation=38, ha="right", fontsize=8.8)
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_yticklabels(labels_short, fontsize=9.0)

    # Annotate values; highlight exact zeros in subtle red text
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if v == 0:
                ax.text(j, i, "0", ha="center", va="center", fontsize=7.6, color="#dc2626", fontweight="bold")
            elif v >= 99.5:
                ax.text(j, i, "100", ha="center", va="center", fontsize=7.2, color="white", fontweight="bold")
            elif v >= 55:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.4, color="white")
            else:
                ax.text(j, i, f"{v:.0f}" if v >= 1 else f"{v:.1f}", ha="center", va="center", fontsize=7.2, color="#0f172a")

    # Family separator horizontal lines
    for sep in [4.5, 9.5, 13.5, 15.5, 16.5]:
        ax.axhline(sep, color="#0f172a", lw=1.1, alpha=0.6)

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
    cbar.set_label("% of Passages Containing Feature")
    ax.set_title("Typography, Punctuation & Unicode Prevalence (%) by Model — Bold Red '0' = Hard Zero-Count in Train", fontsize=11.5, fontweight="bold", pad=12)
    fig.tight_layout()
    p3 = EDA_DIR / "03_typography_and_unicode_heatmap.png"
    fig.savefig(p3, dpi=170)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # PLOT 4: Stylometric & Discourse Marker Z-Score Heatmap + Non-ASCII Inventory
    # -------------------------------------------------------------------------
    disc_cols = [
        ("comma/100w", "comma_p100"),
        ("semi/100w", "semi_p100"),
        ("colon/100w", "colon_p100"),
        ("em/100w", "em_p100"),
        ("hyph/100w", "hyphen_inword_p100"),
        ("paren/100w", "paren_p100"),
        ("contr/100w", "contr_p100"),
        ("oxford_r", "oxford_ratio"),
        ("TTR", "ttr"),
        ("avg_wlen", "avg_word_len"),
        ("not merely/only", "m_not_merely"),
        ("not X, but Y", "m_not_but"),
        ("however", "m_however"),
        ("yet", "m_yet"),
        ("thus", "m_thus"),
        ("instead", "m_instead"),
        ("rather", "m_rather"),
        ("ultimately", "m_ultimately"),
        ("moreover", "m_moreover"),
        ("while", "m_while"),
        ("because", "m_because"),
        ("often", "m_often"),
        ("quiet(ly)", "m_quiet"),
    ]
    z_df = pd.DataFrame(index=MODEL_ORDER)
    for lbl, col in disc_cols:
        means = df_tr.groupby("model")[col].mean().reindex(MODEL_ORDER)
        sd = means.std()
        z_df[lbl] = (means - means.mean()) / (sd if sd > 1e-12 else 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8), gridspec_kw={"width_ratios": [1.85, 0.85]})
    ax = axes[0]
    zm = z_df.values
    im2 = ax.imshow(zm, aspect="auto", cmap="RdBu_r", vmin=-2.2, vmax=2.2)
    ax.set_xticks(np.arange(len(disc_cols)))
    ax.set_xticklabels([c[0] for c in disc_cols], rotation=42, ha="right", fontsize=8.3)
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_yticklabels(labels_short, fontsize=8.8)
    for sep in [4.5, 9.5, 13.5, 15.5, 16.5]:
        ax.axhline(sep, color="#0f172a", lw=1.0, alpha=0.55)
    cbar2 = fig.colorbar(im2, ax=ax, fraction=0.025, pad=0.015)
    cbar2.set_label("Z-score Across 18 Model Means")
    ax.set_title("Stylometric & Discourse Signature Z-Scores by Model")

    ax = axes[1]
    top_na = nonascii_tr.most_common(12)
    def _short_uni_name(c: str) -> str:
        nm = unicodedata.name(c, "?").title()
        nm = nm.replace("Latin Small Letter ", "Latin ").replace(" With ", " w/ ")
        nm = nm.replace("Quotation Mark", "Quote").replace("Superscript ", "Sup. ")
        return f"U+{ord(c):04X} '{c}' — {nm[:20]}"
    na_labels = [_short_uni_name(c) for c, _ in top_na][::-1]
    na_vals = [v for _, v in top_na][::-1]
    bars_na = ax.barh(np.arange(len(top_na)), na_vals, color="#4f46e5", alpha=0.85)
    ax.set_yticks(np.arange(len(top_na)))
    ax.set_yticklabels(na_labels, fontsize=8.0)
    ax.set_xlabel("Total Character Occurrences in Train")
    ax.set_title("Top 12 Non-ASCII Characters")
    ax.set_xlim(0, max(na_vals) * 1.18)
    for b, v in zip(bars_na, na_vals):
        ax.text(v + max(na_vals) * 0.02, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=8.0)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Discourse / Lexical Fingerprints & Non-ASCII Character Inventory", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p4 = EDA_DIR / "04_signature_style_and_aiisms.png"
    fig.savefig(p4, dpi=170)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Save quantitative JSON & eda_summary.md
    # -------------------------------------------------------------------------
    stats_out = {
        "n_train": int(len(train)),
        "n_test_visible": int(len(test)),
        "n_models": int(train["model"].nunique()),
        "n_prompts": int(n_prompts),
        "missing_pairs": missing_pairs,
        "dup_id": n_dup_id_tr,
        "dup_text": n_dup_text_tr,
        "dup_text_norm": n_dup_text_norm_tr,
        "dup_prompt_model": n_dup_pair,
        "overlap_train_visible_test": overlap_tr_te,
        "same_prompt_cos_median": float(np.median(same_sims)),
        "cross_prompt_cos_median": float(np.median(diff_sims)),
        "prompt_separation_auc": float(sep_auc),
        "r2_word_model": r2_model,
        "r2_word_prompt": r2_prompt,
        "early_vs_late_prompt_style_adv_auc": float(adv_auc),
        "formatting_nonzero_rows": fmt_summary,
        "viol_spaced_cell56": viol_spaced,
        "viol_curly_cell56": viol_curly,
        "viol_em_gemini_cell56": viol_em_gem,
    }
    (REPORTS / "eda_stats.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")

    # Build Markdown summary
    typo_md_lines = ["| Model | Family | Words (med) | IQR | Curly ’% | Straight '% | Em —% | Spaced —% | En –% | Semi ;% | Colon :% |",
                     "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in MODEL_ORDER:
        sub = df_tr[df_tr["model"] == m]
        typo_md_lines.append(
            f"| `{m}` | {FAMILY_MAP[m]} | {sub['n_word'].median():.0f} | "
            f"{sub['n_word'].quantile(0.25):.0f}–{sub['n_word'].quantile(0.75):.0f} | "
            f"{typo_pct.loc[m, 'Curly ’']:.1f} | {typo_pct.loc[m, 'Straight \'']:.1f} | "
            f"{typo_pct.loc[m, 'Em-dash —']:.1f} | {typo_pct.loc[m, 'Spaced —']:.1f} | "
            f"{typo_pct.loc[m, 'En-dash –']:.1f} | {typo_pct.loc[m, 'Semicolon ;']:.1f} | "
            f"{typo_pct.loc[m, 'Colon :']:.1f} |"
        )

    inv_lines = []
    for label, col, tot, zeros, nonzeros in invariants:
        inv_lines.append(f"- **{label}** (`{tot}` / 2,699 rows): 0 occurrences in **{len(zeros)}** model(s): {', '.join(f'`{z}`' for z in zeros)}")

    na_lines = [f"- `U+{ord(c):04X}` {unicodedata.name(c, 'UNKNOWN')}: **{cnt:,}**" for c, cnt in nonascii_tr.most_common(12)]

    md = f"""# EDA Summary — Name That LLM

## 1. Dataset Shape, Integrity & Competition Format
- **Train (`data/train.csv`)**: **{len(train):,} rows × 4 columns** (`id`, `prompt_id`, `text`, `model`).
- **Visible Test (`data/test.csv`)**: **{len(test)} rows × 2 columns** (`id`, `text` — **no `prompt_id`**). Code competition; hidden rerun test has ~4,000 passages.
- **Submission format**: `submission.parquet` with columns `id`, `model` (exact 18 valid model strings).
- **Missing / empty / duplicate checks**: 0 nulls, 0 empty/whitespace-only texts, 0 duplicate IDs, **{n_dup_text_tr}** duplicate exact texts, **{n_dup_text_norm_tr}** duplicate normalized texts, **{n_dup_pair}** duplicate `(prompt_id, model)` pairs, **{overlap_tr_te}** exact overlap between train and visible test.
- **Formatting cleanliness**: Passages are single-paragraph prose (not chat markdown). Non-zero rows out of 2,699:
  - Newlines `\\n`: **{fmt_summary['n_newline']}**, double spaces: **{fmt_summary['n_dbl_space']}**, tabs: **{fmt_summary['n_tab']}**, leading/trailing whitespace: **{fmt_summary['leading_ws']}/{fmt_summary['trailing_ws']}**.
  - Bold `**`: **{fmt_summary['n_bold']}**, any `*`: **{fmt_summary['n_star']}**, backticks: **{fmt_summary['n_backtick']}**, code fences: **{fmt_summary['n_code_fence']}**, LaTeX `$`: **{fmt_summary['n_dollar']}**, headers `#`: **{fmt_summary['n_hash']}**, bullets: **{fmt_summary['n_bullet']}**, emojis: **{fmt_summary['n_emoji']}**, refusal phrases: **{fmt_summary['m_refusal']}**.

## 2. Class Balance & Prompt Grouping (Crucial for CV & Balanced Accuracy)
- **Nearly exact uniform panel**: 150 unique `prompt_id` values × 18 models = 2,700 cells, minus **1 missing cell**: `{missing_pairs[0][0]}` / `{missing_pairs[0][1][0]}` (so 17 models have **150** rows and 1 model has **149** rows).
- **Family counts**: GPT = 750 (5 models), Claude = 750 (5), Gemini = 600 (4), GLM = 300 (2), Kimi = 150 (1), Qwen = 150 (1) (minus 1 in `{missing_pairs[0][1][0]}` if applicable — exact counts: {fam_counts.to_dict()}).
- **CV implication**: Because every prompt appears 17–18 times and test prompts are **unseen**, random StratifiedKFold leaks topic/prompt! We MUST use **`GroupKFold` / `StratifiedGroupKFold` grouped by `prompt_id`**.
- **Prompt recoverability**: Within-prompt TF-IDF cosine similarity median = **{np.median(same_sims):.3f}** (p10 = {np.percentile(same_sims, 10):.3f}) vs cross-prompt median = **{np.median(diff_sims):.3f}** (p99 = {np.percentile(diff_sims, 99):.3f}); separation **AUC = {sep_auc:.4f}**.
- **Topic dominance on length**: Prompt explains **R² = {r2_prompt:.3f}** of word-count variance while model explains **R² = {r2_model:.3f}**. Subtracting the inferred prompt mean (when multiple passages share a prompt) dramatically sharpens relative verbosity!

## 3. Length, Sentence Rhythm & Typography by Model
{chr(10).join(typo_md_lines)}

## 4. Typography & Unicode Invariants (Hard Signal Audit)
The single strongest classical signal is **punctuation/Unicode normalization** — note that default `TfidfVectorizer` (`lowercase=True`, `token_pattern=r"(?u)\\b\\w\\w+\\b"`) **strips all punctuation and single characters**, completely discarding it!

### Top Non-ASCII Characters in Train
{chr(10).join(na_lines)}

### Zero-Count Models on Train (features with ≥15 positive rows)
{chr(10).join(inv_lines)}

### Audit of 0.744 Stack (`cell 56`) Hard Typography Rules on Train
- Spaced em-dash (`" — "`): **{int(m_spaced.sum())}** rows; violations outside `_SPACED_ALLOWED` (`claude-opus-4-6`, `claude-opus-5`, `glm-5.3`, `glm-5.3-flash`): **{viol_spaced}**.
- Any curly quote (`’`, `‘`, `“`, `”`): **{int(m_curly.sum())}** rows; violations in `claude-*` or `glm-*`: **{viol_curly}**.
- Any em-dash (`—`): **{int(m_em.sum())}** rows; violations in `gemini-*`: **{viol_em_gem}**.

## 5. Train-vs-Test Shift & Internal Stability
- Visible `test.csv` has only **3** rows (word counts: {df_te['n_word'].tolist()}), so direct train-vs-test adversarial AUC is not meaningful locally.
- Max TF-IDF cosine similarity of the 3 visible test rows to train: {[(r['id'], round(float(s), 3), p) for (_, r), s, p in zip(test.iterrows(), te_max_sim, te_best_pid)]} (confirming unseen prompts, all well below same-prompt median {np.median(same_sims):.3f}).
- Visible test rows contain curly apostrophes (`’`) in `{int((df_te['n_curly_r'] > 0).sum())}/3` rows, confirming Unicode typography is preserved in test.
- **Internal stability** (early vs late `prompt_id` using 17 style/typography features, 5-fold GroupKFold): **AUC = {adv_auc:.4f}** (near 0.50 = consistent generation distribution across prompts).

## 6. Generated Plots
- `reports/eda/01_class_balance_and_prompt_structure.png`
- `reports/eda/02_length_and_sentence_by_model.png`
- `reports/eda/03_typography_and_unicode_heatmap.png`
- `reports/eda/04_signature_style_and_aiisms.png`
"""
    (REPORTS / "eda_summary.md").write_text(md, encoding="utf-8")
    print(f"\nSaved 4 plots to {EDA_DIR} and summary to {REPORTS / 'eda_summary.md'}")


if __name__ == "__main__":
    main()
