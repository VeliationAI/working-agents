"""Clean EDA for nlp-getting-started (Disaster Tweets).

Generates 3 publication-quality PNG plots in reports/eda/ (160 DPI, Agg)
and a concise reports/eda_summary.md.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EDA_DIR = ROOT / "reports" / "eda"
SUMMARY_PATH = ROOT / "reports" / "eda_summary.md"

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
RT_RE = re.compile(r"\bRT\b")
WS_RE = re.compile(r"\s+")

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    }
)


def norm_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    t = html.unescape(s)
    t = URL_RE.sub(" ", t)
    t = WS_RE.sub(" ", t).strip().lower()
    return t


def decode_kw(s: object) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "<MISSING>"
    return str(s).replace("%20", " ").strip().lower()


def extract_stats(df: pd.DataFrame) -> pd.DataFrame:
    raw = df["text"].fillna("")
    out = pd.DataFrame(index=df.index)
    out["char_len"] = raw.str.len()
    out["word_len"] = raw.str.split().str.len()
    out["n_url"] = raw.str.count(URL_RE)
    out["has_url"] = (out["n_url"] > 0).astype(int)
    out["n_mention"] = raw.str.count(MENTION_RE)
    out["has_mention"] = (out["n_mention"] > 0).astype(int)
    out["n_hashtag"] = raw.str.count(HASHTAG_RE)
    out["has_hashtag"] = (out["n_hashtag"] > 0).astype(int)
    out["n_digit"] = raw.str.count(r"\d")
    out["has_digit"] = (out["n_digit"] > 0).astype(int)
    out["n_excl"] = raw.str.count(r"!")
    out["n_quest"] = raw.str.count(r"\?")
    out["has_rt"] = raw.str.contains(RT_RE).astype(int)
    alpha_cnt = raw.str.count(r"[A-Za-z]").clip(lower=1)
    upper_cnt = raw.str.count(r"[A-Z]")
    out["upper_ratio"] = upper_cnt / alpha_cnt
    out["text_norm"] = raw.map(norm_text)
    out["kw"] = df["keyword"].map(decode_kw)
    return out


def main() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")

    st_tr = extract_stats(tr)
    st_te = extract_stats(te)
    st_tr["target"] = tr["target"].to_numpy()
    tr["text_norm"] = st_tr["text_norm"]
    te["text_norm"] = st_te["text_norm"]
    tr["kw"] = st_tr["kw"]
    te["kw"] = st_te["kw"]

    n_tr, n_te = len(tr), len(te)
    pos_cnt = int(tr["target"].sum())
    neg_cnt = n_tr - pos_cnt
    pos_rate = pos_cnt / n_tr

    # Missingness
    miss_cols = ["keyword", "location", "text"]
    miss_tr = tr[miss_cols].isna().mean() * 100
    miss_te = te[miss_cols].isna().mean() * 100

    # Exact raw duplicates & normalized duplicates (URL-stripped lower)
    exact_dup_rows = int(tr["text"].duplicated(keep=False).sum())
    exact_dup_groups = int((tr["text"].value_counts() > 1).sum())
    exact_conflict = tr.groupby("text")["target"].nunique()
    exact_conflict_groups = int((exact_conflict > 1).sum())
    exact_conflict_rows = int(tr["text"].isin(exact_conflict[exact_conflict > 1].index).sum())

    norm_dup_rows = int(tr["text_norm"].duplicated(keep=False).sum())
    norm_dup_groups = int((tr["text_norm"].value_counts() > 1).sum())
    norm_conflict = tr.groupby("text_norm")["target"].nunique()
    norm_conflict_groups = int((norm_conflict > 1).sum())
    norm_conflict_rows = int(tr["text_norm"].isin(norm_conflict[norm_conflict > 1].index).sum())

    # Train ∩ Test overlap
    tr_raw_set = set(tr["text"].dropna())
    te_raw_set = set(te["text"].dropna())
    overlap_raw_uniq = len(tr_raw_set & te_raw_set)
    overlap_raw_te_rows = int(te["text"].isin(tr_raw_set).sum())

    tr_norm_set = set(tr["text_norm"])
    te_norm_set = set(te["text_norm"])
    overlap_norm_uniq = len(tr_norm_set & te_norm_set)
    overlap_norm_te_rows = int(te["text_norm"].isin(tr_norm_set).sum())

    # Keyword analysis
    kw_stats = (
        tr.groupby("kw")["target"]
        .agg(count="size", rate="mean")
        .sort_values("rate", ascending=False)
    )
    n_kw_tr = tr["keyword"].nunique(dropna=True)
    n_kw_te = te["keyword"].nunique(dropna=True)
    n_kw_shared = len(set(tr["keyword"].dropna()) & set(te["keyword"].dropna()))
    n_loc_tr = tr["location"].nunique(dropna=True)
    n_loc_te = te["location"].nunique(dropna=True)

    # Top conflicting exact tweets
    conf_df = (
        tr[tr["text"].isin(exact_conflict[exact_conflict > 1].index)]
        .groupby("text")["target"]
        .agg(n="size", pos="sum")
        .sort_values("n", ascending=False)
    )

    # ---------------- Plot 1: Target, Missingness, Duplicates/Overlap ----------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # 1a: Target balance
    bars = axes[0].bar(
        ["Non-Disaster (0)", "Disaster (1)"],
        [neg_cnt, pos_cnt],
        color=["#4C78A8", "#E45756"],
        width=0.58,
    )
    axes[0].set_title("Train Target Balance")
    axes[0].set_ylabel("Tweets")
    axes[0].set_ylim(0, neg_cnt * 1.18)
    for b, c in zip(bars, [neg_cnt, pos_cnt]):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            c + 80,
            f"{c:,}\n({100*c/n_tr:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # 1b: Missingness train vs test
    x = np.arange(len(miss_cols))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, miss_tr.values, w, label=f"Train (n={n_tr:,})", color="#4C78A8")
    b2 = axes[1].bar(x + w / 2, miss_te.values, w, label=f"Test (n={n_te:,})", color="#F58518")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(miss_cols)
    axes[1].set_ylabel("Missing (%)")
    axes[1].set_title("Missingness: Train vs Test")
    axes[1].set_ylim(0, max(miss_tr.max(), miss_te.max()) * 1.25)
    axes[1].legend(frameon=False, fontsize=8.5)
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.8)

    # 1c: Duplicates & train∩test overlap
    cats = ["Exact dup\n(train rows)", "Exact conflict\n(train rows)", "Norm dup\n(train rows)", "Norm conflict\n(train rows)", "Train∩Test\n(test rows)"]
    vals = [exact_dup_rows, exact_conflict_rows, norm_dup_rows, norm_conflict_rows, overlap_raw_te_rows]
    cols = ["#72B7B2", "#E45756", "#54A24B", "#B279A2", "#F58518"]
    b3 = axes[2].bar(np.arange(len(cats)), vals, color=cols, width=0.62)
    axes[2].set_xticks(np.arange(len(cats)))
    axes[2].set_xticklabels(cats, fontsize=7.8)
    axes[2].set_ylabel("Row count")
    axes[2].set_title("Duplicates, Conflicts & Overlap")
    axes[2].set_ylim(0, max(vals) * 1.2)
    for b, v in zip(b3, vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 8, str(v), ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout(pad=1.6)
    p1 = EDA_DIR / "01_overview_missing_duplicates.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)

    # ---------------- Plot 2: Keyword target rates ----------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.0, 1.35]})

    axes[0].hist(kw_stats["rate"], bins=20, color="#4C78A8", edgecolor="white", alpha=0.9)
    axes[0].axvline(pos_rate, color="#E45756", linestyle="--", linewidth=1.6, label=f"Mean={pos_rate:.3f}")
    axes[0].set_title(f"Keyword Target-Rate Distribution (n={len(kw_stats)})")
    axes[0].set_xlabel("Disaster rate")
    axes[0].set_ylabel("Number of keywords")
    axes[0].legend(frameon=False)

    top_k = kw_stats.head(12)
    bot_k = kw_stats.tail(12)
    tb = pd.concat([bot_k, top_k]).sort_values("rate")
    colors = ["#4C78A8" if r < 0.5 else "#E45756" for r in tb["rate"]]
    y_pos = np.arange(len(tb))
    axes[1].barh(y_pos, tb["rate"], color=colors, height=0.75)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"{k} (n={int(n)})" for k, n in zip(tb.index, tb["count"])], fontsize=7.8)
    axes[1].set_xlim(0, 1.08)
    axes[1].set_xlabel("Disaster target rate")
    axes[1].set_title("Bottom 12 & Top 12 Keywords by Disaster Rate")
    axes[1].axvline(pos_rate, color="black", linestyle=":", linewidth=1.0, alpha=0.7)

    fig.tight_layout(pad=1.6)
    p2 = EDA_DIR / "02_keyword_target_rates.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)

    # ---------------- Plot 3: Text & structural feature signals ----------------
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8))

    # Char len
    for t, lbl, col in [(0, "Non-disaster", "#4C78A8"), (1, "Disaster", "#E45756")]:
        axes[0, 0].hist(st_tr.loc[st_tr["target"] == t, "char_len"], bins=30, density=True, alpha=0.55, label=lbl, color=col)
    axes[0, 0].set_title("Character Length")
    axes[0, 0].set_xlabel("Chars")
    axes[0, 0].legend(frameon=False, fontsize=8)

    # Word len
    for t, lbl, col in [(0, "Non-disaster", "#4C78A8"), (1, "Disaster", "#E45756")]:
        axes[0, 1].hist(st_tr.loc[st_tr["target"] == t, "word_len"], bins=25, density=True, alpha=0.55, label=lbl, color=col)
    axes[0, 1].set_title("Word Count")
    axes[0, 1].set_xlabel("Words")

    # Uppercase ratio
    for t, lbl, col in [(0, "Non-disaster", "#4C78A8"), (1, "Disaster", "#E45756")]:
        axes[0, 2].hist(st_tr.loc[st_tr["target"] == t, "upper_ratio"].clip(upper=0.8), bins=25, density=True, alpha=0.55, label=lbl, color=col)
    axes[0, 2].set_title("Uppercase Ratio (clipped 0.8)")
    axes[0, 2].set_xlabel("Upper / Alpha")

    # Binary presence flags vs target rate
    flags = ["has_url", "has_mention", "has_hashtag", "has_digit", "has_rt"]
    rates_0 = [st_tr.loc[st_tr[f] == 0, "target"].mean() for f in flags]
    rates_1 = [st_tr.loc[st_tr[f] == 1, "target"].mean() for f in flags]
    xf = np.arange(len(flags))
    axes[1, 0].bar(xf - 0.19, rates_0, 0.36, label="Absent (0)", color="#4C78A8")
    axes[1, 0].bar(xf + 0.19, rates_1, 0.36, label="Present (1)", color="#E45756")
    axes[1, 0].set_xticks(xf)
    axes[1, 0].set_xticklabels([f.replace("has_", "") for f in flags])
    axes[1, 0].set_ylim(0, 0.85)
    axes[1, 0].set_ylabel("Disaster rate")
    axes[1, 0].set_title("Disaster Rate by Token Presence")
    axes[1, 0].legend(frameon=False, fontsize=8)

    # Punctuation counts (!, ?)
    for col_name, ax, title in [("n_excl", axes[1, 1], "Exclamation Count vs Rate"), ("n_quest", axes[1, 2], "Question Mark Count vs Rate")]:
        clipped = st_tr[col_name].clip(upper=3)
        grp = st_tr.groupby(clipped)["target"].agg(["count", "mean"])
        bars = ax.bar(grp.index.astype(str).tolist(), grp["mean"].values, color="#54A24B", width=0.55)
        ax.set_ylim(0, 0.7)
        ax.set_ylabel("Disaster rate")
        ax.set_xlabel("Count (3 = 3+)")
        ax.set_title(title)
        for b, cnt, m in zip(bars, grp["count"], grp["mean"]):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.015, f"{m:.2f}\n(n={cnt})", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout(pad=1.6)
    p3 = EDA_DIR / "03_text_structure_signals.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)

    # Summary stats
    url_r1 = st_tr.loc[st_tr["has_url"] == 1, "target"].mean()
    url_r0 = st_tr.loc[st_tr["has_url"] == 0, "target"].mean()
    men_r1 = st_tr.loc[st_tr["has_mention"] == 1, "target"].mean()
    men_r0 = st_tr.loc[st_tr["has_mention"] == 0, "target"].mean()
    dig_r1 = st_tr.loc[st_tr["has_digit"] == 1, "target"].mean()
    dig_r0 = st_tr.loc[st_tr["has_digit"] == 0, "target"].mean()
    tag_r1 = st_tr.loc[st_tr["has_hashtag"] == 1, "target"].mean()
    tag_r0 = st_tr.loc[st_tr["has_hashtag"] == 0, "target"].mean()
    len_m0 = st_tr.loc[st_tr["target"] == 0, "char_len"].mean()
    len_m1 = st_tr.loc[st_tr["target"] == 1, "char_len"].mean()
    len_te = st_te["char_len"].mean()

    md = f"""# EDA Summary — `nlp-getting-started` (Disaster Tweets)

## Dataset & Target
- **Shapes:** train `{n_tr:,} × {tr.shape[1] - 2}`, test `{n_te:,} × {te.shape[1] - 2}`.
- **Target balance:** `{pos_cnt:,}` disaster (`{100*pos_rate:.2f}%`) vs `{neg_cnt:,}` non-disaster (`{100*(1-pos_rate):.2f}%`). Moderate imbalance (F1 metric favors slight threshold tuning below/near 0.5).
- **Missingness (train vs test):** `keyword` `{miss_tr['keyword']:.2f}%` vs `{miss_te['keyword']:.2f}%`; `location` `{miss_tr['location']:.2f}%` vs `{miss_te['location']:.2f}%`; `text` `0.00%` vs `0.00%`. Very little train/test shift.

## Duplicates, Conflicting Labels & Train∩Test Overlap
- **Exact raw text duplicates (train):** `{exact_dup_rows}` rows across `{exact_dup_groups}` unique texts.
  - **Conflicting labels (exact):** `{exact_conflict_groups}` unique texts (`{exact_conflict_rows}` rows) have *both* `0` and `1` labels in `train.csv`!
- **Normalized text duplicates (URL-stripped, lowercased, HTML-unescaped):** `{norm_dup_rows}` rows across `{norm_dup_groups}` unique texts.
  - **Conflicting labels (normalized):** `{norm_conflict_groups}` unique texts (`{norm_conflict_rows}` rows).
- **Train ∩ Test overlap (honest check — no test-label leak):**
  - Exact raw text overlap: `{overlap_raw_uniq}` unique texts covering `{overlap_raw_te_rows}` test rows (`{100*overlap_raw_te_rows/n_te:.2f}%`).
  - Normalized text overlap: `{overlap_norm_uniq}` unique texts covering `{overlap_norm_te_rows}` test rows (`{100*overlap_norm_te_rows/n_te:.2f}%`).
- **Implication for CV:** Standard `StratifiedKFold` splits duplicate tweets across train/val folds, slightly inflating CV vs unseen tweets. We report *both* `StratifiedKFold(5, seed=42)` (aligned with saved DistilBERT OOF for direct comparison/blending) and `StratifiedGroupKFold(5)` grouped by `text_norm`. Inside training folds, conflicting-label duplicates should be cleaned via majority vote / soft down-weighting (strictly inside `tr`, never touching `va`).

## Top Conflicting Exact Tweets (train)
| n | pos | text (truncated) |
|---:|---:|---|
"""
    for txt, row in conf_df.head(8).iterrows():
        clean_t = str(txt).replace("\n", " ").replace("|", "/")[:85]
        md += f"| {int(row['n'])} | {int(row['pos'])} | `{clean_t}` |\n"

    top3_kw = ", ".join(f"`{k}` ({r:.2f})" for k, r in kw_stats["rate"].head(4).items())
    bot3_kw = ", ".join(f"`{k}` ({r:.2f})" for k, r in kw_stats["rate"].tail(4).items())
    md += f"""
## Keyword & Location
- **Keywords:** `{n_kw_tr}` unique in train, `{n_kw_te}` in test (`{n_kw_shared}` shared — 100% overlap!). Extremely strong signal: target rate spans `0.00` to `1.00` (std `{kw_stats['rate'].std():.3f}`).
  - Highest: {top3_kw}
  - Lowest: {bot3_kw}
- **Locations:** very noisy/high-cardinality (`{n_loc_tr:,}` unique in train, `{n_loc_te:,}` in test). Better used as normalized country/city tokens or `has_location` flag + smoothed OOF target encoding rather than raw one-hot.

## Text & Structural Signals
- **URL presence:** `{url_r1:.3f}` disaster rate when URL present vs `{url_r0:.3f}` absent (**`{url_r1-url_r0:+.3f}`** — news links strongly indicate real disasters!).
- **Digits presence:** `{dig_r1:.3f}` vs `{dig_r0:.3f}` (`{dig_r1-dig_r0:+.3f}` — casualty counts, magnitudes, times).
- **Mention (`@user`) presence:** `{men_r1:.3f}` vs `{men_r0:.3f}` (`{men_r1-men_r0:+.3f}` — conversational replies skew non-disaster).
- **Hashtag (`#tag`) presence:** `{tag_r1:.3f}` vs `{tag_r0:.3f}` (`{tag_r1-tag_r0:+.3f}`).
- **Length:** mean char len disaster `{len_m1:.1f}` vs non-disaster `{len_m0:.1f}` (test mean `{len_te:.1f}`).
- **Modeling takeaway:** The prior `clean.py` stripped URLs, mentions, digits, caps, and punctuation without retaining structural metadata features, and used `class_weight="balanced"` (distorting calibration). Adding URL/mention/hashtag/digit/punct/length/caps features, OOF-regularized `keyword` target encoding, HTML-unescaping + keeping dual text views (cleaned + token-preserving with `URLTOK`/`USERTOK`), fitting TF-IDF strictly inside CV folds, adding calibrated linear models (LogReg, Calibrated LinearSVC, Ridge, ComplementNB) + LightGBM on dense+SVD+TE features, cleaning conflicting-label duplicates inside train folds, and blending cleanly with the saved DistilBERT OOF + OOF-tuned F1 threshold is directly motivated by these findings.

## Generated Plots
- `{p1}`
- `{p2}`
- `{p3}`
"""
    SUMMARY_PATH.write_text(md, encoding="utf-8")
    print(f"Saved 3 plots to {EDA_DIR} and summary to {SUMMARY_PATH}")
    print(f"exact_dup_rows={exact_dup_rows} exact_conflict_groups={exact_conflict_groups} ({exact_conflict_rows} rows)")
    print(f"norm_dup_rows={norm_dup_rows} norm_conflict_groups={norm_conflict_groups} ({norm_conflict_rows} rows)")
    print(f"overlap_raw={overlap_raw_uniq} uniq ({overlap_raw_te_rows} test rows), overlap_norm={overlap_norm_uniq} uniq ({overlap_norm_te_rows} test rows)")
    print(f"url_rate: {url_r0:.3f} -> {url_r1:.3f}, mention: {men_r0:.3f} -> {men_r1:.3f}, digit: {dig_r0:.3f} -> {dig_r1:.3f}")


if __name__ == "__main__":
    main()
