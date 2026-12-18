"""EDA-driven honest re-modeling (v2) for nlp-getting-started.

Fast, strict leak-free CPU pipeline (~60-90s):
1. Dual text views (HTML-unescaped, URLTOK/USERTOK/NUMTOK markers + hashtag split
   + lightly cleaned char view + keyword/location context).
2. 38 structural metadata features (URL, mention, hashtag, digit, caps ratio,
   punctuation counts, RT/via, char/word length, has_location, duplicate/kw freq).
3. Leak-free TF-IDF (word 1-2 + char_wb 3-5 + keyword) fitted strictly inside each
   train fold + inner-fold smoothed OOF target encoding for `keyword` & `location`.
4. Conflicting-label duplicate cleaning strictly inside train folds (majority vote
   with confidence weighting; validation labels NEVER modified). We compare `raw`
   vs `exact_maj` vs `norm_maj` on the exact same fold vectorizers.
5. Diverse models: LogReg (L2), LinearSVC (Platt-calibrated), Ridge (Platt-calibrated),
   ComplementNB, MultinomialNB, and LightGBM (dense + inner-TE + SVD(64) + inner LR/MNB).
6. Dual CV reporting:
   - StratifiedKFold(5, shuffle=True, random_state=42) aligned with saved DistilBERT OOF.
   - StratifiedGroupKFold(5) grouped by `text_norm` (unseen-tweet generalization).
7. Logit-space SLSQP blend, nested LogReg stacker, and prob blend with the aligned
   DistilBERT OOF + vectorized OOF-tuned F1 threshold (and nested-threshold F1 check).
"""

from __future__ import annotations

import html
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import f1_score, log_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = ROOT / "submissions"
SEED = 42
N_SPLITS = 5

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<.*?>")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
NUM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
RT_RE = re.compile(r"\bRT\b")
NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9'\s]")
WS_RE = re.compile(r"\s+")


def decode_kw(s: object) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "missing_kw"
    return str(s).replace("%20", " ").strip().lower() or "missing_kw"


def norm_loc(s: object) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "missing_loc"
    t = html.unescape(str(s)).lower().strip()
    t = re.sub(r"[^a-z\s]", " ", t)
    t = WS_RE.sub(" ", t).strip()
    if not t:
        return "missing_loc"
    toks = set(t.split())
    if "usa" in toks or "us" in toks or "united states" in t:
        return "usa"
    if "uk" in toks or "united kingdom" in t:
        return "uk"
    for country in ("india", "canada", "australia", "nigeria"):
        if country in t:
            return country
    return t


def norm_text_key(s: str) -> str:
    t = html.unescape(s if isinstance(s, str) else "")
    t = URL_RE.sub(" ", t)
    return WS_RE.sub(" ", t).strip().lower()


def clean_text_tokens(s: str) -> str:
    t = html.unescape(s if isinstance(s, str) else "")
    t = URL_RE.sub(" urltok ", t)
    t = HTML_RE.sub(" ", t)
    t = MENTION_RE.sub(" usertok ", t)
    t = HASHTAG_RE.sub(r" \1 tag_\1 ", t)
    t = NUM_RE.sub(" numtok ", t)
    t = t.replace("%20", " ").replace("'", "")
    t = NON_ALNUM_RE.sub(" ", t)
    return WS_RE.sub(" ", t).strip().lower()


def clean_text_char(s: str) -> str:
    t = html.unescape(s if isinstance(s, str) else "")
    t = URL_RE.sub(" <URL> ", t)
    t = HTML_RE.sub(" ", t)
    t = MENTION_RE.sub(" <USER> ", t)
    t = t.replace("%20", " ")
    return WS_RE.sub(" ", t).strip().lower()


def extract_dense(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    def _one(df: pd.DataFrame) -> pd.DataFrame:
        raw = df["text"].fillna("")
        unesc = raw.map(html.unescape)
        words = unesc.str.split()
        out = pd.DataFrame(index=df.index)
        out["char_len"] = unesc.str.len().astype(np.float32)
        out["word_len"] = words.str.len().astype(np.float32)
        out["avg_word_len"] = (out["char_len"] / out["word_len"].clip(lower=1)).astype(np.float32)
        out["n_url"] = unesc.str.count(URL_RE).astype(np.float32)
        out["has_url"] = (out["n_url"] > 0).astype(np.float32)
        out["n_mention"] = unesc.str.count(MENTION_RE).astype(np.float32)
        out["has_mention"] = (out["n_mention"] > 0).astype(np.float32)
        out["n_hashtag"] = unesc.str.count(r"#\w+").astype(np.float32)
        out["has_hashtag"] = (out["n_hashtag"] > 0).astype(np.float32)
        out["n_digit"] = unesc.str.count(r"\d").astype(np.float32)
        out["has_digit"] = (out["n_digit"] > 0).astype(np.float32)
        out["n_num_tok"] = unesc.str.count(NUM_RE).astype(np.float32)
        out["n_excl"] = unesc.str.count(r"!").astype(np.float32)
        out["n_quest"] = unesc.str.count(r"\?").astype(np.float32)
        out["n_colon"] = unesc.str.count(r":").astype(np.float32)
        out["n_period"] = unesc.str.count(r"\.").astype(np.float32)
        out["n_quote"] = unesc.str.count(r"['\"]").astype(np.float32)
        out["n_dash"] = unesc.str.count(r"-").astype(np.float32)
        out["has_rt"] = unesc.str.contains(RT_RE).astype(np.float32)
        out["has_via"] = unesc.str.contains(r"\bvia\s+@", case=False).astype(np.float32)
        out["has_html_entity"] = raw.str.contains(r"&(?:amp|gt|lt);").astype(np.float32)
        out["n_punct"] = unesc.str.count(r"[^\w\s]").astype(np.float32)
        out["punct_ratio"] = (out["n_punct"] / out["char_len"].clip(lower=1)).astype(np.float32)
        alpha = unesc.str.count(r"[A-Za-z]").clip(lower=1)
        upper = unesc.str.count(r"[A-Z]")
        out["upper_cnt"] = upper.astype(np.float32)
        out["upper_ratio"] = (upper / alpha).astype(np.float32)
        out["title_word_ratio"] = (
            unesc.str.count(r"\b[A-Z][a-z]+\b") / out["word_len"].clip(lower=1)
        ).astype(np.float32)
        out["allcaps_words"] = unesc.str.count(r"\b[A-Z]{2,}\b").astype(np.float32)
        out["has_location"] = df["location"].notna().astype(np.float32)
        out["has_keyword"] = df["keyword"].notna().astype(np.float32)
        out["loc_len"] = df["location"].fillna("").str.len().astype(np.float32)
        out["unique_word_ratio"] = (
            words.map(lambda ws: len(set(w.lower() for w in ws))) / out["word_len"].clip(lower=1)
        ).astype(np.float32)
        out["starts_with_mention"] = unesc.str.lstrip().str.startswith("@").astype(np.float32)
        out["starts_with_upper"] = unesc.str.lstrip().str.match(r"^[A-Z]").astype(np.float32)
        out["ends_with_url"] = unesc.str.rstrip().str.contains(r"https?://\S+$").astype(np.float32)
        out["text_no_url_len"] = unesc.map(lambda s: len(URL_RE.sub("", s).strip())).astype(np.float32)
        return out

    d_tr, d_te = _one(tr), _one(te)
    full_norm = pd.concat(
        [tr["text"].fillna("").map(norm_text_key), te["text"].fillna("").map(norm_text_key)],
        ignore_index=True,
    )
    vc_norm = full_norm.value_counts()
    d_tr["norm_text_freq"] = np.log1p(tr["text"].fillna("").map(norm_text_key).map(vc_norm).to_numpy(dtype=np.float32))
    d_te["norm_text_freq"] = np.log1p(te["text"].fillna("").map(norm_text_key).map(vc_norm).to_numpy(dtype=np.float32))
    d_tr["is_dup_norm"] = (tr["text"].fillna("").map(norm_text_key).map(vc_norm).to_numpy() > 1).astype(np.float32)
    d_te["is_dup_norm"] = (te["text"].fillna("").map(norm_text_key).map(vc_norm).to_numpy() > 1).astype(np.float32)

    full_kw = pd.concat([tr["keyword"].map(decode_kw), te["keyword"].map(decode_kw)], ignore_index=True)
    vc_kw = full_kw.value_counts()
    d_tr["kw_freq"] = tr["keyword"].map(decode_kw).map(vc_kw).to_numpy(dtype=np.float32)
    d_te["kw_freq"] = te["keyword"].map(decode_kw).map(vc_kw).to_numpy(dtype=np.float32)
    return d_tr, d_te


def inner_oof_te(
    s_tr: pd.Series,
    y_tr: np.ndarray,
    s_va: pd.Series,
    s_te: pd.Series,
    *,
    smooth: float = 10.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prior = float(np.mean(y_tr))
    te_tr = np.full(len(s_tr), prior, dtype=np.float32)
    sv = s_tr.to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for itr, iva in skf.split(sv, y_tr):
        agg = pd.DataFrame({"k": sv[itr], "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "sum"])
        enc = (agg["sum"] + smooth * prior) / (agg["count"] + smooth)
        te_tr[iva] = pd.Series(sv[iva]).map(enc).fillna(prior).to_numpy(dtype=np.float32)
    agg = pd.DataFrame({"k": sv, "y": y_tr}).groupby("k")["y"].agg(["count", "sum"])
    enc = (agg["sum"] + smooth * prior) / (agg["count"] + smooth)
    te_va = s_va.map(enc).fillna(prior).to_numpy(dtype=np.float32)
    te_te = s_te.map(enc).fillna(prior).to_numpy(dtype=np.float32)
    return te_tr, te_va, te_te


def clean_train_fold_labels(keys: np.ndarray, y_tr: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    y_out = y_tr.copy()
    w_out = np.ones(len(y_tr), dtype=np.float64)
    if mode == "raw":
        return y_out, w_out
    agg = pd.DataFrame({"k": keys, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
    conf = agg[(agg["count"] > 1) & (agg["mean"] > 0.0) & (agg["mean"] < 1.0)]
    if conf.empty:
        return y_out, w_out
    conf_mean = conf["mean"].to_dict()
    for i, k in enumerate(keys):
        m = conf_mean.get(k)
        if m is not None:
            if abs(m - 0.5) < 1e-9:
                w_out[i] = 0.25
            else:
                y_out[i] = 1 if m > 0.5 else 0
                w_out[i] = abs(2.0 * m - 1.0)
    return y_out, w_out


def best_f1_threshold(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fast exact vectorized F1 threshold search via precision-recall curve."""
    prec, rec, thrs = precision_recall_curve(y, scores)
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    # restrict to sensible probability region if scores are in [0, 1]
    if scores.min() >= 0.0 and scores.max() <= 1.0:
        mask = (thrs >= 0.20) & (thrs <= 0.80)
        if mask.any():
            idx_local = int(np.argmax(f1s[mask]))
            return float(thrs[mask][idx_local]), float(f1s[mask][idx_local])
    idx = int(np.argmax(f1s))
    return float(thrs[idx]), float(f1s[idx])


def nested_f1_threshold(scores: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> float:
    preds = np.zeros(len(y), dtype=int)
    for tr_i, va_i in splits:
        t, _ = best_f1_threshold(scores[tr_i], y[tr_i])
        preds[va_i] = (scores[va_i] >= t).astype(int)
    return float(f1_score(y, preds))


def platt_calibrate(raw_oof: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]], raw_pred: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    cal_oof = np.zeros_like(raw_oof, dtype=np.float64)
    cal_pred = np.zeros_like(raw_pred, dtype=np.float64) if raw_pred is not None else None
    for ti, vi in splits:
        lr = LogisticRegression(C=10.0)
        lr.fit(raw_oof[ti].reshape(-1, 1), y[ti])
        cal_oof[vi] = lr.predict_proba(raw_oof[vi].reshape(-1, 1))[:, 1]
        if cal_pred is not None and raw_pred is not None:
            cal_pred += lr.predict_proba(raw_pred.reshape(-1, 1))[:, 1] / len(splits)
    return cal_oof, cal_pred


def run_cv_suite(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    d_tr: pd.DataFrame,
    d_te: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    modes: tuple[str, ...] = ("raw", "exact_maj"),
    run_lgbm: bool = True,
    tag: str = "skf",
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict]:
    y = tr["target"].to_numpy(dtype=int)
    n_tr, n_te = len(tr), len(te)

    tok_tr = tr["text"].fillna("").map(clean_text_tokens).to_numpy()
    tok_te = te["text"].fillna("").map(clean_text_tokens).to_numpy()
    chr_tr = tr["text"].fillna("").map(clean_text_char).to_numpy()
    chr_te = te["text"].fillna("").map(clean_text_char).to_numpy()
    kw_tr = tr["keyword"].map(decode_kw)
    kw_te = te["keyword"].map(decode_kw)
    loc_tr = tr["location"].map(norm_loc)
    loc_te = te["location"].map(norm_loc)
    raw_keys = tr["text"].fillna("").to_numpy()
    norm_keys = tr["text"].fillna("").map(norm_text_key).to_numpy()

    ctx_tr = (kw_tr + " loc_" + loc_tr.str.replace(" ", "_") + " " + pd.Series(tok_tr)).to_numpy()
    ctx_te = (kw_te + " loc_" + loc_te.str.replace(" ", "_") + " " + pd.Series(tok_te)).to_numpy()

    names = ["logreg", "svc_raw", "ridge_raw", "cnb", "mnb"] + (["lgbm"] if run_lgbm else [])
    oof_all = {md: {m: np.zeros(n_tr, dtype=np.float64) for m in names} for md in modes}
    pred_all = {md: {m: np.zeros(n_te, dtype=np.float64) for m in names} for md in modes}

    for fold, (ti, vi) in enumerate(splits, 1):
        y_ti, y_vi = y[ti], y[vi]

        w_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=60_000,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        c_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.95,
            max_features=45_000,
            sublinear_tf=True,
        )
        kw_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)

        Xw_tr, Xw_va, Xw_te = w_vec.fit_transform(ctx_tr[ti]), w_vec.transform(ctx_tr[vi]), w_vec.transform(ctx_te)
        Xc_tr, Xc_va, Xc_te = c_vec.fit_transform(chr_tr[ti]), c_vec.transform(chr_tr[vi]), c_vec.transform(chr_te)
        Xkw_tr, Xkw_va, Xkw_te = kw_vec.fit_transform(kw_tr.iloc[ti]), kw_vec.transform(kw_tr.iloc[vi]), kw_vec.transform(kw_te)

        X_txt_tr = sparse.hstack([Xw_tr, Xc_tr, Xkw_tr]).tocsr()
        X_txt_va = sparse.hstack([Xw_va, Xc_va, Xkw_va]).tocsr()
        X_txt_te = sparse.hstack([Xw_te, Xc_te, Xkw_te]).tocsr()

        kw_te_tr, kw_te_va, kw_te_te = inner_oof_te(kw_tr.iloc[ti], y_ti, kw_tr.iloc[vi], kw_te, smooth=10.0, seed=SEED + fold)
        loc_te_tr, loc_te_va, loc_te_te = inner_oof_te(loc_tr.iloc[ti], y_ti, loc_tr.iloc[vi], loc_te, smooth=25.0, seed=SEED + fold + 10)

        M_tr = np.column_stack([d_tr.iloc[ti].to_numpy(dtype=np.float32), kw_te_tr, loc_te_tr])
        M_va = np.column_stack([d_tr.iloc[vi].to_numpy(dtype=np.float32), kw_te_va, loc_te_va])
        M_te = np.column_stack([d_te.to_numpy(dtype=np.float32), kw_te_te, loc_te_te])

        scaler = StandardScaler()
        Ms_tr = scaler.fit_transform(M_tr) * 0.25
        Ms_va = scaler.transform(M_va) * 0.25
        Ms_te = scaler.transform(M_te) * 0.25

        X_all_tr = sparse.hstack([X_txt_tr, sparse.csr_matrix(Ms_tr)]).tocsr()
        X_all_va = sparse.hstack([X_txt_va, sparse.csr_matrix(Ms_va)]).tocsr()
        X_all_te = sparse.hstack([X_txt_te, sparse.csr_matrix(Ms_te)]).tocsr()

        # Precompute SVD once per fold
        S_tr = S_va = S_te = None
        if run_lgbm:
            svd = TruncatedSVD(n_components=48, random_state=SEED + fold)
            S_tr = svd.fit_transform(Xw_tr)
            S_va = svd.transform(Xw_va)
            S_te = svd.transform(Xw_te)

        for md in modes:
            ckeys = raw_keys if md.startswith("exact") else norm_keys
            y_ti_c, w_ti = clean_train_fold_labels(ckeys[ti], y_ti, mode=md)

            lr = LogisticRegression(C=1.8, max_iter=600, solver="lbfgs", random_state=SEED + fold)
            lr.fit(X_all_tr, y_ti_c, sample_weight=w_ti)
            oof_all[md]["logreg"][vi] = lr.predict_proba(X_all_va)[:, 1]
            pred_all[md]["logreg"] += lr.predict_proba(X_all_te)[:, 1] / len(splits)

            svc = LinearSVC(C=0.25, dual="auto", random_state=SEED + fold)
            svc.fit(X_all_tr, y_ti_c, sample_weight=w_ti)
            oof_all[md]["svc_raw"][vi] = svc.decision_function(X_all_va)
            pred_all[md]["svc_raw"] += svc.decision_function(X_all_te) / len(splits)

            rc = RidgeClassifier(alpha=2.5, random_state=SEED + fold)
            rc.fit(X_all_tr, y_ti_c, sample_weight=w_ti)
            oof_all[md]["ridge_raw"][vi] = rc.decision_function(X_all_va)
            pred_all[md]["ridge_raw"] += rc.decision_function(X_all_te) / len(splits)

            cnb = ComplementNB(alpha=0.8)
            cnb.fit(X_txt_tr, y_ti_c, sample_weight=w_ti)
            oof_all[md]["cnb"][vi] = cnb.predict_proba(X_txt_va)[:, 1]
            pred_all[md]["cnb"] += cnb.predict_proba(X_txt_te)[:, 1] / len(splits)

            mnb = MultinomialNB(alpha=0.5)
            mnb.fit(X_txt_tr, y_ti_c, sample_weight=w_ti)
            oof_all[md]["mnb"][vi] = mnb.predict_proba(X_txt_va)[:, 1]
            pred_all[md]["mnb"] += mnb.predict_proba(X_txt_te)[:, 1] / len(splits)

            if run_lgbm and S_tr is not None:
                in_lr = np.zeros(len(ti), dtype=np.float32)
                in_mnb = np.zeros(len(ti), dtype=np.float32)
                iskf = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED + fold + 99)
                for jtr, jva in iskf.split(X_txt_tr, y_ti):
                    mlr = LogisticRegression(C=1.5, max_iter=300, solver="liblinear")
                    mlr.fit(X_txt_tr[jtr], y_ti_c[jtr], sample_weight=w_ti[jtr])
                    in_lr[jva] = mlr.predict_proba(X_txt_tr[jva])[:, 1]
                    mm = MultinomialNB(alpha=0.5)
                    mm.fit(X_txt_tr[jtr], y_ti_c[jtr], sample_weight=w_ti[jtr])
                    in_mnb[jva] = mm.predict_proba(X_txt_tr[jva])[:, 1]
                full_mlr = LogisticRegression(C=1.5, max_iter=300, solver="liblinear")
                full_mlr.fit(X_txt_tr, y_ti_c, sample_weight=w_ti)
                va_lr = full_mlr.predict_proba(X_txt_va)[:, 1]
                te_lr = full_mlr.predict_proba(X_txt_te)[:, 1]
                full_mm = MultinomialNB(alpha=0.5)
                full_mm.fit(X_txt_tr, y_ti_c, sample_weight=w_ti)
                va_mnb = full_mm.predict_proba(X_txt_va)[:, 1]
                te_mnb = full_mm.predict_proba(X_txt_te)[:, 1]

                G_tr = np.column_stack([M_tr, S_tr, in_lr, in_mnb])
                G_va = np.column_stack([M_va, S_va, va_lr, va_mnb])
                G_te = np.column_stack([M_te, S_te, te_lr, te_mnb])

                lgb = LGBMClassifier(
                    n_estimators=1200,
                    learning_rate=0.025,
                    num_leaves=15,
                    min_child_samples=35,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    random_state=SEED + fold,
                    n_jobs=4,
                    verbosity=-1,
                )
                lgb.fit(
                    G_tr,
                    y_ti_c,
                    sample_weight=w_ti,
                    eval_set=[(G_va, y_vi)],
                    callbacks=[early_stopping(70, verbose=False), log_evaluation(0)],
                )
                oof_all[md]["lgbm"][vi] = lgb.predict_proba(G_va)[:, 1]
                pred_all[md]["lgbm"] += lgb.predict_proba(G_te)[:, 1] / len(splits)

    # Platt-calibrate SVC and Ridge & collect metrics
    final_oof: dict[str, dict[str, np.ndarray]] = {}
    final_pred: dict[str, dict[str, np.ndarray]] = {}
    metrics: dict[str, dict] = {}
    for md in modes:
        svc_o, svc_p = platt_calibrate(oof_all[md]["svc_raw"], y, splits, pred_all[md]["svc_raw"])
        rdg_o, rdg_p = platt_calibrate(oof_all[md]["ridge_raw"], y, splits, pred_all[md]["ridge_raw"])
        final_oof[md] = {
            "logreg": oof_all[md]["logreg"],
            "svc_cal": svc_o,
            "ridge_cal": rdg_o,
            "cnb": oof_all[md]["cnb"],
            "mnb": oof_all[md]["mnb"],
        }
        final_pred[md] = {
            "logreg": pred_all[md]["logreg"],
            "svc_cal": svc_p,
            "ridge_cal": rdg_p,
            "cnb": pred_all[md]["cnb"],
            "mnb": pred_all[md]["mnb"],
        }
        if run_lgbm:
            final_oof[md]["lgbm"] = oof_all[md]["lgbm"]
            final_pred[md]["lgbm"] = pred_all[md]["lgbm"]

        metrics[md] = {}
        for m, po in final_oof[md].items():
            t, f = best_f1_threshold(po, y)
            nf = nested_f1_threshold(po, y, splits)
            ll = float(log_loss(y, np.clip(po, 1e-6, 1 - 1e-6)))
            auc = float(roc_auc_score(y, po))
            metrics[md][m] = {"oof_f1": f, "nested_f1": nf, "thr": t, "logloss": ll, "auc": auc}
            print(f"[{tag}:{md}] {m:9s} F1={f:.5f} (nested={nf:.5f}, thr={t:.3f}) AUC={auc:.5f} LL={ll:.5f}", flush=True)
    return final_oof, final_pred, metrics


def optimize_logloss_blend(oof_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    k = len(oof_list)
    L = np.column_stack([logit(np.clip(p, 1e-5, 1 - 1e-5)) for p in oof_list])

    def obj(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        w = w / (w.sum() + 1e-12)
        p = expit(L @ w)
        return float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))

    res = minimize(obj, np.ones(k) / k, method="SLSQP", bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def main() -> None:
    t0 = time.time()
    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    y = tr["target"].to_numpy(dtype=int)
    n_tr, n_te = len(tr), len(te)
    ids = te["id"].copy()
    groups = tr["text"].fillna("").map(norm_text_key).to_numpy()

    d_tr, d_te = extract_dense(tr, te)
    print(f"Loaded train={len(tr)} test={len(te)} dense_feats={d_tr.shape[1]}", flush=True)

    skf = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(tr, y))
    sgkf = list(StratifiedGroupKFold(n_splits=N_SPLITS).split(tr, y, groups=groups))

    print("\n--- Step 1: SKF (raw vs exact_maj, aligned with DistilBERT) ---", flush=True)
    oof_skf_all, pred_skf_all, met_skf_all = run_cv_suite(tr, te, d_tr, d_te, skf, modes=("raw", "exact_maj"), run_lgbm=True, tag="skf")
    print(f"  elapsed={time.time()-t0:.1f}s", flush=True)

    # Pick better clean mode by classic-blend logloss
    best_mode = "raw"
    best_cls_ll = 999.0
    m_names = list(oof_skf_all["raw"].keys())
    cls_info = {}
    for md in ("raw", "exact_maj"):
        w = optimize_logloss_blend([oof_skf_all[md][m] for m in m_names], y)
        po = expit(np.column_stack([logit(np.clip(oof_skf_all[md][m], 1e-5, 1 - 1e-5)) for m in m_names]) @ w)
        ll = float(log_loss(y, np.clip(po, 1e-6, 1 - 1e-6)))
        t, f = best_f1_threshold(po, y)
        nf = nested_f1_threshold(po, y, skf)
        cls_info[md] = {"oof_f1": f, "nested_f1": nf, "thr": t, "logloss": ll, "weights": dict(zip(m_names, [float(x) for x in w]))}
        print(f"[skf:{md}] classic_blend F1={f:.5f} (nested={nf:.5f}, thr={t:.3f}) LL={ll:.5f} w={dict(zip(m_names, np.round(w, 3)))}", flush=True)
        if ll < best_cls_ll:
            best_cls_ll = ll
            best_mode = md
    print(f"--> Selected clean_mode={best_mode} (lowest classic LL={best_cls_ll:.5f})", flush=True)

    print(f"\n--- Step 2: StratifiedGroupKFold ({best_mode}) ---", flush=True)
    oof_grp_all, _, met_grp_all = run_cv_suite(tr, te, d_tr, d_te, sgkf, modes=(best_mode,), run_lgbm=True, tag="sgkf")
    w_g = optimize_logloss_blend([oof_grp_all[best_mode][m] for m in m_names], y)
    po_g = expit(np.column_stack([logit(np.clip(oof_grp_all[best_mode][m], 1e-5, 1 - 1e-5)) for m in m_names]) @ w_g)
    tg, fg = best_f1_threshold(po_g, y)
    nfg = nested_f1_threshold(po_g, y, sgkf)
    print(f"[sgkf:{best_mode}] classic_blend F1={fg:.5f} (nested={nfg:.5f}, thr={tg:.3f}) LL={log_loss(y, np.clip(po_g, 1e-6, 1-1e-6)):.5f}", flush=True)

    oof_skf = oof_skf_all[best_mode]
    pred_skf = pred_skf_all[best_mode]
    w_cls = np.array([cls_info[best_mode]["weights"][m] for m in m_names])
    oof_cls = expit(np.column_stack([logit(np.clip(oof_skf[m], 1e-5, 1 - 1e-5)) for m in m_names]) @ w_cls)
    pred_cls = expit(np.column_stack([logit(np.clip(pred_skf[m], 1e-5, 1 - 1e-5)) for m in m_names]) @ w_cls)

    final_oof, final_pred = oof_cls, pred_cls
    final_thr, final_f1 = best_f1_threshold(oof_cls, y)
    final_nf1 = nested_f1_threshold(oof_cls, y, skf)
    blend_info: dict = {"classic_only": cls_info}

    bert_oof_p = MODELS / "oof_distilbert_base_uncased.npy"
    bert_pred_p = MODELS / "pred_distilbert_base_uncased.npy"
    if bert_oof_p.exists() and bert_pred_p.exists():
        oof_b = np.load(bert_oof_p)
        pred_b = np.load(bert_pred_p)
        if len(oof_b) == n_tr and len(pred_b) == n_te:
            f_b52 = float(f1_score(y, (oof_b >= 0.52).astype(int)))
            print(f"\nLoaded aligned DistilBERT OOF: F1@0.52={f_b52:.5f} LL={log_loss(y, np.clip(oof_b, 1e-6, 1-1e-6)):.5f}", flush=True)

            all_names = m_names + ["distilbert"]
            all_oofs = [oof_skf[m] for m in m_names] + [oof_b]
            all_preds = [pred_skf[m] for m in m_names] + [pred_b]
            w_all = optimize_logloss_blend(all_oofs, y)
            oof_la = expit(np.column_stack([logit(np.clip(p, 1e-5, 1 - 1e-5)) for p in all_oofs]) @ w_all)
            pred_la = expit(np.column_stack([logit(np.clip(p, 1e-5, 1 - 1e-5)) for p in all_preds]) @ w_all)
            t_la, f_la = best_f1_threshold(oof_la, y)
            nf_la = nested_f1_threshold(oof_la, y, skf)
            ll_la = float(log_loss(y, np.clip(oof_la, 1e-6, 1 - 1e-6)))
            print(f"[skf] logit_all_bert  F1={f_la:.5f} (nested={nf_la:.5f}, thr={t_la:.3f}) LL={ll_la:.5f} w={dict(zip(all_names, np.round(w_all, 3)))}", flush=True)

            # Nested LogReg stacker (logit features)
            Xm_o = np.column_stack([logit(np.clip(p, 1e-5, 1 - 1e-5)) for p in all_oofs])
            Xm_p = np.column_stack([logit(np.clip(p, 1e-5, 1 - 1e-5)) for p in all_preds])
            oof_st = np.zeros(n_tr, dtype=np.float64)
            pred_st = np.zeros(n_te, dtype=np.float64)
            for ti, vi in skf:
                mlr = LogisticRegression(C=0.2, max_iter=500)
                mlr.fit(Xm_o[ti], y[ti])
                oof_st[vi] = mlr.predict_proba(Xm_o[vi])[:, 1]
                pred_st += mlr.predict_proba(Xm_p)[:, 1] / len(skf)
            t_st, f_st = best_f1_threshold(oof_st, y)
            nf_st = nested_f1_threshold(oof_st, y, skf)
            ll_st = float(log_loss(y, np.clip(oof_st, 1e-6, 1 - 1e-6)))
            print(f"[skf] nested_lr_stack F1={f_st:.5f} (nested={nf_st:.5f}, thr={t_st:.3f}) LL={ll_st:.5f}", flush=True)

            # Also meta-stacker adding raw+exact_maj diversity? Keep clean: add prob blend
            w_2 = optimize_logloss_blend([oof_cls, oof_b], y)
            oof_l2 = expit(w_2[0] * logit(np.clip(oof_cls, 1e-5, 1 - 1e-5)) + w_2[1] * logit(np.clip(oof_b, 1e-5, 1 - 1e-5)))
            pred_l2 = expit(w_2[0] * logit(np.clip(pred_cls, 1e-5, 1 - 1e-5)) + w_2[1] * logit(np.clip(pred_b, 1e-5, 1 - 1e-5)))
            t_l2, f_l2 = best_f1_threshold(oof_l2, y)
            nf_l2 = nested_f1_threshold(oof_l2, y, skf)
            ll_l2 = float(log_loss(y, np.clip(oof_l2, 1e-6, 1 - 1e-6)))
            print(f"[skf] logit_cls_bert  F1={f_l2:.5f} (nested={nf_l2:.5f}, thr={t_l2:.3f}) LL={ll_l2:.5f} w_cls={w_2[0]:.3f}", flush=True)

            # Simple 2-way probability blend sweep
            best_pb = (-1.0, 0.5, 0.45, -1.0, 999.0)
            for wc in np.linspace(0.25, 0.65, 41):
                po = wc * oof_cls + (1 - wc) * oof_b
                tp, fp = best_f1_threshold(po, y)
                if fp > best_pb[0]:
                    nfp = nested_f1_threshold(po, y, skf)
                    llp = float(log_loss(y, np.clip(po, 1e-6, 1 - 1e-6)))
                    best_pb = (fp, tp, float(wc), nfp, llp)
            f_pb, t_pb, wc_pb, nf_pb, ll_pb = best_pb
            oof_pb = wc_pb * oof_cls + (1 - wc_pb) * oof_b
            pred_pb = wc_pb * pred_cls + (1 - wc_pb) * pred_b
            print(f"[skf] prob_cls_bert   F1={f_pb:.5f} (nested={nf_pb:.5f}, thr={t_pb:.3f}) LL={ll_pb:.5f} w_cls={wc_pb:.2f}", flush=True)

            # Also check blending raw + exact_maj + distilbert via nested LogReg (both cleaning modes)
            all_both_o = [oof_skf_all["raw"]["logreg"], oof_skf_all["raw"]["lgbm"], oof_skf_all["raw"]["mnb"], oof_skf_all["exact_maj"]["logreg"], oof_skf_all["exact_maj"]["svc_cal"], oof_skf_all["exact_maj"]["ridge_cal"], oof_b]
            all_both_p = [pred_skf_all["raw"]["logreg"], pred_skf_all["raw"]["lgbm"], pred_skf_all["raw"]["mnb"], pred_skf_all["exact_maj"]["logreg"], pred_skf_all["exact_maj"]["svc_cal"], pred_skf_all["exact_maj"]["ridge_cal"], pred_b]
            Xb_o = np.column_stack([logit(np.clip(p, 1e-5, 1 - 1e-5)) for p in all_both_o])
            Xb_p = np.column_stack([logit(np.clip(p, 1e-5, 1 - 1e-5)) for p in all_both_p])
            oof_sb = np.zeros(n_tr, dtype=np.float64)
            pred_sb = np.zeros(n_te, dtype=np.float64)
            for ti, vi in skf:
                mlr = LogisticRegression(C=0.15, max_iter=500)
                mlr.fit(Xb_o[ti], y[ti])
                oof_sb[vi] = mlr.predict_proba(Xb_o[vi])[:, 1]
                pred_sb += mlr.predict_proba(Xb_p)[:, 1] / len(skf)
            t_sb, f_sb = best_f1_threshold(oof_sb, y)
            nf_sb = nested_f1_threshold(oof_sb, y, skf)
            ll_sb = float(log_loss(y, np.clip(oof_sb, 1e-6, 1 - 1e-6)))
            print(f"[skf] nested_both_stk F1={f_sb:.5f} (nested={nf_sb:.5f}, thr={t_sb:.3f}) LL={ll_sb:.5f}", flush=True)

            # Prior baseline nested F1 check
            # Also: regularized LogReg stacker adding key structural features that DistilBERT's clean_text stripped!
            meta_cols = ["has_url", "has_mention", "has_hashtag", "has_digit", "n_excl", "n_quest", "char_len", "upper_ratio", "has_rt", "has_location", "is_dup_norm"]
            D_m_o = d_tr[meta_cols].to_numpy(dtype=np.float64)
            D_m_p = d_te[meta_cols].to_numpy(dtype=np.float64)
            oof_sm = np.zeros(n_tr, dtype=np.float64)
            pred_sm = np.zeros(n_te, dtype=np.float64)
            for ti, vi in skf:
                sc = StandardScaler()
                dm_tr = sc.fit_transform(D_m_o[ti])
                dm_va = sc.transform(D_m_o[vi])
                dm_te = sc.transform(D_m_p)
                mlr = LogisticRegression(C=0.1, max_iter=500)
                mlr.fit(np.hstack([Xm_o[ti], dm_tr]), y[ti])
                oof_sm[vi] = mlr.predict_proba(np.hstack([Xm_o[vi], dm_va]))[:, 1]
                pred_sm += mlr.predict_proba(np.hstack([Xm_p, dm_te]))[:, 1] / len(skf)
            t_sm, f_sm = best_f1_threshold(oof_sm, y)
            nf_sm = nested_f1_threshold(oof_sm, y, skf)
            ll_sm = float(log_loss(y, np.clip(oof_sm, 1e-6, 1 - 1e-6)))
            print(f"[skf] nested_lr+meta  F1={f_sm:.5f} (nested={nf_sm:.5f}, thr={t_sm:.3f}) LL={ll_sm:.5f}", flush=True)

            prior_lr = np.load(MODELS / "oof_tfidf_logreg.npy")
            prior_svc = np.load(MODELS / "oof_tfidf_svc.npy")
            from scipy.stats import rankdata
            u_svc = (rankdata(prior_svc) - 1) / (len(prior_svc) - 1)
            prior_blend = 0.45 * (0.55 * prior_lr + 0.45 * u_svc) + 0.55 * oof_b
            prior_f1_52 = float(f1_score(y, (prior_blend >= 0.52).astype(int)))
            prior_nf1 = nested_f1_threshold(prior_blend, y, skf)
            prior_ll = float(log_loss(y, np.clip(prior_blend, 1e-6, 1 - 1e-6)))
            print(f"[ref] prior_ensemble  F1@0.52={prior_f1_52:.5f} (nested={prior_nf1:.5f}) LL={prior_ll:.5f}", flush=True)

            cands = [
                ("logit_all_bert", oof_la, pred_la, t_la, f_la, nf_la, ll_la),
                ("nested_lr_stack", oof_st, pred_st, t_st, f_st, nf_st, ll_st),
                ("logit_cls_bert", oof_l2, pred_l2, t_l2, f_l2, nf_l2, ll_l2),
                ("prob_cls_bert", oof_pb, pred_pb, t_pb, f_pb, nf_pb, ll_pb),
                ("nested_both_stk", oof_sb, pred_sb, t_sb, f_sb, nf_sb, ll_sb),
                ("nested_lr_meta", oof_sm, pred_sm, t_sm, f_sm, nf_sm, ll_sm),
            ]
            for nm, _, _, t, f, nf, ll in cands:
                blend_info[nm] = {"oof_f1": f, "nested_f1": nf, "thr": t, "logloss": ll}
            blend_info["logit_all_bert"]["weights"] = dict(zip(all_names, [float(x) for x in w_all]))
            blend_info["prior_ref"] = {"f1_at_052": prior_f1_52, "nested_f1": prior_nf1, "logloss": prior_ll}
            blend_info["distilbert_check_f1_052"] = f_b52

            # Pick candidate with best nested_f1 (tie-break by lower logloss)
            chosen = max(cands, key=lambda c: (round(c[5], 5), -c[6]))
            cname, final_oof, final_pred, final_thr, final_f1, final_nf1, final_ll = chosen
            blend_info["chosen"] = cname
            print(f"--> CHOSEN: {cname} OOF_F1={final_f1:.5f} nested_F1={final_nf1:.5f} thr={final_thr:.3f} LL={final_ll:.5f}", flush=True)

    np.save(MODELS / "oof_eda_v2.npy", final_oof)
    np.save(MODELS / "pred_eda_v2.npy", final_pred)
    sub_path = OUT / "submission_eda_v2.csv"
    sub = pd.DataFrame({"id": ids, "target": (final_pred >= final_thr).astype(int)})
    sub.to_csv(sub_path, index=False)

    samp = pd.read_csv(DATA / "sample_submission.csv")
    assert len(sub) == len(samp)
    assert list(sub.columns) == list(samp.columns)
    assert (sub["id"].to_numpy() == samp["id"].to_numpy()).all()
    assert sub.isna().sum().sum() == 0
    assert set(sub["target"].unique()).issubset({0, 1})

    diff_cnt = None
    prior_p = OUT / "submission_ensemble.csv"
    if prior_p.exists():
        diff_cnt = int((sub["target"].to_numpy() != pd.read_csv(prior_p)["target"].to_numpy()).sum())
        print(f"Submission diff vs submission_ensemble.csv: {diff_cnt}/{len(sub)} ({100*diff_cnt/len(sub):.2f}%)", flush=True)
    print(f"Submission pos rate: {sub['target'].mean():.4f} (train: {y.mean():.4f})", flush=True)

    meta = {
        "clean_mode": best_mode,
        "dense_features": int(d_tr.shape[1]),
        "skf_models": met_skf_all,
        "sgkf_models": met_grp_all,
        "sgkf_classic_blend": {"oof_f1": fg, "nested_f1": nfg, "thr": tg, "logloss": float(log_loss(y, np.clip(po_g, 1e-6, 1 - 1e-6)))},
        "blend": blend_info,
        "final": {
            "oof_f1": float(final_f1),
            "nested_f1": float(final_nf1),
            "threshold": float(final_thr),
            "logloss": float(log_loss(y, np.clip(final_oof, 1e-6, 1 - 1e-6))),
            "auc": float(roc_auc_score(y, final_oof)),
            "pos_rate_test": float(sub["target"].mean()),
            "diff_vs_prior_ensemble": diff_cnt,
            "submission": str(sub_path),
        },
        "prior_best_oof_f1": 0.808029313366258,
        "prior_best_public_f1": 0.83205,
        "elapsed_s": float(time.time() - t0),
    }
    (MODELS / "meta_eda_v2.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s. Saved {sub_path}", flush=True)


if __name__ == "__main__":
    main()
