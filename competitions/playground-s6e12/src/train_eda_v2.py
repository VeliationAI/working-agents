"""EDA-driven feature engineering & diverse multi-family training for Playground S6E12.

Exact CV match with train_lgb.py / train_xgb.py:
  StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

All target encodings are strictly leak-free:
  - For outer training rows, inner 5-fold OOF smoothed target encoding is computed.
  - For outer validation & test rows, full outer training fold mapping is applied.
  - Original-2026 lookup uses only the independent 5,000-row external dataset (0 row overlap).
  - Frequency encodings & feature-only group aggregations use train+test features (adv val AUC=0.49946).

Models saved to models/oof_<tag>.npy, models/pred_<tag>.npy, models/meta_eda_v2.json.
Final blend written to submissions/submission_eda_v2.csv.
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from scipy.optimize import minimize
from scipy.sparse import hstack
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = ROOT / "submissions"

N_SPLITS = 5
SEED = 42
THREADS = 16

CAT_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]

# Top 2-way interaction pairs derived from EDA (high uplift / top univariate interactions)
EDA_PAIRS: list[tuple[str, str]] = [
    ("engagement_score", "performance_rating"),
    ("burnout_score", "performance_rating"),
    ("burnout_score", "overtime_int"),
    ("burnout_score", "work_mode"),
    ("work_life_balance_score", "work_mode"),
    ("manager_support_score", "performance_rating"),
    ("work_mode", "commute_minutes"),
    ("overtime_int", "work_mode"),
    ("engagement_score", "work_mode"),
    ("engage_half", "burnout_half"),
    ("department", "job_role"),
    ("job_level", "stock_option_level"),
    ("salary_hike_int", "performance_rating"),
    ("ysp_int", "performance_rating"),
    ("work_mode", "commute_le12"),
    ("engagement_score", "manager_support_score"),
    ("burnout_score", "work_life_balance_score"),
    ("engagement_score", "salary_hike_int"),
]

BOUNDARY_FLAGS: list[tuple[str, str, float]] = [
    ("burnout_is_1", "burnout_score", 1.0),
    ("mgr_support_is_10", "manager_support_score", 10.0),
    ("ai_risk_is_1", "perceived_ai_job_risk", 1.0),
    ("review_is_10", "last_review_score", 10.0),
    ("yac_is_0", "years_at_company", 0.0),
    ("twy_is_1", "total_working_years", 1.0),
    ("ysp_is_0", "years_since_promotion", 0.0),
    ("ot_is_0", "overtime_hours_per_week", 0.0),
]


def _rank(a: np.ndarray) -> np.ndarray:
    return rankdata(a, method="average") / len(a)


def _to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def _load_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame | None, np.ndarray | None]:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y = (train["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int32)
    orig_path = DATA / "original_2026" / "employee_attrition_hr_2026.csv"
    orig, yo = None, None
    if orig_path.exists():
        orig = pd.read_csv(orig_path)
        yo = (orig["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int32)
        orig = orig.drop(columns=["attrition", "employee_id"], errors="ignore")
    train = train.drop(columns=["attrition"])
    return train, test, y, orig, yo


def _canon_str(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype(str)
    if pd.api.types.is_float_dtype(s):
        return pd.Series(np.round(s.to_numpy(dtype=np.float64), 4), index=s.index).astype(str)
    return s.astype(str)


def build_base_and_static_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    orig: pd.DataFrame | None,
    yo: np.ndarray | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray, int]], list[str]]:
    """Build leak-free static features + factorized token codes for fold-internal TE."""
    n_tr = len(train)
    raw_cols = [c for c in test.columns if c != "id"]
    num_raw = [c for c in raw_cols if c not in CAT_COLS]

    full = pd.concat([train[raw_cols], test[raw_cols]], ignore_index=True).copy()
    for c in CAT_COLS:
        full[c] = full[c].astype(str)

    # 1. Helper discretized columns for pairs (not necessarily kept as raw floats)
    helpers = pd.DataFrame(index=full.index)
    helpers["overtime_int"] = np.round(full["overtime_hours_per_week"]).astype(np.int32)
    helpers["salary_hike_int"] = np.round(full["salary_hike_pct"]).astype(np.int32)
    helpers["ysp_int"] = np.round(full["years_since_promotion"]).astype(np.int32)
    helpers["engage_half"] = (np.round(full["engagement_score"] * 2) / 2.0).astype(np.float32)
    helpers["burnout_half"] = (np.round(full["burnout_score"] * 2) / 2.0).astype(np.float32)
    helpers["commute_le12"] = (full["commute_minutes"] <= 12).astype(np.int8)

    feats: dict[str, np.ndarray] = {}

    # 2. Raw numerics
    for c in num_raw:
        feats[c] = full[c].to_numpy(dtype=np.float32)

    # 3. Bimodal commute & synthetic-impossible anomaly flags
    feats["commute_le12"] = helpers["commute_le12"].to_numpy(dtype=np.float32)
    feats["remote_long_commute"] = (
        (full["work_mode"] == "Remote") & (full["commute_minutes"] > 12)
    ).to_numpy(dtype=np.float32)
    feats["nonremote_short_commute"] = (
        (full["work_mode"] != "Remote") & (full["commute_minutes"] <= 12)
    ).to_numpy(dtype=np.float32)
    feats["yac_gt_twy"] = (full["years_at_company"] > full["total_working_years"]).to_numpy(dtype=np.float32)
    feats["ysp_gt_yac"] = (full["years_since_promotion"] > full["years_at_company"]).to_numpy(dtype=np.float32)
    feats["twy_gt_age18"] = (full["total_working_years"] > (full["age"] - 18.0)).to_numpy(dtype=np.float32)

    # 4. Boundary-clipping spike flags (from EDA Plot 1)
    for fname, col, val in BOUNDARY_FLAGS:
        feats[fname] = (np.abs(full[col].to_numpy(dtype=np.float64) - val) < 1e-6).astype(np.float32)

    # 5. Monthly income rounding & log transform
    mi = full["monthly_income"].to_numpy(dtype=np.float64)
    feats["log1p_mi"] = np.log1p(mi).astype(np.float32)
    feats["mi_mod10"] = (mi % 10).astype(np.float32)
    feats["mi_mod100"] = (mi % 100).astype(np.float32)
    feats["mi_is_round10"] = (mi % 10 == 0).astype(np.float32)
    feats["mi_is_round100"] = (mi % 100 == 0).astype(np.float32)
    feats["mi_bin100"] = np.floor(mi / 100.0).astype(np.float32)

    # 6. Domain ratios & composite stress indices (from EDA correlation clusters)
    eng = full["engagement_score"].to_numpy(dtype=np.float32)
    burn = full["burnout_score"].to_numpy(dtype=np.float32)
    mgr = full["manager_support_score"].to_numpy(dtype=np.float32)
    wlb = full["work_life_balance_score"].to_numpy(dtype=np.float32)
    ot = full["overtime_hours_per_week"].to_numpy(dtype=np.float32)
    yac = full["years_at_company"].to_numpy(dtype=np.float32)
    twy = full["total_working_years"].to_numpy(dtype=np.float32)
    ysp = full["years_since_promotion"].to_numpy(dtype=np.float32)
    age = full["age"].to_numpy(dtype=np.float32)
    lvl = full["job_level"].to_numpy(dtype=np.float32)
    hike = full["salary_hike_pct"].to_numpy(dtype=np.float32)
    rev = full["last_review_score"].to_numpy(dtype=np.float32)
    npc = full["num_prior_companies"].to_numpy(dtype=np.float32)
    comm = full["commute_minutes"].to_numpy(dtype=np.float32)
    perf = full["performance_rating"].to_numpy(dtype=np.float32)

    feats["burn_minus_eng"] = burn - eng
    feats["burn_plus_eng"] = burn + eng
    feats["burn_div_eng"] = burn / (eng + 0.5)
    feats["stress_index"] = burn - eng - 0.5 * mgr - 0.5 * wlb
    feats["support_x_eng"] = mgr * eng
    feats["ot_x_burn"] = ot * burn
    feats["ot_div_wlb"] = ot / (wlb + 0.5)
    feats["ot_x_comm"] = ot * comm
    feats["weekly_extra_hrs"] = ot + (comm / 60.0) * np.where(full["work_mode"] == "Remote", 0.0, 5.0).astype(np.float32)
    feats["tenure_ratio"] = yac / (twy + 0.5)
    feats["promo_gap_ratio"] = ysp / (yac + 0.5)
    feats["promo_gap_diff"] = yac - ysp
    feats["prior_exp"] = twy - yac
    feats["career_ratio"] = twy / (age - 17.0)
    feats["start_age"] = age - twy
    feats["mi_per_level"] = mi.astype(np.float32) / lvl
    feats["mi_per_twy"] = mi.astype(np.float32) / (twy + 1.0)
    feats["mi_per_age"] = mi.astype(np.float32) / age
    feats["hike_div_rev"] = hike / (rev + 0.5)
    feats["hike_div_perf"] = hike / perf
    feats["hike_x_perf"] = hike * perf
    feats["stability"] = yac / (npc + 1.0)
    feats["eng_x_perf"] = eng * perf
    feats["burn_x_perf"] = burn * perf
    feats["ysp_x_hike"] = ysp * hike
    feats["score_mean5"] = (eng + (11.0 - burn) + mgr + wlb + (11.0 - full["perceived_ai_job_risk"].to_numpy(dtype=np.float32))) / 5.0

    # Fractional parts of key discrete floats (detect exact-integer rounding spikes)
    for c in ("overtime_hours_per_week", "salary_hike_pct", "years_at_company", "total_working_years", "years_since_promotion"):
        v = full[c].to_numpy(dtype=np.float64)
        feats[f"{c}_is_int"] = (np.abs(v - np.round(v)) < 1e-6).astype(np.float32)

    # 7. Full (train+test) frequency encoding for all 27 raw columns (log1p count)
    # Also prepare factorized codes for strictly fold-internal OOF target encoding
    token_codes: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for c in raw_cols:
        s = _canon_str(full[c])
        vc = s.value_counts()
        feats[f"freq_{c}"] = np.log1p(s.map(vc).to_numpy(dtype=np.float32))
        codes, uniq = pd.factorize(s, sort=False)
        codes = codes.astype(np.int32)
        token_codes[c] = (codes[:n_tr], codes[n_tr:], len(uniq))

    # Also add mi_bin100 frequency & token code
    s_mb = pd.Series(feats["mi_bin100"].astype(np.int32).astype(str))
    vc_mb = s_mb.value_counts()
    feats["freq_mi_bin100"] = np.log1p(s_mb.map(vc_mb).to_numpy(dtype=np.float32))
    c_mb, u_mb = pd.factorize(s_mb, sort=False)
    token_codes["mi_bin100"] = (c_mb[:n_tr].astype(np.int32), c_mb[n_tr:].astype(np.int32), len(u_mb))

    # 8. Original-2026 exact-value target encoding (100% leak-free: independent 5k dataset)
    if orig is not None and yo is not None:
        og_mean = float(yo.mean())
        for c in raw_cols:
            if c not in orig.columns:
                continue
            s_full = _canon_str(full[c])
            s_orig = _canon_str(orig[c])
            oc = s_orig.value_counts()
            os_ = pd.Series(yo, index=s_orig).groupby(level=0).sum()
            smooth = 15.0 if c != "monthly_income" else 30.0
            ote = (os_ + smooth * og_mean) / (oc + smooth)
            cnt_arr = s_full.map(oc).fillna(0.0).to_numpy(dtype=np.float32)
            feats[f"orig_cnt_{c}"] = np.log1p(cnt_arr)
            feats[f"orig_te_{c}"] = s_full.map(ote).fillna(og_mean).to_numpy(dtype=np.float32)
        # Synthetic novelty flag for monthly_income (1.82% absent in orig)
        s_mi_f = _canon_str(full["monthly_income"])
        s_mi_o = set(_canon_str(orig["monthly_income"]).unique())
        feats["mi_not_in_orig"] = (~s_mi_f.isin(s_mi_o)).to_numpy(dtype=np.float32)

    # 9. Feature-only group aggregations (mean & diff from group mean)
    grp_specs = [
        ("job_role", ["monthly_income", "burnout_score", "engagement_score", "overtime_hours_per_week"]),
        ("department", ["monthly_income", "burnout_score", "engagement_score"]),
        ("job_level", ["monthly_income", "age", "total_working_years", "burnout_score"]),
        ("work_mode", ["commute_minutes", "burnout_score", "engagement_score", "overtime_hours_per_week"]),
        ("performance_rating", ["salary_hike_pct", "engagement_score", "burnout_score", "last_review_score"]),
    ]
    for gcol, tcols in grp_specs:
        gb = full.groupby(gcol, sort=False)
        for tcol in tcols:
            gm = gb[tcol].transform("mean").to_numpy(dtype=np.float32)
            tv = full[tcol].to_numpy(dtype=np.float32)
            feats[f"{tcol}_diff_{gcol}"] = tv - gm

    # 10. 2-way EDA pair token codes + frequency encoding
    for a, b in EDA_PAIRS:
        sa = _canon_str(helpers[a] if a in helpers.columns else full[a])
        sb = _canon_str(helpers[b] if b in helpers.columns else full[b])
        pair_s = sa + "__" + sb
        pname = f"pair_{a}_x_{b}"
        vc = pair_s.value_counts()
        feats[f"freq_{pname}"] = np.log1p(pair_s.map(vc).to_numpy(dtype=np.float32))
        codes, uniq = pd.factorize(pair_s, sort=False)
        token_codes[pname] = (codes[:n_tr].astype(np.int32), codes[n_tr:].astype(np.int32), len(uniq))

    # Assemble DataFrame
    X_full = pd.DataFrame(feats)
    # Add native categorical columns for GBDTs
    for c in CAT_COLS:
        X_full[f"cat_{c}"] = pd.Categorical(full[c])

    cat_names = [f"cat_{c}" for c in CAT_COLS]
    X_tr = X_full.iloc[:n_tr].reset_index(drop=True)
    X_te = X_full.iloc[n_tr:].reset_index(drop=True)
    return X_tr, X_te, token_codes, cat_names


def add_fold_nested_te(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y: np.ndarray,
    token_codes: dict[str, tuple[np.ndarray, np.ndarray, int]],
    inner_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute strictly leak-free nested OOF smoothed TE for (tr, va, te)."""
    y_tr = y[tr_idx]
    gmean = float(y_tr.mean())
    n_tr_f = len(tr_idx)
    n_va_f = len(va_idx)
    first_key = next(iter(token_codes))
    n_te = len(token_codes[first_key][1])

    iskf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    in_folds = list(iskf.split(np.zeros(n_tr_f), y_tr))

    keys = list(token_codes.keys())
    te_tr = np.empty((n_tr_f, len(keys)), dtype=np.float32)
    te_va = np.empty((n_va_f, len(keys)), dtype=np.float32)
    te_te = np.empty((n_te, len(keys)), dtype=np.float32)
    col_names = []

    for j, k in enumerate(keys):
        c_all_tr, c_all_te, n_u = token_codes[k]
        ctr = c_all_tr[tr_idx]
        cva = c_all_tr[va_idx]
        if k.startswith("pair_"):
            smooth = 40.0
        elif k == "monthly_income":
            smooth = 60.0
        else:
            smooth = 20.0

        # Inner OOF for training fold
        oof_in = np.empty(n_tr_f, dtype=np.float32)
        for itr, iva in in_folds:
            cnt = np.bincount(ctr[itr], minlength=n_u).astype(np.float64)
            sm = np.bincount(ctr[itr], weights=y_tr[itr], minlength=n_u).astype(np.float64)
            enc = (sm + smooth * gmean) / (cnt + smooth)
            oof_in[iva] = enc[ctr[iva]].astype(np.float32)
        te_tr[:, j] = oof_in

        # Full outer training fold for val & test
        cnt_f = np.bincount(ctr, minlength=n_u).astype(np.float64)
        sm_f = np.bincount(ctr, weights=y_tr, minlength=n_u).astype(np.float64)
        enc_f = ((sm_f + smooth * gmean) / (cnt_f + smooth)).astype(np.float32)
        te_va[:, j] = enc_f[cva]
        te_te[:, j] = enc_f[c_all_te]
        col_names.append(f"te_{k}")

    return te_tr, te_va, te_te, col_names


def precompute_te_and_frames(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y: np.ndarray,
    token_codes: dict[str, tuple[np.ndarray, np.ndarray, int]],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[str]]:
    """Compute nested TE once per outer fold and reuse across LGB/XGB/CatBoost."""
    t0 = time.time()
    out = []
    col_names: list[str] = []
    for fi, (tr_i, va_i) in enumerate(folds):
        a, b, c, col_names = add_fold_nested_te(tr_i, va_i, y, token_codes, inner_splits=5, seed=SEED + fi)
        out.append((a, b, c))
    print(f"Precomputed {len(col_names)} nested-OOF TE cols across {len(folds)} folds in {time.time()-t0:.1f}s", flush=True)
    return out, col_names


def _make_fold_df(
    X_base: pd.DataFrame,
    idx: np.ndarray | None,
    te_arr: np.ndarray,
    te_cols: list[str],
    cat_names: list[str],
) -> pd.DataFrame:
    part = X_base if idx is None else X_base.iloc[idx].reset_index(drop=True)
    te_df = pd.DataFrame(te_arr, columns=te_cols)
    df = pd.concat([part, te_df], axis=1)
    for c in cat_names:
        if not isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype("category")
    return df


def _try_load_cached(tag: str, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    op, pp = MODELS / f"oof_{tag}.npy", MODELS / f"pred_{tag}.npy"
    if op.exists() and pp.exists():
        oof = np.load(op)
        pred = np.load(pp)
        if len(oof) == len(y) and np.isfinite(oof).all() and np.isfinite(pred).all():
            auc = float(roc_auc_score(y, oof))
            print(f"==> [{tag}] LOADED CACHED OOF AUC = {auc:.5f}", flush=True)
            return oof, pred, auc
    return None


def run_lgb_model(
    tag: str,
    params: dict,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    te_pack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None,
    te_cols: list[str],
    cat_names: list[str],
    es_rounds: int = 100,
) -> tuple[np.ndarray, np.ndarray, float]:
    cached = _try_load_cached(tag, y)
    if cached is not None:
        return cached
    t0 = time.time()
    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(X_te), dtype=np.float64)
    for fi, (tr_i, va_i) in enumerate(folds, 1):
        if te_pack is not None:
            Xtr = _make_fold_df(X_tr, tr_i, te_pack[fi - 1][0], te_cols, cat_names)
            Xva = _make_fold_df(X_tr, va_i, te_pack[fi - 1][1], te_cols, cat_names)
            Xts = _make_fold_df(X_te, None, te_pack[fi - 1][2], te_cols, cat_names)
        else:
            Xtr = X_tr.iloc[tr_i]
            Xva = X_tr.iloc[va_i]
            Xts = X_te
        p = dict(params)
        p["random_state"] = SEED + fi
        m = LGBMClassifier(**p)
        m.fit(
            Xtr,
            y[tr_i],
            eval_set=[(Xva, y[va_i])],
            eval_metric="auc",
            callbacks=[early_stopping(es_rounds), log_evaluation(0)],
        )
        oof[va_i] = m.predict_proba(Xva)[:, 1]
        pred += m.predict_proba(Xts)[:, 1] / len(folds)
        print(
            f"  [{tag}] fold={fi} auc={roc_auc_score(y[va_i], oof[va_i]):.5f} best={m.best_iteration_}",
            flush=True,
        )
    auc = float(roc_auc_score(y, oof))
    print(f"==> [{tag}] OOF AUC = {auc:.5f} ({time.time()-t0:.1f}s)", flush=True)
    np.save(MODELS / f"oof_{tag}.npy", oof)
    np.save(MODELS / f"pred_{tag}.npy", pred)
    gc.collect()
    return oof, pred, auc


def run_xgb_model(
    tag: str,
    params: dict,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    te_pack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None,
    te_cols: list[str],
    cat_names: list[str],
) -> tuple[np.ndarray, np.ndarray, float]:
    cached = _try_load_cached(tag, y)
    if cached is not None:
        return cached
    t0 = time.time()
    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(X_te), dtype=np.float64)
    for fi, (tr_i, va_i) in enumerate(folds, 1):
        if te_pack is not None:
            Xtr = _make_fold_df(X_tr, tr_i, te_pack[fi - 1][0], te_cols, cat_names)
            Xva = _make_fold_df(X_tr, va_i, te_pack[fi - 1][1], te_cols, cat_names)
            Xts = _make_fold_df(X_te, None, te_pack[fi - 1][2], te_cols, cat_names)
        else:
            Xtr = X_tr.iloc[tr_i]
            Xva = X_tr.iloc[va_i]
            Xts = X_te
        p = dict(params)
        p["random_state"] = SEED + fi
        m = XGBClassifier(**p)
        m.fit(Xtr, y[tr_i], eval_set=[(Xva, y[va_i])], verbose=False)
        oof[va_i] = m.predict_proba(Xva)[:, 1]
        pred += m.predict_proba(Xts)[:, 1] / len(folds)
        bi = getattr(m, "best_iteration", -1)
        print(
            f"  [{tag}] fold={fi} auc={roc_auc_score(y[va_i], oof[va_i]):.5f} best={bi}",
            flush=True,
        )
    auc = float(roc_auc_score(y, oof))
    print(f"==> [{tag}] OOF AUC = {auc:.5f} ({time.time()-t0:.1f}s)", flush=True)
    np.save(MODELS / f"oof_{tag}.npy", oof)
    np.save(MODELS / f"pred_{tag}.npy", pred)
    gc.collect()
    return oof, pred, auc


def run_cat_model(
    tag: str,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    te_pack: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    te_cols: list[str],
    cat_names: list[str],
    depth: int = 4,
    l2_leaf_reg: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    from catboost import CatBoostClassifier, Pool

    cached = _try_load_cached(tag, y)
    if cached is not None:
        return cached
    t0 = time.time()
    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(X_te), dtype=np.float64)
    for fi, (tr_i, va_i) in enumerate(folds, 1):
        Xtr = _make_fold_df(X_tr, tr_i, te_pack[fi - 1][0], te_cols, cat_names)
        Xva = _make_fold_df(X_tr, va_i, te_pack[fi - 1][1], te_cols, cat_names)
        Xts = _make_fold_df(X_te, None, te_pack[fi - 1][2], te_cols, cat_names)
        for c in cat_names:
            Xtr[c] = Xtr[c].astype(str)
            Xva[c] = Xva[c].astype(str)
            Xts[c] = Xts[c].astype(str)
        p_tr = Pool(Xtr, y[tr_i], cat_features=cat_names)
        p_va = Pool(Xva, y[va_i], cat_features=cat_names)
        p_ts = Pool(Xts, cat_features=cat_names)
        m = CatBoostClassifier(
            iterations=5000,
            learning_rate=0.07,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            border_count=64,
            eval_metric="AUC",
            loss_function="Logloss",
            task_type="GPU",
            random_seed=SEED + fi,
            early_stopping_rounds=150,
            allow_writing_files=False,
            verbose=False,
        )
        m.fit(p_tr, eval_set=p_va, use_best_model=True)
        oof[va_i] = m.predict_proba(p_va)[:, 1]
        pred += m.predict_proba(p_ts)[:, 1] / len(folds)
        print(
            f"  [{tag}] fold={fi} auc={roc_auc_score(y[va_i], oof[va_i]):.5f} best={m.get_best_iteration()}",
            flush=True,
        )
    auc = float(roc_auc_score(y, oof))
    print(f"==> [{tag}] OOF AUC = {auc:.5f} ({time.time()-t0:.1f}s)", flush=True)
    np.save(MODELS / f"oof_{tag}.npy", oof)
    np.save(MODELS / f"pred_{tag}.npy", pred)
    gc.collect()
    return oof, pred, auc


def run_sparse_ohe_logreg(
    tag: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    C: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, float]:
    """L2 Logistic Regression on sparse exact-value OHE tokens + top EDA 2-way pairs (global GAM)."""
    cached = _try_load_cached(tag, y)
    if cached is not None:
        return cached
    t0 = time.time()
    n_tr = len(train)
    raw_cols = [c for c in test.columns if c != "id"]
    full = pd.concat([train[raw_cols], test[raw_cols]], ignore_index=True)

    tok_df = pd.DataFrame(index=full.index)
    for c in raw_cols:
        tok_df[c] = _canon_str(full[c])
    tok_df["overtime_int"] = np.round(full["overtime_hours_per_week"]).astype(np.int32).astype(str)
    tok_df["salary_hike_int"] = np.round(full["salary_hike_pct"]).astype(np.int32).astype(str)
    tok_df["ysp_int"] = np.round(full["years_since_promotion"]).astype(np.int32).astype(str)
    tok_df["engage_half"] = (np.round(full["engagement_score"] * 2) / 2.0).astype(str)
    tok_df["burnout_half"] = (np.round(full["burnout_score"] * 2) / 2.0).astype(str)
    tok_df["commute_le12"] = (full["commute_minutes"] <= 12).astype(np.int8).astype(str)
    tok_df["mi_bin100"] = np.floor(full["monthly_income"] / 100.0).astype(np.int32).astype(str)

    # Include compact 2-way pairs (<=1200 cells)
    for a, b in EDA_PAIRS:
        tok_df[f"p_{a}_{b}"] = tok_df[a] + "__" + tok_df[b]

    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(test), dtype=np.float64)
    for fi, (tr_i, va_i) in enumerate(folds, 1):
        ohe = OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist", dtype=np.float32)
        Xtr_s = ohe.fit_transform(tok_df.iloc[tr_i])
        Xva_s = ohe.transform(tok_df.iloc[va_i])
        Xts_s = ohe.transform(tok_df.iloc[n_tr:])
        m = LogisticRegression(C=C, solver="lbfgs", max_iter=300, random_state=SEED + fi)
        m.fit(Xtr_s, y[tr_i])
        oof[va_i] = m.predict_proba(Xva_s)[:, 1]
        pred += m.predict_proba(Xts_s)[:, 1] / len(folds)
        print(
            f"  [{tag}] fold={fi} auc={roc_auc_score(y[va_i], oof[va_i]):.5f} nnz_cols={Xtr_s.shape[1]}",
            flush=True,
        )
    auc = float(roc_auc_score(y, oof))
    print(f"==> [{tag}] OOF AUC = {auc:.5f} ({time.time()-t0:.1f}s)", flush=True)
    np.save(MODELS / f"oof_{tag}.npy", oof)
    np.save(MODELS / f"pred_{tag}.npy", pred)
    gc.collect()
    return oof, pred, auc


def optimize_logit_blend(oofs: list[np.ndarray], preds: list[np.ndarray], y: np.ndarray, names: list[str]) -> dict:
    """Nested 5-fold out-of-fold LogisticRegression on logits + simplex-constrained logit blend."""
    L_oof = np.column_stack([_to_logit(o) for o in oofs])
    L_prd = np.column_stack([_to_logit(p) for p in preds])

    # 1. Equal rank average
    r_oof = np.mean([_rank(o) for o in oofs], axis=0)
    r_prd = np.mean([_rank(p) for p in preds], axis=0)
    auc_rank_eq = float(roc_auc_score(y, r_oof))

    # 2. Nested 5-fold LogisticRegression on logits (honest OOF)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
    meta_oof = np.zeros(len(y), dtype=np.float64)
    meta_prd = np.zeros(len(preds[0]), dtype=np.float64)
    coefs = np.zeros(len(names), dtype=np.float64)
    for tr_i, va_i in skf.split(L_oof, y):
        lr = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500)
        lr.fit(L_oof[tr_i], y[tr_i])
        meta_oof[va_i] = lr.predict_proba(L_oof[va_i])[:, 1]
        meta_prd += lr.predict_proba(L_prd)[:, 1] / 5.0
        coefs += lr.coef_[0] / 5.0
    auc_meta_lr = float(roc_auc_score(y, meta_oof))

    # 3. Non-negative simplex weights on logits via logloss minimization (nested OOF)
    nn_oof = np.zeros(len(y), dtype=np.float64)
    nn_prd = np.zeros(len(preds[0]), dtype=np.float64)
    nn_w = np.zeros(len(names), dtype=np.float64)
    k = len(names)
    for tr_i, va_i in skf.split(L_oof, y):
        Xtr, ytr = L_oof[tr_i], y[tr_i]
        def loss(w):
            z = np.clip(Xtr @ w, -20, 20)
            p = expit(z)
            return -np.mean(ytr * np.log(p + 1e-12) + (1 - ytr) * np.log(1 - p + 1e-12))
        def grad(w):
            p = expit(np.clip(Xtr @ w, -20, 20))
            return (Xtr.T @ (p - ytr)) / len(ytr)
        res = minimize(
            loss,
            np.ones(k) / k,
            jac=grad,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w = res.x / np.sum(res.x)
        nn_oof[va_i] = expit(L_oof[va_i] @ w)
        nn_prd += expit(L_prd @ w) / 5.0
        nn_w += w / 5.0
    auc_nn_logit = float(roc_auc_score(y, nn_oof))

    # 4. Non-negative rank blend using nn_w
    r_w_oof = sum(w * _rank(o) for w, o in zip(nn_w, oofs))
    r_w_prd = sum(w * _rank(p) for w, p in zip(nn_w, preds))
    auc_nn_rank = float(roc_auc_score(y, r_w_oof))

    return {
        "rank_eq": {"auc": auc_rank_eq, "oof": r_oof, "pred": r_prd},
        "meta_lr_logit": {"auc": auc_meta_lr, "oof": meta_oof, "pred": meta_prd, "coefs": dict(zip(names, coefs.tolist()))},
        "nn_logit": {"auc": auc_nn_logit, "oof": nn_oof, "pred": nn_prd, "weights": dict(zip(names, nn_w.tolist()))},
        "nn_rank": {"auc": auc_nn_rank, "oof": r_w_oof, "pred": r_w_prd, "weights": dict(zip(names, nn_w.tolist()))},
    }


def main() -> None:
    t_all = time.time()
    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    train, test, y, orig, yo = _load_data()
    test_ids = test["id"].to_numpy()
    raw_cols = [c for c in test.columns if c != "id"]
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = list(skf.split(train, y))

    results: dict[str, dict] = {}
    saved_oofs: dict[str, np.ndarray] = {}
    saved_preds: dict[str, np.ndarray] = {}

    # Load prior saved baseline OOFs for exact comparison
    for old_tag in ("lgb", "xgb", "cat_tok", "glm"):
        op = MODELS / f"oof_{old_tag}.npy"
        pp = MODELS / f"pred_{old_tag}.npy"
        if op.exists() and pp.exists():
            o = np.load(op)
            results[f"prior_{old_tag}"] = {"oof_auc": float(roc_auc_score(y, o)), "family": "prior"}
            print(f"[prior_{old_tag}] existing OOF AUC = {results[f'prior_{old_tag}']['oof_auc']:.5f}", flush=True)

    # ------------------------------------------------------------------
    # 1. Ablation: Baseline raw 27 features WITH native categoricals fixed (GPU XGB + fast LGB)
    # ------------------------------------------------------------------
    X_base_tr = train[raw_cols].copy()
    X_base_te = test[raw_cols].copy()
    for c in CAT_COLS:
        all_c = pd.Categorical(pd.concat([X_base_tr[c].astype(str), X_base_te[c].astype(str)], ignore_index=True))
        X_base_tr[c] = all_c[: len(X_base_tr)]
        X_base_te[c] = all_c[len(X_base_tr) :]

    xgb_base_params = dict(
        n_estimators=10000,
        learning_rate=0.04,
        max_depth=3,
        min_child_weight=100,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_alpha=2.0,
        reg_lambda=5.0,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        max_cat_to_onehot=4,
        early_stopping_rounds=120,
    )
    o, p, a = run_xgb_model(
        "xgb_base_natcat", xgb_base_params, X_base_tr, X_base_te, y, folds, None, [], CAT_COLS
    )
    results["xgb_base_natcat"] = {"oof_auc": a, "family": "ablation_base", "n_features": X_base_tr.shape[1]}

    lgb_base_params = dict(
        n_estimators=6000,
        learning_rate=0.06,
        num_leaves=7,
        min_child_samples=300,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.45,
        reg_alpha=4.0,
        reg_lambda=2.0,
        max_bin=127,
        objective="binary",
        n_jobs=THREADS,
        verbosity=-1,
        force_row_wise=True,
    )
    o, p, a = run_lgb_model(
        "lgb_base_natcat", lgb_base_params, X_base_tr, X_base_te, y, folds, None, [], CAT_COLS, es_rounds=80
    )
    results["lgb_base_natcat"] = {"oof_auc": a, "family": "ablation_base", "n_features": X_base_tr.shape[1]}

    # ------------------------------------------------------------------
    # 2. Build EDA-v2 static features + fold-internal nested TE
    # ------------------------------------------------------------------
    t_fe = time.time()
    X_tr, X_te, token_codes, cat_names = build_base_and_static_features(train, test, orig, yo)
    print(f"Built EDA-v2 static features: {X_tr.shape[1]} cols ({len(cat_names)} cats) + {len(token_codes)} TE tokens in {time.time()-t_fe:.1f}s", flush=True)

    # 2a. Sparse OHE + pair Logistic Regression (global additive GAM)
    o, p, a = run_sparse_ohe_logreg("logreg_tok_v2", train, test, y, folds, C=0.08)
    results["logreg_tok_v2"] = {"oof_auc": a, "family": "linear_ohe"}
    saved_oofs["logreg_tok_v2"], saved_preds["logreg_tok_v2"] = o, p

    # Precompute nested TE once per fold for all GBDTs
    te_pack, te_cols = precompute_te_and_frames(X_tr, X_te, y, token_codes, folds)
    total_feats = X_tr.shape[1] + len(te_cols)
    print(f"Total EDA-v2 GBDT feature count per fold: {total_feats}", flush=True)

    # 2b. XGBoost GPU EDA-v2 (shallow, max_depth=2)
    xgb_d2_params = dict(
        n_estimators=12000,
        learning_rate=0.035,
        max_depth=2,
        min_child_weight=150,
        subsample=0.8,
        colsample_bytree=0.22,
        reg_alpha=6.0,
        reg_lambda=10.0,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        max_cat_to_onehot=4,
        early_stopping_rounds=150,
    )
    o, p, a = run_xgb_model("xgb_eda_v2_d2", xgb_d2_params, X_tr, X_te, y, folds, te_pack, te_cols, cat_names)
    results["xgb_eda_v2_d2"] = {"oof_auc": a, "family": "xgb", "n_features": total_feats}
    saved_oofs["xgb_eda_v2_d2"], saved_preds["xgb_eda_v2_d2"] = o, p

    # 2c. XGBoost GPU EDA-v2 (medium, max_depth=4 — fast tuned)
    xgb_d4_params = dict(
        n_estimators=6000,
        learning_rate=0.06,
        max_depth=4,
        min_child_weight=300,
        subsample=0.8,
        colsample_bytree=0.15,
        reg_alpha=10.0,
        reg_lambda=20.0,
        max_bin=128,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        max_cat_to_onehot=4,
        early_stopping_rounds=100,
    )
    o, p, a = run_xgb_model("xgb_eda_v2_d4", xgb_d4_params, X_tr, X_te, y, folds, te_pack, te_cols, cat_names)
    results["xgb_eda_v2_d4"] = {"oof_auc": a, "family": "xgb", "n_features": total_feats}
    saved_oofs["xgb_eda_v2_d4"], saved_preds["xgb_eda_v2_d4"] = o, p

    # 2d. CatBoost GPU EDA-v2 (depth=4 — fast tuned)
    try:
        o, p, a = run_cat_model("cat_eda_v2_d4", X_tr, X_te, y, folds, te_pack, te_cols, cat_names, depth=4, l2_leaf_reg=15.0)
        results["cat_eda_v2_d4"] = {"oof_auc": a, "family": "cat", "n_features": total_feats}
        saved_oofs["cat_eda_v2_d4"], saved_preds["cat_eda_v2_d4"] = o, p
    except Exception as e:
        print(f"CatBoost GPU d4 failed ({e}); skipping.", flush=True)

    # 2e. Fast LightGBM CPU EDA-v2 (shallow, num_leaves=7)
    lgb_v2_params = dict(
        n_estimators=5000,
        learning_rate=0.07,
        num_leaves=7,
        min_child_samples=400,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.12,
        reg_alpha=6.0,
        reg_lambda=10.0,
        max_bin=63,
        objective="binary",
        n_jobs=THREADS,
        verbosity=-1,
        force_row_wise=True,
    )
    o, p, a = run_lgb_model("lgb_eda_v2_l7", lgb_v2_params, X_tr, X_te, y, folds, te_pack, te_cols, cat_names, es_rounds=80)
    results["lgb_eda_v2_l7"] = {"oof_auc": a, "family": "lgb", "n_features": total_feats}
    saved_oofs["lgb_eda_v2_l7"], saved_preds["lgb_eda_v2_l7"] = o, p

    # ------------------------------------------------------------------
    # 3. Blending & Stacking
    # ------------------------------------------------------------------
    # A. Own EDA-v2 diverse blend
    v2_names = list(saved_oofs.keys())
    v2_blend = optimize_logit_blend(
        [saved_oofs[k] for k in v2_names],
        [saved_preds[k] for k in v2_names],
        y,
        v2_names,
    )
    print("\n=== OWN EDA-V2 BLENDS ===", flush=True)
    for bname, info in v2_blend.items():
        print(f"  {bname:16s} OOF AUC = {info['auc']:.5f}", flush=True)
    if "weights" in v2_blend["nn_logit"]:
        print("  nn_logit weights:", {k: round(v, 4) for k, v in v2_blend["nn_logit"]["weights"].items()}, flush=True)

    best_v2_key = max(v2_blend.keys(), key=lambda k: v2_blend[k]["auc"])
    best_v2 = v2_blend[best_v2_key]
    results["blend_eda_v2_only"] = {
        "oof_auc": best_v2["auc"],
        "method": best_v2_key,
        "members": v2_names,
        "weights": best_v2.get("weights", best_v2.get("coefs")),
    }
    np.save(MODELS / "oof_eda_v2_blend.npy", best_v2["oof"])
    np.save(MODELS / "pred_eda_v2_blend.npy", best_v2["pred"])

    # B. Own EDA-v2 + prior own models
    all_own_oofs = dict(saved_oofs)
    all_own_preds = dict(saved_preds)
    for old_tag in ("lgb", "xgb", "cat_tok"):
        op, pp = MODELS / f"oof_{old_tag}.npy", MODELS / f"pred_{old_tag}.npy"
        if op.exists() and pp.exists():
            all_own_oofs[f"prior_{old_tag}"] = np.load(op)
            all_own_preds[f"prior_{old_tag}"] = np.load(pp)
    ao_names = list(all_own_oofs.keys())
    ao_blend = optimize_logit_blend(
        [all_own_oofs[k] for k in ao_names],
        [all_own_preds[k] for k in ao_names],
        y,
        ao_names,
    )
    print("\n=== ALL OWN (EDA-V2 + PRIOR) BLENDS ===", flush=True)
    for bname, info in ao_blend.items():
        print(f"  {bname:16s} OOF AUC = {info['auc']:.5f}", flush=True)
    best_ao_key = max(ao_blend.keys(), key=lambda k: ao_blend[k]["auc"])
    best_ao = ao_blend[best_ao_key]
    results["blend_all_own"] = {
        "oof_auc": best_ao["auc"],
        "method": best_ao_key,
        "members": ao_names,
        "weights": best_ao.get("weights", best_ao.get("coefs")),
    }

    # C. Check if EDA-v2 adds to existing Super-Bank 352 (0.83772)
    sb_dir = DATA / "oof_banks" / "s6e12-oof-super-bank"
    final_pred = best_ao["pred"]
    final_label = f"blend_all_own ({best_ao_key}, OOF={best_ao['auc']:.5f})"
    if sb_dir.exists():
        sb_oof = expit(np.load(sb_dir / "stack" / "stack_oof_logit.npy"))
        sb_pred = expit(np.load(sb_dir / "stack" / "stack_test_logit.npy"))
        sb_auc = float(roc_auc_score(y, sb_oof))
        results["super_bank_352"] = {"oof_auc": sb_auc, "family": "public_bank"}
        print(f"\n[super_bank_352] OOF AUC = {sb_auc:.5f}", flush=True)

        # Blend Super-Bank + our best EDA-v2 individual & blend
        sb_combo = optimize_logit_blend(
            [sb_oof] + [saved_oofs[k] for k in v2_names],
            [sb_pred] + [saved_preds[k] for k in v2_names],
            y,
            ["super_bank"] + v2_names,
        )
        print("=== SUPER-BANK + EDA-V2 BLENDS ===", flush=True)
        for bname, info in sb_combo.items():
            print(f"  {bname:16s} OOF AUC = {info['auc']:.5f}", flush=True)
        print("  nn_logit weights:", {k: round(v, 4) for k, v in sb_combo["nn_logit"]["weights"].items()}, flush=True)
        best_sb_key = max(sb_combo.keys(), key=lambda k: sb_combo[k]["auc"])
        results["blend_super_plus_eda_v2"] = {
            "oof_auc": sb_combo[best_sb_key]["auc"],
            "delta_vs_super": sb_combo[best_sb_key]["auc"] - sb_auc,
            "method": best_sb_key,
            "weights": sb_combo[best_sb_key].get("weights", sb_combo[best_sb_key].get("coefs")),
        }

    # Write submission_eda_v2.csv (pure own best EDA-v2 + prior blend)
    sub_path = OUT / "submission_eda_v2.csv"
    sub = pd.DataFrame({"id": test_ids, "attrition": final_pred})
    sample = pd.read_csv(DATA / "sample_submission.csv")
    assert len(sub) == len(sample), f"Row mismatch: {len(sub)} vs {len(sample)}"
    assert list(sub.columns) == list(sample.columns), f"Col mismatch: {sub.columns} vs {sample.columns}"
    assert np.array_equal(sub["id"].to_numpy(), sample["id"].to_numpy()), "ID order mismatch!"
    assert np.isfinite(sub["attrition"].to_numpy()).all(), "NaN/Inf in predictions!"
    assert sub["attrition"].min() >= 0.0 and sub["attrition"].max() <= 1.0, "Out of [0,1]!"
    sub.to_csv(sub_path, index=False)
    print(
        f"\nVerified & wrote {sub_path}: {final_label} | rows={len(sub)} min={sub['attrition'].min():.5f} max={sub['attrition'].max():.5f} mean={sub['attrition'].mean():.5f}",
        flush=True,
    )

    # Save also pure EDA-v2-only submission
    sub_only = pd.DataFrame({"id": test_ids, "attrition": best_v2["pred"]})
    sub_only.to_csv(OUT / "submission_eda_v2_only.csv", index=False)

    meta = {
        "cv": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED})",
        "total_features_gbdt": total_feats,
        "elapsed_sec": round(time.time() - t_all, 1),
        "results": results,
    }
    (MODELS / "meta_eda_v2.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {MODELS / 'meta_eda_v2.json'} | Total time: {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
