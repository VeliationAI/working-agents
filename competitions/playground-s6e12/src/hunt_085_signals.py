"""Comprehensive H1-H7 signal hunt against Part4_v35 OOF SOTA (0.837823)
for Kaggle playground-series-s6e12 (ROC AUC, binary target `attrition`).

Read-only with respect to Kaggle (0 submissions).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import optimize, special, stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data" / "train.csv"
TEST_CSV = ROOT / "data" / "test.csv"
ORIG_CSV = ROOT / "data" / "original_2026" / "employee_attrition_hr_2026.csv"
OOF_PARQUET = (
    ROOT
    / "data"
    / "nb_out_d19"
    / "attrition-can-catboost-confirm-a-glm-shift"
    / "oof.parquet"
)
OUT_JSON = ROOT / "models" / "hunt_085_results.json"
COMP = "playground-series-s6e12"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def weighted_expected_auc(scores: np.ndarray, probs: np.ndarray) -> float:
    """Exact E[ROC AUC(Y, scores)] when Y_i ~ Bernoulli(probs_i) independently."""
    y_dup = np.concatenate([np.ones(len(scores), dtype=np.int8), np.zeros(len(scores), dtype=np.int8)])
    s_dup = np.concatenate([scores, scores])
    w_dup = np.concatenate([probs, 1.0 - probs])
    return float(roc_auc_score(y_dup, s_dup, sample_weight=w_dup))


def irls_oof_eval(
    feat: np.ndarray,
    y: np.ndarray,
    r: np.ndarray,
    w: np.ndarray,
    z_base: np.ndarray,
    folds: np.ndarray,
    base_auc: float,
    l2: float = 1.0,
) -> dict[str, float]:
    """Strictly leak-free 5-fold 1-step IRLS residual lift evaluation.

    Fits weighted slope beta of `r` on standardized `feat` (orthogonalized against
    intercept and `z_base`) on train folds, adds beta * feat to `z_base` on val fold.
    Also evaluates damped step (0.25 * beta, 0.5 * beta) and reports exact Δ OOF AUC.
    """
    f = np.asarray(feat, dtype=np.float64)
    if np.all(np.isnan(f)) or np.nanstd(f) < 1e-12:
        return {"corr_r": 0.0, "z_r": 0.0, "p_r": 1.0, "delta_auc_oof": 0.0, "delta_auc_best_damp": 0.0, "beta_mean": 0.0}

    f = np.nan_to_num(f, nan=float(np.nanmean(f)))
    # Global correlation with residual r (and exact weighted score test)
    corr_r = float(np.corrcoef(f, r)[0, 1])
    z_r = corr_r * math.sqrt(len(r) - 2) / max(math.sqrt(max(1.0 - corr_r * corr_r, 1e-12)), 1e-12)
    p_r = float(2.0 * stats.norm.sf(abs(z_r)))

    # Score test z using Bernoulli variance w = p*(1-p)
    fc = f - np.average(f, weights=w)
    score_num = float(np.dot(fc, r))
    score_den = math.sqrt(max(float(np.dot(fc * fc, w)), 1e-12))
    z_score = score_num / score_den
    p_score = float(2.0 * stats.norm.sf(abs(z_score)))

    # 5-fold leak-free beta
    pred_step = np.zeros_like(z_base)
    betas = []
    for k in range(5):
        tr = folds != k
        va = folds == k
        mu = float(np.average(f[tr], weights=w[tr]))
        sd = math.sqrt(max(float(np.average((f[tr] - mu) ** 2, weights=w[tr])), 1e-12))
        ftr = (f[tr] - mu) / sd
        fva = (f[va] - mu) / sd
        # Orthogonalize against z_base on train folds
        ztr = z_base[tr] - float(np.average(z_base[tr], weights=w[tr]))
        z_den = max(float(np.dot(ztr * ztr, w[tr])), 1e-12)
        proj = float(np.dot(ftr * ztr, w[tr])) / z_den
        ftr_o = ftr - proj * ztr
        denom = float(np.dot(ftr_o * ftr_o, w[tr])) + l2
        beta = float(np.dot(ftr_o, r[tr])) / denom
        betas.append(beta)
        pred_step[va] = beta * fva

    auc_10 = float(roc_auc_score(y, z_base + pred_step))
    best_damp_auc = auc_10
    for damp in (0.1, 0.25, 0.5, 1.5, 2.0):
        a = float(roc_auc_score(y, z_base + damp * pred_step))
        if a > best_damp_auc:
            best_damp_auc = a

    return {
        "corr_r": corr_r,
        "z_r": z_r,
        "p_r": p_r,
        "z_score": z_score,
        "p_score": p_score,
        "beta_mean": float(np.mean(betas)),
        "delta_auc_oof": auc_10 - base_auc,
        "delta_auc_best_damp": best_damp_auc - base_auc,
    }


def load_baseline() -> dict[str, Any]:
    log("Loading train, test, orig_2026, and Part4_v35 OOF...")
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    orig = pd.read_csv(ORIG_CSV)
    oof = pd.read_parquet(OOF_PARQUET)

    feat_cols = [c for c in train.columns if c not in ("id", "attrition")]
    assert len(feat_cols) == 27, f"Expected 27 features, got {len(feat_cols)}"
    assert set(feat_cols).issubset(set(orig.columns)), "orig missing feature cols"
    assert set(feat_cols).issubset(set(test.columns)), "test missing feature cols"

    y = (train["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int8)
    y_orig = (orig["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int8)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.zeros(len(train), dtype=np.int8)
    for k, (_, va) in enumerate(skf.split(train, y)):
        folds[va] = k

    assert np.array_equal(train["id"].to_numpy(), oof["id"].to_numpy()), "OOF ID mismatch!"
    fold_match = float(np.mean(folds == oof["fold"].to_numpy()))
    assert fold_match == 1.0, f"OOF fold mismatch: {fold_match}"

    p4 = oof["Part4_v35"].to_numpy(dtype=np.float64)
    raw_auc = float(roc_auc_score(y, p4))

    # Strictly OOF isotonic calibration
    p_iso = np.zeros_like(p4)
    for k in range(5):
        tr = folds != k
        va = folds == k
        iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        iso.fit(p4[tr], y[tr])
        p_iso[va] = iso.predict(p4[va])

    iso_auc = float(roc_auc_score(y, p_iso))
    iso_ll = float(log_loss(y, p_iso))
    z_iso = special.logit(p_iso)
    # Tiny rank tie-breaker preserves exact calibrated logit scale AND exact 0.837823 AUC
    z_iso_tie = z_iso + 1e-6 * (p4 - 0.5)
    tie_auc = float(roc_auc_score(y, z_iso_tie))

    r = y - p_iso
    w = p_iso * (1.0 - p_iso)

    info = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_orig": int(len(orig)),
        "pos_rate_train": float(y.mean()),
        "pos_rate_orig": float(y_orig.mean()),
        "fold_match": fold_match,
        "raw_auc": raw_auc,
        "iso_auc": iso_auc,
        "tie_auc": tie_auc,
        "iso_logloss": iso_ll,
        "p_iso_mean": float(p_iso.mean()),
        "p_iso_std": float(p_iso.std()),
        "z_iso_mean": float(z_iso.mean()),
        "z_iso_std": float(z_iso.std()),
    }
    log(
        f"Baseline verified: Part4_v35 AUC={raw_auc:.6f}, iso AUC={iso_auc:.6f}, "
        f"tie AUC={tie_auc:.6f}, iso LL={iso_ll:.6f}, fold_match={fold_match:.6f}"
    )
    return {
        "train": train,
        "test": test,
        "orig": orig,
        "feat_cols": feat_cols,
        "y": y,
        "y_orig": y_orig,
        "folds": folds,
        "p4": p4,
        "p_iso": p_iso,
        "z_iso": z_iso,
        "z_iso_tie": z_iso_tie,
        "r": r,
        "w": w,
        "info": info,
    }


def scan_csv_raw(path: Path, is_train: bool = False) -> dict[str, Any]:
    """Streaming scan of raw CSV text without float rounding."""
    line_endings = Counter()
    has_quote = 0
    has_ws = 0
    has_sci = Counter()
    has_plus = Counter()
    has_neg_zero = Counter()
    dec_lens: dict[str, Counter] = defaultdict(Counter)
    trail_zero: dict[str, int] = defaultdict(int)
    str_lens: dict[str, Counter] = defaultdict(Counter)
    n_rows = 0

    with open(path, "r", encoding="utf-8", newline="") as f:
        hdr_line = f.readline()
        if hdr_line.endswith("\r\n"):
            line_endings["CRLF"] += 1
        elif hdr_line.endswith("\n"):
            line_endings["LF"] += 1
        cols = hdr_line.rstrip("\r\n").split(",")
        n_cols = len(cols)

        # For train, also track any column with variable decimal length or trailing-zero
        # We'll do a fast second pass or store compact arrays for known anomalies after scanning.
        dec_arr = np.empty((699689, 27), dtype=np.int8) if is_train else None
        bad_row_cols = 0

        for line in f:
            if line.endswith("\r\n"):
                line_endings["CRLF"] += 1
                body = line[:-2]
            elif line.endswith("\n"):
                line_endings["LF"] += 1
                body = line[:-1]
            else:
                line_endings["NONE"] += 1
                body = line

            if '"' in body:
                has_quote += 1
            parts = body.split(",")
            if len(parts) != n_cols:
                bad_row_cols += 1
                continue

            for j, tok in enumerate(parts):
                col = cols[j]
                if tok != tok.strip():
                    has_ws += 1
                str_lens[col][len(tok)] += 1
                if "." in tok:
                    # numeric float string
                    left, right = tok.split(".", 1)
                    dl = len(right)
                    dec_lens[col][dl] += 1
                    if right.endswith("0"):
                        trail_zero[col] += 1
                    if "e" in tok or "E" in tok:
                        has_sci[col] += 1
                    if tok.startswith("+"):
                        has_plus[col] += 1
                    if tok in ("-0.0", "-0"):
                        has_neg_zero[col] += 1
                    if is_train and 1 <= j <= 27:
                        dec_arr[n_rows, j - 1] = dl
                else:
                    dec_lens[col][0] += 1
                    if tok and (tok[0].isdigit() or tok[0] in "+-"):
                        if "e" in tok or "E" in tok:
                            has_sci[col] += 1
                        if tok.startswith("+"):
                            has_plus[col] += 1
                    if is_train and 1 <= j <= 27:
                        dec_arr[n_rows, j - 1] = 0
            n_rows += 1

    # Summarize columns with >1 distinct decimal length
    var_dec = {c: dict(cnt) for c, cnt in dec_lens.items() if len(cnt) > 1}
    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "bad_row_cols": bad_row_cols,
        "line_endings": dict(line_endings),
        "rows_with_quote": has_quote,
        "cells_with_edge_ws": has_ws,
        "sci_notation": dict(has_sci),
        "leading_plus": dict(has_plus),
        "neg_zero": dict(has_neg_zero),
        "variable_decimal_len_cols": var_dec,
        "trailing_zero_counts": dict(trail_zero),
        "dec_len_summary": {c: dict(cnt) for c, cnt in dec_lens.items()},
        "dec_arr": dec_arr,
        "cols": cols,
    }


def run_h1(ctx: dict[str, Any]) -> dict[str, Any]:
    log("=== H1: Raw CSV string / float-precision / formatting artifacts ===")
    t0 = time.time()
    tr_scan = scan_csv_raw(TRAIN_CSV, is_train=True)
    te_scan = scan_csv_raw(TEST_CSV, is_train=False)
    or_scan = scan_csv_raw(ORIG_CSV, is_train=False)

    dec_arr = tr_scan.pop("dec_arr")
    tr_cols = tr_scan.pop("cols")
    te_scan.pop("cols")
    or_scan.pop("cols")

    y, r, w, z_base, folds, base_auc = (
        ctx["y"], ctx["r"], ctx["w"], ctx["z_iso_tie"], ctx["folds"], ctx["info"]["tie_auc"]
    )
    feat_cols = ctx["feat_cols"]

    # Check any column with variable decimal length in train
    var_dec_tests = {}
    for j, col in enumerate(feat_cols):
        dl = dec_arr[:, j]
        if len(np.unique(dl)) > 1:
            res = irls_oof_eval(dl, y, r, w, z_base, folds, base_auc)
            res["unique_counts"] = {int(k): int(v) for k, v in zip(*np.unique(dl, return_counts=True))}
            var_dec_tests[col] = res

    # Also test exact decimal-digit == 0 (integer-valued ".0") for the 1-decimal float columns
    # Note: this is a numeric value property, still worth checking if ".0" vs ".x" has residual spike
    zero_dec_tests = {}
    train = ctx["train"]
    for col in feat_cols:
        if pd.api.types.is_float_dtype(train[col]):
            vals = train[col].to_numpy(dtype=np.float64)
            is_int = (np.abs(vals - np.round(vals)) < 1e-9).astype(np.float64)
            if 0 < is_int.sum() < len(is_int):
                res = irls_oof_eval(is_int, y, r, w, z_base, folds, base_auc)
                res["frac_int"] = float(is_int.mean())
                zero_dec_tests[col] = res

    # Compare decimal-length schemas between train, test, orig
    schema_diffs = {}
    for col in feat_cols:
        td = tr_scan["dec_len_summary"].get(col, {})
        ted = te_scan["dec_len_summary"].get(col, {})
        od = or_scan["dec_len_summary"].get(col, {})
        if set(td.keys()) != set(ted.keys()) or set(td.keys()) != set(od.keys()):
            schema_diffs[col] = {"train": td, "test": ted, "orig": od}

    elapsed = time.time() - t0
    log(
        f"H1 done in {elapsed:.1f}s | var_dec train cols={list(tr_scan['variable_decimal_len_cols'].keys())} "
        f"| schema_diffs={list(schema_diffs.keys())} | quotes={tr_scan['rows_with_quote']} "
        f"| ws={tr_scan['cells_with_edge_ws']} | sci={tr_scan['sci_notation']}"
    )
    # Trim full dec_len_summary for cleaner JSON, keep variable + schema diffs
    return {
        "elapsed_s": elapsed,
        "train": {k: v for k, v in tr_scan.items() if k != "dec_len_summary"},
        "test": {k: v for k, v in te_scan.items() if k != "dec_len_summary"},
        "orig": {k: v for k, v in or_scan.items() if k != "dec_len_summary"},
        "schema_diffs": schema_diffs,
        "var_dec_tests": var_dec_tests,
        "zero_dec_tests": zero_dec_tests,
    }


def run_h2(ctx: dict[str, Any]) -> dict[str, Any]:
    log("=== H2: id-ordered & batch/block micro-structure ===")
    t0 = time.time()
    train, test = ctx["train"], ctx["test"]
    y, r = ctx["y"].astype(np.float64), ctx["r"]

    tr_id = train["id"].to_numpy()
    te_id = test["id"].to_numpy()
    id_info = {
        "train_min": int(tr_id.min()),
        "train_max": int(tr_id.max()),
        "train_contiguous": bool(np.array_equal(tr_id, np.arange(len(tr_id)))),
        "test_min": int(te_id.min()),
        "test_max": int(te_id.max()),
        "test_contiguous": bool(np.array_equal(te_id, np.arange(len(tr_id), len(tr_id) + len(te_id)))),
        "interleaved": bool(tr_id.max() >= te_id.min()),
    }

    # Feature-vector lag autocorrelation k=1..32
    key_cols = [
        "burnout_score",
        "engagement_score",
        "manager_support_score",
        "work_life_balance_score",
        "monthly_income",
        "overtime_hours_per_week",
        "age",
        "commute_minutes",
        "salary_hike_pct",
    ]
    n = len(train)
    se = 1.0 / math.sqrt(n)
    lag_summary = {}
    for col in key_cols + ["__y__", "__r__"]:
        arr = y if col == "__y__" else (r if col == "__r__" else train[col].to_numpy(dtype=np.float64))
        ac = arr - arr.mean()
        denom = float(np.dot(ac, ac))
        vals = {}
        for k in range(1, 33):
            c = float(np.dot(ac[:-k], ac[k:])) / denom
            vals[k] = c
        best_k = max(vals, key=lambda k: abs(vals[k]))
        lag_summary[col] = {
            "max_abs_corr": abs(vals[best_k]),
            "best_lag": best_k,
            "corr_at_best": vals[best_k],
            "z_at_best": vals[best_k] / se,
            "lag1": vals[1],
            "lag2": vals[2],
            "lag16": vals[16],
        }

    # Exact-match column count rate between row i and row i+k (k=1..5) vs random baseline
    feat_cols = ctx["feat_cols"]
    X_tok = np.empty((n, 27), dtype=np.int32)
    for j, col in enumerate(feat_cols):
        codes, _ = pd.factorize(train[col], sort=False)
        X_tok[:, j] = codes

    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    rand_matches = np.sum(X_tok == X_tok[perm], axis=1)
    rand_mean = float(rand_matches.mean())
    rand_std = float(rand_matches.std())

    adj_matches = {}
    for k in range(1, 6):
        m = np.sum(X_tok[:-k] == X_tok[k:], axis=1)
        diff = float(m.mean()) - rand_mean
        z_m = diff / (rand_std / math.sqrt(len(m)))
        adj_matches[f"lag_{k}"] = {
            "mean_matches": float(m.mean()),
            "rand_baseline": rand_mean,
            "diff": diff,
            "z": z_m,
            "max_matches": int(m.max()),
            "ge_15": int((m >= 15).sum()),
            "y_same_rate": float(np.mean(y[:-k] == y[k:])),
        }
    adj_matches["rand_baseline"] = {
        "mean_matches": rand_mean,
        "std_matches": rand_std,
        "max_matches": int(rand_matches.max()),
        "ge_15": int((rand_matches >= 15).sum()),
        "y_same_expected": float(y.mean() ** 2 + (1 - y.mean()) ** 2),
    }

    # id // B chunk ANOVA on y, r, burnout_score
    burn = train["burnout_score"].to_numpy(dtype=np.float64)
    chunk_anova = {}
    for B in (100, 1000, 5000, 10000, 50000):
        g = tr_id // B
        n_g = int(g.max()) + 1
        cnt = np.bincount(g, minlength=n_g).astype(np.float64)
        valid = cnt > 1
        res_b = {"n_chunks": int(valid.sum())}
        for name, arr in (("y", y), ("r", r), ("burnout", burn)):
            mu = arr.mean()
            s = np.bincount(g, weights=arr, minlength=n_g)
            ssb = float(np.sum(cnt[valid] * (s[valid] / cnt[valid] - mu) ** 2))
            sst = float(np.sum((arr - mu) ** 2))
            ssw = sst - ssb
            dfb = int(valid.sum()) - 1
            dfw = n - int(valid.sum())
            F = (ssb / dfb) / (ssw / dfw)
            p = float(stats.f.sf(F, dfb, dfw))
            res_b[name] = {"F": F, "p": p}
        chunk_anova[str(B)] = res_b

    # id % k ANOVA on r and y
    mod_anova = {}
    mod_list = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1000, 5000)
    for k in mod_list:
        g = tr_id % k
        cnt = np.bincount(g, minlength=k).astype(np.float64)
        res_m = {}
        for name, arr in (("r", r), ("y", y)):
            mu = arr.mean()
            s = np.bincount(g, weights=arr, minlength=k)
            ssb = float(np.sum(cnt * (s / cnt - mu) ** 2))
            sst = float(np.sum((arr - mu) ** 2))
            ssw = sst - ssb
            F = (ssb / (k - 1)) / (ssw / (n - k))
            p = float(stats.f.sf(F, k - 1, n - k))
            res_m[name] = {"F": F, "p": p}
        mod_anova[str(k)] = res_m

    elapsed = time.time() - t0
    min_mod_p = min((v["r"]["p"], k) for k, v in mod_anova.items())
    max_lag_z = max((abs(v["z_at_best"]), c, v["best_lag"]) for c, v in lag_summary.items())
    log(
        f"H2 done in {elapsed:.1f}s | contiguous={id_info['train_contiguous']}/{id_info['test_contiguous']} "
        f"| max lag |z|={max_lag_z[0]:.2f} ({max_lag_z[1]}@{max_lag_z[2]}) "
        f"| min id%k p(r)={min_mod_p[0]:.4g} (k={min_mod_p[1]})"
    )
    return {
        "elapsed_s": elapsed,
        "id_info": id_info,
        "lag_summary": lag_summary,
        "adj_matches": adj_matches,
        "chunk_anova": chunk_anova,
        "mod_anova": mod_anova,
    }


def _canonical_token_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        vals = s.to_numpy(dtype=np.float64)
        if np.all(np.abs(vals - np.round(vals)) < 1e-9):
            return pd.Series(np.round(vals).astype(np.int64).astype(str), index=s.index)
        return pd.Series(np.round(vals, 6).astype(str), index=s.index)
    return s.astype(str)


def run_h3(ctx: dict[str, Any]) -> dict[str, Any]:
    log("=== H3: orig_2026 GPU Hamming prototype NN + within-train cross-fold near-dups ===")
    t0 = time.time()
    train, orig = ctx["train"], ctx["orig"]
    feat_cols = ctx["feat_cols"]
    y, y_orig, r, w, z_base, folds, base_auc = (
        ctx["y"], ctx["y_orig"], ctx["r"], ctx["w"], ctx["z_iso_tie"], ctx["folds"], ctx["info"]["tie_auc"]
    )
    n_tr, n_or = len(train), len(orig)

    # Encode all 27 cols using orig_2026 vocabulary (1..V_j); unseen train values -> 0
    X_tr = np.zeros((n_tr, 27), dtype=np.int32)
    X_or = np.zeros((n_or, 27), dtype=np.int32)
    idf_or = np.zeros((n_or, 27), dtype=np.float32)

    for j, col in enumerate(feat_cols):
        st = _canonical_token_series(train[col])
        so = _canonical_token_series(orig[col])
        uniq = pd.Index(so.unique())
        mapping = {v: i + 1 for i, v in enumerate(uniq)}
        X_or[:, j] = so.map(mapping).to_numpy(dtype=np.int32)
        X_tr[:, j] = st.map(mapping).fillna(0).to_numpy(dtype=np.int32)
        vc = so.value_counts()
        idf_map = {v: float(-math.log(c / n_or)) for v, c in vc.items()}
        idf_or[:, j] = so.map(idf_map).to_numpy(dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"H3 running on {device} for ({n_tr} x {n_or} x 27)...")

    x_or_t = torch.from_numpy(X_or).to(device)  # (5000, 27) int32
    y_or_t = torch.from_numpy(y_orig.astype(np.float32)).to(device)  # (5000,)
    idf_or_t = torch.from_numpy(idf_or).to(device)  # (5000, 27) float32

    max_m = np.empty(n_tr, dtype=np.int16)
    n_ties = np.empty(n_tr, dtype=np.int32)
    y_nn_max = np.empty(n_tr, dtype=np.float32)
    y_nn_top3 = np.empty(n_tr, dtype=np.float32)
    y_nn_top10 = np.empty(n_tr, dtype=np.float32)
    y_soft_05 = np.empty(n_tr, dtype=np.float32)
    y_soft_10 = np.empty(n_tr, dtype=np.float32)
    y_soft_20 = np.empty(n_tr, dtype=np.float32)
    idf_max = np.empty(n_tr, dtype=np.float32)
    y_idf_top1 = np.empty(n_tr, dtype=np.float32)
    y_idf_soft2 = np.empty(n_tr, dtype=np.float32)
    y_idf_soft5 = np.empty(n_tr, dtype=np.float32)

    bs = 4096
    with torch.no_grad():
        for start in range(0, n_tr, bs):
            end = min(start + bs, n_tr)
            xb = torch.from_numpy(X_tr[start:end]).to(device)  # (B, 27)
            B = end - start
            cnt = torch.zeros((B, n_or), dtype=torch.uint8, device=device)
            idf_s = torch.zeros((B, n_or), dtype=torch.float32, device=device)
            for j in range(27):
                eq = xb[:, j : j + 1] == x_or_t[:, j].unsqueeze(0)  # (B, 5000) bool
                cnt += eq.to(torch.uint8)
                idf_s += eq.to(torch.float32) * idf_or_t[:, j].unsqueeze(0)

            mx, _ = cnt.max(dim=1)  # (B,)
            tie_mask = (cnt == mx.unsqueeze(1)).to(torch.float32)
            nt = tie_mask.sum(dim=1)
            ym = (tie_mask @ y_or_t) / nt.clamp_min(1.0)

            # Top-k (tie-broken by small idf_s bonus so top-3 picks rarest-token ties!)
            score_tie = cnt.to(torch.float32) + 1e-4 * idf_s
            _, idx10 = torch.topk(score_tie, k=10, dim=1)
            y10 = y_or_t[idx10]
            yt3 = y10[:, :3].mean(dim=1)
            yt10 = y10.mean(dim=1)

            diff = cnt.to(torch.float32) - mx.to(torch.float32).unsqueeze(1)
            ys05 = torch.softmax(diff / 0.5, dim=1) @ y_or_t
            ys10 = torch.softmax(diff / 1.0, dim=1) @ y_or_t
            ys20 = torch.softmax(diff / 2.0, dim=1) @ y_or_t

            imx, iidx = idf_s.max(dim=1)
            idiff = idf_s - imx.unsqueeze(1)
            yis2 = torch.softmax(idiff / 2.0, dim=1) @ y_or_t
            yis5 = torch.softmax(idiff / 5.0, dim=1) @ y_or_t

            max_m[start:end] = mx.cpu().numpy().astype(np.int16)
            n_ties[start:end] = nt.cpu().numpy().astype(np.int32)
            y_nn_max[start:end] = ym.cpu().numpy()
            y_nn_top3[start:end] = yt3.cpu().numpy()
            y_nn_top10[start:end] = yt10.cpu().numpy()
            y_soft_05[start:end] = ys05.cpu().numpy()
            y_soft_10[start:end] = ys10.cpu().numpy()
            y_soft_20[start:end] = ys20.cpu().numpy()
            idf_max[start:end] = imx.cpu().numpy()
            y_idf_top1[start:end] = y_or_t[iidx].cpu().numpy()
            y_idf_soft2[start:end] = yis2.cpu().numpy()
            y_idf_soft5[start:end] = yis5.cpu().numpy()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    dist_max_m = {int(k): int(v) for k, v in zip(*np.unique(max_m, return_counts=True))}
    tail_counts = {f">={t}": int((max_m >= t).sum()) for t in (12, 14, 15, 16, 17, 18, 20, 22, 24)}

    # Check high-similarity slice separately (max_m >= 15)
    high_sim_slices = {}
    for t in (13, 14, 15, 16, 17, 18):
        mask = max_m >= t
        nt = int(mask.sum())
        if nt >= 10:
            c_y = float(np.corrcoef(y_nn_max[mask], y[mask])[0, 1]) if np.std(y_nn_max[mask]) > 0 else 0.0
            c_r = float(np.corrcoef(y_nn_max[mask], r[mask])[0, 1]) if np.std(y_nn_max[mask]) > 0 else 0.0
            high_sim_slices[f">={t}"] = {
                "n": nt,
                "mean_r": float(r[mask].mean()),
                "z_mean_r": float(r[mask].sum() / math.sqrt(max(w[mask].sum(), 1e-12))),
                "corr_y_nn_with_y": c_y,
                "corr_y_nn_with_r": c_r,
                "z_corr_r": c_r * math.sqrt(max(nt - 2, 1)),
            }

    nn_features = {
        "max_m": max_m.astype(np.float64),
        "y_nn_max": y_nn_max,
        "y_nn_top3": y_nn_top3,
        "y_nn_top10": y_nn_top10,
        "y_soft_t0.5": y_soft_05,
        "y_soft_t1.0": y_soft_10,
        "y_soft_t2.0": y_soft_20,
        "idf_max": idf_max,
        "y_idf_top1": y_idf_top1,
        "y_idf_soft_t2": y_idf_soft2,
        "y_idf_soft_t5": y_idf_soft5,
    }
    nn_evals = {name: irls_oof_eval(arr, y, r, w, z_base, folds, base_auc) for name, arr in nn_features.items()}
    for name, arr in nn_features.items():
        nn_evals[name]["raw_auc_y"] = float(roc_auc_score(y, arr))

    # Within-train cross-fold near-duplicates inside tight blocks
    log("H3: scanning within-train cross-fold near-duplicates in tight blocks...")
    X_all = np.empty((n_tr, 27), dtype=np.int32)
    for j, col in enumerate(feat_cols):
        codes, _ = pd.factorize(train[col], sort=False)
        X_all[:, j] = codes

    blocks = {
        "burn_eng_mgr_role": ["burnout_score", "engagement_score", "manager_support_score", "job_role"],
        "burn_eng_mgr_wlb_mode_perf": [
            "burnout_score", "engagement_score", "manager_support_score",
            "work_life_balance_score", "work_mode", "performance_rating",
        ],
        "mi_age_role": ["monthly_income", "age", "job_role"],
        "mi_burn_eng": ["monthly_income", "burnout_score", "engagement_score"],
    }
    within_train = {}
    for bname, bcols in blocks.items():
        keys = train.groupby(bcols, sort=False).ngroup().to_numpy()
        order = np.argsort(keys, kind="mergesort")
        s_keys = keys[order]
        starts = np.r_[0, np.flatnonzero(s_keys[1:] != s_keys[:-1]) + 1]
        ends = np.r_[starts[1:], n_tr]
        sizes = ends - starts

        nn_m = np.full(n_tr, -1, dtype=np.int16)
        nn_y = np.full(n_tr, np.nan, dtype=np.float32)
        global_max = 0
        n_ge18 = 0
        n_ge20 = 0
        n_ge22 = 0

        for s, e in zip(starts, ends):
            sz = e - s
            if sz < 2 or sz > 400:
                continue
            idx = order[s:e]
            xb = X_all[idx]  # (sz, 27)
            fb = folds[idx]
            yb = y[idx].astype(np.float32)
            # Cross-fold pairwise match count
            sim = np.zeros((sz, sz), dtype=np.int16)
            for j in range(27):
                sim += (xb[:, j : j + 1] == xb[:, j][None, :])
            same_fold = fb[:, None] == fb[None, :]
            sim[same_fold] = -1
            mx = sim.max(axis=1)
            valid = mx >= 0
            if not np.any(valid):
                continue
            tie = (sim == mx[:, None]) & (~same_fold)
            ym = (tie @ yb) / np.maximum(tie.sum(axis=1), 1)
            nn_m[idx[valid]] = mx[valid]
            nn_y[idx[valid]] = ym[valid]
            mmax = int(mx.max())
            if mmax > global_max:
                global_max = mmax
            n_ge18 += int((mx >= 18).sum())
            n_ge20 += int((mx >= 20).sum())
            n_ge22 += int((mx >= 22).sum())

        covered = ~np.isnan(nn_y)
        n_cov = int(covered.sum())
        c_r = float(np.corrcoef(nn_y[covered], r[covered])[0, 1]) if n_cov > 10 else 0.0
        z_r = c_r * math.sqrt(max(n_cov - 2, 1))
        within_train[bname] = {
            "n_groups_ge2": int((sizes >= 2).sum()),
            "max_group_size": int(sizes.max()),
            "n_rows_covered": n_cov,
            "max_crossfold_match": global_max,
            "rows_ge18": n_ge18,
            "rows_ge20": n_ge20,
            "rows_ge22": n_ge22,
            "corr_nn_y_with_r": c_r,
            "z_corr_r": z_r,
            "p_corr_r": float(2.0 * stats.norm.sf(abs(z_r))),
        }

    elapsed = time.time() - t0
    log(
        f"H3 done in {elapsed:.1f}s | orig max_m range=[{max_m.min()}, {max_m.max()}] "
        f"| mean={max_m.mean():.2f} | >=18: {tail_counts['>=18']} "
        f"| best orig NN ΔAUC={max(v['delta_auc_oof'] for v in nn_evals.values()):+.6f}"
    )
    return {
        "elapsed_s": elapsed,
        "device": str(device),
        "max_m_mean": float(max_m.mean()),
        "max_m_std": float(max_m.std()),
        "max_m_min": int(max_m.min()),
        "max_m_max": int(max_m.max()),
        "max_m_dist": dist_max_m,
        "tail_counts": tail_counts,
        "high_sim_slices": high_sim_slices,
        "nn_evals": nn_evals,
        "within_train_blocks": within_train,
    }


def _flag_stats(mask: np.ndarray, y: np.ndarray, p_iso: np.ndarray, r: np.ndarray, w: np.ndarray) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    mr = float(r[mask].mean())
    se = math.sqrt(float(w[mask].sum())) / n
    z = mr / max(se, 1e-12)
    return {
        "n": n,
        "frac": float(n / len(y)),
        "mean_y": float(y[mask].mean()),
        "mean_p_iso": float(p_iso[mask].mean()),
        "mean_r": mr,
        "z": z,
        "p": float(2.0 * stats.norm.sf(abs(z))),
    }


def run_h4(ctx: dict[str, Any]) -> dict[str, Any]:
    log("=== H4: EDA-anomaly, unseen-token & joint-surprise regime residuals ===")
    t0 = time.time()
    train, test, orig = ctx["train"], ctx["test"], ctx["orig"]
    feat_cols = ctx["feat_cols"]
    y, p_iso, z_iso, z_base, r, w, folds, base_auc = (
        ctx["y"], ctx["p_iso"], ctx["z_iso"], ctx["z_iso_tie"], ctx["r"], ctx["w"], ctx["folds"], ctx["info"]["tie_auc"]
    )
    n_tr, n_te, n_or = len(train), len(test), len(orig)
    n_all = n_tr + n_te

    # Unseen-in-orig counts + marginal unigram NLL S(x) + log(P_syn / P_orig)
    unseen_per_col = {}
    n_unseen = np.zeros(n_tr, dtype=np.int16)
    n_unseen_no_mi = np.zeros(n_tr, dtype=np.int16)
    nll = np.zeros(n_tr, dtype=np.float64)
    nll_no_mi = np.zeros(n_tr, dtype=np.float64)
    log_psyn_porig = np.zeros(n_tr, dtype=np.float64)

    for col in feat_cols:
        st = _canonical_token_series(train[col])
        ste = _canonical_token_series(test[col])
        so = _canonical_token_series(orig[col])

        orig_set = set(so.unique())
        u_mask = ~st.isin(orig_set).to_numpy()
        n_unseen += u_mask.astype(np.int16)
        if col != "monthly_income":
            n_unseen_no_mi += u_mask.astype(np.int16)
        if u_mask.sum() >= 5:
            unseen_per_col[col] = _flag_stats(u_mask, y, p_iso, r, w)

        vc_all = pd.concat([st, ste], ignore_index=True).value_counts()
        p_all = (st.map(vc_all).to_numpy(dtype=np.float64)) / n_all
        term = -np.log(np.clip(p_all, 1e-12, 1.0))
        nll += term
        if col != "monthly_income":
            nll_no_mi += term

        vc_or = so.value_counts()
        p_o = (st.map(vc_or).fillna(0.0).to_numpy(dtype=np.float64) + 0.5) / (n_or + 0.5 * len(vc_all))
        p_s = (st.map(vc_all).to_numpy(dtype=np.float64) + 0.5) / (n_all + 0.5 * len(vc_all))
        log_psyn_porig += np.log(p_s / p_o)

    unseen_eval = {
        "n_unseen_orig": irls_oof_eval(n_unseen, y, r, w, z_base, folds, base_auc),
        "n_unseen_no_mi": irls_oof_eval(n_unseen_no_mi, y, r, w, z_base, folds, base_auc),
        "any_unseen_flag": _flag_stats(n_unseen > 0, y, p_iso, r, w),
        "ge2_unseen_flag": _flag_stats(n_unseen >= 2, y, p_iso, r, w),
        "per_col": unseen_per_col,
    }

    # Logical anomaly flags
    ysp = train["years_since_promotion"].to_numpy(dtype=np.float64)
    yac = train["years_at_company"].to_numpy(dtype=np.float64)
    age = train["age"].to_numpy(dtype=np.float64)
    twy = train["total_working_years"].to_numpy(dtype=np.float64)
    comm = train["commute_minutes"].to_numpy(dtype=np.float64)
    wm = train["work_mode"].astype(str).to_numpy()

    anomalies = {
        "ysp_gt_yac": _flag_stats(ysp > yac, y, p_iso, r, w),
        "age_minus_yac_lt_18": _flag_stats((age - yac) < 18, y, p_iso, r, w),
        "twy_gt_age_minus_15": _flag_stats(twy > (age - 15), y, p_iso, r, w),
        "twy_gt_age_minus_18": _flag_stats(twy > (age - 18), y, p_iso, r, w),
        "yac_gt_twy": _flag_stats(yac > twy, y, p_iso, r, w),
        "any_tenure_anomaly": _flag_stats(
            (ysp > yac) | ((age - yac) < 18) | (twy > (age - 15)) | (yac > twy), y, p_iso, r, w
        ),
    }
    for mode in ("Remote", "Hybrid", "Onsite"):
        for cond_name, cmask in (("le12", comm <= 12), ("gt12", comm > 12)):
            anomalies[f"wm_{mode}_comm_{cond_name}"] = _flag_stats((wm == mode) & cmask, y, p_iso, r, w)

    # monthly_income modulo digits & exact frequency
    mi = train["monthly_income"].to_numpy(dtype=np.int64)
    mi_te = test["monthly_income"].to_numpy(dtype=np.int64)
    mi_vc = pd.Series(np.concatenate([mi, mi_te])).value_counts()
    mi_freq = pd.Series(mi).map(mi_vc).to_numpy(dtype=np.int64)

    mi_checks = {}
    for mod in (10, 100, 500, 1000):
        mi_checks[f"mod{mod}_eq0"] = _flag_stats((mi % mod) == 0, y, p_iso, r, w)
        # Full chi2 across residue classes with n >= 20
        rem = mi % mod
        sr = np.bincount(rem, weights=r, minlength=mod)
        sw = np.bincount(rem, weights=w, minlength=mod)
        cnt = np.bincount(rem, minlength=mod)
        ok = (cnt >= 20) & (sw > 0)
        dof = int(ok.sum()) - 1
        chi2 = float(np.sum(sr[ok] ** 2 / sw[ok]))
        z_c = (chi2 - dof) / math.sqrt(max(2.0 * dof, 1.0)) if dof > 0 else 0.0
        mi_checks[f"mod{mod}_chi2"] = {"dof": dof, "chi2_per_dof": chi2 / max(dof, 1), "z_chi2": z_c, "p": float(stats.chi2.sf(chi2, max(dof, 1)))}

    mi_checks["freq_eq_1"] = _flag_stats(mi_freq == 1, y, p_iso, r, w)
    mi_checks["freq_2_to_9"] = _flag_stats((mi_freq >= 2) & (mi_freq <= 9), y, p_iso, r, w)
    mi_checks["freq_10_to_99"] = _flag_stats((mi_freq >= 10) & (mi_freq <= 99), y, p_iso, r, w)
    mi_checks["freq_ge_100"] = _flag_stats(mi_freq >= 100, y, p_iso, r, w)
    mi_checks["pinned_min_1500"] = _flag_stats(mi == mi.min(), y, p_iso, r, w)
    mi_checks["log_freq_eval"] = irls_oof_eval(np.log1p(mi_freq), y, r, w, z_base, folds, base_auc)

    # Joint surprise S(x) & interactions
    nll_c = nll - nll.mean()
    nll_nomi_c = nll_no_mi - nll_no_mi.mean()
    surprise_eval = {
        "nll": irls_oof_eval(nll_c, y, r, w, z_base, folds, base_auc),
        "nll_no_mi": irls_oof_eval(nll_nomi_c, y, r, w, z_base, folds, base_auc),
        "nll_x_logit_piso": irls_oof_eval(nll_c * z_iso, y, r, w, z_base, folds, base_auc),
        "nll_nomi_x_logit_piso": irls_oof_eval(nll_nomi_c * z_iso, y, r, w, z_base, folds, base_auc),
        "log_psyn_porig": irls_oof_eval(log_psyn_porig, y, r, w, z_base, folds, base_auc),
        "log_psyn_porig_x_logit": irls_oof_eval((log_psyn_porig - log_psyn_porig.mean()) * z_iso, y, r, w, z_base, folds, base_auc),
        "nll_mean": float(nll.mean()),
        "nll_std": float(nll.std()),
    }
    # NLL deciles
    dec = pd.qcut(nll, 10, labels=False)
    surprise_eval["nll_deciles"] = {str(d): _flag_stats(dec == d, y, p_iso, r, w) for d in range(10)}

    # Gather all flag |z| to find strongest
    all_flags = {f"anom:{k}": v for k, v in anomalies.items()}
    for k, v in mi_checks.items():
        if "z" in v:
            all_flags[f"mi:{k}"] = v
    for k, v in unseen_per_col.items():
        all_flags[f"unseen:{k}"] = v
    top_flag = max(((abs(v["z"]), k, v["z"], v["p"]) for k, v in all_flags.items() if v.get("n", 0) > 0), default=(0, "", 0, 1))

    elapsed = time.time() - t0
    log(
        f"H4 done in {elapsed:.1f}s | strongest flag: {top_flag[1]} z={top_flag[2]:+.2f} (p={top_flag[3]:.3g}) "
        f"| nll z={surprise_eval['nll']['z_score']:+.2f} | nll*logit z={surprise_eval['nll_x_logit_piso']['z_score']:+.2f} "
        f"| log_psyn_porig z={surprise_eval['log_psyn_porig']['z_score']:+.2f}"
    )
    return {
        "elapsed_s": elapsed,
        "unseen": unseen_eval,
        "anomalies": anomalies,
        "monthly_income": mi_checks,
        "surprise": surprise_eval,
    }


def _nested_residual_te_eval(
    codes: np.ndarray,
    n_cats: int,
    y: np.ndarray,
    r: np.ndarray,
    w: np.ndarray,
    z_base: np.ndarray,
    folds: np.ndarray,
    inner_folds_map: dict[int, np.ndarray],
    base_auc: float,
    m_vals: tuple[int, ...] = (5, 20, 100),
) -> dict[str, Any]:
    """Strictly leak-free residual TE + inner-5-fold alpha tuning."""
    # Precompute per-fold sums for ultra-fast OOF calculation
    sr_f = np.zeros((5, n_cats), dtype=np.float64)
    cn_f = np.zeros((5, n_cats), dtype=np.float64)
    for k in range(5):
        m_k = folds == k
        sr_f[k] = np.bincount(codes[m_k], weights=r[m_k], minlength=n_cats)
        cn_f[k] = np.bincount(codes[m_k], minlength=n_cats)
    sr_tot = sr_f.sum(axis=0)
    sw_tot = np.bincount(codes, weights=w, minlength=n_cats)
    cn_tot = cn_f.sum(axis=0)

    # Global chi2 dispersion on n >= 20
    ok = (cn_tot >= 20) & (sw_tot > 0)
    dof = int(ok.sum())
    chi2 = float(np.sum(sr_tot[ok] ** 2 / sw_tot[ok])) if dof > 0 else 0.0
    z_chi2 = (chi2 - dof) / math.sqrt(max(2.0 * dof, 1.0)) if dof > 0 else 0.0

    # Inner-fold sums (done inside loop per outer fold)
    res_m = {}
    for m in m_vals:
        te_oof = np.zeros(len(y), dtype=np.float64)
        pred_step = np.zeros(len(y), dtype=np.float64)
        alphas = []
        for k in range(5):
            va = folds == k
            sr_tr = sr_tot - sr_f[k]
            cn_tr = cn_tot - cn_f[k]
            te_map = sr_tr / (cn_tr + m)
            te_oof[va] = te_map[codes[va]]

            # Inner-5-fold TE on train folds to choose alpha strictly leak-free
            tr_idx = np.flatnonzero(~va)
            inf = inner_folds_map[k]
            c_tr = codes[tr_idx]
            r_tr = r[tr_idx]
            w_tr = w[tr_idx]
            te_in = np.zeros(len(tr_idx), dtype=np.float64)
            for j in range(5):
                ij = inf == j
                sr_j = np.bincount(c_tr[ij], weights=r_tr[ij], minlength=n_cats)
                cn_j = np.bincount(c_tr[ij], minlength=n_cats)
                te_in[ij] = (sr_tr - sr_j)[c_tr[ij]] / ((cn_tr - cn_j)[c_tr[ij]] + m)
            # Fit 1D IRLS slope alpha (clipped >= 0 since TE is already oriented toward r)
            den = float(np.dot(te_in * te_in, w_tr)) + 1.0
            alpha = max(0.0, float(np.dot(te_in, r_tr)) / den)
            alphas.append(alpha)
            pred_step[va] = alpha * te_oof[va]

        corr_r = float(np.corrcoef(te_oof, r)[0, 1]) if te_oof.std() > 1e-12 else 0.0
        z_r = corr_r * math.sqrt(len(r) - 2)
        p_r = float(2.0 * stats.norm.sf(abs(z_r)))
        auc_oof = float(roc_auc_score(y, z_base + pred_step))
        res_m[str(m)] = {
            "corr_r": corr_r,
            "z_r": z_r,
            "p_r": p_r,
            "alpha_mean": float(np.mean(alphas)),
            "delta_auc_oof": auc_oof - base_auc,
        }

    return {
        "n_unique": int(n_cats),
        "bins_ge20": dof,
        "chi2_per_dof": chi2 / max(dof, 1),
        "z_chi2": z_chi2,
        "m_results": res_m,
    }


def run_h5(ctx: dict[str, Any]) -> dict[str, Any]:
    log("=== H5: Higher-order (3-way & 4-way) exact discrete interactions on r ===")
    t0 = time.time()
    train = ctx["train"]
    y, r, w, z_base, folds, base_auc = (
        ctx["y"], ctx["r"], ctx["w"], ctx["z_iso_tie"], ctx["folds"], ctx["info"]["tie_auc"]
    )

    # Precompute helper discrete series
    aux = pd.DataFrame(index=train.index)
    aux["commute_le12"] = (train["commute_minutes"] <= 12).astype(np.int8)
    aux["overtime_bin5"] = (train["overtime_hours_per_week"] // 5).astype(np.int16)
    aux["monthly_income_bin50"] = pd.qcut(train["monthly_income"], 50, labels=False, duplicates="drop").astype(np.int16)
    aux["mi_lead3"] = train["monthly_income"].astype(int).astype(str).str[:3]
    aux["burnout_int"] = np.floor(train["burnout_score"]).astype(np.int8)
    aux["engagement_int"] = np.floor(train["engagement_score"]).astype(np.int8)
    aux["manager_support_int"] = np.floor(train["manager_support_score"]).astype(np.int8)
    aux["work_life_balance_int"] = np.floor(train["work_life_balance_score"]).astype(np.int8)

    def get_col(name: str) -> pd.Series:
        return aux[name] if name in aux.columns else train[name]

    # Precompute inner 5-fold splits for each outer fold
    inner_folds_map = {}
    for k in range(5):
        tr_idx = np.flatnonzero(folds != k)
        skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + k)
        inf = np.zeros(len(tr_idx), dtype=np.int8)
        for j, (_, va_i) in enumerate(skf_in.split(tr_idx, y[tr_idx])):
            inf[va_i] = j
        inner_folds_map[k] = inf

    tuples = [
        ("burn × eng × mgr", ["burnout_score", "engagement_score", "manager_support_score"]),
        ("burn × eng × overtime", ["burnout_score", "engagement_score", "overtime_hours_per_week"]),
        ("burn × eng × wlb", ["burnout_score", "engagement_score", "work_life_balance_score"]),
        ("burn × eng × hike", ["burnout_score", "engagement_score", "salary_hike_pct"]),
        ("burn × eng × ysp", ["burnout_score", "engagement_score", "years_since_promotion"]),
        ("burn × eng × perf", ["burnout_score", "engagement_score", "performance_rating"]),
        ("burn × eng × work_mode", ["burnout_score", "engagement_score", "work_mode"]),
        ("burn × eng × ai_risk", ["burnout_score", "engagement_score", "perceived_ai_job_risk"]),
        ("burn × mgr × wlb", ["burnout_score", "manager_support_score", "work_life_balance_score"]),
        ("eng × mgr × wlb", ["engagement_score", "manager_support_score", "work_life_balance_score"]),
        ("comm_le12 × mode × ot_bin5", ["commute_le12", "work_mode", "overtime_bin5"]),
        ("comm_le12 × mode × overtime", ["commute_le12", "work_mode", "overtime_hours_per_week"]),
        ("comm_le12 × mode × job_role", ["commute_le12", "work_mode", "job_role"]),
        ("ysp × yac × job_level", ["years_since_promotion", "years_at_company", "job_level"]),
        ("hike × perf × last_review", ["salary_hike_pct", "performance_rating", "last_review_score"]),
        ("dept × job_role × job_level", ["department", "job_role", "job_level"]),
        ("role × mode × mi_bin50", ["job_role", "work_mode", "monthly_income_bin50"]),
        ("mi_lead3 × role × job_level", ["mi_lead3", "job_role", "job_level"]),
        ("4W: burn_i × eng_i × mgr_i × wlb_i", ["burnout_int", "engagement_int", "manager_support_int", "work_life_balance_int"]),
        ("4W: burn_i × eng_i × mode × perf", ["burnout_int", "engagement_int", "work_mode", "performance_rating"]),
        ("4W: burn_i × eng_i × ot_b5 × mode", ["burnout_int", "engagement_int", "overtime_bin5", "work_mode"]),
        ("4W: role × perf × mode × stock", ["job_role", "performance_rating", "work_mode", "stock_option_level"]),
    ]

    results = {}
    for label, cols in tuples:
        df_sub = pd.DataFrame({c: get_col(c) for c in cols})
        codes = df_sub.groupby(cols, sort=False).ngroup().to_numpy(dtype=np.int32)
        n_cats = int(codes.max()) + 1
        res = _nested_residual_te_eval(codes, n_cats, y, r, w, z_base, folds, inner_folds_map, base_auc)
        results[label] = res
        best_m = max(res["m_results"].items(), key=lambda kv: kv[1]["z_r"])
        log(
            f"  H5 {label:36s} | nu={n_cats:6d} | z_chi2={res['z_chi2']:+6.2f} "
            f"| best m={best_m[0]:>3s}: z_r={best_m[1]['z_r']:+5.2f}, ΔAUC={best_m[1]['delta_auc_oof']:+.6f}"
        )

    n_tests = len(tuples) * 3
    bonf_p = 0.05 / n_tests
    elapsed = time.time() - t0
    log(f"H5 done in {elapsed:.1f}s | Bonferroni threshold p < {bonf_p:.2e} ({n_tests} tests)")
    return {"elapsed_s": elapsed, "n_tests": n_tests, "bonferroni_p": bonf_p, "tuples": results}


def run_h6(ctx: dict[str, Any]) -> dict[str, Any]:
    log("=== H6: Exact Bayes-ceiling & latent logit sigma math ===")
    t0 = time.time()
    p_iso = ctx["p_iso"]
    z_iso = ctx["z_iso"]
    p4 = ctx["p4"]
    base_rate = ctx["info"]["pos_rate_train"]

    # (a) Exact expected Bayes-optimal AUC of Bernoulli(p_iso)
    self_bayes_exact = weighted_expected_auc(p_iso, p_iso)
    p4_bayes_exact = weighted_expected_auc(p4, p_iso)
    # 5 Monte Carlo draws for sanity check
    rng = np.random.default_rng(42)
    mc_aucs = []
    for _ in range(5):
        ys = (rng.random(len(p_iso)) < p_iso).astype(np.int8)
        mc_aucs.append(float(roc_auc_score(ys, p_iso)))

    # (b) Solve logit(p_true) = logit(p_iso) + eps - c(sigma) with eps ~ N(0, sigma^2)
    # Use fixed 300k stratified/random subsample with 3 paired antithetic draws for crisp accuracy
    n_mc = 300_000
    idx = rng.choice(len(z_iso), size=n_mc, replace=False)
    z_sub = z_iso[idx]
    eps_std = rng.standard_normal(n_mc)

    sub_self_bayes = weighted_expected_auc(z_sub, special.expit(z_sub))

    def eval_sigma(sigma: float, variance_preserving: bool = False) -> dict[str, float]:
        if sigma <= 1e-9:
            return {"bayes_auc": sub_self_bayes, "eps_solo_auc": 0.5, "c": 0.0, "obs_auc": sub_self_bayes, "ll": ctx["info"]["iso_logloss"]}
        a = math.sqrt(1.0 + 3.0 * sigma * sigma / (math.pi ** 2)) if variance_preserving else 1.0
        raw = a * z_sub + sigma * eps_std

        def f_c(c: float) -> float:
            return float(special.expit(raw - c).mean()) - base_rate

        c_opt = optimize.brentq(f_c, -10.0, 10.0, xtol=1e-7)
        zt = raw - c_opt
        pt = special.expit(zt)
        b_auc = weighted_expected_auc(zt, pt)
        e_auc = weighted_expected_auc(eps_std, pt)
        o_auc = weighted_expected_auc(z_sub, pt)
        ll = float(-np.mean(pt * np.log(np.clip(pt, 1e-12, 1.0)) + (1 - pt) * np.log(np.clip(1 - pt, 1e-12, 1.0))))
        return {"bayes_auc": b_auc, "eps_solo_auc": e_auc, "obs_auc": o_auc, "c": c_opt, "a": a, "ll": ll}

    targets = [0.8385, 0.8400, 0.8405, 0.84164, 0.8450, 0.8489, 0.8500]
    sigma_table_additive = []
    sigma_table_vp = []
    logistic_var = (math.pi ** 2) / 3.0
    z_var = float(np.var(z_iso))

    for vp, out_list in ((False, sigma_table_additive), (True, sigma_table_vp)):
        for tgt in targets:
            # Shift target by tiny subsample offset so sigma=0 matches full self_bayes_exact
            tgt_eff = tgt + (sub_self_bayes - self_bayes_exact)
            if tgt_eff <= sub_self_bayes:
                continue
            lo, hi = 0.0, 2.5
            while eval_sigma(hi, vp)["bayes_auc"] < tgt_eff and hi < 6.0:
                hi *= 1.5
            sig = optimize.brentq(lambda s: eval_sigma(s, vp)["bayes_auc"] - tgt_eff, lo, hi, xtol=1e-4)
            st = eval_sigma(sig, vp)
            out_list.append(
                {
                    "target_auc": tgt,
                    "sigma_latent": sig,
                    "sigma_over_z_std": sig / math.sqrt(z_var),
                    "var_share_of_total": (sig * sig) / (z_var + sig * sig + logistic_var),
                    "var_share_of_unexplained": (sig * sig) / logistic_var,
                    "eps_solo_auc": st["eps_solo_auc"],
                    "obs_auc_p_iso": st["obs_auc"],
                    "true_bayes_ll": st["ll"],
                    "delta_ll_vs_iso": st["ll"] - ctx["info"]["iso_logloss"],
                }
            )

    elapsed = time.time() - t0
    log(
        f"H6 done in {elapsed:.1f}s | exact self-Bayes={self_bayes_exact:.6f} "
        f"(MC mean={np.mean(mc_aucs):.6f}±{np.std(mc_aucs):.6f})"
    )
    for row in sigma_table_additive:
        log(
            f"  [add] target={row['target_auc']:.5f} -> sigma={row['sigma_latent']:.4f} "
            f"(solo AUC={row['eps_solo_auc']:.4f}, ΔLL={row['delta_ll_vs_iso']:+.5f}, obs_AUC={row['obs_auc_p_iso']:.5f})"
        )
    return {
        "elapsed_s": elapsed,
        "self_bayes_exact": self_bayes_exact,
        "p4_rank_bayes_exact": p4_bayes_exact,
        "mc_self_bayes_mean": float(np.mean(mc_aucs)),
        "mc_self_bayes_std": float(np.std(mc_aucs)),
        "z_iso_std": float(math.sqrt(z_var)),
        "z_iso_var": z_var,
        "logistic_noise_std": float(math.sqrt(logistic_var)),
        "logistic_noise_var": logistic_var,
        "additive_model": sigma_table_additive,
        "variance_preserving_model": sigma_table_vp,
    }


def _unwrap(obj: Any, *attrs: str) -> list[Any]:
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    for a in attrs:
        v = getattr(obj, a, None)
        if v is not None:
            return list(v)
    return list(obj) if hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, dict)) else []


def _s(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat()
    return str(v)


def run_h7() -> dict[str, Any]:
    log("=== H7: Fresh Kaggle read-only recon (0 submissions) ===")
    t0 = time.time()
    out: dict[str, Any] = {"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()

        # Leaderboard (read-only download to gitignored models/lb)
        lb_dir = ROOT / "models" / "lb"
        lb_dir.mkdir(parents=True, exist_ok=True)
        zip_path = lb_dir / f"{COMP}.zip"
        if zip_path.exists():
            zip_path.unlink()
        api.competition_leaderboard_download(COMP, path=str(lb_dir), quiet=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(csv_name) as f:
                df_lb = pd.read_csv(f)
        df_lb["Score_f"] = pd.to_numeric(df_lb["Score"], errors="coerce")
        df_lb = df_lb.sort_values(["Score_f", "Rank"], ascending=[False, True]).reset_index(drop=True)
        me = df_lb[df_lb["TeamName"].astype(str).str.contains("Akhil|Vydyula", case=False, na=False)]
        cols_keep = [c for c in ("Rank", "TeamName", "Score", "SubmissionDate", "SubmissionCount") if c in df_lb.columns]
        out["leaderboard"] = {
            "total_teams": int(len(df_lb)),
            "count_ge_0.84000": int((df_lb["Score_f"] >= 0.84000 - 1e-9).sum()),
            "count_gt_0.83918": int((df_lb["Score_f"] > 0.83918 + 1e-9).sum()),
            "count_gt_0.83907": int((df_lb["Score_f"] > 0.83907 + 1e-9).sum()),
            "top15": df_lb.head(15)[cols_keep].to_dict(orient="records"),
            "me": me[cols_keep].to_dict(orient="records"),
        }

        # Kernels
        def kdict(k: Any) -> dict[str, Any]:
            return {
                "ref": _s(getattr(k, "ref", "")),
                "title": _s(getattr(k, "title", "")),
                "author": _s(getattr(k, "author", "")),
                "lastRunTime": _s(getattr(k, "last_run_time", None) or getattr(k, "lastRunTime", "")),
                "totalVotes": int(getattr(k, "total_votes", None) or getattr(k, "totalVotes", 0) or 0),
                "bestPublicScore": _s(getattr(k, "best_public_score", None) or getattr(k, "bestPublicScore", "")),
            }

        k_score = _unwrap(api.kernels_list(competition=COMP, sort_by="scoreDescending", page_size=12, page=1), "kernels", "items")
        k_run = _unwrap(api.kernels_list(competition=COMP, sort_by="dateRun", page_size=12, page=1), "kernels", "items")
        out["kernels_top_score"] = [kdict(k) for k in k_score[:10]]
        out["kernels_recent_run"] = [kdict(k) for k in k_run[:10]]

        # Datasets
        def ddict(d: Any) -> dict[str, Any]:
            return {
                "ref": _s(getattr(d, "ref", "")),
                "title": _s(getattr(d, "title", "")),
                "lastUpdated": _s(getattr(d, "last_updated", None) or getattr(d, "lastUpdated", "")),
                "totalBytes": int(getattr(d, "total_bytes", None) or getattr(d, "totalBytes", 0) or 0),
                "voteCount": int(getattr(d, "vote_count", None) or getattr(d, "voteCount", 0) or 0),
            }

        ds_s6 = _unwrap(api.dataset_list(search="s6e12", sort_by="updated", page=1), "datasets", "items")[:12]
        ds_ea = _unwrap(api.dataset_list(search="employee_attrition", sort_by="updated", page=1), "datasets", "items")[:10]
        ds_ea2 = _unwrap(api.dataset_list(search="employee attrition 2026", sort_by="updated", page=1), "datasets", "items")[:10]
        seen_ds = set()
        merged_ds = []
        for d in ds_s6 + ds_ea + ds_ea2:
            dd = ddict(d)
            if dd["ref"] not in seen_ds:
                seen_ds.add(dd["ref"])
                merged_ds.append(dd)
        out["datasets"] = merged_ds

        # Optional discussion check on 0.84+ thread 769820 and recent topics
        try:
            if hasattr(api, "competition_list_topics"):
                tp = api.competition_list_topics(COMP, sort_by="recent", page_size=10)
                t_items = _unwrap(tp, "topics", "items")
                out["recent_topics"] = [
                    {
                        "id": _s(getattr(t, "id", "")),
                        "title": _s(getattr(t, "title", "")),
                        "commentCount": int(getattr(t, "comment_count", None) or getattr(t, "commentCount", 0) or 0),
                        "votes": int(getattr(t, "votes", None) or 0),
                    }
                    for t in t_items[:10]
                ]
        except Exception as exc:
            out["recent_topics_error"] = str(exc)

        out["status"] = "ok"
        log(
            f"H7 done in {time.time() - t0:.1f}s | teams={out['leaderboard']['total_teams']} "
            f"| #1={out['leaderboard']['top15'][0]['Score']} | >=0.84: {out['leaderboard']['count_ge_0.84000']} "
            f"| me={out['leaderboard']['me']}"
        )
    except Exception as exc:
        out["status"] = "error"
        out["error"] = repr(exc)
        log(f"H7 error: {exc!r}")

    out["elapsed_s"] = time.time() - t0
    return out


def main() -> None:
    t_all = time.time()
    ctx = load_baseline()
    results = {
        "baseline": ctx["info"],
        "H1": run_h1(ctx),
        "H2": run_h2(ctx),
        "H3": run_h3(ctx),
        "H4": run_h4(ctx),
        "H5": run_h5(ctx),
        "H6": run_h6(ctx),
        "H7": run_h7(),
        "total_elapsed_s": time.time() - t_all,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    log(f"ALL DONE in {results['total_elapsed_s']:.1f}s -> saved {OUT_JSON}")


if __name__ == "__main__":
    main()
