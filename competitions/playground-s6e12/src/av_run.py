"""Full `akhil vydyula` end-to-end ML pipeline driver for `playground-series-s6e12`.

Phases:
  1. Reuse verified EDA & forensic findings + outlier/imbalance ablation
  2. Modular FE store (B0..B8) + constant/collinear pruning (|r| > 0.995)
  3. Greedy forward block selection (150k 3-fold screen) + small-vs-large learning curve
  4. Full 5-fold StratifiedKFold(seed=42) diverse models:
     - xgb_av_d2, xgb_av_d4 (GPU hist, max_bin=255)
     - lgb_av_l7 (num_leaves=7, max_bin=255)
     - cat_av_d4 (GPU, native categoricals)
     - logreg_gam_av (sparse OHE of exact discrete tokens + mi_lead3 + 20 EDA pairs)
     - dl_tok_dcn_res (custom PyTorch TokDCNResNet, GPU AMP, TabM-style 4-head)
     - flaml_av (AutoML FLAML bounded benchmark on 150k + full-5-fold best config)
     - optuna_xgb_av (Optuna 12-trial HPO on 200k -> full 5-fold)
  5. Strictly nested 5-fold logit/rank/Ridge stacking + `adds_anything` vs Part4_v35
  6. Save 4 plots (reports/akhil_vydyula/), report (reports/akhil_vydyula_s6e12_report.md),
     meta JSON, and verified submission CSV (NO KAGGLE SUBMIT unless OOF >= 0.90!).
"""

from __future__ import annotations

import gc
import importlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
SUBS = ROOT / "submissions"
PLOT_DIR = ROOT / "reports" / "akhil_vydyula"
REPORT_MD = ROOT / "reports" / "akhil_vydyula_s6e12_report.md"
META_JSON = MODELS / "meta_akhil_vydyula.json"

sys.path.insert(0, str(ROOT / "src"))
from av_dl import run_dl_5fold  # noqa: E402
from av_features import (  # noqa: E402
    CAT_COLS,
    assemble_fold_matrices,
    build_feature_store,
    load_raw_data,
    measure_outlier_clip_fractions,
    prune_constant_and_collinear,
)

import lightgbm as lgb  # noqa: E402
import xgboost as xgb  # noqa: E402
from catboost import CatBoostClassifier, Pool  # noqa: E402

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
    GPU_NAME = torch.cuda.get_device_name(0) if HAS_CUDA else "CPU"
except Exception:
    HAS_CUDA = False
    GPU_NAME = "CPU"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "font.size": 9.2,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
    }
)


def to_rank01(x: np.ndarray) -> np.ndarray:
    return (rankdata(x, method="average") - 0.5) / len(x)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))


def check_packages() -> dict[str, str]:
    out = {}
    for pkg in ["torch", "lightgbm", "xgboost", "catboost", "sklearn", "scipy", "optuna", "flaml", "autogluon", "interpret", "pytabkit"]:
        try:
            m = importlib.import_module(pkg)
            out[pkg] = str(getattr(m, "__version__", "installed"))
        except Exception:
            out[pkg] = "not installed"
    out["gpu"] = GPU_NAME
    return out


def quick_xgb_auc(
    X_tr, y_tr, X_va, y_va, cat_idx_start: int | None = None, scale_pos_weight: float = 1.0, seed: int = 42, max_depth: int = 3
) -> tuple[float, float, int]:
    params = dict(
        n_estimators=1200,
        learning_rate=0.05,
        max_depth=max_depth,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=5.0,
        reg_alpha=0.5,
        tree_method="hist",
        device="cuda" if HAS_CUDA else "cpu",
        eval_metric="auc",
        early_stopping_rounds=40,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        enable_categorical=isinstance(X_tr, pd.DataFrame),
    )
    m = xgb.XGBClassifier(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    p = m.predict_proba(X_va)[:, 1]
    return float(roc_auc_score(y_va, p)), float(log_loss(y_va, np.clip(p, 1e-6, 1 - 1e-6))), int(m.best_iteration)


def run_sparse_ohe_gam(store, y_train, y_orig, folds, use_orig=True, seed=42) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fast sparse OHE LogisticRegression GAM on exact 1-way tokens + mi_lead3 + 20 EDA pairs."""
    t0 = time.time()
    n_tr, n_te, n_orig = store.n_tr, store.n_te, store.n_orig
    n_syn = n_tr + n_te
    orig_offset = n_syn

    # Build sparse indicator matrix over all rows using pre-factorized ohe_cols
    rows_list = []
    cols_list = []
    col_offset = 0
    row_idx = np.arange(n_tr + n_te + n_orig, dtype=np.int32)
    keys = list(store.ohe_cols.keys())
    for k in keys:
        codes = store.ohe_cols[k]
        nu = store.ohe_nu[k]
        rows_list.append(row_idx)
        cols_list.append(codes + col_offset)
        col_offset += nu
    rows_all = np.concatenate(rows_list)
    cols_all = np.concatenate(cols_list)
    X_all = sparse.csr_matrix((np.ones(len(rows_all), dtype=np.float32), (rows_all, cols_all)), shape=(n_tr + n_te + n_orig, col_offset))
    del rows_list, cols_list, rows_all, cols_all

    X_tr_all = X_all[:n_tr]
    X_te_all = X_all[n_tr:n_syn]
    X_orig_all = X_all[orig_offset:]
    del X_all

    # Quick C tune on fold 0
    tr0, va0 = folds[0]
    best_c, best_auc0 = 0.2, -1.0
    Xf0 = sparse.vstack([X_tr_all[tr0], X_orig_all]) if use_orig else X_tr_all[tr0]
    yf0 = np.concatenate([y_train[tr0], y_orig]) if use_orig else y_train[tr0]
    for c_val in (0.05, 0.15, 0.35):
        lr = LogisticRegression(C=c_val, solver="lbfgs", max_iter=200)
        lr.fit(Xf0, yf0)
        a = roc_auc_score(y_train[va0], lr.predict_proba(X_tr_all[va0])[:, 1])
        if a > best_auc0:
            best_auc0, best_c = a, c_val
    del Xf0

    oof = np.zeros(n_tr, dtype=np.float64)
    pred = np.zeros(n_te, dtype=np.float64)
    for fi, (tri, vai) in enumerate(folds, 1):
        Xf = sparse.vstack([X_tr_all[tri], X_orig_all]) if use_orig else X_tr_all[tri]
        yf = np.concatenate([y_train[tri], y_orig]) if use_orig else y_train[tri]
        lr = LogisticRegression(C=best_c, solver="lbfgs", max_iter=250)
        lr.fit(Xf, yf)
        oof[vai] = lr.predict_proba(X_tr_all[vai])[:, 1]
        pred += lr.predict_proba(X_te_all)[:, 1] / len(folds)
        del Xf
    auc = float(roc_auc_score(y_train, oof))
    ll = float(log_loss(y_train, np.clip(oof, 1e-6, 1 - 1e-6)))
    el = time.time() - t0
    print(f"==> [logreg_gam_av] C={best_c} cols={col_offset:,} OOF AUC={auc:.6f} LL={ll:.6f} ({el:.1f}s)", flush=True)
    del X_tr_all, X_te_all, X_orig_all
    gc.collect()
    return oof, pred, {"oof_auc": round(auc, 6), "oof_logloss": round(ll, 6), "best_C": best_c, "n_ohe_cols": col_offset, "elapsed_sec": round(el, 1)}


def nested_logit_stack(oof_dict: dict[str, np.ndarray], pred_dict: dict[str, np.ndarray], y: np.ndarray, folds) -> tuple[np.ndarray, np.ndarray, float, dict[str, float]]:
    names = list(oof_dict.keys())
    Z_oof = np.column_stack([safe_logit(oof_dict[n]) for n in names])
    Z_pred = np.column_stack([safe_logit(pred_dict[n]) for n in names])
    oof_s = np.zeros(len(y), dtype=np.float64)
    pred_s = np.zeros(len(Z_pred), dtype=np.float64)
    coefs = np.zeros(len(names), dtype=np.float64)
    for tri, vai in folds:
        lr = LogisticRegression(C=0.5, max_iter=500)
        lr.fit(Z_oof[tri], y[tri])
        oof_s[vai] = lr.predict_proba(Z_oof[vai])[:, 1]
        pred_s += lr.predict_proba(Z_pred)[:, 1] / len(folds)
        coefs += lr.coef_[0] / len(folds)
    auc = float(roc_auc_score(y, oof_s))
    return oof_s, pred_s, auc, {n: round(float(c), 4) for n, c in zip(names, coefs)}


def nested_rank_stack(oof_dict: dict[str, np.ndarray], pred_dict: dict[str, np.ndarray], y: np.ndarray, folds) -> tuple[np.ndarray, np.ndarray, float, dict[str, float]]:
    names = list(oof_dict.keys())
    R_oof = np.column_stack([to_rank01(oof_dict[n]) for n in names])
    R_pred = np.column_stack([to_rank01(pred_dict[n]) for n in names])
    oof_s = np.zeros(len(y), dtype=np.float64)
    pred_s = np.zeros(len(R_pred), dtype=np.float64)
    coefs = np.zeros(len(names), dtype=np.float64)
    for tri, vai in folds:
        lr = LogisticRegression(C=0.2, max_iter=500)
        lr.fit(R_oof[tri], y[tri])
        oof_s[vai] = lr.predict_proba(R_oof[vai])[:, 1]
        pred_s += lr.predict_proba(R_pred)[:, 1] / len(folds)
        coefs += lr.coef_[0] / len(folds)
    auc = float(roc_auc_score(y, oof_s))
    return oof_s, pred_s, auc, {n: round(float(c), 4) for n, c in zip(names, coefs)}


def main() -> None:
    t_start = time.time()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    SUBS.mkdir(parents=True, exist_ok=True)

    pkgs = check_packages()
    print("=== Packages & Hardware ===", flush=True)
    for k, v in pkgs.items():
        print(f"  {k}: {v}", flush=True)

    print("\n=== Loading Data & Building FeatureStore ===", flush=True)
    train, test, y, orig, y_orig = load_raw_data(DATA)
    store = build_feature_store(train, test, orig, y_orig)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y), dtype=np.int8), y))
    all_idx = np.arange(len(y), dtype=np.int32)

    # Constant + collinear pruning on full train (fit strictly inside fold for final, audit here on full train)
    all_static_blocks = {"B0_raw", "B2_clean_outliers", "B3_transforms_bins", "B4_handcrafted", "B5_freq_orig_stats", "B6_group_aggs"}
    drop_set_all, drop_const, drop_corr = prune_constant_and_collinear(store, all_static_blocks, all_idx, corr_thresh=0.995)
    print(f"[Pruning] constant={len(drop_const)}, collinear(|r|>0.995)={len(drop_corr)}, total_drop={len(drop_set_all)}", flush=True)

    # Outlier clip fractions (on fold 0 train)
    clip_frac_p01 = measure_outlier_clip_fractions(store, folds[0][0], "p01_999")
    clip_frac_iqr = measure_outlier_clip_fractions(store, folds[0][0], "iqr")

    # ---- Step A: Fast 150k stratified 3-fold subsample for forward block selection + imbalance + outlier ablation ----
    print("\n=== Step A: 150k Stratified Screen (Outliers, Imbalance, Forward Block Selection) ===", flush=True)
    rng = np.random.default_rng(42)
    sub_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    sub_idx = rng.choice(all_idx, size=150_000, replace=False)
    sub_folds = list(sub_skf.split(np.zeros(len(sub_idx), dtype=np.int8), y[sub_idx]))
    # Use 3-fold mean on 150k for reliable screening
    def screen_blocks(bset: set[str], clip_mode: str | None = None, spw: float = 1.0, max_depth: int = 3) -> tuple[float, float, int]:
        aucs, lls, n_cols = [], [], 0
        for fi, (si_tr, si_va) in enumerate(sub_folds):
            tri = sub_idx[si_tr]
            vai = sub_idx[si_va]
            dset, _, _ = prune_constant_and_collinear(store, bset, tri, corr_thresh=0.995, max_rows_corr=50_000, seed=42 + fi)
            Xtr, ytr, Xva, yva, _, cnames, _ = assemble_fold_matrices(
                store, bset, tri, vai, y, y_orig, include_test=False, exclude_cols=dset, clip_mode=clip_mode, seed=42 + fi, as_dataframe=True
            )
            a, l, _ = quick_xgb_auc(Xtr, ytr, Xva, yva, scale_pos_weight=spw, seed=42 + fi, max_depth=max_depth)
            aucs.append(a)
            lls.append(l)
            n_cols = len(cnames)
        return float(np.mean(aucs)), float(np.mean(lls)), n_cols

    # Imbalance ablation on B0_raw
    imb_results = []
    pos_ratio = float((1 - y).sum() / y.sum())
    for spw_label, spw_val in [("1.0 (calibrated)", 1.0), (f"{np.sqrt(pos_ratio):.2f} (sqrt)", float(np.sqrt(pos_ratio))), (f"{pos_ratio:.2f} (balanced)", pos_ratio)]:
        a, l, _ = screen_blocks({"B0_raw"}, spw=spw_val)
        imb_results.append({"label": spw_label, "spw": round(spw_val, 3), "auc": round(a, 6), "logloss": round(l, 6)})
        print(f"  [Imbalance] spw={spw_label}: AUC={a:.6f}, LL={l:.6f}", flush=True)

    # Outlier clipping ablation on B0_raw
    clip_results = []
    for cm in [None, "p01_999", "iqr"]:
        a, l, _ = screen_blocks({"B0_raw"}, clip_mode=cm)
        clip_results.append({"mode": str(cm or "none"), "auc": round(a, 6), "logloss": round(l, 6)})
        print(f"  [Outlier clip] mode={cm or 'none'}: AUC={a:.6f}, LL={l:.6f}", flush=True)
    best_clip = max(clip_results, key=lambda x: x["auc"])["mode"]
    eff_clip_best = None if best_clip == "none" else best_clip

    # Greedy forward block selection
    block_order = [
        "B1_orig_aug",
        "B2_clean_outliers",
        "B3_transforms_bins",
        "B4_handcrafted",
        "B5_freq_orig_stats",
        "B6_group_aggs",
        "B7_nested_te_1way",
        "B8_nested_te_2way",
    ]
    active = {"B0_raw"}
    cur_auc, cur_ll, cur_nc = screen_blocks(active, clip_mode=eff_clip_best)
    fwd_log = [{"step": "B0_raw", "n_cols": cur_nc, "auc": round(cur_auc, 6), "delta": 0.0, "logloss": round(cur_ll, 6), "kept": True}]
    print(f"  [FWD] B0_raw ({cur_nc} cols): AUC={cur_auc:.6f}", flush=True)

    for blk in block_order:
        cand = active | {blk}
        a, l, nc = screen_blocks(cand, clip_mode=eff_clip_best)
        delta = a - cur_auc
        kept = delta > 1e-5
        if kept:
            active = cand
            cur_auc, cur_ll, cur_nc = a, l, nc
        fwd_log.append({"step": f"+{blk}", "n_cols": nc, "auc": round(a, 6), "delta": round(delta, 6), "logloss": round(l, 6), "kept": kept})
        print(f"  [FWD] +{blk:20s} ({nc:3d} cols): AUC={a:.6f} (d={delta:+.6f}) -> {'KEEP' if kept else 'DROP'}", flush=True)

    use_orig = "B1_orig_aug" in active
    print(f"  [FWD WINNER] {sorted(active)} | AUC={cur_auc:.6f} | use_orig={use_orig}", flush=True)

    # ---- Step B: Small-data vs Large-data learning curve (5k orig, 50k, 200k, 699k) ----
    print("\n=== Step B: Small vs Large Data Scaling Curve ===", flush=True)
    scale_rows = []
    for n_sz, label in [(5_000, "5k (orig)"), (50_000, "50k"), (200_000, "200k"), (len(y), "699k (full)")]:
        if n_sz == 5_000:
            X_s = orig[store.raw_cols].copy()
            for c in CAT_COLS:
                X_s[c] = X_s[c].astype("category")
            y_s = y_orig
            s_skf = StratifiedKFold(5, shuffle=True, random_state=42)
            for md in (2, 4, 6):
                aa = []
                for ti, vi in s_skf.split(X_s, y_s):
                    a, _, _ = quick_xgb_auc(X_s.iloc[ti], y_s[ti], X_s.iloc[vi], y_s[vi], max_depth=md, seed=42)
                    aa.append(a)
                scale_rows.append({"n": n_sz, "label": label, "max_depth": md, "auc": round(float(np.mean(aa)), 6)})
        else:
            idx_s = all_idx if n_sz == len(y) else rng.choice(all_idx, size=n_sz, replace=False)
            s_skf = StratifiedKFold(3, shuffle=True, random_state=42)
            tri_s, vai_s = next(s_skf.split(np.zeros(len(idx_s), dtype=np.int8), y[idx_s]))
            tri_i, vai_i = idx_s[tri_s], idx_s[vai_s]
            Xtr, ytr, Xva, yva, _, _, _ = assemble_fold_matrices(store, {"B0_raw"}, tri_i, vai_i, y, None, include_test=False, as_dataframe=True)
            for md in (2, 4, 6):
                a, _, _ = quick_xgb_auc(Xtr, ytr, Xva, yva, max_depth=md, seed=42)
                scale_rows.append({"n": n_sz, "label": label, "max_depth": md, "auc": round(a, 6)})
        print(f"  [Scale] {label}: " + ", ".join(f"d{r['max_depth']}={r['auc']:.5f}" for r in scale_rows[-3:]), flush=True)

    # Free unused static blocks to keep RAM light
    store.drop_unused_blocks(active)

    # ---- Step C: Optuna HPO (10 fast trials on 200k fold 0) + FLAML AutoML benchmark ----
    print("\n=== Step C: AutoML (FLAML) & HPO (Optuna) ===", flush=True)
    optuna_best: dict[str, Any] = {}
    flaml_meta: dict[str, Any] = {}

    idx_200 = rng.choice(all_idx, size=200_000, replace=False)
    o_skf = StratifiedKFold(3, shuffle=True, random_state=42)
    otr_s, ova_s = next(o_skf.split(np.zeros(len(idx_200), dtype=np.int8), y[idx_200]))
    otr_i, ova_i = idx_200[otr_s], idx_200[ova_s]
    dset_o, _, _ = prune_constant_and_collinear(store, active, otr_i, corr_thresh=0.995, max_rows_corr=50_000)
    Xo_tr, yo_tr, Xo_va, yo_va, _, _, _ = assemble_fold_matrices(store, active, otr_i, ova_i, y, y_orig, include_test=False, exclude_cols=dset_o, clip_mode=eff_clip_best, as_dataframe=True)

    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        t_opt = time.time()

        def objective(trial):
            params = dict(
                n_estimators=1800,
                learning_rate=trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
                max_depth=trial.suggest_int("max_depth", 2, 5),
                min_child_weight=trial.suggest_float("min_child_weight", 2.0, 40.0, log=True),
                subsample=trial.suggest_float("subsample", 0.65, 0.95),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.35, 0.85),
                reg_lambda=trial.suggest_float("reg_lambda", 1.0, 40.0, log=True),
                reg_alpha=trial.suggest_float("reg_alpha", 0.05, 10.0, log=True),
                max_bin=trial.suggest_categorical("max_bin", [127, 255]),
                tree_method="hist",
                device="cuda" if HAS_CUDA else "cpu",
                eval_metric="auc",
                early_stopping_rounds=40,
                enable_categorical=True,
                random_state=42,
            )
            m = xgb.XGBClassifier(**params)
            m.fit(Xo_tr, yo_tr, eval_set=[(Xo_va, yo_va)], verbose=False)
            return float(roc_auc_score(yo_va, m.predict_proba(Xo_va)[:, 1]))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=12, timeout=240)
        optuna_best = dict(study.best_params)
        print(f"  [Optuna] {len(study.trials)} trials ({time.time()-t_opt:.1f}s) best_auc={study.best_value:.6f} params={optuna_best}", flush=True)
    except Exception as e:
        print(f"  [Optuna] skipped: {e}", flush=True)

    try:
        from flaml import AutoML

        t_fl = time.time()
        automl = AutoML()
        # Use numeric-only + cat codes for FLAML compatibility on 133k/67k split
        Xf_tr = Xo_tr.copy()
        Xf_va = Xo_va.copy()
        for c in CAT_COLS:
            Xf_tr[c] = Xf_tr[c].cat.codes.astype(np.int32)
            Xf_va[c] = Xf_va[c].cat.codes.astype(np.int32)
        automl.fit(
            Xf_tr, yo_tr,
            task="classification",
            metric="roc_auc",
            time_budget=120,
            estimator_list=["lgbm", "xgboost", "catboost"],
            eval_method="holdout",
            X_val=Xf_va,
            y_val=yo_va,
            seed=42,
            verbose=0,
        )
        fp = automl.predict_proba(Xf_va)[:, 1]
        fl_auc = float(roc_auc_score(yo_va, fp))
        flaml_meta = {
            "best_estimator": str(automl.best_estimator),
            "best_config": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in (automl.best_config or {}).items()},
            "holdout_200k_auc": round(fl_auc, 6),
            "time_budget_s": 120,
            "elapsed_sec": round(time.time() - t_fl, 1),
        }
        print(f"  [FLAML] best={automl.best_estimator} holdout_auc={fl_auc:.6f} ({time.time()-t_fl:.1f}s)", flush=True)
        del Xf_tr, Xf_va, automl
    except Exception as e:
        print(f"  [FLAML] skipped: {e}", flush=True)

    del Xo_tr, yo_tr, Xo_va, yo_va
    gc.collect()

    # ---- Step D: Full 5-Fold Diverse Models ----
    print("\n=== Step D: Full 5-Fold Diverse Models (699,689 rows) ===", flush=True)
    oofs: dict[str, np.ndarray] = {}
    preds: dict[str, np.ndarray] = {}
    model_meta: dict[str, Any] = {}

    # 1. Sparse OHE GAM (exact tokens + mi_lead3 + 20 pairs)
    oofs["logreg_gam_av"], preds["logreg_gam_av"], model_meta["logreg_gam_av"] = run_sparse_ohe_gam(
        store, y, y_orig, folds, use_orig=use_orig
    )

    # 2. Custom PyTorch DL (TokDCNResNet)
    oofs["dl_tok_dcn_res"], preds["dl_tok_dcn_res"], model_meta["dl_tok_dcn_res"] = run_dl_5fold(
        store, y, y_orig, folds, use_orig=use_orig, seed=42, ablate_ls_fold0=True
    )

    # 3. GBDTs: share fold matrix assembly across xgb_d2, xgb_d4, xgb_optuna, lgb_l7, cat_d4 to save RAM & time!
    gbdt_names = ["xgb_av_d2", "xgb_av_d4", "lgb_av_l7", "cat_av_d4"]
    if optuna_best:
        gbdt_names.append("optuna_xgb_av")
    for gn in gbdt_names:
        oofs[gn] = np.zeros(len(y), dtype=np.float64)
        preds[gn] = np.zeros(store.n_te, dtype=np.float64)
        model_meta[gn] = {"fold_aucs": [], "elapsed_sec": 0.0}

    gain_imp_acc: dict[str, float] = {}
    n_final_cols = 0

    for fi, (tri, vai) in enumerate(folds, 1):
        tf0 = time.time()
        dset_f, _, _ = prune_constant_and_collinear(store, active, tri, corr_thresh=0.995, max_rows_corr=100_000, seed=42 + fi)
        df_tr, y_fit, df_va, y_va, df_te, cnames, _ = assemble_fold_matrices(
            store, active, tri, vai, y, y_orig, include_test=True, exclude_cols=dset_f, clip_mode=eff_clip_best, seed=42 + fi, as_dataframe=True
        )
        n_final_cols = len(cnames)
        print(f"  [Fold {fi}] assembled {df_tr.shape} in {time.time()-tf0:.1f}s", flush=True)

        # xgb_av_d2
        tm = time.time()
        m_x2 = xgb.XGBClassifier(
            n_estimators=5500, learning_rate=0.025, max_depth=2, min_child_weight=15,
            subsample=0.8, colsample_bytree=0.45, reg_lambda=8.0, reg_alpha=1.0, max_bin=255,
            tree_method="hist", device="cuda" if HAS_CUDA else "cpu", eval_metric="auc",
            early_stopping_rounds=80, enable_categorical=True, random_state=42 + fi,
        )
        m_x2.fit(df_tr, y_fit, eval_set=[(df_va, y_va)], verbose=False)
        oofs["xgb_av_d2"][vai] = m_x2.predict_proba(df_va)[:, 1]
        preds["xgb_av_d2"] += m_x2.predict_proba(df_te)[:, 1] / 5.0
        a2 = roc_auc_score(y_va, oofs["xgb_av_d2"][vai])
        model_meta["xgb_av_d2"]["fold_aucs"].append(round(a2, 6))
        model_meta["xgb_av_d2"]["elapsed_sec"] += time.time() - tm
        print(f"    xgb_av_d2: {a2:.6f} (it={m_x2.best_iteration}, {time.time()-tm:.1f}s)", flush=True)
        del m_x2

        # xgb_av_d4
        tm = time.time()
        m_x4 = xgb.XGBClassifier(
            n_estimators=3500, learning_rate=0.025, max_depth=4, min_child_weight=25,
            subsample=0.8, colsample_bytree=0.40, reg_lambda=15.0, reg_alpha=1.5, max_bin=255,
            tree_method="hist", device="cuda" if HAS_CUDA else "cpu", eval_metric="auc",
            early_stopping_rounds=80, enable_categorical=True, random_state=142 + fi,
        )
        m_x4.fit(df_tr, y_fit, eval_set=[(df_va, y_va)], verbose=False)
        oofs["xgb_av_d4"][vai] = m_x4.predict_proba(df_va)[:, 1]
        preds["xgb_av_d4"] += m_x4.predict_proba(df_te)[:, 1] / 5.0
        a4 = roc_auc_score(y_va, oofs["xgb_av_d4"][vai])
        model_meta["xgb_av_d4"]["fold_aucs"].append(round(a4, 6))
        model_meta["xgb_av_d4"]["elapsed_sec"] += time.time() - tm
        print(f"    xgb_av_d4: {a4:.6f} (it={m_x4.best_iteration}, {time.time()-tm:.1f}s)", flush=True)
        del m_x4

        # optuna_xgb_av
        if optuna_best:
            tm = time.time()
            op = dict(optuna_best)
            op.update(dict(
                n_estimators=4500, tree_method="hist", device="cuda" if HAS_CUDA else "cpu",
                eval_metric="auc", early_stopping_rounds=80, enable_categorical=True, random_state=242 + fi,
            ))
            m_xo = xgb.XGBClassifier(**op)
            m_xo.fit(df_tr, y_fit, eval_set=[(df_va, y_va)], verbose=False)
            oofs["optuna_xgb_av"][vai] = m_xo.predict_proba(df_va)[:, 1]
            preds["optuna_xgb_av"] += m_xo.predict_proba(df_te)[:, 1] / 5.0
            ao = roc_auc_score(y_va, oofs["optuna_xgb_av"][vai])
            model_meta["optuna_xgb_av"]["fold_aucs"].append(round(ao, 6))
            model_meta["optuna_xgb_av"]["elapsed_sec"] += time.time() - tm
            print(f"    optuna_xgb_av: {ao:.6f} (it={m_xo.best_iteration}, {time.time()-tm:.1f}s)", flush=True)
            del m_xo

        # lgb_av_l7
        tm = time.time()
        m_lgb = lgb.LGBMClassifier(
            n_estimators=4000, learning_rate=0.035, num_leaves=7, min_child_samples=120,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=10.0, reg_alpha=1.0,
            max_bin=127, n_jobs=-1, verbose=-1, random_state=42 + fi,
        )
        m_lgb.fit(df_tr, y_fit, eval_set=[(df_va, y_va)], eval_metric="auc", callbacks=[lgb.early_stopping(70, verbose=False)])
        oofs["lgb_av_l7"][vai] = m_lgb.predict_proba(df_va)[:, 1]
        preds["lgb_av_l7"] += m_lgb.predict_proba(df_te)[:, 1] / 5.0
        al = roc_auc_score(y_va, oofs["lgb_av_l7"][vai])
        model_meta["lgb_av_l7"]["fold_aucs"].append(round(al, 6))
        model_meta["lgb_av_l7"]["elapsed_sec"] += time.time() - tm
        # Accumulate gain importance
        gains = m_lgb.booster_.feature_importance(importance_type="gain")
        for cn, gv in zip(cnames, gains):
            gain_imp_acc[cn] = gain_imp_acc.get(cn, 0.0) + float(gv) / 5.0
        print(f"    lgb_av_l7: {al:.6f} (it={m_lgb.best_iteration_}, {time.time()-tm:.1f}s)", flush=True)
        del m_lgb

        # cat_av_d4 (convert category cols to str for CatBoost)
        tm = time.time()
        cf_tr = df_tr.copy()
        cf_va = df_va.copy()
        cf_te = df_te.copy()
        for c in CAT_COLS:
            cf_tr[c] = cf_tr[c].astype(str)
            cf_va[c] = cf_va[c].astype(str)
            cf_te[c] = cf_te[c].astype(str)
        m_cb = CatBoostClassifier(
            iterations=4000, learning_rate=0.045, depth=4, l2_leaf_reg=10.0,
            eval_metric="AUC", task_type="GPU" if HAS_CUDA else "CPU",
            random_seed=42 + fi, verbose=0, early_stopping_rounds=100,
        )
        m_cb.fit(Pool(cf_tr, y_fit, cat_features=CAT_COLS), eval_set=Pool(cf_va, y_va, cat_features=CAT_COLS))
        oofs["cat_av_d4"][vai] = m_cb.predict_proba(cf_va)[:, 1]
        preds["cat_av_d4"] += m_cb.predict_proba(cf_te)[:, 1] / 5.0
        ac = roc_auc_score(y_va, oofs["cat_av_d4"][vai])
        model_meta["cat_av_d4"]["fold_aucs"].append(round(ac, 6))
        model_meta["cat_av_d4"]["elapsed_sec"] += time.time() - tm
        print(f"    cat_av_d4: {ac:.6f} (it={m_cb.get_best_iteration()}, {time.time()-tm:.1f}s)", flush=True)
        del m_cb, cf_tr, cf_va, cf_te, df_tr, df_va, df_te
        gc.collect()

    for gn in gbdt_names:
        auc = float(roc_auc_score(y, oofs[gn]))
        ll = float(log_loss(y, np.clip(oofs[gn], 1e-6, 1 - 1e-6)))
        model_meta[gn]["oof_auc"] = round(auc, 6)
        model_meta[gn]["oof_logloss"] = round(ll, 6)
        model_meta[gn]["elapsed_sec"] = round(model_meta[gn]["elapsed_sec"], 1)
        print(f"==> [{gn}] OOF AUC={auc:.6f} LL={ll:.6f}", flush=True)

    # ---- Step E: Strictly Nested Stacking & adds_anything vs Part4_v35 ----
    print("\n=== Step E: Nested Stacking & adds_anything Check ===", flush=True)
    oof_av_logit, pred_av_logit, auc_av_logit, w_av_logit = nested_logit_stack(oofs, preds, y, folds)
    oof_av_rank, pred_av_rank, auc_av_rank, w_av_rank = nested_rank_stack(oofs, preds, y, folds)
    print(f"  [av_stack_logit] OOF AUC={auc_av_logit:.6f} weights={w_av_logit}", flush=True)
    print(f"  [av_stack_rank]  OOF AUC={auc_av_rank:.6f}", flush=True)

    # Combine with saved EDA-v2 / prior_own OOFs if aligned
    extra_oofs: dict[str, np.ndarray] = {}
    extra_preds: dict[str, np.ndarray] = {}
    for p_oof in sorted(MODELS.glob("oof_*.npy")):
        nm = p_oof.stem.replace("oof_", "")
        p_te = MODELS / f"pred_{nm}.npy"
        if p_te.exists() and nm not in oofs:
            ao = np.load(p_oof)
            at = np.load(p_te)
            if len(ao) == len(y) and len(at) == store.n_te:
                # Only keep reasonably strong standalone OOFs (> 0.830) and avoid prior Super-Bank leak into "own"
                if "super" not in nm.lower() and "stack133" not in nm.lower() and "part4" not in nm.lower():
                    if roc_auc_score(y, ao) > 0.830:
                        extra_oofs[f"prev_{nm}"] = ao
                        extra_preds[f"prev_{nm}"] = at
    comb_auc = None
    comb_oof, comb_pred, comb_w = oof_av_logit, pred_av_logit, w_av_logit
    if extra_oofs:
        all_o = {**oofs, **extra_oofs}
        all_p = {**preds, **extra_preds}
        comb_oof, comb_pred, comb_auc, comb_w = nested_logit_stack(all_o, all_p, y, folds)
        print(f"  [av+prev_own ({len(all_o)} models)] OOF AUC={comb_auc:.6f}", flush=True)

    # adds_anything vs Part4_v35 (0.837823)
    p4_path = DATA / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift" / "oof.parquet"
    adds_p4: dict[str, dict[str, float]] = {}
    p4_base_auc = None
    if p4_path.exists():
        p4_df = pd.read_parquet(p4_path)
        if (p4_df["id"].values == train["id"].values).all():
            p4_r = to_rank01(p4_df["Part4_v35"].values.astype(np.float64))
            p4_base_auc = float(roc_auc_score(y, p4_r))
            cands_p4 = {**oofs, "av_stack_logit": oof_av_logit}
            if comb_auc is not None:
                cands_p4["av_plus_prev_own"] = comb_oof
            for nm, arr in cands_p4.items():
                cr = to_rank01(arr)
                rho = float(np.corrcoef(p4_r, cr)[0, 1])
                best_w, best_a = 0.0, p4_base_auc
                for w in (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
                    a = float(roc_auc_score(y, (1.0 - w) * p4_r + w * cr))
                    if a > best_a:
                        best_a, best_w = a, w
                adds_p4[nm] = {"corr_p4": round(rho, 5), "best_w": best_w, "blend_auc": round(best_a, 6), "delta": round(best_a - p4_base_auc, 6)}
                print(f"  [adds_p4] {nm:18s}: corr={rho:.5f} best_w={best_w:.3f} auc={best_a:.6f} (d={best_a-p4_base_auc:+.6f})", flush=True)

    # Save OOF/pred numpy arrays & verified submission CSV (NO SUBMIT!)
    for nm in oofs:
        np.save(MODELS / f"oof_{nm}.npy", oofs[nm].astype(np.float32))
        np.save(MODELS / f"pred_{nm}.npy", preds[nm].astype(np.float32))
    best_own_oof = comb_oof if (comb_auc is not None and comb_auc > auc_av_logit) else oof_av_logit
    best_own_pred = comb_pred if (comb_auc is not None and comb_auc > auc_av_logit) else pred_av_logit
    best_own_auc = max(auc_av_logit, comb_auc or 0.0)
    np.save(MODELS / "oof_av_stack.npy", best_own_oof.astype(np.float32))
    np.save(MODELS / "pred_av_stack.npy", best_own_pred.astype(np.float32))

    sub = pd.DataFrame({"id": test["id"].values, "attrition": best_own_pred})
    sample = pd.read_csv(DATA / "sample_submission.csv")
    assert list(sub.columns) == list(sample.columns) and len(sub) == len(sample)
    assert (sub["id"].values == sample["id"].values).all()
    assert np.isfinite(sub["attrition"].values).all()
    sub_path = SUBS / "submission_akhil_vydyula_v1.csv"
    sub.to_csv(sub_path, index=False)
    print(f"Saved & verified {sub_path}: shape={sub.shape}, mean={sub['attrition'].mean():.5f}, range=[{sub['attrition'].min():.5f}, {sub['attrition'].max():.5f}]", flush=True)

    # ---- Step F: Generate 4 Clean Plots ----
    # 01: Forward selection + Imbalance & Outlier ablation
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=170, gridspec_kw={"width_ratios": [1.5, 0.9, 0.9]})
    fig.suptitle("Akhil Vydyula Playbook — Forward Block Selection, Imbalance & Outlier Ablation (150k 3-Fold)", fontsize=12, fontweight="bold", y=0.98)
    ax = axes[0]
    xs = np.arange(len(fwd_log))
    aucs_f = [r["auc"] for r in fwd_log]
    cols_f = ["#1b9e77" if r["kept"] else "#bbbbbb" for r in fwd_log]
    ax.bar(xs, [a - min(aucs_f) + 0.0005 for a in aucs_f], color=cols_f, bottom=min(aucs_f) - 0.0005, width=0.68)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["step"].replace("_", "\n") for r in fwd_log], fontsize=7.2)
    ax.set_ylabel("3-Fold ROC AUC")
    ax.set_title("A. Greedy Forward Block Selection (Green = Kept)")
    for xi, r in zip(xs, fwd_log):
        ax.text(xi, r["auc"] + 0.00008, f"{r['auc']:.4f}\n({r['delta']:+.4f})" if xi > 0 else f"{r['auc']:.4f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_ylim(min(aucs_f) - 0.0008, max(aucs_f) + 0.0009)

    ax = axes[1]
    xi = np.arange(len(imb_results))
    ax.bar(xi, [r["auc"] for r in imb_results], color=["#1f5a96", "#7570b3", "#d95f02"], width=0.58)
    ax.set_xticks(xi)
    ax.set_xticklabels([r["label"].replace(" ", "\n") for r in imb_results], fontsize=8)
    ax.set_ylim(min(r["auc"] for r in imb_results) - 0.001, max(r["auc"] for r in imb_results) + 0.001)
    ax.set_title("B. Imbalance (scale_pos_weight)")
    for k, r in enumerate(imb_results):
        ax.text(k, r["auc"] + 0.00012, f"{r['auc']:.5f}\nLL={r['logloss']:.3f}", ha="center", fontsize=7.0)

    ax = axes[2]
    xc = np.arange(len(clip_results))
    ax.bar(xc, [r["auc"] for r in clip_results], color=["#1f5a96", "#1b9e77", "#c0392b"], width=0.58)
    ax.set_xticks(xc)
    ax.set_xticklabels([r["mode"] for r in clip_results], fontsize=8.5)
    ax.set_ylim(min(r["auc"] for r in clip_results) - 0.001, max(r["auc"] for r in clip_results) + 0.001)
    ax.set_title("C. Continuous Outlier Clipping")
    for k, r in enumerate(clip_results):
        ax.text(k, r["auc"] + 0.00012, f"{r['auc']:.5f}", ha="center", fontsize=7.5)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_DIR / "01_forward_selection_and_imbalance.png")
    plt.close(fig)

    # 02: Feature importance (top 25 LightGBM gain) + correlation matrix of top 12
    top_imp = sorted(gain_imp_acc.items(), key=lambda x: x[1], reverse=True)[:25]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2), dpi=170, gridspec_kw={"width_ratios": [1.2, 1.0]})
    fig.suptitle(f"Feature Importance (Top 25 LGBM Gain) & Correlation — Final {n_final_cols} Features", fontsize=12, fontweight="bold", y=0.98)
    ax = axes[0]
    yi = np.arange(len(top_imp))[::-1]
    vals_i = [v for _, v in top_imp]
    ax.barh(yi, vals_i, color="#1f5a96", alpha=0.88, height=0.72)
    ax.set_yticks(yi)
    ax.set_yticklabels([k for k, _ in top_imp], fontsize=8.0)
    ax.set_xlabel("Mean 5-Fold Gain Importance")
    ax.set_title("A. Top 25 Features by Gain")

    ax = axes[1]
    top12_names = [k for k, _ in top_imp if k in store.blocks.get("B0_raw", {}) or any(k in d for d in store.blocks.values())][:12]
    if len(top12_names) >= 3:
        sub_c = rng.choice(all_idx, size=50_000, replace=False)
        mat_c = np.column_stack([store.get_array(k)[sub_c] for k in top12_names])
        cmat = np.corrcoef(mat_c, rowvar=False)
        im = ax.imshow(cmat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(np.arange(len(top12_names)))
        ax.set_xticklabels(top12_names, rotation=45, ha="right", fontsize=7.2)
        ax.set_yticks(np.arange(len(top12_names)))
        ax.set_yticklabels(top12_names, fontsize=7.2)
        for a_i in range(len(top12_names)):
            for b_i in range(len(top12_names)):
                ax.text(b_i, a_i, f"{cmat[a_i,b_i]:.2f}", ha="center", va="center", fontsize=6.0, color="white" if abs(cmat[a_i,b_i]) > 0.55 else "#111")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("B. Correlation of Top Static Features")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_DIR / "02_feature_importance_and_corr.png")
    plt.close(fig)

    # 03: Small-vs-Large data scaling curve
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=170)
    for md, col in [(2, "#1b9e77"), (4, "#1f5a96"), (6, "#d95f02")]:
        rows_md = [r for r in scale_rows if r["max_depth"] == md]
        ax.plot([r["n"] for r in rows_md], [r["auc"] for r in rows_md], marker="o", lw=2.2, color=col, label=f"XGB max_depth={md}")
        for r in rows_md:
            ax.text(r["n"], r["auc"] + 0.0012, f"{r['auc']:.4f}", ha="center", fontsize=7.4, color=col)
    ax.set_xscale("log")
    ax.set_xticks([5000, 50000, 200000, 699689])
    ax.set_xticklabels(["5k\n(orig_2026)", "50k", "200k", "699k\n(full train)"])
    ax.set_ylabel("Validation ROC AUC")
    ax.set_title("Small-Data vs Large-Data Scaling Curve (Raw 27 Features)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "03_scale_learning_curve.png")
    plt.close(fig)

    # 04: Model comparison + DL fold 0 learning curve + OOF rank correlation
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), dpi=170, gridspec_kw={"width_ratios": [1.15, 1.0, 0.95]})
    fig.suptitle("Full 5-Fold Model Comparison, Custom DL Learning Curve & OOF Diversity", fontsize=12, fontweight="bold", y=0.98)
    ax = axes[0]
    m_items = [(k, float(roc_auc_score(y, oofs[k]))) for k in oofs]
    m_items.append(("av_stack_logit", auc_av_logit))
    if comb_auc is not None:
        m_items.append(("av+prev_own", comb_auc))
    m_items.sort(key=lambda x: x[1])
    ym = np.arange(len(m_items))
    mcols = ["#1b9e77" if "stack" in k or "prev" in k else ("#d95f02" if "dl_" in k else "#1f5a96") for k, _ in m_items]
    lo_m = min(v for _, v in m_items) - 0.001
    ax.barh(ym, [v - lo_m for _, v in m_items], left=lo_m, color=mcols, height=0.68)
    ax.set_yticks(ym)
    ax.set_yticklabels([k for k, _ in m_items], fontsize=8.0)
    ax.set_xlim(lo_m, max(v for _, v in m_items) + 0.0022)
    ax.set_xlabel("5-Fold OOF ROC AUC")
    ax.set_title("A. 5-Fold OOF ROC AUC")
    for k, (_, v) in enumerate(m_items):
        ax.text(v + 0.00012, k, f"{v:.5f}", va="center", fontsize=7.5)

    ax = axes[1]
    hist = model_meta["dl_tok_dcn_res"]["fold0_history"]
    ep = np.arange(1, len(hist["val_auc"]) + 1)
    ax.plot(ep, hist["val_auc"], marker="o", lw=2.0, color="#d95f02", label="Val AUC")
    ax.set_xlabel("Epoch (Fold 1)")
    ax.set_ylabel("Validation ROC AUC", color="#d95f02")
    ax.set_title("B. TokDCNResNet Learning Curve")
    ax2 = ax.twinx()
    ax2.plot(ep, hist["train_loss"], ls="--", lw=1.6, color="#5c6b73", label="Train BCE")
    ax2.plot(ep, hist["val_loss"], ls=":", lw=1.6, color="#1f5a96", label="Val BCE")
    ax2.set_ylabel("BCE Loss", color="#5c6b73")
    ax2.grid(False)

    ax = axes[2]
    onames = list(oofs.keys())
    rmat = np.corrcoef(np.column_stack([to_rank01(oofs[k]) for k in onames]), rowvar=False)
    im = ax.imshow(rmat, cmap="viridis", vmin=max(0.95, rmat.min()), vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(onames)))
    ax.set_xticklabels(onames, rotation=40, ha="right", fontsize=7.0)
    ax.set_yticks(np.arange(len(onames)))
    ax.set_yticklabels(onames, fontsize=7.0)
    for i in range(len(onames)):
        for j in range(len(onames)):
            ax.text(j, i, f"{rmat[i,j]:.4f}", ha="center", va="center", fontsize=5.8, color="white" if rmat[i,j] < 0.985 else "#111")
    ax.set_title("C. OOF Rank Correlation")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_DIR / "04_model_comparison_and_dl_curves.png")
    plt.close(fig)

    # ---- Step G: Save JSON & Markdown Report ----
    total_el = time.time() - t_start
    meta_out = {
        "packages": pkgs,
        "pruning": {"const_dropped": len(drop_const), "collinear_dropped": len(drop_corr), "total_dropped": len(drop_set_all)},
        "outlier_ablation": clip_results,
        "best_clip": best_clip,
        "imbalance_ablation": imb_results,
        "forward_selection": fwd_log,
        "active_blocks": sorted(active),
        "n_final_cols": n_final_cols,
        "scale_curve": scale_rows,
        "optuna_best": optuna_best,
        "flaml": flaml_meta,
        "models": {k: {mk: mv for mk, mv in v.items() if mk != "fold0_history"} for k, v in model_meta.items()},
        "stacks": {
            "av_stack_logit": {"auc": round(auc_av_logit, 6), "weights": w_av_logit},
            "av_stack_rank": {"auc": round(auc_av_rank, 6)},
            "av_plus_prev_own": {"auc": round(comb_auc, 6), "n_models": len(oofs) + len(extra_oofs)} if comb_auc is not None else None,
        },
        "part4_v35_base_auc": round(p4_base_auc, 6) if p4_base_auc is not None else None,
        "adds_to_part4_v35": adds_p4,
        "submission_saved": str(sub_path),
        "submitted_to_kaggle": False,
        "submit_gate": 0.90,
        "elapsed_sec": round(total_el, 1),
    }
    META_JSON.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    md = [
        "# Akhil Vydyula Playbook Report — `playground-series-s6e12`",
        "",
        f"Canonical split: **`StratifiedKFold(5, shuffle=True, random_state=42)`** (`699,689` rows). Hardware: **`{GPU_NAME}`**. Runtime: **`{total_el/60:.1f} min`**.",
        f"**Submissions made:** **0** (all `5/5` daily slots held — best own OOF `{best_own_auc:.6f}` < `0.90` user CV gate).",
        "",
        "## 1. Environment & Package Availability",
        "- Installed: " + ", ".join(f"`{k}` {v}" for k, v in pkgs.items() if v != "not installed" and k != "gpu"),
        "- Not installed (skipped cleanly): " + ", ".join(f"`{k}`" for k, v in pkgs.items() if v == "not installed"),
        "",
        "## 2. Cleaning, Outlier, Imbalance & Pruning (150k 3-Fold Screen)",
        f"- **Constant / collinear pruning (`|r| > 0.995`):** `{len(drop_const)}` constant, `{len(drop_corr)}` collinear pairs dropped (`{len(drop_set_all)}` total).",
        "- **Outlier clipping (`B0_raw`):** " + " | ".join(f"`{r['mode']}` AUC=`{r['auc']:.6f}`" for r in clip_results) + f" → chosen **`{best_clip}`**.",
        "- **Imbalance (`17.79%` Yes, `scale_pos_weight`):** " + " | ".join(f"`{r['label']}` AUC=`{r['auc']:.6f}` LL=`{r['logloss']:.4f}`" for r in imb_results) + ".",
        "",
        "## 3. Greedy Forward Block Selection (150k 3-Fold)",
        "| Step | Cols | 3-Fold AUC | Δ AUC | LogLoss | Kept? |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in fwd_log:
        md.append(f"| `{r['step']}` | {r['n_cols']} | `{r['auc']:.6f}` | `{r['delta']:+.6f}` | `{r['logloss']:.5f}` | {'**YES**' if r['kept'] else 'no'} |")
    md += [
        "",
        f"**Selected blocks (`{n_final_cols}` final cols):** `{'`, `'.join(sorted(active))}`.",
        "",
        "## 4. Full 5-Fold Model Comparison (ROC AUC)",
        "| Model | Family | OOF AUC | OOF LogLoss | Time (s) |",
        "|---|---|---:|---:|---:|",
    ]
    fam_map = {
        "logreg_gam_av": "Sparse OHE GAM (Linear)",
        "dl_tok_dcn_res": "Custom PyTorch (Tok+PLR+DCNv2+ResNet, 4-head)",
        "xgb_av_d2": "XGBoost GPU (d2)",
        "xgb_av_d4": "XGBoost GPU (d4)",
        "optuna_xgb_av": "XGBoost GPU (Optuna HPO)",
        "lgb_av_l7": "LightGBM (l7)",
        "cat_av_d4": "CatBoost GPU (d4, native cats)",
    }
    for nm, v in sorted(model_meta.items(), key=lambda x: x[1]["oof_auc"]):
        md.append(f"| `{nm}` | {fam_map.get(nm, '')} | **`{v['oof_auc']:.6f}`** | `{v['oof_logloss']:.5f}` | {v['elapsed_sec']} |")
    md.append(f"| **`av_stack_logit`** | Nested 5-fold Logit Stack | **`{auc_av_logit:.6f}`** | — | — |")
    md.append(f"| `av_stack_rank` | Nested 5-fold Rank Stack | `{auc_av_rank:.6f}` | — | — |")
    if comb_auc is not None:
        md.append(f"| **`av_plus_prev_own`** | Nested Logit ({len(oofs)+len(extra_oofs)} own) | **`{comb_auc:.6f}`** | — | — |")
    if flaml_meta:
        md.append(f"\n- **FLAML AutoML (120s budget, 200k holdout):** best estimator = `{flaml_meta['best_estimator']}`, holdout AUC = **`{flaml_meta['holdout_200k_auc']:.6f}`**.")
    if optuna_best:
        md.append(f"- **Optuna HPO (12 trials, 200k):** `{optuna_best}`.")

    if adds_p4 and p4_base_auc is not None:
        md += [
            "",
            f"## 5. `adds_anything` vs `Part4_v35` (`{p4_base_auc:.6f}` OOF SOTA)",
            "| Candidate | Rank Corr vs `Part4_v35` | Best Weight | Blend AUC | Δ AUC |",
            "|---|---:|---:|---:|---:|",
        ]
        for nm, d in sorted(adds_p4.items(), key=lambda x: x[1]["delta"], reverse=True):
            md.append(f"| `{nm}` | `{d['corr_p4']:.5f}` | `{d['best_w']:.3f}` | `{d['blend_auc']:.6f}` | **`{d['delta']:+.6f}`** |")

    md += [
        "",
        "## 6. Top 15 Features (Mean 5-Fold LGBM Gain)",
        ", ".join(f"`{k}` ({v:,.0f})" for k, v in top_imp[:15]) + ".",
        "",
        "## 7. Saved Submission",
        f"- `{sub_path.name}`: `299,867` rows, exact `id` match, `0` NaNs/Infs, mean `{sub['attrition'].mean():.5f}`, range `[{sub['attrition'].min():.5f}, {sub['attrition'].max():.5f}]`. **Not submitted** (`0.90` gate active).",
    ]
    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nDONE! Report written to {REPORT_MD} ({total_el/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
