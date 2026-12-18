"""EDA-driven multi-view ensemble & post-processing for Name That LLM.

Strict 5-fold GroupKFold by prompt_id (matching train_baseline.py), single-passage
row-independent evaluation, nested OOF calibration / blending / post-processing.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

import lightgbm as lgb

warnings.filterwarnings("ignore", category=UserWarning)

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from features import (  # noqa: E402
    FAMILIES,
    MODELS,
    MultiViewVectorizer,
    extract_dense_stylometry,
    model_to_family,
)

ROOT = SRC.parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
EDA_DIR = REPORTS / "eda"
SUBS = ROOT / "submissions"
REPORTS.mkdir(exist_ok=True)
EDA_DIR.mkdir(exist_ok=True)
SUBS.mkdir(exist_ok=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing multiclass log-loss."""
    def obj(params: np.ndarray) -> float:
        t = np.exp(params[0])
        lp = log_softmax(logits / t, axis=1)
        return float(-np.mean(lp[np.arange(len(y)), y]))
    res = minimize(obj, x0=np.array([0.0]), method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.05, 20.0))


def nested_calibrate_logits(raw_oof: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert raw decision scores to strictly out-of-fold calibrated log-probabilities."""
    cal_lp = np.zeros_like(raw_oof, dtype=np.float64)
    temps = []
    for f in np.unique(folds):
        tr = folds != f
        va = folds == f
        t = fit_temperature(raw_oof[tr], y[tr])
        temps.append(t)
        cal_lp[va] = log_softmax(raw_oof[va] / t, axis=1)
    return cal_lp, float(np.mean(temps))


def sinkhorn_balance(probs: np.ndarray, n_iters: int = 15, eps: float = 1e-12) -> np.ndarray:
    """Unsupervised Sinkhorn-Knopp scaling to make column sums uniform (1/K)."""
    P = np.maximum(probs.astype(np.float64), eps).copy()
    n, k = P.shape
    target_col = n / k
    for _ in range(n_iters):
        P /= P.sum(axis=1, keepdims=True)
        P *= target_col / np.maximum(P.sum(axis=0, keepdims=True), eps)
    P /= P.sum(axis=1, keepdims=True)
    return P


def fit_typo_log_ratios(texts: np.ndarray, y: np.ndarray, n_classes: int, alpha: float = 0.05) -> np.ndarray:
    """Compute smoothed log P(feature_present | class) for strong binary typography markers."""
    flags = extract_typo_flags(texts)
    log_p = np.zeros((flags.shape[1], n_classes), dtype=np.float64)
    for c in range(n_classes):
        mask = y == c
        cnt_c = mask.sum()
        pos = flags[mask].sum(axis=0)
        p = (pos + alpha) / (cnt_c + 2.0 * alpha)
        log_p[:, c] = np.log(p)
    return log_p


def extract_typo_flags(texts: np.ndarray) -> np.ndarray:
    """5 high-precision typographic presence flags verified in EDA."""
    out = np.zeros((len(texts), 5), dtype=np.float64)
    for i, t in enumerate(texts):
        s = "" if not isinstance(t, str) else str(t)
        out[i, 0] = float(" — " in s)
        out[i, 1] = float(any(c in s for c in ("’", "‘", "“", "”")))
        out[i, 2] = float("—" in s)
        out[i, 3] = float("'" in s)
        out[i, 4] = float('"' in s)
    return out


def apply_hard_typo_mask(probs: np.ndarray, texts: np.ndarray, train_texts: np.ndarray, train_y: np.ndarray) -> np.ndarray:
    """Mask classes with EXACT 0 count in train fold for the 3 strongest typography markers."""
    P = probs.copy()
    tr_flags = extract_typo_flags(train_texts)[:, :3]  # spaced em, curly, any em
    te_flags = extract_typo_flags(texts)[:, :3]
    k = P.shape[1]
    zero_masks = np.zeros((3, k), dtype=bool)
    for j in range(3):
        for c in range(k):
            if tr_flags[train_y == c, j].sum() == 0:
                zero_masks[j, c] = True
    for i in range(len(P)):
        masked = P[i].copy()
        for j in range(3):
            if te_flags[i, j] > 0:
                masked[zero_masks[j]] = 0.0
        if masked.sum() > 1e-12:
            P[i] = masked / masked.sum()
    return P


def optimize_blend_weights(logp_list: list[np.ndarray], y: np.ndarray, l2: float = 0.02) -> np.ndarray:
    """Find convex weights minimizing multiclass log-loss (in log-prob / geometric mean space)."""
    m = len(logp_list)
    stack = np.stack(logp_list, axis=0)  # (M, N, K)

    def obj(w: np.ndarray) -> float:
        comb = np.tensordot(w, stack, axes=(0, 0))
        lp = log_softmax(comb, axis=1)
        return float(-np.mean(lp[np.arange(len(y)), y]) + l2 * np.sum((w - 1.0 / m) ** 2))

    res = minimize(
        obj,
        x0=np.ones(m) / m,
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
        options={"maxiter": 200, "ftol": 1e-9},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def fit_class_multipliers(probs: np.ndarray, y: np.ndarray, n_rounds: int = 3) -> np.ndarray:
    """Coordinate ascent for per-class probability multipliers targeting balanced accuracy."""
    k = probs.shape[1]
    mult = np.ones(k, dtype=np.float64)
    grid = np.exp(np.linspace(-0.45, 0.45, 19))
    best_score = balanced_accuracy_score(y, probs.argmax(1))
    for _ in range(n_rounds):
        improved = False
        for c in range(k):
            cur = mult[c]
            best_c = cur
            for g in grid:
                mult[c] = g
                sc = balanced_accuracy_score(y, (probs * mult[None, :]).argmax(1))
                if sc > best_score + 1e-7:
                    best_score = sc
                    best_c = g
                    improved = True
            mult[c] = best_c
        if not improved:
            break
    return mult / np.exp(np.mean(np.log(mult)))


def evaluate_baseline(texts: np.ndarray, y: np.ndarray, groups: np.ndarray, gkf: GroupKFold) -> float:
    """Re-verify exact baseline (src/train_baseline.py) on the same 5-fold GroupKFold."""
    oof = np.zeros(len(y), dtype=int)
    for tr, va in gkf.split(texts, y, groups):
        vec = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200_000, sublinear_tf=True)),
        ])
        Xtr = vec.fit_transform(texts[tr])
        Xva = vec.transform(texts[va])
        clf = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=5000, random_state=42)
        clf.fit(Xtr, y[tr])
        oof[va] = clf.predict(Xva)
    return float(balanced_accuracy_score(y, oof))


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA / "train.csv", dtype={"id": str, "prompt_id": str})
    test = pd.read_csv(DATA / "test.csv", dtype={"id": str})
    sample_sub = pd.read_parquet(DATA / "sample_submission.parquet")

    le = LabelEncoder().fit(MODELS)
    y = le.transform(train["model"].to_numpy(dtype=str))
    n_classes = len(MODELS)
    groups = train["prompt_id"].to_numpy(dtype=str)
    texts = train["text"].fillna("").astype(str).to_numpy(dtype=object)
    test_texts = test["text"].fillna("").astype(str).to_numpy(dtype=object)

    fam_le = LabelEncoder().fit(FAMILIES)
    y_fam = fam_le.transform([model_to_family(m) for m in train["model"].to_numpy(dtype=str)])
    model_fam_idx = np.array([FAMILIES.index(model_to_family(m)) for m in MODELS])
    fam_to_models = {f: np.flatnonzero([model_to_family(m) == f for m in MODELS]) for f in FAMILIES}

    gkf = GroupKFold(n_splits=5)
    folds = np.zeros(len(train), dtype=int)
    splits = list(gkf.split(texts, y, groups))
    for f_idx, (_, va) in enumerate(splits):
        folds[va] = f_idx

    print(f"Loaded train={len(train)}, test_visible={len(test)}, classes={n_classes}, prompts={len(np.unique(groups))}", flush=True)

    # Load prior baseline CV (and confirm identical split)
    base_cv = json.loads((REPORTS / "baseline_cv.json").read_text(encoding="utf-8"))["oof_balanced_accuracy"]
    print(f"Recorded baseline OOF balanced_acc = {base_cv:.4f}", flush=True)

    # Pre-compute pure per-row text views & dense stylometry (zero cross-row leakage)
    print("Extracting per-row text views and dense stylometry...", flush=True)
    t_feat = time.time()
    prepped_tr = MultiViewVectorizer._prep(texts)
    prepped_te = MultiViewVectorizer._prep(test_texts)
    X_dense, dense_names = extract_dense_stylometry(texts)
    X_dense_te, _ = extract_dense_stylometry(test_texts)
    print(f"Extracted {X_dense.shape[1]} dense stylometric features in {time.time() - t_feat:.1f}s", flush=True)

    # Storage for raw OOF scores/logits and test predictions
    model_names = [
        "logreg_dense",
        "cnb_multiview",
        "svc_style_only",
        "svc_multiview",
        "svc_mv_strong_reg",
        "logreg_multiview",
        "ridge_multiview",
        "hier_svc",
        "lgb_dense_svd",
        "mlp_dense_svd",
    ]
    oof_raw = {m: np.zeros((len(train), n_classes), dtype=np.float64) for m in model_names}
    test_raw = {m: np.zeros((len(test), n_classes), dtype=np.float64) for m in model_names}
    is_logprob = {"logreg_dense": True, "cnb_multiview": True, "logreg_multiview": True, "lgb_dense_svd": True, "mlp_dense_svd": True}

    style_weights = {
        "char_cs": 0.0, "char_wb": 0.0, "word_cs": 0.0,
        "func": 1.35, "shape": 1.00, "suffix": 1.05, "punct": 0.85, "dense": 0.14,
    }
    full_weights = {
        "char_cs": 1.40, "char_wb": 0.85, "word_cs": 1.00,
        "func": 1.20, "shape": 0.85, "suffix": 0.85, "punct": 0.75, "dense": 0.09,
    }
    sib_weights = {
        "char_cs": 1.45, "char_wb": 0.75, "word_cs": 0.90,
        "func": 1.25, "shape": 0.90, "suffix": 0.90, "punct": 0.90, "dense": 0.14,
    }

    for f_idx, (tr, va) in enumerate(splits):
        tf = time.time()
        sub_tr = {k: [v[i] for i in tr] for k, v in prepped_tr.items()}
        sub_va = {k: [v[i] for i in va] for k, v in prepped_tr.items()}

        mv = MultiViewVectorizer(full_weights)
        mats_tr = mv.fit_transform_views(sub_tr, X_dense[tr])
        mats_va = mv.transform_views(sub_va, X_dense[va])
        mats_te = mv.transform_views(prepped_te, X_dense_te)

        Xtr_full = mv.combine(mats_tr, full_weights)
        Xva_full = mv.combine(mats_va, full_weights)
        Xte_full = mv.combine(mats_te, full_weights)

        Xtr_style = mv.combine(mats_tr, style_weights)
        Xva_style = mv.combine(mats_va, style_weights)
        Xte_style = mv.combine(mats_te, style_weights)

        Xtr_sib = mv.combine(mats_tr, sib_weights)
        Xva_sib = mv.combine(mats_va, sib_weights)
        Xte_sib = mv.combine(mats_te, sib_weights)

        if f_idx == 0:
            print(f"  Sparse matrix shapes: full={Xtr_full.shape}, style_only={Xtr_style.shape}", flush=True)

        # 1. Pure dense LogisticRegression
        sc_d = StandardScaler()
        Xd_tr = np.clip(sc_d.fit_transform(X_dense[tr]), -6, 6)
        Xd_va = np.clip(sc_d.transform(X_dense[va]), -6, 6)
        Xd_te = np.clip(sc_d.transform(X_dense_te), -6, 6)
        lr_d = LogisticRegression(C=0.08, max_iter=1000, class_weight="balanced", random_state=42)
        lr_d.fit(Xd_tr, y[tr])
        oof_raw["logreg_dense"][va] = np.log(np.clip(lr_d.predict_proba(Xd_va), 1e-12, 1.0))
        test_raw["logreg_dense"] += np.log(np.clip(lr_d.predict_proba(Xd_te), 1e-12, 1.0)) / 5.0

        # 2. ComplementNB on non-negative sparse views
        nb_keys = ["char_cs", "char_wb", "word_cs", "func", "shape", "suffix", "punct"]
        Xtr_nb = sparse.hstack([mats_tr[k] for k in nb_keys], format="csr")
        Xva_nb = sparse.hstack([mats_va[k] for k in nb_keys], format="csr")
        Xte_nb = sparse.hstack([mats_te[k] for k in nb_keys], format="csr")
        cnb = ComplementNB(alpha=0.18)
        cnb.fit(Xtr_nb, y[tr])
        oof_raw["cnb_multiview"][va] = cnb.predict_log_proba(Xva_nb)
        test_raw["cnb_multiview"] += cnb.predict_log_proba(Xte_nb) / 5.0

        # 3. LinearSVC on topic-stripped style-only views
        svc_s = LinearSVC(C=0.40, class_weight="balanced", dual="auto", max_iter=5000, random_state=42)
        svc_s.fit(Xtr_style, y[tr])
        oof_raw["svc_style_only"][va] = svc_s.decision_function(Xva_style)
        test_raw["svc_style_only"] += svc_s.decision_function(Xte_style) / 5.0

        # 4. LinearSVC on full multi-view
        svc_f = LinearSVC(C=0.55, class_weight="balanced", dual="auto", max_iter=5000, random_state=42)
        svc_f.fit(Xtr_full, y[tr])
        oof_raw["svc_multiview"][va] = svc_f.decision_function(Xva_full)
        test_raw["svc_multiview"] += svc_f.decision_function(Xte_full) / 5.0

        # 5. LinearSVC strongly regularized (less topic overfitting!)
        svc_r = LinearSVC(C=0.18, class_weight="balanced", dual="auto", max_iter=5000, random_state=42)
        svc_r.fit(Xtr_full, y[tr])
        oof_raw["svc_mv_strong_reg"][va] = svc_r.decision_function(Xva_full)
        test_raw["svc_mv_strong_reg"] += svc_r.decision_function(Xte_full) / 5.0

        # 6. LogisticRegression on full multi-view (lbfgs multinomial)
        lr_f = LogisticRegression(C=3.0, max_iter=600, solver="lbfgs", class_weight="balanced", random_state=42)
        lr_f.fit(Xtr_full, y[tr])
        oof_raw["logreg_multiview"][va] = np.log(np.clip(lr_f.predict_proba(Xva_full), 1e-12, 1.0))
        test_raw["logreg_multiview"] += np.log(np.clip(lr_f.predict_proba(Xte_full), 1e-12, 1.0)) / 5.0

        # 7. RidgeClassifier on full multi-view
        rdg = RidgeClassifier(alpha=4.0, class_weight="balanced", random_state=42)
        rdg.fit(Xtr_full, y[tr])
        oof_raw["ridge_multiview"][va] = rdg.decision_function(Xva_full)
        test_raw["ridge_multiview"] += rdg.decision_function(Xte_full) / 5.0

        # 8. Hierarchical Family -> Sibling (LogisticRegression for calibrated probs)
        lr_fam = LogisticRegression(C=2.5, max_iter=500, solver="lbfgs", class_weight="balanced", random_state=42)
        lr_fam.fit(Xtr_full, y_fam[tr])
        # Adjust balanced family prior back to uniform-per-model prior (proportional to #models in family)
        fam_sizes = np.array([len(fam_to_models[f]) for f in FAMILIES], dtype=np.float64)
        p_fam_va = lr_fam.predict_proba(Xva_full) * fam_sizes[None, :]
        p_fam_va /= p_fam_va.sum(axis=1, keepdims=True)
        p_fam_te = lr_fam.predict_proba(Xte_full) * fam_sizes[None, :]
        p_fam_te /= p_fam_te.sum(axis=1, keepdims=True)

        p_hier_va = np.zeros((len(va), n_classes), dtype=np.float64)
        p_hier_te = np.zeros((len(test), n_classes), dtype=np.float64)
        for fi, fam in enumerate(FAMILIES):
            cols = fam_to_models[fam]
            if len(cols) == 1:
                p_hier_va[:, cols[0]] = p_fam_va[:, fi]
                p_hier_te[:, cols[0]] = p_fam_te[:, fi]
            else:
                mask = np.isin(y[tr], cols)
                sub_clf = LogisticRegression(C=2.0, max_iter=500, solver="lbfgs", class_weight="balanced", random_state=42)
                sub_clf.fit(Xtr_sib[mask], y[tr][mask])
                pv = sub_clf.predict_proba(Xva_sib)
                pt = sub_clf.predict_proba(Xte_sib)
                for j, cls_id in enumerate(sub_clf.classes_):
                    p_hier_va[:, cls_id] = p_fam_va[:, fi] * pv[:, j]
                    p_hier_te[:, cls_id] = p_fam_te[:, fi] * pt[:, j]
        oof_raw["hier_svc"][va] = np.log(np.clip(p_hier_va, 1e-12, 1.0))
        test_raw["hier_svc"] += np.log(np.clip(p_hier_te, 1e-12, 1.0)) / 5.0

        # 9. LightGBM on dense stylometry + SVD(48) of style+char views
        svd = TruncatedSVD(n_components=48, random_state=42 + f_idx)
        Xtr_svd = svd.fit_transform(Xtr_style)
        Xva_svd = svd.transform(Xva_style)
        Xte_svd = svd.transform(Xte_style)
        Xtr_tab = np.hstack([X_dense[tr], Xtr_svd])
        Xva_tab = np.hstack([X_dense[va], Xva_svd])
        Xte_tab = np.hstack([X_dense_te, Xte_svd])

        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=450,
            learning_rate=0.035,
            num_leaves=15,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.55,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42 + f_idx,
            n_jobs=-1,
            verbose=-1,
        )
        gbm.fit(Xtr_tab, y[tr])
        oof_raw["lgb_dense_svd"][va] = np.log(np.clip(gbm.predict_proba(Xva_tab), 1e-12, 1.0))
        test_raw["lgb_dense_svd"] += np.log(np.clip(gbm.predict_proba(Xte_tab), 1e-12, 1.0)) / 5.0

        # 10. Compact MLP on scaled dense + SVD(80) of full view
        svd2 = TruncatedSVD(n_components=80, random_state=100 + f_idx)
        Xtr_s2 = svd2.fit_transform(Xtr_full)
        Xva_s2 = svd2.transform(Xva_full)
        Xte_s2 = svd2.transform(Xte_full)
        sc_m = StandardScaler()
        Xm_tr = np.clip(sc_m.fit_transform(np.hstack([X_dense[tr], Xtr_s2])), -6, 6)
        Xm_va = np.clip(sc_m.transform(np.hstack([X_dense[va], Xva_s2])), -6, 6)
        Xm_te = np.clip(sc_m.transform(np.hstack([X_dense_te, Xte_s2])), -6, 6)
        mlp = MLPClassifier(
            hidden_layer_sizes=(160, 80),
            alpha=1.5,
            learning_rate_init=1e-3,
            max_iter=150,
            early_stopping=True,
            n_iter_no_change=12,
            validation_fraction=0.12,
            random_state=42 + f_idx,
        )
        mlp.fit(Xm_tr, y[tr])
        oof_raw["mlp_dense_svd"][va] = np.log(np.clip(mlp.predict_proba(Xm_va), 1e-12, 1.0))
        test_raw["mlp_dense_svd"] += np.log(np.clip(mlp.predict_proba(Xm_te), 1e-12, 1.0)) / 5.0

        fold_svc_ba = balanced_accuracy_score(y[va], oof_raw["svc_multiview"][va].argmax(1))
        fold_lr_ba = balanced_accuracy_score(y[va], oof_raw["logreg_multiview"][va].argmax(1))
        fold_hier_ba = balanced_accuracy_score(y[va], oof_raw["hier_svc"][va].argmax(1))
        print(f"  Fold {f_idx + 1}/5 done in {time.time() - tf:.1f}s | svc_mv={fold_svc_ba:.4f} lr_mv={fold_lr_ba:.4f} hier={fold_hier_ba:.4f}", flush=True)

    # Nested temperature calibration for every model
    print("\n=== INDIVIDUAL MODEL OOF RESULTS (5-fold GroupKFold, row-independent) ===", flush=True)
    oof_lp: dict[str, np.ndarray] = {}
    test_lp: dict[str, np.ndarray] = {}
    results = []
    for m in model_names:
        cal_lp, mean_t = nested_calibrate_logits(oof_raw[m], y, folds)
        oof_lp[m] = cal_lp
        t_full = fit_temperature(oof_raw[m], y)
        test_lp[m] = log_softmax(test_raw[m] / t_full, axis=1)

        pred = cal_lp.argmax(1)
        ba = float(balanced_accuracy_score(y, pred))
        fam_ba = float(balanced_accuracy_score(y_fam, model_fam_idx[pred]))
        ll = float(log_loss(y, np.exp(cal_lp), labels=list(range(n_classes))))
        fold_bas = [float(balanced_accuracy_score(y[folds == f], pred[folds == f])) for f in range(5)]
        results.append({
            "model": m, "balanced_acc": ba, "family_balanced_acc": fam_ba,
            "log_loss": ll, "mean_temp": mean_t, "fold_bas": fold_bas, "fold_std": float(np.std(fold_bas)),
        })
        print(f"  {m:20s} | BA={ba:.4f} (±{np.std(fold_bas):.4f}) | FamBA={fam_ba:.4f} | LogLoss={ll:.4f} | T={mean_t:.2f}", flush=True)

    # Strictly nested OOF ensemble blend (optimize convex weights on 4 folds, evaluate on 5th)
    print("\n=== NESTED OOF BLENDING & POST-PROCESSING ===", flush=True)
    lp_list = [oof_lp[m] for m in model_names]
    te_lp_list = [test_lp[m] for m in model_names]

    # Simple equal blend of top 4
    top_models = ["svc_multiview", "svc_mv_strong_reg", "logreg_multiview", "hier_svc", "ridge_multiview", "svc_style_only"]
    eq_lp = log_softmax(np.mean([oof_lp[m] for m in top_models], axis=0), axis=1)
    eq_ba = float(balanced_accuracy_score(y, eq_lp.argmax(1)))
    eq_ll = float(log_loss(y, np.exp(eq_lp), labels=list(range(n_classes))))
    print(f"  Equal top-6 blend    | BA={eq_ba:.4f} | LogLoss={eq_ll:.4f}", flush=True)

    # Nested SLSQP log-loss optimal blend (log-prob space)
    oof_blend_lp = np.zeros((len(train), n_classes), dtype=np.float64)
    w_folds = []
    for f in range(5):
        tr = folds != f
        va = folds == f
        w = optimize_blend_weights([lp[tr] for lp in lp_list], y[tr], l2=0.03)
        w_folds.append(w)
        comb_va = sum(w[j] * lp_list[j][va] for j in range(len(model_names)))
        oof_blend_lp[va] = log_softmax(comb_va, axis=1)
    w_mean = np.mean(w_folds, axis=0)
    w_mean /= w_mean.sum()
    test_blend_lp = log_softmax(sum(w_mean[j] * te_lp_list[j] for j in range(len(model_names))), axis=1)

    blend_probs = np.exp(oof_blend_lp)
    blend_pred = blend_probs.argmax(1)
    blend_ba = float(balanced_accuracy_score(y, blend_pred))
    blend_fam_ba = float(balanced_accuracy_score(y_fam, model_fam_idx[blend_pred]))
    blend_ll = float(log_loss(y, blend_probs, labels=list(range(n_classes))))
    print(f"  Nested SLSQP blend   | BA={blend_ba:.4f} | FamBA={blend_fam_ba:.4f} | LogLoss={blend_ll:.4f}", flush=True)
    print("  Mean blend weights:  " + ", ".join(f"{m}={w:.3f}" for m, w in zip(model_names, w_mean) if w >= 0.01), flush=True)

    # Post-processing 1: Hard typography mask (learned strictly on each train fold)
    oof_hard_typo = np.zeros_like(blend_probs)
    for f in range(5):
        tr = folds != f
        va = folds == f
        oof_hard_typo[va] = apply_hard_typo_mask(blend_probs[va], texts[va], texts[tr], y[tr])
    ba_hard_typo = float(balanced_accuracy_score(y, oof_hard_typo.argmax(1)))
    print(f"  + Hard typo mask     | BA={ba_hard_typo:.4f} (delta={ba_hard_typo - blend_ba:+.4f})", flush=True)

    # Post-processing 2: Soft Bayesian typography log-ratio adjustment (nested alpha/gamma)
    oof_soft_typo = np.zeros_like(blend_probs)
    for f in range(5):
        tr = folds != f
        va = folds == f
        lr_typo = fit_typo_log_ratios(texts[tr], y[tr], n_classes, alpha=0.05)
        va_flags = extract_typo_flags(texts[va])
        adj = oof_blend_lp[va] + 0.18 * (va_flags @ lr_typo)
        oof_soft_typo[va] = softmax(adj, axis=1)
    ba_soft_typo = float(balanced_accuracy_score(y, oof_soft_typo.argmax(1)))
    print(f"  + Soft typo (g=0.18) | BA={ba_soft_typo:.4f} (delta={ba_soft_typo - blend_ba:+.4f})", flush=True)

    # Post-processing 3: Damped Sinkhorn-Knopp balancing (applied per fold to simulate test batch!)
    best_base_pp = oof_hard_typo if ba_hard_typo >= blend_ba else blend_probs
    best_base_name = "blend+hard_typo" if ba_hard_typo >= blend_ba else "blend"
    best_base_ba = max(ba_hard_typo, blend_ba)

    sink_results = {}
    for lam in [0.25, 0.50, 0.75, 1.0]:
        oof_sk = np.zeros_like(best_base_pp)
        for f in range(5):
            va = folds == f
            sk = sinkhorn_balance(best_base_pp[va], n_iters=15)
            oof_sk[va] = (1.0 - lam) * best_base_pp[va] + lam * sk
        sc = float(balanced_accuracy_score(y, oof_sk.argmax(1)))
        sink_results[lam] = sc
        print(f"  + Sinkhorn (lam={lam:.2f})| BA={sc:.4f} (delta={sc - best_base_ba:+.4f})", flush=True)

    # Post-processing 4: Predicted-marginal power scaling P / marginal**beta (per fold, unsupervised!)
    for beta in [0.5, 1.0, 1.5, 2.0]:
        oof_pm = np.zeros_like(best_base_pp)
        for f in range(5):
            va = folds == f
            marg = np.maximum(best_base_pp[va].mean(axis=0, keepdims=True), 1e-6)
            oof_pm[va] = best_base_pp[va] / (marg ** beta)
        sc = float(balanced_accuracy_score(y, oof_pm.argmax(1)))
        print(f"  + PredMarg (b={beta:.2f})  | BA={sc:.4f} (delta={sc - best_base_ba:+.4f})", flush=True)

    # Post-processing 5: Nested OOF per-class multiplier tuning (check if it helps or overfits)
    oof_mult = np.zeros_like(best_base_pp)
    for f in range(5):
        tr = folds != f
        va = folds == f
        mult = fit_class_multipliers(best_base_pp[tr], y[tr], n_rounds=2)
        oof_mult[va] = best_base_pp[va] * mult[None, :]
    ba_mult = float(balanced_accuracy_score(y, oof_mult.argmax(1)))
    print(f"  + Nested mult tuning | BA={ba_mult:.4f} (delta={ba_mult - best_base_ba:+.4f})", flush=True)

    # Pick final best strictly-nested post-processing (only accept unsupervised Sinkhorn if >= best_base_ba)
    best_lam = max(sink_results, key=sink_results.get)
    final_pp_name = best_base_name
    final_oof = best_base_pp.copy()
    if sink_results[best_lam] > best_base_ba + 1e-4:
        for f in range(5):
            va = folds == f
            sk = sinkhorn_balance(best_base_pp[va], n_iters=15)
            final_oof[va] = (1.0 - best_lam) * best_base_pp[va] + best_lam * sk
        final_pp_name = f"{best_base_name}+sinkhorn({best_lam})"

    final_pred = final_oof.argmax(1)
    final_ba = float(balanced_accuracy_score(y, final_pred))
    final_fam_ba = float(balanced_accuracy_score(y_fam, model_fam_idx[final_pred]))
    final_fold_bas = [float(balanced_accuracy_score(y[folds == f], final_pred[folds == f])) for f in range(5)]

    print(f"\n=== FINAL EDA-V2 RESULT ===", flush=True)
    print(f"  Pipeline: {final_pp_name}", flush=True)
    print(f"  OOF Balanced Accuracy:        {final_ba:.4f} (baseline {base_cv:.4f}, gain {final_ba - base_cv:+.4f})", flush=True)
    print(f"  OOF Family Balanced Accuracy: {final_fam_ba:.4f} (6 families)", flush=True)
    print(f"  Fold BAs: {[round(x, 4) for x in final_fold_bas]} (std={np.std(final_fold_bas):.4f})", flush=True)

    # Per-class recall
    print("\n=== PER-CLASS RECALL (FINAL EDA-V2) ===", flush=True)
    per_class = {}
    for c, m in enumerate(MODELS):
        mask = y == c
        rec = float((final_pred[mask] == c).mean())
        fam_rec = float((model_fam_idx[final_pred[mask]] == model_fam_idx[c]).mean())
        per_class[m] = {"recall": rec, "family_recall": fam_rec, "pred_count": int((final_pred == c).sum())}
        print(f"  {m:24s} | recall={rec:.3f} | fam_recall={fam_rec:.3f} | pred_cnt={int((final_pred == c).sum()):3d}", flush=True)

    # Generate verified test submission parquet (note: visible test has only 3 rows, so skip Sinkhorn when N < 36)
    test_probs = np.exp(test_blend_lp)
    if ba_hard_typo >= blend_ba:
        test_probs = apply_hard_typo_mask(test_probs, test_texts, texts, y)
    if len(test_probs) >= 36 and "sinkhorn" in final_pp_name:
        sk_te = sinkhorn_balance(test_probs, n_iters=15)
        test_probs = (1.0 - best_lam) * test_probs + best_lam * sk_te
    test_pred_labels = le.inverse_transform(test_probs.argmax(1))
    sub = pd.DataFrame({"id": test["id"].astype(str), "model": test_pred_labels.astype(str)})
    assert sub.columns.tolist() == sample_sub.columns.tolist(), "Column mismatch"
    assert sub["id"].tolist() == test["id"].tolist(), "ID order mismatch"
    assert sub["id"].is_unique, "Duplicate IDs"
    assert set(sub["model"]).issubset(set(MODELS)), "Invalid model label"
    assert sub.isna().sum().sum() == 0, "NaNs found"
    sub_path = SUBS / "submission_eda_v2.parquet"
    sub.to_parquet(sub_path, index=False)
    print(f"\nVerified & wrote {sub_path} shape={sub.shape}:", flush=True)
    print(sub.to_string(index=False), flush=True)

    # Save OOF arrays for future blending
    np.savez_compressed(
        REPORTS / "oof_eda_v2.npz",
        ids=train["id"].to_numpy(dtype=str),
        y=y,
        folds=folds,
        labels=np.array(MODELS),
        blend_probs=blend_probs,
        final_probs=final_oof,
        **{f"lp_{m}": oof_lp[m] for m in model_names},
    )

    # Save CV report JSON
    report = {
        "cv_scheme": "5-fold GroupKFold by prompt_id (row-independent, unseen prompts)",
        "baseline_oof_ba": base_cv,
        "models": results,
        "equal_top6_ba": eq_ba,
        "nested_slsqp_blend_ba": blend_ba,
        "nested_slsqp_blend_fam_ba": blend_fam_ba,
        "nested_slsqp_blend_logloss": blend_ll,
        "mean_blend_weights": {m: float(w) for m, w in zip(model_names, w_mean)},
        "postproc": {
            "hard_typo_mask_ba": ba_hard_typo,
            "soft_typo_018_ba": ba_soft_typo,
            "sinkhorn": {str(k): v for k, v in sink_results.items()},
            "nested_mult_ba": ba_mult,
        },
        "final_pipeline": final_pp_name,
        "final_oof_ba": final_ba,
        "final_oof_fam_ba": final_fam_ba,
        "final_fold_bas": final_fold_bas,
        "gain_vs_baseline": final_ba - base_cv,
        "per_class": per_class,
        "n_dense_features": int(X_dense.shape[1]),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (REPORTS / "eda_v2_cv.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Plot 5: CV progression + 6x6 family confusion matrix
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax = axes[0]
    bar_items = [("TF-IDF baseline\n(v1, LB=0.296)", base_cv, "#94a3b8")]
    sorted_res = sorted(results, key=lambda r: r["balanced_acc"])
    for r in sorted_res:
        bar_items.append((r["model"], r["balanced_acc"], "#3b82f6"))
    bar_items.append(("Nested SLSQP blend", blend_ba, "#0d9488"))
    bar_items.append((f"Final ({final_pp_name})", final_ba, "#059669"))

    yp = np.arange(len(bar_items))
    vals = [x[1] for x in bar_items]
    cols = [x[2] for x in bar_items]
    lbls = [x[0] for x in bar_items]
    bars = ax.barh(yp, vals, color=cols, height=0.72)
    ax.set_yticks(yp)
    ax.set_yticklabels(lbls, fontsize=8.5)
    ax.set_xlabel("OOF Balanced Accuracy (5-fold GroupKFold)")
    ax.set_title("Model Progression — Baseline vs EDA-v2")
    ax.set_xlim(0, max(vals) + 0.08)
    ax.axvline(base_cv, color="#64748b", ls="--", lw=1.0, alpha=0.7)
    for b, v in zip(bars, vals):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.1,
                fontweight="bold" if v in (base_cv, final_ba) else "normal")
    ax.grid(axis="x", alpha=0.25)

    ax = axes[1]
    cm = confusion_matrix(y_fam, model_fam_idx[final_pred], normalize="true") * 100.0
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    fam_labels = [f.upper() for f in FAMILIES]
    ax.set_xticks(np.arange(len(FAMILIES)))
    ax.set_xticklabels(fam_labels, rotation=30, ha="right", fontsize=8.8)
    ax.set_yticks(np.arange(len(FAMILIES)))
    ax.set_yticklabels(fam_labels, fontsize=8.8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.0,
                    color="white" if v >= 52 else "#0f172a", fontweight="bold" if i == j else "normal")
    ax.set_xlabel("Predicted Family")
    ax.set_ylabel("True Family")
    ax.set_title(f"Family Confusion Matrix\n(Macro Recall = {final_fam_ba:.3f})")

    fig.suptitle("Name That LLM — EDA-v2 Local CV & Family-Level Attribution", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p5 = EDA_DIR / "05_cv_and_confusion.png"
    fig.savefig(p5, dpi=170)
    plt.close(fig)
    print(f"Saved {p5}, total elapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
