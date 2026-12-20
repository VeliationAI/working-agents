"""CPU-only audit of S6E12 OOF prediction banks.

Audits noir1112 and dariushafshar super-bank (shared + other_folds) against the
canonical StratifiedKFold(5, shuffle=True, random_state=42) split and the
Part4_v35 OOF anchor. Does not submit to Kaggle.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\playground-s6e12")
DATA = ROOT / "data"
SB = DATA / "oof_banks_d19" / "super_bank_393"
NOIR = DATA / "oof_banks_d19" / "noir1112"
P4_DIR = DATA / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift"
MODELS = ROOT / "models"
SUBS = ROOT / "submissions"
REPORTS = ROOT / "reports"
CACHE = MODELS / "audit_oof_cache"
CACHE.mkdir(parents=True, exist_ok=True)
SUBS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

N_TR = 699_689
N_TE = 299_867
SEED = 42
PUBLIC_LB_N = 59_973
BOOT_B = 500
W_GRID = np.array(
    [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24, 0.32, 0.40, 0.50],
    dtype=np.float64,
)


def log(msg: str) -> None:
    print(msg, flush=True)


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    s = np.asarray(s, dtype=np.float32)
    order = np.argsort(s, kind="quicksort")
    ss = s[order]
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    if n1 <= 0.0 or n0 <= 0.0:
        return float("nan")
    if ss.size > 1 and np.any(ss[1:] == ss[:-1]):
        ranks = rankdata(s, method="average")
        return float((ranks[y == 1].sum() - n1 * (n1 + 1) * 0.5) / (n0 * n1))
    ys = y[order]
    rank_sum = float(np.nonzero(ys)[0].sum() + n1)
    return (rank_sum - n1 * (n1 + 1) * 0.5) / (n0 * n1)


def detect_scale(a: np.ndarray) -> str:
    mn = float(np.min(a))
    mx = float(np.max(a))
    if mn >= 0.0 and mx <= 1.0:
        # Rank-like scores in [0, 1] are nearly uniform; probabilities are not.
        qs = np.quantile(a, [0.1, 0.5, 0.9])
        span = mx - mn
        if span > 0.8 and abs(float(qs[1]) - 0.5) < 0.08 and abs(float(qs[2] - qs[0]) - 0.8) < 0.12:
            return "rank"
        return "prob"
    if mn < 0.0 or mx > 1.0:
        return "logit"
    return "other"


def family_of(name: str) -> str:
    nl = name.lower()
    rules = [
        (r"tabpfn", "TabPFN"),
        (r"tabicl", "TabICL"),
        (r"tabm", "TabM"),
        (r"realmlp|rmlp", "RealMLP"),
        (r"ft[_-]?trans|ftt", "FT-Transformer"),
        (r"token_tf|tok_trans|tok_mlp", "TokenTransformer"),
        (r"gentf|gen_tf|gtf", "GenTF"),
        (r"hybgen|recgen|adacausal|halnet", "GenTF/Hybrid"),
        (r"\bllm\b|great", "LLM/GReaT"),
        (r"ebm|ga2m", "EBM"),
        (r"(^|_)nam(_|$)", "NAM"),
        (r"pytabkit", "PyTabKit"),
        (r"autogluon", "AutoGluon"),
        (r"fieldllr", "FieldLLR"),
        (r"giraffe", "Giraffe"),
        (r"glm|gam", "GLM/GAM"),
        (r"logreg|linear|ridge|prior", "Linear"),
        (r"catboost|(^|_)cat(_|$)|(^|_)cb(_|$)", "CatBoost"),
        (r"xgb", "XGBoost"),
        (r"lgb", "LightGBM"),
        (r"gru|lstm", "RNN"),
        (r"dcn", "DCN"),
        (r"resnet|resmlp|mlp|nn_|swiglu|plr", "MLP/NN"),
        (r"hgb", "HistGB"),
        (r"bayes", "Bayes"),
    ]
    for pat, fam in rules:
        if re.search(pat, nl):
            return fam
    return "Other"


def rare_family(name: str) -> str | None:
    nl = name.lower()
    keys = [
        ("gentf|gen_tf|gtf|hybgen", "GenTF"),
        ("tabpfn", "TabPFN"),
        ("tabicl", "TabICL"),
        ("tabm", "TabM"),
        ("realmlp|rmlp", "RealMLP"),
        ("ft[_-]?trans|ftt|token_tf|tok_trans", "FT-Transformer"),
        (r"\bllm\b|great", "LLM/GReaT"),
        ("ebm|ga2m", "EBM"),
        (r"(^|_)nam(_|$)", "NAM"),
        ("pytabkit", "PyTabKit"),
        ("autogluon", "AutoGluon"),
    ]
    for pat, fam in keys:
        if re.search(pat, nl):
            return fam
    return None


def name_alt_split(name: str, folds_check: str) -> bool:
    nl = name.lower()
    fc = (folds_check or "").lower()
    if "10-fold" in fc or "mismatch" in fc or "other" in fc:
        return True
    if re.search(r"(^|[^0-9])(10f|15f|20f|8f|7f|12f)([^0-9]|$)", nl):
        return True
    if "10fold" in nl or "seed0" in nl or "seed_0" in nl:
        return True
    return False


def to_rank_pct(a: np.ndarray) -> np.ndarray:
    r = rankdata(a, method="average")
    return ((r - 0.5) / len(a)).astype(np.float64)


def to_probit_from_rankpct(p: np.ndarray) -> np.ndarray:
    return norm.ppf(np.clip(p, 1e-6, 1.0 - 1e-6)).astype(np.float32)


def spearman_from_rankpct(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - a.mean()
    bb = b - b.mean()
    den = float(np.sqrt(np.dot(aa, aa) * np.dot(bb, bb)))
    if den <= 0:
        return 0.0
    return float(np.dot(aa, bb) / den)


def as_prob(a: np.ndarray, scale: str) -> np.ndarray:
    if scale == "logit":
        return expit(np.clip(a, -40, 40))
    return np.clip(a, 1e-6, 1.0 - 1e-6)


def as_logit(a: np.ndarray, scale: str) -> np.ndarray:
    if scale == "logit":
        return np.asarray(a, dtype=np.float64)
    p = np.clip(a, 1e-6, 1.0 - 1e-6)
    return logit(p)


def load_candidate(path: Path, expect_n: int, ids_ref: np.ndarray | None) -> dict:
    info = {
        "ok": False,
        "reason": "",
        "arr": None,
        "n": 0,
        "has_id": False,
        "id_aligned": None,
        "sorted_by_id": None,
        "reordered": False,
        "n_nan": 0,
        "n_inf": 0,
        "constant": False,
        "scale": "",
        "min": None,
        "max": None,
    }
    if path.suffix == ".npy":
        a = np.load(path)
        a = np.asarray(a)
        if a.ndim == 2 and 1 in a.shape:
            a = a.reshape(-1)
        elif a.ndim != 1:
            info["reason"] = f"bad_ndim_{a.shape}"
            return info
        a = a.astype(np.float64, copy=False)
        info["n"] = int(a.size)
        if a.size != expect_n:
            info["reason"] = f"row_count_{a.size}"
            return info
    else:
        df = pd.read_csv(path)
        info["n"] = int(len(df))
        if len(df) != expect_n:
            info["reason"] = f"row_count_{len(df)}"
            return info
        id_cols = [c for c in df.columns if str(c).lower() == "id"]
        if id_cols:
            info["has_id"] = True
            ids = df[id_cols[0]].to_numpy()
            info["sorted_by_id"] = bool(np.all(ids[1:] >= ids[:-1]))
            if ids_ref is not None:
                if np.array_equal(ids, ids_ref):
                    info["id_aligned"] = True
                else:
                    order = np.argsort(ids, kind="mergesort")
                    if np.array_equal(ids[order], ids_ref) or set(ids.tolist()) == set(ids_ref.tolist()):
                        # Reorder to reference id order if ids are a permutation.
                        idx = pd.Index(ids)
                        if idx.is_unique and ids_ref is not None:
                            pos = idx.get_indexer(ids_ref)
                            if np.any(pos < 0):
                                info["reason"] = "id_mismatch"
                                info["id_aligned"] = False
                                return info
                            df = df.iloc[pos].reset_index(drop=True)
                            info["id_aligned"] = True
                            info["reordered"] = True
                        else:
                            info["reason"] = "id_mismatch"
                            info["id_aligned"] = False
                            return info
                    else:
                        info["reason"] = "id_mismatch"
                        info["id_aligned"] = False
                        return info
        pred_cols = [
            c
            for c in df.columns
            if str(c).lower() not in ("id", "target", "attrition", "fold", "y")
        ]
        if not pred_cols:
            info["reason"] = "no_pred_col"
            return info
        a = df[pred_cols[-1]].to_numpy(dtype=np.float64)
    info["n_nan"] = int(np.isnan(a).sum())
    info["n_inf"] = int(np.isinf(a).sum())
    if info["n_nan"] or info["n_inf"]:
        info["reason"] = "nan_or_inf"
        return info
    if float(np.std(a)) < 1e-12:
        info["constant"] = True
        info["reason"] = "constant"
        return info
    info["min"] = float(np.min(a))
    info["max"] = float(np.max(a))
    info["scale"] = detect_scale(a)
    info["arr"] = a
    info["ok"] = True
    return info


def fold_aucs(y: np.ndarray, s: np.ndarray, fold_idx: list[np.ndarray]) -> list[float]:
    return [fast_auc(y[ix], s[ix]) for ix in fold_idx]


SCREEN_MASK = None


def nested_1d_screen(
    base: np.ndarray,
    cand: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    base_fold_aucs: list[float],
    w_grid: np.ndarray = W_GRID,
) -> dict:
    """Nested blend with weight chosen on a fixed subsample of each outer-train split.

    Held-out fold AUC is exact. Used to rank candidates before the exact nested pass.
    """
    oof = np.empty(len(y), dtype=np.float64)
    chosen = []
    won = 0
    mask = SCREEN_MASK
    for fi, (tr_i, va_i) in enumerate(folds):
        sel = tr_i[mask[tr_i]] if mask is not None else tr_i[::4]
        yt = y[sel]
        bt = base[sel]
        ct = cand[sel]
        best_w = 0.0
        best_auc = -1.0
        for w in w_grid:
            auc = fast_auc(yt, (1.0 - w) * bt + w * ct)
            if auc > best_auc + 1e-15:
                best_auc = auc
                best_w = float(w)
        for dw in (-0.01, 0.01):
            w = min(0.50, max(0.0, best_w + dw))
            if abs(w - best_w) < 1e-12:
                continue
            auc = fast_auc(yt, (1.0 - w) * bt + w * ct)
            if auc > best_auc + 1e-15:
                best_auc = auc
                best_w = float(w)
        chosen.append(best_w)
        pred = (1.0 - best_w) * base[va_i] + best_w * cand[va_i]
        oof[va_i] = pred
        fa = fast_auc(y[va_i], pred)
        if fa > base_fold_aucs[fi] + 1e-15:
            won += 1
    blend_auc = float(roc_auc_score(y, oof))
    return {
        "blend_auc": blend_auc,
        "mean_w": float(np.mean(chosen)),
        "weights": [round(float(w), 4) for w in chosen],
        "folds_won": int(won),
        "oof": oof,
    }


def nested_1d(
    base: np.ndarray,
    cand: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    base_fold_aucs: list[float],
    w_grid: np.ndarray = W_GRID,
) -> dict:
    oof = np.empty(len(y), dtype=np.float64)
    chosen = []
    won = 0
    fold_deltas = []
    for fi, (tr_i, va_i) in enumerate(folds):
        yt = y[tr_i]
        bt = base[tr_i]
        ct = cand[tr_i]
        best_w = 0.0
        best_auc = -1.0
        for w in w_grid:
            auc = fast_auc(yt, (1.0 - w) * bt + w * ct)
            if auc > best_auc + 1e-15:
                best_auc = auc
                best_w = float(w)
        # Local refine around the selected weight, staying inside [0, 0.5].
        for dw in (-0.02, -0.01, 0.01, 0.02):
            w = min(0.50, max(0.0, best_w + dw))
            if abs(w - best_w) < 1e-12:
                continue
            auc = fast_auc(yt, (1.0 - w) * bt + w * ct)
            if auc > best_auc + 1e-15:
                best_auc = auc
                best_w = float(w)
        chosen.append(best_w)
        pred = (1.0 - best_w) * base[va_i] + best_w * cand[va_i]
        oof[va_i] = pred
        fa = fast_auc(y[va_i], pred)
        fold_deltas.append(fa - base_fold_aucs[fi])
        if fa > base_fold_aucs[fi] + 1e-15:
            won += 1
    blend_auc = float(roc_auc_score(y, oof))
    return {
        "blend_auc": blend_auc,
        "mean_w": float(np.mean(chosen)),
        "weights": [round(float(w), 4) for w in chosen],
        "folds_won": int(won),
        "fold_deltas": [float(x) for x in fold_deltas],
        "oof": oof,
    }


def residual_diagnostics(
    y: np.ndarray,
    cand_rank: np.ndarray,
    cand_z: np.ndarray,
    p4_rank: np.ndarray,
    p4_z: np.ndarray,
    folds_arr: np.ndarray,
    rare_income: np.ndarray,
    rare_token: np.ndarray,
) -> dict:
    resid_c = y.astype(np.float64) - cand_rank
    resid_p = y.astype(np.float64) - p4_rank
    within = []
    fold_means = []
    fold_vars = []
    r = cand_z.astype(np.float64) - p4_z.astype(np.float64)
    r = r - r.mean()
    sd = float(r.std()) + 1e-12
    z = r / sd
    chi = 0.0
    for f in range(5):
        m = folds_arr == f
        rc = resid_c[m]
        rp = resid_p[m]
        if rc.std() < 1e-12 or rp.std() < 1e-12:
            within.append(0.0)
        else:
            within.append(float(np.corrcoef(rc, rp)[0, 1]))
        fold_means.append(float(cand_rank[m].mean()))
        fold_vars.append(float(z[m].var()))
        mf = float(z[m].mean())
        chi += (mf * np.sqrt(float(m.sum()))) ** 2
    fold_mean_shift = float(max(fold_means) - min(fold_means))
    var_spread = float(max(fold_vars) - min(fold_vars))

    def safe_corr(mask: np.ndarray, score: np.ndarray) -> float:
        if int(mask.sum()) < 50:
            return float("nan")
        yy = y[mask].astype(np.float64)
        ss = score[mask]
        if yy.std() < 1e-12 or ss.std() < 1e-12:
            return float("nan")
        return float(np.corrcoef(yy, ss)[0, 1])

    return {
        "within_fold_resid_corr": float(np.mean(within)),
        "within_fold_resid_corr_std": float(np.std(within)),
        "fold_mean_shift": fold_mean_shift,
        "resid_z_chi2": float(chi),
        "resid_var_spread": var_spread,
        "rare_income_corr": safe_corr(rare_income, cand_rank),
        "rare_token_corr": safe_corr(rare_token, cand_rank),
        "fold_means": fold_means,
    }


def bootstrap_delta(y: np.ndarray, base: np.ndarray, cand: np.ndarray, n_sub: int, B: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n_sub)
        yb = y[idx]
        if yb.min() == yb.max():
            diffs[b] = 0.0
            continue
        diffs[b] = fast_auc(yb, cand[idx]) - fast_auc(yb, base[idx])
    return {
        "n_sub": int(n_sub),
        "B": int(B),
        "mean": float(diffs.mean()),
        "std": float(diffs.std(ddof=1)),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
        "prob_pos": float((diffs > 0).mean()),
    }


def summarize_oof(y: np.ndarray, oof: np.ndarray, fold_idx: list[np.ndarray], base_fold: list[float]) -> dict:
    fa = [fast_auc(y[ix], oof[ix]) for ix in fold_idx]
    won = int(sum(fa[i] > base_fold[i] + 1e-15 for i in range(5)))
    return {
        "auc": float(roc_auc_score(y, oof)),
        "fold_aucs": [float(x) for x in fa],
        "fold_std": float(np.std(fa)),
        "fold_min": float(np.min(fa)),
        "fold_max": float(np.max(fa)),
        "folds_won": won,
    }


def greedy_nested(
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fold_idx: list[np.ndarray],
    base_fold: list[float],
    columns: dict[str, np.ndarray],
    start_name: str | None,
    max_add: int = 25,
) -> dict:
    """Strictly nested greedy forward selection with non-negative convex weights.

    start_name=None means start from the best solo column chosen on each outer-train split.
    """
    names = list(columns.keys())
    n = len(y)
    # Predictions after k additions, stored per step for the progression table.
    step_oof = [np.zeros(n, dtype=np.float64) for _ in range(max_add + 1)]
    step_test_parts: list[list[np.ndarray]] = [[] for _ in range(max_add + 1)]
    fold_hist = []
    test_cols = columns  # caller passes OOF columns; test handled outside if needed

    for fi, (tr_i, va_i) in enumerate(folds):
        yt = y[tr_i]
        if start_name is None:
            best_s, best_a = names[0], -1.0
            for nm in names:
                a = fast_auc(yt, columns[nm][tr_i])
                if a > best_a:
                    best_a, best_s = a, nm
            start = best_s
        else:
            start = start_name
        cur = columns[start][tr_i].astype(np.float64).copy()
        cur_auc = fast_auc(yt, cur)
        weights = {start: 1.0}
        history = [{"step": 0, "added": start, "train_auc": float(cur_auc), "weights": dict(weights)}]
        # Held-out prediction at step 0
        # Reconstruct validation score from weights.
        def predict(ix: np.ndarray, wmap: dict[str, float]) -> np.ndarray:
            out = np.zeros(len(ix), dtype=np.float64)
            for nm, w in wmap.items():
                if w:
                    out += w * columns[nm][ix]
            return out

        step_oof[0][va_i] = predict(va_i, weights)
        last_pred_va = step_oof[0][va_i]
        for step in range(1, max_add + 1):
            best_gain = 1e-6
            best_j = None
            best_a = 0.0
            best_auc = cur_auc
            for nm in names:
                col = columns[nm][tr_i]
                for a in (0.02, 0.01):
                    auc = fast_auc(yt, (1.0 - a) * cur + a * col)
                    gain = auc - cur_auc
                    if gain > best_gain:
                        best_gain = gain
                        best_j = nm
                        best_a = a
                        best_auc = auc
            if best_j is None:
                # Keep later steps equal to the stopped prediction.
                for s2 in range(step, max_add + 1):
                    step_oof[s2][va_i] = last_pred_va
                break
            cur = (1.0 - best_a) * cur + best_a * columns[best_j][tr_i]
            cur_auc = best_auc
            for k in list(weights):
                weights[k] *= (1.0 - best_a)
            weights[best_j] = weights.get(best_j, 0.0) + best_a
            last_pred_va = predict(va_i, weights)
            step_oof[step][va_i] = last_pred_va
            history.append(
                {
                    "step": step,
                    "added": best_j,
                    "alpha": best_a,
                    "train_auc": float(cur_auc),
                    "gain": float(best_gain),
                }
            )
            if step == max_add:
                pass
        else:
            pass
        # If the loop ended by break, later steps already filled. If it completed max_add, done.
        filled_until = history[-1]["step"]
        if filled_until < max_add and history[-1].get("added") is not None:
            # If stopped by exhausting max_add, filled_until == max_add.
            # If stopped early, the break path filled the rest.
            pass
        fold_hist.append({"fold": fi, "start": start, "history": history, "final_weights": {k: float(v) for k, v in weights.items() if v > 1e-6}})
        log(f"    fold {fi}: start={start} adds={filled_until} train_auc={history[-1]['train_auc']:.6f}")

    progression = []
    prev = None
    best_step = 0
    best_auc = -1.0
    for step in range(max_add + 1):
        sm = summarize_oof(y, step_oof[step], fold_idx, base_fold)
        sm["step"] = step
        progression.append(sm)
        if sm["auc"] > best_auc + 1e-12:
            best_auc = sm["auc"]
            best_step = step
        # Stop reporting preference: choose the step with best nested OOF, but do not
        # use later steps that fail to improve nested OOF by > 1e-6 over the previous best.
        if prev is not None and sm["auc"] < prev + 1e-6 and step > 0:
            pass
        prev = sm["auc"]

    # Select the earliest step whose nested OOF is within 1e-6 of the best nested OOF
    # among steps that improved. This keeps the reported model nested-evaluated.
    chosen = 0
    chosen_auc = progression[0]["auc"]
    for sm in progression[1:]:
        if sm["auc"] > chosen_auc + 1e-6:
            chosen = sm["step"]
            chosen_auc = sm["auc"]
        elif sm["auc"] <= chosen_auc + 1e-6:
            # Nested OOF stopped improving by > 1e-6.
            break
    return {
        "progression": progression,
        "chosen_step": int(chosen),
        "oof": step_oof[chosen],
        "summary": progression[chosen],
        "fold_hist": fold_hist,
        "best_step_seen": int(best_step),
    }


def build_test_from_greedy(fold_hist: list[dict], chosen_step: int, test_columns: dict[str, np.ndarray]) -> np.ndarray:
    n_te = next(iter(test_columns.values())).shape[0]
    acc = np.zeros(n_te, dtype=np.float64)
    for fh in fold_hist:
        weights = {fh["start"]: 1.0}
        hist = fh["history"]
        for rec in hist[1:]:
            if rec["step"] > chosen_step:
                break
            a = float(rec["alpha"])
            for k in list(weights):
                weights[k] *= (1.0 - a)
            weights[rec["added"]] = weights.get(rec["added"], 0.0) + a
        pred = np.zeros(n_te, dtype=np.float64)
        for nm, w in weights.items():
            if w:
                pred += w * test_columns[nm]
        acc += pred / len(fold_hist)
    return acc


def nested_linear_stack(
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    folds_arr: np.ndarray,
    feat_oof: np.ndarray,
    feat_te: np.ndarray,
    kind: str,
) -> dict:
    """Nested L2 stack. C/alpha chosen on one inner fold of the outer train."""
    n, m = feat_oof.shape
    oof = np.zeros(n, dtype=np.float64)
    te = np.zeros(feat_te.shape[0], dtype=np.float64)
    chosen = []
    grid = [0.03, 0.3, 3.0] if kind == "logit" else [1.0, 10.0, 100.0]
    for fi, (tr_i, va_i) in enumerate(folds):
        # Inner validation fold: the next outer fold that is inside the training split.
        inner_f = (fi + 1) % 5
        if inner_f == fi:
            inner_f = (fi + 2) % 5
        inner_va = tr_i[folds_arr[tr_i] == inner_f]
        inner_tr = tr_i[folds_arr[tr_i] != inner_f]
        mu = feat_oof[inner_tr].mean(axis=0)
        sd = feat_oof[inner_tr].std(axis=0)
        sd[sd < 1e-8] = 1.0
        best_c, best_auc = grid[0], -1.0
        for c in grid:
            if kind == "logit":
                mdl = LogisticRegression(C=c, solver="lbfgs", max_iter=250, tol=1e-4)
                mdl.fit((feat_oof[inner_tr] - mu) / sd, y[inner_tr])
                pred = mdl.decision_function((feat_oof[inner_va] - mu) / sd)
            else:
                mdl = Ridge(alpha=c)
                mdl.fit((feat_oof[inner_tr] - mu) / sd, y[inner_tr])
                pred = mdl.predict((feat_oof[inner_va] - mu) / sd)
            auc = fast_auc(y[inner_va], pred)
            if auc > best_auc:
                best_auc, best_c = auc, c
        mu = feat_oof[tr_i].mean(axis=0)
        sd = feat_oof[tr_i].std(axis=0)
        sd[sd < 1e-8] = 1.0
        if kind == "logit":
            mdl = LogisticRegression(C=best_c, solver="lbfgs", max_iter=250, tol=1e-4)
            mdl.fit((feat_oof[tr_i] - mu) / sd, y[tr_i])
            oof[va_i] = mdl.decision_function((feat_oof[va_i] - mu) / sd)
            te += mdl.decision_function((feat_te - mu) / sd) / len(folds)
        else:
            mdl = Ridge(alpha=best_c)
            mdl.fit((feat_oof[tr_i] - mu) / sd, y[tr_i])
            oof[va_i] = mdl.predict((feat_oof[va_i] - mu) / sd)
            te += mdl.predict((feat_te - mu) / sd) / len(folds)
        chosen.append(float(best_c))
        log(f"    {kind} fold {fi}: param={best_c} inner_auc={best_auc:.6f}")
    return {"oof": oof, "test": te, "params": chosen, "kind": kind}


def file_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file())


def main() -> None:
    t0 = time.time()
    log("[audit] loading canonical tables")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    y = (train["attrition"].astype(str).str.lower() == "yes").to_numpy(np.int8)
    train_ids = train["id"].to_numpy()
    test_ids = test["id"].to_numpy()
    assert len(y) == N_TR and len(test_ids) == N_TE

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(N_TR), y))
    folds_arr = np.empty(N_TR, dtype=np.int8)
    fold_idx = []
    for fi, (_, va) in enumerate(folds):
        folds_arr[va] = fi
        fold_idx.append(va)
    global SCREEN_MASK
    SCREEN_MASK = np.zeros(N_TR, dtype=bool)
    SCREEN_MASK[::4] = True

    sb_folds = np.load(SB / "folds_skf5_seed42.npy").astype(np.int64)
    sb_fold_match = float(np.mean(sb_folds == folds_arr))

    monthly = train["monthly_income"].to_numpy()
    # Frequency of exact monthly_income values.
    inc_counts = pd.Series(monthly).value_counts()
    rare_vals = set(inc_counts[inc_counts <= 5].index.tolist())
    rare_income = np.array([v in rare_vals for v in monthly], dtype=bool)
    if int(rare_income.sum()) < 200:
        # Fall back to the least frequent decile of values if exact values are not rare.
        thr = float(inc_counts.quantile(0.10))
        rare_vals = set(inc_counts[inc_counts <= max(thr, 5)].index.tolist())
        rare_income = np.array([v in rare_vals for v in monthly], dtype=bool)

    rare_token = np.zeros(N_TR, dtype=bool)
    for col in ["department", "job_role", "education_level", "work_mode", "marital_status", "gender", "job_level"]:
        if col not in train.columns:
            continue
        s = train[col].astype(str)
        vc = s.value_counts()
        rare = set(vc[vc <= 15].index.tolist())
        if not rare and len(vc):
            # No ultra-rare levels: use the least frequent level of this column.
            rare = {vc.index[-1]}
        if rare:
            rare_token |= s.isin(rare).to_numpy()
    log(f"[audit] rare_income rows={int(rare_income.sum())} rare_token rows={int(rare_token.sum())}")

    p4 = pd.read_parquet(P4_DIR / "oof.parquet")
    p4_te_df = pd.read_parquet(P4_DIR / "test_predictions.parquet")
    if not np.array_equal(p4["id"].to_numpy(), train_ids):
        p4 = p4.set_index("id").loc[train_ids].reset_index()
    if not np.array_equal(p4_te_df["id"].to_numpy(), test_ids):
        p4_te_df = p4_te_df.set_index("id").loc[test_ids].reset_index()
    p4_oof = p4["Part4_v35"].to_numpy(np.float64)
    p4_te = p4_te_df["Part4_v35"].to_numpy(np.float64)
    p4_rank = to_rank_pct(p4_oof)
    p4_z = to_probit_from_rankpct(p4_rank)
    p4_te_rank = to_rank_pct(p4_te)
    p4_te_z = to_probit_from_rankpct(p4_te_rank)
    p4_auc = float(roc_auc_score(y, p4_oof))
    p4_fold = fold_aucs(y, p4_oof, fold_idx)
    log(f"[audit] Part4_v35 AUC={p4_auc:.6f} folds={[round(a, 6) for a in p4_fold]}")

    p4_diag = residual_diagnostics(y, p4_rank, p4_z, p4_rank, p4_z, folds_arr, rare_income, rare_token)
    # Residual of Part4 against itself is identically zero; recompute a self-stability baseline
    # using fold means of its own rank predictions and a chi2 of fold-mean rank shift.
    p4_fold_means = [float(p4_rank[folds_arr == f].mean()) for f in range(5)]
    log(f"[audit] Part4 fold-mean shift={max(p4_fold_means) - min(p4_fold_means):.6f} rare_income_corr={p4_diag['rare_income_corr']}")

    members = pd.read_csv(SB / "members.csv")
    mem_map = {str(r["name"]): r for _, r in members.iterrows()}

    records = []
    # noir1112
    for fn in sorted(os.listdir(NOIR)):
        if fn.startswith("oof_") and fn.endswith(".csv"):
            stem = fn[4:-4]
            records.append(
                {
                    "name": f"noir1112_{stem}",
                    "source": "noir1112",
                    "oof_path": NOIR / fn,
                    "test_path": NOIR / f"test_{stem}.csv",
                    "group": "shared",
                    "folds_check": "exact",
                }
            )
    for fn in sorted(os.listdir(SB / "oof")):
        if not fn.endswith(".npy"):
            continue
        nm = fn[:-4]
        meta = mem_map.get(nm)
        fc = str(meta["folds_check"]) if meta is not None and pd.notna(meta["folds_check"]) else "unknown"
        records.append(
            {
                "name": nm,
                "source": "super_bank_393",
                "oof_path": SB / "oof" / fn,
                "test_path": SB / "test" / fn,
                "group": "shared",
                "folds_check": fc,
            }
        )
    other_oof = SB / "other_folds" / "oof"
    if other_oof.exists():
        for fn in sorted(os.listdir(other_oof)):
            if not fn.endswith(".npy"):
                continue
            nm = fn[:-4]
            meta = mem_map.get(nm)
            fc = str(meta["folds_check"]) if meta is not None and pd.notna(meta["folds_check"]) else "other_folds"
            records.append(
                {
                    "name": nm,
                    "source": "super_bank_393_other_folds",
                    "oof_path": other_oof / fn,
                    "test_path": SB / "other_folds" / "test" / fn,
                    "group": "other_folds",
                    "folds_check": fc,
                }
            )

    log(f"[audit] candidates queued: {len(records)}")
    rows = []
    rejected = []
    partial_path = CACHE / "audit_rows_partial.jsonl"
    done_names = set()
    if partial_path.exists():
        with partial_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec_done = json.loads(line)
                if rec_done.get("_kind") == "reject":
                    rejected.append(rec_done["payload"])
                    done_names.add(rec_done["payload"]["name"])
                else:
                    rows.append(rec_done)
                    done_names.add(rec_done["name"])
        log(f"[audit] resuming with {len(done_names)} cached candidates")
    # Cache rank percentiles and probits for models that pass integrity, as float32 memmaps on disk.
    # Keep only arrays needed later in a name->path map of cached probit OOF/test.
    cache_index = {}

    p4_prob = as_prob(p4_oof, "prob")
    p4_logit = as_logit(p4_oof, "prob")

    for i, rec in enumerate(records):
        if (i + 1) % 25 == 0 or i == 0:
            log(f"  scan {i + 1}/{len(records)} elapsed={time.time() - t0:.0f}s")
        if rec["name"] in done_names:
            continue
        if not Path(rec["test_path"]).exists():
            item = {"name": rec["name"], "source": rec["source"], "reason": "missing_test"}
            rejected.append(item)
            with partial_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"_kind": "reject", "payload": item}) + "\n")
            continue
        oof_info = load_candidate(Path(rec["oof_path"]), N_TR, train_ids)
        if not oof_info["ok"]:
            rejected.append({"name": rec["name"], "source": rec["source"], "reason": "oof_" + oof_info["reason"]})
            continue
        te_info = load_candidate(Path(rec["test_path"]), N_TE, test_ids)
        if not te_info["ok"]:
            rejected.append({"name": rec["name"], "source": rec["source"], "reason": "test_" + te_info["reason"]})
            continue
        a = oof_info["arr"]
        ta = te_info["arr"]
        rank_pct = to_rank_pct(a)
        z = to_probit_from_rankpct(rank_pct)
        te_rank = to_rank_pct(ta)
        te_z = to_probit_from_rankpct(te_rank)
        solo = float(roc_auc_score(y, a))
        # If AUC is below 0.5, the score may be inverted; still record the raw AUC.
        fa = fold_aucs(y, a, fold_idx)
        corr = spearman_from_rankpct(rank_pct, p4_rank)
        diag = residual_diagnostics(y, rank_pct, z, p4_rank, p4_z, folds_arr, rare_income, rare_token)
        alt_name = name_alt_split(rec["name"], rec["folds_check"]) or rec["group"] == "other_folds"

        nest = nested_1d_screen(p4_z.astype(np.float64), z.astype(np.float64), y, folds, p4_fold)
        scale_best = "rank"
        scale_delta = nest["blend_auc"] - p4_auc
        scale_notes = {"rank": nest["blend_auc"] - p4_auc}

        # Probability / logit scales are evaluated exactly after the rank screen,
        # and only for candidates that remain competitive.
        run_extra = False
        if run_extra:
            pass

        # Persist probit OOF/test for stacking.
        np.save(CACHE / f"{rec['source']}__{rec['name']}__oof.npy", z)
        np.save(CACHE / f"{rec['source']}__{rec['name']}__te.npy", te_z)
        cache_index[rec["name"]] = rec["source"]

        row = {
                "name": rec["name"],
                "source": rec["source"],
                "group": rec["group"],
                "folds_check": rec["folds_check"],
                "family": family_of(rec["name"]),
                "rare_family": rare_family(rec["name"]),
                "alt_name_flag": bool(alt_name),
                "scale": oof_info["scale"],
                "test_scale": te_info["scale"],
                "has_id": oof_info["has_id"],
                "id_aligned": oof_info["id_aligned"],
                "sorted_by_id": oof_info["sorted_by_id"],
                "reordered": oof_info["reordered"],
                "solo_auc": solo,
                "fold_aucs": fa,
                "fold_min": float(np.min(fa)),
                "fold_max": float(np.max(fa)),
                "fold_std": float(np.std(fa)),
                "rank_corr_p4": corr,
                "nested_exact": False,
                "nested_delta": float(nest["blend_auc"] - p4_auc),
                "nested_auc": float(nest["blend_auc"]),
                "nested_w": float(nest["mean_w"]),
                "folds_won": int(nest["folds_won"]),
                "scale_best": scale_best,
                "scale_best_delta": float(scale_delta),
                "delta_rank": float(scale_notes.get("rank", np.nan)),
                "delta_prob": float(scale_notes.get("prob", np.nan)),
                "delta_logit": float(scale_notes.get("logit", np.nan)),
                **{k: diag[k] for k in diag if k != "fold_means"},
            }
        rows.append(row)
        with partial_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        del a, ta, rank_pct, z, te_z, nest

    df = pd.DataFrame(rows)
    log(f"[audit] screen parsed={len(df)} rejected={len(rejected)} elapsed={time.time() - t0:.0f}s")

    # Exact nested rank blend for the candidates that can affect the top tables or the stack.
    exact_names = set()
    if len(df):
        exact_names.update(df.sort_values("nested_delta", ascending=False)["name"].head(80).tolist())
        exact_names.update(df.sort_values("solo_auc", ascending=False)["name"].head(20).tolist())
        exact_names.update(df.loc[df["source"] == "noir1112", "name"].tolist())
        exact_names.update(df.loc[df["rare_family"].notna() & (df["nested_delta"] > 0), "name"].tolist())
    rec_by_name = {r["name"]: r for r in records}
    log(f"[audit] exact nested pass on {len(exact_names)} candidates")
    for j, nm in enumerate(sorted(exact_names)):
        if (j + 1) % 20 == 0 or j == 0:
            log(f"  exact {j + 1}/{len(exact_names)} elapsed={time.time() - t0:.0f}s")
        rec = rec_by_name[nm]
        info = load_candidate(Path(rec["oof_path"]), N_TR, train_ids)
        if not info["ok"]:
            continue
        a = info["arr"]
        z = to_probit_from_rankpct(to_rank_pct(a)).astype(np.float64)
        nest = nested_1d(p4_z.astype(np.float64), z, y, folds, p4_fold)
        scale_best = "rank"
        scale_delta = nest["blend_auc"] - p4_auc
        delta_prob = np.nan
        delta_logit = np.nan
        if scale_delta > 0 or rec["source"] == "noir1112":
            cand_prob = as_prob(a, info["scale"])
            nest_p = nested_1d(p4_prob, cand_prob, y, folds, p4_fold)
            delta_prob = nest_p["blend_auc"] - p4_auc
            if delta_prob > scale_delta:
                scale_best = "prob"
                scale_delta = delta_prob
            cand_lg = as_logit(a, "logit" if info["scale"] == "logit" else "prob")
            nest_l = nested_1d(p4_logit, cand_lg, y, folds, p4_fold)
            delta_logit = nest_l["blend_auc"] - p4_auc
            if delta_logit > scale_delta:
                scale_best = "logit"
                scale_delta = delta_logit
        ix = df.index[df["name"] == nm]
        df.loc[ix, "nested_exact"] = True
        df.loc[ix, "nested_delta"] = float(nest["blend_auc"] - p4_auc)
        df.loc[ix, "nested_auc"] = float(nest["blend_auc"])
        df.loc[ix, "nested_w"] = float(nest["mean_w"])
        df.loc[ix, "folds_won"] = int(nest["folds_won"])
        df.loc[ix, "delta_rank"] = float(nest["blend_auc"] - p4_auc)
        df.loc[ix, "delta_prob"] = float(delta_prob) if np.isfinite(delta_prob) else np.nan
        df.loc[ix, "delta_logit"] = float(delta_logit) if np.isfinite(delta_logit) else np.nan
        df.loc[ix, "scale_best"] = scale_best
        df.loc[ix, "scale_best_delta"] = float(scale_delta)
        del a, z, nest

    df.to_csv(CACHE / "audit_rows.csv", index=False)
    log(f"[audit] parsed={len(df)} rejected={len(rejected)} elapsed={time.time() - t0:.0f}s")

    # Flag alternate-split / leakage signatures relative to the shared-bank distribution.
    shared = df[df["group"] == "shared"]
    chi_med = float(shared["resid_z_chi2"].median()) if len(shared) else 0.0
    chi_mad = float((shared["resid_z_chi2"] - chi_med).abs().median()) + 1e-9 if len(shared) else 1.0
    shift_med = float(shared["fold_mean_shift"].median()) if len(shared) else 0.0
    shift_mad = float((shared["fold_mean_shift"] - shift_med).abs().median()) + 1e-9 if len(shared) else 1.0
    p4_income = p4_diag["rare_income_corr"]
    p4_token = p4_diag["rare_token_corr"]

    flags = []
    for _, r in df.iterrows():
        reasons = []
        if r["group"] == "other_folds" or bool(r["alt_name_flag"]):
            reasons.append("declared_or_named_alt_split")
        chi_z = (float(r["resid_z_chi2"]) - chi_med) / (1.4826 * chi_mad)
        shift_z = (float(r["fold_mean_shift"]) - shift_med) / (1.4826 * shift_mad)
        if chi_z > 6.0 and shift_z > 4.0:
            reasons.append("abnormal_cross_fold_residual")
        if np.isfinite(r["rare_income_corr"]) and np.isfinite(p4_income) and float(r["rare_income_corr"]) > float(p4_income) + 0.08:
            reasons.append("tight_monthly_income_alignment")
        if np.isfinite(r["rare_token_corr"]) and np.isfinite(p4_token) and float(r["rare_token_corr"]) > float(p4_token) + 0.08:
            reasons.append("tight_rare_token_alignment")
        if float(r["solo_auc"]) > p4_auc + 0.002 and float(r["rank_corr_p4"]) < 0.90:
            reasons.append("solo_auc_outlier")
        flags.append(";".join(reasons))
    df["flags"] = flags
    df["stat_flag"] = df["flags"].str.contains("abnormal_cross_fold_residual|tight_|solo_auc_outlier", regex=True)
    df.to_csv(CACHE / "audit_rows.csv", index=False)

    # Part4 self chi2 is ~0 against itself; report fold-mean shift and whether known alt-split models are flagged.
    known_alt = df[df["alt_name_flag"] | (df["group"] == "other_folds")]
    flagged = df[df["flags"].astype(str).str.len() > 0]

    # Greedy pool: integrity-passing shared models that are not leakage-flagged.
    # Include declared 10f names that sit in the shared group unless statistically abnormal,
    # but exclude other_folds and leakage flags.
    elig = df[
        (df["group"] == "shared")
        & (~df["stat_flag"])
        & (df["solo_auc"] >= 0.80)
    ].copy()
    elig = elig.sort_values(["nested_delta", "solo_auc"], ascending=False)

    pool_names = []
    # Prefer models that add something, then fill with diverse strong models.
    for _, r in elig.iterrows():
        if float(r["nested_delta"]) > 0 or float(r["solo_auc"]) >= 0.8365 or (r["rare_family"] and float(r["nested_delta"]) > -0.00002):
            pool_names.append(r["name"])
        if len(pool_names) >= 36:
            break
    if len(pool_names) < 12:
        pool_names = elig["name"].head(24).tolist()

    # Drop near-duplicates using cached probits.
    kept = []
    kept_z = []
    name_to_source = {r["name"]: r["source"] for _, r in df.iterrows()}

    def load_z(name: str, kind: str) -> np.ndarray:
        src = name_to_source[name]
        return np.load(CACHE / f"{src}__{name}__{kind}.npy").astype(np.float64)

    for nm in pool_names:
        z = load_z(nm, "oof")
        dup = False
        for prev in kept_z:
            c = float(np.corrcoef(z, prev)[0, 1])
            if c > 0.9995:
                dup = True
                break
        if not dup:
            kept.append(nm)
            kept_z.append(z)
        if len(kept) >= 28:
            break
    log(f"[audit] greedy pool ({len(kept)}): {kept}")

    columns = {"Part4_v35": p4_z.astype(np.float64)}
    test_columns = {"Part4_v35": p4_te_z.astype(np.float64)}
    for nm, z in zip(kept, kept_z):
        columns[nm] = z
        test_columns[nm] = load_z(nm, "te")

    log("[audit] nested greedy from Part4_v35")
    g_anchor = greedy_nested(y, folds, fold_idx, p4_fold, columns, "Part4_v35", max_add=25)
    g_anchor_test = build_test_from_greedy(g_anchor["fold_hist"], g_anchor["chosen_step"], test_columns)

    standalone_cols = {nm: columns[nm] for nm in kept}
    standalone_te = {nm: test_columns[nm] for nm in kept}
    log("[audit] nested greedy standalone without Part4_v35")
    g_solo = greedy_nested(y, folds, fold_idx, p4_fold, standalone_cols, None, max_add=25)
    g_solo_test = build_test_from_greedy(g_solo["fold_hist"], g_solo["chosen_step"], standalone_te)

    # Stack features: Part4 + pool (cap columns for runtime).
    stack_names = ["Part4_v35"] + kept[:20]
    X = np.column_stack([columns[nm] for nm in stack_names]).astype(np.float64)
    XT = np.column_stack([test_columns[nm] for nm in stack_names]).astype(np.float64)
    # Rank features: global rank percentiles, label-free.
    Xr = np.column_stack([to_rank_pct(columns[nm]) for nm in stack_names]).astype(np.float64)
    XTr = np.column_stack([to_rank_pct(test_columns[nm]) for nm in stack_names]).astype(np.float64)

    log("[audit] nested logit stack with Part4_v35")
    st_logit = nested_linear_stack(y, folds, folds_arr, X, XT, "logit")
    log("[audit] nested ridge stack with Part4_v35")
    st_ridge = nested_linear_stack(y, folds, folds_arr, X, XT, "ridge")
    log("[audit] nested rank-logit stack with Part4_v35")
    st_rank = nested_linear_stack(y, folds, folds_arr, Xr, XTr, "logit")

    stack_names_solo = kept[:20]
    Xs = np.column_stack([columns[nm] for nm in stack_names_solo]).astype(np.float64)
    XTs = np.column_stack([test_columns[nm] for nm in stack_names_solo]).astype(np.float64)
    Xsr = np.column_stack([to_rank_pct(columns[nm]) for nm in stack_names_solo]).astype(np.float64)
    XTsr = np.column_stack([to_rank_pct(test_columns[nm]) for nm in stack_names_solo]).astype(np.float64)
    log("[audit] nested logit stack without Part4_v35")
    st_logit_solo = nested_linear_stack(y, folds, folds_arr, Xs, XTs, "logit")
    log("[audit] nested ridge stack without Part4_v35")
    st_ridge_solo = nested_linear_stack(y, folds, folds_arr, Xs, XTs, "ridge")
    log("[audit] nested rank-logit stack without Part4_v35")
    st_rank_solo = nested_linear_stack(y, folds, folds_arr, Xsr, XTsr, "logit")

    candidates_final = {
        "Part4_v35": (p4_oof, p4_te),
        "greedy_from_part4": (g_anchor["oof"], g_anchor_test),
        "greedy_standalone": (g_solo["oof"], g_solo_test),
        "logit_stack_with_part4": (st_logit["oof"], st_logit["test"]),
        "ridge_stack_with_part4": (st_ridge["oof"], st_ridge["test"]),
        "rank_stack_with_part4": (st_rank["oof"], st_rank["test"]),
        "logit_stack_standalone": (st_logit_solo["oof"], st_logit_solo["test"]),
        "ridge_stack_standalone": (st_ridge_solo["oof"], st_ridge_solo["test"]),
        "rank_stack_standalone": (st_rank_solo["oof"], st_rank_solo["test"]),
    }
    final_summaries = {}
    for nm, (oo, tt) in candidates_final.items():
        sm = summarize_oof(y, oo, fold_idx, p4_fold)
        sm["delta_vs_p4"] = sm["auc"] - p4_auc
        final_summaries[nm] = sm
        log(f"[audit] {nm}: AUC={sm['auc']:.6f} delta={sm['delta_vs_p4']:+.6f} won={sm['folds_won']}/5 std={sm['fold_std']:.6f}")

    best_name = max(final_summaries, key=lambda k: final_summaries[k]["auc"])
    best_oof, best_te = candidates_final[best_name]
    boot = bootstrap_delta(y, p4_oof, best_oof, PUBLIC_LB_N, BOOT_B, seed=42)
    log(f"[audit] best={best_name} bootstrap 95% CI [{boot['ci95_low']:+.6f}, {boot['ci95_high']:+.6f}]")

    # Also bootstrap the best gain versus Part4 even if best is Part4 (delta ~ 0).
    np.save(MODELS / "oof_bank_audit_best.npy", np.asarray(best_oof, dtype=np.float32))
    np.save(MODELS / "test_bank_audit_best.npy", np.asarray(best_te, dtype=np.float32))

    # Submission scores as a monotone rank percentile so values lie in (0, 1).
    te_score = np.asarray(best_te, dtype=np.float64)
    te_sub = (rankdata(te_score, method="average") / (len(te_score) + 1.0)).astype(np.float64)
    sub = pd.DataFrame({"id": test_ids, "attrition": te_sub})
    assert len(sub) == N_TE
    assert np.array_equal(sub["id"].to_numpy(), test_ids)
    assert np.isfinite(sub["attrition"].to_numpy()).all()
    assert int(sub["attrition"].isna().sum()) == 0
    sub_path = SUBS / "submission_bank_audit_d19.csv"
    sub.to_csv(sub_path, index=False)

    # Own best check.
    own_note = {}
    own_path = MODELS / "oof_av_plus_prev_own.npy"
    if not own_path.exists():
        own_path = MODELS / "oof_av_stack.npy"
    if own_path.exists():
        own = np.load(own_path).astype(np.float64).ravel()
        if own.size == N_TR:
            own_note = {"path": str(own_path.name), "auc": float(roc_auc_score(y, own))}

    inv = {
        "noir1112_files": file_count(NOIR),
        "super_bank_393_files": file_count(SB),
        "super_bank_shared_oof": len(list((SB / "oof").glob("*.npy"))),
        "super_bank_shared_test": len(list((SB / "test").glob("*.npy"))),
        "super_bank_other_oof": len(list((SB / "other_folds" / "oof").glob("*.npy"))) if (SB / "other_folds" / "oof").exists() else 0,
        "noir_models": int((df["source"] == "noir1112").sum()) if len(df) else 0,
        "parsed": int(len(df)),
        "rejected": rejected,
        "sb_fold_match": sb_fold_match,
    }

    meta = {
        "runtime_sec": round(time.time() - t0, 1),
        "cpu_only": True,
        "submissions_made": 0,
        "part4_auc": p4_auc,
        "part4_fold_aucs": p4_fold,
        "part4_test_source": "test_predictions.parquet:Part4_v35",
        "own_best": own_note,
        "inventory": {k: v for k, v in inv.items() if k != "rejected"},
        "n_rejected": len(rejected),
        "rejected": rejected,
        "n_parsed": int(len(df)),
        "n_flagged": int(len(flagged)),
        "flagged": flagged[["name", "source", "flags", "solo_auc", "resid_z_chi2", "fold_mean_shift"]].to_dict("records") if len(flagged) else [],
        "known_alt_split_n": int(len(known_alt)),
        "known_alt_flagged_n": int((known_alt["flags"].astype(str).str.len() > 0).sum()) if len(known_alt) else 0,
        "part4_diag": {
            "fold_mean_shift": float(max(p4_fold_means) - min(p4_fold_means)),
            "rare_income_corr": p4_diag["rare_income_corr"],
            "rare_token_corr": p4_diag["rare_token_corr"],
            "note": "Part4_v35 residual against itself is identically zero, so its self z_chi2 is not informative. Detector calibration uses shared-bank residual distributions versus Part4_v35.",
        },
        "greedy_pool": kept,
        "greedy_from_part4": {
            "chosen_step": g_anchor["chosen_step"],
            "summary": g_anchor["summary"],
            "progression": g_anchor["progression"],
        },
        "greedy_standalone": {
            "chosen_step": g_solo["chosen_step"],
            "summary": g_solo["summary"],
            "progression": g_solo["progression"],
        },
        "final_summaries": final_summaries,
        "best_name": best_name,
        "best_auc": final_summaries[best_name]["auc"],
        "bootstrap_delta_vs_part4": boot,
        "submission": str(sub_path),
        "submission_rows": int(len(sub)),
        "submission_id_exact": True,
        "submission_nan": 0,
    }
    (MODELS / "meta_audit_oof_banks.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")

    # Report
    lines = []
    lines.append("# S6E12 OOF bank audit (d19)")
    lines.append("")
    lines.append("CPU-only audit of the noir1112 prediction bank and the dariushafshar super-bank.")
    lines.append("Canonical split: `StratifiedKFold(5, shuffle=True, random_state=42)` on 699,689 training rows.")
    lines.append(f"Runtime: {meta['runtime_sec']:.1f}s. **Submissions made: 0.**")
    lines.append("")
    lines.append("## Dataset inventory")
    lines.append("")
    lines.append(f"- `data/oof_banks_d19/noir1112/`: {inv['noir1112_files']} files, {inv['noir_models']} OOF models parsed.")
    lines.append(f"- `data/oof_banks_d19/super_bank_393/`: {inv['super_bank_393_files']} files; shared OOF {inv['super_bank_shared_oof']}, shared test {inv['super_bank_shared_test']}, other-fold OOF {inv['super_bank_other_oof']}.")
    lines.append(f"- Super-bank `folds_skf5_seed42.npy` match vs canonical folds: {sb_fold_match:.6f}.")
    lines.append(f"- Models parsed: {len(df)}. Models rejected for integrity/split issues: {len(rejected)}.")
    if rejected:
        lines.append("- Rejected:")
        for item in rejected:
            lines.append(f"  - `{item['name']}` ({item['source']}): {item['reason']}")
    else:
        lines.append("- No candidate failed the row-count, finiteness, non-constant, id-alignment, or matching-test checks.")
    n_other = int((df["group"] == "other_folds").sum()) if len(df) else 0
    lines.append(f"- Alternate-split members retained for audit but excluded from the primary stack: {n_other} other-fold models.")
    lines.append(f"- Statistical / alignment flags: {int(len(flagged))} models carry at least one detector flag (declared alternate split counts as a flag).")
    lines.append(f"- Known alternate-split or 10-fold/seed-named models: {int(len(known_alt))}, of which {int((known_alt['flags'].astype(str).str.len() > 0).sum()) if len(known_alt) else 0} were flagged.")
    lines.append(
        f"- Part4_v35 OOF AUC {p4_auc:.6f}. Fold-mean rank shift {max(p4_fold_means) - min(p4_fold_means):.6f}. "
        f"Rare monthly_income target correlation {p4_diag['rare_income_corr']}. Rare-token target correlation {p4_diag['rare_token_corr']}."
    )
    lines.append("- Part4_v35 is the anchor. Its residual against itself is zero, so it is not rejected by the self chi-square check. Detector thresholds are set from the shared-bank residual distribution relative to Part4_v35.")
    if own_note:
        lines.append(f"- Own best check `{own_note['path']}` OOF AUC {own_note['auc']:.6f} (reference 0.836941).")
    lines.append("")
    lines.append("## Rare-family spotlight")
    lines.append("")
    rare_df = df[df["rare_family"].notna()].copy() if len(df) else df
    if len(rare_df):
        lines.append("| Family | Count | Best solo AUC | Best model | Best nested Δ vs Part4_v35 |")
        lines.append("|---|---:|---:|---|---:|")
        for fam, g in rare_df.groupby("rare_family"):
            best = g.sort_values("solo_auc", ascending=False).iloc[0]
            best_add = g.sort_values("nested_delta", ascending=False).iloc[0]
            lines.append(
                f"| {fam} | {len(g)} | {best['solo_auc']:.6f} | `{best['name']}` | {best_add['nested_delta']:+.6f} |"
            )
        missing = [x for x in ["TabPFN", "TabICL", "LLM/GReaT", "NAM", "PyTabKit", "AutoGluon", "FT-Transformer"] if x not in set(rare_df["rare_family"])]
        if missing:
            lines.append("")
            lines.append("No models matched: " + ", ".join(missing) + ".")
    else:
        lines.append("No rare-family names were found.")
    lines.append("")
    lines.append("## Top 20 solo models")
    lines.append("")
    lines.append("| Model | Source | Family | Solo AUC | Fold min | Fold max | Fold std | Rank corr vs Part4_v35 | Flags |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for _, r in df.sort_values("solo_auc", ascending=False).head(20).iterrows():
        lines.append(
            f"| `{r['name']}` | {r['source']} | {r['family']} | {r['solo_auc']:.6f} | {r['fold_min']:.6f} | {r['fold_max']:.6f} | {r['fold_std']:.6f} | {r['rank_corr_p4']:.5f} | {r['flags'] or ''} |"
        )
    lines.append("")
    lines.append("## Top 20 adds_anything vs Part4_v35 (0.837823)")
    lines.append("")
    lines.append("Nested 5-fold rank/probit blend `(1-w)*norm.ppf(rank(Part4_v35)) + w*norm.ppf(rank(candidate))`, weight chosen on the outer training folds only, `w` in `[0, 0.5]`. The table uses the exact nested pass.")
    lines.append("")
    lines.append("| Model | Family | Nested Δ AUC | Weight w | Folds won | Rank corr | Best scale | Best-scale Δ | Flags |")
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---|")
    exact_df = df[df["nested_exact"] == True] if "nested_exact" in df.columns else df
    if len(exact_df) < 20:
        exact_df = df
    for _, r in exact_df.sort_values("nested_delta", ascending=False).head(20).iterrows():
        lines.append(
            f"| `{r['name']}` | {r['family']} | {r['nested_delta']:+.6f} | {r['nested_w']:.3f} | {int(r['folds_won'])}/5 | {r['rank_corr_p4']:.5f} | {r['scale_best']} | {r['scale_best_delta']:+.6f} | {r['flags'] or ''} |"
        )
    lines.append("")
    lines.append("## Greedy forward selection and nested stacks")
    lines.append("")
    lines.append("Forward selection uses non-negative convex weights, step sizes 0.02 and 0.01, at most 25 additions, and stops when the selection score no longer improves by more than 1e-6. The reported AUC is the nested outer-fold prediction.")
    lines.append("")
    lines.append("### Progression from Part4_v35")
    lines.append("")
    lines.append("| Step | Nested OOF AUC | Δ vs Part4_v35 | Fold std | Folds won |")
    lines.append("|---:|---:|---:|---:|---:|")
    for sm in g_anchor["progression"]:
        if sm["step"] > max(g_anchor["chosen_step"] + 1, 1) and sm["step"] > g_anchor["chosen_step"]:
            # Still show the chosen neighborhood; skip long flat tails after stop.
            if sm["step"] > g_anchor["chosen_step"] + 2:
                continue
        lines.append(
            f"| {sm['step']} | {sm['auc']:.6f} | {sm['auc'] - p4_auc:+.6f} | {sm['fold_std']:.6f} | {sm['folds_won']}/5 |"
        )
    lines.append("")
    lines.append(f"Chosen step from Part4_v35: {g_anchor['chosen_step']}.")
    lines.append("")
    lines.append("### Progression standalone (without Part4_v35)")
    lines.append("")
    lines.append("| Step | Nested OOF AUC | Δ vs Part4_v35 | Fold std | Folds won |")
    lines.append("|---:|---:|---:|---:|---:|")
    for sm in g_solo["progression"]:
        if sm["step"] > g_solo["chosen_step"] + 2:
            continue
        lines.append(
            f"| {sm['step']} | {sm['auc']:.6f} | {sm['auc'] - p4_auc:+.6f} | {sm['fold_std']:.6f} | {sm['folds_won']}/5 |"
        )
    lines.append("")
    lines.append(f"Chosen standalone step: {g_solo['chosen_step']}.")
    lines.append("")
    lines.append("### Nested stack comparison")
    lines.append("")
    lines.append("| Candidate | Nested OOF AUC | Δ vs Part4_v35 | Fold std | Folds won / 5 |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(f"| Part4_v35 anchor | {p4_auc:.6f} | {0.0:+.6f} | {float(np.std(p4_fold)):.6f} | — |")
    for nm, sm in final_summaries.items():
        if nm == "Part4_v35":
            continue
        lines.append(
            f"| {nm} | {sm['auc']:.6f} | {sm['delta_vs_p4']:+.6f} | {sm['fold_std']:.6f} | {sm['folds_won']}/5 |"
        )
    lines.append("")
    lines.append(
        f"Best verified nested candidate: **{best_name}**, nested OOF AUC **{final_summaries[best_name]['auc']:.6f}** "
        f"({final_summaries[best_name]['auc'] - p4_auc:+.6f} vs Part4_v35), fold std {final_summaries[best_name]['fold_std']:.6f}, "
        f"folds won {final_summaries[best_name]['folds_won']}/5."
    )
    lines.append(
        f"Public-LB-sized bootstrap of Δ AUC vs Part4_v35: n={PUBLIC_LB_N}, B={BOOT_B}, "
        f"mean {boot['mean']:+.6f}, 95% CI [{boot['ci95_low']:+.6f}, {boot['ci95_high']:+.6f}], "
        f"P(Δ>0)={boot['prob_pos']:.3f}."
    )
    if boot["ci95_low"] <= 0 <= boot["ci95_high"]:
        lines.append("The 95% bootstrap interval includes 0, so the nested gain is not statistically distinguishable from public-LB-sized noise.")
    elif boot["ci95_low"] > 0:
        lines.append("The 95% bootstrap interval is entirely above 0, so the nested gain is larger than this public-LB-sized noise band.")
    else:
        lines.append("The 95% bootstrap interval is entirely below 0, so the selected candidate does not beat Part4_v35 under this noise band.")
    lines.append("")
    lines.append("## Saved artifacts")
    lines.append("")
    lines.append("- `models/oof_bank_audit_best.npy`")
    lines.append("- `models/test_bank_audit_best.npy`")
    lines.append("- `submissions/submission_bank_audit_d19.csv` saved and verified locally: 299,867 rows, exact test ids, 0 NaNs/Infs.")
    lines.append("- `models/meta_audit_oof_banks.json`")
    lines.append("")
    lines.append("**0 submissions were made to Kaggle.** `submission_bank_audit_d19.csv` was saved and verified locally only.")
    lines.append("")
    (REPORTS / "audit_oof_banks_d19.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"[audit] wrote report and artifacts in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
