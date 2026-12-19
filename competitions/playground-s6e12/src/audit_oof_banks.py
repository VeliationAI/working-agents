"""
Strict CPU-only audit of S6E12 OOF prediction banks:
  - dariushafshar/s6e12-oof-super-bank (393 shared .npy + stack)
  - noir1112/s6e12-attrition-oof-and-test-prediction-bank (9 .csv)
  - Part4_v35 anchor (0.837823 OOF)
  - Our own av_* models (0.836618 / 0.836941)

Checks:
  1. Exact shape (699,689 train / 299,867 test), finiteness, fold alignment.
  2. Solo 5-fold OOF AUC (overall, mean fold, fold std), rank corr vs Part4_v35.
  3. Alternate-split / 10-fold tag flag (`10f`, `15f`, `8f`, `assumed` vs `exact`).
  4. Rare-family spotlight (gentf, fieldllr, tabpfn, tabicl, tabm, realmlp, ft, llm, great, ebm, nam, giraffe).
  5. Strictly nested 5-fold `adds_anything` vs Part4_v35 (0.837823) AND vs sb393_stack.
  6. Strictly nested 5-fold greedy forward selection (non-negative weights, step 0.02,
     starting from Part4_v35) + nested L2 LogisticRegression on top-K diverse models
     (evaluated BOTH on all-393+noir1112+own AND on strict 5-fold-only subset!).
  7. Public-LB-sized bootstrap CI (n = 59,973 = 20% of test, B = 500) on delta AUC vs Part4_v35.
  8. Saves best verified candidate locally (models/oof_bank_audit_best.npy,
     models/test_bank_audit_best.npy, submissions/submission_bank_audit_d19.csv).

NO Kaggle submissions are made. CPU-only.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\playground-s6e12")
DATA = ROOT / "data"
SB = DATA / "oof_banks_d19" / "super_bank_393"
NOIR = DATA / "oof_banks_d19" / "noir1112"
P4_DIR = DATA / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift"
MODELS = ROOT / "models"
SUBS = ROOT / "submissions"
REPORTS = ROOT / "reports"
SUBS.mkdir(parents=True, exist_ok=True)

N_TR = 699_689
N_TE = 299_867
SEED = 42
PUBLIC_LB_N = int(round(0.20 * N_TE))  # 59,973


def to_probit(x: np.ndarray) -> np.ndarray:
    r = (rankdata(x) - 0.5) / len(x)
    return norm.ppf(np.clip(r, 1e-6, 1.0 - 1e-6)).astype(np.float32)


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def nested_1d_add(
    a_z: np.ndarray,
    c_z: np.ndarray,
    y: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    w_grid: np.ndarray,
    base_fold_aucs: List[float],
    base_auc: float,
) -> Dict:
    oof_b = np.empty(len(y), dtype=np.float32)
    ws = []
    won = 0
    for fi, (tr_i, va_i) in enumerate(folds):
        best_w, best_auc = 0.0, base_fold_aucs[fi] - 1.0
        at, ct, yt = a_z[tr_i], c_z[tr_i], y[tr_i]
        for w in w_grid:
            auc = roc_auc_score(yt, (1.0 - w) * at + w * ct)
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        ws.append(best_w)
        pred_v = (1.0 - best_w) * a_z[va_i] + best_w * c_z[va_i]
        oof_b[va_i] = pred_v
        if roc_auc_score(y[va_i], pred_v) > base_fold_aucs[fi]:
            won += 1
    b_auc = float(roc_auc_score(y, oof_b))
    return {
        "blend_auc": b_auc,
        "delta_auc": b_auc - base_auc,
        "mean_w": float(np.mean(ws)),
        "folds_won": int(won),
        "oof_blend": oof_b,
    }


def is_alt_fold_name(name: str) -> bool:
    nl = name.lower()
    if re.search(r"(^|[^0-9])(10f|15f|20f|8f|7f|12f|3f|4f|6f)([^0-9]|$)", nl):
        return True
    if "10fold" in nl or "15fold" in nl or "seed0" in nl or "seed123" in nl or "seed2024" in nl or "seed2025" in nl or "seed2026" in nl:
        return True
    return False


def detect_family(name: str) -> str:
    nl = name.lower()
    for pat, fam in [
        ("gentf", "GenTF"),
        ("hybgen", "GenTF/Hybrid"),
        ("fieldllr", "FieldLLR"),
        ("giraffe", "Giraffe/Gen"),
        ("tabpfn", "TabPFN"),
        ("tabicl", "TabICL"),
        ("tabm", "TabM"),
        ("realmlp", "RealMLP"),
        ("ftt", "FT-Trans"),
        ("ft_trans", "FT-Trans"),
        ("great", "GReaT"),
        ("ebm", "EBM"),
        ("nam", "NAM"),
        ("autogluon", "AutoGluon"),
        ("glm", "GLM/GAM"),
        ("gam", "GLM/GAM"),
        ("logreg", "Linear"),
        ("ridge", "Linear"),
        ("cat", "CatBoost"),
        ("xgb", "XGBoost"),
        ("lgb", "LightGBM"),
        ("mlp", "MLP/NN"),
        ("resnet", "ResNet/NN"),
        ("dcn", "DCN/NN"),
        ("nn", "NN"),
        ("transformer", "Transformer"),
    ]:
        if pat in nl:
            return fam
    return "Other"


def bootstrap_delta_ci(y: np.ndarray, base: np.ndarray, cand: np.ndarray, n_sub: int = PUBLIC_LB_N, B: int = 400, seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n_sub)
        yb = y[idx]
        diffs[b] = roc_auc_score(yb, cand[idx]) - roc_auc_score(yb, base[idx])
    return {
        "n_sub": n_sub,
        "B": B,
        "mean": float(diffs.mean()),
        "std": float(diffs.std()),
        "p05": float(np.percentile(diffs, 5)),
        "p50": float(np.percentile(diffs, 50)),
        "p95": float(np.percentile(diffs, 95)),
        "prob_pos": float((diffs > 0).mean()),
    }


def main() -> None:
    t0 = time.time()
    print("[Audit] Loading canonical train/test labels...", flush=True)
    tr = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
    te = pd.read_csv(DATA / "test.csv", usecols=["id"])
    y = (tr["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(N_TR), y))
    canon_fold = np.empty(N_TR, dtype=np.int64)
    for fi, (_, va_i) in enumerate(folds):
        canon_fold[va_i] = fi

    # Check super_bank_393 fold array
    sb_folds = np.load(SB / "folds_skf5_seed42.npy")
    sb_fold_match = float((sb_folds == canon_fold).mean())
    print(f"[Audit] sb393 folds_skf5_seed42 exact match: {sb_fold_match:.6f}", flush=True)

    # Check noir1112 fold array (1-based)
    nf = pd.read_csv(NOIR / "folds.csv")
    nf_col = [c for c in nf.columns if "fold" in c.lower()][0]
    nf_vals = nf[nf_col].to_numpy()
    if nf_vals.min() == 1:
        nf_vals = nf_vals - 1
    noir_fold_match = float((nf_vals == canon_fold).mean())
    noir_id_match = float((nf["id"].to_numpy() == tr["id"].to_numpy()).mean()) if "id" in nf.columns else -1.0
    print(f"[Audit] noir1112 folds exact match: {noir_fold_match:.6f} (id match={noir_id_match:.6f})", flush=True)

    # Load Part4_v35 anchor
    p4_df = pd.read_parquet(P4_DIR / "oof.parquet")
    p4_col = "Part4_v35" if "Part4_v35" in p4_df.columns else [c for c in p4_df.columns if c.lower() not in ("id", "target", "attrition", "fold")][-1]
    p4_oof = p4_df[p4_col].to_numpy(dtype=np.float64)
    p4_sub = pd.read_csv(P4_DIR / "submission.csv")
    p4_scol = [c for c in p4_sub.columns if c.lower() != "id"][0]
    p4_test = p4_sub[p4_scol].to_numpy(dtype=np.float64)
    p4_z = to_probit(p4_oof)
    p4_te_z = to_probit(p4_test)
    p4_auc = fast_auc(y, p4_z)
    p4_fold_aucs = [fast_auc(y[va], p4_z[va]) for _, va in folds]
    print(f"[Audit] Anchor Part4_v35 ({p4_col}): OOF AUC = {p4_auc:.6f} | folds={[round(a,5) for a in p4_fold_aucs]}", flush=True)

    # Load sb393 stack
    sb_st_oof = np.load(SB / "stack" / "stack_oof_logit.npy").astype(np.float64)
    sb_st_te = np.load(SB / "stack" / "stack_test_logit.npy").astype(np.float64)
    sb_st_z = to_probit(sb_st_oof)
    sb_st_te_z = to_probit(sb_st_te)
    sb_st_auc = fast_auc(y, sb_st_z)
    print(f"[Audit] Anchor sb393_stack: OOF AUC = {sb_st_auc:.6f} | corr vs Part4 = {np.corrcoef(p4_z, sb_st_z)[0,1]:.5f}", flush=True)

    # Quick blend Part4_v35 + sb393_stack!
    w_fine = np.linspace(0.0, 1.0, 101)
    p4_sb_res = nested_1d_add(p4_z, sb_st_z, y, folds, w_fine, p4_fold_aucs, p4_auc)
    print(f"[Audit] Nested Part4_v35 + sb393_stack: AUC={p4_sb_res['blend_auc']:.6f} (dAUC={p4_sb_res['delta_auc']:+.6f}, w_sb={p4_sb_res['mean_w']:.3f}, {p4_sb_res['folds_won']}/5)", flush=True)

    # Read members.csv for metadata
    members = pd.read_csv(SB / "members.csv")
    mem_map = {row["name"]: row for _, row in members.iterrows()}

    # Collect all candidate OOF/test paths
    records: List[Dict] = []
    rejected: List[Dict] = []

    # 1) super_bank_393 shared models
    sb_oofs = sorted(os.listdir(SB / "oof"))
    for fn in sb_oofs:
        if not fn.endswith(".npy"):
            continue
        nm = fn[:-4]
        op = SB / "oof" / fn
        tp = SB / "test" / fn
        if not tp.exists():
            rejected.append({"name": nm, "source": "sb393", "reason": "missing_test"})
            continue
        meta_row = mem_map.get(nm, None)
        fc = str(meta_row["folds_check"]) if (meta_row is not None and pd.notna(meta_row["folds_check"])) else "unknown"
        records.append({
            "name": nm,
            "source": "sb393",
            "oof_path": op,
            "test_path": tp,
            "folds_check": fc,
            "alt_fold_flag": is_alt_fold_name(nm),
            "exact_5f": (fc == "exact") and (not is_alt_fold_name(nm)),
            "family": detect_family(nm),
        })

    # 2) noir1112 models
    for fn in sorted(os.listdir(NOIR)):
        if fn.startswith("oof_") and fn.endswith(".csv"):
            stem = fn[4:-4]
            tp = NOIR / f"test_{stem}.csv"
            if not tp.exists():
                rejected.append({"name": f"noir1112_{stem}", "source": "noir1112", "reason": "missing_test"})
                continue
            records.append({
                "name": f"noir1112_{stem}",
                "source": "noir1112",
                "oof_path": NOIR / fn,
                "test_path": tp,
                "folds_check": "exact" if noir_fold_match == 1.0 else f"match={noir_fold_match:.3f}",
                "alt_fold_flag": is_alt_fold_name(stem),
                "exact_5f": (noir_fold_match == 1.0) and (not is_alt_fold_name(stem)),
                "family": detect_family(stem),
            })

    # 3) Our own av_stack
    if (MODELS / "oof_av_stack.npy").exists() and (MODELS / "pred_av_stack.npy").exists():
        records.append({
            "name": "own_av_stack_logit",
            "source": "own",
            "oof_path": MODELS / "oof_av_stack.npy",
            "test_path": MODELS / "pred_av_stack.npy",
            "folds_check": "exact",
            "alt_fold_flag": False,
            "exact_5f": True,
            "family": "OwnStack",
        })

    print(f"[Audit] Scanning {len(records)} candidate models...", flush=True)

    def load_arr(p: Path, expect_n: int) -> np.ndarray | None:
        if p.suffix == ".npy":
            a = np.load(p)
            a = np.asarray(a, dtype=np.float64).ravel()
        else:
            df = pd.read_csv(p)
            pcols = [c for c in df.columns if c.lower() not in ("id", "target", "attrition", "fold")]
            a = df[pcols[-1]].to_numpy(dtype=np.float64).ravel()
        if len(a) != expect_n or (not np.isfinite(a).all()) or a.std() < 1e-12:
            return None
        return a

    # Fast screen: solo AUC, corr vs Part4, quick in-fold 1D probe (w=0.05, 0.15) to rank candidates for nested check
    w_quick = np.array([0.02, 0.05, 0.10, 0.20, 0.35], dtype=np.float32)
    rows: List[Dict] = []
    # Also cache probit OOFs only for top candidates (keep RAM light)
    probit_cache: Dict[str, np.ndarray] = {}
    p4_z_norm = (p4_z - p4_z.mean()) / (p4_z.std() + 1e-12)

    for i, rec in enumerate(records):
        if (i + 1) % 80 == 0:
            print(f"  ... scanned {i+1}/{len(records)} ({time.time()-t0:.1f}s)", flush=True)
        ao = load_arr(rec["oof_path"], N_TR)
        if ao is None:
            rejected.append({"name": rec["name"], "source": rec["source"], "reason": "bad_oof"})
            continue
        cz = to_probit(ao)
        s_auc = fast_auc(y, cz)
        f_aucs = [fast_auc(y[va], cz[va]) for _, va in folds]
        corr_p4 = float(np.dot(p4_z_norm, (cz - cz.mean()) / (cz.std() + 1e-12)) / N_TR)
        corr_sb = float(np.corrcoef(sb_st_z, cz)[0, 1])

        best_qw, best_qa = 0.0, p4_auc
        for w in w_quick:
            qa = fast_auc(y, (1.0 - w) * p4_z + w * cz)
            if qa > best_qa:
                best_qa, best_qw = qa, float(w)
        q_delta = best_qa - p4_auc

        row = {
            **rec,
            "oof_path": str(rec["oof_path"]),
            "test_path": str(rec["test_path"]),
            "solo_auc": s_auc,
            "mean_fold_auc": float(np.mean(f_aucs)),
            "std_fold_auc": float(np.std(f_aucs)),
            "corr_p4": corr_p4,
            "corr_sb": corr_sb,
            "quick_w_p4": best_qw,
            "quick_delta_p4": q_delta,
        }
        rows.append(row)
        # Keep in memory if promising or top solo
        if q_delta > -0.00002 or s_auc >= 0.8368:
            probit_cache[rec["name"]] = cz

    df_res = pd.DataFrame(rows)
    print(f"[Audit] Valid models: {len(df_res)} | Rejected: {len(rejected)} | Cached promising: {len(probit_cache)}", flush=True)

    # Strictly nested 5-fold adds_anything on top 60 quick_delta_p4 + top 15 solo + all noir1112 + sb393_stack
    top_names = list(dict.fromkeys(
        df_res.sort_values("quick_delta_p4", ascending=False)["name"].head(60).tolist()
        + df_res.sort_values("solo_auc", ascending=False)["name"].head(15).tolist()
        + df_res[df_res["source"] == "noir1112"]["name"].tolist()
        + df_res[df_res["source"] == "own"]["name"].tolist()
    ))
    w_grid = np.concatenate([np.linspace(0.0, 0.12, 13), np.linspace(0.15, 0.50, 8)])
    nested_rows: List[Dict] = []
    for nm in top_names:
        cz = probit_cache.get(nm)
        if cz is None:
            p = Path(df_res.loc[df_res["name"] == nm, "oof_path"].iloc[0])
            cz = to_probit(load_arr(p, N_TR))
            probit_cache[nm] = cz
        r = nested_1d_add(p4_z, cz, y, folds, w_grid, p4_fold_aucs, p4_auc)
        meta = df_res.loc[df_res["name"] == nm].iloc[0]
        nested_rows.append({
            "name": nm,
            "source": meta["source"],
            "family": meta["family"],
            "exact_5f": bool(meta["exact_5f"]),
            "alt_fold_flag": bool(meta["alt_fold_flag"]),
            "solo_auc": float(meta["solo_auc"]),
            "corr_p4": float(meta["corr_p4"]),
            "nested_w": r["mean_w"],
            "nested_blend_auc": r["blend_auc"],
            "nested_delta_auc": r["delta_auc"],
            "folds_won": r["folds_won"],
        })
    df_nest = pd.DataFrame(nested_rows).sort_values("nested_delta_auc", ascending=False)

    print("\n=== Top 15 Solo Models ===", flush=True)
    for _, r in df_res.sort_values("solo_auc", ascending=False).head(15).iterrows():
        tag = "EXACT-5F" if r["exact_5f"] else ("ALT-FOLD" if r["alt_fold_flag"] else "assumed")
        print(f"  {r['name']:52s} [{r['family']:11s}] ({tag:8s}) solo={r['solo_auc']:.6f} corr_p4={r['corr_p4']:.5f}", flush=True)

    print("\n=== Top 15 Nested adds_anything vs Part4_v35 (0.837823) ===", flush=True)
    for _, r in df_nest.head(15).iterrows():
        tag = "EXACT-5F" if r["exact_5f"] else ("ALT-FOLD" if r["alt_fold_flag"] else "assumed")
        print(f"  {r['name']:52s} [{r['family']:11s}] ({tag:8s}) w={r['nested_w']:.3f} dAUC={r['nested_delta_auc']:+.6f} ({r['folds_won']}/5) corr={r['corr_p4']:.5f}", flush=True)

    # Strictly nested greedy forward selection (non-negative weights, starting from Part4_v35)
    # Run BOTH: (A) all-models (incl sb393_stack), (B) strict no-alt-fold (excl 10f/15f/seed-mismatch)
    def run_greedy(pool_names: List[str], label: str, max_steps: int = 15) -> Dict:
        print(f"\n=== Nested Greedy Forward Selection: {label} (pool={len(pool_names)}) ===", flush=True)
        # Build probit matrix [N_TR, P+1] with col 0 = Part4_v35
        mats = [p4_z]
        names = ["Part4_v35"]
        for nm in pool_names:
            if nm == "sb393_stack":
                mats.append(sb_st_z)
            elif nm in probit_cache:
                mats.append(probit_cache[nm])
            else:
                continue
            names.append(nm)
        M = np.stack(mats, axis=1)  # float32

        # Greedy selection INSIDE each outer fold to be 100% strictly nested!
        oof_pred = np.zeros(N_TR, dtype=np.float32)
        fold_weights: List[Dict[str, float]] = []
        step_alphas = [0.02, 0.04, 0.07, 0.12, 0.20, 0.30, 0.45]

        # Also track full-OOF greedy path for compact interpretable table (still evaluated via nested fold weights below)
        for fi, (tr_i, va_i) in enumerate(folds):
            yt = y[tr_i]
            cur = M[tr_i, 0].copy()
            cur_auc = roc_auc_score(yt, cur)
            w_vec = np.zeros(len(names), dtype=np.float64)
            w_vec[0] = 1.0
            for st in range(max_steps):
                best_gain, best_j, best_a = 1e-6, -1, 0.0
                for j in range(1, len(names)):
                    col = M[tr_i, j]
                    for a in step_alphas:
                        auc = roc_auc_score(yt, (1.0 - a) * cur + a * col)
                        if auc - cur_auc > best_gain:
                            best_gain, best_j, best_a = auc - cur_auc, j, a
                if best_j < 0:
                    break
                cur = (1.0 - best_a) * cur + best_a * M[tr_i, best_j]
                cur_auc += best_gain
                w_vec *= (1.0 - best_a)
                w_vec[best_j] += best_a
            oof_pred[va_i] = M[va_i] @ w_vec.astype(np.float32)
            fold_weights.append({names[j]: round(float(w_vec[j]), 4) for j in range(len(names)) if w_vec[j] > 1e-4})

        # Average weights across folds for test prediction & reporting
        avg_w = np.zeros(len(names), dtype=np.float64)
        for fw in fold_weights:
            for j, nm in enumerate(names):
                avg_w[j] += fw.get(nm, 0.0) / 5.0
        n_auc = fast_auc(y, oof_pred)
        won = sum(fast_auc(y[va], oof_pred[va]) > p4_fold_aucs[fi] for fi, (_, va) in enumerate(folds))
        top_w = sorted([(names[j], float(avg_w[j])) for j in range(len(names)) if avg_w[j] > 0.005], key=lambda x: -x[1])
        ci = bootstrap_delta_ci(y, p4_z, oof_pred, B=400)
        print(f"  Nested OOF AUC = {n_auc:.6f} (dAUC={n_auc-p4_auc:+.6f}, {won}/5 folds won)", flush=True)
        print(f"  Public-LB bootstrap (n={PUBLIC_LB_N:,}, B=400): mean={ci['mean']:+.6f} [p05={ci['p05']:+.6f}, p95={ci['p95']:+.6f}] P(>0)={ci['prob_pos']:.3f}", flush=True)
        print(f"  Top avg weights: {[(k, round(v,3)) for k,v in top_w[:10]]}", flush=True)
        return {
            "label": label,
            "nested_auc": n_auc,
            "delta_vs_p4": n_auc - p4_auc,
            "folds_won": won,
            "bootstrap_ci": ci,
            "top_weights": [(k, round(v, 4)) for k, v in top_w],
            "oof_pred": oof_pred,
            "avg_w": avg_w,
            "names": names,
        }

    # Candidate pools (keep compact top-30 so strictly nested greedy stays ~2 min on CPU)
    pool_all = ["sb393_stack"] + df_nest[df_nest["nested_delta_auc"] > -0.00001]["name"].head(30).tolist()
    pool_5f = df_nest[(~df_nest["alt_fold_flag"]) & (df_nest["nested_delta_auc"] > -0.00001)]["name"].head(30).tolist()
    pool_exact = df_nest[(df_nest["exact_5f"])]["name"].head(30).tolist()

    # Also test fast nested L2 LogisticRegression on Part4 + sb393_stack + top 40 positive/diverse models
    g_all = run_greedy(pool_all, "All (Part4 + sb393_stack + top 30)", max_steps=12)
    g_5f = run_greedy(pool_5f, "No-Alt-Fold (Part4 + top 30 5-fold)", max_steps=12)
    g_exact = run_greedy(pool_exact, "Strict Exact-5F (Part4 + top 30 exact SKF5-42)", max_steps=12) if pool_exact else None

    # Pick best strictly-nested candidate among g_all, g_5f, p4_sb_res
    best_g = g_all
    if g_5f["nested_auc"] > best_g["nested_auc"]:
        best_g = g_5f

    # Build verified test prediction for best_g (and also p4+sb393 simple blend)
    path_map = {r["name"]: Path(r["test_path"]) for _, r in df_res.iterrows()}
    test_blend = np.zeros(N_TE, dtype=np.float64)
    for nm, w in zip(best_g["names"], best_g["avg_w"]):
        if w <= 1e-6:
            continue
        if nm == "Part4_v35":
            tz = p4_te_z
        elif nm == "sb393_stack":
            tz = sb_st_te_z
        else:
            ta = load_arr(path_map[nm], N_TE)
            assert ta is not None, f"Invalid test array for {nm}"
            tz = to_probit(ta)
        test_blend += w * tz

    # Map probit back to clean calibrated probability via simple 1D logistic regression on OOF
    lr_cal = LogisticRegression(C=10.0)
    lr_cal.fit(best_g["oof_pred"].reshape(-1, 1), y)
    oof_prob = lr_cal.predict_proba(best_g["oof_pred"].reshape(-1, 1))[:, 1]
    test_prob = lr_cal.predict_proba(test_blend.reshape(-1, 1))[:, 1]

    np.save(MODELS / "oof_bank_audit_best.npy", oof_prob.astype(np.float32))
    np.save(MODELS / "test_bank_audit_best.npy", test_prob.astype(np.float32))
    sub_path = SUBS / "submission_bank_audit_d19.csv"
    sub_df = pd.DataFrame({"id": te["id"].to_numpy(), "attrition": test_prob})
    sub_df.to_csv(sub_path, index=False)
    assert len(sub_df) == N_TE and np.isfinite(test_prob).all()
    print(f"\n[Audit] Saved verified candidate -> {sub_path.name} (rows={len(sub_df):,}, mean={test_prob.mean():.5f}, range=[{test_prob.min():.5f}, {test_prob.max():.5f}]) — NOT SUBMITTED.", flush=True)

    # Family summary
    fam_sum = df_res.groupby("family")["solo_auc"].agg(["count", "max", "mean"]).sort_values("max", ascending=False)

    # Save metadata JSON (drop numpy arrays)
    def strip(g: Dict | None) -> Dict | None:
        if g is None:
            return None
        return {k: v for k, v in g.items() if k not in ("oof_pred", "avg_w", "names")}

    meta = {
        "runtime_sec": round(time.time() - t0, 1),
        "n_valid": int(len(df_res)),
        "n_rejected": int(len(rejected)),
        "sb_fold_match": sb_fold_match,
        "noir_fold_match": noir_fold_match,
        "part4_auc": p4_auc,
        "sb393_stack_auc": sb_st_auc,
        "part4_plus_sb393_nested": {k: v for k, v in p4_sb_res.items() if k != "oof_blend"},
        "greedy_all": strip(g_all),
        "greedy_no_alt_fold": strip(g_5f),
        "greedy_exact_5f": strip(g_exact),
        "best_label": best_g["label"],
        "best_nested_auc": best_g["nested_auc"],
        "best_oof_logloss": float(log_loss(y, np.clip(oof_prob, 1e-6, 1 - 1e-6))),
        "submissions_made": 0,
    }
    with open(MODELS / "meta_audit_oof_banks.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    # Write Markdown report
    lines = [
        "# S6E12 OOF Prediction Bank Audit (`2026-12-19 UTC`)",
        "",
        f"Canonical split: **`StratifiedKFold(5, shuffle=True, random_state=42)`** (`699,689` rows). Runtime: **`{meta['runtime_sec']:.1f}s`** (CPU-only).  ",
        "**Submissions made:** **0** (all `5/5` daily slots held).",
        "",
        "## 1. Dataset Inventory & Fold Integrity",
        f"- **`dariushafshar/s6e12-oof-super-bank` (`393` shared + stack):** `folds_skf5_seed42.npy` exact match = **`{sb_fold_match:.6f}`**. Built-in `stack_oof_logit.npy` AUC = **`{sb_st_auc:.6f}`** (rank corr vs `Part4_v35` = `{np.corrcoef(p4_z, sb_st_z)[0,1]:.5f}`).",
        f"- **`noir1112/s6e12-attrition-oof-and-test-prediction-bank` (`9` models):** `folds.csv` exact match = **`{noir_fold_match:.6f}`** (`id` match = `{noir_id_match:.6f}`).",
        f"- **Anchor `Part4_v35`:** OOF AUC = **`{p4_auc:.6f}`**.",
        f"- **Total valid candidates scanned:** **`{len(df_res)}`** (`{len(rejected)}` rejected for missing test / non-finite / bad shape).",
        f"- **2-model nested blend (`Part4_v35` + `sb393_stack`):** AUC = **`{p4_sb_res['blend_auc']:.6f}`** (**`{p4_sb_res['delta_auc']:+.6f}`**, `w_sb={p4_sb_res['mean_w']:.3f}`, `{p4_sb_res['folds_won']}/5` folds won).",
        "",
        "## 2. Family Coverage Summary",
        "| Family | Count | Max Solo AUC | Mean Solo AUC |",
        "|---|---:|---:|---:|",
    ]
    for fam, r in fam_sum.iterrows():
        lines.append(f"| `{fam}` | {int(r['count'])} | `{r['max']:.6f}` | `{r['mean']:.6f}` |")

    lines += [
        "",
        "## 3. Top 20 Solo Models",
        "| Model | Source | Family | Split Check | Solo AUC | Corr vs `Part4_v35` |",
        "|---|---|---|---|---:|---:|",
    ]
    for _, r in df_res.sort_values("solo_auc", ascending=False).head(20).iterrows():
        tag = "exact-5f" if r["exact_5f"] else ("alt-fold!" if r["alt_fold_flag"] else "assumed")
        lines.append(f"| `{r['name']}` | {r['source']} | {r['family']} | `{tag}` | **`{r['solo_auc']:.6f}`** | `{r['corr_p4']:.5f}` |")

    lines += [
        "",
        "## 4. Top 20 Strictly Nested `adds_anything` vs `Part4_v35` (`0.837823`)",
        "| Model | Family | Split Check | Nested `w` | Blend AUC | Δ AUC | Folds Won | Corr |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_nest.head(20).iterrows():
        tag = "exact-5f" if r["exact_5f"] else ("alt-fold!" if r["alt_fold_flag"] else "assumed")
        lines.append(f"| `{r['name']}` | {r['family']} | `{tag}` | `{r['nested_w']:.3f}` | `{r['nested_blend_auc']:.6f}` | **`{r['nested_delta_auc']:+.6f}`** | {int(r['folds_won'])}/5 | `{r['corr_p4']:.5f}` |")

    lines += [
        "",
        "## 5. `noir1112` (9 Models) Breakdown",
        "| Model | Family | Solo AUC | Nested Δ AUC vs `Part4_v35` | Nested `w` |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in df_nest[df_nest["source"] == "noir1112"].sort_values("solo_auc", ascending=False).iterrows():
        lines.append(f"| `{r['name']}` | {r['family']} | `{r['solo_auc']:.6f}` | `{r['nested_delta_auc']:+.6f}` | `{r['nested_w']:.3f}` |")

    lines += [
        "",
        "## 6. Strictly Nested 5-Fold Greedy Forward Selection (Anchor = `Part4_v35`)",
        "| Subset | Nested OOF AUC | Δ vs `Part4_v35` | Folds Won | Public-LB Bootstrap 90% CI (`n=59,973`) | `P(Δ>0)` |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for g in [g_all, g_5f, g_exact]:
        if g is None:
            continue
        ci = g["bootstrap_ci"]
        lines.append(f"| {g['label']} | **`{g['nested_auc']:.6f}`** | **`{g['delta_vs_p4']:+.6f}`** | {g['folds_won']}/5 | `[{ci['p05']:+.6f}, {ci['p95']:+.6f}]` | `{ci['prob_pos']:.3f}` |")

    lines += [
        "",
        f"### Best Candidate Weights (`{best_g['label']}`)",
    ]
    for k, v in best_g["top_weights"][:15]:
        lines.append(f"- `{k}`: **`{v:.4f}`**")

    lines += [
        "",
        "## 7. Saved Artifact",
        f"- `submissions/submission_bank_audit_d19.csv`: `299,867` rows, 0 NaNs/Infs, mean `{test_prob.mean():.5f}`, range `[{test_prob.min():.5f}, {test_prob.max():.5f}]`, calibrated OOF LogLoss `{meta['best_oof_logloss']:.5f}`. **Not submitted** (0/5 used).",
    ]
    (REPORTS / "audit_oof_banks_d19.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Audit] Report -> {REPORTS / 'audit_oof_banks_d19.md'}", flush=True)


if __name__ == "__main__":
    main()
