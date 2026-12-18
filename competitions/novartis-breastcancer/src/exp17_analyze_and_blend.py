"""Exp 17: Analyze all exp16 (and exp10b/exp12) 4x5 OOFs with strict nested-CV blending,
blending-space comparison, and correlation/orthogonality diagnostics.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata, norm

warnings.filterwarnings("ignore")

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))

import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore

DATA_DIR = os.path.join(BASE, "data")


def r01(x):
    return (rankdata(x) - 0.5) / len(x)


def probit(x):
    return norm.ppf(np.clip(r01(x), 1e-4, 1.0 - 1e-4))


def wz(x, clip=3.0):
    return np.clip(to_zscore(x), -clip, clip)


def rz(x):
    return 0.5 * r01(x) + 0.5 * (wz(x, 3.5) / 3.0 + 0.5)


TRANSFORMS = {
    "zscore": to_zscore,
    "winsor_z3": lambda x: wz(x, 3.0),
    "winsor_z25": lambda x: wz(x, 2.5),
    "probit": probit,
    "rank01": r01,
    "rank_z": rz,
}


def avg_reps(reps):
    if reps.ndim == 2:
        return np.mean([to_zscore(reps[r]) for r in range(reps.shape[0])], axis=0)
    return to_zscore(reps)


def score_dict(T, E, proxies, v):
    return {
        k: concordance_index(T[m], E[m], v[m])
        for k, m in [
            ("all", proxies["all"]),
            ("rct", proxies["rct_elig"]),
            ("cmp", proxies["complete"]),
            ("nsai", proxies["rct_nsai"]),
            ("yng", proxies["young_premeno"]),
            ("fulv", proxies["fulvestrant"]),
        ]
    }


def fmt(s):
    return f"all={s['all']:.4f} rct={s['rct']:.4f} cmp={s['cmp']:.4f} nsai={s['nsai']:.4f} yng={s['yng']:.4f} fulv={s['fulv']:.4f}"


def fit_simplex_weights_dirichlet(M_tr, Tt, Et, l2=0.5):
    """Smooth pairwise-C surrogate on simplex weights with L2 shrinkage toward uniform."""
    n, k = M_tr.shape
    ev = np.where(Et == 1)[0]
    cm = ((Tt[ev, None] < Tt[None, :]) | ((Tt[ev, None] == Tt[None, :]) & (Et[None, :] == 0))).astype(np.float64)
    inv_p = 1.0 / max(cm.sum(), 1.0)
    u = np.ones(k) / k

    def obj(w):
        s = M_tr @ w
        d = (s[ev, None] - s[None, :]) * 2.0
        loss = float(np.sum(np.logaddexp(0.0, -d) * cm)) * inv_p + 0.5 * l2 * float(np.sum((w - u) ** 2))
        return loss

    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bnds = [(0.0, 1.0)] * k
    res = minimize(obj, u, method="SLSQP", bounds=bnds, constraints=cons, options={"maxiter": 60})
    w = np.clip(res.x, 0.0, 1.0)
    return w / max(w.sum(), 1e-12)


def main():
    feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
    feat_full, _, _ = bf_full(DATA_DIR, "train")
    T = main_tr["PROGRESSDAY"].to_numpy(float)
    E = main_tr["PROGRESS"].to_numpy(int)
    proxies = make_domain_proxies(main_tr, feat_full)

    e16 = np.load(os.path.join(BASE, "models", "exp18_oofs_4x5.npz"))
    e10 = np.load(os.path.join(BASE, "models", "exp10b_oofs_4x5.npz"))
    e12 = np.load(os.path.join(BASE, "models", "exp12_oofs_4x5.npz"))
    e13b = np.load(os.path.join(BASE, "models", "exp13b_comp_trees.npz"))

    # Anchor from exp10b
    anc = 0.5 * r01(e10["aft_qolv3"]) + 0.5 * r01(e10["kaft_p2_qolv3"])
    anc_c = concordance_index(T, E, anc)
    print(f"Loaded exp18 ({len(e16.files)} models). exp10b LIN anchor = {anc_c:.4f}\n")

    rows = []
    for k in sorted(e16.files):
        v = avg_reps(e16[k])
        sc = score_dict(T, E, proxies, v)
        corr = float(np.corrcoef(anc, v)[0, 1])
        # Best blend with anchor
        bw, bc = 0.0, anc_c
        for w in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50]:
            c = concordance_index(T, E, (1 - w) * to_zscore(anc) + w * to_zscore(v))
            if c > bc:
                bc, bw = c, w
        rows.append((sc["all"], sc["rct"], sc["cmp"], sc["nsai"], sc["yng"], sc["fulv"], corr, bw, bc - anc_c, k))

    rows.sort(reverse=True)
    print(f"{'Model':28s} | {'all':>6s} {'rct':>6s} {'cmp':>6s} {'nsai':>6s} {'yng':>6s} {'fulv':>6s} | {'r_anc':>5s} | {'+anc':>12s}")
    print("-" * 105)
    for ca, cr, cc, cn, cy, cf, corr, bw, dc, k in rows:
        print(f"{k:28s} | {ca:.4f} {cr:.4f} {cc:.4f} {cn:.4f} {cy:.4f} {cf:.4f} | {corr:5.2f} | w={bw:.2f} {dc:+.4f}")

    # Top-20 most helpful orthogonal additions (sorted by dc)
    print("\n=== Top 15 by gain over exp10b anchor ===")
    for r in sorted(rows, key=lambda x: -x[8])[:15]:
        print(f"  {r[9]:28s} | all={r[0]:.4f} rct={r[1]:.4f} r={r[6]:.2f} | w={r[7]:.2f} {r[8]:+.4f}")

    # Check blending space on diverse high-performing subset via nested 5-fold CV
    # Pick top representatives from distinct families
    def pick_best(prefix_list):
        cands = [r for r in rows if any(r[9].startswith(p) for p in prefix_list)]
        return cands[0][9] if cands else None

    pool = []
    for grp in [
        ["kaft_p2_reg"], ["kaft_p2_nocnt"], ["kaft_p2c3"], ["kaft_rbf"], ["kaft_lap"], ["kcox_p2"],
        ["krank_p2_gap"], ["krank_p2_nocnt"], ["krank_rbf"], ["krank_lap"],
        ["aft_reg"], ["aft_nocnt_t3"], ["aft_nocnt_a0.5", "aft_nocnt_a0.6"], ["aft_nocnt_cmpw", "aft_nocnt_rctw"],
        ["aft_enet"], ["rank_enet"], ["spline_aft"], ["mh_cox"], ["ipcw_lr"], ["pseudo_ridge"],
        ["krr_borda"], ["krr_km"], ["krr_na"], ["svr_borda"],
        ["mlp_aft"], ["mlp_rank"],
        ["exp_ecg"], ["exp_vs"],
        ["cb_aft"], ["xgb_aft"], ["cb_cox"], ["xgb_cox"], ["lgb_ipcw"], ["et_km"], ["et_borda"],
    ]:
        b = pick_best(grp)
        if b and b not in pool:
            pool.append(b)

    print(f"\nSelected {len(pool)} family representatives for nested-CV blend:")
    print(" ", pool)

    # Also build equal-weight-per-family & greedy forward selection inside nested 5-fold CV
    outer_splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=1, seed=999)[0]
    print("\n=== Nested 5-fold CV Blending Space Comparison (top-12 greedy-selected + fixed L2 simplex) ===")
    for tname, tfn in TRANSFORMS.items():
        # Transform each model
        M = np.column_stack([tfn(avg_reps(e16[k])) for k in pool])
        # Standardize columns for comparable L2 shrinkage
        M = (M - M.mean(0)) / np.where(M.std(0) > 1e-8, M.std(0), 1.0)
        for l2 in [0.1, 0.5, 2.0]:
            oof_b = np.zeros(len(T))
            ws = []
            for ti, vi in outer_splits:
                w = fit_simplex_weights_dirichlet(M[ti], T[ti], E[ti], l2=l2)
                oof_b[vi] = M[vi] @ w
                ws.append(w)
            sc = score_dict(T, E, proxies, oof_b)
            print(f"  {tname:11s} l2={l2:3.1f} | {fmt(sc)}")
            if tname == "zscore" and l2 == 0.5:
                mw = np.mean(ws, axis=0)
                topw = sorted(zip(mw, pool), reverse=True)
                print("    avg weights (zscore, l2=0.5):", [(k, round(float(w), 3)) for w, k in topw if w >= 0.02])


if __name__ == "__main__":
    main()
