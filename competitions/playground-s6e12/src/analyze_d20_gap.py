"""D20 residual / new-OOF analysis aimed at the #1 gap.

Canonical CV: StratifiedKFold(5, shuffle=True, random_state=42).
Does not submit.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SUBS = ROOT / "submissions"
P4_DIR = DATA / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift"
AMAN = DATA / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"
DGP = DATA / "nb_out_d20" / "s6e12-lgbm-3leaf-dgp-cv-0-83704"
DENPU = DATA / "nb_out_d20" / "attrition-when-does-a-negative-weight-help"
P083925 = DATA / "nb_out_d19" / "part4_083925" / "submission.csv"
KATSU = DATA / "nb_out_d20" / "road-to-19th-0-83925-s6e12-public-lab" / "submission.csv"
GOOD = DATA / "nb_out_d20" / "s6e12-part-4-265-oof-gentf-bag-lb-0-83925" / "submission.csv"
OURS = SUBS / "submission_part4_083925_prepared.csv"
ORIG = DATA / "original_2026" / "employee_attrition_hr_2026.csv"

N_TR = 699_689
N_TE = 299_867
W_GRID = np.array([0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24, 0.32, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])


def log(msg: str) -> None:
    print(msg, flush=True)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_rank(x: np.ndarray) -> np.ndarray:
    return (rankdata(x, method="average") - 0.5) / len(x)


def to_logit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if np.nanmin(x) >= 0.0 and np.nanmax(x) <= 1.0:
        return logit(np.clip(x, 1e-6, 1.0 - 1e-6))
    return x


def fold_aucs(y: np.ndarray, pred: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> list[float]:
    return [float(roc_auc_score(y[va], pred[va])) for _, va in folds]


def nested_rank_blend(
    y: np.ndarray,
    base: np.ndarray,
    other: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    rb = to_rank(base)
    ro = to_rank(other)
    oof = np.zeros(len(y), dtype=np.float64)
    weights = []
    wins = 0
    fold_rows = []
    for i, (tr, va) in enumerate(folds):
        best_w, best_auc = 0.0, -1.0
        for w in W_GRID:
            auc = roc_auc_score(y[tr], (1.0 - w) * rb[tr] + w * ro[tr])
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        pred = (1.0 - best_w) * rb[va] + best_w * ro[va]
        oof[va] = pred
        weights.append(best_w)
        base_auc = float(roc_auc_score(y[va], base[va]))
        new_auc = float(roc_auc_score(y[va], pred))
        won = new_auc > base_auc + 1e-12
        wins += int(won)
        fold_rows.append({"fold": i, "w": best_w, "base": base_auc, "blend": new_auc, "won": won})
    auc = float(roc_auc_score(y, oof))
    return {
        "auc": auc,
        "delta": auc - float(roc_auc_score(y, base)),
        "mean_w": float(np.mean(weights)),
        "folds_won": wins,
        "fold_rows": fold_rows,
        "oof": oof,
    }


def generator_features(df: pd.DataFrame) -> pd.DataFrame:
    onsite = (df["work_mode"].astype(str) == "Onsite").astype(np.float64)
    remote = (df["work_mode"].astype(str) == "Remote").astype(np.float64)
    overtime = df["overtime_hours_per_week"].to_numpy(np.float64)
    support = df["manager_support_score"].to_numpy(np.float64)
    commute = df["commute_minutes"].to_numpy(np.float64)
    ai_risk = df["perceived_ai_job_risk"].to_numpy(np.float64)
    burnout = df["burnout_score"].to_numpy(np.float64)
    wlb = df["work_life_balance_score"].to_numpy(np.float64)
    engagement = df["engagement_score"].to_numpy(np.float64)

    burn_hat = 3.4 + 0.20 * overtime - 0.28 * support + 0.015 * commute + 0.10 * ai_risk + 0.40 * onsite
    burn_hat_train = 3.4 + 0.190 * overtime - 0.254 * support + 0.0138 * commute + 0.078 * ai_risk + 0.221 * onsite - 0.15 * remote
    wlb_hat = 8.4 - 0.14 * overtime - 0.22 * burnout - 0.014 * commute
    wlb_hat_rounded = 8.4 - 0.14 * overtime - 0.22 * np.round(burn_hat, 1) - 0.014 * commute

    out = pd.DataFrame(
        {
            "burn_resid_recipe": burnout - burn_hat,
            "burn_resid_trainfit": burnout - burn_hat_train,
            "wlb_resid_recipe": wlb - wlb_hat,
            "wlb_resid_from_hat_burn": wlb - wlb_hat_rounded,
            "eng_minus_wlb": engagement - wlb,
            "eng_plus_burn": engagement + burnout,
            "burn_x_eng": burnout * engagement,
            "support_minus_burn": support - burnout,
            "overtime_x_burn": overtime * burnout,
            "commute_gt12": (commute > 12).astype(np.float64),
            "remote_commute_gt12": ((remote > 0) & (commute > 12)).astype(np.float64),
            "ysp_gt_yac": (df["years_since_promotion"] > df["years_at_company"]).astype(np.float64),
            "burn_frac": np.round(burnout * 10) % 10,
            "eng_frac": np.round(engagement * 10) % 10,
            "wlb_frac": np.round(wlb * 10) % 10,
        }
    )
    return out


def oof_residual_ridge(
    y: np.ndarray,
    base: np.ndarray,
    feats: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    z = to_logit(base)
    oof = np.zeros(len(y), dtype=np.float64)
    wins = 0
    fold_rows = []
    for i, (tr, va) in enumerate(folds):
        mu = feats[tr].mean(axis=0)
        sd = feats[tr].std(axis=0) + 1e-8
        xtr = (feats[tr] - mu) / sd
        xva = (feats[va] - mu) / sd
        # residual of label vs calibrated base
        p = expit(z)
        r = y - p
        model = Ridge(alpha=10.0)
        model.fit(xtr, r[tr] - r[tr].mean())
        adj = model.predict(xva)
        pred = z[va] + adj
        oof[va] = pred
        base_auc = float(roc_auc_score(y[va], base[va]))
        new_auc = float(roc_auc_score(y[va], pred))
        won = new_auc > base_auc + 1e-12
        wins += int(won)
        fold_rows.append({"fold": i, "base": base_auc, "new": new_auc, "won": won})
    auc = float(roc_auc_score(y, oof))
    return {"auc": auc, "delta": auc - float(roc_auc_score(y, base)), "folds_won": wins, "fold_rows": fold_rows, "oof": oof}


def ranking_error_bands(y: np.ndarray, score: np.ndarray, n_bands: int = 10) -> list[dict]:
    ranks = rankdata(score, method="average") / len(score)
    # Approximate pair-error contribution by score band using Mann-Whitney pieces.
    pos = score[y == 1]
    neg = score[y == 0]
    # For speed, sample negatives for each positive band.
    rng = np.random.default_rng(42)
    rows = []
    qs = np.quantile(score, np.linspace(0, 1, n_bands + 1))
    n_neg_sample = min(20000, len(neg))
    neg_s = rng.choice(neg, size=n_neg_sample, replace=False)
    for b in range(n_bands):
        lo, hi = qs[b], qs[b + 1]
        mask = (score >= lo) & (score <= hi if b == n_bands - 1 else score < hi)
        pos_b = score[mask & (y == 1)]
        if len(pos_b) == 0:
            continue
        # fraction of sampled negatives ranked above these positives
        # compute mean P(neg > pos) for positives in band
        # vectorized via searchsorted
        neg_sorted = np.sort(neg_s)
        # for each pos, number of neg > pos
        n_greater = n_neg_sample - np.searchsorted(neg_sorted, pos_b, side="right")
        err_rate = float(n_greater.mean() / n_neg_sample)
        rows.append(
            {
                "band": b,
                "score_lo": float(lo),
                "score_hi": float(hi),
                "n": int(mask.sum()),
                "n_pos": int(len(pos_b)),
                "pos_rate": float(y[mask].mean()),
                "pair_error_rate": err_rate,
            }
        )
    return rows


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y = (train["attrition"].astype(str) == "Yes").to_numpy(np.int8)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    fold_id = np.empty(len(y), dtype=np.int8)
    for f, (_, va) in enumerate(folds):
        fold_id[va] = f

    p4 = pd.read_parquet(P4_DIR / "oof.parquet")
    assert np.array_equal(p4["id"].to_numpy(), train["id"].to_numpy())
    p4_oof = p4["Part4_v35"].to_numpy(np.float64)
    p4_auc = float(roc_auc_score(y, p4_oof))
    p4_folds = fold_aucs(y, p4_oof, folds)
    log(f"Part4_v35 OOF {p4_auc:.6f} folds={['%.6f' % x for x in p4_folds]}")

    # Public 0.83925 identity
    ours = pd.read_csv(OURS)
    pub = pd.read_csv(P083925)
    good = pd.read_csv(GOOD)
    katsu = pd.read_csv(KATSU)
    ident = {
        "ours_md5": md5_file(OURS),
        "part4_out_md5": md5_file(P083925),
        "goodpjw_md5": md5_file(GOOD),
        "katsudonchan_md5": md5_file(KATSU),
        "ours_eq_good": bool(np.allclose(ours["attrition"], good["attrition"])),
        "ours_eq_katsu": bool(np.allclose(ours["attrition"], katsu["attrition"])),
        "spearman_ours_part4test": float(spearmanr(ours["attrition"], pd.read_csv(P4_DIR / "submission.csv").iloc[:, -1]).correlation),
    }
    p4_test = pd.read_csv(P4_DIR / "submission.csv")
    ident["spearman_ours_p4v35_sub"] = float(spearmanr(ours["attrition"], p4_test.iloc[:, -1]).correlation)
    ident["mean_abs_rank_diff_vs_p4v35"] = float(
        np.mean(np.abs(rankdata(ours["attrition"]) - rankdata(p4_test.iloc[:, -1])))
    )
    log(f"public identity {ident}")

    # Residual bands on honest OOF
    bands = ranking_error_bands(y, p4_oof)
    log("ranking error bands:")
    for r in bands:
        log(f"  band {r['band']}: n={r['n']} pos={r['pos_rate']:.4f} pair_err={r['pair_error_rate']:.4f}")

    # Generator residual features vs Part4 residual
    gfeat = generator_features(train)
    p_iso = np.zeros(len(y), dtype=np.float64)
    for tr, va in folds:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p4_oof[tr], y[tr])
        p_iso[va] = iso.predict(p4_oof[va])
    resid = y - p_iso
    gen_corr = {}
    for c in gfeat.columns:
        v = gfeat[c].to_numpy(np.float64)
        gen_corr[c] = {
            "corr_y": float(np.corrcoef(v, y)[0, 1]),
            "corr_resid": float(np.corrcoef(v, resid)[0, 1]),
            "solo_auc": float(roc_auc_score(y, v)),
        }
    log("generator residual correlations:")
    for c, d in sorted(gen_corr.items(), key=lambda kv: -abs(kv[1]["corr_resid"])):
        log(f"  {c}: corr_r={d['corr_resid']:+.5f} solo={d['solo_auc']:.5f}")

    ridge = oof_residual_ridge(y, p4_oof, gfeat.to_numpy(np.float64), folds)
    log(f"generator residual ridge: auc={ridge['auc']:.6f} delta={ridge['delta']:+.6f} folds_won={ridge['folds_won']}/5")

    # DGP LGBM
    dgp_oof = np.load(DGP / "oof_lgb_3leaf_dgp_ms.npy").astype(np.float64)
    dgp_auc = float(roc_auc_score(y, dgp_oof))
    dgp_blend = nested_rank_blend(y, p4_oof, dgp_oof, folds)
    log(f"DGP LGBM solo {dgp_auc:.6f} nested vs P4 {dgp_blend['auc']:.6f} delta={dgp_blend['delta']:+.6f} wins={dgp_blend['folds_won']}/5 w={dgp_blend['mean_w']:.3f}")

    # denpugovkin negative-weight OOF bank
    denpu = pd.read_parquet(DENPU / "oof.parquet")
    denpu_fold_match = float(np.mean(denpu["fold"].to_numpy() == fold_id))
    denpu_rows = []
    log(f"denpugovkin fold match {denpu_fold_match:.6f}")
    for col in [c for c in denpu.columns if c not in ("id", "fold")]:
        pred = denpu[col].to_numpy(np.float64)
        auc = float(roc_auc_score(y, pred))
        fa = fold_aucs(y, pred, folds)
        blend = nested_rank_blend(y, p4_oof, pred, folds)
        row = {
            "model": col,
            "solo_auc": auc,
            "fold_auc": fa,
            "spearman_vs_p4": float(spearmanr(pred, p4_oof).correlation),
            "nested_auc": blend["auc"],
            "nested_delta": blend["delta"],
            "nested_w": blend["mean_w"],
            "folds_won": blend["folds_won"],
            "beats_p4_all_folds": all(fa[i] > p4_folds[i] for i in range(5)),
        }
        denpu_rows.append(row)
        log(
            f"denpu {col}: solo={auc:.6f} nested={blend['auc']:.6f} "
            f"d={blend['delta']:+.6f} wins={blend['folds_won']}/5 allfold={row['beats_p4_all_folds']}"
        )

    # amanatar bank
    aman_folds = np.load(AMAN / "folds_5f_seed42.npy")
    fold_match = float(np.mean(aman_folds == fold_id)) if aman_folds.shape == fold_id.shape else -1.0
    if aman_folds.shape != fold_id.shape:
        # maybe 1-index or different encoding
        fold_match = float(np.mean(aman_folds.reshape(-1)[:N_TR] == fold_id))
    log(f"amanatar fold match {fold_match:.6f} shape={aman_folds.shape} unique={np.unique(aman_folds)[:8]}")

    members = pd.read_csv(AMAN / "members.csv")
    aman_rows = []
    best_solo = None
    for rec in members.itertuples(index=False):
        oof = np.load(AMAN / rec.oof_file).astype(np.float64)
        if oof.shape[0] != N_TR:
            aman_rows.append({"model": rec.model, "error": f"bad shape {oof.shape}"})
            continue
        auc = float(roc_auc_score(y, oof))
        fa = fold_aucs(y, oof, folds)
        corr = float(spearmanr(oof, p4_oof).correlation)
        blend = nested_rank_blend(y, p4_oof, oof, folds)
        row = {
            "model": rec.model,
            "family": rec.family,
            "claimed_auc": float(rec.oof_auc),
            "solo_auc": auc,
            "claimed_delta": auc - float(rec.oof_auc),
            "fold_auc": fa,
            "spearman_vs_p4": corr,
            "nested_auc": blend["auc"],
            "nested_delta": blend["delta"],
            "nested_w": blend["mean_w"],
            "folds_won": blend["folds_won"],
            "beats_p4_all_folds": all(fa[i] > p4_folds[i] for i in range(5)),
        }
        aman_rows.append(row)
        log(
            f"aman {rec.model}: solo={auc:.6f} claimed={float(rec.oof_auc):.6f} "
            f"nested={blend['auc']:.6f} d={blend['delta']:+.6f} wins={blend['folds_won']}/5 "
            f"corr={corr:.5f} allfold={row['beats_p4_all_folds']}"
        )
        if best_solo is None or auc > best_solo["solo_auc"]:
            best_solo = row

    # Nested stack of amanatar non-meta members vs claimed v20
    nonmeta = [r for r in members.itertuples(index=False) if r.family != "meta_stack"]
    mats = []
    names = []
    for rec in nonmeta:
        mats.append(to_logit(np.load(AMAN / rec.oof_file).astype(np.float64)))
        names.append(rec.model)
    X = np.column_stack(mats)
    stack_oof = np.zeros(N_TR, dtype=np.float64)
    for tr, va in folds:
        lr = LogisticRegression(C=0.5, max_iter=200)
        lr.fit(X[tr], y[tr])
        stack_oof[va] = lr.decision_function(X[va])
    stack_auc = float(roc_auc_score(y, stack_oof))
    log(f"nested LR stack of {len(names)} amanatar non-meta members: {stack_auc:.6f}")

    v20 = np.load(AMAN / "oof_v20_pure.npy").astype(np.float64)
    v20_auc = float(roc_auc_score(y, v20))
    v20_folds = fold_aucs(y, v20, folds)
    v20_blend = nested_rank_blend(y, p4_oof, v20, folds)
    v20_vs_nested_stack = float(spearmanr(v20, stack_oof).correlation)
    log(f"v20_pure solo {v20_auc:.6f} folds={['%.6f' % x for x in v20_folds]}")
    log(f"v20 nested vs P4 {v20_blend['auc']:.6f} d={v20_blend['delta']:+.6f} wins={v20_blend['folds_won']}/5")
    log(f"v20 spearman vs nested nonmeta stack {v20_vs_nested_stack:.6f}")

    # If v20 looks honest and strong, also nested blend v20 + P4 + audit best
    audit_oof = np.load(MODELS / "oof_bank_audit_best.npy").astype(np.float64)
    audit_auc = float(roc_auc_score(y, audit_oof))
    v20_audit = nested_rank_blend(y, audit_oof, v20, folds)
    log(f"audit best {audit_auc:.6f}; nested v20 add {v20_audit['auc']:.6f} d={v20_audit['delta']:+.6f} wins={v20_audit['folds_won']}/5")

    # Prepare candidate only if bar is met later; save scores now
    test_v20 = np.load(AMAN / "test_v20_pure.npy").astype(np.float64)
    sample = pd.read_csv(DATA / "sample_submission.csv")
    cand = sample.copy()
    # convert logit to rank-prob for submission
    cand["attrition"] = to_rank(test_v20)
    cand_path = SUBS / "submission_amanatar_v20_pure.csv"
    cand.to_csv(cand_path, index=False)

    # Also prepare nested blend test file if we have test preds
    p4_test_pred = pd.read_csv(P4_DIR / "submission.csv").iloc[:, -1].to_numpy(np.float64)
    w = float(v20_blend["mean_w"])
    blend_test = (1.0 - w) * to_rank(p4_test_pred) + w * to_rank(test_v20)
    blend_df = sample.copy()
    blend_df["attrition"] = blend_test
    blend_path = SUBS / "submission_p4_amanatar_v20_nested.csv"
    blend_df.to_csv(blend_path, index=False)

    payload = {
        "runtime_s": time.time() - t0,
        "part4_v35": {"auc": p4_auc, "folds": p4_folds},
        "public_identity": ident,
        "ranking_error_bands": bands,
        "generator_corr": gen_corr,
        "generator_ridge": {k: v for k, v in ridge.items() if k != "oof"},
        "dgp": {
            "solo": dgp_auc,
            "nested_auc": dgp_blend["auc"],
            "delta": dgp_blend["delta"],
            "folds_won": dgp_blend["folds_won"],
            "mean_w": dgp_blend["mean_w"],
        },
        "denpugovkin_fold_match": denpu_fold_match,
        "denpugovkin_members": denpu_rows,
        "amanatar_fold_match": fold_match,
        "amanatar_members": aman_rows,
        "amanatar_best_solo": best_solo,
        "amanatar_nonmeta_nested_stack": stack_auc,
        "v20": {
            "solo": v20_auc,
            "folds": v20_folds,
            "beats_p4_all_folds": all(v20_folds[i] > p4_folds[i] for i in range(5)),
            "nested_vs_p4": {k: v for k, v in v20_blend.items() if k != "oof"},
            "spearman_vs_nonmeta_stack": v20_vs_nested_stack,
            "nested_vs_audit": {k: v for k, v in v20_audit.items() if k != "oof"},
        },
        "audit_best": audit_auc,
        "candidate_files": [str(cand_path.name), str(blend_path.name)],
    }
    out = MODELS / "analyze_d20_gap.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"wrote {out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
