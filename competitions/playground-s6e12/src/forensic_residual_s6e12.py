"""Fast forensic residual & Bayes-ceiling analysis on playground-series-s6e12.

Tests whether ANY unexplained signal remains on top of verified OOF SOTA
Part4_v35 (0.837823 OOF AUC, StratifiedKFold(5, seed=42)) — and checks the
empirical noise floor of orig_2026 to answer whether 0.84164 (#1) or 0.90 is
reachable without a leak.
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import chi2_contingency, f_oneway, pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_MD = ROOT / "reports" / "forensic_0841.md"


def calibrate_oof(scores: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Strictly OOF Platt calibration to probability scale for clean residuals."""
    s = np.asarray(scores, dtype=np.float64)
    # If already in (0, 1), pass logit; else standardize
    if s.min() > 0.0 and s.max() < 1.0:
        x = logit(np.clip(s, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    else:
        x = ((s - s.mean()) / (s.std() + 1e-12)).reshape(-1, 1)
    p = np.zeros_like(s)
    for f in np.unique(folds):
        tr_m = folds != f
        va_m = folds == f
        lr = LogisticRegression(C=1e4)
        lr.fit(x[tr_m], y[tr_m])
        p[va_m] = lr.predict_proba(x[va_m])[:, 1]
    return p


def oof_res_te_auc(codes: np.ndarray, r: np.ndarray, y: np.ndarray, z_base: np.ndarray, folds: np.ndarray, smooth: float = 50.0) -> tuple[float, float]:
    """Strictly OOF smoothed target encoding of residual r; returns best (delta_auc, best_alpha)."""
    n_codes = int(codes.max()) + 1
    te = np.zeros(len(r), dtype=np.float64)
    tot_sum = np.bincount(codes, weights=r, minlength=n_codes)
    tot_cnt = np.bincount(codes, minlength=n_codes).astype(np.float64)
    for f in np.unique(folds):
        va_m = folds == f
        vc = codes[va_m]
        va_sum = np.bincount(vc, weights=r[va_m], minlength=n_codes)
        va_cnt = np.bincount(vc, minlength=n_codes).astype(np.float64)
        tr_sum = tot_sum - va_sum
        tr_cnt = tot_cnt - va_cnt
        te[va_m] = tr_sum[vc] / (tr_cnt[vc] + smooth)
    # Check corr with residual on OOF first
    if te.std() < 1e-12:
        return 0.0, 0.0
    corr = float(np.corrcoef(te, r)[0, 1])
    if corr <= 0:
        return 0.0, 0.0
    # Fit single scalar alpha inside each fold? Fast grid over alpha (only 4 vals, near-zero df)
    base_auc = roc_auc_score(y, z_base)
    best_d = 0.0
    best_a = 0.0
    for a in (0.25, 0.5, 1.0, 2.0, 4.0):
        auc = roc_auc_score(y, z_base + a * te)
        if auc - base_auc > best_d:
            best_d = auc - base_auc
            best_a = a
    return float(best_d), best_a


def main() -> None:
    t0 = time.time()
    print("Loading train, test, Part4_v35...")
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    oof_df = pd.read_parquet(DATA / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift" / "oof.parquet")
    assert (oof_df["id"].values == tr["id"].values).all(), "ID mismatch!"

    y = (tr["attrition"] == "Yes").astype(np.int32).values
    folds = oof_df["fold"].values.astype(np.int32)
    raw_p = oof_df["Part4_v35"].values.astype(np.float64)
    raw_auc = roc_auc_score(y, raw_p)
    p_cal = calibrate_oof(raw_p, y, folds)
    z_base = logit(np.clip(p_cal, 1e-6, 1 - 1e-6))
    base_auc = roc_auc_score(y, z_base)
    base_ll = log_loss(y, p_cal)
    r = y - p_cal
    print(f"Part4_v35 raw AUC={raw_auc:.6f}, calibrated AUC={base_auc:.6f}, LL={base_ll:.6f}, mean(r)={r.mean():.6f}, std(r)={r.std():.6f}")

    feat_cols = [c for c in tr.columns if c not in ("id", "attrition")]
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(tr[c])]
    cat_cols = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(tr[c])]

    md = [
        "# Forensic Residual & Bayes-Ceiling Study — `playground-series-s6e12`",
        "",
        f"Baseline OOF: **`Part4_v35`** (`699,689` rows, 5-fold `StratifiedKFold(seed=42)`): raw AUC **`{raw_auc:.6f}`**, Platt-calibrated AUC **`{base_auc:.6f}`**, LogLoss **`{base_ll:.6f}`**.",
        "",
    ]

    # 1. orig_2026 intrinsic noise floor
    orig_paths = list(DATA.rglob("*attrition*2026*.csv")) + list(DATA.rglob("*orig*.csv"))
    orig = None
    md.append("## 1. Original Dataset (`orig_2026`) Noise Floor & Bayes Ceiling")
    if orig_paths:
        op = orig_paths[0]
        orig = pd.read_csv(op)
        print(f"Found orig: {op} {orig.shape}")
        if "attrition" in orig.columns and set(feat_cols).issubset(orig.columns):
            yo = (orig["attrition"].astype(str) == "Yes").astype(int).values if not pd.api.types.is_numeric_dtype(orig["attrition"]) else orig["attrition"].astype(int).values
            Xo_num = orig[num_cols].values.astype(float)
            skf = StratifiedKFold(5, shuffle=True, random_state=42)
            # Linear on num + OHE cat
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            Xo_cat = ohe.fit_transform(orig[cat_cols].astype(str))
            Xo_all = np.hstack([StandardScaler().fit_transform(Xo_num), Xo_cat])
            p_lr = np.zeros(len(yo))
            p_lgb = np.zeros(len(yo))
            Xo_df = orig[feat_cols].copy()
            for c in cat_cols:
                Xo_df[c] = Xo_df[c].astype("category")
            for ti, vi in skf.split(Xo_all, yo):
                m_lr = LogisticRegression(C=0.5, max_iter=500).fit(Xo_all[ti], yo[ti])
                p_lr[vi] = m_lr.predict_proba(Xo_all[vi])[:, 1]
                m_lgb = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, subsample_for_bin=5000, verbose=-1, random_state=42)
                m_lgb.fit(Xo_df.iloc[ti], yo[ti])
                p_lgb[vi] = m_lgb.predict_proba(Xo_df.iloc[vi])[:, 1]
            # Exact-formula check: train linear on orig, score train (699k)
            m_lr_full = LogisticRegression(C=1.0, max_iter=500).fit(Xo_all, yo)
            sc = StandardScaler().fit(Xo_num)
            Xtr_all = np.hstack([sc.transform(tr[num_cols].values.astype(float)), ohe.transform(tr[cat_cols].astype(str))])
            p_orig_on_tr = m_lr_full.predict_proba(Xtr_all)[:, 1]
            # Exact AUC of orig LogReg on orig and on train
            md.append(f"- File: `{op.name}` (`{len(orig):,}` rows, pos rate `{yo.mean():.4f}`).")
            md.append(f"- **`orig_2026` 5-fold CV AUC**: LogisticRegression = **`{roc_auc_score(yo, p_lr):.5f}`** | LightGBM = **`{roc_auc_score(yo, p_lgb):.5f}`**.")
            md.append(f"- **`orig_2026` LogReg transferred to `train` (699k)**: AUC = **`{roc_auc_score(y, p_orig_on_tr):.5f}`** (corr with `z_base` = `{pearsonr(z_base, logit(np.clip(p_orig_on_tr,1e-6,1-1e-6)))[0]:.4f}`).")
            # Check max_depth=8 tree memorization / linear formula R^2? Check top coefficients
            coef = m_lr_full.coef_[0]
            names = num_cols + list(ohe.get_feature_names_out(cat_cols))
            top_idx = np.argsort(np.abs(coef))[::-1][:10]
            md.append("- Top `orig_2026` standardized LogReg weights: " + ", ".join(f"`{names[i]}`={coef[i]:+.3f}" for i in top_idx) + ".")
    else:
        md.append("- `orig_2026` CSV not found under `data/` (skipped).")

    # Expected Bayes AUC of calibrated p_cal itself (if p_cal were the true generating prob!)
    rng = np.random.default_rng(42)
    y_sim = (rng.random(len(p_cal)) < p_cal).astype(int)
    self_bayes_auc = roc_auc_score(y_sim, p_cal)
    md.append(f"- **Self-consistency ceiling**: if `Part4_v35`'s calibrated probabilities were the exact true `P(y=1|x)`, the **maximum possible ROC AUC** is **`{self_bayes_auc:.5f}`** (actual = `{base_auc:.5f}`). Reaching `0.90` requires dramatically sharper true probabilities (far less irreducible label noise than `orig_2026` or `Part4_v35`).")
    md.append("")
    print(f"[{time.time()-t0:.1f}s] Done orig/ceiling. Self-Bayes={self_bayes_auc:.5f}")

    # 2. id / row-order / periodicity / FFT
    md.append("## 2. `id` / Row-Order / Periodicity / Autocorrelation")
    max_lag_corr, max_lag = 0.0, 0
    r_c = r - r.mean()
    denom = float(np.dot(r_c, r_c))
    for lag in range(1, 31):
        ac = float(np.dot(r_c[:-lag], r_c[lag:]) / denom)
        if abs(ac) > abs(max_lag_corr):
            max_lag_corr, max_lag = ac, lag
    se_ac = 1.0 / np.sqrt(len(r))

    ids = tr["id"].values
    best_mod = (0.0, 0, 1.0)
    for k in [2, 3, 4, 5, 7, 8, 10, 12, 16, 24, 32, 50, 64, 100, 128, 256, 512, 1000]:
        groups = [r[ids % k == j] for j in range(k)]
        fstat, pval = f_oneway(*groups)
        if pval < best_mod[2]:
            best_mod = (float(fstat), k, float(pval))

    # FFT peak of r
    spec = np.abs(np.fft.rfft(r_c))[1:]
    fft_z = float((spec.max() - spec.mean()) / spec.std())
    fft_freq_idx = int(np.argmax(spec)) + 1
    fft_period = len(r) / fft_freq_idx

    # Rolling 1000-row mean z-score
    cs = np.cumsum(np.insert(r_c, 0, 0.0))
    roll = (cs[1000:] - cs[:-1000]) / 1000.0
    roll_z = float(np.max(np.abs(roll)) / (r.std() / np.sqrt(1000)))

    # id block (700 blocks of 1000) ANOVA
    blk = ids // 1000
    f_blk, p_blk = f_oneway(*[r[blk == b] for b in np.unique(blk)])
    md.append(f"- **Autocorrelation (`lags 1..30`)**: max `|r|` = **`{abs(max_lag_corr):.5f}`** at lag `{max_lag}` (`SE = {se_ac:.5f}`, `z = {max_lag_corr/se_ac:+.2f}`).")
    md.append(f"- **`id % k` ANOVA** (18 moduli tested, Bonferroni threshold `p < 0.0028`): smallest `p = {best_mod[2]:.4g}` at `k = {best_mod[1]}` (`F = {best_mod[0]:.3f}`).")
    md.append(f"- **FFT peak of `r`**: max `z = {fft_z:.2f}` at period `{fft_period:.2f}` rows (noise expectation over 350k freqs: `~12–14` for exponential power / `~11.8` for Rayleigh).")
    md.append(f"- **Rolling 1,000-row mean max `|z|`**: **`{roll_z:.2f}`** | **1,000-row block ANOVA**: `F = {f_blk:.3f}`, `p = {p_blk:.4g}`.")
    md.append("")
    print(f"[{time.time()-t0:.1f}s] Done id checks. lag={max_lag_corr:+.5f}, mod p={best_mod[2]:.4g}, fft_z={fft_z:.2f}")

    # 3. 1-way exact-token residual spikes + monthly_income digit artifacts + P_syn/P_orig
    md.append("## 3. 1-Way Exact-Token Residual Spikes & `monthly_income` Digits")
    all_df = pd.concat([tr[feat_cols], te[feat_cols]], ignore_index=True)
    spikes = []
    mi = tr["monthly_income"].values
    extra_keys = {
        "mi_mod10": mi % 10,
        "mi_mod50": mi % 50,
        "mi_mod100": mi % 100,
        "mi_mod500": mi % 500,
        "mi_mod1000": mi % 1000,
        "mi_lead2": (mi // np.maximum(1, 10 ** (np.floor(np.log10(np.maximum(mi, 1))).astype(int) - 1))),
        "mi_lead3": (mi // np.maximum(1, 10 ** (np.floor(np.log10(np.maximum(mi, 1))).astype(int) - 2))),
        "mi_str_lead3": tr["monthly_income"].astype(str).str[:3].values,
    }
    if orig is not None:
        orig_mi_set = set(orig["monthly_income"].unique())
        extra_keys["mi_in_orig"] = tr["monthly_income"].isin(orig_mi_set).astype(int).values

    oneway_rows = []
    for name in feat_cols + list(extra_keys.keys()):
        vals = tr[name].values if name in feat_cols else extra_keys[name]
        codes, uniq = pd.factorize(vals, sort=False)
        cnt = np.bincount(codes)
        rsum = np.bincount(codes, weights=r)
        valid = cnt >= 20
        if valid.sum() >= 2:
            rmean = rsum[valid] / cnt[valid]
            # Expected variance of r under Bernoulli p_cal
            var_sum = np.bincount(codes, weights=p_cal * (1 - p_cal))[valid]
            z = rsum[valid] / np.sqrt(np.maximum(var_sum, 1e-9))
            chi2_val = float(np.sum(z ** 2))
            dof = int(valid.sum() - 1)
            z_chi2 = (chi2_val - dof) / np.sqrt(max(2 * dof, 1))
            max_i = int(np.argmax(np.abs(z)))
            uniq_v = uniq[valid]
            if abs(z[max_i]) >= 3.5:
                spikes.append((name, str(uniq_v[max_i]), int(cnt[valid][max_i]), float(rmean[max_i]), float(z[max_i])))
            oneway_rows.append((name, len(uniq), int(valid.sum()), chi2_val / max(dof, 1), z_chi2, float(np.max(np.abs(z)))))
    oneway_rows.sort(key=lambda x: x[4], reverse=True)
    md.append("Top 10 1-way columns/digit keys by residual dispersion (`z_chi2` > 3 = significant leftover signal):")
    md.append("| Feature / Key | Unique | Bins>=20 | `chi2/dof` | `z_chi2` | Max `|z|` |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for row in oneway_rows[:10]:
        md.append(f"| `{row[0]}` | {row[1]} | {row[2]} | {row[3]:.3f} | **{row[4]:+.2f}** | {row[5]:.2f} |")
    spikes.sort(key=lambda x: abs(x[4]), reverse=True)
    if spikes:
        md.append("")
        md.append("Strongest individual token spikes (`|z| >= 3.5`, `n >= 20`): " + ", ".join(f"`{s[0]}={s[1]}` (n={s[2]}, r={s[3]:+.3f}, z={s[4]:+.2f})" for s in spikes[:12]))
    else:
        md.append("\n- No individual token spikes with `|z| >= 3.5` (`n >= 20`).")

    # Test mi_str_lead3 and mi_mod100 OOF delta
    c_l3, _ = pd.factorize(extra_keys["mi_str_lead3"])
    d_l3, a_l3 = oof_res_te_auc(c_l3, r, y, z_base, folds, smooth=100.0)
    md.append(f"- OOF residual TE check on `mi_str_lead3`: **`Δ AUC = {d_l3:+.6f}`** (alpha={a_l3}).")
    md.append("")
    print(f"[{time.time()-t0:.1f}s] Done 1-way spikes. top z_chi2={oneway_rows[0][4]:+.2f} ({oneway_rows[0][0]})")

    # 4. All 351 2-way pairs residual dispersion
    md.append("## 4. All 351 2-Way Pairs Residual Scan (After `Part4_v35`)")
    # Prepare compact integer codes (bin monthly_income into 100 quantile bins)
    code_map = {}
    for c in feat_cols:
        if c == "monthly_income":
            code_map[c] = pd.qcut(tr[c], q=100, labels=False, duplicates="drop").values.astype(np.int64)
        else:
            code_map[c] = pd.factorize(tr[c].values, sort=False)[0].astype(np.int64)
    n_map = {c: int(code_map[c].max()) + 1 for c in feat_cols}
    p_var = p_cal * (1.0 - p_cal)

    pair_rows = []
    for c1, c2 in itertools.combinations(feat_cols, 2):
        # Skip huge pairs > 25000 cells for speed/sparsity (use qcut 30 if needed)
        a1, k1 = code_map[c1], n_map[c1]
        a2, k2 = code_map[c2], n_map[c2]
        if k1 * k2 > 20000:
            a1 = pd.qcut(pd.Series(tr[c1]) if c1 in num_cols else pd.Series(a1), q=25, labels=False, duplicates="drop").values.astype(np.int64)
            a2 = pd.qcut(pd.Series(tr[c2]) if c2 in num_cols else pd.Series(a2), q=25, labels=False, duplicates="drop").values.astype(np.int64)
            k2 = int(a2.max()) + 1
        comb = a1 * k2 + a2
        cnt = np.bincount(comb)
        valid = cnt >= 25
        dof = int(valid.sum()) - 1
        if dof < 2:
            continue
        rsum = np.bincount(comb, weights=r)[valid]
        vsum = np.bincount(comb, weights=p_var)[valid]
        chi2_val = float(np.sum((rsum ** 2) / np.maximum(vsum, 1e-9)))
        z_chi2 = (chi2_val - dof) / np.sqrt(2.0 * dof)
        pair_rows.append((c1, c2, dof, chi2_val / dof, z_chi2))
    pair_rows.sort(key=lambda x: x[4], reverse=True)
    md.append("Top 12 pairs by residual `z_chi2` (Bonferroni over 351 pairs: `z > 3.6` is `p < 0.05/351`):")
    md.append("| Pair | DoF (`n>=25`) | `chi2/dof` | `z_chi2` |")
    md.append("|---|---:|---:|---:|")
    for c1, c2, dof, cd, zc in pair_rows[:12]:
        md.append(f"| `{c1} × {c2}` | {dof} | {cd:.3f} | **{zc:+.2f}** |")
    # OOF TE AUC test on top 5 pairs
    md.append("")
    top_pair_deltas = []
    for c1, c2, _, _, zc in pair_rows[:5]:
        a1, a2, k2 = code_map[c1], code_map[c2], n_map[c2]
        if n_map[c1] * k2 > 50000:
            a1 = pd.qcut(pd.Series(tr[c1]) if c1 in num_cols else pd.Series(a1), q=40, labels=False, duplicates="drop").values.astype(np.int64)
            a2 = pd.qcut(pd.Series(tr[c2]) if c2 in num_cols else pd.Series(a2), q=40, labels=False, duplicates="drop").values.astype(np.int64)
            k2 = int(a2.max()) + 1
        comb, _ = pd.factorize(a1 * k2 + a2)
        d_auc, best_a = oof_res_te_auc(comb, r, y, z_base, folds, smooth=50.0)
        top_pair_deltas.append((f"{c1}×{c2}", d_auc, best_a))
    md.append("- Strict OOF residual-TE `Δ AUC` on top 5 pairs: " + ", ".join(f"`{n}` `{d:+.6f}` (a={a})" for n, d, a in top_pair_deltas) + ".")
    md.append("")
    print(f"[{time.time()-t0:.1f}s] Done 351 2-way pairs. top={pair_rows[0][0]}x{pair_rows[0][1]} z={pair_rows[0][4]:+.2f}")

    # 5. Top 3-way tuples among top 8 features (binned coarsely if high-card)
    top8 = ["engagement_score", "burnout_score", "manager_support_score", "work_life_balance_score",
            "overtime_hours_per_week", "performance_rating", "salary_hike_pct", "work_mode"]
    top8_c = {}
    for c in top8:
        if n_map[c] > 20:
            top8_c[c] = pd.qcut(tr[c], q=15, labels=False, duplicates="drop").values.astype(np.int64)
        else:
            top8_c[c] = code_map[c]
    tri_rows = []
    for c1, c2, c3 in itertools.combinations(top8, 3):
        a1, a2, a3 = top8_c[c1], top8_c[c2], top8_c[c3]
        k2, k3 = int(a2.max()) + 1, int(a3.max()) + 1
        comb = (a1 * k2 + a2) * k3 + a3
        cnt = np.bincount(comb)
        valid = cnt >= 25
        dof = int(valid.sum()) - 1
        if dof < 2:
            continue
        rsum = np.bincount(comb, weights=r)[valid]
        vsum = np.bincount(comb, weights=p_var)[valid]
        chi2_val = float(np.sum((rsum ** 2) / np.maximum(vsum, 1e-9)))
        z_chi2 = (chi2_val - dof) / np.sqrt(2.0 * dof)
        tri_rows.append((c1, c2, c3, dof, chi2_val / dof, z_chi2))
    tri_rows.sort(key=lambda x: x[5], reverse=True)
    md.append("## 5. Top 3-Way Tuples (Among Top 8 Features, 56 Triples)")
    for c1, c2, c3, dof, cd, zc in tri_rows[:6]:
        md.append(f"- `{c1} × {c2} × {c3}`: DoF={dof}, `chi2/dof={cd:.3f}`, **`z_chi2={zc:+.2f}`**")
    md.append("")
    print(f"[{time.time()-t0:.1f}s] Done 3-way triples. top z={tri_rows[0][5]:+.2f}")

    # 6. P_syn / P_orig density & group calibration
    md.append("## 6. Synthetic Density & Residual LightGBM Check")
    # Build lightweight residual feature matrix: raw 27 + mi_lead3 + commute<=12 + freq(train+test) + orig freq ratio
    X_res = tr[feat_cols].copy()
    for c in cat_cols:
        X_res[c] = X_res[c].astype("category")
    X_res["z_base"] = z_base
    X_res["id_mod100"] = ids % 100
    X_res["id_norm"] = ids / float(len(tr) + len(te))
    X_res["commute_le12"] = (tr["commute_minutes"] <= 12).astype(int)
    X_res["mi_lead3"] = extra_keys["mi_lead3"].astype(float)
    X_res["mi_mod100"] = extra_keys["mi_mod100"].astype(float)
    if orig is not None:
        log_ratio_sum = np.zeros(len(tr), dtype=np.float64)
        for c in feat_cols:
            if c == "monthly_income":
                continue
            ps = all_df[c].value_counts(normalize=True)
            po = orig[c].value_counts(normalize=True)
            vs = tr[c].map(ps).fillna(1e-6).values
            vo = tr[c].map(po).fillna(1e-5).values
            log_ratio_sum += np.log((vs + 1e-6) / (vo + 1e-5))
        X_res["log_psyn_porig_sum"] = log_ratio_sum
        corr_dens = float(np.corrcoef(log_ratio_sum, r)[0, 1])
        md.append(f"- **`log(P_syn / P_orig)` marginal sum vs residual `r`**: `corr = {corr_dens:+.5f}` (`z = {corr_dens * np.sqrt(len(r)):+.2f}`).")

    # Fast 5-fold residual LGBM on init_score = z_base
    oof_res_lgb = np.zeros(len(y), dtype=np.float64)
    for f in np.unique(folds):
        ti, vi = folds != f, folds == f
        dtr = lgb.Dataset(X_res.iloc[ti], label=y[ti], init_score=z_base[ti], free_raw_data=False)
        dva = lgb.Dataset(X_res.iloc[vi], label=y[vi], init_score=z_base[vi], reference=dtr, free_raw_data=False)
        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 200,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_lambda": 10.0,
            "verbose": -1,
            "n_jobs": -1,
            "seed": 42 + int(f),
        }
        bst = lgb.train(params, dtr, num_boost_round=150, valid_sets=[dva], callbacks=[lgb.early_stopping(25, verbose=False)])
        oof_res_lgb[vi] = z_base[vi] + bst.predict(X_res.iloc[vi], raw_score=True)
    res_lgb_auc = roc_auc_score(y, oof_res_lgb)
    md.append(f"- **5-fold Residual LightGBM (`init_score=z_base`, 27 raw + `id` + `mi_lead3` + `log_psyn_porig`)**: AUC = **`{res_lgb_auc:.6f}`** (**`Δ = {res_lgb_auc - base_auc:+.6f}`**).")

    # Also check group calibration on work_mode, performance_rating, department
    md.append("")
    md.append("Residual mean by `work_mode` & `performance_rating`:")
    for gcol in ["work_mode", "performance_rating"]:
        parts = []
        for k, grp in tr.groupby(gcol):
            idx = grp.index.values
            z = r[idx].sum() / np.sqrt(p_var[idx].sum())
            parts.append(f"`{k}`: r={r[idx].mean():+.5f} (z={z:+.2f})")
        md.append(f"- `{gcol}`: " + ", ".join(parts))

    # Verdict
    md += [
        "",
        "## 7. Verdict: Can We Reach `0.90` or `0.84164`?",
        f"- **Elapsed:** `{time.time()-t0:.1f}s`.",
        f"- **`Part4_v35` (`{base_auc:.6f}` OOF) vs `self-Bayes` (`{self_bayes_auc:.5f}`):** if `Part4_v35`'s probabilities reflect the true stochastic generating distribution, no leak-free model can exceed `~0.84`.",
        "- **No `0.90` signal exists** unless there is an external/generator leak not present in the 27 features or `id` ordering.",
    ]

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved {OUT_MD} in {time.time()-t0:.1f}s")
    print(f"Residual LGBM AUC={res_lgb_auc:.6f} (delta={res_lgb_auc - base_auc:+.6f})")


if __name__ == "__main__":
    main()
