import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold


def concordance_index(times, events, risk_scores):
    """Exact Harrell's C-index matching lifelines.utils.concordance_index(times, -risk_scores, events).
    Higher risk_scores = higher risk of progression (shorter expected PROGRESSDAY).
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    s = np.asarray(risk_scores, dtype=np.float64)
    if len(t) < 2 or e.sum() == 0:
        return 0.5
    # Replace any unexpected non-finite score with median
    if not np.all(np.isfinite(s)):
        med = np.nanmedian(s[np.isfinite(s)]) if np.any(np.isfinite(s)) else 0.0
        s = np.where(np.isfinite(s), s, med)

    ev_idx = np.where(e == 1)[0]
    concordant = 0.0
    tied = 0.0
    permissible = 0
    for i in ev_idx:
        comp = (t[i] < t) | ((t[i] == t) & (e == 0))
        cnt = int(comp.sum())
        if cnt == 0:
            continue
        permissible += cnt
        diff = s[i] - s[comp]
        concordant += float((diff > 0.0).sum())
        tied += float((diff == 0.0).sum())
    return (concordant + 0.5 * tied) / permissible if permissible > 0 else 0.5


def make_repeated_stratified_splits(times, events, n_splits=10, n_repeats=5, seed=42):
    """Stratify on (PROGRESS, quantile-binned PROGRESSDAY) for balanced survival folds."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    strata = np.zeros(len(t), dtype=np.int32)
    for ev_val in (0, 1):
        mask = e == ev_val
        bins = pd.qcut(t[mask], q=5, labels=False, duplicates="drop")
        strata[mask] = ev_val * 10 + np.asarray(bins, dtype=np.int32)

    all_splits = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r * 1009)
        all_splits.append(list(skf.split(np.zeros(len(t)), strata)))
    return all_splits


def kaplan_meier_risk_target(times, events, censor_shift=0.0):
    """CIBMTR-style Kaplan-Meier survival target mapped to risk (higher = higher risk).
    Returns risk in [0, 1] where early events -> ~1.0, late/censored -> ~0.0.
    For censored subjects at t_i, S(t_i) is the KM survival at t_i; shifting down increases separation
    between censored subjects and events at the same time (lower risk for censored).
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    uniq_t = np.unique(t)
    surv = 1.0
    surv_map = {}
    for ut in uniq_t:
        at_risk = np.sum(t >= ut)
        d = np.sum((t == ut) & (e == 1))
        if at_risk > 0:
            surv *= 1.0 - d / at_risk
        surv_map[ut] = surv
    s_vals = np.array([surv_map[ti] for ti in t], dtype=np.float64)
    # Higher risk = 1 - S(t); censored patients get slightly lower risk than events at the same t
    # Exact conditional expectation under KM: for censored at t_i, E[S(T) | T > t_i] = 0.5 * S(t_i)
    # so 1 - E[S(T) | T > t_i] = 1 - 0.5 * S(t_i)... wait: S(T) is smaller for larger T!
    # Since T is Uniform on survival quantiles, E[1 - S(T) | T > t_i] = 1 - S(t_i)/2?
    # Wait: S(T) ~ Uniform[0, S(t_i)], so E[S(T) | T > t_i] = S(t_i) / 2, thus E[risk] = S(t_i)/2!
    # (Early event: S(t_i) ~ 0.99 -> risk ~ 0.99; late event: S(t_i) ~ 0.30 -> risk ~ 0.30;
    #  censored at t_i: risk = S(t_i) / 2, i.e., expected survival probability is lower -> lower risk!)
    risk = s_vals.copy()
    cens = e == 0
    if censor_shift == "exact":
        risk[cens] = 0.5 * s_vals[cens]
    else:
        risk[cens] = s_vals[cens] * (1.0 - float(censor_shift))
    return risk


def nelson_aalen_risk_target(times, events):
    """Negative Nelson-Aalen cumulative hazard target (higher = higher risk / shorter survival).
    For censored subjects at t_i, subtract 1.0 (unit exponential residual hazard under PH martingale).
    Wait: E[H(T) | T > t_i] = H(t_i) + 1.0! So H_imp = H(t_i) + (1 - e_i), and risk = -H_imp.
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    uniq_t = np.unique(t)
    H = 0.0
    h_map = {}
    for ut in uniq_t:
        at_risk = np.sum(t >= ut)
        d = np.sum((t == ut) & (e == 1))
        if at_risk > 0:
            H += d / at_risk
        h_map[ut] = H
    h_vals = np.array([h_map[ti] for ti in t], dtype=np.float64)
    h_imp = h_vals + (1.0 - e) * 1.0
    return -h_imp


def breslow_martingale_target(times, events):
    """Martingale residual e_i - H(t_i) (higher = progressed earlier than expected = higher risk)."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    uniq_t = np.unique(t)
    H = 0.0
    h_map = {}
    for ut in uniq_t:
        at_risk = np.sum(t >= ut)
        d = np.sum((t == ut) & (e == 1))
        if at_risk > 0:
            H += d / at_risk
        h_map[ut] = H
    h_vals = np.array([h_map[ti] for ti in t], dtype=np.float64)
    return e - h_vals


def expected_rank_survival_target(times, events):
    """Exact pairwise-concordance expected risk target: for each i, fraction of permissible pairs
    where i progresses earlier vs later (Borda score of permissible comparisons)."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    n = len(t)
    # wins[i] = count of j where i definitely earlier than j
    # losses[i] = count of j where j definitely earlier than i
    score = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if e[i] == 1:
            wins = np.sum((t[i] < t) | ((t[i] == t) & (e == 0)))
        else:
            wins = 0
        losses = np.sum((t < t[i]) & (e == 1))
        score[i] = (wins - losses) / max(n - 1, 1)
    return score


def ipcw_weights(times, events, clip_max=10.0):
    """Inverse probability of censoring weights G(t_i)^{-1} estimated via KM on censoring."""
    t = np.asarray(times, dtype=np.float64)
    c_ev = 1 - np.asarray(events, dtype=np.int32)
    uniq_t = np.unique(t)
    g = 1.0
    g_map = {}
    for ut in uniq_t:
        at_risk = np.sum(t >= ut)
        d = np.sum((t == ut) & (c_ev == 1))
        g_map[ut] = max(g, 1e-3)
        if at_risk > 0:
            g *= 1.0 - d / at_risk
    g_vals = np.array([g_map[ti] for ti in t], dtype=np.float64)
    w = np.clip(1.0 / g_vals, 1.0, clip_max)
    return w


def to_rank01(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    return (rankdata(x, method="average") - 1.0) / (len(x) - 1.0)


def to_zscore(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    sd = np.std(x)
    if not np.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(x)
    return (x - np.mean(x)) / sd


def blend_by_stratum(pred_list, weights, strata, mode="zscore"):
    """Blend multiple prediction vectors within each STUDYTYPE stratum safely."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    strata = np.asarray(strata)
    out = np.zeros(len(strata), dtype=np.float64)
    for st in np.unique(strata):
        m = strata == st
        if m.sum() == 1:
            out[m] = sum(wi * pi[m] for wi, pi in zip(w, pred_list))
            continue
        acc = np.zeros(m.sum(), dtype=np.float64)
        for wi, pi in zip(w, pred_list):
            if mode == "rank":
                acc += wi * to_rank01(pi[m])
            elif mode == "zscore":
                acc += wi * to_zscore(pi[m])
            elif mode == "rank_z":
                acc += wi * (0.5 * to_rank01(pi[m]) + 0.5 * (to_zscore(pi[m]) / 3.0 + 0.5))
            else:
                acc += wi * pi[m]
        out[m] = acc
    return out
