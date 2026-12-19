"""Modular, leak-free, RAM-efficient feature engineering for S6E12 (`akhil vydyula`).

Blocks:
  B0_raw            : 27 raw features (20 numeric float32 + 7 categorical int32 codes)
  B1_orig_aug       : flag controlling train-only orig_2026 row augmentation (5,000 rows)
  B2_clean_outliers : fold-internal continuous winsorization + anomaly flags
  B3_transforms_bins: log1p/sqrt, fold-internal QuantileTransformer (normal) & quantile bins,
                      mi_lead2/3 tokens, rounding (50/100/500), modulo (%10/%100), int/dec splits
  B4_handcrafted    : domain ratios, diffs, stress & wellness indices
  B5_freq_orig_stats: train+test log1p freq encoding, independent orig_2026 TE (LOO for orig rows),
                      orig count, novelty flags, marginal log(P_syn / P_orig) sum
  B6_group_aggs     : feature-only (train+test) group mean/std/diff of top 4 numerics by top 4 cats
  B7_nested_te_1way : strictly nested inner-5-fold smoothed OOF TE for all 27 tokens + mi_lead3
  B8_nested_te_2way : strictly nested inner-5-fold smoothed OOF TE for top 20 EDA 2-way pairs

All arrays are stored as compact float32/int32 numpy arrays to stay comfortably under 2 GB RAM.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer

CAT_COLS: list[str] = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]

RAW_NUM_COLS: list[str] = [
    "age",
    "job_level",
    "monthly_income",
    "stock_option_level",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "num_prior_companies",
    "commute_minutes",
    "overtime_hours_per_week",
    "business_travel_days_per_year",
    "training_hours",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "performance_rating",
    "last_review_score",
    "perceived_ai_job_risk",
]

# Continuous columns eligible for outlier clipping (nunique > 5; never binary/ordinal flags)
CONT_CLIP_COLS: list[str] = [
    "age",
    "monthly_income",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "num_prior_companies",
    "commute_minutes",
    "overtime_hours_per_week",
    "business_travel_days_per_year",
    "training_hours",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "last_review_score",
    "perceived_ai_job_risk",
]

ONE_DEC_COLS: list[str] = [
    "engagement_score",
    "burnout_score",
    "manager_support_score",
    "work_life_balance_score",
    "perceived_ai_job_risk",
    "overtime_hours_per_week",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "last_review_score",
]

QT_COLS: list[str] = [
    "monthly_income",
    "overtime_hours_per_week",
    "commute_minutes",
    "engagement_score",
    "burnout_score",
]

QBIN_COLS: list[str] = [
    "monthly_income",
    "overtime_hours_per_week",
    "salary_hike_pct",
]

# Top 20 EDA 2-way pairs (18 from train_eda_v2.py + 2 mi_lead3 interactions)
EDA_PAIRS_20: list[tuple[str, str]] = [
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
    ("mi_lead3", "job_role"),
    ("mi_lead3", "job_level"),
]


def canon_str(s: pd.Series) -> pd.Series:
    """Canonical string representation across bool/float/int/str (pandas 3 safe)."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(str).astype(object)
    if pd.api.types.is_float_dtype(s):
        arr = np.round(s.to_numpy(dtype=np.float64), 4)
        return pd.Series(arr.astype(str), index=s.index, dtype=object)
    return s.astype(str).astype(object)


def load_raw_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    y = (train["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int32)
    train = train.drop(columns=["attrition"])

    orig_path = data_dir / "original_2026" / "employee_attrition_hr_2026.csv"
    orig = pd.read_csv(orig_path)
    y_orig = (orig["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int32)
    orig = orig.drop(columns=["attrition", "employee_id"], errors="ignore")
    return train, test, y, orig, y_orig


@dataclass
class TokenCode:
    tr: np.ndarray   # int32, len n_tr
    te: np.ndarray   # int32, len n_te
    orig: np.ndarray # int32, len n_orig
    n_unique: int


@dataclass
class FeatureStore:
    """Compact block-indexed store of static numeric/cat arrays + token codes."""
    n_tr: int
    n_te: int
    n_orig: int
    raw_cols: list[str]
    cat_cols: list[str]
    # block -> dict[col_name -> 1D float32 array of len (n_tr + n_te + n_orig)]
    blocks: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    # categorical codes: col_name -> (1D int32 array of len total, list[str] categories)
    cat_codes: dict[str, tuple[np.ndarray, list[str]]] = field(default_factory=dict)
    # token codes for nested TE & DL embeddings
    tok_1way: dict[str, TokenCode] = field(default_factory=dict)
    tok_2way: dict[str, TokenCode] = field(default_factory=dict)
    # raw train+test+orig string/int columns needed for sparse OHE
    ohe_cols: dict[str, np.ndarray] = field(default_factory=dict)  # int32 codes + n_u in ohe_nu
    ohe_nu: dict[str, int] = field(default_factory=dict)
    # orig metadata for LOO orig_te
    dropped_const: list[str] = field(default_factory=list)
    dropped_corr: list[tuple[str, str, float]] = field(default_factory=list)

    def _split_slice(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = self.n_tr
        b = a + self.n_te
        return arr[:a], arr[a:b], arr[b:]

    def get_static_col_names(self, active_blocks: set[str], exclude: set[str] | None = None) -> list[str]:
        excl = exclude or set()
        cols: list[str] = []
        for bname in ("B0_raw", "B2_clean_outliers", "B3_transforms_bins", "B4_handcrafted", "B5_freq_orig_stats", "B6_group_aggs"):
            if bname in active_blocks and bname in self.blocks:
                for c in self.blocks[bname]:
                    if c not in excl:
                        cols.append(c)
        return cols

    def get_array(self, col: str) -> np.ndarray:
        for d in self.blocks.values():
            if col in d:
                return d[col]
        raise KeyError(col)

    def drop_unused_blocks(self, keep_blocks: set[str]) -> None:
        """Free memory for static blocks not chosen in forward selection."""
        for bname in list(self.blocks.keys()):
            if bname not in keep_blocks and bname != "B0_raw":
                del self.blocks[bname]
        gc.collect()


def build_feature_store(
    train: pd.DataFrame,
    test: pd.DataFrame,
    orig: pd.DataFrame,
    y_orig: np.ndarray,
) -> FeatureStore:
    """Build all static feature blocks (B0, B2-flags, B3-static, B4, B5, B6) + token codes."""
    t0 = time.time()
    n_tr, n_te, n_orig = len(train), len(test), len(orig)
    n_syn = n_tr + n_te
    n_all = n_syn + n_orig
    raw_cols = [c for c in test.columns if c != "id"]

    full = pd.concat([train[raw_cols], test[raw_cols], orig[raw_cols]], ignore_index=True)

    store = FeatureStore(
        n_tr=n_tr,
        n_te=n_te,
        n_orig=n_orig,
        raw_cols=raw_cols,
        cat_cols=list(CAT_COLS),
    )

    # ---- B0_raw ----
    b0: dict[str, np.ndarray] = {}
    for c in RAW_NUM_COLS:
        b0[c] = full[c].to_numpy(dtype=np.float32)
    store.blocks["B0_raw"] = b0

    for c in CAT_COLS:
        s = full[c].astype(str)
        # Fit category vocabulary on train+test+orig (only 3-25 values, no target info)
        codes, uniques = pd.factorize(s, sort=True)
        store.cat_codes[c] = (codes.astype(np.int32), [str(u) for u in uniques])

    # Convenience numeric arrays (float32)
    age = b0["age"]
    lvl = b0["job_level"]
    mi = b0["monthly_income"]
    hike = b0["salary_hike_pct"]
    yac = b0["years_at_company"]
    twy = b0["total_working_years"]
    ysp = b0["years_since_promotion"]
    npc = b0["num_prior_companies"]
    comm = b0["commute_minutes"]
    ot = b0["overtime_hours_per_week"]
    mgr = b0["manager_support_score"]
    burn = b0["burnout_score"]
    eng = b0["engagement_score"]
    wlb = b0["work_life_balance_score"]
    perf = b0["performance_rating"]
    rev = b0["last_review_score"]
    air = b0["perceived_ai_job_risk"]
    wm_str = full["work_mode"].astype(str).to_numpy()
    is_remote = (wm_str == "Remote")

    # ---- B2_clean_outliers (static anomaly flags; winsorization is applied fold-internally) ----
    b2: dict[str, np.ndarray] = {
        "promo_gt_tenure": (ysp > yac).astype(np.float32),
        "yac_gt_twy": (yac > twy).astype(np.float32),
        "twy_gt_age18": (twy > (age - 18.0)).astype(np.float32),
        "age_minus_tenure": (age - yac).astype(np.float32),
        "commute_le12": (comm <= 12.0).astype(np.float32),
        "remote_long_commute": (is_remote & (comm > 12.0)).astype(np.float32),
        "nonremote_short_commute": ((~is_remote) & (comm <= 12.0)).astype(np.float32),
    }
    store.blocks["B2_clean_outliers"] = b2

    # ---- B3_transforms_bins (static transforms; QuantileTransformer & qbins are fold-internal) ----
    mi64 = full["monthly_income"].to_numpy(dtype=np.float64)
    mi_str = pd.Series(np.round(mi64).astype(np.int64).astype(str), dtype=object)
    mi_lead2_str = mi_str.str[:2]
    mi_lead3_str = mi_str.str[:3]
    mi_lead2_num = pd.to_numeric(mi_lead2_str, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    mi_lead3_num = pd.to_numeric(mi_lead3_str, errors="coerce").fillna(0).to_numpy(dtype=np.float32)

    b3: dict[str, np.ndarray] = {
        "log1p_mi": np.log1p(np.maximum(mi, 0.0)).astype(np.float32),
        "sqrt_mi": np.sqrt(np.maximum(mi, 0.0)).astype(np.float32),
        "log1p_commute": np.log1p(np.maximum(comm, 0.0)).astype(np.float32),
        "sqrt_commute": np.sqrt(np.maximum(comm, 0.0)).astype(np.float32),
        "log1p_ot": np.log1p(np.maximum(ot, 0.0)).astype(np.float32),
        "sqrt_ot": np.sqrt(np.maximum(ot, 0.0)).astype(np.float32),
        "mi_lead2_num": mi_lead2_num,
        "mi_lead3_num": mi_lead3_num,
        "mi_round50": (np.floor(mi64 / 50.0) * 50.0).astype(np.float32),
        "mi_round100": (np.floor(mi64 / 100.0) * 100.0).astype(np.float32),
        "mi_round500": (np.floor(mi64 / 500.0) * 500.0).astype(np.float32),
        "mi_mod10": (mi64 % 10.0).astype(np.float32),
        "mi_mod100": (mi64 % 100.0).astype(np.float32),
        "mi_is_round10": (mi64 % 10.0 == 0).astype(np.float32),
        "mi_is_round100": (mi64 % 100.0 == 0).astype(np.float32),
    }
    for c in ONE_DEC_COLS:
        v = full[c].to_numpy(dtype=np.float64)
        fl = np.floor(v + 1e-9)
        dec = np.round((v - fl) * 10.0)
        b3[f"{c}_int"] = fl.astype(np.float32)
        b3[f"{c}_dec"] = dec.astype(np.float32)
    store.blocks["B3_transforms_bins"] = b3

    # ---- B4_handcrafted ----
    b4: dict[str, np.ndarray] = {
        "burn_minus_eng": (burn - eng).astype(np.float32),
        "burn_div_eng": (burn / (eng + 1.0)).astype(np.float32),
        "ot_div_wlb": (ot / (wlb + 0.5)).astype(np.float32),
        "burn_x_ot": (burn * ot).astype(np.float32),
        "income_div_age": (mi / np.maximum(age, 1.0)).astype(np.float32),
        "income_div_yac": (mi / (yac + 1.0)).astype(np.float32),
        "income_div_level": (mi / np.maximum(lvl, 1.0)).astype(np.float32),
        "promo_ratio": (ysp / (yac + 0.5)).astype(np.float32),
        "tenure_ratio": (yac / (twy + 0.5)).astype(np.float32),
        "career_ratio": (twy / np.maximum(age - 17.0, 1.0)).astype(np.float32),
        "prior_exp": (twy - yac).astype(np.float32),
        "stability": (yac / (npc + 1.0)).astype(np.float32),
        "engagement_x_perf": (eng * perf).astype(np.float32),
        "burnout_x_perf": (burn * perf).astype(np.float32),
        "support_x_eng": (mgr * eng).astype(np.float32),
        "hike_div_perf": (hike / np.maximum(perf, 1.0)).astype(np.float32),
        "hike_div_rev": (hike / (rev + 0.5)).astype(np.float32),
        "stress_index": (burn - eng - 0.5 * mgr - 0.5 * wlb).astype(np.float32),
        "wellness_index": ((eng + (11.0 - burn) + mgr + wlb + (11.0 - air)) / 5.0).astype(np.float32),
        "weekly_extra_hrs": (ot + (comm / 60.0) * np.where(is_remote, 0.0, 5.0)).astype(np.float32),
    }
    store.blocks["B4_handcrafted"] = b4

    # ---- Tokenize 1-way (all 27 raw + mi_lead3) + B5_freq_orig_stats ----
    b5: dict[str, np.ndarray] = {}
    og_mean = float(y_orig.mean())
    log_density_ratio_sum = np.zeros(n_all, dtype=np.float64)
    novelty_cnt = np.zeros(n_all, dtype=np.float32)

    tok_series: dict[str, pd.Series] = {}
    for c in raw_cols:
        tok_series[c] = canon_str(full[c])
    tok_series["mi_lead3"] = mi_lead3_str

    for c, s_all in tok_series.items():
        codes, uniq = pd.factorize(s_all, sort=False)
        codes = codes.astype(np.int32)
        n_u = len(uniq)
        store.tok_1way[c] = TokenCode(
            tr=codes[:n_tr].copy(),
            te=codes[n_tr:n_syn].copy(),
            orig=codes[n_syn:].copy(),
            n_unique=n_u,
        )
        # Also save for sparse OHE
        store.ohe_cols[c] = codes
        store.ohe_nu[c] = n_u

        # train+test frequency encoding (adv val AUC = 0.49946 -> i.i.d.)
        syn_cnt = np.bincount(codes[:n_syn], minlength=n_u).astype(np.float64)
        b5[f"freq_{c}"] = np.log1p(syn_cnt[codes]).astype(np.float32)

        # Independent orig_2026 stats (LOO on orig rows to prevent in-train leakage if B1 used)
        orig_codes = codes[n_syn:]
        oc = np.bincount(orig_codes, minlength=n_u).astype(np.float64)
        os_ = np.bincount(orig_codes, weights=y_orig, minlength=n_u).astype(np.float64)
        smooth = 30.0 if c == "monthly_income" else 15.0

        # Non-orig rows (train + test)
        ote_all = np.empty(n_all, dtype=np.float32)
        ote_all[:n_syn] = ((os_[codes[:n_syn]] + smooth * og_mean) / (oc[codes[:n_syn]] + smooth)).astype(np.float32)
        # Orig rows (leave-one-out)
        oc_loo = np.maximum(oc[orig_codes] - 1.0, 0.0)
        os_loo = os_[orig_codes] - y_orig
        ote_all[n_syn:] = ((os_loo + smooth * og_mean) / (oc_loo + smooth)).astype(np.float32)

        b5[f"orig_te_{c}"] = ote_all
        b5[f"orig_cnt_{c}"] = np.log1p(oc[codes]).astype(np.float32)

        if c in raw_cols:
            is_novel = (oc[codes] == 0).astype(np.float32)
            novelty_cnt += is_novel
            if c == "monthly_income":
                b5["mi_not_in_orig"] = is_novel
            # Marginal log(P_syn / P_orig) with Laplace +0.5 smoothing
            p_syn = (syn_cnt[codes] + 0.5) / (n_syn + 0.5 * n_u)
            p_org = (oc[codes] + 0.5) / (n_orig + 0.5 * n_u)
            log_density_ratio_sum += np.log(p_syn / p_org)

    b5["orig_novelty_cnt"] = novelty_cnt
    b5["log_psyn_porig_sum"] = log_density_ratio_sum.astype(np.float32)
    store.blocks["B5_freq_orig_stats"] = b5

    # ---- B6_group_aggs (feature-only, stats fit on train+test, applied to all incl orig) ----
    b6: dict[str, np.ndarray] = {}
    grp_cats = ["work_mode", "department", "job_role", "performance_rating"]
    grp_nums = ["engagement_score", "burnout_score", "monthly_income", "overtime_hours_per_week"]
    for gc_col in grp_cats:
        g_all = full[gc_col].astype(str)
        g_syn = g_all.iloc[:n_syn]
        for gn_col in grp_nums:
            v_all = full[gn_col].to_numpy(dtype=np.float32)
            v_syn = pd.Series(v_all[:n_syn])
            gmean_map = v_syn.groupby(g_syn.values).mean()
            gstd_map = v_syn.groupby(g_syn.values).std().fillna(0.0)
            gm = g_all.map(gmean_map).fillna(float(v_all[:n_syn].mean())).to_numpy(dtype=np.float32)
            gs = g_all.map(gstd_map).fillna(0.0).to_numpy(dtype=np.float32)
            b6[f"grp_{gn_col}_mean_by_{gc_col}"] = gm
            b6[f"grp_{gn_col}_std_by_{gc_col}"] = gs
            b6[f"grp_{gn_col}_diff_by_{gc_col}"] = (v_all - gm).astype(np.float32)
    store.blocks["B6_group_aggs"] = b6

    # ---- 2-way pair token codes (for B8 nested TE & sparse OHE) ----
    helpers: dict[str, pd.Series] = {
        "overtime_int": pd.Series(np.round(ot).astype(np.int32).astype(str), dtype=object),
        "salary_hike_int": pd.Series(np.round(hike).astype(np.int32).astype(str), dtype=object),
        "ysp_int": pd.Series(np.round(ysp).astype(np.int32).astype(str), dtype=object),
        "engage_half": pd.Series((np.round(eng * 2.0) / 2.0).astype(str), dtype=object),
        "burnout_half": pd.Series((np.round(burn * 2.0) / 2.0).astype(str), dtype=object),
        "commute_le12": pd.Series((comm <= 12.0).astype(np.int8).astype(str), dtype=object),
        "mi_lead3": mi_lead3_str,
    }
    for a, b in EDA_PAIRS_20:
        sa = helpers[a] if a in helpers else tok_series[a]
        sb = helpers[b] if b in helpers else tok_series[b]
        ps = sa.astype(str) + "__" + sb.astype(str)
        codes, uniq = pd.factorize(ps, sort=False)
        codes = codes.astype(np.int32)
        n_u = len(uniq)
        pname = f"{a}_x_{b}"
        store.tok_2way[pname] = TokenCode(
            tr=codes[:n_tr].copy(),
            te=codes[n_tr:n_syn].copy(),
            orig=codes[n_syn:].copy(),
            n_unique=n_u,
        )
        store.ohe_cols[f"pair_{pname}"] = codes
        store.ohe_nu[f"pair_{pname}"] = n_u

    del tok_series, helpers, full
    gc.collect()
    total_static = sum(len(d) for d in store.blocks.values())
    print(
        f"[FeatureStore] Built {total_static} static numeric cols + {len(CAT_COLS)} cats "
        f"+ {len(store.tok_1way)} 1-way & {len(store.tok_2way)} 2-way tokens in {time.time()-t0:.1f}s",
        flush=True,
    )
    return store


def prune_constant_and_collinear(
    store: FeatureStore,
    active_blocks: set[str],
    tr_idx: np.ndarray,
    corr_thresh: float = 0.995,
    max_rows_corr: int = 100_000,
    seed: int = 42,
) -> tuple[set[str], list[str], list[tuple[str, str, float]]]:
    """Identify constant and redundant (|r| > corr_thresh) static engineered cols on tr_idx only.

    Always preserves B0_raw columns over engineered columns when pruning collinear pairs.
    Returns (drop_set, dropped_const, dropped_corr_pairs).
    """
    cols = store.get_static_col_names(active_blocks)
    rng = np.random.default_rng(seed)
    sub = tr_idx if len(tr_idx) <= max_rows_corr else rng.choice(tr_idx, size=max_rows_corr, replace=False)

    drop_const: list[str] = []
    valid_cols: list[str] = []
    for c in cols:
        v = store.get_array(c)[sub]
        if float(np.nanstd(v)) < 1e-12:
            drop_const.append(c)
        else:
            valid_cols.append(c)

    if len(valid_cols) <= 1:
        return set(drop_const), drop_const, []

    mat = np.column_stack([store.get_array(c)[sub].astype(np.float64) for c in valid_cols])
    corr = np.corrcoef(mat, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)

    b0_set = set(store.blocks["B0_raw"].keys())
    dropped_set: set[str] = set(drop_const)
    dropped_corr: list[tuple[str, str, float]] = []

    p = len(valid_cols)
    for i in range(p):
        ci = valid_cols[i]
        if ci in dropped_set:
            continue
        for j in range(i + 1, p):
            cj = valid_cols[j]
            if cj in dropped_set:
                continue
            r = abs(float(corr[i, j]))
            if r > corr_thresh:
                # Never drop raw B0 if paired with an engineered feature
                if cj in b0_set and ci not in b0_set:
                    dropped_set.add(ci)
                    dropped_corr.append((ci, cj, round(r, 6)))
                    break
                else:
                    dropped_set.add(cj)
                    dropped_corr.append((cj, ci, round(r, 6)))

    store.dropped_const = drop_const
    store.dropped_corr = dropped_corr
    return dropped_set, drop_const, dropped_corr


def compute_nested_te(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_train: np.ndarray,
    tok_dict: dict[str, TokenCode],
    use_orig: bool,
    y_orig: np.ndarray | None,
    include_test: bool = True,
    inner_splits: int = 5,
    seed: int = 42,
    prefix: str = "te1_",
    default_smooth: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[str]]:
    """Compute strictly leak-free nested inner-fold smoothed OOF TE."""
    keys = list(tok_dict.keys())
    k = len(keys)
    y_tr_syn = y_train[tr_idx]
    if use_orig and y_orig is not None:
        y_fit = np.concatenate([y_tr_syn, y_orig])
    else:
        y_fit = y_tr_syn

    n_fit = len(y_fit)
    n_va = len(va_idx)
    first_tc = tok_dict[keys[0]]
    n_te = len(first_tc.te) if include_test else 0
    gmean = float(y_fit.mean())

    iskf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    in_folds = list(iskf.split(np.zeros(n_fit, dtype=np.int8), y_fit))

    te_tr = np.empty((n_fit, k), dtype=np.float32)
    te_va = np.empty((n_va, k), dtype=np.float32)
    te_te = np.empty((n_te, k), dtype=np.float32) if include_test else None
    names: list[str] = []

    for j, name in enumerate(keys):
        tc = tok_dict[name]
        c_fit = np.concatenate([tc.tr[tr_idx], tc.orig]) if (use_orig and y_orig is not None) else tc.tr[tr_idx]
        c_va = tc.tr[va_idx]
        n_u = tc.n_unique
        smooth = 60.0 if name == "monthly_income" else default_smooth

        oof_in = np.empty(n_fit, dtype=np.float32)
        for itr, iva in in_folds:
            cnt = np.bincount(c_fit[itr], minlength=n_u).astype(np.float64)
            sm = np.bincount(c_fit[itr], weights=y_fit[itr], minlength=n_u).astype(np.float64)
            enc = (sm + smooth * gmean) / (cnt + smooth)
            oof_in[iva] = enc[c_fit[iva]].astype(np.float32)
        te_tr[:, j] = oof_in

        cnt_f = np.bincount(c_fit, minlength=n_u).astype(np.float64)
        sm_f = np.bincount(c_fit, weights=y_fit, minlength=n_u).astype(np.float64)
        enc_f = ((sm_f + smooth * gmean) / (cnt_f + smooth)).astype(np.float32)
        te_va[:, j] = enc_f[c_va]
        if te_te is not None:
            te_te[:, j] = enc_f[tc.te]
        names.append(f"{prefix}{name}")

    return te_tr, te_va, te_te, names


def assemble_fold_matrices(
    store: FeatureStore,
    active_blocks: set[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_train: np.ndarray,
    y_orig: np.ndarray | None,
    include_test: bool = True,
    exclude_cols: set[str] | None = None,
    clip_mode: str | None = None,  # None, "p01_999", "iqr"
    include_qt_qbins: bool = True,
    seed: int = 42,
    as_dataframe: bool = False,
) -> tuple:
    """Assemble (X_tr, y_tr_out, X_va, y_va, X_te, col_names, cat_col_names) for one fold.

    Every fold-dependent transform (winsorization, QuantileTransformer, quantile bins,
    nested 1-way/2-way TE) is fit strictly on the fold's training rows (+ orig if B1).
    """
    use_orig = ("B1_orig_aug" in active_blocks) and (y_orig is not None)
    orig_offset = store.n_tr + store.n_te
    te_idx = np.arange(store.n_tr, orig_offset, dtype=np.int32)
    if use_orig:
        fit_idx = np.concatenate([tr_idx, np.arange(orig_offset, orig_offset + store.n_orig, dtype=np.int32)])
        y_fit = np.concatenate([y_train[tr_idx], y_orig])
    else:
        fit_idx = tr_idx
        y_fit = y_train[tr_idx]
    y_va = y_train[va_idx]

    # Effective clip mode (if B2_clean_outliers is active and clip_mode not explicitly forced)
    eff_clip = clip_mode
    if eff_clip is None and "B2_clean_outliers" in active_blocks:
        eff_clip = "p01_999"

    static_cols = store.get_static_col_names(active_blocks, exclude=exclude_cols)
    num_parts_tr: list[np.ndarray] = []
    num_parts_va: list[np.ndarray] = []
    num_parts_te: list[np.ndarray] = []
    col_names: list[str] = []

    if static_cols:
        mat_tr = np.empty((len(fit_idx), len(static_cols)), dtype=np.float32)
        mat_va = np.empty((len(va_idx), len(static_cols)), dtype=np.float32)
        mat_te = np.empty((store.n_te, len(static_cols)), dtype=np.float32) if include_test else None
        clip_set = set(CONT_CLIP_COLS) if eff_clip in ("p01_999", "iqr") else set()

        for j, c in enumerate(static_cols):
            arr = store.get_array(c)
            vtr = arr[fit_idx].copy()
            vva = arr[va_idx].copy()
            vte = arr[te_idx].copy() if mat_te is not None else None
            if c in clip_set:
                if eff_clip == "p01_999":
                    lo, hi = np.quantile(vtr, [0.001, 0.999])
                else:
                    q1, q3 = np.quantile(vtr, [0.25, 0.75])
                    iqr = q3 - q1
                    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                np.clip(vtr, lo, hi, out=vtr)
                np.clip(vva, lo, hi, out=vva)
                if vte is not None:
                    np.clip(vte, lo, hi, out=vte)
            mat_tr[:, j] = vtr
            mat_va[:, j] = vva
            if mat_te is not None and vte is not None:
                mat_te[:, j] = vte

        num_parts_tr.append(mat_tr)
        num_parts_va.append(mat_va)
        if mat_te is not None:
            num_parts_te.append(mat_te)
        col_names.extend(static_cols)

    # Fold-internal QuantileTransformer + quantile bins (part of B3_transforms_bins)
    if "B3_transforms_bins" in active_blocks and include_qt_qbins:
        excl = exclude_cols or set()
        qt_cols_use = [c for c in QT_COLS if f"qt_{c}" not in excl]
        if qt_cols_use:
            q_tr_in = np.column_stack([store.get_array(c)[fit_idx] for c in qt_cols_use])
            q_va_in = np.column_stack([store.get_array(c)[va_idx] for c in qt_cols_use])
            qt = QuantileTransformer(
                n_quantiles=min(1000, len(fit_idx)),
                output_distribution="normal",
                subsample=min(100_000, len(fit_idx)),
                random_state=seed,
            )
            num_parts_tr.append(qt.fit_transform(q_tr_in).astype(np.float32))
            num_parts_va.append(qt.transform(q_va_in).astype(np.float32))
            if include_test:
                q_te_in = np.column_stack([store.get_array(c)[te_idx] for c in qt_cols_use])
                num_parts_te.append(qt.transform(q_te_in).astype(np.float32))
            col_names.extend([f"qt_{c}" for c in qt_cols_use])

        for c in QBIN_COLS:
            arr = store.get_array(c)
            vtr = arr[fit_idx]
            vva = arr[va_idx]
            for q in (20, 50):
                bname = f"qbin{q}_{c}"
                if bname in excl:
                    continue
                edges = np.unique(np.quantile(vtr, np.linspace(0, 1, q + 1)[1:-1]))
                num_parts_tr.append(np.searchsorted(edges, vtr).astype(np.float32)[:, None])
                num_parts_va.append(np.searchsorted(edges, vva).astype(np.float32)[:, None])
                if include_test:
                    num_parts_te.append(np.searchsorted(edges, arr[te_idx]).astype(np.float32)[:, None])
                col_names.append(bname)

    # B7_nested_te_1way
    if "B7_nested_te_1way" in active_blocks:
        t_tr, t_va, t_te, t_names = compute_nested_te(
            tr_idx, va_idx, y_train, store.tok_1way, use_orig, y_orig,
            include_test=include_test, inner_splits=5, seed=seed, prefix="te1_", default_smooth=20.0,
        )
        num_parts_tr.append(t_tr)
        num_parts_va.append(t_va)
        if t_te is not None:
            num_parts_te.append(t_te)
        col_names.extend(t_names)

    # B8_nested_te_2way
    if "B8_nested_te_2way" in active_blocks:
        t_tr, t_va, t_te, t_names = compute_nested_te(
            tr_idx, va_idx, y_train, store.tok_2way, use_orig, y_orig,
            include_test=include_test, inner_splits=5, seed=seed + 100, prefix="te2_", default_smooth=40.0,
        )
        num_parts_tr.append(t_tr)
        num_parts_va.append(t_va)
        if t_te is not None:
            num_parts_te.append(t_te)
        col_names.extend(t_names)

    # Categorical columns (always appended at the end)
    cat_names = list(store.cat_cols)
    if as_dataframe:
        data_tr = {}
        data_va = {}
        data_te = {} if include_test else None
        X_num_tr = np.hstack(num_parts_tr) if len(num_parts_tr) > 1 else num_parts_tr[0]
        X_num_va = np.hstack(num_parts_va) if len(num_parts_va) > 1 else num_parts_va[0]
        X_num_te = (np.hstack(num_parts_te) if len(num_parts_te) > 1 else num_parts_te[0]) if include_test else None
        for j, c in enumerate(col_names):
            data_tr[c] = X_num_tr[:, j]
            data_va[c] = X_num_va[:, j]
            if data_te is not None and X_num_te is not None:
                data_te[c] = X_num_te[:, j]
        for c in cat_names:
            codes, cats = store.cat_codes[c]
            data_tr[c] = pd.Categorical.from_codes(codes[fit_idx], categories=cats)
            data_va[c] = pd.Categorical.from_codes(codes[va_idx], categories=cats)
            if data_te is not None:
                data_te[c] = pd.Categorical.from_codes(codes[te_idx], categories=cats)
        df_tr = pd.DataFrame(data_tr)
        df_va = pd.DataFrame(data_va)
        df_te = pd.DataFrame(data_te) if data_te is not None else None
        return df_tr, y_fit, df_va, y_va, df_te, col_names + cat_names, cat_names
    else:
        cat_tr = np.column_stack([store.cat_codes[c][0][fit_idx].astype(np.float32) for c in cat_names])
        cat_va = np.column_stack([store.cat_codes[c][0][va_idx].astype(np.float32) for c in cat_names])
        num_parts_tr.append(cat_tr)
        num_parts_va.append(cat_va)
        if include_test:
            cat_te = np.column_stack([store.cat_codes[c][0][te_idx].astype(np.float32) for c in cat_names])
            num_parts_te.append(cat_te)
        X_tr = np.hstack(num_parts_tr)
        X_va = np.hstack(num_parts_va)
        X_te = np.hstack(num_parts_te) if include_test else None
        all_names = col_names + cat_names
        return X_tr, y_fit, X_va, y_va, X_te, all_names, cat_names


def measure_outlier_clip_fractions(
    store: FeatureStore,
    tr_idx: np.ndarray,
    mode: str,
) -> dict[str, float]:
    """Return fraction of rows clipped per continuous column under mode ('p01_999' or 'iqr')."""
    out: dict[str, float] = {}
    for c in CONT_CLIP_COLS:
        v = store.get_array(c)[tr_idx]
        if mode == "p01_999":
            lo, hi = np.quantile(v, [0.001, 0.999])
        else:
            q1, q3 = np.quantile(v, [0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        frac = float(np.mean((v < lo) | (v > hi)))
        out[c] = round(frac, 6)
    return out
