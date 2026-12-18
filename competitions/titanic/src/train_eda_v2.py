"""EDA-driven honest re-modeling (v2) for titanic.

STRICT HONESTY: competition train.csv / test.csv only. No external survival
lists or label lookups.

Key upgrades motivated by reports/eda_summary.md:
1. Fixed FarePerPerson = Fare / TicketGroupSize (differs from Fare / FamilySize
   for 21.7% of passengers due to shared tickets with companions/nannies).
2. Group-based Age imputation (Title x Pclass median) fitted strictly inside
   each training fold.
3. Deotte-style WCG (Woman-Child-Group) GroupId combining sequential-ticket
   families (Surname + Pclass + Ticket[:-1] + Fare + Embarked) + exact-ticket
   companion rescue for singletons. WCG survival features computed strictly
   from training folds only (with LOO inside train fold).
4. Heavily regularized 6-model ensemble (LogReg, SVC-RBF, CatBoost-CPU,
   LightGBM, RandomForest, ExtraTrees) evaluated with:
   - Repeated 10x5-fold StratifiedKFold (50 folds; avoids tiny-dataset noise)
   - StratifiedGroupKFold(5) grouped by Ticket (unseen-group generalization)
   - Exact LOO accuracy for WCG rules & WCG+ML hybrid (directly comparable to
     prior 0.84736 WCG LOO / 0.84848 p23+boyfam).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = ROOT / "submissions"
SEED = 42
THREADS = 1  # single-thread avoids joblib overhead on 891 rows


def extract_title(name: str) -> str:
    try:
        raw = name.split(",")[1].split(".")[0].strip()
    except Exception:
        return "Rare"
    raw = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}.get(raw, raw)
    if raw in {"Mr", "Miss", "Mrs", "Master"}:
        return raw
    if raw in {"Dr", "Rev", "Col", "Major", "Capt"}:
        return "Officer"
    return "Rare"


def ticket_prefix(t: str) -> str:
    parts = str(t).strip().split()
    if len(parts) <= 1:
        return "NONE"
    p = "".join(ch for ch in parts[0].upper() if ch.isalnum())
    return p[:4] if p else "NONE"


def build_base_frame(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    y = train["Survived"].astype(int).to_numpy()
    ids = test["PassengerId"].copy()
    tr = train.drop(columns=["Survived"]).copy()
    te = test.copy()
    tr["_is_train"] = True
    te["_is_train"] = False
    full = pd.concat([tr, te], ignore_index=True)

    full["Title"] = full["Name"].map(extract_title)
    full["Surname"] = full["Name"].str.split(",").str[0].str.strip()
    full["FamilySize"] = (full["SibSp"].fillna(0) + full["Parch"].fillna(0) + 1).astype(int)
    full["IsAlone"] = (full["FamilySize"] == 1).astype(int)

    full["TicketStr"] = full["Ticket"].astype(str).str.strip()
    full["TicketKey"] = full["TicketStr"].str.replace(r"\W", "", regex=True)
    full["TicketPrefix"] = full["TicketStr"].map(ticket_prefix)
    full["TicketPrefix"] = full["TicketPrefix"].where(
        full.groupby("TicketPrefix")["PassengerId"].transform("count") >= 10, "RARE"
    )
    full["TicketGroupSize"] = full.groupby("TicketStr")["PassengerId"].transform("count").astype(int)
    full["GroupSizeMax"] = np.maximum(full["FamilySize"], full["TicketGroupSize"]).astype(int)

    # Unsupervised Fare fill (only 1 missing row in test: Pclass 3, Embarked S, Mr)
    full["FareRaw"] = full["Fare"].fillna(full.groupby(["Pclass", "Embarked"])["Fare"].transform("median"))
    full["FareRaw"] = full["FareRaw"].fillna(full["FareRaw"].median())
    full["FarePerPerson"] = full["FareRaw"] / full["TicketGroupSize"].clip(lower=1)
    full["LogFarePerPerson"] = np.log1p(full["FarePerPerson"].clip(lower=0))
    full["LogFare"] = np.log1p(full["FareRaw"].clip(lower=0))

    full["HasCabin"] = full["Cabin"].notna().astype(int)
    deck = full["Cabin"].fillna("M").astype(str).str[0].replace({"n": "M", "N": "M"})
    full["DeckGroup"] = deck.map({"A": "ABC", "B": "ABC", "C": "ABC", "T": "ABC", "D": "DE", "E": "DE", "F": "FG", "G": "FG"}).fillna("M")

    full["IsWoman"] = (full["Sex"] == "female").astype(int)
    full["IsBoy"] = (full["Title"] == "Master").astype(int)
    full["IsWomanChild"] = ((full["IsWoman"] == 1) | (full["IsBoy"] == 1)).astype(int)
    full["SexPclass"] = full["Sex"].astype(str) + "_" + full["Pclass"].astype(str)

    # Deotte-style GroupId (unsupervised): Surname + Pclass + Ticket[:-1] + Fare + Embarked
    t_chop = full["TicketStr"].str[:-1]
    emb_key = full["Embarked"].fillna("S").astype(str)
    fare_key = full["FareRaw"].round(4).astype(str)
    gid = full["Surname"] + "_" + full["Pclass"].astype(str) + "_" + t_chop + "_" + fare_key + "_" + emb_key
    gid_cnt = gid.groupby(gid).transform("count")

    # Rescue singletons sharing an exact Ticket with a multi-person ticket (nannies/friends)
    t_gid_map = (
        pd.DataFrame({"t": full["TicketStr"], "g": gid, "c": gid_cnt})
        .sort_values("c", ascending=False)
        .drop_duplicates("t")
        .set_index("t")["g"]
    )
    singleton = gid_cnt == 1
    full["GroupId"] = np.where(singleton & (full["TicketGroupSize"] >= 2), full["TicketStr"].map(t_gid_map), gid)
    full["GroupIdSize"] = full.groupby("GroupId")["PassengerId"].transform("count").astype(int)
    full["WCG_Size"] = full.groupby("GroupId")["IsWomanChild"].transform("sum").astype(int)
    # Mark singleton GroupIds uniquely
    full.loc[full["GroupIdSize"] == 1, "GroupId"] = "SINGLE_" + full.loc[full["GroupIdSize"] == 1, "PassengerId"].astype(str)

    # Also cabin-sharing rescue for singletons (exact same Cabin string, non-null)
    has_cab = full["Cabin"].notna()
    cab_cnt = full.loc[has_cab].groupby("Cabin")["PassengerId"].transform("count")
    cab_multi_map = (
        full.loc[has_cab]
        .assign(cc=cab_cnt)
        .query("cc >= 2")
        .sort_values("GroupIdSize", ascending=False)
        .drop_duplicates("Cabin")
        .set_index("Cabin")["GroupId"]
    )
    still_single = full["GroupId"].str.startswith("SINGLE_") & has_cab & full["Cabin"].isin(cab_multi_map.index)
    full.loc[still_single, "GroupId"] = full.loc[still_single, "Cabin"].map(cab_multi_map)
    full["GroupIdSize"] = full.groupby("GroupId")["PassengerId"].transform("count").astype(int)
    full["WCG_Size"] = full.groupby("GroupId")["IsWomanChild"].transform("sum").astype(int)

    # Ticket-only GroupId for comparison
    full["TicketGroupId"] = full["TicketStr"]
    return full, y, ids


def compute_fold_wcg_features(
    full: pd.DataFrame,
    y_train_all: np.ndarray,
    tr_idx: np.ndarray,
    target_idx: np.ndarray,
    *,
    is_same_train: bool,
) -> pd.DataFrame:
    """Compute strictly leak-free WCG group survival stats from tr_idx only.

    When is_same_train=True, uses leave-one-out so a passenger never sees their own label.
    """
    n_tr_all = len(y_train_all)
    tr_gids = full["GroupId"].to_numpy()[tr_idx]
    tr_wc = full["IsWomanChild"].to_numpy()[tr_idx]
    tr_y = y_train_all[tr_idx]

    wc_mask = tr_wc == 1
    df_wc = pd.DataFrame({"g": tr_gids[wc_mask], "y": tr_y[wc_mask]})
    agg = df_wc.groupby("g")["y"].agg(["count", "sum"]) if len(df_wc) else pd.DataFrame(columns=["count", "sum"])
    cnt_map = agg["count"].to_dict() if len(agg) else {}
    sum_map = agg["sum"].to_dict() if len(agg) else {}

    tg = full["GroupId"].to_numpy()[target_idx]
    twc = full["IsWomanChild"].to_numpy()[target_idx]

    out_cnt = np.zeros(len(target_idx), dtype=np.float32)
    out_surv = np.full(len(target_idx), 0.5, dtype=np.float32)  # neutral prior when unknown
    out_live = np.zeros(len(target_idx), dtype=np.float32)
    out_die = np.zeros(len(target_idx), dtype=np.float32)

    for i, (g, is_wc, orig_pos) in enumerate(zip(tg, twc, target_idx)):
        c = float(cnt_map.get(g, 0.0))
        s = float(sum_map.get(g, 0.0))
        if is_same_train and is_wc == 1 and orig_pos < n_tr_all:
            c -= 1.0
            s -= float(y_train_all[orig_pos])
        if c >= 1.0:
            r = s / c
            out_cnt[i] = c
            out_surv[i] = r
            if r >= 1.0 - 1e-9:
                out_live[i] = 1.0
            elif r <= 1e-9:
                out_die[i] = 1.0

    # Smoothed WCG survival (prior 0.72 = WC survival rate)
    prior_wc = float(tr_y[wc_mask].mean()) if wc_mask.any() else 0.72
    out_smooth = (out_cnt * out_surv + 1.0 * prior_wc) / (out_cnt + 1.0)
    return pd.DataFrame(
        {
            "GrpWCKnownCnt": out_cnt,
            "GrpWCSurv": out_surv,
            "GrpWCSmooth": out_smooth,
            "GrpWCHomogLive": out_live,
            "GrpWCHomogDie": out_die,
        }
    )


def impute_age_embarked_fold(full: pd.DataFrame, tr_idx: np.ndarray, target_idx: np.ndarray) -> pd.DataFrame:
    tr_sub = full.iloc[tr_idx]
    med_tp = tr_sub.groupby(["Title", "Pclass"])["Age"].median()
    med_t = tr_sub.groupby("Title")["Age"].median()
    med_g = float(tr_sub["Age"].median())
    emb_mode = str(tr_sub["Embarked"].mode().iloc[0])

    tgt = full.iloc[target_idx]
    age = tgt["Age"].to_numpy(dtype=float).copy()
    titles = tgt["Title"].to_numpy()
    pcls = tgt["Pclass"].to_numpy()
    for i in range(len(age)):
        if np.isnan(age[i]):
            v = med_tp.get((titles[i], pcls[i]), np.nan)
            if np.isnan(v):
                v = med_t.get(titles[i], med_g)
            age[i] = float(v) if not np.isnan(v) else med_g
    emb = tgt["Embarked"].fillna(emb_mode).astype(str).to_numpy()
    return pd.DataFrame(
        {
            "AgeImp": age.astype(np.float32),
            "IsChild": (age < 15.0).astype(np.float32),
            "IsInfant": (age < 5.0).astype(np.float32),
            "AgeMissing": tgt["Age"].isna().astype(np.float32).to_numpy(),
            "EmbarkedImp": emb,
        }
    )


NUM_BASE = [
    "Pclass",
    "SibSp",
    "Parch",
    "FamilySize",
    "IsAlone",
    "TicketGroupSize",
    "GroupSizeMax",
    "WCG_Size",
    "FarePerPerson",
    "LogFarePerPerson",
    "HasCabin",
    "IsWoman",
    "IsBoy",
    "IsWomanChild",
]
CAT_BASE = ["Title", "SexPclass", "DeckGroup", "TicketPrefix"]


def make_design_matrix(
    full: pd.DataFrame,
    y_all: np.ndarray,
    tr_idx: np.ndarray,
    target_idx: np.ndarray,
    *,
    is_same_train: bool,
    include_wcg: bool = True,
) -> pd.DataFrame:
    base = full.iloc[target_idx][NUM_BASE + CAT_BASE].reset_index(drop=True)
    ae = impute_age_embarked_fold(full, tr_idx, target_idx)
    parts = [base, ae]
    if include_wcg:
        wcg = compute_fold_wcg_features(full, y_all, tr_idx, target_idx, is_same_train=is_same_train)
        parts.append(wcg)
    df = pd.concat(parts, axis=1)
    # Group size category interactions
    df["LargeFam3"] = ((df["Pclass"] == 3) & (df["GroupSizeMax"] >= 5)).astype(np.float32)
    df["WomanNoGrpLive"] = (df["IsWoman"] == 1).astype(np.float32) * (1.0 - df.get("GrpWCHomogLive", 0.0))
    return df


def wcg_rule_predict(full: pd.DataFrame, wcg_df: pd.DataFrame, target_idx: np.ndarray) -> np.ndarray:
    """Clean Deotte-style WCG rule:
    - Adult males die (0)
    - Women & boys live (1) by default
    - Large 3rd-class WC groups (>=5) die (0) unless homogeneous live group
    - Homogeneous train WC group overrides (all 0 -> 0, all 1 -> 1)
    """
    sub = full.iloc[target_idx]
    wc = sub["IsWomanChild"].to_numpy() == 1
    p3 = sub["Pclass"].to_numpy() == 3
    gs = sub["GroupSizeMax"].to_numpy()
    live = wcg_df["GrpWCHomogLive"].to_numpy() == 1.0
    die = wcg_df["GrpWCHomogDie"].to_numpy() == 1.0

    pred = np.zeros(len(target_idx), dtype=int)
    pred[wc] = 1
    pred[wc & p3 & (gs >= 5)] = 0
    pred[wc & live] = 1
    pred[wc & die] = 0
    return pred


def fit_predict_models(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, X_te: pd.DataFrame | None, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    cat_cols = CAT_BASE + ["EmbarkedImp"]
    num_cols = [c for c in X_tr.columns if c not in cat_cols]

    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    Z_tr = pre.fit_transform(X_tr)
    Z_va = pre.transform(X_va)
    Z_te = pre.transform(X_te) if X_te is not None else None

    models = {
        "logreg": LogisticRegression(C=0.25, max_iter=500, random_state=seed),
        "svc": SVC(C=0.9, kernel="rbf", gamma="scale", probability=True, random_state=seed),
        "rf": RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=4, max_features="sqrt", random_state=seed, n_jobs=1),
        "et": ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=4, max_features="sqrt", random_state=seed, n_jobs=1),
        "lgb": LGBMClassifier(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        ),
        "cat": CatBoostClassifier(
            iterations=200,
            learning_rate=0.04,
            depth=4,
            l2_leaf_reg=8.0,
            random_strength=1.5,
            random_seed=seed,
            verbose=False,
            thread_count=1,
            task_type="CPU",
            allow_writing_files=False,
        ),
    }

    va_out, te_out = {}, ({} if Z_te is not None else None)
    for name, clf in models.items():
        clf.fit(Z_tr, y_tr)
        va_out[name] = clf.predict_proba(Z_va)[:, 1]
        if te_out is not None and Z_te is not None:
            te_out[name] = clf.predict_proba(Z_te)[:, 1]
    return va_out, te_out


def main() -> None:
    t0 = time.time()
    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    full, y, ids = build_base_frame(train, test)
    n_tr, n_te = len(train), len(test)
    tr_all = np.arange(n_tr)
    te_all = np.arange(n_tr, n_tr + n_te)
    print(f"Loaded train={n_tr} test={n_te} unique_GroupIds={full['GroupId'].nunique()}", flush=True)

    # 1. Exact LOO WCG rule accuracy (for direct comparison to prior 0.84736)
    wcg_loo_df = compute_fold_wcg_features(full, y, tr_all, tr_all, is_same_train=True)
    wcg_loo_pred = wcg_rule_predict(full, wcg_loo_df, tr_all)
    wcg_loo_acc = float(accuracy_score(y, wcg_loo_pred))
    gender_acc = float(accuracy_score(y, (train["Sex"] == "female").astype(int)))
    print(f"Gender baseline acc: {gender_acc:.5f}", flush=True)
    print(f"WCG-v2 exact LOO acc: {wcg_loo_acc:.5f} (prior v3 WCG LOO: 0.84736)", flush=True)

    # 2. Repeated 10x5-fold StratifiedKFold (50 folds)
    print("\n--- Repeated 10x5-fold StratifiedKFold ---", flush=True)
    n_rep, n_spl = 10, 5
    rskf = RepeatedStratifiedKFold(n_splits=n_spl, n_repeats=n_rep, random_state=SEED)
    m_names = ["logreg", "svc", "rf", "et", "lgb", "cat"]
    oof_ml_wcg = {m: np.zeros(n_tr, dtype=np.float64) for m in m_names}
    pred_ml_wcg = {m: np.zeros(n_te, dtype=np.float64) for m in m_names}
    oof_ml_nowcg = np.zeros(n_tr, dtype=np.float64)
    pred_ml_nowcg = np.zeros(n_te, dtype=np.float64)
    oof_wcg_rule_acc = []

    for f_idx, (ti, vi) in enumerate(rskf.split(tr_all, y)):
        Xtr = make_design_matrix(full, y, ti, ti, is_same_train=True, include_wcg=True)
        Xva = make_design_matrix(full, y, ti, vi, is_same_train=False, include_wcg=True)
        Xte = make_design_matrix(full, y, ti, te_all, is_same_train=False, include_wcg=True)

        wva = compute_fold_wcg_features(full, y, ti, vi, is_same_train=False)
        oof_wcg_rule_acc.append(accuracy_score(y[vi], wcg_rule_predict(full, wva, vi)))

        va_p, te_p = fit_predict_models(Xtr, y[ti], Xva, Xte, seed=SEED + f_idx)
        for m in m_names:
            oof_ml_wcg[m][vi] += va_p[m] / n_rep
            pred_ml_wcg[m] += te_p[m] / (n_rep * n_spl)

        # Also a clean no-WCG ML model for hybrid arbitration (prevents double-counting WCG)
        Xtr_n = make_design_matrix(full, y, ti, ti, is_same_train=True, include_wcg=False)
        Xva_n = make_design_matrix(full, y, ti, vi, is_same_train=False, include_wcg=False)
        Xte_n = make_design_matrix(full, y, ti, te_all, is_same_train=False, include_wcg=False)
        van, ten = fit_predict_models(Xtr_n, y[ti], Xva_n, Xte_n, seed=SEED + 1000 + f_idx)
        oof_ml_nowcg[vi] += np.mean([van[m] for m in m_names], axis=0) / n_rep
        pred_ml_nowcg += np.mean([ten[m] for m in m_names], axis=0) / (n_rep * n_spl)

    met_rskf = {}
    for m in m_names:
        acc = float(accuracy_score(y, (oof_ml_wcg[m] >= 0.5).astype(int)))
        ll = float(log_loss(y, np.clip(oof_ml_wcg[m], 1e-6, 1 - 1e-6)))
        auc = float(roc_auc_score(y, oof_ml_wcg[m]))
        met_rskf[m] = {"acc": acc, "logloss": ll, "auc": auc}
        print(f"[10x5 RSKF] {m:7s} acc@0.5={acc:.5f} AUC={auc:.5f} LL={ll:.5f}", flush=True)

    ens_oof = np.mean([oof_ml_wcg[m] for m in m_names], axis=0)
    ens_pred = np.mean([pred_ml_wcg[m] for m in m_names], axis=0)
    ens_acc = float(accuracy_score(y, (ens_oof >= 0.5).astype(int)))
    ens_ll = float(log_loss(y, np.clip(ens_oof, 1e-6, 1 - 1e-6)))
    ens_auc = float(roc_auc_score(y, ens_oof))
    print(f"[10x5 RSKF] ENS_EQ  acc@0.5={ens_acc:.5f} AUC={ens_auc:.5f} LL={ens_ll:.5f}", flush=True)

    # Soft-regularized equal blend of LogReg + SVC + RF + CatBoost (historically most stable on Titanic)
    ens4_oof = 0.25 * (oof_ml_wcg["logreg"] + oof_ml_wcg["svc"] + oof_ml_wcg["rf"] + oof_ml_wcg["cat"])
    ens4_pred = 0.25 * (pred_ml_wcg["logreg"] + pred_ml_wcg["svc"] + pred_ml_wcg["rf"] + pred_ml_wcg["cat"])
    ens4_acc = float(accuracy_score(y, (ens4_oof >= 0.5).astype(int)))
    ens4_ll = float(log_loss(y, np.clip(ens4_oof, 1e-6, 1 - 1e-6)))
    print(f"[10x5 RSKF] ENS4_EQ acc@0.5={ens4_acc:.5f} LL={ens4_ll:.5f}", flush=True)

    nowcg_acc = float(accuracy_score(y, (oof_ml_nowcg >= 0.5).astype(int)))
    nowcg_ll = float(log_loss(y, np.clip(oof_ml_nowcg, 1e-6, 1 - 1e-6)))
    print(f"[10x5 RSKF] NOWCG_6 acc@0.5={nowcg_acc:.5f} LL={nowcg_ll:.5f}", flush=True)
    print(f"[10x5 RSKF] WCG_RULE mean fold acc={np.mean(oof_wcg_rule_acc):.5f}", flush=True)

    # 3. StratifiedGroupKFold(5) grouped by Ticket (unseen-ticket generalization)
    print("\n--- StratifiedGroupKFold(5, grouped by Ticket) ---", flush=True)
    sgkf = StratifiedGroupKFold(n_splits=5)
    t_groups = full["TicketStr"].to_numpy()[:n_tr]
    oof_sg = {m: np.zeros(n_tr, dtype=np.float64) for m in m_names}
    for f_idx, (ti, vi) in enumerate(sgkf.split(tr_all, y, groups=t_groups)):
        Xtr = make_design_matrix(full, y, ti, ti, is_same_train=True, include_wcg=True)
        Xva = make_design_matrix(full, y, ti, vi, is_same_train=False, include_wcg=True)
        va_p, _ = fit_predict_models(Xtr, y[ti], Xva, None, seed=SEED + 500 + f_idx)
        for m in m_names:
            oof_sg[m][vi] = va_p[m]
    sg_ens = np.mean([oof_sg[m] for m in m_names], axis=0)
    sg_acc = float(accuracy_score(y, (sg_ens >= 0.5).astype(int)))
    sg_ll = float(log_loss(y, np.clip(sg_ens, 1e-6, 1 - 1e-6)))
    sg_auc = float(roc_auc_score(y, sg_ens))
    print(f"[SGKF-5]    ENS_EQ  acc@0.5={sg_acc:.5f} AUC={sg_auc:.5f} LL={sg_ll:.5f}", flush=True)

    # 4. Honest WCG + ML Hybrid (evaluated on exact LOO WCG + 10x5 OOF ML probs)
    wcg_te_df = compute_fold_wcg_features(full, y, tr_all, te_all, is_same_train=False)
    wcg_te_pred = wcg_rule_predict(full, wcg_te_df, te_all)

    def apply_hybrid(
        idx: np.ndarray,
        wcg_base: np.ndarray,
        wcg_feat: pd.DataFrame,
        ml_prob: np.ndarray,
        *,
        kill_thr: float = 0.50,
        rescue_boy_thr: float = 0.65,
    ) -> np.ndarray:
        sub = full.iloc[idx]
        p = wcg_base.copy()
        woman = sub["IsWoman"].to_numpy() == 1
        boy = sub["IsBoy"].to_numpy() == 1
        p3 = sub["Pclass"].to_numpy() == 3
        p23 = sub["Pclass"].to_numpy() >= 2
        homog = (wcg_feat["GrpWCHomogLive"].to_numpy() == 1.0) | (wcg_feat["GrpWCHomogDie"].to_numpy() == 1.0)

        # Uncertain Pclass 2-3 women (no homogeneous train WC evidence): kill if ML < kill_thr
        unc_w = woman & p23 & (~homog)
        killed_w = unc_w & (ml_prob < kill_thr)
        p[killed_w] = 0
        # Also kill uncertain Pclass 3 boys in families where ML killed the women, or very low ML prob
        killed_gids = set(sub["GroupId"].to_numpy()[killed_w])
        unc_b3 = boy & p3 & (~homog)
        p[unc_b3 & (sub["GroupId"].isin(killed_gids).to_numpy() | (ml_prob < kill_thr - 0.05))] = 0
        # Rescue Pclass 3 boys in large families if ML is strongly confident
        p[unc_b3 & (ml_prob >= rescue_boy_thr)] = 1
        return p

    print("\n--- WCG + ML Hybrid sweep (fixed conservative thresholds) ---", flush=True)
    best_hyb = (-1.0, 0.50, None, None)
    for thr in [0.45, 0.48, 0.50, 0.52, 0.55]:
        h_tr = apply_hybrid(tr_all, wcg_loo_pred, wcg_loo_df, oof_ml_nowcg, kill_thr=thr)
        h_te = apply_hybrid(te_all, wcg_te_pred, wcg_te_df, pred_ml_nowcg, kill_thr=thr)
        acc = float(accuracy_score(y, h_tr))
        print(f"  hybrid(nowcg_ens, kill_thr={thr:.2f}) LOO_acc={acc:.5f} test_pos={h_te.mean():.4f}", flush=True)
        if acc > best_hyb[0]:
            best_hyb = (acc, thr, h_tr, h_te)

    # Also test hybrid with WCG-aware ensemble (ens_oof)
    best_hyb_w = (-1.0, 0.50, None, None)
    for thr in [0.45, 0.48, 0.50, 0.52, 0.55]:
        h_tr = apply_hybrid(tr_all, wcg_loo_pred, wcg_loo_df, ens_oof, kill_thr=thr)
        h_te = apply_hybrid(te_all, wcg_te_pred, wcg_te_df, ens_pred, kill_thr=thr)
        acc = float(accuracy_score(y, h_tr))
        print(f"  hybrid(wcg_ens,   kill_thr={thr:.2f}) LOO_acc={acc:.5f} test_pos={h_te.mean():.4f}", flush=True)
        if acc > best_hyb_w[0]:
            best_hyb_w = (acc, thr, h_tr, h_te)

    # Pick overall best honest candidate (compare pure ENS_EQ, ENS4_EQ, WCG_LOO, hybrid_nowcg, hybrid_wcg)
    cands = [
        ("ens6_eq", ens_acc, (ens_pred >= 0.5).astype(int)),
        ("ens4_eq", ens4_acc, (ens4_pred >= 0.5).astype(int)),
        ("wcg_v2_rule", wcg_loo_acc, wcg_te_pred),
        (f"hybrid_nowcg_t{best_hyb[1]:.2f}", best_hyb[0], best_hyb[3]),
        (f"hybrid_wcg_t{best_hyb_w[1]:.2f}", best_hyb_w[0], best_hyb_w[3]),
    ]
    chosen_name, chosen_acc, chosen_pred = max(cands, key=lambda c: c[1])
    print(f"\n--> CHOSEN: {chosen_name} local_acc={chosen_acc:.5f} test_pos={chosen_pred.mean():.4f}", flush=True)

    # Save submission_eda_v2.csv & verify
    sub_path = OUT / "submission_eda_v2.csv"
    sub = pd.DataFrame({"PassengerId": ids, "Survived": chosen_pred.astype(int)})
    sub.to_csv(sub_path, index=False)

    samp = pd.read_csv(DATA / "gender_submission.csv")
    assert len(sub) == len(samp)
    assert list(sub.columns) == list(samp.columns)
    assert (sub["PassengerId"].to_numpy() == samp["PassengerId"].to_numpy()).all()
    assert sub.isna().sum().sum() == 0
    assert set(sub["Survived"].unique()).issubset({0, 1})

    diff_best = None
    prior_p = OUT / "submission_p23_boyfam.csv"
    if prior_p.exists():
        ps = pd.read_csv(prior_p)
        diff_best = int((sub["Survived"].to_numpy() != ps["Survived"].to_numpy()).sum())
        print(f"Submission diff vs submission_p23_boyfam.csv: {diff_best}/{len(sub)} ({100*diff_best/len(sub):.2f}%)", flush=True)

    np.save(MODELS / "oof_eda_v2_ens6.npy", ens_oof)
    np.save(MODELS / "pred_eda_v2_ens6.npy", ens_pred)

    meta = {
        "gender_baseline_acc": gender_acc,
        "wcg_v2_loo_acc": wcg_loo_acc,
        "wcg_v2_rskf_mean_acc": float(np.mean(oof_wcg_rule_acc)),
        "rskf_10x5_models": met_rskf,
        "rskf_10x5_ens6": {"acc": ens_acc, "logloss": ens_ll, "auc": ens_auc},
        "rskf_10x5_ens4": {"acc": ens4_acc, "logloss": ens4_ll},
        "rskf_10x5_nowcg6": {"acc": nowcg_acc, "logloss": nowcg_ll},
        "sgkf_5_ens6": {"acc": sg_acc, "logloss": sg_ll, "auc": sg_auc},
        "hybrid_nowcg_best": {"thr": best_hyb[1], "loo_acc": best_hyb[0]},
        "hybrid_wcg_best": {"thr": best_hyb_w[1], "loo_acc": best_hyb_w[0]},
        "chosen": {
            "name": chosen_name,
            "local_acc": chosen_acc,
            "test_pos_rate": float(chosen_pred.mean()),
            "diff_vs_p23_boyfam": diff_best,
            "submission": str(sub_path),
        },
        "prior_refs": {
            "wcg_v3_loo": 0.84736,
            "p23_boyfam_loo": 0.84848,
            "v3_ens_oof": 0.85297,
            "best_public_lb": 0.81339,
        },
        "elapsed_s": float(time.time() - t0),
    }
    (MODELS / "meta_eda_v2.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s. Saved {sub_path}", flush=True)


if __name__ == "__main__":
    main()
