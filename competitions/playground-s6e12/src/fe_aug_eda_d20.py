"""Residual EDA, feature engineering, and orig_2026 augmentation vs v20_pure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
PLOTS = REPORTS / "fe_aug_eda"
SUBS = ROOT / "submissions"
PLOTS.mkdir(parents=True, exist_ok=True)
SUBS.mkdir(parents=True, exist_ok=True)

AMAN = DATA / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"
SEED = 42
CAT_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]
NUM_COLS = [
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
STAIR = [
    "burnout_score",
    "engagement_score",
    "manager_support_score",
    "work_life_balance_score",
    "perceived_ai_job_risk",
    "last_review_score",
]


def encode_cats(train: pd.DataFrame, test: pd.DataFrame, orig: pd.DataFrame) -> None:
    for col in CAT_COLS:
        levels = pd.Index(
            pd.concat([train[col], test[col], orig[col]], ignore_index=True).astype(str).unique()
        )
        mapping = {v: i for i, v in enumerate(levels)}
        for df in (train, test, orig):
            df[col] = df[col].astype(str).map(mapping).astype(np.int32)


def add_fe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in STAIR:
        val = out[col].astype(np.float32)
        out[f"{col}_int"] = np.floor(val).astype(np.int16)
        out[f"{col}_dec"] = np.round((val - np.floor(val)) * 10).astype(np.int8)
        out[f"{col}_boundary"] = (out[f"{col}_dec"] == 0).astype(np.int8)
        out[f"{col}_pre"] = (out[f"{col}_dec"] == 9).astype(np.int8)
    out["burn_minus_eng"] = out["burnout_score"] - out["engagement_score"]
    out["wlb_minus_burn"] = out["work_life_balance_score"] - out["burnout_score"]
    out["support_plus_wlb"] = out["manager_support_score"] + out["work_life_balance_score"]
    out["income_per_level"] = out["monthly_income"] / out["job_level"].clip(lower=1)
    out["ot_x_burn"] = out["overtime_hours_per_week"] * out["burnout_score"]
    out["tenure_gap"] = out["total_working_years"] - out["years_at_company"]
    out["promo_gap"] = out["years_at_company"] - out["years_since_promotion"]
    out["commute_le_12"] = (out["commute_minutes"] <= 12).astype(np.int8)
    out["promo_gt_tenure"] = (out["years_since_promotion"] > out["years_at_company"]).astype(np.int8)
    out["remote_short_commute"] = (
        (out["work_mode"].astype(str) == "Remote") & (out["commute_minutes"] <= 12)
    ).astype(np.int8)
    out["mi_mod10"] = (out["monthly_income"] % 10).astype(np.int16)
    out["mi_mod100"] = (out["monthly_income"] % 100).astype(np.int16)
    return out


def nested_add(base: np.ndarray, cand: np.ndarray, y: np.ndarray, folds) -> dict:
    oof = np.empty(len(y), dtype=np.float64)
    ws = []
    wins = 0
    grid = np.linspace(0.0, 1.0, 51)
    for tr, va in folds:
        best_w, best_auc = 0.0, -1.0
        for w in grid:
            auc = roc_auc_score(y[tr], (1.0 - w) * base[tr] + w * cand[tr])
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        ws.append(best_w)
        pred = (1.0 - best_w) * base[va] + best_w * cand[va]
        oof[va] = pred
        if roc_auc_score(y[va], pred) > roc_auc_score(y[va], base[va]):
            wins += 1
    return {
        "auc": float(roc_auc_score(y, oof)),
        "mean_w": float(np.mean(ws)),
        "folds_won": wins,
        "oof": oof,
    }


def train_xgb(X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame, folds, orig_X=None, orig_y=None, orig_weight=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(X_test), dtype=np.float64)
    fold_auc = []
    for fold, (tr, va) in enumerate(folds):
        X_tr, y_tr = X.iloc[tr], y[tr]
        w_tr = np.ones(len(tr), dtype=np.float32)
        if orig_X is not None:
            X_tr = pd.concat([X_tr, orig_X], ignore_index=True)
            y_tr = np.concatenate([y_tr, orig_y])
            w_tr = np.concatenate([w_tr, np.full(len(orig_y), orig_weight, dtype=np.float32)])
        model = XGBClassifier(
            n_estimators=1200,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            device="cuda",
            random_state=SEED + fold,
            n_jobs=4,
            early_stopping_rounds=50,
        )
        model.fit(
            X_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=[(X.iloc[va], y[va])],
            verbose=False,
        )
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        pred += model.predict_proba(X_test)[:, 1] / len(folds)
        fold_auc.append(float(roc_auc_score(y[va], oof[va])))
        print(f"  fold {fold} AUC {fold_auc[-1]:.6f} best_iter {model.best_iteration}", flush=True)
    return oof, pred, fold_auc


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    orig = pd.read_csv(DATA / "original_2026" / "employee_attrition_hr_2026.csv")
    y = (train["attrition"].astype(str) == "Yes").to_numpy(np.int8)
    y_orig = (orig["attrition"].astype(str) == "Yes").to_numpy(np.int8)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    v20 = np.load(AMAN / "oof_v20_pure.npy").astype(np.float64)
    v20_auc = float(roc_auc_score(y, v20))
    print(f"v20_pure OOF {v20_auc:.6f}", flush=True)

    iso = IsotonicRegression(out_of_bounds="clip")
    p_iso = np.empty(len(y), dtype=np.float64)
    for tr, va in folds:
        iso.fit(v20[tr], y[tr])
        p_iso[va] = iso.predict(v20[va])
    resid = y - p_iso

    # Residual EDA: which raw features still track leftover error.
    eda_rows = []
    for col in NUM_COLS + CAT_COLS:
        if col in CAT_COLS:
            rates = train.groupby(col)["attrition"].apply(lambda s: (s.astype(str) == "Yes").mean())
            # residual mean by category
            tmp = pd.DataFrame({"k": train[col].astype(str), "r": resid})
            means = tmp.groupby("k")["r"].mean()
            score = float(means.abs().max())
        else:
            score = float(pd.Series(train[col]).corr(pd.Series(resid), method="spearman"))
        eda_rows.append({"feature": col, "resid_signal": score})
    eda = pd.DataFrame(eda_rows).sort_values("resid_signal", key=np.abs, ascending=False)
    eda.to_csv(REPORTS / "fe_aug_residual_signals.csv", index=False)

    # Mid-risk residual by burnout boundary.
    band = (v20 >= np.quantile(v20, 0.50)) & (v20 <= np.quantile(v20, 0.90))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, mask in [("all", np.ones(len(y), dtype=bool)), ("mid 50-90", band)]:
        g = pd.DataFrame({"b": train["burnout_score"], "r": resid})[mask].groupby("b")["r"].mean()
        ax.plot(g.index, g.values, label=label, linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("v20 residual by burnout_score")
    ax.set_xlabel("burnout_score")
    ax.set_ylabel("mean residual (y - p)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "01_v20_residual_burnout.png", dpi=120)
    plt.close(fig)

    raw_cols = NUM_COLS + CAT_COLS
    train_fe = add_fe(train)
    test_fe = add_fe(test)
    orig_fe = add_fe(orig)
    encode_cats(train, test, orig)
    encode_cats(train_fe, test_fe, orig_fe)
    fe_cols = [c for c in train_fe.columns if c not in ("id", "attrition")]

    experiments = []
    configs = [
        ("raw_no_aug", train[raw_cols], test[raw_cols], None, None, 1.0),
        ("raw_orig_w1", train[raw_cols], test[raw_cols], orig[raw_cols], y_orig, 1.0),
        ("raw_orig_w3", train[raw_cols], test[raw_cols], orig[raw_cols], y_orig, 3.0),
        ("fe_orig_w1", train_fe[fe_cols], test_fe[fe_cols], orig_fe[fe_cols], y_orig, 1.0),
        ("fe_orig_w3", train_fe[fe_cols], test_fe[fe_cols], orig_fe[fe_cols], y_orig, 3.0),
    ]
    best = None
    for name, X, Xt, Xo, yo, w in configs:
        print(f"TRAIN {name} cols={X.shape[1]}", flush=True)
        oof, pred, fold_auc = train_xgb(X, y, Xt, folds, Xo, yo, w)
        auc = float(roc_auc_score(y, oof))
        add = nested_add(v20, oof, y, folds)
        rec = {
            "name": name,
            "oof_auc": auc,
            "fold_auc": fold_auc,
            "nested_vs_v20": add["auc"],
            "delta_vs_v20": add["auc"] - v20_auc,
            "mean_w": add["mean_w"],
            "folds_won": add["folds_won"],
        }
        experiments.append(rec)
        np.save(MODELS / f"oof_feaug_{name}.npy", oof.astype(np.float32))
        np.save(MODELS / f"pred_feaug_{name}.npy", pred.astype(np.float32))
        print(json.dumps(rec), flush=True)
        if best is None or rec["nested_vs_v20"] > best["nested_vs_v20"]:
            best = {**rec, "pred": pred, "oof": oof}

    # Plot comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = [e["name"] for e in experiments]
    ax.barh(names, [e["oof_auc"] for e in experiments], color="#1f5a96")
    ax.axvline(v20_auc, color="#b45309", linestyle="--", label=f"v20 {v20_auc:.6f}")
    ax.set_xlabel("OOF AUC")
    ax.set_title("FE and orig_2026 augmentation vs v20_pure")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "02_fe_aug_oof.png", dpi=120)
    plt.close(fig)

    mapped = best["nested_vs_v20"] + 0.00110
    submit_ok = best["delta_vs_v20"] > 0.00003 and best["folds_won"] == 5 and mapped > 0.83925
    lines = [
        "# S6E12 FE, augmentation, and residual EDA (`2026-12-20`)",
        "",
        f"Live public score: **`0.83925`**. Honest OOF anchor: `v20_pure` **`{v20_auc:.6f}`**.",
        f"#1 remains **`0.84203`**. This run does not close that gap by itself.",
        "",
        "## Residual EDA on `v20_pure`",
        "Top leftover signals vs isotonic residuals:",
        "",
        "| Feature | Residual signal |",
        "|---|---:|",
    ]
    for rec in eda.head(10).itertuples(index=False):
        lines.append(f"| `{rec.feature}` | `{rec.resid_signal:+.5f}` |")
    lines += [
        "",
        "Plot: `reports/fe_aug_eda/01_v20_residual_burnout.png`.",
        "",
        "## Feature engineering and orig_2026 augmentation",
        "| Experiment | OOF AUC | Nested vs v20 | Delta | Weight | Folds won |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for e in experiments:
        lines.append(
            f"| `{e['name']}` | `{e['oof_auc']:.6f}` | `{e['nested_vs_v20']:.6f}` | `{e['delta_vs_v20']:+.6f}` | `{e['mean_w']:.3f}` | `{e['folds_won']}/5` |"
        )
    lines += [
        "",
        f"Best nested candidate: `{best['name']}` at `{best['nested_vs_v20']:.6f}`.",
        f"Mapped public estimate: `{mapped:.5f}`.",
        f"Submit gate passed: **`{submit_ok}`**.",
        "",
        "Plot: `reports/fe_aug_eda/02_fe_aug_oof.png`.",
        "",
    ]
    (REPORTS / "fe_aug_eda_d20.md").write_text("\n".join(lines), encoding="utf-8")
    meta = {"v20_auc": v20_auc, "experiments": experiments, "best": best["name"], "submit_ok": submit_ok}
    (MODELS / "meta_fe_aug_eda_d20.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if submit_ok:
        test_ids = pd.read_csv(DATA / "test.csv")["id"]
        pd.DataFrame({"id": test_ids, "attrition": best["pred"]}).to_csv(
            SUBS / "submission_fe_aug_best.csv", index=False
        )
    print("DONE", best["name"], best["nested_vs_v20"], "submit_ok", submit_ok, flush=True)


if __name__ == "__main__":
    main()
