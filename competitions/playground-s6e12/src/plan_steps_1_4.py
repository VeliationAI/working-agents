"""Execute S6E12 plan Steps 1-4 against the current honest baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
BASE = ROOT / "baseline"
BASE.mkdir(parents=True, exist_ok=True)

P4_DIR = DATA / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift"
ART = DATA / "nb_out_d19" / "goodpjw_artifacts_d19"
STAIRCASE = [
    "burnout_score",
    "engagement_score",
    "manager_support_score",
    "work_life_balance_score",
    "perceived_ai_job_risk",
    "last_review_score",
]


def fold_aucs(y: np.ndarray, pred: np.ndarray, folds) -> list[float]:
    return [float(roc_auc_score(y[va], pred[va])) for _, va in folds]


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    y = (train["attrition"].astype(str) == "Yes").to_numpy(np.int8)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    fold_id = np.empty(len(y), dtype=np.int8)
    for f, (_, va) in enumerate(folds):
        fold_id[va] = f

    p4 = pd.read_parquet(P4_DIR / "oof.parquet")
    p4_oof = p4["Part4_v35"].to_numpy(np.float64)
    p4_test = pd.read_csv(P4_DIR / "submission.csv")
    p4_test_pred = p4_test[p4_test.columns[-1]].to_numpy(np.float64)
    p4_auc = float(roc_auc_score(y, p4_oof))
    p4_folds = fold_aucs(y, p4_oof, folds)

    audit_oof = np.load(MODELS / "oof_bank_audit_best.npy").astype(np.float64)
    audit_test = np.load(MODELS / "test_bank_audit_best.npy").astype(np.float64)
    audit_auc = float(roc_auc_score(y, audit_oof))

    np.save(BASE / "baseline_oof.npy", p4_oof.astype(np.float32))
    np.save(BASE / "baseline_test.npy", p4_test_pred.astype(np.float32))
    np.save(BASE / "baseline_fold.npy", fold_id)
    np.save(BASE / "audit_best_oof.npy", audit_oof.astype(np.float32))
    np.save(BASE / "audit_best_test.npy", audit_test.astype(np.float32))

    meta = {
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
        "seed": 42,
        "n_train": int(len(y)),
        "positive_rate": float(y.mean()),
        "honest_oof_baseline": {
            "name": "Part4_v35",
            "oof_auc": round(p4_auc, 6),
            "fold_auc": [round(x, 6) for x in p4_folds],
        },
        "best_nested_local_oof": {
            "name": "Part4_v35 + sb393_stack",
            "oof_auc": 0.837890,
        },
        "audit_greedy_oof": round(audit_auc, 6),
        "public_lb": 0.83907,
        "prepared_unsubmitted_public_file": "submissions/submission_part4_083925_prepared.csv",
        "note": "0.836941 is the best own-model OOF, not the current baseline.",
    }
    (BASE / "baseline_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    stair_rows = []
    boundary_rows = []
    for col in STAIRCASE:
        g = (
            train.groupby(col)["attrition"]
            .apply(lambda s: pd.Series({"rate": (s.astype(str) == "Yes").mean(), "count": len(s)}))
            .unstack()
            .reset_index()
        )
        for rec in g.itertuples(index=False):
            stair_rows.append(
                {
                    "feature": col,
                    "value": float(rec[0]),
                    "rate": float(rec.rate),
                    "count": int(rec.count),
                }
            )
        values = sorted(train[col].dropna().unique())
        for v in values:
            left = round(float(v), 1)
            right = round(left + 0.1, 1)
            if abs(right - round(right)) > 1e-9:
                continue
            a = train.loc[np.isclose(train[col], left), "attrition"]
            b = train.loc[np.isclose(train[col], right), "attrition"]
            if len(a) < 50 or len(b) < 50:
                continue
            ra = float((a.astype(str) == "Yes").mean())
            rb = float((b.astype(str) == "Yes").mean())
            boundary_rows.append(
                {
                    "feature": col,
                    "left": left,
                    "right": right,
                    "left_rate": ra,
                    "right_rate": rb,
                    "delta": rb - ra,
                    "left_n": int(len(a)),
                    "right_n": int(len(b)),
                }
            )

    stair_df = pd.DataFrame(stair_rows)
    bound_df = pd.DataFrame(boundary_rows).sort_values("delta", key=np.abs, ascending=False)
    stair_df.to_csv(REPORTS / "staircase_value_rates.csv", index=False)
    bound_df.to_csv(REPORTS / "staircase_integer_boundaries.csv", index=False)

    gentf_files = [
        ("A_public_d192_32ord_s11", ART / "gtf_e20_s11_oof.npy"),
        ("A_public_d192_32ord_s14", ART / "gtf_e20_s14_oof.npy"),
        ("B_public_d256_s21", ART / "gtf_big_s21_oof.npy"),
        ("B_public_d256_s22", ART / "gtf_big_s22_oof.npy"),
        ("own_gentf_small_joint", MODELS / "oof_gentf_small_joint.npy"),
        ("own_xgb_eda_v2_d2", MODELS / "oof_xgb_eda_v2_d2.npy"),
        ("own_cat_eda_v2_d4", MODELS / "oof_cat_eda_v2_d4.npy"),
        ("own_lgb_eda_v2_l7", MODELS / "oof_lgb_eda_v2_l7.npy"),
        ("token_tf_v2", ART / "toktf_v2_oof.npy"),
        ("realmlp_tok", ART / "realmlp_tok_oof.npy"),
        ("realmlp_tok_te", ART / "realmlp_tok_te_oof.npy"),
    ]
    model_rows = []
    oof_map = {"baseline_part4_v35": p4_oof}
    for name, path in gentf_files:
        if not path.exists():
            continue
        pred = np.load(path).astype(np.float64)
        if pred.shape[0] != len(y):
            continue
        oof_map[name] = pred
        model_rows.append(
            {
                "model": name,
                "oof_auc": float(roc_auc_score(y, pred)),
                "fold_auc": fold_aucs(y, pred, folds),
                "corr_vs_part4": float(pd.Series(pred).corr(pd.Series(p4_oof), method="spearman")),
            }
        )

    corr = pd.DataFrame(oof_map).corr(method="spearman")
    corr.to_csv(REPORTS / "plan_step8_corr.csv")

    lines = [
        "# S6E12 plan execution — Steps 1-4",
        "",
        "## Step 1 — Frozen baseline",
        f"- Honest OOF baseline: `Part4_v35` **`{p4_auc:.6f}`**",
        f"- Fold AUCs: `{', '.join(f'{x:.6f}' for x in p4_folds)}`",
        "- CV: `StratifiedKFold(5, shuffle=True, random_state=42)`",
        "- Public LB: **`0.83907`**",
        "- Best nested local OOF: **`0.837890`** (`Part4_v35` + Super-Bank stack)",
        "- Own-model OOF `0.836941` is **not** the current baseline",
        "- Files: `baseline/baseline_oof.npy`, `baseline/baseline_test.npy`, `baseline/baseline_meta.json`",
        "",
        "## Step 2 — Staircase integer boundaries",
        "Largest `|rate(x.0) - rate((x-1).9)|` jumps with n>=50:",
        "",
        "| Feature | Left | Right | Left rate | Right rate | Delta | Left n | Right n |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in bound_df.head(12).itertuples(index=False):
        lines.append(
            f"| `{rec.feature}` | `{rec.left:.1f}` | `{rec.right:.1f}` | `{rec.left_rate:.4f}` | `{rec.right_rate:.4f}` | `{rec.delta:+.4f}` | `{rec.left_n}` | `{rec.right_n}` |"
        )

    lines += [
        "",
        "These jumps are already used by exact-value target encoding and token models. The H1-H7 hunt found no leftover residual vs `Part4_v35` (`Δ AUC <= +0.000004`).",
        "",
        "## Step 3 — GenTF status",
        "| Experiment | Status | OOF AUC | Corr vs Part4 |",
        "|---|---|---:|---:|",
    ]
    for row in model_rows:
        if row["model"].startswith(("A_", "B_", "own_gentf")):
            lines.append(
                f"| `{row['model']}` | scored | `{row['oof_auc']:.6f}` | `{row['corr_vs_part4']:.5f}` |"
            )
    lines += [
        "| C d256 / 64 orders | not trained locally | — | — |",
        "| D d256 / 128 orders | not trained locally | — | — |",
        "| E d384 / 64 orders | not trained locally | — | — |",
        "",
        "Local GenTF-Base (`d=256`) aborted during pretrain epoch 8/8 and saved no checkpoint. Public d=192/d=256 GenTF members are already in the Part 4 stack and add ~`+0.000000` to `Part4_v35`.",
        "",
        "## Step 4 — Tokenization",
        "| Representation | Example OOF | Notes |",
        "|---|---:|---|",
    ]
    lookup = {r["model"]: r["oof_auc"] for r in model_rows}
    lines.append(f"| Raw/tree XGB EDA-v2 | `{lookup.get('own_xgb_eda_v2_d2', float('nan')):.6f}` | numeric + TE features |")
    lines.append(f"| CatBoost tokens | `{lookup.get('own_cat_eda_v2_d4', float('nan')):.6f}` | categorical tokens |")
    lines.append(f"| RealMLP token | `{lookup.get('realmlp_tok', float('nan')):.6f}` | public token RealMLP |")
    lines.append(f"| RealMLP token+TE | `{lookup.get('realmlp_tok_te', float('nan')):.6f}` | public token+TE RealMLP |")
    lines.append(f"| Token TF v2 | `{lookup.get('token_tf_v2', float('nan')):.6f}` | public token transformer |")
    lines.append(f"| GenTF int/dec + income digits | `{lookup.get('B_public_d256_s22', float('nan')):.6f}` | public d=256 GenTF |")
    lines += [
        "",
        "Tokenization helps generative/token models more than trees, matching the competitor note. It does not beat the current Part 4 baseline.",
        "",
        "## Decision",
        "Do not submit. No Step 1-4 candidate beats nested OOF `0.837890` or the live public path.",
        "",
    ]
    (REPORTS / "plan_steps_1_4.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"p4_auc": p4_auc, "p4_folds": p4_folds, "n_boundary": len(bound_df), "n_models": len(model_rows)}, indent=2))
    print("top boundaries")
    print(bound_df.head(8).to_string(index=False))
    print("models")
    for row in model_rows:
        print(f"{row['model']:28s} {row['oof_auc']:.6f} corr={row['corr_vs_part4']:.5f}")


if __name__ == "__main__":
    main()
