"""Build the Kaggle notebook + kernel-metadata.json."""

from __future__ import annotations

import json
from pathlib import Path

nb_dir = Path(__file__).resolve().parent
cells: list[dict] = []


def md(src: str) -> None:
    lines = src.strip("\n").split("\n")
    cells.append(
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1] + "\n"] if lines else []),
        }
    )


def code(src: str) -> None:
    lines = src.strip("\n").split("\n")
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "outputs": [],
            "execution_count": None,
            "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1] + "\n"] if lines else []),
        }
    )


md(
    """
# S6E12 Employee Attrition — Shallow GBDT + Public Stack Playbook

Competition: [Predicting Employee Attrition](https://www.kaggle.com/competitions/playground-series-s6e12) (ROC AUC).

**Honest score context (as of mid-Dec 2026)**
- Public top-10 ≈ **0.83914**; public #1 ≈ **0.8416** (moving target)
- Our best public so far: **0.83900** (part4-family + FO rank consensus)
- Strong single shallow LightGBM ≈ **0.836–0.837** OOF; Super-Bank stack ≈ **0.8377** OOF / **0.8388** LB
- Large public OOF / Part-4 style bags are what push toward the top-10 bar

**What this notebook does**
1. Light EDA
2. Leakage-safe prep (drop `id`)
3. **Shallow LightGBM** (few leaves, low LR — day-1 winning style)
4. Optional **public Super-Bank / stack133** blend if those datasets are attached
5. Writes `submission.csv`

**What this notebook avoids**
- Heavy hand-crafted FE (hurt day-1 CV)
- Deep trees / high learning rates
- Claiming 0.90+ — that ceiling does not exist here

If this helps, an **upvote** is appreciated.
"""
)

md("## 1. Setup")

code(
    """
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier, early_stopping, log_evaluation

RANDOM_STATE = 42
N_SPLITS = 5
# True = ~2 min dry-run on 80k rows; False = full train
SAMPLE_MODE = False
SAMPLE_N = 80_000

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

def find_csv(name: str) -> Path:
    cands = [
        Path(f"/kaggle/input/playground-series-s6e12/{name}"),
        Path(f"/kaggle/input/competitions/playground-series-s6e12/{name}"),
        Path(f"../data/{name}"),
        Path(f"data/{name}"),
    ]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(name)

train = pd.read_csv(find_csv("train.csv"))
test = pd.read_csv(find_csv("test.csv"))
print("train", train.shape, "| test", test.shape)
print(train["attrition"].value_counts(normalize=True).round(4))
train.head()
"""
)

md("## 2. Quick EDA")

code(
    """
y_full = (train["attrition"].astype(str) == "Yes").astype(int)
num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id"]

corr = (
    train[num_cols]
    .assign(attrition=y_full)
    .corr(numeric_only=True)["attrition"]
    .drop("attrition")
    .abs()
    .sort_values(ascending=False)
)
print("Top |corr| with attrition:")
print(corr.head(10).round(4))

fig, ax = plt.subplots(figsize=(8, 4))
corr.head(10).iloc[::-1].plot(kind="barh", ax=ax, color="#2a6f97")
ax.set_title("Top absolute correlations with attrition")
ax.set_xlabel("|correlation|")
plt.tight_layout()
plt.show()

if "work_mode" in train.columns:
    print("\\nAttrition rate by work_mode:")
    print(
        train.assign(y=y_full)
        .groupby("work_mode")["y"]
        .mean()
        .sort_values(ascending=False)
        .round(4)
    )
"""
)

md(
    """
## 3. Features

Keep raw columns. Drop `id`. Cast low-cardinality fields for LightGBM.
Hand-made ratio FE is skipped — it underperformed shallow base models in day-1 experiments.
"""
)

code(
    """
CAT_COLS = [
    "gender", "marital_status", "education_level", "department",
    "job_role", "work_mode", "uses_ai_tools_at_work",
]
ORD_CATS = ["job_level", "stock_option_level", "performance_rating", "num_prior_companies"]

def prepare(train_df: pd.DataFrame, test_df: pd.DataFrame):
    y = (train_df["attrition"].astype(str) == "Yes").astype(int)
    tr = train_df.drop(columns=["attrition"]).copy()
    te = test_df.copy()
    ids = te["id"].copy()
    for df in (tr, te):
        if "id" in df.columns:
            df.drop(columns=["id"], inplace=True)
        if "uses_ai_tools_at_work" in df.columns:
            df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(str)
    cat_cols = [c for c in CAT_COLS + ORD_CATS if c in tr.columns]
    for c in cat_cols:
        tr[c] = tr[c].astype(str)
        te[c] = te[c].astype(str)
        vals = pd.Categorical(pd.concat([tr[c], te[c]], ignore_index=True))
        codes = vals.codes.astype(np.int32)
        tr[c] = codes[: len(tr)]
        te[c] = codes[len(tr) :]
    for c in tr.columns:
        if c not in cat_cols:
            tr[c] = pd.to_numeric(tr[c], errors="coerce").fillna(0).astype(np.float32)
            te[c] = pd.to_numeric(te[c], errors="coerce").fillna(0).astype(np.float32)
    return tr, te, y, ids, cat_cols

train_fit = train
if SAMPLE_MODE and len(train) > SAMPLE_N:
    ytmp = (train["attrition"].astype(str) == "Yes").astype(int)
    _, train_fit = train_test_split(
        train, test_size=SAMPLE_N / len(train), stratify=ytmp, random_state=RANDOM_STATE
    )
    train_fit = train_fit.reset_index(drop=True)
    print("SAMPLE_MODE on ->", len(train_fit), "rows")

X, X_test, y, test_ids, cat_cols = prepare(train_fit, test)
print("features", X.shape[1], "cats", len(cat_cols))
"""
)

md("## 4. Shallow LightGBM (5-fold OOF)")

code(
    """
oof = np.zeros(len(X))
pred = np.zeros(len(X_test))
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

for fold, (tr, va) in enumerate(skf.split(X, y), 1):
    model = LGBMClassifier(
        n_estimators=12000,
        learning_rate=0.02,
        num_leaves=5,
        min_child_samples=300,
        subsample=0.8,
        colsample_bytree=0.34,
        reg_alpha=4.0,
        reg_lambda=1.0,
        objective="binary",
        random_state=RANDOM_STATE + fold,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        X.iloc[tr],
        y.iloc[tr],
        eval_set=[(X.iloc[va], y.iloc[va])],
        eval_metric="auc",
        callbacks=[early_stopping(200), log_evaluation(0)],
    )
    oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    pred += model.predict_proba(X_test)[:, 1] / N_SPLITS
    print(f"fold={fold} auc={roc_auc_score(y.iloc[va], oof[va]):.5f} best={model.best_iteration_}")

lgb_auc = roc_auc_score(y, oof)
print(f"OOF LightGBM AUC={lgb_auc:.5f}")
"""
)

md(
    """
## 5. Optional public stack blend

Attach either dataset (already listed in kernel metadata):
- `dariushafshar/s6e12-oof-super-bank`
- `georgymamarin/s6e12-oof-test-predictions-16-models-one-split`

If missing, keep the shallow LGB prediction.
"""
)

code(
    """
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

def _rank(a):
    return pd.Series(a).rank(method="average").to_numpy() / len(a)

final_pred = pred.copy()
blend_note = "lgb_only"

super_hits = []
s133_hits = []
roots = []
if Path("/kaggle/input").exists():
    roots.append(Path("/kaggle/input"))
roots.append(Path("../data/oof_banks"))

for root in roots:
    if not root.exists():
        continue
    super_hits.extend(root.rglob("stack/stack_test_logit.npy"))
    s133_hits.extend(root.rglob("stack133_test.parquet"))

if super_hits and not SAMPLE_MODE:
    pred_sb = _sigmoid(np.load(super_hits[0]))
    final_pred = 0.92 * _rank(pred_sb) + 0.08 * _rank(pred)
    blend_note = "super92_lgb08_rank"
    print("Using Super-Bank stack + LGB rank blend from", super_hits[0])
elif s133_hits and not SAMPLE_MODE:
    df133 = pd.read_parquet(s133_hits[0]).set_index("id").loc[test_ids, "stack133"].to_numpy()
    final_pred = 0.85 * _rank(df133) + 0.15 * _rank(pred)
    blend_note = "s13385_lgb15_rank"
    print("Using stack133 + LGB rank blend from", s133_hits[0])
else:
    print("No public stack datasets found (or SAMPLE_MODE) -> LGB only")

print("blend:", blend_note)
"""
)

md("## 6. Submission")

code(
    """
sub = pd.DataFrame({"id": test_ids, "attrition": final_pred})
sub_path = OUT / "submission.csv"
sub.to_csv(sub_path, index=False)
print("wrote", sub_path, "rows", len(sub))
print(sub.head())
print("\\nDone. Use Save Version -> Submit to Competition if running as a competition notebook.")
"""
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

out = nb_dir / "s6e12_shallow_lgb_public_stack_playbook.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)

meta = {
    "id": "akhilchintu987/s6e12-shallow-lgb-public-stack-playbook",
    "title": "S6E12 Shallow LGB + Public Stack Playbook",
    "code_file": "s6e12_shallow_lgb_public_stack_playbook.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": False,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": ["playground", "attrition", "lightgbm", "auc", "stacking"],
    "dataset_sources": [
        "dariushafshar/s6e12-oof-super-bank",
        "georgymamarin/s6e12-oof-test-predictions-16-models-one-split",
    ],
    "kernel_sources": [],
    "competition_sources": ["playground-series-s6e12"],
    "model_sources": [],
}
(nb_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote metadata")
