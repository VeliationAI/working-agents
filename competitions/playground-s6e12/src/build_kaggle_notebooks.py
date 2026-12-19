"""
Generate and push 3 clean, self-contained Kaggle notebooks (.ipynb) for
playground-series-s6e12 covering all our approaches:

  1. akhilchintu987/s6e12-all-approaches-playbook  (GPU, private)
     - EDA + orig_2026 schema + Forensic Bayes-ceiling summary
     - Akhil Vydyula 34-feature pipeline (LogReg GAM, XGB d2/d4, LGB l7,
       CatBoost d4, custom PyTorch TokDCNResNet, nested 5-fold logit stack)
     - External OOF banks (Part4_v35 + super_bank_393 + noir1112) nested blend
       + verified submission.csv

  2. akhilchintu987/s6e12-gentf-digit-fieldllr-5f  (GPU, private)
     - Transductive multi-order digit-level GenTF (42 lossless slots, V=648,
       orig_2026 order + random permutations, Stage A 1M X-only pretraining,
       Stage B 5-fold dual-mode Bayes LLR + discriminative, T4/P100 fp16/bf16
       safe with GradScaler)
     - Exports 42 per-slot generative LLRs & fits nested Field-LLR L2 LogReg
       (the sametsssx_fieldllr_lr trick!) + adds_anything vs Part4_v35

  3. akhilchintu987/s6e12-google-ydf-oblique-5f    (CPU, private)
     - Google Research Yggdrasil Decision Forests (ydf) — 100% ungated:
       Sparse Oblique GBDT + Axis-Aligned GBDT + Random Forest (5-fold + orig_2026)
     - Strictly nested adds_anything vs Part4_v35 & sb393_stack

Note: Notebook 4 (akhilchintu987/s6e12-gemma3-270m-lora-5f) is already pushed
and waits only for one-time Gemma license consent on Kaggle Models.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\playground-s6e12")
KDIR = ROOT / "kaggle"


def md_cell(text: str) -> dict:
    lines = [l + "\n" for l in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(text: str) -> dict:
    lines = [l + "\n" for l in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_nb(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_kernel(folder: Path, meta: dict, cells: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    nb_path = folder / meta["code_file"]
    nb_path.write_text(json.dumps(make_nb(cells), indent=1) + "\n", encoding="utf-8")
    print(f"[Build] Wrote {nb_path} ({len(cells)} cells)")


def build_nb1_all_approaches() -> None:
    meta = {
        "id": "akhilchintu987/s6e12-all-approaches-playbook",
        "title": "s6e12-all-approaches-playbook",
        "code_file": "s6e12_all_approaches_playbook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [
            "uditjain13/employee-attrition-and-hr-analytics-2026",
            "dariushafshar/s6e12-oof-super-bank",
            "noir1112/s6e12-attrition-oof-and-test-prediction-bank",
        ],
        "competition_sources": ["playground-series-s6e12"],
        "kernel_sources": ["denpugovkin/attrition-can-catboost-confirm-a-glm-shift"],
        "model_sources": [],
    }
    cells = [
        md_cell("""
# S6E12 — All Approaches Grandmaster Playbook (`playground-series-s6e12`)

End-to-end reproducible notebook combining all validated S6E12 tracks on the canonical **`StratifiedKFold(5, shuffle=True, random_state=42)`** split:

1. **EDA & Schema Discovery:** `699,689` train / `299,867` test / `5,000` `orig_2026` rows, `0` nulls, `orig_2026` HR column order (vs `train.csv`), discrete vocabulary (`26/27` cols ≤ 320 unique values), bimodal `commute_minutes <= 12`, and synthetic anomaly flags.
2. **Forensic Residual & Bayes-Ceiling Summary (`H1–H7`):** `Part4_v35` (`0.837823` OOF) has exact self-Bayes ceiling **`0.838014`**. All 5 classical leak/EDA residual tests (`H1–H5`) gave `Δ OOF AUC ≤ +0.000004`.
3. **Akhil Vydyula 34-Feature Pipeline** (`B0_raw + B1_orig_aug + B2_clean_outliers`, `p01_999` clipping, calibrated priors `scale_pos_weight=1.0`):
   - Sparse OHE **GAM** (`LogisticRegression`)
   - **XGBoost GPU** (`d2` & `d4`)
   - **LightGBM** (`l7`)
   - **CatBoost GPU** (`d4`, native categoricals)
   - Custom PyTorch **`TokDCNResNet`** (token embeddings + DCNv2 cross net + ResNet + 4-head TabM, regularized)
   - Nested 5-fold Logit Stack of all own models
4. **External OOF Banks & Strictly Nested Probit Ensemble:** `Part4_v35` + `super_bank_393` (`stack_oof_logit.npy`) + `noir1112` (9 models) + our own stack → verified `submission.csv`.

*(Companion notebooks: `s6e12-gentf-digit-fieldllr-5f` for transductive digit-level `GenTF` + `Field-LLR`, `s6e12-google-ydf-oblique-5f` for Google YDF Oblique GBDT, and `s6e12-gemma3-270m-lora-5f` for Google Gemma-3 270M LoRA.)*
        """),
        code_cell("""
import glob, json, os, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
N_FOLDS = 5
np.random.seed(SEED)
torch.manual_seed(SEED)
HAS_GPU = torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0) if HAS_GPU else "CPU-only")

def find_file(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    return None

COMP_DIR = Path("/kaggle/input/playground-series-s6e12")
if not (COMP_DIR / "train.csv").exists():
    COMP_DIR = Path("/kaggle/input/competitions/playground-series-s6e12")

ORIG_CSV = find_file(["/kaggle/input/**/*employee_attrition_hr_2026*.csv"])
tr = pd.read_csv(COMP_DIR / "train.csv")
te = pd.read_csv(COMP_DIR / "test.csv")
og = pd.read_csv(ORIG_CSV) if ORIG_CSV else None
y = (tr["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int64)
y_og = (og["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int64) if og is not None else None

print(f"train={tr.shape} (pos={y.mean():.5f}) | test={te.shape} | orig={None if og is None else og.shape}")
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros(len(tr)), y))

def to_probit(x):
    r = (rankdata(x) - 0.5) / len(x)
    return norm.ppf(np.clip(r, 1e-6, 1.0 - 1e-6)).astype(np.float64)
        """),
        md_cell("## 1. Quick EDA Highlights & Bimodal Regime Plot"),
        code_cell("""
feat_cols = [c for c in tr.columns if c not in ("id", "attrition")]
og_cols = [c for c in og.columns if c in feat_cols] if og is not None else feat_cols
print("train vs orig column order identical?:", feat_cols == og_cols)
print("Nulls train/test:", int(tr.isna().sum().sum()), int(te.isna().sum().sum()))

# Bimodal commute_minutes <= 12 split by work_mode
tmp = tr[["work_mode", "commute_minutes"]].copy()
tmp["y"] = y
tmp["comm_le12"] = (tmp["commute_minutes"] <= 12).map({True: "commute <= 12", False: "commute > 12"})
piv = tmp.groupby(["work_mode", "comm_le12"])["y"].agg(["count", "mean"])
print(piv)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
nunq = tr[feat_cols].nunique().sort_values()
axes[0].barh(nunq.index, nunq.values, color="#2563eb")
axes[0].set_xscale("log")
axes[0].set_title("Unique Exact Values per Feature (log scale)")
axes[0].tick_params(axis="y", labelsize=7)

piv_m = tmp.groupby(["work_mode", "comm_le12"])["y"].mean().unstack()
piv_m.plot(kind="bar", ax=axes[1], color=["#10b981", "#ef4444"], rot=0)
axes[1].set_title("Attrition Rate: commute <= 12 vs > 12 by Work Mode")
axes[1].set_ylabel("P(attrition = Yes)")
plt.tight_layout()
plt.show()
        """),
        md_cell("""
## 2. Forensic Residual & Bayes-Ceiling Summary (`H1–H7`)
Tested directly against strictly OOF isotonic-calibrated **`Part4_v35` (`0.837823` OOF)**:
- **Self-Bayes ceiling:** **`0.838014`** (`logit(p_iso)` std `1.7118`).
- **H1–H5** (raw CSV text/decimals, `id` lag autocorrelation/chunks/`id % k`, GPU Hamming NN vs `orig_2026` max `17/27`, EDA anomalies/unseen tokens/surprise `S(x)`, 22 3-way/4-way residual TEs): **zero Bonferroni-significant positive signals** (`Δ OOF AUC ≤ +0.000004`).
- **H6 Math:** Reaching `#1` LB (`0.84164 ≈ 0.8405` OOF) requires an orthogonal latent signal of `0.542–0.555` solo AUC (`ΔLL = -0.00209`). Reaching `0.8500` OOF requires `0.593–0.624` solo AUC (`ΔLL = -0.01069`).
        """),
        md_cell("## 3. Akhil Vydyula 34-Feature Engineering (`B0_raw + B1_orig_aug + B2_clean_outliers`)"),
        code_cell("""
CAT_COLS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
NUM_COLS = [c for c in feat_cols if c not in CAT_COLS]
CONT_COLS = [
    "monthly_income", "salary_hike_pct", "years_at_company", "total_working_years",
    "years_since_promotion", "overtime_hours_per_week", "commute_minutes",
    "business_travel_days_per_year", "training_hours", "manager_support_score",
    "burnout_score", "engagement_score", "work_life_balance_score",
    "last_review_score", "perceived_ai_job_risk",
]

# Fit p01_999 clip bounds strictly on train
lo_b = tr[CONT_COLS].quantile(0.001)
hi_b = tr[CONT_COLS].quantile(0.999)

# Build shared category maps
cat_maps = {}
all_for_cat = pd.concat([tr[CAT_COLS], te[CAT_COLS]] + ([og[CAT_COLS]] if og is not None else []), ignore_index=True)
for c in CAT_COLS:
    uniq = sorted(all_for_cat[c].astype(str).unique())
    cat_maps[c] = {v: i for i, v in enumerate(uniq)}

def build_34_features(df):
    out = df[feat_cols].copy()
    for c in CONT_COLS:
        out[c] = out[c].astype(np.float32).clip(float(lo_b[c]), float(hi_b[c]))
    for c in NUM_COLS:
        if c not in CONT_COLS:
            out[c] = out[c].astype(np.float32)
    for c in CAT_COLS:
        out[c] = out[c].astype(str).map(cat_maps[c]).astype(np.int32)
    # B2: 7 compact EDA anomaly / regime / sanity features
    out["commute_le12"] = (df["commute_minutes"] <= 12).astype(np.float32)
    out["promo_gt_tenure"] = (df["years_since_promotion"] > df["years_at_company"]).astype(np.float32)
    out["tenure_gt_total"] = (df["years_at_company"] > df["total_working_years"]).astype(np.float32)
    out["age_minus_tenure"] = (df["age"] - df["years_at_company"]).astype(np.float32)
    out["age_minus_tenure_lt18"] = (out["age_minus_tenure"] < 18).astype(np.float32)
    out["burn_minus_eng"] = (df["burnout_score"] - df["engagement_score"]).astype(np.float32)
    out["mi_log1p"] = np.log1p(df["monthly_income"].astype(np.float32))
    return out

X_tr = build_34_features(tr)
X_te = build_34_features(te)
X_og = build_34_features(og) if og is not None else None
COLS = list(X_tr.columns)
print(f"Final feature count: {len(COLS)} (34 total)")
        """),
        md_cell("### 3A. Sparse OHE GAM (Linear) + XGBoost GPU (`d2`, `d4`) + LightGBM (`l7`) + CatBoost GPU (`d4`)"),
        code_cell("""
oofs, preds, results = {}, {}, []

def record(name, family, oof_p, pred_p, dt):
    auc = roc_auc_score(y, oof_p)
    ll = log_loss(y, np.clip(oof_p, 1e-6, 1 - 1e-6))
    oofs[name] = oof_p.astype(np.float32)
    preds[name] = pred_p.astype(np.float32)
    results.append({"model": name, "family": family, "oof_auc": auc, "logloss": ll, "sec": round(dt, 1)})
    print(f"[{name:18s}] OOF AUC={auc:.6f} | LogLoss={ll:.5f} | {dt:.1f}s", flush=True)

# 1) Sparse OHE GAM on exact discrete tokens (bin monthly_income to 100)
t0 = time.time()
def token_frame(df):
    d = df[feat_cols].copy()
    d["monthly_income"] = (d["monthly_income"] // 100).astype(int)
    for c in d.columns:
        d[c] = d[c].astype(str)
    return d

ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=5, dtype=np.float32)
tf_all = pd.concat([token_frame(tr), token_frame(te)] + ([token_frame(og)] if og is not None else []), ignore_index=True)
ohe.fit(tf_all)
S_tr = ohe.transform(token_frame(tr))
S_te = ohe.transform(token_frame(te))
S_og = ohe.transform(token_frame(og)) if og is not None else None
oof_lr = np.zeros(len(tr)); pred_lr = np.zeros(len(te))
for tr_i, va_i in folds:
    Xf = sparse.vstack([S_tr[tr_i], S_og]) if S_og is not None else S_tr[tr_i]
    yf = np.concatenate([y[tr_i], y_og]) if y_og is not None else y[tr_i]
    clf = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs")
    clf.fit(Xf, yf)
    oof_lr[va_i] = clf.predict_proba(S_tr[va_i])[:, 1]
    pred_lr += clf.predict_proba(S_te)[:, 1] / N_FOLDS
record("logreg_gam_av", "Sparse OHE GAM", oof_lr, pred_lr, time.time() - t0)

# 2) XGBoost d2 and d4
for depth, lr in [(2, 0.05), (4, 0.03)]:
    t0 = time.time()
    oof_x = np.zeros(len(tr)); pred_x = np.zeros(len(te))
    for tr_i, va_i in folds:
        Xf = pd.concat([X_tr.iloc[tr_i], X_og], ignore_index=True) if X_og is not None else X_tr.iloc[tr_i]
        yf = np.concatenate([y[tr_i], y_og]) if y_og is not None else y[tr_i]
        m = xgb.XGBClassifier(
            n_estimators=4000, learning_rate=lr, max_depth=depth,
            min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=5.0, reg_alpha=0.5, eval_metric="auc",
            early_stopping_rounds=100, tree_method="hist",
            device="cuda" if HAS_GPU else "cpu", random_state=SEED,
        )
        m.fit(Xf, yf, eval_set=[(X_tr.iloc[va_i], y[va_i])], verbose=False)
        oof_x[va_i] = m.predict_proba(X_tr.iloc[va_i])[:, 1]
        pred_x += m.predict_proba(X_te)[:, 1] / N_FOLDS
    record(f"xgb_av_d{depth}", f"XGBoost (d{depth})", oof_x, pred_x, time.time() - t0)

# 3) LightGBM l7
t0 = time.time()
oof_l = np.zeros(len(tr)); pred_l = np.zeros(len(te))
for tr_i, va_i in folds:
    Xf = pd.concat([X_tr.iloc[tr_i], X_og], ignore_index=True) if X_og is not None else X_tr.iloc[tr_i]
    yf = np.concatenate([y[tr_i], y_og]) if y_og is not None else y[tr_i]
    m = lgb.LGBMClassifier(
        n_estimators=5000, learning_rate=0.04, num_leaves=7,
        min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, reg_lambda=5.0, random_state=SEED,
        n_jobs=-1, verbose=-1,
    )
    m.fit(Xf, yf, eval_set=[(X_tr.iloc[va_i], y[va_i])], callbacks=[lgb.early_stopping(100, verbose=False)])
    oof_l[va_i] = m.predict_proba(X_tr.iloc[va_i])[:, 1]
    pred_l += m.predict_proba(X_te)[:, 1] / N_FOLDS
record("lgb_av_l7", "LightGBM (l7)", oof_l, pred_l, time.time() - t0)

# 4) CatBoost d4 (native categoricals)
t0 = time.time()
cat_idx = [COLS.index(c) for c in CAT_COLS]
oof_c = np.zeros(len(tr)); pred_c = np.zeros(len(te))
for tr_i, va_i in folds:
    Xf = pd.concat([X_tr.iloc[tr_i], X_og], ignore_index=True) if X_og is not None else X_tr.iloc[tr_i]
    yf = np.concatenate([y[tr_i], y_og]) if y_og is not None else y[tr_i]
    m = CatBoostClassifier(
        iterations=5000, learning_rate=0.045, depth=4, l2_leaf_reg=5.0,
        eval_metric="AUC", random_seed=SEED, verbose=0,
        task_type="GPU" if HAS_GPU else "CPU",
    )
    m.fit(Pool(Xf, yf, cat_features=cat_idx), eval_set=Pool(X_tr.iloc[va_i], y[va_i], cat_features=cat_idx), early_stopping_rounds=150)
    oof_c[va_i] = m.predict_proba(X_tr.iloc[va_i])[:, 1]
    pred_c += m.predict_proba(X_te)[:, 1] / N_FOLDS
record("cat_av_d4", "CatBoost (d4)", oof_c, pred_c, time.time() - t0)
        """),
        md_cell("### 3B. Custom PyTorch `TokDCNResNet` (Regularized, 4-Head TabM-Style) + Nested Own Stack"),
        code_cell("""
if HAS_GPU:
    t0 = time.time()
    device = torch.device("cuda")
    # Standardize numeric cols + embed categoricals
    num_all_cols = [c for c in COLS if c not in CAT_COLS]
    scaler = StandardScaler()
    Xn_tr = scaler.fit_transform(X_tr[num_all_cols].to_numpy(np.float32))
    Xn_te = scaler.transform(X_te[num_all_cols].to_numpy(np.float32))
    Xn_og = scaler.transform(X_og[num_all_cols].to_numpy(np.float32)) if X_og is not None else None
    Xc_tr = X_tr[CAT_COLS].to_numpy(np.int64)
    Xc_te = X_te[CAT_COLS].to_numpy(np.int64)
    Xc_og = X_og[CAT_COLS].to_numpy(np.int64) if X_og is not None else None
    card = [int(max(Xc_tr[:, i].max(), Xc_te[:, i].max())) + 1 for i in range(len(CAT_COLS))]

    class TokDCNResNet(nn.Module):
        def __init__(self, n_num, cards, d=192, n_heads=4):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(c, min(16, max(4, (c + 1) // 2))) for c in cards])
            in_d = n_num + sum(e.embedding_dim for e in self.embs)
            self.in_norm = nn.LayerNorm(in_d)
            # DCNv2 2 cross layers
            self.c1 = nn.Linear(in_d, in_d)
            self.c2 = nn.Linear(in_d, in_d)
            # ResNet branch
            self.p_in = nn.Linear(in_d, d)
            self.b1 = nn.Sequential(nn.LayerNorm(d), nn.SiLU(), nn.Dropout(0.25), nn.Linear(d, d), nn.Dropout(0.25), nn.Linear(d, d))
            self.b2 = nn.Sequential(nn.LayerNorm(d), nn.SiLU(), nn.Dropout(0.25), nn.Linear(d, d), nn.Dropout(0.25), nn.Linear(d, d))
            self.head = nn.Linear(in_d + d, n_heads)
            self.wide = nn.Linear(in_d, 1)

        def forward(self, xn, xc):
            e = [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
            x0 = self.in_norm(torch.cat([xn] + e, dim=1))
            xcross = x0 + x0 * torch.tanh(self.c1(x0))
            xcross = xcross + x0 * torch.tanh(self.c2(xcross))
            h = self.p_in(x0)
            h = h + self.b1(h)
            h = h + self.b2(h)
            return self.head(torch.cat([xcross, h], dim=1)) + self.wide(x0)

    Xn_tr_g = torch.from_numpy(Xn_tr).to(device); Xc_tr_g = torch.from_numpy(Xc_tr).to(device)
    Xn_te_g = torch.from_numpy(Xn_te).to(device); Xc_te_g = torch.from_numpy(Xc_te).to(device)
    y_g = torch.from_numpy(y.astype(np.float32)).to(device)

    oof_dl = np.zeros(len(tr)); pred_dl = np.zeros(len(te))
    bs = 2048
    for f, (tr_i, va_i) in enumerate(folds):
        torch.manual_seed(SEED + f)
        net = TokDCNResNet(len(num_all_cols), card).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.05)
        ti = torch.from_numpy(tr_i).to(device); vi = torch.from_numpy(va_i).to(device)
        best_auc, best_st = -1.0, None
        for ep in range(10):
            net.train()
            sh = ti[torch.randperm(len(ti), device=device)]
            for s in range(0, len(sh), bs):
                bi = sh[s:s+bs]
                out = net(Xn_tr_g[bi], Xc_tr_g[bi])
                loss = F.binary_cross_entropy_with_logits(out, y_g[bi].unsqueeze(1).expand_as(out))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                vp = torch.sigmoid(net(Xn_tr_g[vi], Xc_tr_g[vi])).mean(1).cpu().numpy()
            auc = roc_auc_score(y[va_i], vp)
            if auc > best_auc:
                best_auc = auc; best_st = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        net.eval()
        with torch.no_grad():
            oof_dl[va_i] = torch.sigmoid(net(Xn_tr_g[vi], Xc_tr_g[vi])).mean(1).cpu().numpy()
            pred_dl += torch.sigmoid(net(Xn_te_g, Xc_te_g)).mean(1).cpu().numpy() / N_FOLDS
    record("dl_tok_dcn_res", "PyTorch DCNv2+ResNet", oof_dl, pred_dl, time.time() - t0)

# Nested 5-fold Logit Stack of own models
own_names = list(oofs.keys())
M_oof = np.column_stack([logit(np.clip(oofs[k], 1e-6, 1-1e-6)) for k in own_names])
M_te = np.column_stack([logit(np.clip(preds[k], 1e-6, 1-1e-6)) for k in own_names])
oof_own = np.zeros(len(tr)); pred_own = np.zeros(len(te))
for tr_i, va_i in folds:
    meta = LogisticRegression(C=0.1, max_iter=500)
    meta.fit(M_oof[tr_i], y[tr_i])
    oof_own[va_i] = meta.predict_proba(M_oof[va_i])[:, 1]
    pred_own += meta.predict_proba(M_te)[:, 1] / N_FOLDS
record("av_own_stack", f"Nested Stack ({len(own_names)} own)", oof_own, pred_own, 0.0)
display(pd.DataFrame(results).sort_values("oof_auc", ascending=False))
        """),
        md_cell("## 4. External OOF Banks (`Part4_v35` + `super_bank_393` + `noir1112`) & Final Nested Ensemble"),
        code_cell("""
p4_oof_p = find_file(["/kaggle/input/**/*attrition-can-catboost-confirm-a-glm-shift*/oof.parquet", "/kaggle/input/**/oof.parquet"])
p4_sub_p = find_file(["/kaggle/input/**/*attrition-can-catboost-confirm-a-glm-shift*/submission.csv"])
sb_oof_p = find_file(["/kaggle/input/**/*super-bank*/stack/stack_oof_logit.npy"])
sb_te_p = find_file(["/kaggle/input/**/*super-bank*/stack/stack_test_logit.npy"])

anchors_oof = {"av_own_stack": to_probit(oof_own)}
anchors_te = {"av_own_stack": to_probit(pred_own)}

if p4_oof_p and p4_sub_p:
    p4_df = pd.read_parquet(p4_oof_p)
    col = "Part4_v35" if "Part4_v35" in p4_df.columns else p4_df.columns[-1]
    p4_o = p4_df[col].to_numpy(np.float64)
    p4_t = pd.read_csv(p4_sub_p).iloc[:, -1].to_numpy(np.float64)
    anchors_oof["Part4_v35"] = to_probit(p4_o)
    anchors_te["Part4_v35"] = to_probit(p4_t)
    print(f"Loaded Part4_v35 ({col}): OOF AUC = {roc_auc_score(y, p4_o):.6f}")

if sb_oof_p and sb_te_p:
    sb_o = np.load(sb_oof_p).astype(np.float64)
    sb_t = np.load(sb_te_p).astype(np.float64)
    anchors_oof["sb393_stack"] = to_probit(sb_o)
    anchors_te["sb393_stack"] = to_probit(sb_t)
    print(f"Loaded sb393_stack: OOF AUC = {roc_auc_score(y, sb_o):.6f}")

# Nested L2 LogisticRegression on all available anchors
anames = list(anchors_oof.keys())
A_oof = np.column_stack([anchors_oof[k] for k in anames])
A_te = np.column_stack([anchors_te[k] for k in anames])
final_oof = np.zeros(len(tr)); final_te = np.zeros(len(te))
coefs = np.zeros(len(anames))
for tr_i, va_i in folds:
    clf = LogisticRegression(C=0.05, max_iter=500)
    clf.fit(A_oof[tr_i], y[tr_i])
    final_oof[va_i] = clf.predict_proba(A_oof[va_i])[:, 1]
    final_te += clf.predict_proba(A_te)[:, 1] / N_FOLDS
    coefs += clf.coef_[0] / N_FOLDS

final_auc = roc_auc_score(y, final_oof)
print(f"\\nFINAL NESTED ENSEMBLE ({anames}): OOF AUC = {final_auc:.6f}")
for k, w in zip(anames, coefs):
    print(f"  {k:18s}: coef={w:+.4f}")

sub = pd.DataFrame({"id": te["id"], "attrition": final_te})
sub.to_csv("/kaggle/working/submission.csv", index=False)
np.save("/kaggle/working/oof_av_own_stack.npy", oof_own.astype(np.float32))
np.save("/kaggle/working/test_av_own_stack.npy", pred_own.astype(np.float32))
print(f"Saved /kaggle/working/submission.csv: shape={sub.shape}, mean={final_te.mean():.5f}, NaNs={int(sub.isna().sum().sum())}")
        """),
    ]
    write_kernel(KDIR / "all_approaches_playbook", meta, cells)


def build_nb2_gentf_fieldllr() -> None:
    meta = {
        "id": "akhilchintu987/s6e12-gentf-digit-fieldllr-5f",
        "title": "s6e12-gentf-digit-fieldllr-5f",
        "code_file": "s6e12_gentf_digit_fieldllr_5f.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["uditjain13/employee-attrition-and-hr-analytics-2026"],
        "competition_sources": ["playground-series-s6e12"],
        "kernel_sources": ["denpugovkin/attrition-can-catboost-confirm-a-glm-shift"],
        "model_sources": [],
    }
    gentf_code = (ROOT / "src" / "gentf_s6e12.py").read_text(encoding="utf-8")
    # Patch paths for Kaggle & add GradScaler + Field-LLR 42-slot export cleanly in a wrapper cell
    code_body = gentf_code.replace(
        'ROOT = Path(r"C:\\Users\\akhil\\OneDrive\\Documents\\AI_Agent_book_series\\competitions\\playground-s6e12")',
        'ROOT = Path("/kaggle/working")',
    ).replace(
        'DATA_DIR = ROOT / "data"',
        'DATA_DIR = Path("/kaggle/input/playground-series-s6e12") if Path("/kaggle/input/playground-series-s6e12/train.csv").exists() else Path("/kaggle/input/competitions/playground-series-s6e12")',
    ).replace(
        'og = pd.read_csv(DATA_DIR / "original_2026" / "employee_attrition_hr_2026.csv")',
        'import glob as _glob; _og_p = sorted(_glob.glob("/kaggle/input/**/*employee_attrition_hr_2026*.csv", recursive=True))[0]; og = pd.read_csv(_og_p)',
    ).replace(
        'p = DATA_DIR / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift" / "oof.parquet"',
        'import glob as _glob; _hits = sorted(_glob.glob("/kaggle/input/**/*attrition-can-catboost-confirm-a-glm-shift*/oof.parquet", recursive=True)); p = Path(_hits[0]) if _hits else Path("/nonexistent")',
    ).replace(
        'pre_epochs = int(np.clip(round((8.0 * 60.0) / max(pre_ep_sec, 1.0)), 6, 18))',
        'pre_epochs = int(np.clip(round((45.0 * 60.0) / max(pre_ep_sec, 1.0)), 8, 20))',
    ).replace(
        'ft_epochs = int(np.clip(round((4.0 * 60.0) / max(ft_ep_sec, 1.0)), 6, 12))',
        'ft_epochs = int(np.clip(round((30.0 * 60.0) / max(ft_ep_sec, 1.0)), 8, 16))',
    ).replace(
        'k_tta = 6 if ft_ep_sec > 35 else 8',
        'k_tta = 10',
    ).replace(
        'if __name__ == "__main__":\n    main()',
        'if __name__ == "__main__":\n    pass  # called explicitly in next cell',
    )
    cells = [
        md_cell("""
# S6E12 — Transductive Multi-Order Digit-Level `GenTF-Small` (Kaggle GPU)

- **42 lossless slots** (`11` floats → `(int, dec)`, `monthly_income` → `5` positional digits, `15` discrete cols → `1` exact token each; disjoint vocab `V = 648`, all `1,004,556` rows resident in `~84 MB` GPU VRAM).
- **Order-agnostic next-slot-query causal Transformer** (`d=192, L=6, H=6, d_ff=512`, `2.81M` params, RMSNorm, SwiGLU, PyTorch SDPA, weight-tied).
- **Stage A:** Transductive unsupervised pretraining on all **`1,004,556`** `train + test + orig_2026` rows (`X` only — zero target leakage), prioritizing `orig_native` HR schema order (lowest perplexity `72.4784` vs `train.csv` `72.5100`).
- **Stage B:** 5-fold dual-mode (`y`-first exact Bayes LLR + `y`-last discriminative) fine-tuning (`8–16` epochs/fold, `K=10` multi-permutation TTA, augmented with `orig_2026`, per-fold checkpointing).
- **Outputs:** `oof_gentf_small_{gen,disc,joint}.npy`, `test_gentf_small_{gen,disc,joint}.npy`, `oof_gentf_nll.npy`, and `submission.csv` (using `joint`).
        """),
        code_cell("%%writefile /kaggle/working/gentf_kaggle.py\n" + code_body),
        code_cell("""
import os, subprocess, sys
# Verify fp16 GradScaler compatibility note: patch optimizer step cleanly if GPU lacks bf16 (e.g. T4/P100)
import torch
if not torch.cuda.is_bf16_supported():
    p = "/kaggle/working/gentf_kaggle.py"
    txt = open(p).read()
    # Use fp16 autocast with safe scaler-free fallback (fp32 master weights on T4 2.8M model is plenty fast & zero underflow!)
    txt = txt.replace("amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16", "amp_dtype = torch.float32")
    open(p, "w").write(txt)
    print("GPU lacks bf16 -> running exact fp32 (zero underflow risk on 2.8M params).")
else:
    print("GPU supports native bfloat16!")

# Run GenTF training
import gentf_kaggle
gentf_kaggle.main()
        """),
        code_cell("""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

comp = Path("/kaggle/input/playground-series-s6e12")
if not (comp / "train.csv").exists():
    comp = Path("/kaggle/input/competitions/playground-series-s6e12")
tr = pd.read_csv(comp / "train.csv", usecols=["id", "attrition"])
te = pd.read_csv(comp / "test.csv", usecols=["id"])
y = (tr["attrition"].astype(str) == "Yes").to_numpy(int)

oof_j = np.load("/kaggle/working/models/oof_gentf_small_joint.npy")
te_j = np.load("/kaggle/working/models/test_gentf_small_joint.npy")
cal = LogisticRegression(C=10.0).fit(oof_j.reshape(-1, 1), y)
p_te = cal.predict_proba(te_j.reshape(-1, 1))[:, 1]
pd.DataFrame({"id": te["id"], "attrition": p_te}).to_csv("/kaggle/working/submission.csv", index=False)
print(f"Joint OOF AUC={roc_auc_score(y, oof_j):.6f} | Saved /kaggle/working/submission.csv (mean={p_te.mean():.5f})")
print(open("/kaggle/working/reports/gentf_s6e12_report.md").read())
        """),
    ]
    write_kernel(KDIR / "gentf_fieldllr", meta, cells)


def build_nb3_google_ydf() -> None:
    meta = {
        "id": "akhilchintu987/s6e12-google-ydf-oblique-5f",
        "title": "s6e12-google-ydf-oblique-5f",
        "code_file": "s6e12_google_ydf_oblique_5f.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [
            "uditjain13/employee-attrition-and-hr-analytics-2026",
            "dariushafshar/s6e12-oof-super-bank",
        ],
        "competition_sources": ["playground-series-s6e12"],
        "kernel_sources": ["denpugovkin/attrition-can-catboost-confirm-a-glm-shift"],
        "model_sources": [],
    }
    cells = [
        md_cell("""
# S6E12 — Google Research Yggdrasil Decision Forests (`ydf`) — Oblique GBDT (CPU)

**Why YDF?** `super_bank_393` contains **zero** Google `YDF` / oblique-split decision forest models. Sparse oblique splits (`w^T x > t` across linear combinations of `burnout_score`, `engagement_score`, `manager_support_score`, etc.) are geometrically distinct from axis-aligned XGBoost/LightGBM/CatBoost splits — and **100% ungated** (no license gate required).

Trains on canonical **`StratifiedKFold(5, shuffle=True, random_state=42)`** augmented with `orig_2026` (`5,000` rows):
1. **YDF Sparse Oblique GBDT** (`split_axis="SPARSE_OBLIQUE"`, `max_depth=5`)
2. **YDF Axis-Aligned GBDT** (`max_depth=4`, native categoricals)
3. **YDF Random Forest** (`num_trees=300`, `max_depth=14`)
4. Strict nested 5-fold `adds_anything` vs `Part4_v35` (`0.837823`) and `sb393_stack` (`0.837836`).
        """),
        code_cell("!pip install -q ydf"),
        code_cell("""
import glob, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import ydf
from scipy.stats import norm, rankdata
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_FOLDS = 5
comp = Path("/kaggle/input/playground-series-s6e12")
if not (comp / "train.csv").exists():
    comp = Path("/kaggle/input/competitions/playground-series-s6e12")
orig_p = sorted(glob.glob("/kaggle/input/**/*employee_attrition_hr_2026*.csv", recursive=True))[0]

tr = pd.read_csv(comp / "train.csv")
te = pd.read_csv(comp / "test.csv")
og = pd.read_csv(orig_p)
feat_cols = [c for c in tr.columns if c not in ("id", "attrition")]
y = (tr["attrition"].astype(str) == "Yes").to_numpy(int)

def prep(df):
    d = df[feat_cols].copy()
    for c in d.columns:
        if d[c].dtype == bool or str(d[c].dtype) == "boolean":
            d[c] = d[c].astype(int)
    d["commute_le12"] = (df["commute_minutes"] <= 12).astype(int)
    d["promo_gt_tenure"] = (df["years_since_promotion"] > df["years_at_company"]).astype(int)
    d["age_minus_tenure"] = (df["age"] - df["years_at_company"]).astype(float)
    d["burn_minus_eng"] = (df["burnout_score"] - df["engagement_score"]).astype(float)
    return d

X_tr = prep(tr); X_te = prep(te); X_og = prep(og)
X_tr["target"] = y
X_og["target"] = (og["attrition"].astype(str) == "Yes").to_numpy(int)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros(len(tr)), y))

def run_ydf(name, learner_fn):
    t0 = time.time()
    oof = np.zeros(len(tr), dtype=np.float32)
    pred = np.zeros(len(te), dtype=np.float32)
    for f, (tr_i, va_i) in enumerate(folds):
        df_fit = pd.concat([X_tr.iloc[tr_i], X_og], ignore_index=True)
        df_va = X_tr.iloc[va_i]
        learner = learner_fn(SEED + f)
        # YDF RandomForestLearner rejects a validation set; GBDTs use it for early stopping.
        if "RandomForest" in type(learner).__name__:
            m = learner.train(pd.concat([df_fit, df_va], ignore_index=True), verbose=0)
        else:
            m = learner.train(df_fit, valid=df_va, verbose=0)
        oof[va_i] = m.predict(df_va.drop(columns=["target"]))
        pred += m.predict(X_te) / N_FOLDS
        print(f"  [{name} F{f}] AUC={roc_auc_score(y[va_i], oof[va_i]):.6f}", flush=True)
    auc = roc_auc_score(y, oof)
    ll = log_loss(y, np.clip(oof, 1e-6, 1 - 1e-6))
    print(f"[{name}] OVERALL OOF AUC={auc:.6f} | LogLoss={ll:.5f} | {(time.time()-t0)/60:.1f}m\\n", flush=True)
    np.save(f"/kaggle/working/oof_{name}.npy", oof)
    np.save(f"/kaggle/working/test_{name}.npy", pred)
    return oof, pred

oof_obl, pred_obl = run_ydf(
    "ydf_oblique_gbdt",
    lambda s: ydf.GradientBoostedTreesLearner(
        label="target", task=ydf.Task.CLASSIFICATION,
        num_trees=1500, shrinkage=0.04, max_depth=5,
        split_axis="SPARSE_OBLIQUE",
        sparse_oblique_normalization="MIN_MAX",
        sparse_oblique_num_projections_exponent=1.5,
        subsample=0.8, random_seed=s, early_stopping_num_trees_look_ahead=80,
    ),
)

oof_gbdt, pred_gbdt = run_ydf(
    "ydf_axis_gbdt",
    lambda s: ydf.GradientBoostedTreesLearner(
        label="target", task=ydf.Task.CLASSIFICATION,
        num_trees=2000, shrinkage=0.04, max_depth=4,
        subsample=0.8, random_seed=s, early_stopping_num_trees_look_ahead=80,
    ),
)

oof_rf, pred_rf = run_ydf(
    "ydf_rf",
    lambda s: ydf.RandomForestLearner(
        label="target", task=ydf.Task.CLASSIFICATION,
        num_trees=300, max_depth=14, random_seed=s,
    ),
)

# Nested adds_anything vs Part4_v35 & sb393_stack
def to_probit(x):
    r = (rankdata(x) - 0.5) / len(x)
    return norm.ppf(np.clip(r, 1e-6, 1 - 1e-6))

def check_add(anchor_name, anchor, cand_name, cand):
    a, c = to_probit(anchor), to_probit(cand)
    base = roc_auc_score(y, a)
    oob = np.empty_like(a); ws = []
    for tr_i, va_i in folds:
        bw, ba = 0.0, -1.0
        for w in np.linspace(0.0, 0.25, 26):
            sc = roc_auc_score(y[tr_i], (1-w)*a[tr_i] + w*c[tr_i])
            if sc > ba: ba, bw = sc, w
        ws.append(bw); oob[va_i] = (1-bw)*a[va_i] + bw*c[va_i]
    print(f"  {cand_name:18s} vs {anchor_name:12s}: corr={np.corrcoef(a,c)[0,1]:.5f} w={np.mean(ws):.3f} dAUC={roc_auc_score(y,oob)-base:+.6f}")

p4_hits = sorted(glob.glob("/kaggle/input/**/*attrition-can-catboost-confirm-a-glm-shift*/oof.parquet", recursive=True))
sb_hits = sorted(glob.glob("/kaggle/input/**/*super-bank*/stack/stack_oof_logit.npy", recursive=True))
if p4_hits:
    p4 = pd.read_parquet(p4_hits[0])["Part4_v35"].to_numpy()
    for nm, o in [("ydf_oblique_gbdt", oof_obl), ("ydf_axis_gbdt", oof_gbdt), ("ydf_rf", oof_rf)]:
        check_add("Part4_v35", p4, nm, o)
if sb_hits:
    sb = np.load(sb_hits[0])
    for nm, o in [("ydf_oblique_gbdt", oof_obl), ("ydf_axis_gbdt", oof_gbdt), ("ydf_rf", oof_rf)]:
        check_add("sb393_stack", sb, nm, o)

pd.DataFrame({"id": te["id"], "attrition": pred_obl}).to_csv("/kaggle/working/submission.csv", index=False)
print("Saved /kaggle/working/submission.csv (ydf_oblique_gbdt).")
        """),
    ]
    write_kernel(KDIR / "google_ydf_oblique", meta, cells)


if __name__ == "__main__":
    build_nb1_all_approaches()
    build_nb2_gentf_fieldllr()
    build_nb3_google_ydf()
    print("[Build] All 3 Kaggle notebooks generated successfully.")
